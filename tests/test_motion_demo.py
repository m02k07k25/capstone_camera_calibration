from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from capstone_imu.demo.motion import (Clip, FEEDBACK_TOLERANCES, align_motion_start, clip_payload, compare,
                                      correction_cue, smpl_landmarks)
from capstone_imu.demo.app import Demo
from capstone_imu.real.imu_preprocess import mahony
from capstone_imu.real.session import GRAVITY, index_session_folders


class MotionDemoTests(unittest.TestCase):
    @staticmethod
    def clip(points, mode='stereo', valid=None):
        times = np.linspace(0,2,61)
        points = np.repeat(np.asarray(points,dtype=float)[None],len(times),axis=0)
        if valid is None:
            valid = np.ones(points.shape[:2],dtype=bool)
        return Clip(mode,'same camera calibration','sample',times,points,valid)

    def setUp(self):
        self.pose = [[1,-1,0],[2,-1,0],[3,-1,0],[-1,-1,0],[-1,0,0],[-1,1,0],
                     [.5,0,0],[-.5,0,0],[0,-1.7,0]]

    def test_mahony_fast_path_matches_the_sensor_frame_reference(self):
        rng = np.random.default_rng(12)
        times = np.arange(120) * .02
        times[60:] += .3
        gyro = rng.normal(0., .2, (len(times), 3))
        accel = rng.normal(0., .1, (len(times), 3)) + [1., 2., 9.5]
        accel[75:85] *= 1.5
        bias = np.array([.01, .02, -.01])
        output, biases = mahony(times, gyro, accel, bias0=bias)
        initial_up = accel[times <= .5].mean(axis=0)
        rotation = Rotation.align_vectors([[0.,0.,1.]], [initial_up/np.linalg.norm(initial_up)])[0]
        for index, t in enumerate(times):
            if index:
                dt = min(t-times[index-1], .2)
                omega = gyro[index-1] - bias
                norm = np.linalg.norm(accel[index])
                if abs(norm-GRAVITY) < .15*GRAVITY:
                    error = np.cross(accel[index]/norm, rotation.inv().apply([0.,0.,1.]))
                    omega += error
                    bias -= .02*error*dt
                rotation = rotation * Rotation.from_rotvec(omega*dt)
            np.testing.assert_allclose(output[index], rotation.as_matrix(), atol=1e-12)
            np.testing.assert_allclose(biases[index], bias, atol=1e-12)

    def test_same_elevation_can_have_different_arm_direction(self):
        reference = self.clip(self.pose)
        changed = [point[:] for point in self.pose]
        changed[1:3] = [[1,-1,1],[1,-1,2]]
        result = compare(reference,self.clip(changed),match_timing=True)
        self.assertEqual(result['rows'][0]['mean'],0.)
        self.assertEqual(result['rows'][0]['direction_mean'],90.)
        self.assertNotEqual(result['rows'][0]['direction'], 'hold')

    def test_comparison_aligns_delayed_motion_and_ignores_clipped_beginning(self):
        def take(leading, duration, invalid_before=0.):
            t = np.linspace(0., 8., 401)
            p = np.repeat(np.asarray(self.pose, dtype=float)[None], len(t), axis=0)
            progress = np.clip((t-leading)/duration, 0., 1.)
            theta = np.radians(105*np.sin(np.pi*progress))
            delta = np.stack((np.sin(theta), np.cos(theta), np.zeros(len(theta))), axis=1)
            p[:,1] = p[:,0] + delta
            p[:,2] = p[:,0] + 2*delta
            valid = np.broadcast_to((t>=invalid_before)[:,None], p.shape[:2]).copy()
            return Clip('stereo', 'same', 'sample', t, p, valid)

        expert, user = take(.5, 4.), take(2.5, 3., 1.5)
        a, b = align_motion_start(expert), align_motion_start(user)
        self.assertTrue(a.valid[0].all() and b.valid[0].all())
        self.assertGreater(b.times[0] - a.times[0], 1.5)
        initial_error = compare(expert, user)['rows'][0]['mean']
        aligned_error = compare(a, b)['rows'][0]['mean']
        self.assertLess(aligned_error, initial_error / 3)
        self.assertEqual(expert.times[0], 0.)

    def test_incomplete_motion_keeps_both_selected_intervals(self):
        times = np.linspace(0., 8., 401)

        def take(theta):
            points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
            arm = np.stack((np.sin(theta), np.cos(theta), np.zeros(len(theta))), axis=1)
            points[:, 1] = points[:, 0] + arm
            points[:, 2] = points[:, 0] + 2*arm
            return Clip('stereo', 'same', 'sample', times, points, np.ones(points.shape[:2], dtype=bool))

        complete = take(np.radians(110*np.sin(np.pi*np.clip((times-1)/4,0,1))))
        partial = take(np.radians(90*np.maximum(0,1-times/2.5)))
        partial.valid[200:222] = False
        self.assertIsNot(align_motion_start(complete), complete)
        self.assertIs(align_motion_start(partial), partial)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            complete.save(demo.path('stereo','expert'))
            partial.save(demo.path('stereo','user'))
            state = demo.state('stereo')
            self.assertFalse(state['aligned'])
            for clip in state['clips'].values():
                self.assertEqual(clip['duration_s'],8.)
                self.assertEqual(clip['selected_range_s'],[0.,8.])
            self.assertTrue(state['clips']['user']['interpolated_frames'][61])
            self.assertIsNone(state['result']['rows'][0]['cues'][61])

    def test_missing_landmarks_do_not_score_as_a_detected_pose(self):
        reference = self.clip(self.pose)
        valid = reference.valid.copy()
        valid[1:,2] = False
        result = compare(reference,self.clip(self.pose,valid=valid))
        rows = {row['landmark']: row for row in result['rows']}
        self.assertNotIn('mean', rows[1])
        self.assertNotIn('mean', rows[2])
        self.assertLess(rows[2]['used_frames'], result['sample_count'])
        self.assertIsNone(rows[2]['cues'][-1])
        self.assertEqual(rows[0]['mean'], 0.)

    def test_imu_replay_bridges_gaps_and_holds_valid_poses_without_scoring_them(self):
        times = np.linspace(0., 8., 121)
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        points[:,2,1] += times * .1
        valid = np.ones(points.shape[:2], dtype=bool)
        expert = Clip('imu', 'same', 'expert', times, points, valid)
        user_valid = valid.copy()
        user_valid[:7] = False
        user_valid[36:59] = False
        user_valid[66:100] = False
        user_valid[116:] = False
        user = replace(expert, label='user', valid=user_valid)
        payload = clip_payload(user)
        frames = payload['frames']
        self.assertTrue(all(payload['interpolated_frames'][36:59]))
        np.testing.assert_allclose(frames[47], (np.array(frames[35])+frames[59])/2, atol=1e-4)
        for index, anchor in ((0,7), (80,65), (120,115)):
            self.assertTrue(payload['held_frames'][index])
            self.assertFalse(payload['interpolated_frames'][index])
            self.assertEqual(frames[index], frames[anchor])
        result = compare(expert, user)
        for row in result['rows']:
            for index in (0,47,80,120):
                self.assertIsNone(row['cues'][index])
            self.assertEqual(row['used_frames'], 52)
        self.assertFalse(user.valid[[0,47,80,120]].any())

        blank = clip_payload(replace(user, valid=np.zeros_like(valid)))
        self.assertFalse(any(blank['held_frames']))
        self.assertTrue(all(point is None for frame in blank['frames'] for point in frame))

    def test_uniformly_slower_motion_keeps_the_same_feedback(self):
        times = np.linspace(0., 4., 201)
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        progress = np.clip((times - .4) / 3, 0., 1.)
        theta = np.radians(110 * np.sin(np.pi * progress))
        arm = np.stack((np.sin(theta), np.cos(theta), np.zeros(len(theta))), axis=1)
        points[:, 1] = points[:, 0] + arm
        points[:, 2] = points[:, 0] + 2 * arm
        fast = Clip('stereo', 'same', 'fast', times, points, np.ones(points.shape[:2], dtype=bool))
        slow = replace(fast, times=times * 2)
        result = compare(align_motion_start(fast), align_motion_start(slow))
        for row in result['rows']:
            self.assertEqual(row['mean'], 0.)
            self.assertEqual(row['used_frames'], result['sample_count'])
            self.assertTrue(all(cue['direction'] == 'hold' for cue in row['cues']))

    def test_imu_gap_follows_joint_rotation_and_preserves_visible_arm_length(self):
        times = np.linspace(0., 6., 121)
        rotations = np.broadcast_to(np.eye(3), (len(times), 24, 3, 3)).copy()
        rotations[:,0] = Rotation.from_euler('y', -90, degrees=True).as_matrix()
        rotations[:,16] = Rotation.from_euler('z', (times - 3) * 50, degrees=True).as_matrix()
        rotations[:,18] = Rotation.from_euler('z', times * 15, degrees=True).as_matrix()
        points = smpl_landmarks(rotations)
        observed = np.ones(points.shape[:2], dtype=bool)
        reference = Clip('imu', 'same', 'expert', times, points, observed, rotations)

        measured = observed.copy()
        measured[38:88] = False
        missing_rotations = rotations.copy()
        missing_rotations[38:88] = np.eye(3)
        user = replace(reference, label='user', points=smpl_landmarks(missing_rotations), valid=measured,
                       local_rotations=missing_rotations)

        payload = clip_payload(user)
        rendered = np.asarray(payload['frames'])
        reference_frames = np.asarray(clip_payload(reference)['frames'])
        self.assertTrue(all(payload['interpolated_frames'][38:88]))
        np.testing.assert_allclose(rendered, reference_frames, atol=2e-4)
        straight = (rendered[37, 2] + rendered[88, 2]) / 2
        self.assertGreater(np.linalg.norm(rendered[62, 2] - straight), .05)
        self.assertIsNone(compare(reference, user, match_timing=True)['rows'][0]['cues'][62])
        self.assertFalse(user.valid[38:88].any())
        np.testing.assert_array_equal(user.local_rotations[38:88], np.broadcast_to(np.eye(3), (50,24,3,3)))

        long_gap = observed.copy()
        long_gap[30:96] = False
        long_replay = clip_payload(replace(reference, valid=long_gap))
        self.assertTrue(all(long_replay['held_frames'][30:96]))

    def test_pose_matching_handles_different_paces_and_keeps_both_recordings(self):
        times = np.linspace(0., 8., 401)

        def take(name, landmarks, peak=110.):
            phase = np.interp(times, landmarks, [0., 0., .5, .5, 1., 1.])
            theta = np.radians(peak * np.sin(np.pi * phase))
            arm = np.stack((np.sin(theta), np.cos(theta), np.zeros(len(theta))), axis=1)
            points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
            points[:,1] = points[:,0] + arm
            points[:,2] = points[:,0] + 2 * arm
            return Clip('imu', 'same', name, times, points, np.ones(points.shape[:2], dtype=bool))

        expert = take('expert', [0., .6, 2.6, 2.62, 5., 8.])
        timing = [0., 1.4, 4.5, 5.3, 6.5, 8.]
        user = take('user', timing)
        user.valid[(times >= 5.9) & (times <= 6.1)] = False

        with TemporaryDirectory() as directory:
            root = Path(directory)
            demo = Demo(root/'demo', root/'sessions')
            expert.save(demo.path('imu','expert'))
            user.save(demo.path('imu','user'))
            state = demo.state('imu')
            result = state['result']
            for clip in state['clips'].values():
                self.assertEqual(clip['replay_range_s'], [0., 8.])
            self.assertTrue(np.all(np.diff(result['expert_frames']) >= 0))
            expert_at_user_peak = result['expert_frames'][72] * 8 / 120
            self.assertAlmostEqual(expert_at_user_peak, 2.6, delta=.5)
            self.assertIsNone(result['rows'][0]['cues'][90])
            same_progress_error = compare(expert, user)['rows'][0]['mean']
            self.assertLess(result['rows'][0]['mean'], same_progress_error / 4)

        shallow = compare(expert, take('user', timing, peak=65.), match_timing=True)['rows'][0]
        self.assertEqual(shallow['direction'], 'up')
        self.assertGreater(shallow['p90'], 25.)

    def test_match_wrist_motion_with_hidden_elbows_and_hips(self):
        expert = self.clip(self.pose)
        user = self.clip(self.pose)
        for clip, peak, amplitude in ((expert, .7, 1.), (user, 1.25, .85)):
            clip.valid[:, [1, 4, 6, 7]] = False
            clip.points[:, 2, 1] -= amplitude * np.interp(clip.times, [0, peak, 2], [0, 2, 0])
        result = compare(expert, user, match_timing=True)
        self.assertAlmostEqual(result['expert_frames'][75] / 60, .7, delta=.15)
        self.assertEqual(result['rows'][0]['used_frames'], 0)

    def test_display_fixes_hips_and_levels_shoulders_preserving_arm_direction(self):
        clip = self.clip(self.pose)
        clip.points[:, 8, 0] += clip.times * .5
        clip.points[:, 6, 1] += clip.times * .2
        clip.points[:, 0, 1] -= clip.times * .1
        frames = np.asarray(clip_payload(clip)['frames'])
        np.testing.assert_array_equal(frames[0, 6:9], frames[-1, 6:9])
        np.testing.assert_allclose(frames[:, [0, 3], 1], -1.)
        arm = frames[-1, 1] - frames[-1, 0]
        original = (clip.points[-1, 1] - clip.points[-1, 0])[:2] * [-1, 1]
        np.testing.assert_allclose(arm / np.linalg.norm(arm), original / np.linalg.norm(original), atol=.0002)
        np.testing.assert_allclose(frames[:, [0, 3]].mean(axis=1), np.tile([0., -1.], (len(frames), 1)), atol=.0001)

    def test_guidance_uses_pose_at_each_progress_point(self):
        expert = self.clip(self.pose)
        user = self.clip(self.pose)
        user.points[-20:, 2, 0] += .25
        row = next(row for row in compare(expert, user)['rows'] if row['landmark'] == 2)
        self.assertEqual(row['cues'][0]['direction'], 'hold')
        self.assertEqual(row['cues'][-1]['direction'], 'right')
        self.assertEqual(row['cues'][row['example_frame']]['direction'], row['direction'])

    def test_session_review_orders_sustained_valid_corrections_by_user_time(self):
        times = np.linspace(0., 4., 121)
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        valid = np.ones(points.shape[:2], dtype=bool)
        expert = Clip('imu', 'same', 'reference', times, points, valid)
        user = replace(expert, points=points.copy(), valid=valid.copy())
        user.points[15:45,2,0] += .25
        user.points[80:110,5,0] -= .25
        user.points[61:64,2,0] += .9
        user.valid[32:42,2] = False

        result = compare(expert, user)
        json.dumps(result, allow_nan=False)
        wrists = [entry for entry in result['review'] if entry['landmark'] in (2,5)]
        self.assertEqual([entry['landmark'] for entry in wrists], [2,5])
        self.assertEqual(wrists[0]['start_s'], .5)
        self.assertLess(wrists[0]['end_s'], float(times[32]))
        self.assertEqual(wrists[1]['start_s'], 2.67)
        for entry in wrists:
            self.assertTrue(user.valid[entry['frame'],entry['landmark']])

    def test_review_reports_observed_hand_height_through_brief_dropout(self):
        expert = self.clip(self.pose)
        user = self.clip(self.pose)
        expert.points[:, 5, 1] = -2.
        user.points[:, 5, 1] = -1.6
        user.valid[20:23, 5] = False
        result = compare(expert, user, feedback_level='relaxed')
        height, = [item for item in result['review'] if item['name'] == '오른손 높이']
        self.assertEqual(height['instruction'], '더 높이 들기')
        self.assertLess(height['start_s'], .6)
        self.assertGreater(height['end_s'], 1.)

    def test_angular_feedback_uses_at_least_three_degrees(self):
        tolerance = FEEDBACK_TOLERANCES['strict']
        zero = np.zeros(3)
        self.assertEqual(correction_cue(0,-2.9,0.,zero,zero,tolerance)['direction'], 'hold')
        self.assertEqual(correction_cue(0,-3.,0.,zero,zero,tolerance)['direction'], 'up')
        self.assertEqual(correction_cue(1,2.9,0.,zero,zero,tolerance)['direction'], 'hold')
        self.assertEqual(correction_cue(1,3.,0.,zero,zero,tolerance)['direction'], 'extend')

    def test_wrist_position_is_relative_to_torso_in_both_camera_modes(self):
        theta = np.radians(35)
        transform = np.array([[np.cos(theta), -np.sin(theta), 0],
                              [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        expert = np.asarray(self.pose, dtype=float)
        user = expert.copy()
        user[2, 0] += .25
        user = (user @ transform.T) * 2 + [7, 12, 4]
        for mode, dimensions, scale, value, unit in (
            ('mono', 2, 1, .25, 'torso'), ('stereo', 3, 1000, 25, 'cm'), ('imu', 3, 1, 25, 'cm'),
        ):
            with self.subTest(mode=mode):
                result = compare(self.clip(expert[:, :dimensions]*scale, mode),
                                 self.clip(user[:, :dimensions]*scale, mode))
                self.assertEqual([row['landmark'] for row in result['rows']], [0, 3, 1, 4, 2, 5])
                left, right = result['rows'][-2:]
                self.assertEqual(left['mean'], value)
                self.assertEqual(left['example_difference'], value)
                self.assertEqual(left['unit'], unit)
                self.assertEqual(right['mean'], 0.)
                self.assertEqual(left['direction'], 'right')

    def test_replay_places_right_shoulder_on_screen_right(self):
        points = np.asarray(self.pose)
        for mode, coordinates in (
            ('mono', points[:, :2]), ('stereo', points), ('imu', points[:, [2, 0, 1]]),
        ):
            with self.subTest(mode=mode):
                clip = self.clip(coordinates, mode)
                original = clip.points.copy()
                frame = clip_payload(clip)['frames'][0]
                self.assertGreater(frame[3][0], frame[0][0])
                np.testing.assert_array_equal(clip.points, original)

    def test_session_folders_distinguish_matching_names_and_filter_input_mode(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            first = demo.sessions/'재활'/'11월'/'session_same'
            second = demo.sessions/'평가'/'session_same'
            local = demo.directory/'recordings'/'세션'
            for folder in (first, second, local):
                folder.mkdir(parents=True)
                (folder/'session.json').touch()
                (folder/'imu_raw.csv').touch()
            for name in ('camera_a.avi', 'camera_a_frames.csv'):
                (second/name).touch()
            entries = {entry['id']: entry for entry in demo.session_catalog('imu')}
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries['collected:재활/11월/session_same']['folder'], '재활/11월')
            self.assertEqual(entries['collected:재활/11월/session_same']['folder_label'], 'sessions/재활/11월')
            self.assertEqual(entries['demo:세션']['folder'], '')
            self.assertEqual(entries['demo:세션']['folder_label'], 'recordings')
            self.assertEqual([entry['id'] for entry in demo.session_catalog('mono')], ['collected:평가/session_same'])
            with patch('capstone_imu.demo.app.imu_clip', return_value=self.clip(self.pose, 'imu')) as capture:
                demo.begin('imu', 'expert', 'session', name='collected:재활/11월/session_same', start=3, end=5)
                demo.worker.join(5)
                self.assertFalse(demo.worker.is_alive())
                self.assertIsNone(demo.job['error'])
                self.assertEqual(capture.call_args.args[0], first)

    def test_training_resolves_nested_session_id_and_rejects_duplicates(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            nested = root/'train_data'/'session_same'
            nested.mkdir(parents=True)
            self.assertEqual(index_session_folders(root), {'session_same': nested})
            (root/'session_same').mkdir()
            with self.assertRaisesRegex(ValueError, 'Duplicate session ID session_same'):
                index_session_folders(root)

    def test_stereo_replays_full_take_by_default_and_can_enable_alignment(self):
        times = np.linspace(0., 8., 401)
        theta = np.radians(100 * np.sin(np.pi * np.clip((times - 2.) / 3., 0., 1.)))
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        arm = np.stack((np.sin(theta), np.cos(theta), np.zeros(len(theta))), axis=1)
        points[:, 1] = points[:, 0] + arm
        points[:, 2] = points[:, 0] + 2 * arm
        clip = Clip('stereo', 'same', 'sample', times, points, np.ones(points.shape[:2], dtype=bool))

        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            for role in ('expert', 'user'):
                clip.save(demo.path('stereo', role))
            state = demo.state('stereo')
            self.assertFalse(state['aligned'])
            self.assertEqual(state['clips']['expert']['replay_range_s'], [0., 8.])
            demo.save_settings({**demo.settings, 'stereo_comparison_range': 'aligned'})
            state = demo.state('stereo')
            self.assertTrue(state['aligned'])
            self.assertLess(state['clips']['expert']['duration_s'], 4.)
            self.assertEqual(state['clips']['expert']['selected_duration_s'], 8.)

    def test_camera_modes_bridge_short_gaps_and_exclude_unobserved_joints_from_scores(self):
        times = np.linspace(0., 4., 121)
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        points[:,2,0] += times**2
        for mode, dimensions in (('mono', 2), ('stereo', 3)):
            with self.subTest(mode=mode):
                expert = Clip(mode, 'same', 'expert', times, points[..., :dimensions],
                              np.ones(points.shape[:2], dtype=bool))
                valid = expert.valid.copy()
                valid[10:26,2] = False
                valid[40:70,2] = False
                valid[:5,5] = False
                valid[:,8] = False
                user = replace(expert, valid=valid)
                output = clip_payload(user)
                self.assertTrue(output['interpolated_frames'][18])
                self.assertIsNotNone(output['frames'][18][2])
                straight = (np.array(output['frames'][9][2]) + output['frames'][26][2]) / 2
                self.assertGreater(np.linalg.norm(np.array(output['frames'][18][2]) - straight), .02)
                self.assertTrue(output['held_frames'][43])
                self.assertEqual(output['frames'][43][2], output['frames'][39][2])
                self.assertIsNone(output['frames'][56][2])
                self.assertIsNotNone(output['frames'][0][5])
                self.assertTrue(all(frame[8] == [0., -1.4] for frame in output['frames']))
                left_wrist = next(row for row in compare(expert, user)['rows'] if row['landmark'] == 2)
                self.assertIsNone(left_wrist['cues'][18])
                self.assertIsNone(left_wrist['cues'][43])

    def test_camera_bridge_uses_actual_timestamps_when_pairs_are_missing(self):
        times = np.r_[np.arange(0.,1.01,.1), np.arange(1.6,3.01,.1)]
        points = np.repeat(np.asarray(self.pose, dtype=float)[None], len(times), axis=0)
        valid = np.ones(points.shape[:2], dtype=bool)
        take = Clip('stereo', 'same', 'sample', times, points, valid)
        frame = 52
        output = clip_payload(take)
        self.assertTrue(output['interpolated_frames'][frame])
        self.assertTrue(all(output['frames'][frame]))
        self.assertIsNone(compare(take,take)['rows'][0]['cues'][frame])

    def test_feedback_can_ignore_small_differences_without_changing_metrics(self):
        expert, user = self.clip(self.pose), self.clip(self.pose)
        user.points[:, 2, 0] += .07
        strict = compare(expert, user, feedback_level='strict')['rows'][4]
        relaxed = compare(expert, user, feedback_level='relaxed')['rows'][4]
        self.assertEqual(strict['direction'], 'right')
        self.assertEqual(relaxed['direction'], 'hold')
        self.assertEqual(strict['mean'], relaxed['mean'])

    def test_demo_raw_recordings_move_without_changing_session_ids(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'outputs', root/'data'/'sessions')
            legacy = demo.directory/'recordings'/'session_demo'
            legacy.mkdir(parents=True)
            (legacy/'session.json').write_text('{}')
            (legacy/'imu_raw.csv').touch()
            session_id = 'demo:session_demo'
            self.assertEqual(demo.sessions_for('imu')[session_id], legacy.resolve())

            demo.raw_recordings.mkdir(parents=True)
            moved = legacy.rename(demo.raw_recordings/legacy.name).resolve()
            entries = {entry['id']: entry for entry in demo.session_catalog('imu')}
            self.assertEqual(entries[session_id]['folder_label'], 'demo_recordings')
            self.assertEqual(demo.sessions_for('imu'), {session_id: moved})
            with patch('capstone_imu.demo.app.imu_clip', return_value=self.clip(self.pose, 'imu')) as clip:
                demo.begin('imu', 'expert', 'session', name=session_id, start=3, end=5)
                demo.worker.join(5)
                self.assertIsNone(demo.job['error'])
                self.assertEqual(clip.call_args.args[0], moved)
                self.assertEqual(clip.call_args.kwargs['preamble_s'], 3.)

            with patch('capstone_imu.demo.app.live_clip', return_value=self.clip(self.pose, 'imu')) as live:
                demo.begin('imu', 'user', 'live')
                demo.worker.join(5)
                self.assertIsNone(demo.job['error'])
                self.assertEqual(live.call_args.args[2], root/'data'/'demo_recordings')

    def test_user_recordings_are_archived_and_reopen_after_restart(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first_app = Demo(root/'demo', root/'sessions')
            legacy = replace(self.clip(self.pose), label='old take')
            legacy.save(first_app.path('stereo', 'user'))
            demo = Demo(root/'demo', root/'sessions')
            for label in ('first take', 'second take'):
                clip = replace(self.clip(self.pose), label=label)
                with patch('capstone_imu.demo.app.live_clip', return_value=clip):
                    demo.begin('stereo', 'user', 'live')
                    demo.worker.join(5)
                    self.assertIsNone(demo.job['error'])

            restarted = Demo(root/'demo', root/'sessions')
            entries = {item['name']: item['id'] for item in restarted.recordings('stereo', 'user')}
            self.assertEqual(set(entries), {'old take', 'first take', 'second take'})
            restarted.select_user('stereo', entries['first take'])
            self.assertEqual(restarted.state('stereo')['clips']['user']['saved_name'], 'first take')
            self.assertEqual(len(restarted.recordings('stereo', 'user')), 3)

    def test_named_expert_recordings_preserve_older_takes_and_reload(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            demo = Demo(directory, directory)
            original = self.clip(self.pose)
            np.savez(demo.path('stereo', 'expert'), times=original.times, points=original.points,
                     valid=original.valid, metadata=json.dumps(dict(
                         mode=original.mode, signature=original.signature, label=original.label,
                     )))
            np.testing.assert_array_equal(Clip.load(demo.path('stereo', 'expert')).points, original.points)
            with patch('capstone_imu.demo.app.live_clip', side_effect=lambda *_: self.clip(self.pose)):
                for name in ('어깨 들어 올리기', '팔꿈치 굽히기'):
                    demo.begin('stereo', 'expert', 'live', save_name=name)
                    demo.worker.join(5)
                    self.assertFalse(demo.worker.is_alive())
                    self.assertIsNone(demo.job['error'])

            restarted = Demo(directory, directory)
            entries = {recording['name']:recording['id'] for recording in restarted.state('stereo')['experts']}
            self.assertEqual(set(entries), {'sample', '어깨 들어 올리기', '팔꿈치 굽히기'})
            self.assertEqual(restarted.state('stereo')['clips']['expert']['saved_name'], '팔꿈치 굽히기')
            restarted.select_expert('stereo', entries['어깨 들어 올리기'])
            self.assertEqual(restarted.state('stereo')['clips']['expert']['saved_name'], '어깨 들어 올리기')
            self.assertEqual(restarted.state('imu')['experts'], [])
            with self.assertRaises(ValueError):
                restarted.select_expert('stereo', '../stereo_expert')

    def test_expert_list_reuses_relocated_sessions_and_remembers_the_active_item(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            first = demo.sessions/'전에_있던_폴더'/'session_first'
            second = demo.sessions/'session_second'
            for folder in (first, second):
                folder.mkdir(parents=True)
                (folder/'session.json').touch()
                (folder/'imu_raw.csv').touch()
            entries = [
                dict(session='collected:전에_있던_폴더/session_first', start=3, end=6),
                dict(session='collected:session_second', start=7, end=11),
            ]
            saved = demo.save_list('imu', '어깨 두 동작', entries)
            self.assertEqual(demo.list_catalog('imu'), [saved])
            self.assertEqual(demo.list_catalog('mono'), [])
            self.assertTrue((root/'demo'/'lists'/'imu'/f"{saved['id']}.json").is_file())
            relocated = demo.sessions/'session_first'
            first.rename(relocated)
            self.clip(self.pose, 'imu').save(demo.path('imu', 'user'))

            with patch('capstone_imu.demo.app.imu_clip', side_effect=lambda *_: self.clip(self.pose, 'imu')) as capture:
                demo.begin('imu', 'expert', 'list', list_id=saved['id'], item_index=0)
                demo.worker.join(5)
                self.assertIsNone(demo.job['error'])
                state = demo.state('imu')
                self.assertEqual(capture.call_args.args[:3], (relocated, 3, 6))
                self.assertEqual(state['active_list']['index'], 0)
                self.assertNotIn('user', state['clips'])
                self.assertEqual(state['experts'], [])

                demo.begin('imu', 'user', 'session', name='session_second', start=3, end=6)
                demo.worker.join(5)
                self.assertIsNotNone(demo.state('imu')['result'])

                demo.begin('imu', 'expert', 'list', list_id=saved['id'], item_index=1)
                demo.worker.join(5)
                self.assertIsNone(demo.job['error'])
                self.assertEqual(capture.call_args.args[:3], (second, 7, 11))
                state = Demo(root/'demo', root/'sessions').state('imu')
                self.assertEqual(state['active_list']['index'], 1)
                self.assertNotIn('user', state['clips'])

    def connect_collection(self, demo, *, cameras=(True, True), nodes=tuple(range(1,9)), calibration_error=None):
        checked, released = Event(), Event()

        def preview(config, config_path, stop, progress, **options):
            frames = [object() if ready else None for ready in cameras]
            progress(dict(frames=frames, ready_nodes=nodes))
            checked.set()
            if stop.wait(5):
                released.set()

        manifest = {'created_utc': '2026-11-19T02:00:00+00:00'}
        with (patch('collection.calibrate.validate_calibration', return_value=(manifest, {}),
                    side_effect=calibration_error) as validate,
              patch('collection.preview.preview_devices', side_effect=preview) as check):
            demo.connect_collection()
            self.assertTrue(checked.wait(5), demo.job)
            self.assertEqual(validate.call_args.args, check.call_args.args[:2])
            self.assertEqual(check.call_args.kwargs['required_nodes'], 8)
        return released

    def test_collection_requires_both_cameras_all_nodes_and_active_calibration(self):
        for options, missing, calibration_valid in (
            (dict(cameras=(True, False)), [], True),
            (dict(nodes=(1,2,4,5,6,7,8)), [3], True),
            (dict(calibration_error=ValueError('No active calibration')), [], False),
        ):
            with self.subTest(options=options), TemporaryDirectory() as temp:
                root = Path(temp)
                demo = Demo(root/'demo', root/'sessions')
                with self.assertRaisesRegex(ValueError, '활성 보정'):
                    demo.begin_collection(60)
                self.connect_collection(demo, **options)
                self.assertEqual(demo.collection['phase'], 'checking')
                self.assertEqual(demo.collection['cameras'], list(options.get('cameras', (True,True))))
                self.assertEqual(demo.collection['missing_nodes'], missing)
                self.assertEqual(demo.collection['calibration']['valid'], calibration_valid)
                with self.assertRaisesRegex(ValueError, '활성 보정'):
                    demo.begin_collection(60)
                demo.stop.set()
                demo.worker.join(5)
                self.assertEqual(demo.collection['phase'], 'idle')
                self.assertFalse(demo.sessions.exists())

    def test_collection_uses_stereo_and_imu_and_reports_missing_node_ids(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            session = demo.sessions/'session_collection'

            def fake_record(config, config_path, **kwargs):
                self.assertTrue(released.is_set())
                self.assertEqual(config['output_directory'], str(demo.sessions))
                self.assertEqual(config['gateway']['port'], demo.settings['serial_port'])
                self.assertEqual(config['cameras']['width'], demo.settings['stereo_width'])
                self.assertEqual(kwargs['duration'], 60)
                self.assertEqual(kwargs['required_nodes'], 8)
                self.assertFalse(kwargs['preview'])
                self.assertFalse(kwargs.get('imu_only', False))
                kwargs['on_progress'](dict(phase='imu_failure', session=str(session), ready_nodes=[1,2,4,5,6,8]))
                raise RuntimeError('Test signal loss')

            with patch('collection.record.record', side_effect=fake_record):
                released = self.connect_collection(demo)
                self.assertEqual(demo.collection['phase'], 'ready')
                demo.begin_collection(60)
                demo.worker.join(5)
            self.assertFalse(demo.worker.is_alive())
            self.assertEqual(demo.job['mode'], 'collect')
            self.assertEqual(demo.collection['phase'], 'failed')
            self.assertEqual(demo.collection['missing_nodes'], [3,7])
            self.assertEqual(demo.collection['session'], session.name)
            self.assertIn('수집을 중단', demo.job['error'])

    def test_collection_returns_existing_session_format_to_replay_catalog(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            demo = Demo(root/'demo', root/'sessions')
            session = demo.sessions/'session_collection'

            def fake_record(*args, **kwargs):
                session.mkdir(parents=True)
                (session/'session.json').write_text('{"status":"complete"}')
                for name in ('imu_raw.csv', 'camera_a.avi', 'camera_b.avi', 'camera_a_frames.csv', 'camera_b_frames.csv'):
                    (session/name).touch()
                kwargs['on_progress'](dict(phase='recording', session=str(session), ready_nodes=list(range(1,9))))
                return session

            with patch('collection.record.record', side_effect=fake_record):
                self.connect_collection(demo)
                demo.begin_collection(60)
                demo.worker.join(5)
            self.assertFalse(demo.worker.is_alive())
            self.assertEqual(demo.collection['phase'], 'complete')
            self.assertEqual(demo.collection['missing_nodes'], [])
            self.assertEqual(demo.collection['session'], session.name)
            self.assertIsNone(demo.job['error'])
            for mode in ('imu','mono','stereo'):
                self.assertEqual(demo.session_catalog(mode)[0]['name'], session.name)


if __name__ == '__main__':
    unittest.main()
