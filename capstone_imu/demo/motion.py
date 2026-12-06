"""Compare matched portions of two takes in their observed coordinate space."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


# Nine shared landmarks in screen/body order.
LANDMARKS = ("left_shoulder", "left_elbow", "left_wrist", "right_shoulder",
             "right_elbow", "right_wrist", "left_hip", "right_hip", "head")
SMPL_DRAW = [16, 18, 20, 17, 19, 21, 1, 2, 15]
FEEDBACK = ((0, "왼쪽 어깨"), (3, "오른쪽 어깨"), (1, "왼쪽 팔꿈치"),
            (4, "오른쪽 팔꿈치"), (2, "왼쪽 손목"), (5, "오른쪽 손목"))
SAMPLE_COUNT = 121
MIN_COMPARABLE_SAMPLES = 25
MIN_ANGLE_DIFFERENCE_DEG = 3.
MAX_LINEAR_DISPLAY_GAP_S = 2.
MAX_SMPL_DISPLAY_GAP_S = 3.
MAX_CAMERA_DISPLAY_GAP_S = .7
MAX_CAMERA_HOLD_S = .25
FEEDBACK_TOLERANCES = {
    'strict': (MIN_ANGLE_DIFFERENCE_DEG, 5., .04),
    'balanced': (7., 12., .08),
    'relaxed': (10., 15., .12),
}


@dataclass
class Clip:
    mode: str
    signature: str
    label: str
    times: np.ndarray
    points: np.ndarray
    valid: np.ndarray
    local_rotations: np.ndarray | None = None
    saved_name: str | None = None
    list_item: dict | None = None

    def save(self, path: Path) -> None:
        metadata = dict(mode=self.mode, signature=self.signature, label=self.label, saved_name=self.saved_name)
        if self.list_item is not None:
            metadata['list_item'] = self.list_item
        fields = dict(metadata=json.dumps(metadata, ensure_ascii=False),
                      times=self.times, points=self.points, valid=self.valid)
        if self.local_rotations is not None:
            fields['joint_local_rotations'] = self.local_rotations
        with NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, **fields)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> Clip:
        with np.load(path, allow_pickle=False) as data:
            return cls(**json.loads(str(data['metadata'])), times=data['times'], points=data['points'],
                valid=data['valid'], local_rotations=data.get('joint_local_rotations'))


def normalized(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-9)


def angle(a, b):
    return np.degrees(np.arccos(np.clip((normalized(a)*normalized(b)).sum(-1), -1., 1.)))


def angles_of(points, valid):
    hips = (points[:, 6] + points[:, 7]) / 2
    shoulders = (points[:, 0] + points[:, 3]) / 2
    down = hips - shoulders
    torso = valid[:, [0, 3, 6, 7]].all(1) & (np.linalg.norm(down, axis=1)>1e-6)
    results = []
    for shoulder in (0, 3):
        upper = points[:, shoulder+1] - points[:, shoulder]
        forearm = points[:, shoulder+2] - points[:, shoulder+1]
        upper_ok = valid[:, shoulder] & valid[:, shoulder+1] & (np.linalg.norm(upper, axis=1)>1e-6)
        fore_ok = valid[:, shoulder+2] & (np.linalg.norm(forearm, axis=1)>1e-6)
        results.extend((np.where(torso & upper_ok, angle(upper, down), np.nan),
                        np.where(upper_ok & fore_ok, angle(upper, forearm), np.nan)))
    return np.stack(results, axis=1)


def torso_coordinates(points, valid):
    """Express landmarks in each clip's torso axes and median torso length."""
    hips = (points[:, 6] + points[:, 7]) / 2
    up = (points[:, 0] + points[:, 3]) / 2 - hips
    lengths = np.linalg.norm(up, axis=1)
    shoulders = points[:, 0] - points[:, 3]
    side = normalized(shoulders)
    perpendicular = up - (up * side).sum(1, keepdims=True) * side
    torso = valid[:, [0, 3, 6, 7]].all(1) & (np.linalg.norm(shoulders, axis=1) > 1e-6)
    torso &= np.linalg.norm(perpendicular, axis=1) > 1e-6
    vertical = normalized(perpendicular)
    axes = (side, vertical)
    if points.shape[-1] == 3:
        axes += (np.cross(side, vertical),)
    basis = np.stack(axes, axis=2)
    length = np.median(lengths[torso]) if torso.any() else 1.
    relative = (points - hips[:, None]) @ basis / length
    return np.where((torso[:, None] & valid)[..., None], relative, np.nan), float(length)


def sample_clip(clip):
    if len(clip.times) < 2 or clip.times[-1]-clip.times[0] < .8:
        raise ValueError('비교할 동작 구간을 1초 이상 선택하세요.')
    relative = clip.times-clip.times[0]
    grid = np.linspace(0, relative[-1], SAMPLE_COUNT)
    hi = np.clip(np.searchsorted(relative, grid), 1, len(relative)-1)
    lo = hi-1
    span = relative[hi]-relative[lo]
    fraction = (grid-relative[lo])/span
    # Distinguish frames sampled exactly at a boundary from actual interpolation.
    exact_hi = np.isclose(fraction, 1.)
    exact_lo = np.isclose(fraction, 0.)
    valid = ((clip.valid[lo] & clip.valid[hi] & (span<=.22)[:, None])
             | (exact_hi[:, None] & clip.valid[hi]) | (exact_lo[:, None] & clip.valid[lo]))
    a = np.nan_to_num(clip.points[lo])
    b = np.nan_to_num(clip.points[hi])
    points = a+(b-a)*fraction[:, None, None]
    return grid, points, valid


def align_motion_start(clip):
    """Select a movement only when both of its boundaries are observable."""
    time, points, valid = sample_clip(clip)
    angles = angles_of(points, valid)
    limits = []
    for column in angles.T:
        known = column[np.isfinite(column)]
        limits.append(np.percentile(known, (10, 90)) if len(known) >= MIN_COMPARABLE_SAMPLES else (0., 0.))
    low, high = np.asarray(limits).T
    joint = np.argmax(high - low)
    excursion = high[joint] - low[joint]
    if excursion < 18.:
        return clip
    original = angles[:, joint]
    signal = original.copy()
    known = np.flatnonzero(np.isfinite(signal))
    # Bridge brief gaps only for finding interval edges. Playback and scores keep their masks.
    for first, second in zip(known[:-1], known[1:]):
        if second > first + 1 and time[second] - time[first] <= .25:
            signal[first:second+1] = np.interp(time[first:second+1], time[[first, second]], signal[[first, second]])
    active = signal > low[joint] + max(8., .15 * excursion)
    spans = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    complete = next(((a, b) for a, b in spans if a and b < len(time)
                     and time[b-1]-time[a] >= .8 and np.isfinite(original[[a-1,b]]).all()), None)
    if complete is None:
        return clip
    first, last = complete
    padding = .025 * (time[last-1] - time[first])
    start = max(time[first-1], time[first] - padding)
    end = min(time[last], time[last-1] + padding)
    relative = clip.times - clip.times[0]
    first = np.searchsorted(relative, start - 1e-9)
    last = np.searchsorted(relative, end + 1e-9, side='right')
    if last - first < 2 or relative[last-1] - relative[first] < .8:
        return clip
    span = slice(first, last)
    rotations = None if clip.local_rotations is None else clip.local_rotations[span]
    return replace(clip, times=clip.times[span], points=clip.points[span], valid=clip.valid[span],
                   local_rotations=rotations)


def smpl_landmarks(rotations):
    import torch
    from capstone_imu.core.imu_smpl24 import forward_kinematics, rest_joints_to_offsets
    from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS

    offsets = rest_joints_to_offsets(torch.from_numpy(SMPL_NEUTRAL_REST_JOINTS))
    matrices = torch.as_tensor(rotations, dtype=offsets.dtype)
    return forward_kinematics(matrices, offsets).numpy()[:, SMPL_DRAW]


def smpl_gap_landmarks(clip, query):
    """Bridge a missing interval using local rotations and observed boundary speeds."""
    from scipy.spatial.transform import Rotation

    rotations = clip.local_rotations
    if rotations is None or rotations.shape != (len(clip.times), 24, 3, 3):
        return None
    times = clip.times - clip.times[0]
    observed = clip.valid.all(axis=1) & np.isfinite(rotations).all(axis=(1, 2, 3))
    known = np.flatnonzero(observed)
    right = np.searchsorted(times[known], query[0])
    if right == 0 or right == len(known):
        return None
    first, last = known[right-1:right+1]
    span = times[last] - times[first]
    if times[last] < query[-1] or span > MAX_SMPL_DISPLAY_GAP_S:
        return None

    before, after = rotations[first], rotations[last]
    delta = Rotation.from_matrix(before.swapaxes(-1, -2) @ after).as_rotvec()
    squared_angle = (delta * delta).sum(axis=1)

    def slope(index, direction):
        neighbor = index + direction
        if 0 <= neighbor < len(times) and observed[neighbor]:
            elapsed = abs(times[neighbor] - times[index])
            if elapsed <= .1:
                relative = rotations[index].swapaxes(-1, -2) @ rotations[neighbor]
                step = direction * Rotation.from_matrix(relative).as_rotvec()
                speed = (step * delta).sum(axis=1) / np.maximum(squared_angle * elapsed, 1e-9)
                # Keep the Hermite progress monotone on the shortest rotation arc.
                return np.clip(span * speed, 0., 3.)
        return 0.

    t = ((query - times[first]) / span)[:, None]
    progress = t*t*(3-2*t) + t*(1-t)**2*slope(first, -1) - t*t*(1-t)*slope(last, 1)
    increments = Rotation.from_rotvec((progress[..., None] * delta).reshape(-1, 3)).as_matrix()
    return smpl_landmarks(before @ increments.reshape(len(query), 24, 3, 3))


def display_points(clip, points, valid, observed):
    if clip.mode=='imu':
        points = points[..., [1, 2]].copy()
        points[..., 1] *= -1
    else:
        points = points[..., :2].copy()
    points[..., 0] *= -1
    torso = valid[:, [0, 3, 6, 7]].all(1)
    measured_torso = observed[:, [0, 3, 6, 7]].all(1)
    anchor = (points[:, 6]+points[:, 7])/2
    lengths = np.linalg.norm((points[:, 0]+points[:, 3])/2-anchor,axis=-1)
    measured_lengths = lengths[measured_torso & (lengths>1e-6)]
    scale = float(np.median(measured_lengths)) if len(measured_lengths) else 1.
    center = np.median(anchor[measured_torso],axis=0) if measured_torso.any() else np.zeros(2)
    display = (points-np.where(torso[:,None],anchor,center)[:,None])/scale
    # Stabilize only the drawing. Keep arm vectors and shoulder rotation intact.
    shoulders = valid[:, 0] & valid[:, 3]
    midpoint = (display[:, 0] + display[:, 3]) / 2
    if shoulders.any():
        # Estimate the center from one shoulder while its partner is occluded.
        for index in (0, 3):
            offset = np.median(display[shoulders, index] - midpoint[shoulders], axis=0)
            single = valid[:, index] & ~shoulders
            midpoint[single] = display[single, index] - offset
        anchored = valid[:, 0] | valid[:, 3]
        display[anchored] += (np.array([0., -1.]) - midpoint[anchored])[:, None]
    # Level the clavicle line without rotating either upper arm or forearm.
    for shoulder in (0, 3):
        visible = valid[:, shoulder]
        lift = -1. - display[visible, shoulder, 1]
        display[visible, shoulder:shoulder + 3, 1] += lift[:, None]
    # Neutral drawing anchors shared by expert and user.
    display[:, 6:9] = [[-.3, 0.], [.3, 0.], [0., -1.4]]
    return display


def fill_camera_gaps(clip, times, points, valid, interpolated, held):
    """Bridge short dropouts from source observations before centering the display."""
    from scipy.interpolate import PchipInterpolator

    offsets = clip.times - clip.times[0]
    for joint in range(valid.shape[1]):
        missing = ~valid[:, joint]
        if not missing.any():
            continue
        source = clip.points[:, joint]
        known = clip.valid[:, joint] & np.isfinite(source).all(axis=1)
        if not known.any():
            continue
        source_times, source_points = offsets[known], source[known]
        after = np.searchsorted(source_times, times, side='right')
        left = np.maximum(after - 1, 0)
        right = np.minimum(after, len(source_times) - 1)
        span = source_times[right] - source_times[left]
        bridge = missing & (left < right) & (span <= MAX_CAMERA_DISPLAY_GAP_S)
        if bridge.any():
            curve = PchipInterpolator(source_times, source_points, axis=0, extrapolate=False)
            points[bridge, joint] = curve(times[bridge])
            valid[bridge, joint] = True
            interpolated[bridge] = True

        # Hold very briefly when there is no close pair of observations.
        hold = missing & ~bridge & (np.abs(times - source_times[left]) <= MAX_CAMERA_HOLD_S)
        points[hold, joint] = source_points[left[hold]]
        valid[hold, joint] = True
        held[hold] = True


def clip_payload(clip):
    times, points, observed = sample_clip(clip)
    valid = observed.copy()
    interpolated = np.zeros(len(times), dtype=bool)
    held = np.zeros(len(times), dtype=bool)
    if clip.mode == 'imu' and valid.any():
        blank = ~valid.any(axis=1)
        for first, last in np.flatnonzero(np.diff(blank, prepend=False, append=False)).reshape(-1, 2):
            if first > 0 and last < len(times):
                span = times[last] - times[first-1]
                common = valid[first-1] & valid[last]
                if common.any():
                    reconstructed = smpl_gap_landmarks(clip, times[first:last])
                    if reconstructed is None and span <= MAX_LINEAR_DISPLAY_GAP_S:
                        # Older takes may only have saved joint positions.
                        fraction = (times[first:last] - times[first-1]) / span
                        reconstructed = points[first-1] + fraction[:, None, None] * (points[last] - points[first-1])
                    if reconstructed is not None:
                        points[first:last] = reconstructed
                        valid[first:last] = common
                        interpolated[first:last] = True
                        continue
            anchor = first-1 if first else last
            points[first:last] = points[anchor]
            valid[first:last] = valid[anchor]
            held[first:last] = True
    elif clip.mode in ('mono', 'stereo'):
        fill_camera_gaps(clip, times, points, valid, interpolated, held)
    points = display_points(clip, points, valid, observed)
    valid[:, 6:9] |= valid[:, :6].any(axis=1)[:, None]
    frames = [[point.round(4).tolist() if good else None for point,good in zip(frame,mask)]
              for frame,mask in zip(points,valid)]
    return dict(label=clip.label, saved_name=clip.saved_name, duration_s=round(float(times[-1]),2),
                frames=frames, interpolated_frames=interpolated.tolist(), held_frames=held.tolist(),
                local_rotations_saved=clip.local_rotations is not None)


def direction_cue(vector, subject):
    axis = np.argmax(np.abs(vector))
    positive = vector[axis] > 0
    direction, word = (
        (('left', '왼쪽으로'), ('right', '오른쪽으로')),
        (('up', '위로'), ('down', '아래로')),
        (('forward', '앞으로'), ('back', '뒤로')),
    )[axis][0 if positive else 1]
    return dict(direction=direction, instruction=f'{subject} {word}')


def correction_cue(joint, difference, direction_error, upper_delta, wrist_delta, tolerance):
    angle_limit, direction_limit, wrist_limit = tolerance
    if joint == 2 and np.linalg.norm(wrist_delta) >= wrist_limit:
        return direction_cue(wrist_delta, '손목을')
    if joint == 1 and abs(difference) >= angle_limit:
        if difference < 0:
            return dict(direction='bend', instruction='팔꿈치를 더 굽히기')
        return dict(direction='extend', instruction='팔꿈치를 더 펴기')
    if joint == 0:
        if abs(difference) >= angle_limit:
            if difference < 0:
                return dict(direction='up', instruction='팔을 더 올리기')
            return dict(direction='down', instruction='팔을 조금 내리기')
        if direction_error >= direction_limit:
            return direction_cue(upper_delta, '팔을')
    return dict(direction='hold', instruction='자세 유지')


def matching_features(angles, body, points, valid, times):
    # Shoulder-relative wrist travel remains observable when a hip or elbow is hidden.
    segments = points[:, [1, 2, 4, 5]] - points[:, [0, 0, 3, 3]]
    observed = valid[:, [1, 2, 4, 5]] & valid[:, [0, 0, 3, 3]]
    upper_lengths = np.linalg.norm(segments[:, ::2], axis=-1)[observed[:, ::2]]
    upper_lengths = upper_lengths[np.isfinite(upper_lengths) & (upper_lengths > 1e-6)]
    scale = np.median(upper_lengths) if upper_lengths.size else 1.
    travel = np.where(observed[..., None], segments / max(scale, 1e-6), np.nan)
    bones = body[:, [1, 2, 4, 5]] - body[:, [0, 1, 3, 4]]
    directions = np.where(np.linalg.norm(bones, axis=-1, keepdims=True) > 1e-6,
                          normalized(bones), np.nan)
    pose = np.column_stack((angles / 90., directions.reshape(len(body), -1)))
    phase = np.column_stack((angles / 90., travel.reshape(len(body), -1)))
    for channel in phase.T:
        known = np.flatnonzero(np.isfinite(channel))
        if len(known) < 3:
            channel[:] = np.nan
            continue
        for left, right in zip(known[:-1], known[1:]):
            if right > left + 1 and times[right] - times[left] <= .7:
                channel[left:right] = np.interp(times[left:right], times[[left, right]], channel[[left, right]])
        low, high = np.percentile(channel[known], (10, 90))
        channel -= (low + high) / 2
        channel /= max(high - low, .4)
    phase = np.clip(phase, -1.5, 1.5)
    # The same wrist position occurs on both the outward and return strokes.
    radius = max(1, round(.15 / (times[1] - times[0])))
    indices = np.arange(len(times))
    before = phase[np.maximum(0, indices - radius)]
    after = phase[np.minimum(len(times) - 1, indices + radius)]
    change = np.where(np.isfinite(phase), np.clip(after - before, -.5, .5), np.nan)
    return np.column_stack((pose * .55, phase, change))


def match_pose_frames(expert, user):
    """Map each user grid point to an expert grid point with monotone DTW."""
    difference = expert[:, None, :] - user[None, :, :]
    shared = np.isfinite(difference).sum(axis=-1)
    distance = np.nansum(difference ** 2, axis=-1) / np.maximum(shared, 1)
    # A partially visible arm can still establish timing. Completely blank pairs
    # follow the time prior instead of looking like a perfect pose match.
    distance[shared == 0] = .08
    count = len(user)
    band = round(.4 * (count - 1))
    indices = np.arange(count)
    distance += .003 * ((indices[:, None] - indices[None, :]) / band) ** 2

    total = np.full((count + 1, count + 1), np.inf)
    total[0, 0] = 0.
    steps = np.zeros((count, count), dtype=np.uint8)
    for i in range(count):
        for j in range(max(0, i - band), min(count, i + band + 1)):
            previous = (total[i, j], total[i, j + 1] + .002, total[i + 1, j] + .002)
            step = min(range(3), key=previous.__getitem__)
            steps[i, j] = step
            total[i + 1, j + 1] = distance[i, j] + previous[step]

    first = np.empty(count, dtype=int)
    last = np.full(count, -1, dtype=int)
    i = j = count - 1
    while i >= 0 and j >= 0:
        first[j] = i
        last[j] = max(last[j], i)
        step = steps[i, j]
        i -= step != 2
        j -= step != 1
    return (first + last) // 2


def review_intervals(times, cues, errors, expert_frames):
    directions = np.array([cue['direction'] if cue else '' for cue in cues])
    edges = np.flatnonzero(np.r_[True, directions[1:] != directions[:-1], True])
    strongest = {}
    for first, last in zip(edges[:-1], edges[1:]):
        if directions[first] in ('', 'hold') or times[last-1] - times[first] < .25:
            continue
        if np.unique(expert_frames[first:last]).size < 3:
            continue
        local = errors[first:last]
        percentile = np.percentile(local, 90)
        direction = directions[first]
        if direction not in strongest or percentile > strongest[direction][0]:
            frame = int(first + np.argmin(np.abs(local - percentile)))
            strongest[direction] = percentile, dict(start_s=round(float(times[first]),2),
                                         end_s=round(float(times[last-1]),2),
                                         frame=frame, instruction=cues[frame]['instruction'])
    return [entry for _, entry in strongest.values()]


def raised_hand_review(expert, user, expert_frames, ep, ev, up, uv, times, threshold):
    """Compare observed wrist height above its own shoulder in the replay projection."""
    expert_view = display_points(expert, ep, ev, ev)[expert_frames]
    user_view = display_points(user, up, uv, uv)
    entries = []
    for shoulder, side in ((0, '왼손'), (3, '오른손')):
        wrist = shoulder + 2
        known = ev[expert_frames][:, [shoulder, wrist]].all(1) & uv[:, [shoulder, wrist]].all(1)
        eh = expert_view[:, shoulder, 1] - expert_view[:, wrist, 1]
        uh = user_view[:, shoulder, 1] - user_view[:, wrist, 1]
        delta = eh - uh
        for sign, cue in ((1, '더 높이 들기'), (-1, '조금 낮추기')):
            active = (np.maximum(eh, uh) > 0) & (sign * delta >= threshold)
            hits = np.flatnonzero(known & active)
            best = None
            for group in np.split(hits, np.where((np.diff(times[hits]) > .30) |
                    (np.diff(np.cumsum(known & ~active)[hits]) > 0))[0] + 1):
                if len(group) < 3 or len(np.unique(expert_frames[group])) < 3:
                    continue
                if times[group[-1]] - times[group[0]] < .25:
                    continue
                magnitude = sign * delta[group]
                score = np.percentile(magnitude, 90)
                if best is None or score > best[0]:
                    frame = int(group[np.argmin(abs(magnitude - score))])
                    best = score, dict(landmark=wrist, name=side+' 높이', instruction=cue,
                                       start_s=round(float(times[group[0]]), 2),
                                       end_s=round(float(times[group[-1]]), 2), frame=frame)
            if best:
                entries.append(best[1])
    return entries


def compare(expert: Clip, user: Clip, *, feedback_level='strict', match_timing=False):
    tolerance = FEEDBACK_TOLERANCES[feedback_level]
    if expert.mode!=user.mode or expert.signature!=user.signature:
        raise ValueError('같은 입력 모드와 보정 설정으로 기록한 동작끼리 비교할 수 있습니다.')
    et, ep, ev = sample_clip(expert)
    ut, up, uv = sample_clip(user)
    a, b = angles_of(ep,ev), angles_of(up,uv)
    expert_body, expert_torso_length = torso_coordinates(ep, ev)
    user_body, _ = torso_coordinates(up, uv)
    expert_frames = np.arange(len(ut))
    if match_timing:
        expert_points, user_points = (expert_body, user_body) if expert.mode == 'imu' else (ep, up)
        expert_frames = match_pose_frames(
            matching_features(a, expert_body, expert_points, ev, et),
            matching_features(b, user_body, user_points, uv, ut),
        )
        a = a[expert_frames]
        expert_body = expert_body[expert_frames]
    wrist_delta = expert_body[:, [2, 5]] - user_body[:, [2, 5]]
    wrist_distances = np.linalg.norm(wrist_delta, axis=-1)
    wrist_unit = 'torso'
    if expert.mode in ('imu', 'stereo'):
        # The IMU template is in meters, while stereo reconstruction is in millimeters.
        wrist_distances *= expert_torso_length * (100 if expert.mode == 'imu' else .1)
        wrist_unit = 'cm'
    first = expert_body[:, [1, 4]] - expert_body[:, [0, 3]]
    second = user_body[:, [1, 4]] - user_body[:, [0, 3]]
    upper_delta = normalized(first) - normalized(second)
    observed = (np.linalg.norm(first, axis=-1) > 1e-6) & (np.linalg.norm(second, axis=-1) > 1e-6)
    direction_errors = np.where(observed, angle(first, second), np.nan)
    rows = []
    review = raised_hand_review(expert, user, expert_frames, ep, ev, up, uv, ut, tolerance[2])
    for landmark, name in FEEDBACK:
        side, joint = divmod(landmark, 3)
        is_wrist = joint == 2
        index = 2 * side + joint
        diff = wrist_distances[:, side] if is_wrist else b[:, index] - a[:, index]
        observed = np.flatnonzero(np.isfinite(diff))
        cues = [None] * SAMPLE_COUNT
        for frame in observed:
            cues[frame] = correction_cue(joint, diff[frame], direction_errors[frame, side],
                                         upper_delta[frame, side], wrist_delta[frame, side], tolerance)
        row = dict(landmark=landmark, name=name, used_frames=len(observed), cues=cues)
        full_error = np.abs(diff)
        if joint == 0:
            full_error = np.fmax(full_error, direction_errors[:, side])
        for interval in review_intervals(ut, cues, full_error, expert_frames):
            frame = interval['frame']
            if joint != 2 and abs(diff[frame]) >= tolerance[0]:
                # Describe the measured difference at the frame opened by this card.
                if joint == 1:
                    difference = '더 굽혀져' if diff[frame] > 0 else '덜 굽혀져'
                else:
                    difference = '더 올라가' if diff[frame] > 0 else '덜 올라가'
                interval['instruction'] = (f"전문가보다 약 {abs(diff[frame]):.0f}° {difference} 있어요. "
                                           + interval['instruction'])
            review.append(dict(landmark=landmark, name=name, **interval))
        if np.unique(expert_frames[observed]).size >= MIN_COMPARABLE_SAMPLES:
            # P90 avoids selecting an isolated spike. The example is the actual
            # frame nearest this error, so the slider and cue agree.
            magnitude = np.abs(diff[observed])
            selection = full_error[observed]
            p90 = np.percentile(selection,90)
            frame = int(observed[np.argmin(np.abs(selection-p90))])
            metric_precision = 2 if is_wrist and wrist_unit == 'torso' else 1
            row.update(mean=round(float(magnitude.mean()),metric_precision), example_frame=frame,
                       p90=round(float(p90),1), user_s=round(float(ut[frame]),2),
                       expert_s=round(float(et[expert_frames[frame]]),2))
            if is_wrist:
                row.update(example_difference=round(float(diff[frame]), metric_precision), unit=wrist_unit)
            else:
                row.update(expected=round(float(a[frame, index]),1), actual=round(float(b[frame, index]),1),
                           signed=round(float(diff[frame]),1))
            row.update(cues[frame])
        if ep.shape[-1] == 3 and joint == 0:
            values = direction_errors[:, side]
            if np.unique(expert_frames[np.isfinite(values)]).size >= MIN_COMPARABLE_SAMPLES:
                row['direction_mean'] = round(float(np.nanmean(values)),1)
        rows.append(row)
    return dict(rows=rows, sample_count=SAMPLE_COUNT, expert_frames=expert_frames.tolist(),
                review=sorted(review, key=lambda entry: entry['start_s']))
