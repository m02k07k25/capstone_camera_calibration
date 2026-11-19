"""Capture or import a take for each of the demo's three independent input modes."""
from __future__ import annotations

import base64
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import queue
import shutil
import sys
import threading
import time

import numpy as np

from .motion import Clip

ML = Path(__file__).resolve().parents[2]
PROJECT = next((path for path in (ML,*ML.parents) if (path/'collection'/'record.py').is_file()), ML)
if str(PROJECT) not in sys.path:
    sys.path.append(str(PROJECT))
SESSION_DIR = PROJECT/'data/sessions'
IMU_MODEL = ML/'outputs/models/imu_fixed_demo_real42.pt'
IMU_CALIBRATION = PROJECT/'config/common_mount_calibration.json'
CONFIG = PROJECT/'config/collection.json'
CAMERA_MODEL = PROJECT/'models/weights/yolo26n-pose.pt'
SMPL_DRAW = [16,18,20,17,19,21,1,2,15]
COCO_DRAW = [5,7,9,6,8,10,11,12,0]
PREAMBLE = 3.


@lru_cache(maxsize=8)
def file_digest(path, revision):
    with open(path, 'rb') as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def file_revision(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


def digest(path: Path) -> str:
    return file_digest(str(path.resolve()), file_revision(path))


@lru_cache(maxsize=2)
def load_imu_model(path, revision):
    import torch
    from capstone_imu.core.imu_smpl24 import load_model_checkpoint
    return load_model_checkpoint(path, torch.device('cpu'))


@lru_cache(maxsize=2)
def load_camera_model(path, revision):
    from models.runtime import load_model
    return load_model(Path(path))


def configure_cpu():
    import cv2
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(2)


@lru_cache(maxsize=3)
def prepared_imu_input(session, source_revision, calibration_path, calibration_revision, preamble_s=None):
    """Keep preprocessed inputs for a few recent takes, keyed by raw/calibration revisions."""
    from capstone_imu.real.multisession_prepare import SMPL_AXES, MAPPING, load_imu_streams, prepare_imu_inputs

    cal = json.loads(calibration_path.read_text(encoding='utf-8'))
    if cal['mapping']!=MAPPING or cal['sensor_joint_indices']!=[16,18,18,17,19,19,0,9]:
        raise ValueError('전완 끝에 1·4번 센서를 붙인 현재 모델의 IMU 보정 파일이 필요합니다.')
    mounts = {name:np.asarray(sensor['R_bone_to_sensor']) for name,sensor in cal['sensors'].items()}
    ups = {name:np.asarray(sensor['reference_up_sensor']) for name,sensor in cal['sensors'].items()}
    axes = {**SMPL_AXES,'left_hand':(18,20),'right_hand':(19,21)}
    streams = load_imu_streams(session, preamble_s=preamble_s, reference_ups=ups)
    q, features, _, coverage, *_ = prepare_imu_inputs(streams,mounts,ups,axes)
    return q, features, coverage.all(axis=1)


def imu_clip(session, start, end, settings, status, *, preamble_s=None):
    import torch
    from capstone_imu.core.imu_smpl24 import forward_kinematics, rest_joints_to_offsets
    from capstone_imu.inference.predictor import predict_sequence
    from capstone_imu.real.quality import InitialStaticError, contiguous_ranges
    from capstone_imu.real.smpl_template import SMPL_NEUTRAL_REST_JOINTS

    calibration_path = Path(settings['imu_calibration']).resolve()
    calibration_revision = digest(calibration_path)
    source_revision = tuple(file_revision(session/name) for name in ('session.json','imu_raw.csv'))
    status('초기 차렷 자세와 IMU 신호를 보정 중입니다.')
    try:
        q, features, valid = prepared_imu_input(session.resolve(), source_revision, calibration_path,
                                               calibration_revision, preamble_s)
    except InitialStaticError as exc:
        raise ValueError('녹화 시작 부분에서 IMU 기준 자세를 찾지 못했습니다. '
                         '동기화 대기부터 첫 3초 동안 양팔을 내린 채 차렷을 유지하고 다시 녹화하세요.') from exc
    keep = (q>=start) & (q<end)
    q, features, valid = q[keep], features[keep], valid[keep]
    model_path = Path(settings['imu_model'])
    revision = digest(model_path)
    model, checkpoint = load_imu_model(str(model_path.resolve()),revision)
    rotations = np.broadcast_to(np.eye(3,dtype=np.float32),(len(q),24,3,3)).copy()
    observed = np.zeros(len(q),bool)
    status('IMU 신호로 관절 자세를 계산 중입니다.')
    for a,b in contiguous_ranges(valid):
        if b-a>=50:
            rotations[a:b] = predict_sequence(model,features[a:b],checkpoint,torch.device('cpu'),125)
            observed[a:b] = True
    if not observed.any():
        raise ValueError('선택 구간에 8개 IMU가 1초 이상 함께 수신된 부분이 없습니다.')
    offsets = rest_joints_to_offsets(torch.from_numpy(SMPL_NEUTRAL_REST_JOINTS))
    points = forward_kinematics(torch.from_numpy(rotations),offsets).numpy()[:,SMPL_DRAW]
    return Clip('imu',revision+calibration_revision,session.name,q,points,
                np.repeat(observed[:,None],len(SMPL_DRAW),axis=1),rotations)


@lru_cache(maxsize=3)
def camera_pose_cache(session, mode, source_revision, model_revision):
    return OrderedDict()


def camera_clip(session, start, end, mode, settings, status, calibration_path=None):
    from camera.pose_estimation import result_payload
    from camera.stereo_pose import load_stereo_calibration, payload_to_arrays, triangulate_keypoints
    from collection.process import VideoReader, frame_rows, pair_frames, session_calibration

    meta = json.loads((session/'session.json').read_text(encoding='utf-8'))
    stereo = mode=='stereo'
    a = frame_rows(session/'camera_a_frames.csv')
    if not a:
        raise ValueError('카메라 A 영상에 프레임이 없습니다.')
    origin = meta.get('start_monotonic_ns') or a[0]['grab_end_ns']
    if 'clock' not in meta and str(meta.get('session_id', '')).startswith('camera_'):
        # Older camera-only demo takes could record the start on a different PC clock.
        origin = a[0]['grab_start_ns']
    projection = None
    if stereo:
        if calibration_path is None and meta.get('demo_stereo_sha256'):
            calibration_path = session/'stereo.npz'
            if digest(calibration_path)!=meta['demo_stereo_sha256']:
                raise ValueError('기록 당시 스테레오 보정 파일과 다릅니다.')
        calibration_path = calibration_path or session_calibration(session,meta)
        projection = load_stereo_calibration(calibration_path)
        pairs = pair_frames(a,frame_rows(session/'camera_b_frames.csv'),22_000_000)
    else:
        pairs = ((row,) for row in a)
    selected = []
    last = -np.inf
    for pair in pairs:
        t = (sum(p['grab_end_ns'] for p in pair)/len(pair)-origin)*1e-9
        if start <= t < end and t-last >= .095:
            selected.append((t,pair))
            last = t
    if len(selected) < 9:
        observed = '동기화된 카메라 쌍' if stereo else '카메라 A 프레임'
        raise ValueError(f'선택 구간({start:g}~{end:g}초)에 {observed}이 부족합니다. '
                         f'분석에 사용할 수 있는 프레임 {len(selected)}개 (최소 9개).')
    path = Path(settings['camera_model'])
    model_revision = digest(path)
    revision = model_revision
    if projection is not None:
        revision += digest(calibration_path)+'-960-12'
    cameras = 'ab' if stereo else 'a'
    source_revision = tuple(file_revision(session/f'camera_{name}{suffix}') for name in cameras
                            for suffix in ('.avi', '_frames.csv'))
    cached = camera_pose_cache(session.resolve(), mode, source_revision, revision)
    readers, times, points, valid = [], [], [], []
    model = None
    try:
        for index,(t,pair) in enumerate(selected):
            key = tuple(row['video_frame_index'] for row in pair)
            if key not in cached:
                if model is None:
                    model = load_camera_model(str(path.resolve()),model_revision)
                    for name in cameras:
                        readers.append(VideoReader(session/f'camera_{name}.avi'))
                images = [reader.frame(frame) for reader,frame in zip(readers,key)]
                if projection is not None and any(img.shape[1::-1]!=projection.image_size for img in images):
                    raise ValueError('카메라 영상 해상도가 스테레오 보정 파일과 다릅니다.')
                results = model.predict(images, imgsz=960 if stereo else 640, conf=.35, max_det=2,
                                        device='cpu',verbose=False)
                payloads = [result_payload(result,image) for result,image in zip(results,images)]
                if stereo:
                    reconstructed = triangulate_keypoints(*payloads,projection,.50,12.)
                    joints, confidence = reconstructed['points_3d'], reconstructed['valid']
                else:
                    joints, scores = payload_to_arrays(payloads[0])
                    confidence = (scores>=.50) & np.isfinite(joints).all(1)
                cached[key] = (joints[COCO_DRAW], confidence[COCO_DRAW])
                if len(cached) > 1024:
                    cached.popitem(last=False)
            else:
                cached.move_to_end(key)
            pose, observed = cached[key]
            times.append(t)
            points.append(pose)
            valid.append(observed)
            if index%5==0 or index==len(selected)-1:
                status(f'카메라 자세 계산 중 · {index+1}/{len(selected)} 프레임')
    finally:
        for reader in readers:
            reader.capture.release()
    valid = np.stack(valid)
    if not valid[:,[0,1,3,4]].all(1).any():
        raise ValueError('팔을 충분히 찾지 못했습니다. 상체와 양팔이 화면에 보이는 구간을 선택하세요.')
    return Clip(mode,revision,session.name,np.asarray(times),np.stack(points),valid)


def record_camera_session(config, mode, duration, directory, status, stop, calibration_path):
    import cv2
    from camera.calibration.camera_io import resize_preview, side_by_side
    from camera.stereo_pose import load_stereo_calibration
    from collection.record import CameraRecorder
    from config.settings import write_json

    config = deepcopy(config)
    if mode=='stereo':
        expected_w,expected_h = load_stereo_calibration(calibration_path).image_size
        if (config['width'],config['height'])!=(expected_w,expected_h):
            raise ValueError(f'설정의 카메라 해상도를 보정 파일과 맞추세요 ({expected_w}×{expected_h}).')
    directory.mkdir(parents=True,exist_ok=False)
    recording, stopping, errors = threading.Event(), threading.Event(), queue.Queue()
    cameras = [CameraRecorder(name,config,directory,recording,stopping,errors)
               for name in ('ab' if mode=='stereo' else 'a')]
    started = None
    try:
        for camera in cameras:
            camera.open()
            camera.start()
        deadline = time.monotonic()+8.
        while not all(camera.ready.is_set() for camera in cameras):
            if stopping.is_set() or stop.wait(.05) or time.monotonic()>=deadline:
                raise RuntimeError('카메라 준비가 끝나지 않았습니다.')
        started = time.perf_counter_ns()
        for camera in cameras:
            camera.start_ns = started
        recording.set()
        while not stop.wait(.12) and not stopping.is_set():
            elapsed = (time.perf_counter_ns()-started)*1e-9
            if elapsed>=duration:
                break
            frames = [camera.snapshot()[1] for camera in cameras]
            preview = None
            if all(frame is not None for frame in frames):
                small = [resize_preview(cv2.flip(frame, 1),480 if len(frames)==1 else 245,235) for frame in frames]
                image = small[0] if len(small)==1 else side_by_side(*small)
                ok,jpeg = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,68])
                if ok:
                    preview = base64.b64encode(jpeg).decode('ascii')
            status(recording_status(elapsed,duration),preview)
    finally:
        stopping.set()
        for camera in cameras:
            camera.close()
    if not errors.empty():
        raise RuntimeError(errors.get())
    if stop.is_set():
        raise InterruptedError('기록을 취소했습니다.')
    metadata = dict(session_id=directory.name,camera_mode=mode,
                    start_monotonic_ns=started, camera_names=[c.name for c in cameras],
                    clock='host time.perf_counter_ns')
    if calibration_path is not None:
        preserved = directory/'stereo.npz'
        shutil.copyfile(calibration_path,preserved)
        metadata['demo_stereo_sha256'] = digest(preserved)
    write_json(directory/'session.json',metadata)
    return directory


def recording_status(elapsed, duration):
    if elapsed<PREAMBLE:
        return f'차렷 유지 · {max(1,int(np.ceil(PREAMBLE-elapsed)))}초 뒤 동작 시작'
    return f'동작 기록 중 · {max(0., duration-elapsed):.1f}초 남음'


def collection_config(settings, raw_directory):
    from config.settings import load_config

    config = load_config(CONFIG)
    config['gateway']['port'] = settings['serial_port']
    config['cameras'].update(a=settings['camera_a'], b=settings['camera_b'],
                             backend=settings['camera_backend'], width=settings['stereo_width'],
                             height=settings['stereo_height'])
    if config['cameras']['a'] == config['cameras']['b']:
        raise ValueError('서로 다른 카메라 번호 두 개를 지정하세요.')
    config['output_directory'] = str(raw_directory.resolve())
    return config


def check_collection(settings, raw_directory, on_progress, stop):
    from collection.calibrate import validate_calibration
    from collection.preview import preview_devices

    config = collection_config(settings, raw_directory)
    try:
        manifest, _ = validate_calibration(config, CONFIG)
        calibration = dict(valid=True, created_utc=manifest.get('created_utc'))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        calibration = dict(valid=False, error=str(exc))
    on_progress(dict(calibration=calibration))
    preview_devices(config, CONFIG, stop, on_progress, required_nodes=8, allow_missing_cameras=True)


def collect_session(settings, raw_directory, duration, on_progress, stop):
    from collection.record import record

    config = collection_config(settings, raw_directory)
    return record(config, CONFIG, duration=duration, preview=False,
                  required_nodes=8, stop_event=stop, on_progress=on_progress)


def live_clip(mode, settings, raw_directory, status, stop):
    from config.settings import load_config
    from collection.record import record
    from collection.calibrate import validate_calibration

    config = load_config(CONFIG)
    duration = settings['duration_s']+PREAMBLE
    if mode=='imu':
        config['gateway']['port'] = settings['serial_port']
        config['output_directory'] = str(raw_directory.resolve())

        def report(event):
            if event['phase']=='recording':
                status(recording_status(event['elapsed'],duration))
            elif event['phase']=='warmup':
                status(f"차렷으로 대기 · IMU 동기화 {len(event['ready_nodes'])}/8")

        session = record(config,CONFIG,duration=duration,preview=False,imu_only=True,stop_event=stop,on_progress=report)
        if stop.is_set():
            raise InterruptedError('기록을 취소했습니다.')
        return imu_clip(session,PREAMBLE,duration,settings,status,preamble_s=PREAMBLE)

    camera = config['cameras']
    camera.update(a=settings['camera_a'],b=settings['camera_b'],backend=settings['camera_backend'])
    calibration = None
    if mode=='stereo':
        if camera['a']==camera['b']:
            raise ValueError('서로 다른 카메라 번호 두 개를 지정하세요.')
        camera.update(width=settings['stereo_width'],height=settings['stereo_height'])
        calibration = (Path(settings['stereo_calibration']) if settings['stereo_calibration']
                       else validate_calibration(config,CONFIG)[1]['stereo.npz'])
    else:
        camera.update(width=settings['mono_width'],height=settings['mono_height'])
    session = raw_directory/datetime.now().strftime('camera_%Y%m%d_%H%M%S_%f')
    status('카메라 연결을 확인 중입니다. 양팔이 화면에 보이게 서세요.')
    record_camera_session(camera,mode,duration,session,status,stop,calibration)
    return camera_clip(session,PREAMBLE,duration,mode,settings,status)
