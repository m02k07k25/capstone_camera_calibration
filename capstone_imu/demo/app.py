"""Serve the coaching demo on the laptop's loopback address."""
from __future__ import annotations

import argparse
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import threading
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser

import numpy as np

from .capture import (ML, CONFIG, SESSION_DIR, IMU_MODEL, IMU_CALIBRATION, CAMERA_MODEL, PREAMBLE,
                      check_collection, collect_session, configure_cpu, imu_clip, camera_clip, live_clip)
from .motion import Clip, FEEDBACK_TOLERANCES, align_motion_start, clip_payload, compare
from config.settings import load_config, write_json

ASSETS = Path(__file__).with_name('web')
MODES = {'imu', 'mono', 'stereo'}
ROLES = {'expert', 'user'}
RECORD_ID = re.compile(r'[0-9a-f]{32}')
LEGACY_RECORDING_ID = '0' * 32
STATIC_FILES = {
    '/': ('index.html','text/html; charset=utf-8'),
    '/settings': ('settings.html','text/html; charset=utf-8'),
    '/ui.css': ('ui.css','text/css; charset=utf-8'),
    '/ui.js': ('ui.js','text/javascript; charset=utf-8'),
    '/settings.js': ('settings.js','text/javascript; charset=utf-8'),
}


def defaults():
    config = load_config(CONFIG)
    cams = config['cameras']
    return dict(duration_s=8., serial_port=config['gateway']['port'],
        feedback_level='relaxed', stereo_comparison_range='full',
        camera_a=cams['a'],camera_b=cams['b'],camera_backend=cams['backend'] if sys.platform=='win32' else 'auto',
        mono_width=640,mono_height=480,stereo_width=cams['width'],stereo_height=cams['height'],
        stereo_calibration='',camera_model=str(CAMERA_MODEL),
        imu_model=str(IMU_MODEL),imu_calibration=str(IMU_CALIBRATION))


def validate_settings(data):
    expected = defaults()
    if set(data)!=set(expected):
        raise ValueError('설정 항목이 올바르지 않습니다.')
    for key, value in data.items():
        if key=='duration_s':
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not 3<=value<=25:
                raise ValueError('동작 기록 길이는 3~25초로 지정하세요.')
        elif isinstance(expected[key],int):
            lower = 0 if key in ('camera_a','camera_b') else 160
            if type(value) is not int or not lower<=value<=4096:
                raise ValueError(f'장치 번호 또는 해상도가 잘못되었습니다: {key}')
        elif not isinstance(value,str) or (not value.strip() and key!='stereo_calibration') or len(value)>4096:
            raise ValueError(f'설정값이 비어 있거나 잘못되었습니다: {key}')
    if data['feedback_level'] not in FEEDBACK_TOLERANCES:
        raise ValueError('피드백 민감도를 확인하세요.')
    if data['stereo_comparison_range'] not in ('full', 'aligned'):
        raise ValueError('카메라 2대 비교 구간을 확인하세요.')
    if data['camera_backend'] not in ('auto','dshow','msmf'):
        raise ValueError('카메라 연결 방식을 확인하세요.')
    return data


def validate_interval(start, end):
    if (any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in (start, end)) or not 0 <= start < end <= 600 or not 1 <= end-start <= 25):
        raise ValueError('세션의 1~25초 구간을 지정하세요.')


def resolve_session(sessions, name):
    if not isinstance(name, str):
        raise ValueError('사용 가능한 세션을 선택하세요.')
    session = sessions.get(name) or sessions.get(f'collected:{name}') or sessions.get(f'demo:{name}')
    if session is not None:
        return session
    source, separator, relative = name.partition(':')
    if separator:
        # If a session moved folders, keep the reference when its name is unambiguous.
        matches = [path for key, path in sessions.items()
                   if key.startswith(f'{source}:') and path.name == PurePosixPath(relative).name]
        if len(matches) == 1:
            return matches[0]
    raise ValueError('사용 가능한 세션을 선택하세요.')


class Demo:
    def __init__(self, directory, sessions, recordings=None):
        self.directory = directory
        self.sessions = sessions
        self.raw_recordings = recordings if recordings is not None else sessions.parent/'demo_recordings'
        directory.mkdir(parents=True,exist_ok=True)
        self.list_directory = directory/'lists'
        self.list_directory.mkdir(exist_ok=True)
        self.settings_path = directory/'settings.json'
        user_settings = json.loads(self.settings_path.read_text(encoding='utf-8')) if self.settings_path.exists() else {}
        version = user_settings.pop('settings_version', 1)
        legacy_model = IMU_MODEL.with_name('imu_fixed_demo_real42.pt')
        if version == 1 and Path(user_settings.get('imu_model', '')).resolve() == legacy_model.resolve():
            user_settings['imu_model'] = str(IMU_MODEL)
        self.settings = validate_settings({**defaults(),**user_settings})
        self.lock = threading.Lock()
        self.job = dict(running=False, message='', revision=0)
        self.collection = dict(phase='idle', missing_nodes=None, session=None, cameras=[None,None],
                               calibration=None, device_error='')
        self.collection_duration = None
        self.stop = threading.Event()
        self.worker = None
        for mode in MODES:
            self.preserve_legacy_recording(mode, 'user')

    def path(self, mode, role):
        return self.directory/f'{mode}_{role}.npz'

    def recording_directory(self, mode, role):
        return self.directory / ('experts' if role == 'expert' else 'users') / mode

    def recordings(self, mode, role):
        recordings = []
        for path in self.recording_directory(mode, role).glob('*.npz'):
            if RECORD_ID.fullmatch(path.stem):
                with np.load(path, allow_pickle=False) as data:
                    metadata = json.loads(str(data['metadata']))
                label = metadata['label']
                recordings.append(dict(id=path.stem, name=metadata.get('saved_name') or label,
                                       label=label, saved_at=path.stat().st_mtime))
        return sorted(recordings, key=lambda recording: recording['saved_at'], reverse=True)

    def expert_recordings(self, mode):
        return self.recordings(mode, 'expert')

    def select_expert(self, mode, recording_id):
        self.select_recording(mode, 'expert', recording_id)

    def select_user(self, mode, recording_id):
        self.select_recording(mode, 'user', recording_id)

    def select_recording(self, mode, role, recording_id):
        if mode not in MODES or not isinstance(recording_id, str) or not RECORD_ID.fullmatch(recording_id):
            raise ValueError('저장된 기록을 선택하세요.')
        with self.lock:
            if self.job['running']:
                raise ValueError('기록과 분석이 끝난 뒤 저장된 기록을 불러오세요.')
            path = self.recording_directory(mode, role) / f'{recording_id}.npz'
            if not path.is_file():
                raise ValueError('저장된 기록을 찾을 수 없습니다.')
            clip = Clip.load(path)
            self.preserve_legacy_recording(mode, role)
            if role == 'user':
                # Explicitly selecting a user take pairs it with the displayed expert.
                expert = self.path(mode, 'expert')
                clip.list_item = Clip.load(expert).list_item if expert.is_file() else None
            clip.save(self.path(mode, role))
            self.job.update(message=f'「{clip.saved_name}」을 불러왔습니다.', error=None, mode=mode, role=role,
                            revision=self.job['revision']+1)

    def preserve_legacy_recording(self, mode, role):
        archive = self.recording_directory(mode, role)
        legacy = archive / f'{LEGACY_RECORDING_ID}.npz'
        active = self.path(mode, role)
        if active.is_file() and not legacy.exists():
            previous = Clip.load(active)
            if previous.saved_name is None and (role == 'user' or previous.list_item is None):
                archive.mkdir(parents=True, exist_ok=True)
                previous.saved_name = previous.label
                previous.save(legacy)

    def save_recording(self, mode, role, clip, save_name):
        self.preserve_legacy_recording(mode, role)
        archive = self.recording_directory(mode, role)
        archive.mkdir(parents=True, exist_ok=True)
        clip.saved_name = save_name or clip.label
        clip.save(archive / f'{uuid4().hex}.npz')
        clip.save(self.path(mode, role))

    def demo_recording_roots(self):
        return tuple(dict.fromkeys((self.raw_recordings.resolve(), (self.directory/'recordings').resolve())))

    def sessions_for(self, mode):
        files = {'imu':('imu_raw.csv',), 'mono':('camera_a.avi','camera_a_frames.csv'),
                 'stereo':('camera_a.avi','camera_a_frames.csv','camera_b.avi','camera_b_frames.csv')}[mode]
        sessions = {}
        demo_roots = self.demo_recording_roots()
        roots = [('demo', root) for root in demo_roots] + [('collected', self.sessions)]
        for source, root in roots:
            for metadata in root.rglob('session.json'):
                folder = metadata.parent
                if source == 'collected' and any(folder.resolve().is_relative_to(path) for path in demo_roots):
                    continue
                if folder != root and metadata.is_file() and all((folder/name).is_file() for name in files):
                    relative = folder.relative_to(root).as_posix()
                    sessions.setdefault(f'{source}:{relative}', folder)
        return sessions

    def session_catalog(self, mode):
        entries = []
        for session_id, folder in self.sessions_for(mode).items():
            source, relative = session_id.split(':', 1)
            path = PurePosixPath(relative)
            root = folder.parents[len(path.parts) - 1].name
            entries.append(dict(id=session_id, name=path.name, source=source,
                                folder=path.parent.as_posix() if path.parent.parts else '',
                                folder_label='/'.join((root, *path.parent.parts))))
        return sorted(entries, key=lambda entry: entry['name'], reverse=True)

    def list_path(self, mode, list_id):
        if mode not in MODES or not isinstance(list_id, str) or not RECORD_ID.fullmatch(list_id):
            raise ValueError('저장된 리스트를 선택하세요.')
        return self.list_directory/mode/f'{list_id}.json'

    def list_catalog(self, mode):
        paths = (self.list_directory/mode).glob('*.json')
        return [json.loads(path.read_text(encoding='utf-8'))
                for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)
                if RECORD_ID.fullmatch(path.stem)]

    def save_list(self, mode, name, entries, list_id=None):
        if mode not in MODES:
            raise ValueError('입력 모드가 잘못되었습니다.')
        if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 60
                or any(ord(char) < 32 for char in name)):
            raise ValueError('리스트 이름을 한 줄로 60자 이내로 입력하세요.')
        if not isinstance(entries, list) or not entries:
            raise ValueError('리스트에 세션 구간을 추가하세요.')
        sessions = self.sessions_for(mode)
        items = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError('세션 구간 형식이 잘못되었습니다.')
            session, start, end = (entry.get(key) for key in ('session', 'start', 'end'))
            validate_interval(start, end)
            resolve_session(sessions, session)
            items.append(dict(session=session, start=start, end=end))
        with self.lock:
            path = self.list_path(mode, uuid4().hex if list_id is None else list_id)
            if list_id is not None and not path.is_file():
                raise ValueError('기존 리스트를 찾을 수 없습니다.')
            saved = dict(id=path.stem, name=name.strip(), entries=items)
            write_json(path, saved)
        return saved

    def active_list(self, mode, item):
        if item is None:
            return None
        path = self.list_path(mode, item['id'])
        if not path.is_file():
            return None
        saved = json.loads(path.read_text(encoding='utf-8'))
        index = item['index']
        if index < len(saved['entries']) and saved['entries'][index] == item['entry']:
            return dict(id=saved['id'], name=saved['name'], index=index, count=len(saved['entries']))
        return None

    def state(self, mode):
        files = {role:self.path(mode,role) for role in ROLES}
        clips = {role:Clip.load(path) for role,path in files.items() if path.is_file()}
        item = clips['expert'].list_item if 'expert' in clips else None
        if 'user' in clips and clips['user'].list_item != item:
            del clips['user']
        selected = clips
        aligned = False
        use_alignment = mode == 'stereo' and self.settings['stereo_comparison_range'] == 'aligned'
        if use_alignment and set(clips) == ROLES and clips['expert'].signature == clips['user'].signature:
            candidates = {role: align_motion_start(clip) for role, clip in clips.items()}
            aligned = all(candidates[role] is not clips[role] for role in ROLES)
            if aligned:
                clips = candidates
        payload = {}
        for role, clip in clips.items():
            payload[role] = clip_payload(clip)
            timeline = selected[role].times
            payload[role]['selected_duration_s'] = round(float(timeline[-1] - timeline[0]), 2)
            payload[role]['selected_range_s'] = [round(float(timeline[0]), 2), round(float(timeline[-1]), 2)]
            payload[role]['replay_range_s'] = [round(float(clip.times[0]), 2), round(float(clip.times[-1]), 2)]
        result, warning = None, None
        if set(clips)==ROLES:
            try:
                result = compare(clips['expert'], clips['user'], feedback_level=self.settings['feedback_level'],
                                 match_timing=True)
            except ValueError as error:
                warning = str(error)
        return dict(clips=payload, result=result, warning=warning, experts=self.expert_recordings(mode),
                    active_list=self.active_list(mode, item), aligned=aligned)

    def save_settings(self, data):
        changed = validate_settings(data)
        with self.lock:
            if self.job['running']:
                raise ValueError('기록과 분석이 끝난 뒤 설정을 저장하세요.')
            write_json(self.settings_path,dict(changed, settings_version=2))
            self.settings = changed
            self.job.update(message='설정을 저장했습니다.', error=None, mode=None,
                            revision=self.job['revision']+1)

    def connect_collection(self):
        with self.lock:
            if self.job['running']:
                raise ValueError('다른 기록을 처리 중입니다.')
            self.stop = threading.Event()
            self.collection.update(phase='checking', missing_nodes=None, session=None,
                                   cameras=[None,None], calibration=None, device_error='')
            self.collection_duration = None
            self.job.update(running=True, message='', mode='collect', role='user', error=None, preview=None)
            self.worker = threading.Thread(target=self.run_collection_check,
                                           args=(deepcopy(self.settings), self.stop), daemon=True)
            self.worker.start()

    def begin_collection(self, duration):
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError('수집 시간을 초 단위로 입력하세요.')
        with self.lock:
            if (self.job.get('mode') != 'collect' or not self.job['running']
                    or self.collection['phase'] != 'ready' or self.stop.is_set()):
                raise ValueError('먼저 카메라 2대, IMU 8개와 활성 보정을 확인하세요.')
            self.collection_duration = duration
            self.collection['phase'] = 'starting'
            self.stop.set()
            self.stop = threading.Event()

    def run_collection_check(self, settings, check_stop):
        def progress(event):
            with self.lock:
                if check_stop.is_set() or self.collection['phase'] == 'starting':
                    return
                if 'calibration' in event:
                    self.collection['calibration'] = event['calibration']
                if 'frames' in event:
                    self.collection['cameras'] = [frame is not None for frame in event['frames']]
                if 'ready_nodes' in event:
                    self.collection['missing_nodes'] = sorted(set(range(1,9)) - set(event['ready_nodes']))
                device_errors = [f'{name.upper()} · {message}'
                                 for name, message in sorted(event.get('camera_errors', {}).items())]
                device_errors.append(event.get('gateway_error'))
                self.collection['device_error'] = ' · '.join(filter(None, device_errors))
                ready = (self.collection['cameras'] == [True,True] and self.collection['missing_nodes'] == []
                         and (self.collection['calibration'] or {}).get('valid')
                         and not self.collection['device_error'])
                self.collection['phase'] = 'ready' if ready else 'checking'

        error = None
        try:
            check_collection(settings, self.sessions, progress, check_stop)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        with self.lock:
            duration, record_stop = self.collection_duration, self.stop
            self.collection_duration = None
            if error or duration is None or record_stop.is_set():
                self.collection['missing_nodes'] = None
                self.collection['device_error'] = ''
                self.finish_collection('failed' if error else 'idle', error)
                return
            self.collection.update(phase='opening', cameras=[None,None], missing_nodes=None)
        self.run_collection(duration, settings, record_stop)

    def finish_collection(self, phase, error):
        self.collection.update(phase=phase, cameras=[None,None])
        self.job.update(running=False, error=error, message=error or '',
                        revision=self.job['revision']+1)

    def run_collection(self, duration, settings, stop):
        def progress(event):
            with self.lock:
                self.collection.update(phase=event['phase'], session=Path(event['session']).name)
                if 'ready_nodes' in event:
                    self.collection['missing_nodes'] = sorted(set(range(1,9)) - set(event['ready_nodes']))
                if 'frames' in event:
                    self.collection['cameras'] = [frame is not None for frame in event['frames']]

        error = None
        try:
            session = collect_session(settings, self.sessions, duration, progress, stop)
            metadata = json.loads((session/'session.json').read_text(encoding='utf-8'))
            phase = 'cancelled' if metadata['status'] == 'cancelled' else 'complete'
        except Exception as exc:
            phase = 'failed'
            error = str(exc) or type(exc).__name__
        with self.lock:
            if self.collection['phase'] == 'imu_failure':
                error = '유효한 IMU 신호가 끊겨 수집을 중단했습니다.'
            self.finish_collection(phase, error)

    def begin(self, mode, role, source, name=None, start=None, end=None, save_name=None, list_id=None, item_index=None):
        if mode not in MODES or role not in ROLES or source not in ('live','session','list'):
            raise ValueError('지원하지 않는 입력 모드 또는 기록 종류입니다.')
        if save_name is not None:
            if (role != 'expert' or not isinstance(save_name, str) or len(save_name) > 60
                    or any(ord(char) < 32 for char in save_name)):
                raise ValueError('전문가 기록 이름을 한 줄로 60자 이내로 입력하세요.')
            save_name = save_name.strip()
        session = None
        item = None
        if source == 'list':
            if role != 'expert' or type(item_index) is not int or item_index < 0:
                raise ValueError('불러올 전문가 동작을 선택하세요.')
            path = self.list_path(mode, list_id)
            if not path.is_file():
                raise ValueError('저장된 리스트를 찾을 수 없습니다.')
            saved = json.loads(path.read_text(encoding='utf-8'))
            if item_index >= len(saved['entries']):
                raise ValueError('불러올 전문가 동작을 선택하세요.')
            entry = saved['entries'][item_index]
            item = dict(id=list_id, index=item_index, entry=entry)
            name, start, end = (entry[key] for key in ('session','start','end'))
        if source != 'live':
            validate_interval(start, end)
            session = resolve_session(self.sessions_for(mode), name)
        with self.lock:
            if self.job['running']:
                raise ValueError('다른 기록을 처리 중입니다.')
            expert_path = self.path(mode, 'expert')
            if role == 'user' and expert_path.is_file():
                item = Clip.load(expert_path).list_item
            settings = deepcopy(self.settings)
            self.stop = threading.Event()
            self.job.update(running=True,message='기록을 준비 중입니다.',mode=mode,role=role,error=None,preview=None)
            self.worker = threading.Thread(target=self.run_take,
                args=(mode,role,session,start,end,settings,save_name,item),daemon=True)
            self.worker.start()

    def run_take(self, mode, role, session, start, end, settings, save_name=None, list_item=None):
        def status(message, preview=None):
            if self.stop.is_set():
                raise InterruptedError('기록을 취소했습니다.')
            with self.lock:
                self.job['message'] = message
                self.job['preview'] = preview

        error = None
        try:
            if session is None:
                clip = live_clip(mode,settings,self.raw_recordings,status,self.stop)
            elif mode=='imu':
                if any(session.resolve().is_relative_to(root) for root in self.demo_recording_roots()):
                    clip = imu_clip(session,start,end,settings,status,preamble_s=PREAMBLE)
                else:
                    clip = imu_clip(session,start,end,settings,status)
            else:
                clip = camera_clip(session,start,end,mode,settings,status)
            # Only commit after the complete take can be rendered.
            clip_payload(clip)
            status('기록을 저장 중입니다.')
            clip.list_item = list_item
            if role == 'expert' and list_item is not None:
                self.preserve_legacy_recording(mode, role)
                clip.save(self.path(mode, role))
            else:
                self.save_recording(mode, role, clip, save_name)
        except Exception as exc:
            error = str(exc) or type(exc).__name__
        finally:
            with self.lock:
                self.job.update(running=False,message=error or '기록을 저장했습니다.',
                                error=error, preview=None, revision=self.job['revision']+1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self, body, status=200, content_type='application/json; charset=utf-8'):
        if isinstance(body,(dict,list)):
            body = json.dumps(body,ensure_ascii=False,allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def allow_host(self):
        if self.headers.get('Host') not in self.server.local_hosts:
            self.respond({'error':'로컬 주소로 접속하세요.'},403)
            return False
        return True

    def do_GET(self):
        if not self.allow_host():
            return
        url = urlsplit(self.path)
        if url.path in STATIC_FILES:
            name, content_type = STATIC_FILES[url.path]
            self.respond((ASSETS/name).read_bytes(),content_type=content_type)
            return
        app = self.server.app
        mode = parse_qs(url.query).get('mode',['imu'])[0]
        try:
            if mode not in MODES:
                raise ValueError('입력 모드가 잘못되었습니다.')
            if url.path=='/api/status':
                with app.lock:
                    output = dict(app.job, collection=app.collection.copy())
            elif url.path=='/api/settings':
                output = app.settings
            elif url.path=='/api/state':
                output = app.state(mode)
            elif url.path=='/api/sessions':
                output = app.session_catalog(mode)
            elif url.path=='/api/experts':
                output = app.expert_recordings(mode)
            elif url.path=='/api/users':
                output = app.recordings(mode, 'user')
            elif url.path=='/api/lists':
                output = app.list_catalog(mode)
            else:
                self.respond({'error':'페이지를 찾을 수 없습니다.'},404)
                return
            self.respond(output)
        except (ValueError,OSError) as error:
            self.respond({'error':str(error)},400)

    def do_POST(self):
        if not self.allow_host():
            return
        origin = self.headers.get('Origin')
        if origin is not None and origin!=f"http://{self.headers.get('Host')}":
            self.respond({'error':'로컬 화면에서 요청하세요.'},403)
            return
        try:
            size = int(self.headers.get('Content-Length','0'))
            if self.headers.get_content_type()!='application/json' or not 0<size<=16384:
                raise ValueError('요청 형식이 잘못되었습니다.')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data,dict):
                raise ValueError('요청 값은 객체여야 합니다.')
            app = self.server.app
            if self.path=='/api/start':
                app.begin(**data)
            elif self.path=='/api/collect/connect':
                app.connect_collection()
            elif self.path=='/api/collect':
                app.begin_collection(**data)
            elif self.path=='/api/select-expert':
                app.select_expert(**data)
            elif self.path=='/api/select-user':
                app.select_user(**data)
            elif self.path=='/api/settings':
                app.save_settings(data)
            elif self.path=='/api/save-list':
                self.respond(app.save_list(**data))
                return
            elif self.path=='/api/stop':
                with app.lock:
                    app.stop.set()
            else:
                self.respond({'error':'요청 경로가 잘못되었습니다.'},404)
                return
            self.respond({'ok':True})
        except (ValueError,TypeError,OSError) as error:
            self.respond({'error':str(error)},400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--output',type=Path,default=ML/'outputs/motion_feedback')
    parser.add_argument('--sessions',type=Path,default=SESSION_DIR)
    parser.add_argument('--recordings',type=Path,help='Raw demo recording directory (default: demo_recordings beside --sessions)')
    parser.add_argument('--open',action='store_true',help='Open the local demo in a browser')
    args = parser.parse_args()
    configure_cpu()
    app = Demo(args.output,args.sessions,args.recordings)
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.app = app
        port = server.server_port
        server.local_hosts = {f'127.0.0.1:{port}',f'localhost:{port}'}
        url = f'http://127.0.0.1:{port}/'
        print(f'Motion Coach · {url}',flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            app.stop.set()
            if app.worker is not None:
                app.worker.join(timeout=12.)


if __name__=='__main__':
    main()
