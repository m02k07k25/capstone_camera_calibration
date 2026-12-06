"""Independent camera acquisition, video writers, and a single serial owner."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import subprocess
import threading
import time

import cv2

from camera.calibration.camera_io import configure_capture, open_camera, resize_preview, side_by_side
from config.settings import resolve_path, write_json
from .calibrate import snapshot_calibration, unique_directory, validate_calibration, digest, write_flat_calibration
from .protocol import ClockModel, DATA_FIELDS, LineFramer, parse_data, parse_health


IMU_FIELDS = ("phase", "host_receive_ns", "gateway_epoch", "sample_host_estimate_ns",
              "sample_time_valid", "clock_model_id", *DATA_FIELDS)
SYNC_FIELDS = ("sequence", "gateway_epoch", "host_send_ns", "gateway_receive_us", "gateway_send_us",
               "host_receive_ns", "accepted", "reason", "model_id", "gateway_ref_ns", "host_ref_ns",
               "scale", "rtt_ns", "residual_ns", "points", "updated_host_ns")
FRAME_FIELDS = ("video_frame_index", "capture_index", "grab_start_ns", "grab_end_ns", "host_receive_ns")


class CameraRecorder:
    def __init__(self, name, config, session, recording, stopping, errors):
        self.name, self.config, self.session = name, config, session
        self.recording, self.stopping, self.errors = recording, stopping, errors
        self.frames = queue.Queue(maxsize=config["queue_frames"])
        self.ready = threading.Event()
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.stats = {"observed": 0, "record_captured": 0, "written": 0, "queue_overflows": 0}
        self.capture = None
        self.writer = None
        self.threads = []

    def open(self):
        self.capture, backend = open_camera(self.config[self.name], self.config["backend"])
        try:
            size = configure_capture(self.capture, self.config["width"], self.config["height"], self.config["fps"])
            if size != (self.config["width"], self.config["height"]):
                raise ValueError(f"카메라 {self.name} 실제 해상도 {size}가 보정 해상도와 다릅니다.")
            self.writer = cv2.VideoWriter(str(self.session / f"camera_{self.name}.avi"),
                                          cv2.VideoWriter_fourcc(*self.config["codec"]),
                                          self.config["fps"], size)
            if not self.writer.isOpened():
                raise RuntimeError(f"카메라 {self.name} 영상 writer를 열지 못했습니다.")
            self.stats.update(backend=backend, reported_fps=self.capture.get(cv2.CAP_PROP_FPS),
                              resolution=list(size), codec=self.config["codec"],
                              capture_fourcc=int(self.capture.get(cv2.CAP_PROP_FOURCC)))
        except BaseException:
            self.close()
            raise

    def start(self):
        for target, suffix in ((self._write, "writer"), (self._acquire, "capture")):
            thread = threading.Thread(target=target, name=f"camera_{self.name}_{suffix}", daemon=True)
            self.threads.append(thread)
            thread.start()

    def _acquire(self):
        try:
            while not self.stopping.is_set():
                t0 = time.perf_counter_ns()
                grabbed = self.capture.grab()
                t1 = time.perf_counter_ns()
                ok, frame = self.capture.retrieve() if grabbed else (False, None)
                received = time.perf_counter_ns()
                if not ok or frame is None:
                    raise RuntimeError("프레임 획득 실패")
                if frame.shape[:2] != (self.config["height"], self.config["width"]):
                    raise RuntimeError("프레임 해상도 변경")
                with self.lock:
                    capture_index = self.stats["observed"]
                    self.stats["observed"] += 1
                    self.latest = frame
                self.ready.set()
                # Do not include a frame whose grab began before the shared start.
                if self.recording.is_set() and t0 >= self.start_ns:
                    with self.lock:
                        self.stats["record_captured"] += 1
                    try:
                        self.frames.put_nowait((capture_index, t0, t1, received, frame))
                    except queue.Full:
                        with self.lock:
                            self.stats["queue_overflows"] += 1
                        # Keep recording; capture_index and counters expose dropped frames.
                        continue
        except Exception as exc:
            self.errors.put(f"camera_{self.name}: {exc}")
            self.stopping.set()
        finally:
            self.done.set()
            self.capture.release()

    def _write(self):
        try:
            with (self.session / f"camera_{self.name}_frames.csv").open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(FRAME_FIELDS)
                while not self.done.is_set() or not self.frames.empty():
                    try:
                        capture_index, t0, t1, received, frame = self.frames.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    self.writer.write(frame)
                    with self.lock:
                        index = self.stats["written"]
                        self.stats["written"] += 1
                    writer.writerow((index, capture_index, t0, t1, received))
                    if index % 30 == 0:
                        output.flush()
        except Exception as exc:
            self.errors.put(f"camera_{self.name}_writer: {exc}")
            self.stopping.set()
        finally:
            self.writer.release()

    def snapshot(self):
        with self.lock:
            return dict(self.stats), self.latest

    def close(self):
        # Normally the acquisition thread releases its own capture. A stalled
        # backend is given a bounded chance to exit before an unblock attempt.
        for thread in self.threads:
            thread.join(timeout=5)
        if self.capture is not None and any(t.is_alive() for t in self.threads):
            self.capture.release()
            for thread in self.threads:
                thread.join(timeout=2)
        if any(t.is_alive() for t in self.threads):
            self.errors.put(f"camera_{self.name}: 장치 종료 시간 초과")
        if not self.threads:
            if self.capture is not None:
                self.capture.release()
            if self.writer is not None:
                self.writer.release()


def open_serial(config):
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("pyserial이 필요합니다: python -m pip install -r environment/requirements-collect.txt") from exc
    port = serial.Serial(port=None, baudrate=config["baud"], timeout=0.02, write_timeout=0.2)
    # Configure before opening to avoid deliberately pulsing the ESP32 reset lines.
    port.dtr = False
    port.rts = False
    port.port = config["port"]
    port.open()
    return port


class GatewayRecorder(threading.Thread):
    def __init__(self, config, session, recording, stopping, errors, serial_factory=None):
        super().__init__(name="gateway_serial", daemon=True)
        self.config, self.session = config, session
        self.recording, self.stopping, self.errors = recording, stopping, errors
        self.serial_factory = serial_factory or open_serial
        self.lock = threading.Lock()
        self.stats = Counter()
        self.nodes = {i: {"samples": 0, "record_samples": 0, "last_receive_ns": 0,
                          "last_valid_ns": 0, "invalid_since_ns": 0, "invalid_samples": 0,
                          "packet_gaps": 0, "record_packet_gaps": 0} for i in range(1, 9)}
        self.health = {}
        self.health_at_start = {}
        self.last_sequences = {}
        self.clock = ClockModel(round(config["max_sync_rtt_ms"] * 1e6))
        self.epoch = 0
        self.last_gateway_tx = None
        self.pending = {}
        self.port = None

    def run(self):
        try:
            self.port = self.serial_factory(self.config)
            with (self.session / "gateway_raw.log").open("wb") as raw, \
                 (self.session / "imu_raw.csv").open("w", newline="", encoding="utf-8") as imu, \
                 (self.session / "clock_sync.csv").open("w", newline="", encoding="utf-8") as sync, \
                 (self.session / "gateway_health.jsonl").open("w", encoding="utf-8") as health:
                imu_writer, sync_writer = csv.DictWriter(imu, IMU_FIELDS), csv.DictWriter(sync, SYNC_FIELDS)
                imu_writer.writeheader()
                sync_writer.writeheader()
                framer, sequence, next_sync, next_flush = LineFramer(), 0, 0, 0
                drain_deadline = None
                while True:
                    now = time.perf_counter_ns()
                    if self.stopping.is_set():
                        if drain_deadline is None:
                            drain_deadline = now + (300_000_000 if self.recording.is_set() else 0)
                        if now >= drain_deadline:
                            break
                    if now >= next_sync and drain_deadline is None:
                        self.pending[sequence] = time.perf_counter_ns()
                        request = f"PC_SYNC_REQ,{sequence}\n".encode("ascii")
                        if self.port.write(request) != len(request):
                            raise RuntimeError("PC_SYNC 요청 쓰기 실패")
                        sequence = (sequence + 1) & 0xFFFFFFFF
                        next_sync = now + round(self.config["sync_interval_seconds"] * 1e9)
                    expired = [seq for seq, stamp in self.pending.items() if now - stamp > 3_000_000_000]
                    for seq in expired:
                        self.pending.pop(seq)
                    if expired:
                        with self.lock:
                            self.stats["sync_timeouts"] += len(expired)
                    chunk = self.port.read(min(max(self.port.in_waiting, 1), 8192))
                    received = time.perf_counter_ns()
                    if chunk:
                        raw.write(chunk)
                        for line in framer.feed(chunk):
                            self._line(line, received, imu_writer, sync_writer)
                            parsed_health = parse_health(line)
                            if parsed_health:
                                kind, values = parsed_health
                                health.write(json.dumps({"host_receive_ns": received, "kind": kind, "values": values}) + "\n")
                                with self.lock:
                                    key = kind if kind == "GATEWAY_HEALTH" else f"NODE_{values.get('node')}"
                                    self.health[key] = values
                                    if self.recording.is_set() and kind == "NODE_HEALTH" and any(values.get(k, 0) > 0 for k in ("missing_packets", "partial_samples_discarded", "overflow_packets")):
                                        self.stats["record_health_reports_with_loss"] += 1
                    if now >= next_flush:
                        raw.flush()
                        imu.flush()
                        sync.flush()
                        health.flush()
                        next_flush = now + 1_000_000_000
                    with self.lock:
                        self.stats["oversized_lines"] = framer.oversized
                with self.lock:
                    self.stats["partial_line_bytes_at_stop"] = len(framer.buffer)
        except Exception as exc:
            self.errors.put(f"gateway: {exc}")
            self.stopping.set()
        finally:
            if self.port is not None:
                self.port.close()

    def _line(self, line, received, imu_writer, sync_writer):
        if line.startswith("PC_SYNC_RESP,"):
            record = {"host_receive_ns": received, "gateway_epoch": self.epoch, "accepted": 0}
            try:
                values = line.split(",")
                if len(values) != 4:
                    raise ValueError("PC_SYNC column count")
                sequence, g1, g2 = map(int, values[1:])
                if not 0 <= sequence <= 0xFFFFFFFF or g1 < 0 or g2 < g1:
                    raise ValueError("invalid PC_SYNC timestamps/sequence")
                p0 = self.pending.pop(sequence, None)
                record.update(sequence=sequence, host_send_ns=p0, gateway_receive_us=g1, gateway_send_us=g2)
                if p0 is None:
                    raise ValueError("unmatched/expired PC_SYNC response")
                with self.lock:
                    if self.last_gateway_tx is not None and g2 < self.last_gateway_tx:
                        self.epoch += 1
                        self.clock = ClockModel(round(self.config["max_sync_rtt_ms"] * 1e6))
                        self.last_sequences.clear()
                        for node in self.nodes.values():
                            node["last_valid_ns"] = 0
                        self.stats["gateway_clock_resets"] += 1
                    self.last_gateway_tx = g2
                    record["gateway_epoch"] = self.epoch
                    estimate = self.clock.add(p0, g1, g2, received)
                    record.update(estimate.as_dict(), accepted=1)
                    self.stats["sync_accepted"] += 1
            except ValueError as exc:
                record["reason"] = str(exc)
                with self.lock:
                    self.stats["sync_rejected"] += 1
            sync_writer.writerow(record)
        elif line.startswith("DATA,"):
            try:
                row = parse_data(line)
            except ValueError:
                with self.lock:
                    self.stats["malformed_data"] += 1
                return
            phase = "drain" if self.recording.is_set() and self.stopping.is_set() else "record" if self.recording.is_set() else "warmup"
            with self.lock:
                estimate = self.clock.estimate
                valid = (row["sensor_gateway_us"] >= 0 and estimate is not None and estimate.points >= 3
                         and received - estimate.updated_host_ns < self.config["stale_seconds"] * 1e9)
                mapped = estimate.to_host(row["sensor_gateway_us"]) if valid else ""
                node = self.nodes[row["node_id"]]
                node["samples"] += 1
                node["record_samples"] += int(phase == "record")
                node["last_receive_ns"] = received
                # Clear readiness only after a sustained invalid period. One invalid sample
                # (a single bad clock anchor on one of eight nodes) used to abort the whole
                # recording; the invalid samples themselves stay flagged in imu_raw.csv.
                if valid:
                    node["last_valid_ns"] = received
                    node["invalid_since_ns"] = 0
                else:
                    node["invalid_samples"] += 1
                    if not node["invalid_since_ns"]:
                        node["invalid_since_ns"] = received
                    grace_ns = self.config.get("invalid_grace_seconds", 1.0) * 1e9
                    if received - node["invalid_since_ns"] > grace_ns:
                        node["last_valid_ns"] = 0
                seq = row["packet_seq"]
                previous = self.last_sequences.get(row["node_id"])
                if previous is not None and seq != previous:
                    step = (seq - previous) & 0xFFFFFFFF
                    if 1 < step < 0x80000000:
                        node["packet_gaps"] += step - 1
                        node["record_packet_gaps"] += step - 1 if phase == "record" else 0
                self.last_sequences[row["node_id"]] = seq
                self.stats[f"{phase}_samples"] += 1
                self.stats[f"{phase}_invalid_time_samples"] += int(not valid)
                output = dict(row, phase=phase, host_receive_ns=received, gateway_epoch=self.epoch,
                              sample_host_estimate_ns=mapped, sample_time_valid=int(valid),
                              clock_model_id=estimate.model_id if estimate else "")
            imu_writer.writerow(output)
        else:
            with self.lock:
                self.stats["log_lines"] += 1

    def snapshot(self):
        with self.lock:
            estimate = self.clock.estimate
            return {"counters": dict(self.stats), "nodes": {str(k): dict(v) for k, v in self.nodes.items()},
                    "gateway_epoch": self.epoch, "clock": estimate.as_dict() if estimate else None,
                    "health_last": {key: dict(value) for key, value in self.health.items()},
                    "health_at_start": dict(self.health_at_start)}

    def mark_record_start(self):
        with self.lock:
            self.health_at_start = {key: dict(value) for key, value in self.health.items()}


def ready_nodes(snapshot, now, stale_seconds):
    return [int(key) for key, value in snapshot["nodes"].items()
            if value["last_valid_ns"] > 0 and now - value["last_valid_ns"] < stale_seconds * 1e9]


IMU_INFO_FIELDS = ("fw_build", "gyro_fs_dps", "accel_fs_g")


def imu_node_summary(health: dict, node_ids) -> dict:
    """Firmware build and IMU full scale per node from the latest gateway NODE_HEALTH.

    V4 node firmware reports them in its heartbeat; 0 or None means not reported.
    """
    return {str(node_id): {key: health.get(f"NODE_{node_id}", {}).get(key) for key in IMU_INFO_FIELDS}
            for node_id in sorted(node_ids)}


def setup_warnings(config: dict, imu_nodes: dict) -> list[str]:
    warnings = []
    unknown = [node for node, info in imu_nodes.items() if not info["gyro_fs_dps"] or not info["accel_fs_g"]]
    if unknown:
        warnings.append(f"IMU full scale not reported by node {', '.join(unknown)} "
                        "(firmware before V4 or no NODE_HEALTH yet); confirm the raw-to-SI scale")
    if len({tuple(info.values()) for info in imu_nodes.values()}) > 1:
        detail = ", ".join(f"{node}: build {info['fw_build']} / {info['gyro_fs_dps']} dps / {info['accel_fs_g']} g"
                           for node, info in imu_nodes.items())
        warnings.append(f"Nodes run different firmware builds or IMU full scales ({detail})")
    unmounted = [node for node in imu_nodes if not config["nodes"].get(node, {}).get("mount")]
    if unmounted:
        warnings.append(f"nodes.N.mount is empty for node {', '.join(unmounted)}; record the body segment of each node")
    return warnings


def source_metadata():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=root).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root))
    except (OSError, subprocess.CalledProcessError):
        commit, branch, dirty = None, None, None
    paths = [path for package in ("collection", "camera", "config", "models")
             for path in (root / package).rglob("*.py")] + [root / "collect_data.py"]
    return {"commit": commit, "branch": branch, "dirty": dirty,
            "sha256": {str(p.relative_to(root)): digest(p) for p in paths}}


def verify_video(path, expected_frames):
    """Check the finalized container count and that both ends can be decoded."""
    if expected_frames == 0:
        return
    capture = cv2.VideoCapture(str(path))
    try:
        reported = round(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not capture.isOpened() or reported != expected_frames or not capture.read()[0]:
            raise RuntimeError(f"저장 영상의 프레임 수/디코딩 검증 실패: {path.name} ({reported}/{expected_frames})")
        if expected_frames > 1:
            capture.set(cv2.CAP_PROP_POS_FRAMES, expected_frames - 1)
            if not capture.read()[0]:
                raise RuntimeError(f"마지막 영상 프레임을 읽지 못했습니다: {path.name}")
    finally:
        capture.release()


def record(config, config_path, duration=None, preview=True, subject_id=None, action=None,
           single_camera=False, required_nodes=8, *, imu_only=False, stop_event=None, on_progress=None):
    if isinstance(required_nodes, bool) or not isinstance(required_nodes, int) or not 1 <= required_nodes <= 8:
        raise ValueError("required_nodes는 1~8 사이 정수여야 합니다.")
    if single_camera and imu_only:
        raise ValueError("IMU 단독 모드에는 카메라를 지정할 수 없습니다.")
    camera_names = () if imu_only else ("a",) if single_camera else ("a", "b")
    camera_mode = "none" if imu_only else "single" if single_camera else "stereo"
    preview = preview and bool(camera_names)
    manifest, paths = validate_calibration(config, config_path) if len(camera_names) == 2 else (None, None)
    # Missing dependencies fail before opening devices or creating a session.
    try:
        import serial  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("먼저 python -m pip install -r environment/requirements-collect.txt를 실행하세요.") from exc
    session = unique_directory(resolve_path(config_path, config["output_directory"]), "session")
    calibration = None
    if manifest is not None:
        snapshot_calibration(session / "calibration", manifest, paths)
        # Kept three times on purpose: calibration/, flat files beside the videos, and session.json.
        calibration = write_flat_calibration(session, manifest, paths)
    recording, stopping, errors = threading.Event(), threading.Event(), queue.Queue()
    cameras = [CameraRecorder(name, config["cameras"], session, recording, stopping, errors)
               for name in camera_names]
    gateway = GatewayRecorder(config["gateway"], session, recording, stopping, errors)
    metadata = {"schema_version": 1, "session_id": session.name, "status": "preparing",
                "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                "calibration": calibration,
                "subject_id": subject_id, "action": action, "source": source_metadata(),
                "camera_mode": camera_mode,
                "camera_names": list(camera_names), "required_node_count": required_nodes,
                "active_node_ids_at_start": [],
                "clock": "host time.perf_counter_ns; device times are microseconds since boot",
                "camera_timestamp_policy": "grab start/end and retrieve completion on host; exposure time unknown",
                "video_timing": "AVI nominal FPS is for playback; use per-camera CSV timestamps for alignment",
                "imu_units": "signed int16 raw; sensitivity, bias and mounting rotations are not inferred",
                "orientation": "not measured or estimated by this recorder",
                "start_monotonic_ns": None, "start_unix_ns": None}
    write_json(session / "session.json", metadata)
    print(f"수집 폴더: {session}")
    began, started, finished, initial_epoch = time.monotonic(), False, False, None
    stop_reason = "error"
    messages = []
    loss_since_ns = None
    loss_events = []
    loss_grace = config["gateway"].get("loss_grace_seconds", 10.0)
    try:
        if on_progress is not None:
            on_progress({"phase": "opening", "session": str(session)})
        for camera in cameras:
            camera.open()
        for camera in cameras:
            camera.start()
        gateway.start()
        next_status = next_progress = 0
        while not stopping.is_set():
            if stop_event is not None and stop_event.is_set():
                stop_reason, finished = "user", started
                break
            now = time.perf_counter_ns()
            snapshot = gateway.snapshot()
            nodes = ready_nodes(snapshot, now, config["gateway"]["stale_seconds"])
            if not started and len(nodes) >= required_nodes and all(c.ready.is_set() for c in cameras):
                start_ns = time.perf_counter_ns()
                for camera in cameras:
                    camera.start_ns = start_ns
                metadata.update(status="recording", start_monotonic_ns=start_ns, start_unix_ns=time.time_ns(),
                                active_node_ids_at_start=nodes)
                write_json(session / "session.json", metadata)
                initial_epoch = snapshot["gateway_epoch"]
                gateway.mark_record_start()
                recording.set()
                started = True
                print(f"동기화 준비 완료. 카메라 {len(cameras)}대 / 유효 IMU 노드 {len(nodes)}대 수집 시작. "
                      "Q/ESC 또는 Ctrl+C로 종료합니다.")
            failure = None
            if not started and time.monotonic() - began > config["gateway"]["warmup_timeout_seconds"]:
                failure = (f"준비 시간 초과: 유효한 동기화 IMU {len(nodes)}/{required_nodes}대 {nodes}; "
                           "노드 ID/펌웨어/포트를 확인하세요.")
            if started:
                # A gateway restart changes the time axis: stop rather than mix epochs.
                if snapshot["gateway_epoch"] != initial_epoch:
                    failure = "수집 중 게이트웨이 재시작: 시간 기준이 변경되었습니다."
                elif len(nodes) < required_nodes:
                    if loss_since_ns is None:
                        loss_since_ns = now
                        loss_events.append({"start_ns": now, "end_ns": None,
                                            "ready_node_ids": nodes,
                                            "missing_node_ids": sorted(set(metadata["active_node_ids_at_start"]) - set(nodes))})
                    if now - loss_since_ns >= loss_grace * 1e9:
                        failure = (f"IMU 동기화/연결 유실이 {loss_grace:g}초 이상 지속: "
                                   f"{len(nodes)}/{required_nodes}대 {nodes}")
                elif loss_since_ns is not None:
                    loss_events[-1]["end_ns"] = now
                    loss_since_ns = None
            if failure is not None:
                if on_progress is not None:
                    on_progress({"phase": "imu_failure", "session": str(session), "ready_nodes": nodes})
                raise RuntimeError(failure)
            if started and duration is not None and now - metadata["start_monotonic_ns"] >= duration * 1e9:
                stop_reason, finished = "duration", True
                break
            if now >= next_status:
                counts = ", ".join(f"{i}:{v['record_samples']}" for i, v in snapshot["nodes"].items())
                print(f"{'REC' if started else '준비'} | 동기화 {len(nodes)}/{required_nodes} | IMU {counts}", flush=True)
                next_status = now + 1_000_000_000
            if on_progress is not None and now >= next_progress:
                camera_snapshots = [c.snapshot() for c in cameras]
                on_progress({"phase": "recording" if started else "warmup", "session": str(session),
                             "elapsed": max(0, (now - metadata["start_monotonic_ns"]) / 1e9) if started else 0,
                             "warmup_elapsed": time.monotonic() - began, "ready_nodes": nodes, "required_nodes": required_nodes,
                             "camera_mode": camera_mode,
                             "imu_loss_seconds": (now - loss_since_ns) / 1e9 if loss_since_ns is not None else 0,
                             "loss_grace_seconds": loss_grace,
                             "gateway": snapshot, "frames": [s[1] for s in camera_snapshots],
                             "cameras": {c.name: s[0] for c, s in zip(cameras, camera_snapshots)}})
                next_progress = now + 250_000_000
            if preview:
                frames = [c.snapshot()[1] for c in cameras]
                if all(f is not None for f in frames):
                    combined = frames[0] if len(frames) == 1 else side_by_side(*frames)
                    image = resize_preview(combined, 1280, 720)
                    cv2.putText(image, f"{'REC' if started else 'WARMUP'} | IMU {len(nodes)}/{required_nodes} | Q: stop", (15, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("collect_data", image)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    stop_reason, finished = "user", started
                    break
            stopping.wait(0.02)
    except KeyboardInterrupt:
        stop_reason, finished = "user", started
    except Exception as exc:
        messages.append(str(exc))
    finally:
        stopping.set()
        metadata["stop_monotonic_ns"] = time.perf_counter_ns()
        for camera in cameras:
            camera.close()
        if gateway.ident is not None:
            gateway.join(timeout=3)
            if gateway.is_alive():
                messages.append("gateway 종료 시간 초과")
        if preview:
            cv2.destroyAllWindows()
        while not errors.empty():
            messages.append(errors.get_nowait())
        if not messages:
            for camera in cameras:
                try:
                    verify_video(session / f"camera_{camera.name}.avi", camera.snapshot()[0]["written"])
                except Exception as exc:
                    messages.append(str(exc))
        gateway_summary = gateway.snapshot()
        node_ids = metadata["active_node_ids_at_start"] or [
            int(key) for key, value in gateway_summary["nodes"].items() if value["samples"]]
        imu_nodes = imu_node_summary(gateway_summary["health_last"], node_ids)
        warnings = setup_warnings(config, imu_nodes)
        quality = []
        if loss_events:
            quality.append("Temporary IMU readiness loss occurred during recording")
        if any(c.snapshot()[0]["queue_overflows"] for c in cameras):
            quality.append("Camera frames were dropped because the video writer queue was full")
        if any(n["record_packet_gaps"] for n in gateway_summary["nodes"].values()):
            quality.append("IMU packet gaps were observed during recording")
        if gateway_summary["counters"].get("record_invalid_time_samples", 0):
            quality.append("Some IMU samples have no valid sample time")
        if gateway_summary["counters"].get("record_health_reports_with_loss", 0):
            quality.append("Firmware reported packet loss, partial samples, or FIFO overflow in a window overlapping recording")
        baseline = gateway_summary["health_at_start"].get("GATEWAY_HEALTH", {})
        last = gateway_summary["health_last"].get("GATEWAY_HEALTH", {})
        if any(last.get(key, 0) > baseline.get(key, 0) for key in ("data_print_drops_total", "rx_queue_drops_total")):
            quality.append("Firmware output or receive queue drops increased after the baseline")
        metadata.update(status=("complete_with_gaps" if quality else "complete") if finished and not messages else "failed" if messages else "cancelled",
                        stop_reason=stop_reason, errors=messages,
                        cameras={c.name: c.snapshot()[0] for c in cameras}, gateway=gateway_summary, quality_flags=quality, imu_loss_events=loss_events,
                        imu_nodes=imu_nodes, warnings=warnings,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        if metadata["start_monotonic_ns"] is not None:
            elapsed = (metadata["stop_monotonic_ns"] - metadata["start_monotonic_ns"]) / 1e9
            metadata["record_elapsed_seconds"] = elapsed
            for value in metadata["gateway"]["nodes"].values():
                value["record_rate_hz"] = value["record_samples"] / elapsed if elapsed > 0 else None
            for value in metadata["cameras"].values():
                value["written_rate_hz"] = value["written"] / elapsed if elapsed > 0 else None
        write_json(session / "session.json", metadata)
        for warning in warnings:
            print(f"경고: {warning}")
    if messages:
        raise RuntimeError(f"수집 중단: {'; '.join(messages)}. 원본과 상태는 {session}에 보존했습니다.")
    print(f"수집 종료 ({metadata['status']}): {session}")
    return session
