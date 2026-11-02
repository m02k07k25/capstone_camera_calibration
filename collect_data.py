"""Configure ChArUco calibration and record synchronized camera/IMU sessions."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

from config.settings import DEFAULT_CONFIG_PATH, default_config, load_config, write_json
from models import DEFAULT_MODEL_PATH


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("0보다 큰 유한한 수가 필요합니다.")
    return number


def node_count(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("노드 수는 1~8 사이 정수여야 합니다.") from exc
    if not 1 <= number <= 8:
        raise argparse.ArgumentTypeError("노드 수는 1~8 사이 정수여야 합니다.")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description="ChArUco 보정과 동기화 카메라/IMU 수집")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("init", "장치/보드 설정 파일 생성"), ("board", "A4 ChArUco 인쇄 보드 생성"),
                            ("calibrate", "보드 촬영 → 카메라별 보정 → 스테레오 보정"),
                            ("record", "동기화 준비 후 영상과 IMU 동시 수집")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
        if name in ("init", "record"):
            sub.add_argument("--port", help="게이트웨이 COM 포트")
        if name == "calibrate":
            sub.add_argument("--images", type=Path, help="기존 camera_a/camera_b 이미지 폴더로 재계산")
        if name == "record":
            sub.add_argument("--calibrate", action="store_true", help="이번 실행에서 카메라 보정부터 수행")
            sub.add_argument("--single-camera", action="store_true",
                             help="스테레오 보정 없이 cameras.a 한 대만 기록하는 임시 수집 모드")
            sub.add_argument("--required-nodes", type=node_count, default=8, metavar="N",
                             help="수집 시작/유지에 필요한 유효 IMU 노드 수 1~8 (기본 8)")
            sub.add_argument("--duration", type=positive_float, help="준비 완료 후 수집할 시간(초)")
            sub.add_argument("--no-preview", action="store_true")
            sub.add_argument("--subject-id")
            sub.add_argument("--action", help="촬영 동작 이름")
    commands.add_parser("ports", help="시리얼 포트 목록")
    monitor = commands.add_parser("monitor", help="카메라 영상과 노드 수신 상태를 실시간 UI로 확인")
    monitor.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    monitor.add_argument("--port", help="게이트웨이 COM 포트")
    monitor.add_argument("--single-camera", action="store_true")
    monitor.add_argument("--required-nodes", type=node_count, default=2, metavar="N")
    monitor.add_argument("--width", type=int, default=640)
    monitor.add_argument("--height", type=int, default=480)
    process = commands.add_parser("process", help="저장 영상에서 YOLO + 스테레오 3D 처리")
    process.add_argument("--session", type=Path, required=True)
    process.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    process.add_argument("--device", default="auto")
    process.add_argument("--max-pair-gap-ms", type=positive_float, default=20.0)
    process.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            if args.config.exists():
                raise ValueError(f"설정 파일이 이미 있습니다: {args.config}")
            config = default_config()
            if args.port:
                config["gateway"]["port"] = args.port
            write_json(args.config, config)
            print(f"설정 생성: {args.config}. 카메라 번호, COM 포트, 인쇄 보드 치수와 센서 부착 위치를 확인하세요.")
        elif args.command == "ports":
            from serial.tools import list_ports
            for port in list_ports.comports():
                print(f"{port.device}: {port.description}")
        elif args.command == "process":
            if args.limit < 0:
                raise ValueError("--limit은 0 이상이어야 합니다.")
            from collection.process import process as run_process
            run_process(args.session, args.model, args.device, args.max_pair_gap_ms, args.limit)
        else:
            config = load_config(args.config)
            if args.command == "monitor":
                if args.width <= 0 or args.height <= 0:
                    raise ValueError("모니터 해상도는 양의 정수여야 합니다.")
                if args.port:
                    config["gateway"]["port"] = args.port
                from collection.monitor import monitor as run_monitor
                run_monitor(config, args.config, args.single_camera, args.required_nodes,
                            args.width, args.height)
            elif args.command == "board":
                from collection.calibrate import make_board
                make_board(config, args.config)
            elif args.command == "calibrate":
                from collection.calibrate import calibrate
                calibrate(config, args.config, args.images)
            elif args.command == "record":
                if args.single_camera and args.calibrate:
                    raise ValueError("--single-camera 모드에서는 스테레오 보정을 실행하지 않습니다.")
                if args.port:
                    config["gateway"]["port"] = args.port
                if args.calibrate:
                    from collection.calibrate import calibrate
                    calibrate(config, args.config)
                from collection.record import record
                record(config, args.config, args.duration, not args.no_preview, args.subject_id, args.action,
                       single_camera=args.single_camera, required_nodes=args.required_nodes)
        return 0
    except KeyboardInterrupt:
        print("중단되었습니다.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
