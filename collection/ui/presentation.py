"""Status labels and session summaries shared by the desktop views."""

from datetime import datetime
import json


PHASE_LABELS = {
    "preview": "미리보기", "warmup": "동기화 준비", "recording": "수집 중",
    "calibration_capture": "보드 촬영", "calibrating": "보정 계산", "opening": "연결 중",
}
RESULT_LABELS = {
    "complete": "완료", "complete_with_gaps": "완료 · 누락 있음",
    "failed": "실패", "cancelled": "취소",
}
SESSION_LABELS = {
    **RESULT_LABELS, "complete_with_gaps": "완료 · 누락",
    "preparing": "준비 / 중단", "recording": "수집 / 미완료",
}


def result_message(result, *, demo=False):
    if result.get("message"):
        return result["message"]
    if demo:
        return "데모를 종료했습니다. 실제 데이터는 저장하지 않았습니다."
    if result["operation"] == "preview":
        return "미리보기를 종료했습니다."
    if result["operation"] == "calibrate":
        return "보정을 완료했습니다. 카메라 위치와 초점을 유지하세요."
    title = RESULT_LABELS.get(result["status"], result["status"])
    message = f"수집 {title}. 저장 영상과 세션 기록을 확인하세요."
    flags = result.get("metadata", {}).get("quality_flags", [])
    if result["status"] == "complete_with_gaps" and flags:
        message += " " + "; ".join(flags)
    return message


def session_rows(root, limit=300):
    """Load recent sessions, ignoring incomplete writes and malformed summaries."""
    recent = sorted(root.rglob("session_*/session.json"), key=lambda path: path.parent.name, reverse=True)
    for path in recent[:limit]:
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            created = datetime.fromisoformat(metadata["created_utc"]).astimezone().strftime("%m.%d  %H:%M:%S")
            fps = [metadata.get("cameras", {}).get(name, {}).get("written_rate_hz") for name in ("a", "b")]
            duration = metadata.get("record_elapsed_seconds")
            status = metadata["status"]
            # The details view expects lists, including for older session files.
            for name in ("errors", "quality_flags"):
                messages = metadata.get(name, [])
                if not isinstance(messages, list) or any(not isinstance(item, str) for item in messages):
                    raise ValueError(f"Invalid session {name}")
            values = (
                created, metadata.get("subject_id") or "—", metadata.get("action") or "—",
                SESSION_LABELS.get(status, status), f"{duration:.1f}s" if duration is not None else "—",
                " / ".join(f"{value:.1f}" if value is not None else "—" for value in fps),
            )
            yield path, metadata, values
        except (ValueError, OSError, KeyError, TypeError, AttributeError):
            continue
