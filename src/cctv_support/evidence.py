"""이벤트 전후 대표 프레임과 Gemini 전달 직전 JSON을 만든다."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cctv_support.config import EvidenceConfig
from cctv_support.domain import RiskTrigger

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True, frozen=True)
class EvidenceFrame:
    timestamp: float
    wall_time_iso: str
    jpeg: bytes


class EvidenceBuffer:
    """압축 JPEG만 저장하여 원본 프레임 보관에 필요한 메모리를 줄인다."""

    def __init__(self, buffer_sec: float, evidence_fps: float) -> None:
        self.buffer_sec = buffer_sec
        self.minimum_interval = 1.0 / evidence_fps
        self.frames: deque[EvidenceFrame] = deque()
        self.last_timestamp: float | None = None

    def add(self, frame: EvidenceFrame) -> bool:
        if (
            self.last_timestamp is not None
            and frame.timestamp - self.last_timestamp < self.minimum_interval
        ):
            return False
        self.frames.append(frame)
        self.last_timestamp = frame.timestamp
        cutoff = frame.timestamp - self.buffer_sec
        while self.frames and self.frames[0].timestamp < cutoff:
            self.frames.popleft()
        return True

    def closest(self, timestamp: float, max_gap_sec: float) -> EvidenceFrame | None:
        if not self.frames:
            return None
        frame = min(self.frames, key=lambda item: abs(item.timestamp - timestamp))
        return frame if abs(frame.timestamp - timestamp) <= max_gap_sec else None


class CandidateCollector:
    """후행 프레임이 모일 때까지 후보를 보류한 뒤 원자적인 폴더로 기록한다."""

    def __init__(self, config: EvidenceConfig, buffer: EvidenceBuffer) -> None:
        self.config = config
        self.buffer = buffer
        self.pending: list[RiskTrigger] = []
        self.output_dir = Path(config.output_dir)

    def submit(self, trigger: RiskTrigger) -> None:
        self.pending.append(trigger)

    def finalize_ready(self, now: float, force: bool = False) -> list[Path]:
        completed: list[Path] = []
        remaining: list[RiskTrigger] = []
        for trigger in self.pending:
            if force or now >= trigger.triggered_at + self.config.post_event_sec:
                completed.append(self._write(trigger))
            else:
                remaining.append(trigger)
        self.pending = remaining
        return completed

    def _write(self, trigger: RiskTrigger) -> Path:
        safe_time = re.sub(r"[^0-9]", "", trigger.triggered_at_iso)[:14]
        candidate_id = f"{trigger.camera_id}_{safe_time}_track{trigger.track_id}"
        directory = self.output_dir / candidate_id
        suffix = 1
        while directory.exists():
            directory = self.output_dir / f"{candidate_id}_{suffix}"
            suffix += 1
        directory.mkdir(parents=True, exist_ok=False)

        evidence_items: list[dict[str, Any]] = []
        for offset in self.config.frame_offsets_sec:
            frame = self.buffer.closest(
                trigger.triggered_at + offset, self.config.max_frame_gap_sec
            )
            if frame is None:
                continue
            offset_label = f"{offset:+.1f}".replace("+", "p").replace("-", "m").replace(".", "_")
            filename = f"frame_{offset_label}s.jpg"
            path = directory / filename
            path.write_bytes(frame.jpeg)
            evidence_items.append(
                {
                    "offset_sec": offset,
                    "captured_at": frame.wall_time_iso,
                    "path": filename,
                    "sha256": hashlib.sha256(frame.jpeg).hexdigest(),
                }
            )

        payload = {
            "schema_version": "1.0",
            "candidate_id": directory.name,
            "camera_id": trigger.camera_id,
            "track": {
                "tracker_epoch": trigger.tracker_epoch,
                "track_id": trigger.track_id,
                "track_key": trigger.track_key,
            },
            "event": {
                "candidate_at": trigger.triggered_at_iso,
                "trigger_path": trigger.trigger_path,
                "reason_codes": list(trigger.reason_codes),
                "low_posture_duration_sec": trigger.low_posture_duration_sec,
                "low_motion_duration_sec": trigger.low_motion_duration_sec,
            },
            "features": trigger.feature.to_dict(),
            "evidence": {"frames": evidence_items},
            # Gemini 연동기는 이 JSON과 frames만 입력으로 사용하면 된다.
            "downstream": {"status": "READY_FOR_MULTIMODAL_REVIEW"},
        }
        (directory / "candidate.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        LOGGER.warning("위험 후보 저장: %s", directory)
        return directory
