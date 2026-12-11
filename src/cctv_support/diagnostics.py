"""트랙별 특징과 상태 전이를 CSV로 기록한다.

이 로그는 모델 판단 결과가 아니라 임계값을 조정하기 위한 개발 자료다.
개인 식별 정보나 원본 이미지는 기록하지 않는다.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import ClassVar

from cctv_support.domain import FeatureSnapshot, Observation, TrackState


class DiagnosticWriter:
    FIELD_NAMES: ClassVar[list[str]] = [
        "source",
        "camera_id",
        "tracker_epoch",
        "track_id",
        "track_key",
        "history_key",
        "timestamp_sec",
        "wall_time_iso",
        "state_before",
        "state_after",
        "triggered",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "bbox_confidence",
        "aspect_ratio",
        "center_y_normalized",
        "center_y_change_1s",
        "torso_angle_deg",
        "torso_angle_change_1s",
        "height_ratio",
        "movement_score_1s",
        "movement_score_5s",
        "low_posture",
        "low_motion",
        "rapid_posture_change",
        "pose_quality",
    ]

    def __init__(self, output_dir: str | Path, source: str | int) -> None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        source_name = Path(str(source)).stem or "stream"
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_name)
        self.path = directory / f"{safe_name}_features.csv"
        self._file = self.path.open("w", encoding="utf-8", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELD_NAMES)
        self._writer.writeheader()

    def write(
        self,
        source: str | int,
        observation: Observation,
        feature: FeatureSnapshot,
        state_before: TrackState,
        state_after: TrackState,
        triggered: bool,
        history_key: str = "",
    ) -> None:
        x1, y1, x2, y2 = observation.bbox_xyxy
        row = {
            "source": source,
            "camera_id": observation.camera_id,
            "tracker_epoch": observation.tracker_epoch,
            "track_id": observation.track_id,
            "track_key": observation.track_key,
            "history_key": history_key or observation.track_key,
            "timestamp_sec": round(observation.timestamp, 4),
            "wall_time_iso": observation.wall_time_iso,
            "state_before": state_before,
            "state_after": state_after,
            "triggered": int(triggered),
            "bbox_x1": round(x1, 3),
            "bbox_y1": round(y1, 3),
            "bbox_x2": round(x2, 3),
            "bbox_y2": round(y2, 3),
            "bbox_confidence": round(observation.bbox_confidence, 5),
        }
        for key, value in feature.to_dict().items():
            if key == "timestamp":
                continue
            row[key] = value if value is None or isinstance(value, bool) else round(value, 6)
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.flush()
        self._file.close()
