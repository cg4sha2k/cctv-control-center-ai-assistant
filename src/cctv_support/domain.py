"""파이프라인 단계 사이에서 주고받는 도메인 자료형."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

# COCO 사람 포즈 17개 관절의 인덱스다.
NOSE = 0
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12


class TrackState(StrEnum):
    NEW = "NEW"
    UPRIGHT = "UPRIGHT"
    INITIAL_LOW = "INITIAL_LOW"
    RAPID_DESCENT = "RAPID_DESCENT"
    LOW_POSTURE = "LOW_POSTURE"
    IMMOBILE = "IMMOBILE"
    COOLDOWN = "COOLDOWN"


@dataclass(slots=True, frozen=True)
class Keypoint:
    x: float
    y: float
    confidence: float


@dataclass(slots=True, frozen=True)
class Observation:
    camera_id: str
    tracker_epoch: int
    track_id: int
    timestamp: float
    wall_time_iso: str
    frame_width: int
    frame_height: int
    bbox_xyxy: tuple[float, float, float, float]
    bbox_confidence: float
    keypoints: tuple[Keypoint, ...]

    @property
    def track_key(self) -> str:
        # ByteTrack 번호는 재사용될 수 있으므로 카메라와 tracker 세대를 포함한다.
        return f"{self.camera_id}:{self.tracker_epoch}:{self.track_id}"


@dataclass(slots=True, frozen=True)
class FeatureSnapshot:
    timestamp: float
    aspect_ratio: float
    center_y_normalized: float
    center_y_change_1s: float | None
    torso_angle_deg: float | None
    torso_angle_change_1s: float | None
    height_ratio: float | None
    movement_score_1s: float | None
    movement_score_5s: float | None
    low_posture: bool
    low_motion: bool
    rapid_posture_change: bool
    pose_quality: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class RiskTrigger:
    camera_id: str
    tracker_epoch: int
    track_id: int
    track_key: str
    triggered_at: float
    triggered_at_iso: str
    trigger_path: str
    reason_codes: tuple[str, ...]
    low_posture_duration_sec: float
    low_motion_duration_sec: float
    feature: FeatureSnapshot
