"""YAML 설정을 타입이 있는 객체로 변환한다.

분석 코드가 딕셔너리 키 문자열에 의존하지 않도록 설정을 한 곳에서 검증한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class CameraConfig:
    camera_id: str = "CCTV-01"
    source: str | int = "sample.mp4"
    crop_rect: list[float] = field(default_factory=list)
    roi_polygon: list[list[float]] = field(default_factory=list)
    privacy_masks: list[list[float]] = field(default_factory=list)


@dataclass(slots=True)
class ModelConfig:
    weights: str = "yolo11s-pose.pt"
    device: str = "0"
    image_size: int = 640
    confidence: float = 0.25
    iou: float = 0.70
    quantize: int | None = 16
    tracker: str = "bytetrack.yaml"


@dataclass(slots=True)
class RuntimeConfig:
    inference_fps: float = 8.0
    evidence_fps: float = 2.0
    jpeg_quality: int = 82
    display: bool = False
    reconnect_delay_sec: float = 2.0
    track_expire_sec: float = 3.0
    # 검출 누락으로 tracker ID가 바뀌었을 때 가까운 이전 트랙의 분석 이력을 잇는다.
    # 0이면 handoff를 사용하지 않는다.
    track_handoff_max_sec: float = 0.0
    track_handoff_max_distance: float = 0.75


@dataclass(slots=True)
class AnalysisConfig:
    history_sec: float = 15.0
    keypoint_confidence: float = 0.30
    min_pose_quality: float = 0.45
    low_aspect_ratio: float = 0.90
    low_torso_angle_deg: float = 55.0
    low_height_ratio: float = 0.68
    rapid_center_drop: float = 0.12
    rapid_angle_change_deg: float = 25.0
    movement_low_threshold: float = 0.025
    low_confirm_sec: float = 0.75
    immobile_confirm_sec: float = 3.0
    risk_low_duration_sec: float = 5.0
    recovery_confirm_sec: float = 1.0
    cooldown_sec: float = 20.0
    # 서 있는 모습과 급하강을 한 번도 보지 못한 채 처음부터 낮은 자세였던 트랙은
    # 사람이 아닌 물체(주차 차량 등)일 수 있다. 이런 트랙은 낮은 자세 구간의 평균
    # 포즈 품질이 이 값 이상일 때만 후보를 만든다. 0이면 사용하지 않는다.
    initial_low_min_pose_quality: float = 0.0


@dataclass(slots=True)
class EvidenceConfig:
    output_dir: str = "runtime/events"
    buffer_sec: float = 15.0
    post_event_sec: float = 5.0
    frame_offsets_sec: list[float] = field(
        default_factory=lambda: [-8.0, -4.0, -2.0, 0.0, 2.0, 5.0]
    )
    max_frame_gap_sec: float = 1.0


@dataclass(slots=True)
class DiagnosticsConfig:
    """임계값 튜닝에 사용할 트랙별 특징 로그 설정."""

    enabled: bool = False
    output_dir: str = "runtime/diagnostics"


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    evidence: EvidenceConfig = field(default_factory=EvidenceConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)


def _section(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"설정 '{name}'은 객체여야 합니다.")
    return value


def load_config(path: str | Path) -> AppConfig:
    """설정 파일을 읽고 기본값과 합쳐 반환한다."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}
    if not isinstance(raw, dict):
        raise TypeError("설정 파일의 최상위 값은 객체여야 합니다.")

    config = AppConfig(
        camera=CameraConfig(**_section(raw, "camera")),
        model=ModelConfig(**_section(raw, "model")),
        runtime=RuntimeConfig(**_section(raw, "runtime")),
        analysis=AnalysisConfig(**_section(raw, "analysis")),
        evidence=EvidenceConfig(**_section(raw, "evidence")),
        diagnostics=DiagnosticsConfig(**_section(raw, "diagnostics")),
    )
    _validate(config)
    return config


def _validate(config: AppConfig) -> None:
    if config.runtime.inference_fps <= 0 or config.runtime.evidence_fps <= 0:
        raise ValueError("FPS 설정은 0보다 커야 합니다.")
    if not 0 <= config.runtime.jpeg_quality <= 100:
        raise ValueError("jpeg_quality는 0~100 범위여야 합니다.")
    if config.runtime.track_handoff_max_sec < 0:
        raise ValueError("track_handoff_max_sec는 0 이상이어야 합니다.")
    if config.runtime.track_handoff_max_distance <= 0:
        raise ValueError("track_handoff_max_distance는 0보다 커야 합니다.")
    if not 0 <= config.analysis.initial_low_min_pose_quality <= 1:
        raise ValueError("initial_low_min_pose_quality는 0~1 범위여야 합니다.")
    if config.analysis.history_sec < config.evidence.buffer_sec:
        # 서로 다른 버퍼지만 운영자가 혼동하기 쉬우므로 명시적으로 알린다.
        raise ValueError("analysis.history_sec는 evidence.buffer_sec 이상이어야 합니다.")
    required_buffer = (
        abs(min(config.evidence.frame_offsets_sec, default=0.0)) + config.evidence.post_event_sec
    )
    if config.evidence.buffer_sec < required_buffer:
        raise ValueError(
            "evidence.buffer_sec는 가장 이른 프레임 offset과 post_event_sec의 합 이상이어야 합니다."
        )
    if not config.camera.camera_id.strip():
        raise ValueError("camera_id는 비어 있을 수 없습니다.")
    if config.camera.crop_rect:
        if len(config.camera.crop_rect) != 4:
            raise ValueError("crop_rect는 [x1, y1, x2, y2] 형식이어야 합니다.")
        x1, y1, x2, y2 = config.camera.crop_rect
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("crop_rect 좌표는 0~1 범위이며 x1<x2, y1<y2여야 합니다.")
