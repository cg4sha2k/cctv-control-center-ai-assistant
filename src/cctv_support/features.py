"""포즈 관측치를 시간 특징으로 변환한다.

절대 픽셀값 대신 bbox와 화면 크기로 정규화하여 카메라 해상도 영향을 줄인다.
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from itertools import pairwise

from cctv_support.config import AnalysisConfig
from cctv_support.domain import (
    LEFT_HIP,
    LEFT_SHOULDER,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    FeatureSnapshot,
    Keypoint,
    Observation,
)


def _bbox_size(observation: Observation) -> tuple[float, float]:
    x1, y1, x2, y2 = observation.bbox_xyxy
    return max(x2 - x1, 1.0), max(y2 - y1, 1.0)


def _midpoint(
    keypoints: tuple[Keypoint, ...], first: int, second: int, minimum: float
) -> tuple[float, float] | None:
    valid = [
        keypoints[index] for index in (first, second) if keypoints[index].confidence >= minimum
    ]
    if not valid:
        return None
    return (
        sum(point.x for point in valid) / len(valid),
        sum(point.y for point in valid) / len(valid),
    )


def torso_angle(observation: Observation, minimum: float) -> float | None:
    """수직 자세를 0도, 수평 자세를 90도로 표현한다."""

    if len(observation.keypoints) <= RIGHT_HIP:
        return None
    shoulder = _midpoint(observation.keypoints, LEFT_SHOULDER, RIGHT_SHOULDER, minimum)
    hip = _midpoint(observation.keypoints, LEFT_HIP, RIGHT_HIP, minimum)
    if shoulder is None or hip is None:
        return None
    dx = abs(hip[0] - shoulder[0])
    dy = abs(hip[1] - shoulder[1])
    if dx + dy < 1e-6:
        return None
    return math.degrees(math.atan2(dx, dy))


class TrackFeatureExtractor:
    """한 트랙의 최근 관측 이력과 기립 높이 기준값을 관리한다."""

    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config
        self.history: deque[Observation] = deque()
        self.upright_heights: deque[float] = deque(maxlen=40)

    def update(self, observation: Observation) -> FeatureSnapshot:
        self.history.append(observation)
        cutoff = observation.timestamp - self.config.history_sec
        while self.history and self.history[0].timestamp < cutoff:
            self.history.popleft()

        width, height = _bbox_size(observation)
        aspect = width / height
        _, y1, _, y2 = observation.bbox_xyxy
        center_y = ((y1 + y2) / 2.0) / max(observation.frame_height, 1)
        angle = torso_angle(observation, self.config.keypoint_confidence)
        quality = self._pose_quality(observation)

        previous_1s = self._nearest_before(observation.timestamp - 1.0)
        center_change = self._center_change(observation, previous_1s)
        angle_change = self._angle_change(angle, previous_1s)

        # 명확한 기립 상태에서만 개인별 화면상 높이 기준을 갱신한다.
        if (
            quality >= self.config.min_pose_quality
            and aspect < 0.75
            and angle is not None
            and angle < 35
        ):
            self.upright_heights.append(height)
        normal_height = statistics.median(self.upright_heights) if self.upright_heights else None
        height_ratio = height / normal_height if normal_height else None

        movement_1s = self._movement_score(window_sec=1.0)
        movement_5s = self._movement_score(window_sec=5.0)

        low_votes = 0
        available_votes = 1
        low_votes += aspect >= self.config.low_aspect_ratio
        if angle is not None:
            available_votes += 1
            low_votes += angle >= self.config.low_torso_angle_deg
        if height_ratio is not None:
            available_votes += 1
            low_votes += height_ratio <= self.config.low_height_ratio
        # 하나의 특징만으로 눕기를 단정하지 않는다. 가능한 특징의 과반을 요구한다.
        low_posture = quality >= self.config.min_pose_quality and low_votes >= max(
            2, available_votes // 2 + 1
        )

        low_motion = movement_1s is not None and movement_1s <= self.config.movement_low_threshold
        rapid = bool(
            center_change is not None
            and center_change >= self.config.rapid_center_drop
            and (
                (angle_change is not None and angle_change >= self.config.rapid_angle_change_deg)
                or aspect >= self.config.low_aspect_ratio
            )
        )

        return FeatureSnapshot(
            timestamp=observation.timestamp,
            aspect_ratio=aspect,
            center_y_normalized=center_y,
            center_y_change_1s=center_change,
            torso_angle_deg=angle,
            torso_angle_change_1s=angle_change,
            height_ratio=height_ratio,
            movement_score_1s=movement_1s,
            movement_score_5s=movement_5s,
            low_posture=low_posture,
            low_motion=low_motion,
            rapid_posture_change=rapid,
            pose_quality=quality,
        )

    def _nearest_before(self, target: float) -> Observation | None:
        candidates = [item for item in self.history if item.timestamp <= target]
        return candidates[-1] if candidates else None

    @staticmethod
    def _center_change(current: Observation, previous: Observation | None) -> float | None:
        if previous is None:
            return None
        current_y = (current.bbox_xyxy[1] + current.bbox_xyxy[3]) / 2.0
        previous_y = (previous.bbox_xyxy[1] + previous.bbox_xyxy[3]) / 2.0
        return (current_y - previous_y) / max(current.frame_height, 1)

    def _angle_change(
        self, current_angle: float | None, previous: Observation | None
    ) -> float | None:
        if current_angle is None or previous is None:
            return None
        previous_angle = torso_angle(previous, self.config.keypoint_confidence)
        return abs(current_angle - previous_angle) if previous_angle is not None else None

    def _pose_quality(self, observation: Observation) -> float:
        if not observation.keypoints:
            return 0.0
        valid_ratio = sum(
            point.confidence >= self.config.keypoint_confidence for point in observation.keypoints
        ) / len(observation.keypoints)
        return max(0.0, min(1.0, 0.7 * valid_ratio + 0.3 * observation.bbox_confidence))

    def _movement_score(self, window_sec: float) -> float | None:
        if len(self.history) < 2:
            return None
        latest = self.history[-1]
        samples = [item for item in self.history if item.timestamp >= latest.timestamp - window_sec]
        if len(samples) < 2:
            return None

        transition_scores: list[float] = []
        for previous, current in pairwise(samples):
            width, height = _bbox_size(current)
            diagonal = math.hypot(width, height)
            distances: list[float] = []
            for before, after in zip(previous.keypoints, current.keypoints):
                if (
                    before.confidence >= self.config.keypoint_confidence
                    and after.confidence >= self.config.keypoint_confidence
                ):
                    distances.append(math.hypot(after.x - before.x, after.y - before.y) / diagonal)
            if distances:
                # 일부 관절의 튐이 전체 움직임으로 확대되지 않도록 중앙값을 사용한다.
                transition_scores.append(statistics.median(distances))
        return statistics.median(transition_scores) if transition_scores else None
