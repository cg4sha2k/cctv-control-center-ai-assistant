"""포즈 특징의 시간적 순서를 판단하는 위험 후보 상태 머신."""

from __future__ import annotations

from cctv_support.config import AnalysisConfig
from cctv_support.domain import FeatureSnapshot, Observation, RiskTrigger, TrackState


class RiskStateMachine:
    def __init__(self, config: AnalysisConfig) -> None:
        self.config = config
        self.state = TrackState.NEW
        self.state_since: float | None = None
        self.low_since: float | None = None
        self.motion_low_since: float | None = None
        self.recovery_since: float | None = None
        self.cooldown_until: float | None = None
        self.saw_rapid_descent = False
        # 이 트랙이 한 번이라도 서 있는 상태로 관측됐는지 기록한다.
        self.saw_upright = False
        self.low_quality_sum = 0.0
        self.low_quality_count = 0

    def update(self, observation: Observation, feature: FeatureSnapshot) -> RiskTrigger | None:
        now = observation.timestamp
        if self.state_since is None:
            self.state_since = now

        # 포즈 품질이 낮으면 상태 시간을 진전시키지 않는다.
        if feature.pose_quality < self.config.min_pose_quality:
            return None

        self._update_timers(now, feature)

        if self.state == TrackState.COOLDOWN:
            if self.cooldown_until is not None and now >= self.cooldown_until:
                self._transition(
                    TrackState.LOW_POSTURE if feature.low_posture else TrackState.UPRIGHT, now
                )
            return None

        if self.state == TrackState.NEW:
            if (
                feature.low_posture
                and self._duration(self.low_since, now) >= self.config.low_confirm_sec
            ):
                self._transition(TrackState.INITIAL_LOW, now)
            elif not feature.low_posture:
                self._transition(TrackState.UPRIGHT, now)

        elif self.state == TrackState.UPRIGHT:
            if feature.rapid_posture_change:
                self.saw_rapid_descent = True
                self._transition(TrackState.RAPID_DESCENT, now)
            elif (
                feature.low_posture
                and self._duration(self.low_since, now) >= self.config.low_confirm_sec
            ):
                self._transition(TrackState.LOW_POSTURE, now)

        elif self.state == TrackState.RAPID_DESCENT:
            if feature.low_posture:
                self._transition(TrackState.LOW_POSTURE, now)
            elif self._duration(self.state_since, now) >= 2.0:
                self.saw_rapid_descent = False
                self._transition(TrackState.UPRIGHT, now)

        elif self.state in (TrackState.INITIAL_LOW, TrackState.LOW_POSTURE):
            if not feature.low_posture:
                self._begin_or_finish_recovery(now)
            elif self._motion_low_long_enough(now):
                self._transition(TrackState.IMMOBILE, now)
            elif self.saw_rapid_descent and self._low_posture_long_enough(now):
                # 실외 원거리 Pose는 누운 뒤에도 관절 좌표가 흔들릴 수 있다.
                # 명확한 급하강 경로가 선행했다면 저동작 없이도 Gemini 검토 후보로 보낸다.
                return self._emit_trigger(observation, feature, require_low_motion=False)

        elif self.state == TrackState.IMMOBILE:
            if not feature.low_posture:
                self._begin_or_finish_recovery(now)
            elif not feature.low_motion:
                self._transition(TrackState.LOW_POSTURE, now)
            elif (
                self._duration(self.low_since, now) >= self.config.risk_low_duration_sec
                and self._initial_low_plausible()
            ):
                return self._emit_trigger(observation, feature, require_low_motion=True)

        return None

    def _initial_low_plausible(self) -> bool:
        """처음부터 낮은 자세였던 트랙이 사람일 만큼 포즈가 뚜렷했는지 확인한다.

        급하강이나 기립을 본 트랙은 사람으로 보고 그대로 통과시킨다.
        """

        threshold = self.config.initial_low_min_pose_quality
        if threshold <= 0 or self.saw_rapid_descent or self.saw_upright:
            return True
        if self.low_quality_count == 0:
            return False
        return self.low_quality_sum / self.low_quality_count >= threshold

    def _update_timers(self, now: float, feature: FeatureSnapshot) -> None:
        if feature.low_posture:
            self.low_since = self.low_since if self.low_since is not None else now
            self.recovery_since = None
            self.low_quality_sum += feature.pose_quality
            self.low_quality_count += 1
        else:
            self.recovery_since = self.recovery_since if self.recovery_since is not None else now

        if feature.low_motion:
            self.motion_low_since = (
                self.motion_low_since if self.motion_low_since is not None else now
            )
        else:
            self.motion_low_since = None

    def _begin_or_finish_recovery(self, now: float) -> None:
        if self._duration(self.recovery_since, now) >= self.config.recovery_confirm_sec:
            self.low_since = None
            self.motion_low_since = None
            self.saw_rapid_descent = False
            self.low_quality_sum = 0.0
            self.low_quality_count = 0
            self._transition(TrackState.UPRIGHT, now)

    def _motion_low_long_enough(self, now: float) -> bool:
        return self._duration(self.motion_low_since, now) >= self.config.immobile_confirm_sec

    def _low_posture_long_enough(self, now: float) -> bool:
        return self._duration(self.low_since, now) >= self.config.risk_low_duration_sec

    def _emit_trigger(
        self,
        observation: Observation,
        feature: FeatureSnapshot,
        *,
        require_low_motion: bool,
    ) -> RiskTrigger:
        trigger = self._build_trigger(observation, feature, require_low_motion=require_low_motion)
        self.cooldown_until = observation.timestamp + self.config.cooldown_sec
        self._transition(TrackState.COOLDOWN, observation.timestamp)
        return trigger

    def _build_trigger(
        self,
        observation: Observation,
        feature: FeatureSnapshot,
        *,
        require_low_motion: bool,
    ) -> RiskTrigger:
        reasons = ["PROLONGED_LOW_POSTURE"]
        if require_low_motion:
            reasons.append("LOW_MOTION")
        path = "initial_low_then_immobile"
        if self.saw_rapid_descent:
            reasons.insert(0, "RAPID_POSTURE_CHANGE")
            path = (
                "rapid_descent_then_immobile"
                if require_low_motion
                else "rapid_descent_then_low_posture"
            )
        return RiskTrigger(
            camera_id=observation.camera_id,
            tracker_epoch=observation.tracker_epoch,
            track_id=observation.track_id,
            track_key=observation.track_key,
            triggered_at=observation.timestamp,
            triggered_at_iso=observation.wall_time_iso,
            trigger_path=path,
            reason_codes=tuple(reasons),
            low_posture_duration_sec=self._duration(self.low_since, observation.timestamp),
            low_motion_duration_sec=self._duration(self.motion_low_since, observation.timestamp),
            feature=feature,
        )

    def _transition(self, state: TrackState, now: float) -> None:
        if state == TrackState.UPRIGHT:
            self.saw_upright = True
        self.state = state
        self.state_since = now

    @staticmethod
    def _duration(start: float | None, now: float) -> float:
        return max(0.0, now - start) if start is not None else 0.0
