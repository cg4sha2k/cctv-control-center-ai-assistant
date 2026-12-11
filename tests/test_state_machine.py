from dataclasses import replace

from cctv_support.config import AnalysisConfig
from cctv_support.domain import FeatureSnapshot, Keypoint, Observation, TrackState
from cctv_support.state_machine import RiskStateMachine

BASE = FeatureSnapshot(
    timestamp=0,
    aspect_ratio=1.2,
    center_y_normalized=0.7,
    center_y_change_1s=0.2,
    torso_angle_deg=80,
    torso_angle_change_1s=50,
    height_ratio=0.5,
    movement_score_1s=0.01,
    movement_score_5s=0.01,
    low_posture=True,
    low_motion=True,
    rapid_posture_change=False,
    pose_quality=0.9,
)


def obs(timestamp: float) -> Observation:
    return Observation(
        camera_id="CAM-1",
        tracker_epoch=0,
        track_id=7,
        timestamp=timestamp,
        wall_time_iso=f"2026-01-01T00:00:{int(timestamp):02d}+09:00",
        frame_width=1920,
        frame_height=1080,
        bbox_xyxy=(0, 0, 100, 50),
        bbox_confidence=0.9,
        keypoints=tuple(Keypoint(0, 0, 0.9) for _ in range(17)),
    )


def test_initial_low_path_emits_one_candidate() -> None:
    config = AnalysisConfig(
        low_confirm_sec=0.5, immobile_confirm_sec=1.0, risk_low_duration_sec=2.0
    )
    machine = RiskStateMachine(config)
    triggers = []
    for timestamp in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        trigger = machine.update(obs(timestamp), replace(BASE, timestamp=timestamp))
        if trigger:
            triggers.append(trigger)
    assert len(triggers) == 1
    assert triggers[0].trigger_path == "initial_low_then_immobile"
    assert machine.state == TrackState.COOLDOWN


def test_low_quality_does_not_advance_state() -> None:
    machine = RiskStateMachine(AnalysisConfig())
    machine.update(obs(0), replace(BASE, pose_quality=0.1))
    machine.update(obs(10), replace(BASE, timestamp=10, pose_quality=0.1))
    assert machine.state == TrackState.NEW


def test_rapid_descent_then_prolonged_low_emits_without_low_motion() -> None:
    config = AnalysisConfig(low_confirm_sec=0.5, risk_low_duration_sec=2.0)
    machine = RiskStateMachine(config)

    upright = replace(BASE, low_posture=False, low_motion=False)
    rapid = replace(
        upright,
        timestamp=0.5,
        rapid_posture_change=True,
    )
    low_moving = replace(
        BASE,
        low_motion=False,
        movement_score_1s=0.08,
    )

    assert machine.update(obs(0.0), replace(upright, timestamp=0.0)) is None
    assert machine.update(obs(0.5), rapid) is None
    assert machine.update(obs(1.0), replace(low_moving, timestamp=1.0)) is None
    assert machine.update(obs(2.0), replace(low_moving, timestamp=2.0)) is None
    trigger = machine.update(obs(3.0), replace(low_moving, timestamp=3.0))

    assert trigger is not None
    assert trigger.trigger_path == "rapid_descent_then_low_posture"
    assert trigger.reason_codes == ("RAPID_POSTURE_CHANGE", "PROLONGED_LOW_POSTURE")
    assert machine.state == TrackState.COOLDOWN


def _run(machine: RiskStateMachine, frames: list[FeatureSnapshot]) -> list:
    triggers = []
    for feature in frames:
        trigger = machine.update(obs(feature.timestamp), feature)
        if trigger:
            triggers.append(trigger)
    return triggers


GATED = AnalysisConfig(
    low_confirm_sec=0.5,
    immobile_confirm_sec=1.0,
    risk_low_duration_sec=2.0,
    initial_low_min_pose_quality=0.65,
)
TIMES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def test_initial_low_with_weak_pose_is_blocked() -> None:
    # 주차 차량처럼 처음부터 낮고 포즈가 흐릿한 트랙은 후보를 만들지 않는다.
    machine = RiskStateMachine(GATED)
    frames = [replace(BASE, timestamp=t, pose_quality=0.5) for t in TIMES]
    assert _run(machine, frames) == []
    assert machine.state == TrackState.IMMOBILE


def test_initial_low_with_clear_pose_still_emits() -> None:
    machine = RiskStateMachine(GATED)
    frames = [replace(BASE, timestamp=t, pose_quality=0.8) for t in TIMES]
    triggers = _run(machine, frames)
    assert len(triggers) == 1
    assert triggers[0].trigger_path == "initial_low_then_immobile"


def test_quality_gate_skips_tracks_seen_upright() -> None:
    # 서 있다가 낮아진 트랙은 사람으로 보므로 품질 조건을 적용하지 않는다.
    machine = RiskStateMachine(GATED)
    upright = replace(BASE, timestamp=0.0, low_posture=False, low_motion=False)
    frames = [upright] + [
        replace(BASE, timestamp=t, pose_quality=0.5) for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    ]
    triggers = _run(machine, frames)
    assert machine.saw_upright
    assert len(triggers) == 1
