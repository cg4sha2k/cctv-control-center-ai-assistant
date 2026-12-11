from cctv_support.config import AppConfig
from cctv_support.domain import Keypoint, Observation
from cctv_support.pipeline import CCTVLocalPipeline


def observation(track_id: int, timestamp: float, center_x: float) -> Observation:
    return Observation(
        camera_id="CAM-1",
        tracker_epoch=0,
        track_id=track_id,
        timestamp=timestamp,
        wall_time_iso="2026-01-01T00:00:00+09:00",
        frame_width=1920,
        frame_height=1080,
        bbox_xyxy=(center_x - 50, 400, center_x + 50, 600),
        bbox_confidence=0.9,
        keypoints=tuple(Keypoint(0, 0, 0.9) for _ in range(17)),
    )


def test_center_distance_is_normalized_by_previous_bbox() -> None:
    previous = observation(track_id=1, timestamp=0.0, center_x=500)
    nearby = observation(track_id=2, timestamp=1.0, center_x=550)
    far = observation(track_id=3, timestamp=1.0, center_x=900)

    assert CCTVLocalPipeline._normalized_center_distance(nearby, previous) < 0.25
    assert CCTVLocalPipeline._normalized_center_distance(far, previous) > 1.5


def test_track_handoff_moves_runtime_to_new_id() -> None:
    config = AppConfig()
    config.runtime.track_handoff_max_sec = 2.0
    pipeline = CCTVLocalPipeline(config)
    previous = observation(track_id=1, timestamp=10.0, center_x=500)

    # 실제 생성 경로와 동일한 타입을 얻기 위해 작은 내부 처리 대신 명시적으로 만든다.
    from cctv_support.features import TrackFeatureExtractor
    from cctv_support.pipeline import TrackRuntime
    from cctv_support.state_machine import RiskStateMachine

    runtime = TrackRuntime(
        extractor=TrackFeatureExtractor(config.analysis),
        state_machine=RiskStateMachine(config.analysis),
        last_seen=previous.timestamp,
        last_observation=previous,
    )
    pipeline.tracks[previous.track_key] = runtime

    current = observation(track_id=9, timestamp=11.0, center_x=540)
    result = pipeline._take_handoff_runtime(current, {current.track_key})

    assert result is runtime
    assert previous.track_key not in pipeline.tracks
    assert pipeline.tracks[current.track_key] is runtime
