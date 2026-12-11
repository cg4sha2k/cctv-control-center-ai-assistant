from cctv_support.config import AnalysisConfig
from cctv_support.domain import Keypoint, Observation
from cctv_support.features import TrackFeatureExtractor, torso_angle


def observation(timestamp: float, horizontal: bool = False) -> Observation:
    points = [Keypoint(50, 50, 0.9) for _ in range(17)]
    if horizontal:
        points[5] = Keypoint(30, 70, 0.9)
        points[6] = Keypoint(30, 90, 0.9)
        points[11] = Keypoint(80, 70, 0.9)
        points[12] = Keypoint(80, 90, 0.9)
        bbox = (20.0, 60.0, 120.0, 120.0)
    else:
        points[5] = Keypoint(40, 30, 0.9)
        points[6] = Keypoint(60, 30, 0.9)
        points[11] = Keypoint(40, 80, 0.9)
        points[12] = Keypoint(60, 80, 0.9)
        bbox = (30.0, 20.0, 70.0, 140.0)
    return Observation(
        camera_id="CAM-1",
        tracker_epoch=0,
        track_id=1,
        timestamp=timestamp,
        wall_time_iso="2026-01-01T00:00:00+09:00",
        frame_width=200,
        frame_height=200,
        bbox_xyxy=bbox,
        bbox_confidence=0.9,
        keypoints=tuple(points),
    )


def test_torso_angle_distinguishes_vertical_and_horizontal() -> None:
    assert torso_angle(observation(0), 0.3) == 0.0
    assert torso_angle(observation(0, horizontal=True), 0.3) == 90.0


def test_horizontal_pose_is_low_after_upright_baseline() -> None:
    extractor = TrackFeatureExtractor(AnalysisConfig())
    extractor.update(observation(0))
    snapshot = extractor.update(observation(1, horizontal=True))
    assert snapshot.low_posture is True
    assert snapshot.height_ratio is not None
