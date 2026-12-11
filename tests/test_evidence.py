import json

from cctv_support.config import EvidenceConfig
from cctv_support.domain import FeatureSnapshot, RiskTrigger
from cctv_support.evidence import CandidateCollector, EvidenceBuffer, EvidenceFrame


def test_candidate_bundle_contains_json_and_frames(tmp_path) -> None:
    config = EvidenceConfig(
        output_dir=str(tmp_path),
        buffer_sec=12,
        post_event_sec=1,
        frame_offsets_sec=[-1, 0, 1],
        max_frame_gap_sec=0.1,
    )
    buffer = EvidenceBuffer(buffer_sec=12, evidence_fps=10)
    for timestamp in (9.0, 10.0, 11.0):
        buffer.add(
            EvidenceFrame(timestamp, "2026-01-01T00:00:00+09:00", b"jpeg" + bytes([int(timestamp)]))
        )

    feature = FeatureSnapshot(
        timestamp=10,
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
        rapid_posture_change=True,
        pose_quality=0.9,
    )
    trigger = RiskTrigger(
        camera_id="CAM-1",
        tracker_epoch=0,
        track_id=3,
        track_key="CAM-1:0:3",
        triggered_at=10,
        triggered_at_iso="2026-01-01T00:00:10+09:00",
        trigger_path="rapid_descent_then_immobile",
        reason_codes=("RAPID_POSTURE_CHANGE", "LOW_MOTION"),
        low_posture_duration_sec=5,
        low_motion_duration_sec=3,
        feature=feature,
    )
    collector = CandidateCollector(config, buffer)
    collector.submit(trigger)
    directories = collector.finalize_ready(11)

    assert len(directories) == 1
    payload = json.loads((directories[0] / "candidate.json").read_text(encoding="utf-8"))
    assert payload["downstream"]["status"] == "READY_FOR_MULTIMODAL_REVIEW"
    assert len(payload["evidence"]["frames"]) == 3
