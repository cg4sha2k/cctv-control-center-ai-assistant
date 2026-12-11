"""진단 CSV에 기록된 특징으로 상태 머신만 다시 실행한다.

YOLO 추론 없이 상태 머신 규칙과 그 임계값(analysis 절)을 바꿨을 때 후보가 어떻게
달라지는지 몇 초 안에 확인하기 위한 도구다. 특징값(low_posture 등)은 기록된 값을 그대로
쓰므로, 특징 추출 임계값(low_aspect_ratio 등)을 바꾼 효과는 재현하지 않는다.

트랙 묶음: history_key 열이 있으면(handoff 이후에도 같은 분석 이력) 그것으로 묶고,
없으면 track_key로 묶는다. history_key가 없는 옛 로그는 handoff가 있던 영상에서
실제 실행 결과와 다를 수 있다.

사용:
  python tools/eval/replay_state_machine.py --config config/outdoor_rsu_v2.yaml \
      --diagnostics /mnt/d/CCTV_DATA/EVAL/runs/outdoor_rsu_v2/diagnostics \
      --out /mnt/d/CCTV_DATA/EVAL/runs/outdoor_rsu_v2/replay_v2.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from cctv_support.config import load_config
from cctv_support.domain import FeatureSnapshot, Observation
from cctv_support.state_machine import RiskStateMachine


def _float(value: str) -> float | None:
    return None if value in ("", "None") else float(value)


def _feature(row: dict[str, str]) -> FeatureSnapshot:
    return FeatureSnapshot(
        timestamp=float(row["timestamp_sec"]),
        aspect_ratio=float(row["aspect_ratio"]),
        center_y_normalized=float(row["center_y_normalized"]),
        center_y_change_1s=_float(row["center_y_change_1s"]),
        torso_angle_deg=_float(row["torso_angle_deg"]),
        torso_angle_change_1s=_float(row["torso_angle_change_1s"]),
        height_ratio=_float(row["height_ratio"]),
        movement_score_1s=_float(row["movement_score_1s"]),
        movement_score_5s=_float(row["movement_score_5s"]),
        low_posture=row["low_posture"] == "True",
        low_motion=row["low_motion"] == "True",
        rapid_posture_change=row["rapid_posture_change"] == "True",
        pose_quality=float(row["pose_quality"]),
    )


def _observation(row: dict[str, str]) -> Observation:
    return Observation(
        camera_id=row["camera_id"],
        tracker_epoch=int(row["tracker_epoch"]),
        track_id=int(row["track_id"]),
        timestamp=float(row["timestamp_sec"]),
        wall_time_iso=row["wall_time_iso"],
        frame_width=0,
        frame_height=0,
        bbox_xyxy=(
            float(row["bbox_x1"]),
            float(row["bbox_y1"]),
            float(row["bbox_x2"]),
            float(row["bbox_y2"]),
        ),
        bbox_confidence=float(row["bbox_confidence"]),
        keypoints=(),
    )


def replay_file(path: Path, config) -> tuple[list[dict[str, object]], int]:
    """한 영상의 진단 CSV를 재실행해 후보 목록과 원래 기록된 후보 수를 돌려준다."""

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row.get("history_key") or row["track_key"]].append(row)
    recorded = sum(row["triggered"] == "1" for row in rows)
    triggers: list[dict[str, object]] = []
    for key, items in groups.items():
        machine = RiskStateMachine(config.analysis)
        for row in sorted(items, key=lambda item: float(item["timestamp_sec"])):
            trigger = machine.update(_observation(row), _feature(row))
            if trigger is not None:
                triggers.append(
                    {
                        "history_key": key,
                        "track_id": trigger.track_id,
                        "video_time_sec": round(trigger.triggered_at, 3),
                        "trigger_path": trigger.trigger_path,
                    }
                )
    return triggers, recorded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--diagnostics", required=True, type=Path, help="영상별 하위 폴더의 상위")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)

    files = sorted(args.diagnostics.glob("*/*_features.csv"))
    fields = ["video_id", "recorded_candidates", "replay_candidates", "times", "paths"]
    changed = 0
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for path in files:
            triggers, recorded = replay_file(path, config)
            changed += recorded != len(triggers)
            writer.writerow(
                {
                    "video_id": path.parent.name,
                    "recorded_candidates": recorded,
                    "replay_candidates": len(triggers),
                    "times": ";".join(str(t["video_time_sec"]) for t in triggers),
                    "paths": ";".join(str(t["trigger_path"]) for t in triggers),
                }
            )
    print(f"영상 {len(files)}개 재실행, 기록과 후보 수가 다른 영상 {changed}개 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
