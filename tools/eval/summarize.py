"""run_batch.py 결과 JSON을 도메인별 지표로 집계하고 후보 대표 프레임 모음 이미지를 만든다.

지표(영상 단위 라벨 기준):
- 낙상 영상: 후보가 1건 이상 나온 영상 비율(영상 단위 recall)과 95% Wilson 구간
- 비낙상 영상: 후보 수, 영상 시간, 시간당 후보 수. 후보 0건이면 rule of three 상한(3/시간)

시간 구간 라벨이 없으므로 낙상 영상에서 나온 후보가 실제 낙상 인물인지는 대표 프레임을
육안으로 확인해야 한다. 이 수치는 확정 경보 정확도가 아니라 후보 단계 지표다.

사용:
  python tools/eval/summarize.py --run-dir /mnt/d/CCTV_DATA/EVAL/runs/outdoor_rsu_v1
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def load_results(run_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((run_dir / "results").glob("*.json"))
    ]


def summarize(results: list[dict]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for result in results:
        groups[(result["dataset"], result["domain"], result["label"])].append(result)
    rows = []
    for (dataset, domain, label), items in sorted(groups.items()):
        ok = [r for r in items if r.get("status") == "ok"]
        hours = sum((r.get("duration_sec") or 0.0) for r in ok) / 3600.0
        candidates = sum(len(r["candidates"]) for r in ok)
        with_candidate = sum(1 for r in ok if r["candidates"])
        row: dict[str, object] = {
            "dataset": dataset,
            "domain": domain,
            "label": label,
            "videos": len(items),
            "errors": len(items) - len(ok),
            "hours": round(hours, 2),
            "videos_with_candidate": with_candidate,
            "candidates": candidates,
            "processing_hours": round(sum(r["processing_sec"] for r in ok) / 3600.0, 2),
        }
        if label == "fall":
            low, high = wilson(with_candidate, len(ok))
            row["video_recall"] = round(with_candidate / len(ok), 3) if ok else ""
            row["recall_95ci"] = f"{low:.2f}-{high:.2f}" if ok else ""
        else:
            row["candidates_per_hour"] = round(candidates / hours, 3) if hours else ""
            # 후보가 0건이어도 0이 아니라 "이 정도 이하"라는 상한으로 읽어야 한다.
            row["per_hour_upper95_if_zero"] = (
                round(3.0 / hours, 3) if hours and candidates == 0 else ""
            )
        rows.append(row)
    return rows


def write_contact_sheets(results: list[dict], out_dir: Path, per_sheet: int = 24) -> list[Path]:
    import cv2
    import numpy as np

    tiles_by_key: dict[str, list] = defaultdict(list)
    for result in results:
        for candidate in result["candidates"]:
            frame = Path(candidate["candidate_dir"]) / "frame_p0_0s.jpg"
            if not frame.exists():
                continue
            image = cv2.imread(str(frame))
            if image is None:
                continue
            tile = cv2.resize(image, (480, int(480 * image.shape[0] / image.shape[1])))
            tile = cv2.resize(tile, (480, 270))
            text = f"{result['video_id'][-34:]} t={candidate['video_time_sec']:.1f}"
            cv2.rectangle(tile, (0, 0), (480, 22), (0, 0, 0), -1)
            cv2.putText(tile, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            tiles_by_key[f"{result['dataset']}_{result['label']}"].append(tile)

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for key, tiles in tiles_by_key.items():
        for start in range(0, len(tiles), per_sheet):
            chunk = tiles[start : start + per_sheet]
            while len(chunk) % 4:
                chunk.append(np.zeros_like(chunk[0]))
            sheet = np.vstack([np.hstack(chunk[i : i + 4]) for i in range(0, len(chunk), 4)])
            path = out_dir / f"{key}_{start // per_sheet + 1:02d}.jpg"
            cv2.imwrite(str(path), sheet)
            written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--no-sheets", action="store_true")
    args = parser.parse_args()
    results = load_results(args.run_dir)
    rows = summarize(results)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.run_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with (args.run_dir / "candidates.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "video_id",
                "dataset",
                "domain",
                "label",
                "camera",
                "video_time_sec",
                "trigger_path",
                "candidate_dir",
            ]
        )
        for result in results:
            for c in result["candidates"]:
                writer.writerow(
                    [
                        result["video_id"],
                        result["dataset"],
                        result["domain"],
                        result["label"],
                        result.get("camera", ""),
                        c["video_time_sec"],
                        c["trigger_path"],
                        c["candidate_dir"],
                    ]
                )
    for row in rows:
        print(row)
    if not args.no_sheets:
        for path in write_contact_sheets(results, args.run_dir / "contact_sheets"):
            print("모음 이미지:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
