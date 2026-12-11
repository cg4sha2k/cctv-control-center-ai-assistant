"""시간 구간 라벨이 있는 낙상 영상에서 후보를 '낙상 구간 안/밖'으로 나눠 집계한다.

run_batch.py 결과(results/*.json)와 이벤트 구간 CSV를 받아 후보마다 분류한다.
- hit   : event_start - pre_margin <= t <= event_end + post_margin
- pre   : 낙상 구간 시작 전 후보 (라벨상 낙상 없는 구간 → 오탐 후보)
- post  : 낙상 구간이 끝난 뒤 후보 (라벨 없음, 육안 확인 대상)
진단 CSV(--diagnostics 실행)가 있으면 후보 순간의 bbox를 원본 프레임에 그려 확인용 이미지를 만든다.
이 수치도 후보 단계 지표이며 확정 경보 정확도가 아니다.

이벤트 CSV 열: video_id, event_start_s, event_end_s, duration_s, include(1/0), quick_recovery(1/0), note

사용(프로젝트 루트, venv 활성화 상태):
  python tools/eval/score_time_window.py --run-dir /mnt/d/CCTV_DATA/EVAL/runs/aihub71850_v2 \
      --events /mnt/d/CCTV_DATA/EVAL/manifests/aihub71850_events.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def find_bbox(diag_dir: Path, track_id: int, t: float) -> list[float] | None:
    best = None
    for path in diag_dir.glob("*_features.csv"):
        with path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if int(row["track_id"]) != track_id or not row["bbox_x1"]:
                    continue
                gap = abs(float(row["timestamp_sec"]) - t)
                if best is None or gap < best[0]:
                    best = (gap, [float(row[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")])
    return best[1] if best and best[0] < 0.6 else None


def draw_check(video: str, t: float, bbox: list[float] | None, label: str, out: Path) -> None:
    import cv2

    capture = cv2.VideoCapture(video)
    capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        return
    if bbox:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
    scale = 960.0 / frame.shape[1]
    frame = cv2.resize(frame, None, fx=scale, fy=scale)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--pre-margin", type=float, default=2.0)
    parser.add_argument("--post-margin", type=float, default=10.0)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()

    with args.events.open(encoding="utf-8", newline="") as file:
        events = {row["video_id"]: row for row in csv.DictReader(file)}
    out_dir = args.run_dir / "time_window"
    video_rows, cand_rows = [], []
    for path in sorted((args.run_dir / "results").glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        ev = events.get(result["video_id"])
        if ev is None:
            continue
        start, end = float(ev["event_start_s"]), float(ev["event_end_s"])
        counts = {"hit": 0, "pre": 0, "post": 0}
        first_hit = None
        for cand in result["candidates"]:
            t = float(cand["video_time_sec"])
            if t < start - args.pre_margin:
                kind = "pre"
            elif t <= end + args.post_margin:
                kind = "hit"
                first_hit = t if first_hit is None else first_hit
            else:
                kind = "post"
            counts[kind] += 1
            bbox = find_bbox(args.run_dir / "diagnostics" / result["video_id"], int(cand["track_id"]), t)
            image = out_dir / "checks" / f"{result['video_id']}_{t:07.1f}_{kind}.jpg"
            if not args.no_images:
                draw_check(result["path"], t, bbox, f"{result['video_id']} t={t:.1f}s {kind} event {start:.1f}-{end:.1f}", image)
            cand_rows.append({
                "video_id": result["video_id"], "time_s": round(t, 2), "kind": kind,
                "trigger_path": cand["trigger_path"], "track_id": cand["track_id"],
                "bbox": ";".join(f"{v:.0f}" for v in bbox) if bbox else "", "check_image": str(image),
            })
        video_rows.append({
            "video_id": result["video_id"], "status": result.get("status"), "include": ev["include"],
            "quick_recovery": ev["quick_recovery"], "event_start_s": start, "event_end_s": end,
            "duration_s": result.get("duration_sec"), "candidates": len(result["candidates"]),
            "hit": counts["hit"], "pre": counts["pre"], "post": counts["post"],
            "first_hit_delay_s": round(first_hit - start, 2) if first_hit is not None else "",
            "note": ev.get("note", ""),
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("videos.csv", video_rows), ("candidates.csv", cand_rows)):
        if rows:
            with (out_dir / name).open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    inc = [r for r in video_rows if r["include"] == "1" and r["status"] == "ok"]
    hit = sum(1 for r in inc if r["hit"])
    pre_s = sum(min(r["event_start_s"], r["duration_s"] or 0) for r in inc)
    print(f"included videos {len(inc)}  hit {hit}  pre-event candidates {sum(r['pre'] for r in inc)} "
          f"in {pre_s/60:.1f} min  post {sum(r['post'] for r in inc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
