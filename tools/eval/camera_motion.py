"""영상별 카메라 움직임을 추정해 고정 카메라(감시카메라형)와 이동 카메라를 나눈다.

OOPS 같은 실제 사고 영상은 대부분 휴대폰 촬영이라 카메라가 움직인다. 현재 파이프라인은
고정형 CCTV를 전제로 하므로, 결과를 해석할 때 고정 카메라 클립을 따로 집계해야 한다.

방법: 4FPS로 축소 흑백 프레임을 뽑아 인접 프레임 사이 전역 이동량을 위상 상관으로
추정한다. 사람 움직임보다 배경(화면 대부분)이 우세하므로 카메라 팬·흔들림이 잡힌다.
화면 폭 대비 이동량의 중앙값과 큰 이동 비율로 static / moving을 나눈다.
이 분류는 거친 자동 판정이므로 대표 장면은 육안으로 다시 확인한다.

사용:
  python tools/eval/camera_motion.py --videos /mnt/d/CCTV_DATA/OOPS_FALL/video/falls \
      --out /mnt/d/CCTV_DATA/OOPS_FALL/camera_motion.csv
"""

from __future__ import annotations

import argparse
import csv
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SAMPLE_FPS = 4.0
WIDTH = 320
# 화면 폭 대비 이동량 기준. 0.5%는 320px 기준 약 1.6px로 압축 잡음 수준이다.
STATIC_MEDIAN = 0.005
LARGE_SHIFT = 0.02
STATIC_LARGE_RATIO = 0.10


def measure(path: str) -> dict[str, object]:
    import cv2
    import numpy as np

    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / SAMPLE_FPS))
    previous = None
    shifts: list[float] = []
    index = 0
    width = height = 0
    while True:
        ok = capture.grab()
        if not ok:
            break
        if index % step == 0:
            ok, frame = capture.retrieve()
            if not ok:
                break
            height, width = frame.shape[:2]
            small = cv2.resize(frame, (WIDTH, max(1, int(WIDTH * height / width))))
            gray = np.float32(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            if previous is not None:
                (dx, dy), _ = cv2.phaseCorrelate(previous, gray)
                shifts.append(float(np.hypot(dx, dy)) / WIDTH)
            previous = gray
        index += 1
    capture.release()
    if not shifts:
        return {"path": path, "camera": "unknown", "median_shift": "", "large_ratio": ""}
    median_shift = statistics.median(shifts)
    large_ratio = sum(s > LARGE_SHIFT for s in shifts) / len(shifts)
    static = median_shift <= STATIC_MEDIAN and large_ratio <= STATIC_LARGE_RATIO
    return {
        "path": path,
        "camera": "static" if static else "moving",
        "median_shift": round(median_shift, 5),
        "large_ratio": round(large_ratio, 3),
        "width": width,
        "height": height,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths = sorted(str(p) for p in args.videos.glob("*.mp4"))
    with ProcessPoolExecutor(args.workers) as executor:
        rows = list(executor.map(measure, paths, chunksize=4))
    fields = ["path", "camera", "median_shift", "large_ratio", "width", "height"]
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts: dict[str, int] = {}
    for row in rows:
        counts[str(row["camera"])] = counts.get(str(row["camera"]), 0) + 1
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
