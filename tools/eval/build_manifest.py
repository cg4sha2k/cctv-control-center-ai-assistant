"""D:\\CCTV_DATA 아래에 받아 둔 데이터셋을 하나의 평가 매니페스트 CSV로 모은다.

라벨은 영상 단위다(fall: 영상 안에 낙상이 있음, nofall: 낙상 없음). 시간 구간 라벨은 아직
없으므로 양성은 "영상 안에서 후보가 1건 이상 나왔는가"로만 본다.

domain은 결과를 섞지 않고 따로 집계하기 위한 값이다.
- outdoor_rsu      : 실외 고정형 3m RSU(기존 기준선)
- outdoor_drone    : 같은 실외 장면의 드론 고각 시점
- outdoor_rgb      : MEVA 실외 고정형 감시 카메라
- outdoor_thermal  : MEVA 실외 열화상
- indoor_sitting   : MEVA 실내 대합실·식당 등 앉기 장면
- indoor_cctv      : MCFD 실내 고정 IP 카메라
- indoor_home      : CAUCAFall, GMDCSA-24 가정 환경

사용:
  python tools/eval/build_manifest.py --root /mnt/d/CCTV_DATA --out /mnt/d/CCTV_DATA/EVAL/manifests/all.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

FIELDS = [
    "video_id",
    "dataset",
    "path",
    "label",
    "domain",
    "group",
    "camera",
    "night",
    "crop_rect",
    "note",
]
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv"}


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def _videos(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )


def rsu_rows(root: Path) -> list[dict[str, str]]:
    rows = []
    base = root / "OUTDOOR_TRAFFIC_FALL_RSU"
    for path in sorted(base.glob("scenario_*/RSU_*_fall.MOV")):
        label = "fall" if "with_fall" in path.name else "nofall"
        rows.append(
            {
                "video_id": f"RSU_{path.stem}",
                "dataset": "RSU",
                "path": str(path),
                "label": label,
                "domain": "outdoor_rsu",
                "group": path.parent.name,
                "camera": "RSU",
                "night": "0",
            }
        )
    for path in sorted((base / "drone").glob("scenario_*/Drone_*_fall.MP4")):
        label = "fall" if "with_fall" in path.name else "nofall"
        rows.append(
            {
                "video_id": f"DRONE_{path.stem}",
                "dataset": "RSU_DRONE",
                "path": str(path),
                "label": label,
                "domain": "outdoor_drone",
                "group": path.parent.name,
                "camera": "Drone",
                "night": "0",
            }
        )
    return rows


def meva_rows(root: Path) -> list[dict[str, str]]:
    base = root / "MEVA_SUBSET"
    manifest = base / "manifest.csv"
    if not manifest.exists():
        return []
    rows = []
    with manifest.open(encoding="utf-8", newline="") as file:
        for item in csv.DictReader(file):
            path = base / "video" / item["date"] / item["file"]
            if not path.exists():
                continue
            domain = {
                "outdoor_rgb": "outdoor_rgb",
                "thermal": "outdoor_thermal",
                "indoor_sitting": "indoor_sitting",
            }[item["group"]]
            rows.append(
                {
                    "video_id": f"MEVA_{_safe(Path(item['file']).stem)}",
                    "dataset": "MEVA",
                    "path": str(path),
                    "label": "nofall",
                    "domain": domain,
                    "group": item["site"],
                    "camera": item["camera"],
                    "night": item["night"],
                }
            )
    return rows


def cauca_rows(root: Path) -> list[dict[str, str]]:
    rows = []
    for path in _videos(root / "CAUCAFall"):
        activity = path.parent.name
        subject = path.parent.parent.name
        rows.append(
            {
                "video_id": f"CAUCA_{_safe(subject)}_{_safe(activity)}",
                "dataset": "CAUCAFall",
                "path": str(path),
                "label": "fall" if activity.lower().startswith("fall") else "nofall",
                "domain": "indoor_home",
                "group": activity,
                "camera": subject,
                "night": "",
            }
        )
    return rows


def gmdcsa_rows(root: Path) -> list[dict[str, str]]:
    rows = []
    base = root / "GMDCSA24" / "data"
    for path in _videos(base):
        parts = [p.lower() for p in path.relative_to(base).parts]
        if "fall" in parts:
            label = "fall"
        elif "adl" in parts:
            label = "nofall"
        else:
            continue
        subject = next(
            (p for p in path.relative_to(base).parts if p.lower().startswith("subject")), ""
        )
        rows.append(
            {
                "video_id": f"GMDCSA_{_safe(subject)}_{label}_{_safe(path.stem)}",
                "dataset": "GMDCSA24",
                "path": str(path),
                "label": label,
                "domain": "indoor_home",
                "group": label,
                "camera": subject,
                "night": "",
            }
        )
    return rows


def mcfd_rows(root: Path) -> list[dict[str, str]]:
    rows = []
    # 원본 AVI 헤더는 120FPS로 잘못 기록되어 있어 헤더만 30FPS로 고친 사본을 쓴다.
    # 사본이 없으면 시간 특징이 4배 압축되므로 MCFD를 매니페스트에 넣지 않는다.
    # (tools/datasets/fix_mcfd_fps.py 참고)
    for path in _videos(root / "MCFD" / "data_fps30"):
        match = re.search(r"chute(\d+)", str(path).lower())
        if not match:
            continue
        scenario = int(match.group(1))
        # 기술 보고서: 1~22번 시나리오는 낙상 포함, 23·24번은 비낙상 혼동 동작만 포함.
        # 단, 23번 프레임 라벨에도 Falling(2) 코드 구간이 있어 결과 해석 시 확인이 필요하다.
        rows.append(
            {
                "video_id": f"MCFD30_chute{scenario:02d}_{_safe(path.stem)}",
                "dataset": "MCFD",
                "path": str(path),
                "label": "fall" if scenario <= 22 else "nofall",
                "domain": "indoor_cctv",
                "group": f"chute{scenario:02d}",
                "camera": path.stem,
                "night": "0",
            }
        )
    return rows


def oops_rows(root: Path) -> list[dict[str, str]]:
    """OOPS-Fall(실제 사고 영상). OmniFall 라벨로 낙상 시작과 쓰러진 뒤 구간 길이를 붙인다.

    OmniFall 클래스: 1=fall(넘어지는 동작), 2=fallen(넘어진 뒤 바닥에 있음).
    카메라 고정 여부는 camera_motion.csv(tools/eval/camera_motion.py 결과)가 있으면 group에 쓴다.
    """

    base = root / "OOPS_FALL"
    labels = base / "omnifall_meta" / "labels" / "OOPS.csv"
    if not labels.exists():
        return []
    segments: dict[str, list[tuple[int, float, float]]] = {}
    with labels.open(encoding="utf-8", newline="") as file:
        for item in csv.DictReader(file):
            segments.setdefault(item["path"], []).append(
                (int(item["label"]), float(item["start"]), float(item["end"]))
            )
    motion: dict[str, str] = {}
    motion_file = base / "camera_motion.csv"
    if motion_file.exists():
        with motion_file.open(encoding="utf-8", newline="") as file:
            motion = {row["path"]: row["camera"] for row in csv.DictReader(file)}
    rows = []
    for rel, items in sorted(segments.items()):
        path = base / "video" / f"{rel}.mp4"
        if not path.exists():
            continue
        falls = [s for s in items if s[0] == 1]
        fallen = [s for s in items if s[0] == 2]
        if not falls:
            continue
        note = (
            f"fall_start={min(s[1] for s in falls):.3f};"
            f"fall_end={max(s[2] for s in falls):.3f};"
            f"fallen_sec={sum(s[2] - s[1] for s in fallen):.3f}"
        )
        rows.append(
            {
                # 원본 이름은 '...Fails 24', '...Fails 6'처럼 끝만 다르므로 뒤쪽을 남긴다.
                "video_id": f"OOPS_{_safe(Path(rel).name)[-100:]}",
                "dataset": "OOPS_FALL",
                "path": str(path),
                "label": "fall",
                "domain": "wild_real",
                "group": motion.get(str(path), "unknown"),
                "camera": "",
                "night": "",
                "note": note,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = (
        rsu_rows(args.root)
        + meva_rows(args.root)
        + cauca_rows(args.root)
        + gmdcsa_rows(args.root)
        + mcfd_rows(args.root)
        + oops_rows(args.root)
    )
    ids = [row["video_id"] for row in rows]
    duplicates = {v for v in ids if ids.count(v) > 1}
    if duplicates:
        raise SystemExit(f"video_id 중복: {sorted(duplicates)[:5]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDS})
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        counts[(row["dataset"], row["label"])] = counts.get((row["dataset"], row["label"]), 0) + 1
    for (dataset, label), count in sorted(counts.items()):
        print(f"{dataset:10} {label:7} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
