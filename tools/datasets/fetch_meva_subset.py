"""MEVA(CC BY 4.0) 공개 S3 버킷에서 비낙상 평가용 부분 집합을 내려받는다.

MEVA에는 낙상 라벨이 없다. 이 부분 집합은 고정형 감시 카메라의 장시간 일반 영상에서
카메라-시간당 후보 오탐을 측정하는 음성(negative) 풀로만 사용한다.

카메라 선택은 2026-12-07에 카메라별 대표 프레임을 육안 확인해 정했다.
- 실외 RGB: 보행자와 차량이 보이는 고정형 카메라
- 실내 앉기: 대합실 벤치, 바닥 앉기, 식당처럼 앉거나 몸을 숙이는 장면이 많은 카메라
- 열화상: 야간/저조도 대용 확인용(352x240, 보행자가 보이는 G474만)

전체(약 476GB)를 받지 않고, 카메라마다 날짜·시간대 묶음을 번갈아 고르는 방식으로
시간대가 한쪽에 몰리지 않게 한다. 23:55 야간 클립은 선택 카메라에서 모두 포함한다.

사용:
  python tools/datasets/fetch_meva_subset.py --out /mnt/d/CCTV_DATA/MEVA_SUBSET --budget-gb 72
  python tools/datasets/fetch_meva_subset.py --out ... --plan-only   # 목록만 만들고 받지 않음
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET_URL = "https://mevadata-public-01.s3.amazonaws.com"
PREFIX = "drops-123-r13/"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

CAMERA_GROUPS: dict[str, dict[str, object]] = {
    # 그룹 이름: 카메라 목록, 카메라당 용량 상한(GB), 장면 설명
    "outdoor_rgb": {
        "cameras": [
            "G336",
            "G339",
            "G436",
            "G638",
            "G505",
            "G506",
            "G340",
            "G424",
            "G300",
            "G341",
            "G328",
            "G301",
            "G509",
            "G639",
        ],
        "per_camera_gb": 4.4,
        "location": "outdoor",
        "modality": "rgb",
    },
    "indoor_sitting": {
        "cameras": ["G508", "G331", "G421"],
        "per_camera_gb": 2.0,
        "location": "indoor",
        "modality": "rgb",
    },
    # 열화상은 용량이 작지만 처리 시간은 RGB와 같으므로 보행자가 보이는 G474만 약 6시간 쓴다.
    "thermal": {
        "cameras": ["G474"],
        "per_camera_gb": 0.25,
        "location": "outdoor",
        "modality": "thermal",
    },
}


def list_bucket(prefix: str) -> list[tuple[str, int, str]]:
    rows: list[tuple[str, int, str]] = []
    token: str | None = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET_URL}/?{urllib.parse.urlencode(query)}"
        root = ET.fromstring(urllib.request.urlopen(url, timeout=60).read())
        for item in root.findall("s:Contents", S3_NS):
            rows.append(
                (
                    item.find("s:Key", S3_NS).text,
                    int(item.find("s:Size", S3_NS).text),
                    item.find("s:ETag", S3_NS).text.strip('"'),
                )
            )
        if root.find("s:IsTruncated", S3_NS).text != "true":
            return rows
        token = root.find("s:NextContinuationToken", S3_NS).text


def parse_key(key: str) -> dict[str, str] | None:
    # 예: drops-123-r13/2018-03-07/12/2018-03-07.11-55-00.12-00-00.school.G336.r13.avi
    parts = key.split("/")
    if len(parts) != 4 or not parts[3].endswith(".avi"):
        return None
    name = parts[3].split(".")
    if len(name) < 6:
        return None
    return {
        "date": parts[1],
        "hour": parts[2],
        "start": name[1],
        "site": name[3],
        "camera": name[4],
        "file": parts[3],
    }


def build_plan(objects: list[tuple[str, int, str]]) -> list[dict[str, object]]:
    by_camera: dict[str, list[dict[str, object]]] = defaultdict(list)
    for key, size, etag in objects:
        meta = parse_key(key)
        if meta is None or size <= 0:
            continue
        by_camera[meta["camera"]].append({**meta, "key": key, "size": size, "etag": etag})

    plan: list[dict[str, object]] = []
    for group, spec in CAMERA_GROUPS.items():
        for camera in spec["cameras"]:
            clips = sorted(by_camera.get(camera, []), key=lambda c: (c["date"], c["start"]))
            cap = float(spec["per_camera_gb"]) * 1e9
            # 야간(23시대) 클립은 수가 적고 가치가 높아 먼저 넣는다.
            night = [c for c in clips if c["start"].startswith("23")]
            day = [c for c in clips if not c["start"].startswith("23")]
            # 날짜·시간 묶음별로 나눈 뒤 한 개씩 번갈아 고른다.
            buckets: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
            for clip in day:
                buckets[(clip["date"], clip["hour"])].append(clip)
            order = list(night)
            queues = [list(v) for _, v in sorted(buckets.items())]
            while any(queues):
                for queue in queues:
                    if queue:
                        # 묶음 안에서도 앞뒤가 고르게 섞이도록 가운데부터 꺼낸다.
                        order.append(queue.pop(len(queue) // 2))
            used = 0
            for clip in order:
                if used + int(clip["size"]) > cap:
                    continue
                used += int(clip["size"])
                plan.append(
                    {
                        **clip,
                        "group": group,
                        "location": spec["location"],
                        "modality": spec["modality"],
                        "night": "1" if str(clip["start"]).startswith("23") else "0",
                    }
                )
    return plan


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(clip: dict[str, object], out_dir: Path) -> Path:
    target = out_dir / "video" / str(clip["date"]) / str(clip["file"])
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = int(clip["size"])
    if target.exists() and target.stat().st_size == expected:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(f"{BUCKET_URL}/{clip['key']}")
    if start:
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("ab") as file:
        while chunk := response.read(8 << 20):
            file.write(chunk)
    if partial.stat().st_size != expected:
        raise OSError(f"크기 불일치: {clip['key']}")
    etag = str(clip["etag"])
    # 단일 업로드 객체의 ETag는 MD5다. 분할 업로드('-' 포함)는 크기 검증만 한다.
    if "-" not in etag and md5_of(partial) != etag:
        partial.unlink()
        raise OSError(f"MD5 불일치: {clip['key']}")
    os.replace(partial, target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--budget-gb", type=float, default=72.0)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=6, help="동시 다운로드 수")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(list_bucket(PREFIX))
    total = sum(int(c["size"]) for c in plan)
    if total > args.budget_gb * 1e9:
        raise SystemExit(f"계획 용량 {total / 1e9:.1f}GB가 예산 {args.budget_gb}GB를 넘습니다.")

    manifest = out_dir / "manifest.csv"
    fields = [
        "file",
        "key",
        "size",
        "etag",
        "date",
        "hour",
        "start",
        "site",
        "camera",
        "group",
        "location",
        "modality",
        "night",
    ]
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(plan)
    print(f"계획: {len(plan)}개 클립, {total / 1e9:.1f}GB, 목록 {manifest}", flush=True)
    if args.plan_only:
        return 0

    # S3 단일 연결 속도가 제한적이라 여러 파일을 동시에 받는다.
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(download, clip, out_dir) for clip in plan]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 10 == 0 or index == len(plan):
                print(f"{index}/{len(plan)} 완료", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
