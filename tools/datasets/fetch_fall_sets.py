"""AI Hub 이외의 공개 낙상 영상(양성) 데이터를 내려받는다.

공개 데이터 중 실외 고정형 CCTV 시점의 낙상 영상은 신청 없이 받을 수 있는 것이 거의 없다.
그래서 실외 시점 보강(드론 고각 시점)과 실내 CCTV형 고정 카메라 낙상을 나눠 받고,
평가 결과도 도메인별로 따로 집계한다.

대상(2026-12-07 확인):
- rsu_drone : Multi-perspective Traffic Video Recording의 드론 시점(CC BY 4.0, 약 4.9GB).
              기존 RSU와 같은 낙상 3건을 더 높은 각도에서 촬영했다. ZIP 범위 다운로드로
              드론 파일만 추출한다.
- caucafall : CAUCAFall(CC BY 4.0). 10명 x 낙상 5종 + ADL 5종. 영상(.avi)만 받는다.
- gmdcsa24  : GMDCSA-24(CC BY 4.0, 약 1.1GB). 가정 환경 낙상 81, ADL 79.
- mcfd      : Multiple Cameras Fall Dataset(몬트리올대, 약 3.8GB). 8대 고정 IP 카메라,
              22개 낙상 시나리오 + 2개 비낙상 시나리오. 라이선스 명시 없음, 기술 보고서
              인용 요구. 내부 평가용으로만 사용한다.

사용:
  python tools/datasets/fetch_fall_sets.py --root /mnt/d/CCTV_DATA rsu_drone caucafall gmdcsa24 mcfd
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

RSU_ZIP_URL = (
    "https://zenodo.org/records/18375218/files/"
    "Dataset_Multi-perspective%20Traffic%20Video%20Recording.zip?download=1"
)
CAUCA_API = "https://data.mendeley.com/public-api/datasets/7w7fccy7ky"
CAUCA_VERSION = 5
GMDCSA_URL = (
    "https://zenodo.org/records/13354453/files/"
    "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.1.zip?download=1"
)
MCFD_URL = "http://www.iro.umontreal.ca/~labimage/Dataset/dataset.zip"


def fetch(url: str, target: Path, expected_size: int | None = None) -> Path:
    """이어받기와 크기 검증을 지원하는 단순 HTTP 다운로드."""

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (expected_size is None or target.stat().st_size == expected_size):
        return target
    partial = target.with_name(target.name + ".part")
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("ab") as file:
        if start and response.status != 206:
            # 서버가 Range를 무시하면 처음부터 다시 쓴다.
            file.seek(0)
            file.truncate()
        while chunk := response.read(8 << 20):
            file.write(chunk)
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise OSError(f"크기 불일치: {url}")
    os.replace(partial, target)
    return target


def fetch_rsu_drone(root: Path) -> None:
    from remotezip import RemoteZip

    out = root / "OUTDOOR_TRAFFIC_FALL_RSU" / "drone"
    with RemoteZip(RSU_ZIP_URL) as archive:
        for info in archive.infolist():
            parts = info.filename.split("/")
            if len(parts) != 4 or parts[2] != "Drone" or not parts[3]:
                continue
            scenario = parts[1].lower().replace(" ", "_")
            target = out / scenario / parts[3]
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            # ZIP CRC는 추출 중에 zipfile이 검사한다.
            with archive.open(info) as source, partial.open("wb") as file:
                shutil.copyfileobj(source, file, 8 << 20)
            os.replace(partial, target)
            print("드론:", target, flush=True)


def _json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-fetch"})
    return json.load(urllib.request.urlopen(request, timeout=60))


def fetch_caucafall(root: Path) -> None:
    out = root / "CAUCAFall"
    folders = _json(f"{CAUCA_API}/folders/{CAUCA_VERSION}")
    by_id = {folder["id"]: folder for folder in folders}

    def folder_path(folder_id: str) -> list[str]:
        names = []
        while folder_id in by_id:
            names.append(by_id[folder_id]["name"])
            folder_id = by_id[folder_id].get("parent_id")
        return list(reversed(names))

    count = 0
    for folder in folders:
        query = urllib.parse.urlencode({"folder_id": folder["id"], "version": CAUCA_VERSION})
        for item in _json(f"{CAUCA_API}/files?{query}"):
            # 프레임 이미지와 분할 라벨은 상태 머신 평가에 필요 없으므로 영상만 받는다.
            if not item["filename"].lower().endswith(".avi"):
                continue
            target = out.joinpath(*folder_path(folder["id"]), item["filename"])
            fetch(item["content_details"]["download_url"], target, int(item["size"]))
            count += 1
    print(f"CAUCAFall 영상 {count}개", flush=True)


def _fetch_and_extract(url: str, folder: Path, name: str) -> None:
    archive = fetch(url, folder / "archive" / name)
    marker = folder / "extracted.ok"
    if marker.exists():
        return
    with zipfile.ZipFile(archive) as zipped:
        bad = zipped.testzip()
        if bad is not None:
            raise OSError(f"ZIP CRC 오류: {bad}")
        zipped.extractall(folder / "data")
    marker.write_text("ok\n", encoding="utf-8")
    print("압축 해제:", folder / "data", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("sets", nargs="+", choices=["rsu_drone", "caucafall", "gmdcsa24", "mcfd"])
    args = parser.parse_args()
    root = Path(args.root)
    for name in args.sets:
        if name == "rsu_drone":
            fetch_rsu_drone(root)
        elif name == "caucafall":
            fetch_caucafall(root)
        elif name == "gmdcsa24":
            _fetch_and_extract(GMDCSA_URL, root / "GMDCSA24", "GMDCSA24-v2.1.zip")
        elif name == "mcfd":
            _fetch_and_extract(MCFD_URL, root / "MCFD", "dataset.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
