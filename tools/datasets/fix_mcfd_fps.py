"""MCFD 영상의 AVI 헤더 FPS를 30으로 고친 사본을 만든다(원본은 그대로 둔다).

MCFD의 AVI 헤더에는 120FPS(usPerFrame=8333, rate=120)가 기록되어 있다. 그러나
- 촬영 장비는 2010년 저가 IP 카메라(Gadspot GS-4600)이고,
- 기술 보고서의 프레임 라벨에서 낙상 구간이 25~50프레임, 바닥에 누운 구간이 100~200프레임이다.
120FPS로 보면 낙상 0.2~0.4초, 누움 1~2초로 비현실적이고, 30FPS로 보면 낙상 약 1초, 누움
3~7초로 자연스럽다. 파이프라인은 CAP_PROP_POS_MSEC로 영상 시각을 계산하므로 헤더가
틀리면 시간 기반 특징과 지속 시간 조건이 모두 4배 압축된다.

재인코딩 없이 헤더 정수만 바꾸므로 화질은 그대로다.

사용:
  python tools/datasets/fix_mcfd_fps.py --src /mnt/d/CCTV_DATA/MCFD/data/dataset \
      --dst /mnt/d/CCTV_DATA/MCFD/data_fps30 --fps 30
"""

from __future__ import annotations

import argparse
import shutil
import struct
from pathlib import Path

HEADER_SCAN_BYTES = 16384


def patch_header(path: Path, fps: int) -> None:
    with path.open("r+b") as file:
        header = bytearray(file.read(HEADER_SCAN_BYTES))
        avih = header.find(b"avih")
        strh = header.find(b"strh")
        if avih < 0 or strh < 0 or header[strh + 8 : strh + 12] != b"vids":
            raise ValueError(f"AVI 헤더를 찾지 못했습니다: {path}")
        # avih: 크기(4) 다음 첫 필드가 dwMicroSecPerFrame
        struct.pack_into("<I", header, avih + 8, round(1_000_000 / fps))
        # strh: fccType(4) fccHandler(4) flags(4) priority(2) language(2) initialFrames(4)
        # 다음이 dwScale, dwRate
        struct.pack_into("<II", header, strh + 8 + 20, 1, fps)
        file.seek(0)
        file.write(header)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    count = 0
    for source in sorted(args.src.rglob("*.avi")):
        target = args.dst / source.relative_to(args.src)
        if target.exists() and target.stat().st_size == source.stat().st_size:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        patch_header(target, args.fps)
        count += 1
    print(f"헤더 수정 사본 {count}개: {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
