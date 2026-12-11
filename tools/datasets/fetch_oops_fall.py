"""OmniFall OF-ItW(OOPS-Fall)용 실제 사고 낙상 영상 818개를 스트리밍으로 추출한다.

OOPS는 인터넷 'fail' 영상에서 모은 실제(비연출) 사고 영상이다. OmniFall은 그중 낙상이
있는 818개에 프레임 단위 시간 구간 라벨(fall, fallen, stand_up 등)을 달았다.

- 원본 아카이브: video_and_anns.tar.gz (약 47.9GB). 공식 사이트(oops.cs.columbia.edu)는
  2026-12-07 기준 404여서 Hugging Face 미러(pengxiang/oops)를 쓴다. 미러 크기
  47,904,996,151바이트는 공식 표기 45GB(GiB)와 맞는다.
- 아카이브를 디스크에 저장하지 않는다. 여러 HTTP Range 요청을 동시에 받아 순서대로
  이어 붙인 스트림을 tar로 읽고, 매핑 파일에 있는 818개 영상만 저장한다(약 2.6GB).
- 라이선스: OOPS와 OmniFall 라벨 모두 CC BY-NC-SA 4.0(비상업). 내부 평가용으로만 쓴다.

매핑과 라벨은 OmniFall HF 저장소(simplexsigil2/omnifall)의
data_files/oops_video_mapping.csv, labels/OOPS.csv를 미리 받아 --meta 폴더에 둔다.

사용:
  python tools/datasets/fetch_oops_fall.py --meta /mnt/d/CCTV_DATA/OOPS_FALL/omnifall_meta \
      --out /mnt/d/CCTV_DATA/OOPS_FALL/video
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import tarfile
import threading
import urllib.request
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

MIRROR_URL = "https://huggingface.co/datasets/pengxiang/oops/resolve/main/video_and_anns.tar.gz"
MIRROR_SIZE = 47_904_996_151
INNER_MEMBER = "oops_dataset/video.tar.gz"


class ParallelRangeReader(io.RawIOBase):
    """여러 Range 요청을 미리 받아 두고 순서대로 읽게 하는 읽기 전용 스트림."""

    def __init__(self, url: str, size: int, chunk: int = 32 << 20, workers: int = 8) -> None:
        self.url, self.size, self.chunk = url, size, chunk
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.ahead = workers * 2
        self.pending: OrderedDict[int, Future] = OrderedDict()
        self.next_start = 0
        self.buffer = b""
        self.lock = threading.Lock()

    def _fetch(self, start: int) -> bytes:
        end = min(start + self.chunk, self.size) - 1
        for attempt in range(5):
            try:
                request = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end}"}
                )
                data = urllib.request.urlopen(request, timeout=120).read()
                if len(data) == end - start + 1:
                    return data
            except OSError:
                if attempt == 4:
                    raise
        raise OSError(f"구간 길이 불일치: {start}-{end}")

    def _fill(self) -> None:
        while len(self.pending) < self.ahead and self.next_start < self.size:
            self.pending[self.next_start] = self.executor.submit(self._fetch, self.next_start)
            self.next_start += self.chunk

    def readable(self) -> bool:
        return True

    def readinto(self, target) -> int:
        with self.lock:
            if not self.buffer:
                self._fill()
                if not self.pending:
                    return 0
                _, future = self.pending.popitem(last=False)
                self.buffer = future.result()
                self._fill()
            count = min(len(target), len(self.buffer))
            target[:count] = self.buffer[:count]
            self.buffer = self.buffer[count:]
            return count

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with (args.meta / "data_files" / "oops_video_mapping.csv").open(encoding="utf-8") as file:
        mapping = {row["oops_path"]: row["itw_path"] for row in csv.DictReader(file)}
    remaining = set(mapping)
    (args.out / "falls").mkdir(parents=True, exist_ok=True)

    raw = ParallelRangeReader(MIRROR_URL, MIRROR_SIZE, workers=args.workers)
    stream = io.BufferedReader(raw, buffer_size=8 << 20)
    found = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as outer:
        for member in outer:
            if member.name != INNER_MEMBER:
                continue
            inner_file = outer.extractfile(member)
            with tarfile.open(fileobj=inner_file, mode="r|gz") as inner:
                for item in inner:
                    if item.name not in remaining:
                        continue
                    # 저장 경로는 매핑 파일의 고정 이름만 쓴다(아카이브 안 경로를 쓰지 않음).
                    target = args.out / mapping[item.name]
                    source = inner.extractfile(item)
                    if source is None:
                        continue
                    partial = target.with_name(target.name + ".part")
                    with partial.open("wb") as handle:
                        while chunk := source.read(1 << 20):
                            handle.write(chunk)
                    os.replace(partial, target)
                    remaining.discard(item.name)
                    found += 1
                    if found % 50 == 0:
                        print(f"{found}/{len(mapping)} 추출", flush=True)
                    if not remaining:
                        break
            break
    raw.close()
    print(f"완료: {found}/{len(mapping)}개, 누락 {len(remaining)}개", flush=True)
    return 0 if not remaining else 1


if __name__ == "__main__":
    raise SystemExit(main())
