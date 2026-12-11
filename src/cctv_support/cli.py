"""명령행 진입점."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cctv_support.config import load_config
from cctv_support.pipeline import CCTVLocalPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CCTV 로컬 위험 후보 선별 PoC")
    parser.add_argument("--config", default="config/default.yaml", help="YAML 설정 경로")
    parser.add_argument("--source", help="설정 파일의 영상 소스를 임시로 덮어쓴다.")
    parser.add_argument("--display", action="store_true", help="분석 화면을 표시한다.")
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    config = load_config(Path(args.config))
    if args.source is not None:
        config.camera.source = args.source
    if args.display:
        config.runtime.display = True
    CCTVLocalPipeline(config).run()
    return 0
