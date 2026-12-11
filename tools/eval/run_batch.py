"""평가 매니페스트의 영상을 여러 프로세스로 나눠 후보 생성 파이프라인에 통과시킨다.

임계값은 기준 YAML(예: config/outdoor_rsu.yaml)을 그대로 쓰고, 출력 경로와 카메라 ID만
영상마다 바꾼다. 기존 실험 결과를 덮어쓰지 않도록 실행 폴더(--run-dir)는 버전을 붙인 새
경로를 사용한다. 이미 결과 JSON이 있는 영상은 건너뛰므로 중단 후 이어서 실행할 수 있다.

매니페스트 CSV 열:
  video_id, dataset, path, label(fall|nofall), domain, group, camera, night, crop_rect, note
  crop_rect는 "x1;y1;x2;y2" 형식이며 비워 두면 기준 설정 값을 따른다.

사용(프로젝트 루트, venv 활성화 상태):
  python tools/eval/run_batch.py --manifest /mnt/d/CCTV_DATA/EVAL/manifests/all.csv \
      --config config/outdoor_rsu.yaml --run-dir /mnt/d/CCTV_DATA/EVAL/runs/outdoor_rsu_v1 \
      --workers 3
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import shutil
import time
import traceback
from pathlib import Path


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def video_duration_sec(path: str) -> float | None:
    import cv2

    capture = cv2.VideoCapture(path)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and fps > 0 and frames and frames > 0:
            return frames / fps
        return None
    finally:
        capture.release()


def run_one(job: dict[str, str]) -> str:
    from cctv_support.config import load_config
    from cctv_support.pipeline import CCTVLocalPipeline

    run_dir = Path(job["run_dir"])
    video_id = job["video_id"]
    result_path = run_dir / "results" / f"{video_id}.json"
    if result_path.exists():
        return f"skip {video_id}"

    log_path = run_dir / "logs" / f"{video_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s - %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    events_dir = run_dir / "events" / video_id
    if events_dir.exists():
        # 결과 JSON 없이 남은 후보 폴더는 중단된 이전 실행의 잔여물이다.
        # 그대로 두면 재실행 후보와 함께 이중 집계되므로 이 영상의 후보 폴더만 비운다.
        shutil.rmtree(events_dir)
    result: dict[str, object] = {
        key: job.get(key, "")
        for key in ("video_id", "dataset", "path", "label", "domain", "group", "camera", "night")
    }
    started = time.monotonic()
    try:
        config = load_config(job["config"])
        config.camera.source = job["path"]
        # 후보 폴더 이름과 track_key가 영상끼리 섞이지 않도록 영상별 카메라 ID를 쓴다.
        config.camera.camera_id = video_id
        if job.get("crop_rect"):
            config.camera.crop_rect = [float(v) for v in job["crop_rect"].split(";")]
        config.evidence.output_dir = str(events_dir)
        config.diagnostics.enabled = job.get("diagnostics") == "1"
        config.diagnostics.output_dir = str(run_dir / "diagnostics" / video_id)
        CCTVLocalPipeline(config).run()
        result["status"] = "ok"
    except Exception:  # noqa: BLE001 - 한 영상의 실패가 전체 배치를 멈추지 않게 기록만 한다.
        result["status"] = "error"
        result["error"] = traceback.format_exc(limit=5)
    finally:
        root.removeHandler(handler)
        handler.close()

    candidates = []
    for candidate_file in sorted(events_dir.glob("*/candidate.json")):
        payload = json.loads(candidate_file.read_text(encoding="utf-8"))
        candidates.append(
            {
                "video_time_sec": payload["features"]["timestamp"],
                "trigger_path": payload["event"]["trigger_path"],
                "track_id": payload["track"]["track_id"],
                "candidate_dir": str(candidate_file.parent),
            }
        )
    result["processing_sec"] = round(time.monotonic() - started, 2)
    result["duration_sec"] = video_duration_sec(job["path"])
    result["candidates"] = sorted(candidates, key=lambda c: c["video_time_sec"])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    temp = result_path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(result_path)
    return f"{result['status']} {video_id} candidates={len(candidates)}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--filter", default="", help="dataset 이름 쉼표 목록. 비우면 전체")
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="트랙별 특징 CSV를 저장한다. 장시간 음성 영상에서는 용량이 커질 수 있다.",
    )
    args = parser.parse_args()

    rows = read_manifest(args.manifest)
    wanted = {name for name in args.filter.split(",") if name}
    if wanted:
        rows = [row for row in rows if row["dataset"] in wanted]
    args.run_dir.mkdir(parents=True, exist_ok=True)
    # 재현을 위해 실행 당시 설정 원문과 인자를 실행 폴더에 남긴다.
    (args.run_dir / "config_used.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )
    (args.run_dir / "run_args.json").write_text(
        json.dumps({**vars(args), "manifest": str(args.manifest), "run_dir": str(args.run_dir)}),
        encoding="utf-8",
    )
    jobs = [
        {
            **row,
            "config": args.config,
            "run_dir": str(args.run_dir),
            "diagnostics": "1" if args.diagnostics else "0",
        }
        for row in rows
    ]
    print(f"영상 {len(jobs)}개, 프로세스 {args.workers}개", flush=True)
    context = mp.get_context("spawn")
    with context.Pool(args.workers, maxtasksperchild=20) as pool:
        for index, message in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{index}/{len(jobs)}] {message}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
