"""후보 생성 과정을 눈으로 확인할 수 있는 설명용 클립을 만든다.

실제 파이프라인(CCTVLocalPipeline)을 그대로 실행하면서 추론 시점마다 다음을 기록하고,
지정 구간만 영상으로 그린다. 판단 로직은 바꾸지 않고 관찰만 한다.
낙상 대상을 미리 지정하지 않는다. 모든 인물을 같은 방식으로 그리고, 설명 패널은 그
시점에 이상 상태가 된 인물만 다룬다(자세한 원칙은 render() 설명).
- YOLO Pose 관절과 ByteTrack ID
- 인물별 상태 머신 상태(서 있음 → 급하강 → 낮은 자세 → 후보 생성)
- 낮은 자세 투표 특징(bbox 비율, 몸통 기울기, 키 대비 높이)과 YAML 임계값 비교
- 급하강, 1초 움직임, 낮은 자세 지속 시간
- 후보가 생성된 순간의 표시

출력 클립은 개발 설명용이며 후보는 확정 경보가 아니다.

사용(프로젝트 루트, venv 활성화):
  python tools/demo/render_detection_clip.py --config config/outdoor_rsu.yaml \
      --source /mnt/d/CCTV_DATA/OUTDOOR_TRAFFIC_FALL_RSU/scenario_3/RSU_3_with_fall.MOV \
      --start 32 --end 50 --out /mnt/d/CCTV_DATA/EVAL/demo/RSU_3_detection.mp4 \
      --caption "Multi-perspective Traffic Video Recording (CC BY 4.0), 동의한 참여자의 연출 낙상"
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cctv_support.pipeline as pipeline_module
from cctv_support.config import load_config
from cctv_support.domain import FeatureSnapshot, TrackState
from cctv_support.features import TrackFeatureExtractor
from cctv_support.pipeline import CCTVLocalPipeline

FONT_PATHS = [
    "/mnt/c/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
]
BOLD_PATHS = [
    "/mnt/c/Windows/Fonts/malgunbd.ttf",
    "C:/Windows/Fonts/malgunbd.ttf",
]

# COCO 17관절 연결
SKELETON = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 5),
    (0, 6),
]
STATE_STYLE = {
    TrackState.NEW: ("신규 트랙", (150, 150, 150)),
    TrackState.UPRIGHT: ("서 있음", (80, 200, 80)),
    TrackState.RAPID_DESCENT: ("급하강", (0, 165, 255)),
    TrackState.INITIAL_LOW: ("처음부터 낮은 자세", (0, 90, 255)),
    TrackState.LOW_POSTURE: ("낮은 자세", (0, 60, 230)),
    TrackState.IMMOBILE: ("낮은 자세 + 저동작", (180, 0, 200)),
    TrackState.COOLDOWN: ("후보 생성됨", (230, 120, 0)),
}
VIDEO_W, VIDEO_H, PANEL_W, TIMELINE_H = 1280, 720, 640, 120


class StopDemo(Exception):
    """기록 구간이 끝나면 파이프라인을 일찍 멈추기 위한 신호."""


class RecordingExtractor(TrackFeatureExtractor):
    """마지막 특징값을 보관하는 특징 계산기. 계산 로직은 부모 그대로다."""

    def update(self, observation):
        self.last: FeatureSnapshot = super().update(observation)
        return self.last


@dataclass
class TrackRecord:
    runtime_id: int
    track_id: int
    bbox: tuple[float, float, float, float]
    keypoints: list[tuple[float, float, float]]
    state: TrackState
    feature: FeatureSnapshot | None
    low_since: float | None
    saw_rapid: bool


@dataclass
class FrameRecord:
    timestamp: float
    jpeg: bytes
    tracks: list[TrackRecord] = field(default_factory=list)


class DemoPipeline(CCTVLocalPipeline):
    def __init__(self, config, start: float, end: float) -> None:
        super().__init__(config)
        self.start, self.end = start, end
        self.records: list[FrameRecord] = []
        # (발생 시각, 런타임 식별자, 경로, 발생 시점의 tracker ID). 그리기 단계에서는
        # 해당 시각이 지난 프레임에서만 사용해 결과를 미리 드러내지 않는다.
        self.triggers: list[tuple[float, int, str, int]] = []
        original_submit = self.collector.submit

        def submit(trigger):
            runtime = self.tracks.get(trigger.track_key)
            self.triggers.append(
                (
                    trigger.triggered_at,
                    id(runtime) if runtime else -1,
                    trigger.trigger_path,
                    trigger.track_id,
                )
            )
            original_submit(trigger)

        self.collector.submit = submit

    def _process_result(self, result, timestamp, wall_time_iso, shape) -> None:
        super()._process_result(result, timestamp, wall_time_iso, shape)
        if timestamp > self.end:
            raise StopDemo
        if timestamp < self.start:
            return
        ok, jpeg = cv2.imencode(".jpg", result.orig_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        record = FrameRecord(timestamp, jpeg.tobytes() if ok else b"")
        boxes, keypoints = result.boxes, result.keypoints
        if boxes is not None and boxes.id is not None and keypoints is not None:
            confidences = keypoints.conf.cpu().tolist() if keypoints.conf is not None else None
            for index, (track_id, bbox, points) in enumerate(
                zip(
                    boxes.id.int().cpu().tolist(),
                    boxes.xyxy.cpu().tolist(),
                    keypoints.xy.cpu().tolist(),
                )
            ):
                key = f"{self.config.camera.camera_id}:{self.tracker_epoch}:{track_id}"
                runtime = self.tracks.get(key)
                if runtime is None:
                    continue
                conf = confidences[index] if confidences else [1.0] * len(points)
                machine = runtime.state_machine
                record.tracks.append(
                    TrackRecord(
                        runtime_id=id(runtime),
                        track_id=int(track_id),
                        bbox=tuple(bbox),
                        keypoints=[(x, y, c) for (x, y), c in zip(points, conf)],
                        state=machine.state,
                        feature=getattr(runtime.extractor, "last", None),
                        low_since=machine.low_since,
                        saw_rapid=machine.saw_rapid_descent,
                    )
                )
        self.records.append(record)


def _font(paths: list[str], size: int):
    for path in paths:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _check(value: float | None, threshold: float, greater: bool) -> tuple[str, bool | None]:
    if value is None:
        return "없음", None
    passed = value >= threshold if greater else value <= threshold
    return f"{value:.3f}" if abs(value) < 10 else f"{value:.1f}", passed


ALERT_RANK = {
    TrackState.RAPID_DESCENT: 2,
    TrackState.INITIAL_LOW: 3,
    TrackState.LOW_POSTURE: 3,
    TrackState.IMMOBILE: 4,
    TrackState.COOLDOWN: 5,
}


def _alert(track: TrackRecord) -> int:
    return ALERT_RANK.get(track.state, 0)


def render(demo: DemoPipeline, config, out: Path, title: str, caption: str) -> None:
    """프레임을 시간 순서대로 그린다. 각 프레임은 그 시점까지의 정보만 사용한다.

    결과(누가 후보가 되는지)를 미리 알고 특정 인물을 처음부터 강조하면 시스템이 대상을
    미리 아는 것처럼 오해할 수 있다. 그래서
    - 모든 인물을 각자의 현재 상태 색으로 똑같이 그리고,
    - 설명 패널의 대상은 그 시점에 이상 상태(급하강 이상)에 들어간 인물 중에서만 고르며,
    - 타임라인은 현재 시각까지만 그리고 후보 표시는 실제 발생 뒤에만 나타낸다.
    """

    analysis = config.analysis
    font = _font(FONT_PATHS, 22)
    small = _font(FONT_PATHS, 18)
    bold = _font(BOLD_PATHS or FONT_PATHS, 28)
    big = _font(BOLD_PATHS or FONT_PATHS, 30)

    width, height = VIDEO_W + PANEL_W, VIDEO_H + TIMELINE_H
    out.parent.mkdir(parents=True, exist_ok=True)
    fps = config.runtime.inference_fps
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    t0, t1 = demo.start, demo.end
    span = max(t1 - t0, 1e-6)

    focus: int | None = None
    focus_seen = float("-inf")
    id_history: dict[int, list[int]] = {}
    status_history: list[tuple[float, int, TrackState | None]] = []

    def x_of(timestamp: float) -> int:
        return int(20 + (min(max(timestamp, t0), t1) - t0) / span * (width - 40))

    for record in demo.records:
        now = record.timestamp
        fired = [t for t in demo.triggers if t[0] <= now + 1e-6]
        by_runtime = {t.runtime_id: t for t in record.tracks}
        for track in record.tracks:
            history = id_history.setdefault(track.runtime_id, [])
            if not history or history[-1] != track.track_id:
                history.append(track.track_id)

        # 설명 대상 선택(인과적): 현재 이상 상태인 인물 중 단계가 가장 높은 사람.
        # 이미 보고 있는 인물은 이상 상태가 이어지는 동안 유지해 화면이 깜빡이지 않게 한다.
        current = by_runtime.get(focus) if focus is not None else None
        alerts = [t for t in record.tracks if _alert(t) > 0]
        best = max(alerts, key=lambda t: (_alert(t), -(t.low_since or now)), default=None)
        if current is not None:
            focus_seen = now
            if _alert(current) == 0:
                focus = best.runtime_id if best else None
            elif best is not None and _alert(best) > _alert(current):
                focus = best.runtime_id
        elif focus is not None and now - focus_seen > config.runtime.track_expire_sec:
            focus = best.runtime_id if best else None
        elif focus is None and best is not None:
            focus = best.runtime_id
        if focus is not None and focus in by_runtime:
            focus_seen = now
        focus_track = by_runtime.get(focus) if focus is not None else None

        top = max(record.tracks, key=_alert, default=None)
        status_history.append((now, _alert(top) if top else 0, top.state if top else None))

        frame = cv2.imdecode(np.frombuffer(record.jpeg, np.uint8), cv2.IMREAD_COLOR)
        source_h, source_w = frame.shape[:2]
        scale = min(VIDEO_W / source_w, VIDEO_H / source_h)
        view = cv2.resize(frame, (int(source_w * scale), int(source_h * scale)))
        canvas = np.zeros((height, width, 3), np.uint8)
        offset_x = (VIDEO_W - view.shape[1]) // 2
        offset_y = (VIDEO_H - view.shape[0]) // 2
        canvas[offset_y : offset_y + view.shape[0], offset_x : offset_x + view.shape[1]] = view

        labels: list[tuple[tuple[int, int], str, tuple[int, int, int]]] = []
        for track in record.tracks:
            color = STATE_STYLE[track.state][1]
            alert = _alert(track) > 0
            x1, y1, x2, y2 = (int(v * scale) for v in track.bbox)
            p1, p2 = (x1 + offset_x, y1 + offset_y), (x2 + offset_x, y2 + offset_y)
            thickness = 3 if alert else 1
            cv2.rectangle(canvas, p1, p2, color, thickness)
            points = [
                (int(x * scale) + offset_x, int(y * scale) + offset_y, c)
                for x, y, c in track.keypoints
            ]
            for a, b in SKELETON:
                if (
                    points[a][2] >= analysis.keypoint_confidence
                    and points[b][2] >= analysis.keypoint_confidence
                ):
                    cv2.line(
                        canvas,
                        points[a][:2],
                        points[b][:2],
                        (255, 255, 0) if alert else (200, 200, 120),
                        2 if alert else 1,
                    )
            if alert:
                for x, y, c in points:
                    if c >= analysis.keypoint_confidence:
                        cv2.circle(canvas, (x, y), 3, (0, 255, 255), -1)
            text = str(track.track_id) + (f" {STATE_STYLE[track.state][0]}" if alert else "")
            labels.append(((p1[0], max(0, p1[1] - 24)), text, color))

        inset = None
        if focus_track is not None:
            x1, y1, x2, y2 = focus_track.bbox
            pad_w, pad_h = (x2 - x1) * 0.8 + 20, (y2 - y1) * 0.8 + 20
            cx1, cy1 = int(max(0, x1 - pad_w)), int(max(0, y1 - pad_h))
            cx2, cy2 = int(min(source_w, x2 + pad_w)), int(min(source_h, y2 + pad_h))
            crop = frame[cy1:cy2, cx1:cx2].copy()
            if crop.size:
                for x, y, c in focus_track.keypoints:
                    if c >= analysis.keypoint_confidence:
                        cv2.circle(crop, (int(x - cx1), int(y - cy1)), 3, (0, 255, 255), -1)
                ratio = min((PANEL_W - 40) / crop.shape[1], 190 / crop.shape[0])
                inset = cv2.resize(crop, (int(crop.shape[1] * ratio), int(crop.shape[0] * ratio)))
                canvas[60 : 60 + inset.shape[0], VIDEO_W + 20 : VIDEO_W + 20 + inset.shape[1]] = (
                    inset
                )

        # 타임라인: 화면 전체에서 가장 높은 경고 단계를 현재 시각까지만 그린다.
        bar_top, bar_bottom = VIDEO_H + 40, VIDEO_H + 80
        cv2.rectangle(canvas, (20, bar_top), (width - 20, bar_bottom), (35, 35, 35), -1)
        for index, (timestamp, rank, state) in enumerate(status_history):
            next_time = status_history[index + 1][0] if index + 1 < len(status_history) else now
            color = STATE_STYLE[state][1] if state is not None and rank > 0 else (80, 140, 80)
            if state is None:
                color = (70, 70, 70)
            cv2.rectangle(
                canvas,
                (x_of(timestamp), bar_top),
                (max(x_of(timestamp) + 1, x_of(next_time)), bar_bottom),
                color,
                -1,
            )
        cv2.line(
            canvas, (x_of(now), bar_top - 10), (x_of(now), bar_bottom + 10), (255, 255, 255), 2
        )
        for trigger_time, *_ in fired:
            cv2.line(
                canvas,
                (x_of(trigger_time), bar_top - 14),
                (x_of(trigger_time), bar_bottom + 14),
                (0, 0, 255),
                3,
            )

        image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(image)
        for (x, y), text, bgr in labels:
            draw.text(
                (x, y), text, font=small, fill=bgr[::-1], stroke_width=2, stroke_fill=(0, 0, 0)
            )
        draw.text((VIDEO_W + 20, 14), title, font=bold, fill=(255, 255, 255))
        y = 60 + (inset.shape[0] + 14 if inset is not None else 0)
        draw.text(
            (VIDEO_W + 20, y),
            f"영상 시각 {now:6.2f}초 · 추적 {len(record.tracks)}명 · 이상 상태 {len(alerts)}명",
            font=font,
            fill=(220, 220, 220),
        )
        y += 34
        if focus_track is not None:
            name, bgr = STATE_STYLE[focus_track.state]
            draw.rectangle((VIDEO_W + 20, y, VIDEO_W + 34, y + 26), fill=bgr[::-1])
            draw.text(
                (VIDEO_W + 44, y - 2),
                f"주시 ID {focus_track.track_id} · 상태: {name}",
                font=big,
                fill=(255, 255, 255),
            )
            y += 44
            chain = id_history.get(focus_track.runtime_id, [])
            if len(chain) > 1:
                # ByteTrack ID가 바뀌어도 위치 기반 handoff로 같은 분석 이력을 이어 쓴다.
                draw.text(
                    (VIDEO_W + 20, y - 6),
                    "추적 ID 변경(handoff로 이력 유지): " + " → ".join(map(str, chain)),
                    font=small,
                    fill=(255, 220, 120),
                )
                y += 24
            feature = focus_track.feature
            if feature is not None:
                rows = [
                    ("낮은 자세 투표 (가능한 항목의 과반)", None, None, None),
                    (
                        "  bbox 가로/세로",
                        *_check(feature.aspect_ratio, analysis.low_aspect_ratio, True),
                        f"≥ {analysis.low_aspect_ratio}",
                    ),
                    (
                        "  몸통 기울기(도)",
                        *_check(feature.torso_angle_deg, analysis.low_torso_angle_deg, True),
                        f"≥ {analysis.low_torso_angle_deg}",
                    ),
                    (
                        "  평소 키 대비 높이",
                        *_check(feature.height_ratio, analysis.low_height_ratio, False),
                        f"≤ {analysis.low_height_ratio}",
                    ),
                    (
                        "급하강: 1초 중심 하강",
                        *_check(feature.center_y_change_1s, analysis.rapid_center_drop, True),
                        f"≥ {analysis.rapid_center_drop}",
                    ),
                    (
                        "1초 관절 움직임",
                        *_check(feature.movement_score_1s, analysis.movement_low_threshold, False),
                        f"≤ {analysis.movement_low_threshold}",
                    ),
                    (
                        "포즈 품질",
                        *_check(feature.pose_quality, analysis.min_pose_quality, True),
                        f"≥ {analysis.min_pose_quality}",
                    ),
                ]
                for label, value, passed, rule in rows:
                    if value is None and rule is None:
                        draw.text((VIDEO_W + 20, y), label, font=font, fill=(200, 200, 255))
                        y += 28
                        continue
                    mark = "●" if passed else ("○" if passed is False else "-")
                    color = (120, 230, 120) if passed else (170, 170, 170)
                    draw.text((VIDEO_W + 20, y), f"{mark} {label}", font=font, fill=color)
                    draw.text(
                        (VIDEO_W + 360, y), f"{value}  ({rule})", font=small, fill=(220, 220, 220)
                    )
                    y += 28
                draw.text(
                    (VIDEO_W + 20, y + 2),
                    "낮은 자세 판정: " + ("예" if feature.low_posture else "아니오"),
                    font=font,
                    fill=(255, 200, 120) if feature.low_posture else (200, 200, 200),
                )
                y += 32
                held = now - focus_track.low_since if focus_track.low_since is not None else 0.0
                need = analysis.risk_low_duration_sec
                draw.text(
                    (VIDEO_W + 20, y),
                    f"낮은 자세 지속 {held:.1f}초 / {need}초 · 급하강 이력 "
                    + ("있음" if focus_track.saw_rapid else "없음"),
                    font=font,
                    fill=(230, 230, 230),
                )
                bar_x, bar_y = VIDEO_W + 20, y + 32
                draw.rectangle((bar_x, bar_y, bar_x + 560, bar_y + 12), outline=(150, 150, 150))
                draw.rectangle(
                    (bar_x, bar_y, bar_x + int(560 * min(held / need, 1.0)), bar_y + 12),
                    fill=(255, 140, 60),
                )
        elif focus is not None:
            draw.text(
                (VIDEO_W + 20, y),
                "주시 인물 일시 미검출(가림·검출 누락)",
                font=font,
                fill=(220, 200, 160),
            )
        else:
            draw.text(
                (VIDEO_W + 20, y),
                "이상 상태 인물 없음 · 전체 인물 감시 중",
                font=font,
                fill=(170, 220, 170),
            )
            y += 34
            draw.text(
                (VIDEO_W + 20, y),
                "급하강이나 낮은 자세가 감지되면 해당 인물을 여기서 설명한다.",
                font=small,
                fill=(170, 170, 170),
            )

        for trigger_time, _runtime, path, track_id in fired[-1:]:
            draw.rectangle((20, 20, VIDEO_W - 20, 80), fill=(200, 30, 30))
            draw.text(
                (36, 32),
                f"위험 후보 생성 {trigger_time:.2f}초 · ID {track_id} · {path} · "
                "후속 검토용(확정 경보 아님)",
                font=font,
                fill=(255, 255, 255),
            )
        draw.text(
            (20, VIDEO_H + 6),
            "화면 전체 최고 경고 단계(현재까지)",
            font=small,
            fill=(220, 220, 220),
        )
        legend_x = 330
        legend = [("미검출", (70, 70, 70)), ("정상", (80, 140, 80))] + [
            (STATE_STYLE[s][0], STATE_STYLE[s][1])
            for s in (
                TrackState.RAPID_DESCENT,
                TrackState.LOW_POSTURE,
                TrackState.IMMOBILE,
                TrackState.COOLDOWN,
            )
        ]
        for name, bgr in legend:
            draw.rectangle((legend_x, VIDEO_H + 10, legend_x + 14, VIDEO_H + 24), fill=bgr[::-1])
            draw.text((legend_x + 20, VIDEO_H + 6), name, font=small, fill=(220, 220, 220))
            legend_x += 40 + int(draw.textlength(name, font=small))
        draw.text((20, VIDEO_H + 90), caption, font=small, fill=(170, 170, 170))
        writer.write(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--title", default="낙상 후보 검출 과정")
    parser.add_argument("--caption", default="")
    parser.add_argument("--ffmpeg", default="", help="지정하면 결과를 H.264로 변환한다.")
    args = parser.parse_args()

    pipeline_module.TrackFeatureExtractor = RecordingExtractor
    config = load_config(args.config)
    config.camera.source = args.source
    config.diagnostics.enabled = False
    # 클립 폴더가 어지럽지 않게 후보 묶음(candidate.json, 대표 프레임)은 _events 아래에 둔다.
    config.evidence.output_dir = str(args.out.parent / "_events" / args.out.stem)
    demo = DemoPipeline(config, args.start, args.end)
    try:
        demo.run()
    except StopDemo:
        pass
    print(f"기록 프레임 {len(demo.records)}개, 후보 {len(demo.triggers)}건 {demo.triggers}")
    render(demo, config, args.out, args.title, args.caption)
    if args.ffmpeg:
        # OpenCV mp4v는 일부 플레이어·브라우저에서 재생되지 않아 H.264로 다시 저장한다.
        temp = args.out.with_name(args.out.stem + ".h264.tmp.mp4")
        subprocess.run(
            [
                args.ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(args.out),
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(temp),
            ],
            check=True,
        )
        temp.replace(args.out)
    print("출력:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
