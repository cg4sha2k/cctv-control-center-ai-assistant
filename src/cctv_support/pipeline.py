"""영상 입력부터 위험 후보 파일 저장까지 연결하는 실행 파이프라인."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from cctv_support.config import AppConfig
from cctv_support.diagnostics import DiagnosticWriter
from cctv_support.domain import Keypoint, Observation
from cctv_support.evidence import CandidateCollector, EvidenceBuffer, EvidenceFrame
from cctv_support.features import TrackFeatureExtractor
from cctv_support.state_machine import RiskStateMachine

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TrackRuntime:
    extractor: TrackFeatureExtractor
    state_machine: RiskStateMachine
    last_seen: float
    last_observation: Observation
    # 처음 만들어진 트랙 키. handoff 뒤에도 유지되어 진단 로그에서 같은 이력을 묶는다.
    history_key: str = ""


class CCTVLocalPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.tracker_epoch = 0
        self.tracks: dict[str, TrackRuntime] = {}
        self.buffer = EvidenceBuffer(
            buffer_sec=config.evidence.buffer_sec,
            evidence_fps=config.runtime.evidence_fps,
        )
        self.collector = CandidateCollector(config.evidence, self.buffer)
        self.diagnostics: DiagnosticWriter | None = None

    def run(self) -> None:
        # 무거운 선택 의존성은 실제 실행할 때만 불러온다. 순수 로직 테스트에는 필요 없다.
        import cv2
        from ultralytics import YOLO

        source = self._normalize_source(self.config.camera.source)
        if self.config.diagnostics.enabled:
            self.diagnostics = DiagnosticWriter(self.config.diagnostics.output_dir, source)
            LOGGER.info("진단 CSV: %s", self.diagnostics.path)
        model = YOLO(self.config.model.weights)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"영상 소스를 열 수 없습니다: {source}")

        is_file = isinstance(source, str) and not source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )
        first_monotonic = time.monotonic()
        last_inference_at = float("-inf")

        LOGGER.info("파이프라인 시작: camera=%s source=%s", self.config.camera.camera_id, source)
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    if is_file:
                        break
                    LOGGER.warning(
                        "스트림 읽기 실패. %.1f초 후 재접속",
                        self.config.runtime.reconnect_delay_sec,
                    )
                    capture.release()
                    time.sleep(self.config.runtime.reconnect_delay_sec)
                    capture = cv2.VideoCapture(source)
                    self.tracker_epoch += 1
                    self.tracks.clear()
                    # persist=True로 유지된 Ultralytics 내부 tracker까지 확실히 초기화한다.
                    # 재연결 전후의 서로 다른 사람에게 같은 추적 이력이 이어지는 것을 막는다.
                    model = YOLO(self.config.model.weights)
                    continue

                timestamp = self._timestamp(capture, is_file, first_monotonic)
                wall_time_iso = datetime.now().astimezone().isoformat(timespec="milliseconds")
                prepared = self._apply_camera_masks(frame)
                self._buffer_evidence(prepared, timestamp, wall_time_iso)

                # 입력 FPS가 높아도 추론은 설정 FPS까지만 수행한다.
                if timestamp - last_inference_at >= 1.0 / self.config.runtime.inference_fps:
                    result = model.track(
                        prepared,
                        persist=True,
                        tracker=self.config.model.tracker,
                        classes=[0],
                        conf=self.config.model.confidence,
                        iou=self.config.model.iou,
                        imgsz=self.config.model.image_size,
                        device=self.config.model.device,
                        quantize=(
                            self.config.model.quantize
                            if self.config.model.device != "cpu"
                            else None
                        ),
                        verbose=False,
                    )[0]
                    self._process_result(result, timestamp, wall_time_iso, prepared.shape)
                    last_inference_at = timestamp

                    if self.config.runtime.display:
                        cv2.imshow("CCTV Support - q to quit", result.plot())
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                for path in self.collector.finalize_ready(timestamp):
                    LOGGER.info("Candidate Bundle 완료: %s", path)
                self._expire_tracks(timestamp)
        finally:
            # 파일이 끝나도 가능한 프레임으로 대기 후보를 저장한다.
            self.collector.finalize_ready(time.monotonic(), force=True)
            if self.diagnostics is not None:
                self.diagnostics.close()
            capture.release()
            if self.config.runtime.display:
                cv2.destroyAllWindows()

    def _process_result(
        self, result, timestamp: float, wall_time_iso: str, shape: tuple[int, ...]
    ) -> None:
        boxes = result.boxes
        keypoints = result.keypoints
        if boxes is None or boxes.id is None or keypoints is None:
            return

        ids = boxes.id.int().cpu().tolist()
        active_track_keys = {
            f"{self.config.camera.camera_id}:{self.tracker_epoch}:{track_id}" for track_id in ids
        }
        xyxy_list = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        points_xy = keypoints.xy.cpu().tolist()
        points_conf = (
            keypoints.conf.cpu().tolist()
            if keypoints.conf is not None
            else [[1.0] * len(points) for points in points_xy]
        )
        height, width = shape[:2]

        for track_id, bbox, bbox_conf, coordinates, point_confidences in zip(
            ids, xyxy_list, confidences, points_xy, points_conf
        ):
            points = tuple(
                Keypoint(float(x), float(y), float(confidence))
                for (x, y), confidence in zip(coordinates, point_confidences)
            )
            observation = Observation(
                camera_id=self.config.camera.camera_id,
                tracker_epoch=self.tracker_epoch,
                track_id=int(track_id),
                timestamp=timestamp,
                wall_time_iso=wall_time_iso,
                frame_width=width,
                frame_height=height,
                bbox_xyxy=tuple(float(value) for value in bbox),
                bbox_confidence=float(bbox_conf),
                keypoints=points,
            )
            runtime = self.tracks.get(observation.track_key)
            if runtime is None:
                runtime = self._take_handoff_runtime(observation, active_track_keys)
            if runtime is None:
                runtime = TrackRuntime(
                    extractor=TrackFeatureExtractor(self.config.analysis),
                    state_machine=RiskStateMachine(self.config.analysis),
                    last_seen=timestamp,
                    last_observation=observation,
                    history_key=observation.track_key,
                )
                self.tracks[observation.track_key] = runtime

            feature = runtime.extractor.update(observation)
            state_before = runtime.state_machine.state
            trigger = runtime.state_machine.update(observation, feature)
            if self.diagnostics is not None:
                self.diagnostics.write(
                    source=self.config.camera.source,
                    observation=observation,
                    feature=feature,
                    state_before=state_before,
                    state_after=runtime.state_machine.state,
                    triggered=trigger is not None,
                    history_key=runtime.history_key or observation.track_key,
                )
            runtime.last_seen = timestamp
            runtime.last_observation = observation
            if trigger is not None:
                LOGGER.warning(
                    "위험 후보 발생: track=%s path=%s", trigger.track_key, trigger.trigger_path
                )
                self.collector.submit(trigger)

    def _take_handoff_runtime(
        self, observation: Observation, active_track_keys: set[str]
    ) -> TrackRuntime | None:
        """짧게 끊긴 근접 트랙의 특징/상태 이력을 새 tracker ID로 이전한다.

        현재 프레임에 살아 있는 ID는 후보에서 제외한다. 따라서 서로 나란히 있는 두
        사람의 활성 트랙을 빼앗는 대신, detector 누락 뒤 새로 생긴 ID만 연결한다.
        """

        max_gap = self.config.runtime.track_handoff_max_sec
        if max_gap <= 0:
            return None

        matches: list[tuple[float, str, TrackRuntime]] = []
        for old_key, runtime in self.tracks.items():
            if old_key in active_track_keys:
                continue
            gap = observation.timestamp - runtime.last_seen
            if not 0 < gap <= max_gap:
                continue
            distance = self._normalized_center_distance(observation, runtime.last_observation)
            if distance <= self.config.runtime.track_handoff_max_distance:
                matches.append((distance, old_key, runtime))

        if not matches:
            return None
        distance, old_key, runtime = min(matches, key=lambda item: item[0])
        del self.tracks[old_key]
        self.tracks[observation.track_key] = runtime
        LOGGER.debug(
            "트랙 handoff: %s -> %s (거리=%.3f)",
            old_key,
            observation.track_key,
            distance,
        )
        return runtime

    @staticmethod
    def _normalized_center_distance(current: Observation, previous: Observation) -> float:
        """이전 bbox 대각선 길이로 정규화한 중심점 거리다."""

        px1, py1, px2, py2 = previous.bbox_xyxy
        cx1, cy1, cx2, cy2 = current.bbox_xyxy
        previous_center = ((px1 + px2) / 2.0, (py1 + py2) / 2.0)
        current_center = ((cx1 + cx2) / 2.0, (cy1 + cy2) / 2.0)
        diagonal = max(math.hypot(px2 - px1, py2 - py1), 1.0)
        return math.dist(previous_center, current_center) / diagonal

    def _buffer_evidence(self, frame, timestamp: float, wall_time_iso: str) -> None:
        import cv2

        # 먼저 시간 간격을 확인하여 불필요한 JPEG 인코딩을 줄인다.
        if (
            self.buffer.last_timestamp is not None
            and timestamp - self.buffer.last_timestamp < self.buffer.minimum_interval
        ):
            return
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.config.runtime.jpeg_quality]
        )
        if ok:
            self.buffer.add(EvidenceFrame(timestamp, wall_time_iso, encoded.tobytes()))

    def _apply_camera_masks(self, frame):
        import cv2
        import numpy as np

        # 일부 데이터셋이나 카메라는 한 프레임에 여러 센서 화면을 합쳐 제공한다.
        # crop은 추론 전에 필요한 화면만 남기므로 ROI 마스킹보다 효율적이다.
        if self.config.camera.crop_rect:
            source_height, source_width = frame.shape[:2]
            x1, y1, x2, y2 = self.config.camera.crop_rect
            frame = frame[
                int(y1 * source_height) : int(y2 * source_height),
                int(x1 * source_width) : int(x2 * source_width),
            ]

        height, width = frame.shape[:2]
        output = frame.copy()
        roi = self.config.camera.roi_polygon
        if roi:
            polygon = np.array([[int(x * width), int(y * height)] for x, y in roi], dtype=np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            output = cv2.bitwise_and(output, output, mask=mask)
        for x1, y1, x2, y2 in self.config.camera.privacy_masks:
            cv2.rectangle(
                output,
                (int(x1 * width), int(y1 * height)),
                (int(x2 * width), int(y2 * height)),
                (0, 0, 0),
                thickness=-1,
            )
        return output

    def _expire_tracks(self, now: float) -> None:
        expired = [
            key
            for key, runtime in self.tracks.items()
            if now - runtime.last_seen >= self.config.runtime.track_expire_sec
        ]
        for key in expired:
            del self.tracks[key]

    @staticmethod
    def _normalize_source(source: str | int) -> str | int:
        if isinstance(source, str) and source.isdigit():
            return int(source)
        return (
            str(Path(source).expanduser())
            if isinstance(source, str) and "://" not in source
            else source
        )

    @staticmethod
    def _timestamp(capture, is_file: bool, first_monotonic: float) -> float:
        if is_file:
            import cv2

            return max(0.0, capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        return time.monotonic() - first_monotonic
