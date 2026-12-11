# 설정 항목

[README](../README.md)로 돌아가기

모든 동작은 YAML 설정 파일로 조정합니다. 제공되는 설정 파일 목록은 README의 "설정" 절에 있습니다.

## 주요 설정 항목

| 항목 | 설명 |
|---|---|
| `camera.source` | 영상 파일 경로, RTSP URL 또는 카메라 번호 |
| `camera.crop_rect` | 분석 전에 입력을 자르는 영역 `[x1, y1, x2, y2]` |
| `camera.roi_polygon` | 분석할 영역의 다각형. 바깥은 검게 가립니다. |
| `camera.privacy_masks` | 검게 가릴 사각형 목록 |
| `model.weights` | 포즈 모델 가중치 |
| `model.device` | `"0"`은 GPU 0번, `"cpu"`는 CPU |
| `model.image_size` | 모델 입력 크기. 클수록 멀리 있는 사람을 잘 잡지만 느려집니다. |
| `model.confidence` | 사람 검출 하한 |
| `runtime.inference_fps` | 초당 분석 횟수 상한. 기본 8 |
| `runtime.evidence_fps` | 대표 프레임 후보를 보관하는 빈도. 기본 2 |
| `runtime.track_handoff_max_sec` | 추적 ID가 바뀌었을 때 이력을 이을 최대 공백 시간. 0이면 끕니다. |
| `analysis.low_*` | 낮은 자세를 판단하는 임계값 |
| `analysis.rapid_*` | 급하강을 판단하는 임계값 |
| `analysis.movement_low_threshold` | 저동작으로 보는 관절 움직임 상한 |
| `analysis.immobile_confirm_sec` | 저동작이 이만큼 이어져야 무동작으로 봅니다. |
| `analysis.risk_low_duration_sec` | 낮은 자세가 이만큼 이어져야 후보가 됩니다. |
| `analysis.cooldown_sec` | 같은 사람에게서 후보를 다시 만들기까지의 대기 시간 |
| `analysis.initial_low_min_pose_quality` | 처음부터 낮은 자세였던 트랙에 요구하는 평균 포즈 품질. 0이면 끕니다. |
| `evidence.output_dir` | 후보 폴더 저장 위치 |
| `evidence.frame_offsets_sec` | 저장할 대표 프레임의 시점 (후보 시점 기준 초) |
| `diagnostics.enabled` | 트랙별 특징 CSV 저장 여부 |

## 좌표와 영역 설정

좌표는 모두 영상 크기에 대한 0.0~1.0 비율입니다.

```yaml
camera:
  roi_polygon:
    - [0.05, 0.20]
    - [0.95, 0.20]
    - [0.95, 0.95]
    - [0.05, 0.95]
  privacy_masks:
    - [0.00, 0.00, 0.20, 0.18]
```

ROI 바깥과 마스킹 영역은 추론과 저장 전에 검게 처리되므로, 대표 프레임에도 남지 않습니다.
