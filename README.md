# CCTV Support — 낙상 위험 후보 선별 PoC

제작: **정시우 (HeeV2k)**

CCTV 영상에서 **쓰러진 사람일 가능성이 있는 장면**을 로컬 PC에서 먼저 골라내는 Python 프로그램입니다.
사람의 자세를 추적하다가 낙상으로 보이는 움직임이 나오면, 전후 대표 프레임과 판단 근거를 담은 `candidate.json`을 저장합니다.

```text
영상 입력 (파일 / RTSP / 카메라)
  → YOLO11 Pose        사람 검출과 관절 추정
  → ByteTrack          사람별 추적
  → 시계열 특징 계산     자세, 하강, 움직임
  → 상태 머신           낙상 후보 판단
  → 대표 프레임 + candidate.json 저장
```

> **이 프로그램의 출력은 확정 경보가 아닙니다.**
> 최종 위험 판정, 자동 신고, 외부 알림 전송 기능은 없습니다. 연구·검증용 PoC이며 운영 환경에서 검증되지 않았습니다.

## 목차

- [주요 기능](#주요-기능)
- [요구 사항](#요구-사항)
- [설치](#설치)
- [빠른 시작](#빠른-시작)
- [출력물](#출력물)
- [설정](#설정)
- [동작 원리](#동작-원리)
- [검증 결과 요약](#검증-결과-요약)
- [평가·시연 도구](#평가시연-도구)
- [제한 사항](#제한-사항)
- [개발](#개발)
- [개인정보와 책임 있는 사용](#개인정보와-책임-있는-사용)
- [제작자](#제작자)
- [라이선스](#라이선스)

## 주요 기능

- 영상 파일, RTSP 스트림, OpenCV 카메라 입력
- YOLO11 Pose와 ByteTrack으로 사람별 관절 추적
- bbox 비율, 몸통 기울기, 중심 하강, 서 있을 때 대비 높이, 관절 움직임 계산
- 처음부터 낮은 자세인 사람과 서 있다가 쓰러진 사람을 구분하는 상태 머신
- 짧은 가림으로 추적 ID가 바뀌어도 분석 이력을 잇는 위치 기반 track handoff (선택)
- 후보 발생 시점 전후의 대표 프레임 저장 (기본 −8초 ~ +5초, 6장)
- 분석 영역(ROI), 개인정보 마스킹, 입력 crop 설정
- RTSP 끊김 시 자동 재접속, 재접속 전후 추적 이력 분리
- 트랙별 특징값과 상태 전이를 CSV로 남기는 진단 기능
- 여러 영상을 일괄 평가하고 집계하는 도구

## 요구 사항

| 항목 | 내용 |
|---|---|
| Python | 3.11 ~ 3.13 |
| OS | Linux 또는 WSL2 Ubuntu에서 개발·검증했습니다. Windows와 macOS 네이티브 실행은 확인하지 않았습니다. |
| GPU | CUDA를 지원하는 NVIDIA GPU 권장. CPU로도 실행할 수 있지만 느립니다. |
| 주요 패키지 | `ultralytics` 8.4.x, `opencv-python`, `lap`, `PyYAML` (설치 시 자동으로 받습니다) |

개발 환경은 RTX 4070 Ti 12GB, Python 3.12, WSL2 Ubuntu입니다.

## 설치

```bash
git clone https://github.com/cg4sha2k/cctv-control-center-ai-assistant.git
cd cctv-control-center-ai-assistant

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

테스트와 코드 검사 도구까지 받으려면 마지막 줄을 `python -m pip install -e '.[dev]'`로 바꿉니다.

GPU 인식 확인:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`True`가 나오면 GPU를 사용합니다. WSL2에서는 Linux용 NVIDIA 드라이버를 따로 설치하지 않고 Windows 드라이버를 그대로 씁니다.

### 모델 가중치

가중치 파일(`*.pt`)은 저장소에 들어 있지 않습니다. 기본 모델인 `yolo11s-pose.pt`는 첫 실행 때 Ultralytics가 자동으로 내려받습니다.

## 빠른 시작

분석할 영상 경로를 `--source`로 넘깁니다.

```bash
cctv-support --config config/default.yaml --source /path/to/video.mp4
```

후보가 생기면 로그에 `위험 후보 발생:` 줄이 찍히고, `runtime/events/` 아래에 후보 폴더가 만들어집니다.

### 명령행 옵션

| 옵션 | 설명 |
|---|---|
| `--config` | YAML 설정 파일 경로. 기본값 `config/default.yaml` |
| `--source` | 설정 파일의 영상 소스를 덮어씁니다. 파일 경로, RTSP URL, 카메라 번호 |
| `--display` | 관절과 추적 ID를 그린 분석 화면을 띄웁니다. `q`로 종료 |
| `--log-level` | `DEBUG`, `INFO`, `WARNING`, `ERROR` 중 하나. 기본값 `INFO` |

`python -m cctv_support`로도 똑같이 실행할 수 있습니다.

### RTSP 스트림

```bash
cctv-support --config config/default.yaml \
  --source 'rtsp://user:password@camera-address/stream'
```

비밀번호가 들어간 RTSP 주소는 YAML 파일이나 Git 저장소에 남기지 말고 실행 인자로 넘기십시오.

### CPU로 실행

설정 파일에서 `model.device`를 `"cpu"`로 바꿉니다.

## 출력물

후보 하나마다 폴더가 하나 생깁니다.

```text
runtime/events/
└── CCTV-01_20261026184318_track12/
    ├── candidate.json
    ├── frame_m8_0s.jpg     후보 시점 8초 전
    ├── frame_m4_0s.jpg
    ├── frame_m2_0s.jpg
    ├── frame_p0_0s.jpg     후보 시점
    ├── frame_p2_0s.jpg
    └── frame_p5_0s.jpg     후보 시점 5초 후
```

`candidate.json` 예시(일부 생략):

```json
{
  "schema_version": "1.0",
  "candidate_id": "CCTV-01_20261026184318_track12",
  "camera_id": "CCTV-01",
  "track": { "tracker_epoch": 0, "track_id": 12, "track_key": "CCTV-01:0:12" },
  "event": {
    "candidate_at": "2026-10-26T18:43:18.111+09:00",
    "trigger_path": "initial_low_then_immobile",
    "reason_codes": ["PROLONGED_LOW_POSTURE", "LOW_MOTION"],
    "low_posture_duration_sec": 3.87,
    "low_motion_duration_sec": 1.74
  },
  "features": {
    "timestamp": 46.98,
    "aspect_ratio": 1.08,
    "torso_angle_deg": 49.9,
    "height_ratio": 0.45,
    "movement_score_1s": 0.043,
    "low_posture": true,
    "low_motion": true,
    "rapid_posture_change": false,
    "pose_quality": 0.82
  },
  "evidence": {
    "frames": [
      { "offset_sec": -8.0, "path": "frame_m8_0s.jpg", "sha256": "540bee5f…" }
    ]
  },
  "downstream": { "status": "READY_FOR_MULTIMODAL_REVIEW" }
}
```

| 필드 | 의미 |
|---|---|
| `track` | 추적 ID와 tracker 세대. 세대는 RTSP 재접속마다 1씩 늘어납니다. |
| `event.trigger_path` | 후보가 만들어진 경로. [동작 원리](#동작-원리) 참고 |
| `event.reason_codes` | 후보 발생 이유 코드 |
| `features` | 후보 시점의 특징값. `timestamp`는 영상 시작 기준 초 |
| `evidence.frames` | 대표 프레임 파일명과 SHA-256 해시 |
| `downstream.status` | 후속 검토 단계로 넘길 준비가 됐다는 표시 |

## 설정

모든 동작은 YAML 설정 파일로 조정합니다. `config/default.yaml`을 복사해서 고쳐 쓰는 것을 권합니다.

### 제공 설정 파일

| 파일 | 용도 | 모델 / 입력 크기 |
|---|---|---|
| `config/default.yaml` | 일반적이고 보수적인 기본값 | yolo11s-pose / 640 |
| `config/urfd.yaml` | UR Fall Detection 실내 데이터 (depth+RGB 결합 영상에서 RGB만 crop) | yolo11s-pose / 640 |
| `config/outdoor_rsu.yaml` | 실외 고정 카메라용 v1 | yolo11s-pose / 960 |
| `config/outdoor_rsu_v2.yaml` | v1 + 정지 물체 오탐 차단 규칙. **현재 권장 실외 설정** | yolo11s-pose / 960 |
| `config/outdoor_rsu_v3a_img1920.yaml` | 실험: 입력 크기만 확대 | yolo11s-pose / 1920 |
| `config/outdoor_rsu_v3b_x1280.yaml` | 실험: 큰 모델 | yolo11x-pose / 1280 |
| `config/outdoor_rsu_v3c_x1920.yaml` | 실험: 큰 모델 + 큰 입력 | yolo11x-pose / 1920 |
| `config/bytetrack_cctv.yaml` | 실외 설정이 쓰는 ByteTrack 설정 (원거리, 짧은 가림 대응) | — |

모든 설정 파일의 `camera.source`는 자리표시자(`sample.mp4`)이므로 `--source`로 영상을 지정하거나 값을 바꿔서 씁니다. 후보와 진단 CSV는 실행한 폴더의 `runtime/` 아래에 저장되며, 저장 위치는 설정 파일의 `evidence.output_dir`과 `diagnostics.output_dir`에서만 바꿀 수 있습니다. 실외 설정은 `config/bytetrack_cctv.yaml`을 상대 경로로 참조하므로 프로젝트 루트에서 실행해야 합니다.

실외 설정(`outdoor_rsu*.yaml`)은 진단 CSV 저장이 켜져 있습니다. 긴 영상에서는 용량이 커지므로 필요 없으면 `diagnostics.enabled`를 `false`로 바꾸십시오.

설정 항목 전체 설명과 분석 영역(ROI)·개인정보 마스킹 설정법은 [docs/configuration.md](docs/configuration.md)에 있습니다.

## 동작 원리

사람마다 bbox 비율, 몸통 기울기, 서 있을 때 대비 높이, 중심 하강, 관절 움직임을 계산하고, 상태 머신이 다음 세 가지 경로 중 하나가 성립하면 후보를 만듭니다.

| `trigger_path` | 조건 |
|---|---|
| `initial_low_then_immobile` | 처음 보였을 때부터 낮은 자세이고, 저동작이 이어진 경우 |
| `rapid_descent_then_immobile` | 급하강 뒤 낮은 자세와 저동작이 이어진 경우 |
| `rapid_descent_then_low_posture` | 급하강 뒤 낮은 자세가 이어졌지만 저동작 판정은 불안정한 경우 |

특징 계산식과 상태 전이는 [docs/how-it-works.md](docs/how-it-works.md)에 있습니다.

## 검증 결과 요약

공개 데이터셋 영상 1,755개를 `config/outdoor_rsu_v2.yaml`로 평가한 결과입니다. 후보 단계 지표이며 확정 경보의 정확도가 아닙니다.

- **실외 감시카메라 오탐:** 낙상이 없는 일상 영상 32시간에서 후보 2건, 열화상 7시간에서 0건
- **실제 사고 낙상:** 741개 중 626개(84.5%) 성공. 후보가 나온 영상과, 바로 일어나 후보 대상이 아닌 낙상(바닥 2.5초 미만)을 합친 수치입니다. 바닥에 2.5초 이상 머문 184개만 보면 69개에서 후보가 나왔습니다.
- **실내 착석 공간:** 대합실·로비 5시간에서 오탐 후보 148건. 실내는 좌석 영역 제외 등 별도 설정이 필요합니다.
- **놓친 낙상의 주원인:** 판정 규칙이 아니라 사람 검출 단계입니다. 야간, 원거리, 상공 시점에서 누운 사람을 포즈 모델이 잡지 못합니다.

## 평가·시연 도구

`tools/` 아래 스크립트는 프로젝트 루트에서 가상환경을 켠 상태로 실행합니다.

| 도구 | 용도 |
|---|---|
| `tools/eval/build_manifest.py --root <데이터 폴더> --out <csv>` | 받아 둔 데이터셋을 평가 목록 CSV로 모읍니다. 개발 시 쓴 데이터셋 폴더 구조에 맞춰져 있습니다. |
| `tools/eval/run_batch.py --manifest <csv> --config <yaml> --run-dir <폴더> --workers N` | 목록의 영상을 여러 프로세스로 일괄 실행합니다. 중단해도 이어서 실행됩니다. |
| `tools/eval/summarize.py --run-dir <폴더>` | 그룹별 검출률(95% Wilson 구간), 시간당 후보 수, 대표 프레임 모음 이미지를 만듭니다. |
| `tools/eval/score_time_window.py --run-dir <폴더> --events <csv>` | 낙상 시각 라벨로 후보를 적중·사전·사후로 채점합니다. |
| `tools/eval/replay_state_machine.py --config <yaml> --diagnostics <폴더> --out <csv>` | 저장된 진단 CSV로 상태 머신만 다시 돌립니다. 모델 추론 없이 임계값 변경 효과를 몇 초 만에 확인합니다. |
| `tools/eval/camera_motion.py --videos <폴더> --out <csv>` | 고정 카메라와 이동 카메라 영상을 자동 분류합니다. |
| `tools/demo/render_detection_clip.py --config <yaml> --source <영상> --start <초> --end <초> --out <mp4>` | 관절, 추적 ID, 상태 전이, 임계값 비교를 영상에 그려 설명용 클립을 만듭니다. |

자기 영상으로 일괄 평가하려면 다음 열을 가진 CSV를 직접 만들어 `run_batch.py`에 넘기면 됩니다.

```text
video_id, dataset, path, label(fall|nofall), domain, group, camera, night, crop_rect, note
```

## 제한 사항

- **단일 영상 소스만 처리합니다.** 카메라 여러 대를 보려면 카메라마다 프로세스를 따로 실행해야 합니다.
- **임계값은 운영 기준이 아닙니다.** 설치 높이, 각도, 거리에 따라 결과가 크게 달라지므로 카메라별로 정상 행동과 위험 행동 영상을 모아 조정해야 합니다.
- **바로 일어나는 낙상은 후보가 되지 않습니다.** 낮은 자세가 일정 시간 이어져야 후보가 됩니다.
- **멀리 있거나 어두운 곳의 사람은 놓칩니다.** 포즈 모델이 사람을 검출하지 못하면 후보도 나오지 않습니다.
- **앉거나 눕는 것이 정상인 장소에서는 오탐이 많습니다.** 대합실, 벤치, 잔디밭 등이 해당합니다.
- **track handoff는 군중 속에서 다른 사람에게 이력을 넘길 수 있습니다.** 밀집 환경에서는 카메라별 검증이 필요합니다.
- 검증하지 못한 조건: 비·눈·안개, 카메라 흔들림과 PTZ 이동, 강한 압축 영상, 휠체어·유모차·큰 짐, 장시간 가림.

## 개발

```bash
python -m pip install -e '.[dev]'

ruff format src tests
ruff check src tests
pytest -q
```

단위 테스트는 영상 파일과 GPU 없이 실행됩니다.

### 폴더 구조

```text
config/                          설정 파일
docs/                            설정 항목과 동작 원리 상세 문서
src/cctv_support/
  cli.py                         명령행 진입점
  config.py                      설정 로딩과 검증
  domain.py                      단계 사이에 주고받는 자료형
  features.py                    시계열 특징 계산
  state_machine.py               낙상 후보 상태 머신
  pipeline.py                    전체 실행 흐름, track handoff
  evidence.py                    대표 프레임과 candidate.json 저장
  diagnostics.py                 트랙별 진단 CSV 저장
tests/                           단위 테스트
tools/eval/                      일괄 평가와 집계
tools/demo/                      설명용 클립 생성
tools/datasets/                  공개 데이터셋 내려받기 보조 스크립트
runtime/                         실행 중 생성되는 출력 (Git 제외)
```

## 개인정보와 책임 있는 사용

- CCTV 영상에는 개인정보가 들어 있습니다. 영상을 수집·분석·저장하기 전에 적용되는 법령과 기관 정책을 확인하십시오.
- 분석이 필요 없는 영역은 `roi_polygon`과 `privacy_masks`로 가리십시오. 가린 영역은 대표 프레임에도 저장되지 않습니다.
- 대표 프레임과 `candidate.json`에는 사람의 모습과 위치 정보가 들어 있으므로 접근 권한을 관리하십시오.
- 이 프로그램의 후보만으로 신고나 출동 같은 조치를 자동화하지 마십시오. 사람의 확인을 거쳐야 합니다.

## 제작자

**정시우** — 기획, 설계, 구현, 평가

## 라이선스

Copyright (C) 2026 정시우

이 프로젝트는 [GNU Affero General Public License v3.0](LICENSE)으로 배포됩니다.

[Ultralytics](https://github.com/ultralytics/ultralytics)의 코드와 YOLO11 모델에 의존하며, Ultralytics도 AGPL-3.0으로 배포됩니다. 이 프로그램을 수정·배포하거나 네트워크 서비스로 제공할 때는 소스 코드를 같은 조건으로 공개해야 합니다. 비공개 또는 상용 시스템에 쓰려면 Ultralytics의 별도 상용 라이선스를 확인하십시오.

평가에 쓴 공개 데이터셋은 각자의 라이선스를 따르며, 이 저장소에 포함되어 있지 않습니다.
