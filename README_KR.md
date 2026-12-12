# DBD Auto Mapper v0.2 — 데이터셋 및 YOLO 객체 탐지 학습

Dead by Daylight 게임 화면에서 오브젝트를 탐지하기 위한 데이터셋 준비 및 YOLO 학습 프로젝트입니다.

> 현재 작업 기준은 **Bounding Box 객체 탐지(Detection)** 입니다. 예전 Segmentation 안내와 달리, 현재 Label Studio에서 내보낸 박스 라벨을 사용합니다.

## 목차

1. [하드웨어 및 개발 환경](#1-하드웨어-및-개발-환경)
2. [Conda 환경 생성](#2-conda-환경-생성)
3. [라이브러리 설치](#3-라이브러리-설치)
4. [PyTorch CPU 버전이 설치된 경우](#4-pytorch-cpu-버전이-설치된-경우)
5. [GPU 사용 확인](#5-gpu-사용-확인)
6. [Label Studio 실행 및 라벨링](#6-label-studio-실행-및-라벨링)
7. [영상에서 이미지 추출](#7-영상에서-이미지-추출)
8. [YOLO 데이터셋 구성](#8-yolo-데이터셋-구성)
9. [학습 설정 및 실행](#9-학습-설정-및-실행)
10. [이미지 테스트](#10-이미지-테스트)
11. [문제 해결](#11-문제-해결)
12. [현재 범위와 한계](#12-현재-범위와-한계)

## 1. 하드웨어 및 개발 환경

현재 개발 테스트 환경:

- OS: Windows
- GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU (VRAM 4GB)
- CPU: AMD Ryzen 9 5900HX
- Python: 3.11 이상 권장
- 가상환경: Conda (`DBD_coach`)

RTX 3050 Ti 4GB에서는 우선 `imgsz=512`, `batch=1`로 시작합니다. 메모리 여유와 학습 상황을 확인한 뒤에만 batch 또는 이미지 크기를 높이세요.

## 2. Conda 환경 생성

Anaconda Prompt 또는 PowerShell에서 실행합니다.

```powershell
conda create -n DBD_coach python=3.11 -y
conda activate DBD_coach
python --version
python -m pip install --upgrade pip
```

이미 `DBD_coach` 환경이 있다면 생성 명령은 건너뛰고 활성화만 합니다.

## 3. 라이브러리 설치

프로젝트 최상위 폴더에서 실행합니다.

```powershell
conda activate DBD_coach
python -m pip install -r requirements.txt
```

`requirements.txt`에 포함된 주요 패키지:

| 패키지 | 용도 |
|---|---|
| `ultralytics` | YOLO 모델 학습 및 추론 |
| `opencv-python` | 영상 처리 및 프레임 추출 |
| `PyYAML` | YOLO 데이터셋 설정 파일 처리 |
| `tqdm` | 작업 진행률 표시 |
| `numpy` | 배열 및 이미지 데이터 처리 |
| `label-studio` | 이미지 라벨링 웹 도구 |
| `sentry-sdk<3` | Label Studio 실행 시 Sentry SDK 호환 문제 방지 |

**PyTorch는 requirements.txt에서 일부러 제외했습니다.** CPU 전용 패키지가 설치되는 일을 방지하고, 사용하는 PC의 CUDA 환경에 맞는 빌드를 공식 설치 선택기에서 별도로 설치하기 위해서입니다. PyTorch 설치 시 `torch`, `torchvision`을 함께 설치하세요. `torchaudio`는 이 프로젝트의 이미지 탐지 학습에는 필수 패키지가 아닙니다.

## 4. PyTorch CPU 버전이 설치된 경우

다음 명령으로 현재 설치 상태를 확인합니다.

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda)"
```

다음과 같이 나오면 CPU 전용 PyTorch입니다.

```text
PyTorch: ...+cpu
CUDA available: False
CUDA build: None
```

### NVIDIA GPU용 PyTorch 재설치

1. 기존 PyTorch 패키지를 제거합니다.

```powershell
python -m pip uninstall -y torch torchvision torchaudio
```

2. 공식 PyTorch 설치 페이지를 엽니다.

https://pytorch.org/get-started/locally/

3. 설치 선택기에서 다음 항목을 선택합니다.

- PyTorch Build: Stable
- OS: Windows
- Package: Pip
- Language: Python
- Compute Platform: 사용 가능한 CUDA 항목 중 선택

4. 페이지에 표시되는 명령을 `DBD_coach` 환경에서 그대로 실행합니다.

> CUDA 버전은 `nvidia-smi`에 표시되는 숫자만 보고 임의로 명령을 만들지 마세요. PyTorch 공식 선택기가 제공하는 설치 명령을 사용하세요. NVIDIA 드라이버의 CUDA 지원 버전과 PyTorch wheel의 CUDA 빌드 표기는 서로 다른 개념입니다.

5. 설치 후 다시 확인합니다.

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not detected')"
```

정상적인 GPU 설치라면 `CUDA available: True`와 GPU 이름이 표시됩니다.

간단한 GPU 연산 테스트:

```powershell
python -c "import torch; x=torch.randn(1000,1000,device='cuda'); print(x.device); print('GPU test passed')"
```

## 5. GPU 사용 확인

```powershell
nvidia-smi
```

학습 중 실시간으로 확인하려면 별도의 PowerShell 창에서 실행합니다.

```powershell
nvidia-smi -l 1
```

`GPU-Util`은 GPU 연산 사용률이며, 낮은 사용률만으로 CPU 학습이라고 단정할 수 없습니다. `Memory-Usage`, 프로세스 목록, 학습 로그의 장치 표시도 함께 확인하세요.

학습 코드에서 GPU를 명시하려면 다음과 같이 설정합니다.

```python
device=0
```

단, `torch.cuda.is_available()`가 `True`인지 먼저 확인해야 합니다.

## 6. Label Studio 실행 및 라벨링

### 설치

`requirements.txt` 설치에 Label Studio가 포함되어 있습니다. 별도로 설치해야 한다면:

```powershell
conda activate DBD_coach
python -m pip install label-studio
```

### Sentry SDK 호환 오류 해결

Label Studio 실행 중 아래와 비슷한 오류가 발생할 수 있습니다.

```text
TypeError: Unknown option 'send_default_pii'
```

이 경우 같은 Conda 환경에서 다음 명령을 실행합니다.

```powershell
python -m pip install "sentry-sdk<3"
```

### 실행

```powershell
conda activate DBD_coach
label-studio start
```

브라우저에서 Label Studio 화면이 열리면 프로젝트를 만들고 이미지 파일을 업로드합니다. 업로드 파일 수 제한 오류가 발생하면 이미지를 여러 묶음으로 나누어 업로드하세요.

### 현재 사용 클래스

현재 프로젝트에서 사용 중인 클래스 순서는 다음과 같습니다. YOLO 라벨 텍스트의 class ID와 이름 순서를 일치시켜야 합니다.

| ID | 클래스 |
|---:|---|
| 0 | `Totem` |
| 1 | `board` |
| 2 | `cabinit` |
| 3 | `generator` |
| 4 | `killer` |
| 5 | `serviver` |
| 6 | `structure` |
| 7 | `window_frame` |

주의: `cabinit`과 `serviver`는 현재 export에서 사용한 실제 이름입니다. 이름을 `cabinet`, `survivor`로 정리하려면 데이터셋의 클래스 이름과 YAML을 함께 변경하고, 숫자 class ID 순서는 유지하세요. 기존 라벨 ID를 임의로 재배열하지 마세요.

Label Studio에서 Bounding Box/Object Detection 형식으로 라벨링하고, YOLO 형식으로 Export합니다.

## 7. 영상에서 이미지 추출

프로젝트의 프레임 추출 도구 예시:

```powershell
python tools/extract_frames.py "C:\Users\PC\Videos\dbd_match.mp4"
```

프레임 추출이 진행되면 JPG 파일이 생성됩니다. 영상 길이와 추출 간격에 따라 시간이 걸릴 수 있습니다. 생성된 파일 수와 실제 출력 폴더를 확인하세요.

다양한 맵, 조명, 거리, 카메라 각도, 생존자/살인마 시점의 이미지를 모으세요. 연속 프레임만 대량으로 모으면 비슷한 이미지가 많아질 수 있습니다.

## 8. YOLO 데이터셋 구성

Label Studio에서 Export한 이미지와 라벨은 파일명이 서로 대응해야 합니다.

예시:

```text
dataset/
└── raw/
    ├── classes.txt
    ├── images/
    │   ├── image001.jpg
    │   └── image002.jpg
    └── labels/
        ├── image001.txt
        └── image002.txt
```

이미지와 라벨은 같은 폴더에 둘 필요가 없습니다. `images`와 `labels`로 분리하고, 파일의 이름(stem)을 동일하게 유지합니다.

### data.yaml 예시

현재 프로젝트에서 실제로 사용 중인 클래스 순서에 맞춰 작성해야 합니다. 아래는 클래스 ID를 0~7로 유지한 예시입니다.

```yaml
path: dataset/raw
train: images
val: images

names:
  0: totem
  1: board
  2: cabinet
  3: generator
  4: killer
  5: survivor
  6: structure
  7: window_frame
```

위 예시는 train과 val에 같은 이미지를 지정한 빠른 실행 확인용 설정입니다. 이 상태의 validation 지표는 독립적인 성능 평가로 사용할 수 없습니다. 정식 평가 전에는 이미지와 라벨 쌍을 함께 train/val/test로 분리하세요.

**중요:** `classes.txt`의 실제 순서와 각 YOLO 라벨 파일 첫 번째 숫자(class ID)가 반드시 일치해야 합니다. 위 클래스 이름은 예시이므로 실제 export 결과를 확인한 뒤 사용하세요.

## 9. 학습 설정 및 실행

현재 라벨은 Bounding Box이므로 Detection 모델을 사용합니다.

- 모델: `yolo11n.pt`
- Task: `detect`
- RTX 3050 Ti 4GB 시작 설정: `imgsz=512`, `batch=1`
- GPU: CUDA 확인 후 `device=0`

기존 `train.py`를 실행합니다.

```powershell
conda activate DBD_coach
python train.py
```

명령행 인자를 지원하는 버전이라면 다음처럼 설정을 바꿀 수 있습니다.

```powershell
python train.py --epochs 30 --imgsz 512 --batch 1 --device 0
```

학습 결과의 일반적인 저장 위치 예시:

```text
runs/
└── detect/
    └── dbd_train/
        └── weights/
            ├── best.pt
            └── last.pt
```

실제 경로는 `project`, `name`, Ultralytics 설정의 `runs_dir`에 따라 달라질 수 있습니다. 학습 코드에서 `results = model.train(...)`으로 반환값을 저장했다면 다음으로 실제 경로를 확인할 수 있습니다.

```python
print(Path(results.save_dir).resolve())
```

## 10. 이미지 테스트

학습된 `best.pt`와 테스트 이미지를 사용합니다.

```python
from ultralytics import YOLO

model = YOLO("runs/detect/dbd_train/weights/best.pt")

model.predict(
    source="test.jpg",
    conf=0.25,
    imgsz=640,
    device=0,
    save=True
)
```

모델 파일 경로는 실제 저장된 위치에 맞게 수정하세요. 결과 이미지는 Ultralytics가 출력한 저장 경로에서 확인합니다.

## 11. 문제 해결

### `torch.cuda.is_available()`가 False

- 현재 활성화된 Conda 환경이 `DBD_coach`인지 확인합니다.
- `torch.__version__`에 `+cpu`가 있는지 확인합니다.
- CPU 빌드를 제거하고 PyTorch 공식 설치 페이지에서 Windows/Pip/CUDA 명령을 다시 선택합니다.
- 재설치 후 Python을 새로 실행해 확인합니다.

### `label-studio` 명령을 찾을 수 없음

```powershell
conda activate DBD_coach
python -m pip install label-studio
label-studio start
```

### `Unknown option 'send_default_pii'`

```powershell
python -m pip install "sentry-sdk<3"
label-studio start
```

### GPU 메모리 부족

- `batch=1`로 낮춥니다.
- `imgsz=512` 또는 더 낮은 값으로 시작합니다.
- 게임 등 GPU를 사용하는 프로그램을 종료합니다.
- `cache=False`를 유지합니다.

### 학습 결과 경로가 중복됨

Ultralytics의 `project`, `name`, `runs_dir` 설정을 확인하고 실제 저장 경로를 출력합니다.

```python
print(Path(results.save_dir).resolve())
```

## 12. 현재 범위와 한계

- 이 프로젝트는 게임 화면에서 보이는 픽셀을 탐지하는 기반 단계입니다.
- 화면 탐지 결과만으로 게임 월드의 절대 좌표를 복원하지는 않습니다.
- 카메라 회전, 원근, 가림, 조명 차이에 대응하려면 다양한 장면의 라벨 데이터가 필요합니다.
- 초기 모델의 자동 라벨은 초안입니다. 사람이 검수하고 수정한 뒤 학습 데이터에 추가해야 합니다.
- 게임 영상과 데이터셋을 공유하거나 배포하기 전에는 게임 및 영상 제작자의 이용 조건을 확인하세요.

## 참고 자료

- [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)
- [Ultralytics 문서](https://docs.ultralytics.com/)
- [Label Studio 문서](https://labelstud.io/guide/)
