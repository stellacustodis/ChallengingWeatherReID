# Weather-Robust Person Re-Identification

악천후와 야간에 무력해지는 CCTV를, 카메라를 교체하지 않고 소프트웨어로 보완하려 한 학부 졸업작품이다.
4인 팀으로 수행하였으며, 본인은 팀장으로서 우분투 측 모델 시스템 전체와 데이터 합성 방법 설계를 담당하였다.

---

## 1. 서론

### 1.1 연구 배경

2023년 3월 29일 밤 11시 46분, 서울 강남구 역삼동의 한 아파트 앞에서 납치 사건이 발생하여
살인으로 이어졌다. 강남에는 서울시에서 가장 많은 방범용 CCTV 6,495대가 설치되어 있고
납치 현장 50m 근방에도 360도 회전이 가능한 방범용 CCTV가 있었으나 초동수사가 지연되었다.
야간 관제 거리가 제한되어 확인이 불가능하였고, 저조도 환경에서 차량 번호판을 신속히 식별하지
못해 용의 차량 확인이 늦어졌기 때문이다.

같은 해 12월의 경복궁 담벼락 낙서 사건도 유사하다. 서울 시내에 다수의 CCTV가 있었음에도
검거까지 사흘이 소요되었으며, 균일하지 않은 야간 화질이 문제점으로 지적되었다.

서울은 중국을 제외하면 전 세계 도시 중 CCTV 설치 밀도 2위로, 1,000명당 14.47대가 설치되어
있다. 카메라가 부족해서가 아니라, 야간에는 설치된 카메라가 제 역할을 하지 못해 발생한 문제이다.

대안으로 적외선 CCTV가 제시되지만 한계가 분명하다. 흑백 영상을 제공하므로 물체 식별 및 세부
사항 파악이 어렵고, 내장 적외선 조명이 제한적이어서 넓은 영역을 확인하기 어렵다. 바람·태양광·
실내외 온도차 등 주변 환경 조건에 크게 영향을 받으며, 일반 카메라보다 고가여서 예산이 제한된
공공기관이 6,495대를 전면 교체하는 것은 현실적이지 않다.

따라서 본 과제는 **현재의 CCTV 시스템을 그대로 유지한 채 입력 영상 측면에서 문제를 해결하는**
방향을 택하였다. 눈·비·안개·저조도로 열화된 영상을 복원한 뒤 사람을 재식별하는 소프트웨어
시스템을 구축하는 것이다.

### 1.2 연구 목표

현장 적용 가능성을 판단할 수 있도록 정량적 조건을 설정하였다.

- **환경별 Rank-3 재식별 정확도 90% 이상** — 상위 3개 후보 안에 정답이 포함되면 관제 인력이
  육안으로 판별할 수 있다고 보았다
- **GPU 메모리 사용량 11 GB 미만** — 연구용 서버가 아니라 공공기관이 도입 가능한 수준의 장비를 상정
- **우분투 단일 환경에서 전체 시스템 통합** — 모델별로 실행 환경이 분리되면 현장 이관이 불가능
- **윈도우 클라이언트를 통한 원격 사용** — 관제 담당자가 리눅스 환경을 직접 다루지 않도록

---

## 2. 시스템 설계

### 2.1 구조 선택 — 단일 복원 모델 대신 모듈 연결

초기 구상은 **날씨 종류와 무관하게 하나의 모델이 복원을 수행하는 것**이었다. 그러나 해당 방향의
SOTA 모델들을 실제로 검토한 결과, 대부분 디퓨전 기반으로 지나치게 무거워 "작은 메모리 사용,
빠른 추론"이라는 두 목표를 달성할 수 없었다. 또한 그러한 모델들조차 환경에 따라 다른 가중치를
사용하고 있어, 학부 수준에서 이를 해결하기는 어렵다고 판단하였다.

이에 **날씨를 먼저 분류하고 해당 복원기만 선택적으로 통과시키는 모듈 구조**를 채택하였다.
대가는 명확하다. 모델과 모델이 연결되는 지점마다 병목이 발생하여 전체 추론 시간이 증가한다.
일부 모델은 오픈소스로 공개되지 않았거나 torch가 아닌 jax로 구현되어 **하나의 가상환경 내에
모듈화하는 작업 자체가 부담**이었다. 그럼에도 11 GB 예산 안에서 실제로 끝까지 동작하는 시스템을
만드는 편이, 이상적이지만 현장에 올릴 수 없는 모델보다 낫다고 보았다.

지금 돌이켜보아도 이 판단 자체는 타당하였다고 생각한다. 다만 병목을 불가피한 대가로 남겨둔 점은
아쉽다. 시스템을 완성한 뒤 확인해 보니 **가장 큰 병목은 모델 간 연결이 아니라 윈도우 PC와 서버
간 통신**이었는데, 이는 과제 후반에야 파악하였다.

### 2.2 학습·평가 데이터 구축

악천후 조건의 CCTV 데이터셋은 존재하지 않으므로 직접 구축하였다.

**날씨 합성.** 비와 눈은 노이즈를 생성한 뒤 모션 블러로 방향과 길이를 부여하는 방식으로,
안개는 단안 영상에서 깊이를 추정하여 거리에 비례하도록 합성하는 방식으로 제작하였다.

**저조도 합성.** 통상적으로는 감마 변환으로 주간 영상을 어둡게 만들어 사용하지만, 이는
"어둡게 만든 밝은 사진"일 뿐 실제 야간 영상과 노이즈 특성 및 색 분포가 다르다. 이에
**저조도 복원 모델을 반대 방향으로 재학습하여 저조도 생성기로 활용**하는 방법을 고안하였다.
LOLv1에 동일 장면의 밝은/어두운 쌍이 존재한다는 점을 이용해 RGB 히스토그램으로 검증한 결과,
감마 변환은 원본 밝은 영상의 분포를 그대로 유지한 반면 본 방법은 실제 저조도 영상의 분포에
근접하였다. 이 방법으로 대한전자공학회 2024년 추계학술대회에 논문을 발표하였다.

> J. Oh, **J. Lee**, and E. Lee, "A Method for Improving Person Re-identification Using
> Image Restoration," *Proc. 2024 Fall Conf. Korean Inst. Elect. Electron. Eng.*,
> Seoul, Korea, 2024, pp. 1399–1401.

### 2.3 실제 환경 데이터 수집

벤치마크 수치만으로는 현장 활용 가능성을 판단할 수 없다고 보아 실제 영상을 직접 촬영하였다.
무궁관–미래관–ROTC로 이어지는 경로의 **9개 주요 지점에 삼각대를 설치**하고 200만 화소
스마트폰 카메라로 촬영하였으며, 사전에 섭외한 **총 15명**(주간 10명, 야간 10명, 이 중 5명은
양쪽 모두)이 지정된 구역에 등장하고 퇴장하도록 구성하였다. 범죄자 색출 및 실종자 수색과 같은
실제 상황을 가정한 설계이다. 촬영은 맑은 낮과 밤으로 제한되었고, 눈·비·안개 조건은 주간
촬영분을 프레임 단위로 잘라 합성하여 제작하였다.

---

## 3. 실험 결과

### 3.1 환경별 복원 전후 재식별 정확도

시스템의 전제인 "복원하면 재식별 성능이 회복된다"를 먼저 정량적으로 확인하였다.
Market-1501에 환경별 노이즈를 합성하고 복원기를 통과시켜 Rank-1을 측정하였다.
깨끗한 원본의 기준선은 95.84%이다.

| 환경 | 복원기 | 복원 전 | 복원 후 | 개선 |
|---|---|---:|---:|---:|
| 저조도 | SCI | 41.12% | **88.36%** | +47.24%p |
| 안개 | C2PNet | 54.96% | **77.64%** | +22.68%p |
| 눈 | LMQFormer | 72.83% | **87.56%** | +14.73%p |
| 비 | MPRNet | 87.02% | **94.98%** | +7.98%p |

**저조도에서 재식별이 사실상 붕괴(41%)하던 것을 원본 대비 92% 수준까지 회복**시킨 것이 가장
큰 성과이다. 본 과제를 시작하게 한 문제가 야간 환경이었으므로, 이 지점에서 답을 얻은 셈이다.
해당 저조도 데이터는 2.2절에서 제안한 합성본이며, 일반적인 감마 변환 합성본으로 측정하면
21.53%에 그친다. 합성 방법의 차이가 결과를 갈랐다.

### 3.2 전체 시스템 성능 — 파이프라인 순서 비교

분류(CLS)·복원(RES)·검출(DET)의 배치 순서에 따라 최종 정확도가 달라진다.
촬영한 5대 CCTV(갤러리 4대, 쿼리 1대)를 대상으로 네 조합을 비교하였다.

| | YOLOv5m<br>CLS-RES-DET | YOLOv5m<br>DET-CLS-RES | YOLOv11m<br>CLS-RES-DET | **YOLOv11m<br>DET-CLS-RES** |
|---|---:|---:|---:|---:|
| Rank-1 | 80.06% | 60.52% | 82.62% | **84.33%** |
| Rank-3 | 88.92% | 65.94% | 90.16% | **94.00%** |
| Rank-5 | 90.82% | 67.03% | 92.13% | **94.00%** |

목표였던 **Rank-3 90%를 상회하였다(94.00%).** 성능 지표는 표준 정의를 사용하였다. 쿼리 이미지
q에 대하여 갤러리 G = {g₁, …, gₙ}를 유사도로 정렬했을 때 상위 k개 안에 정답 ID가 포함되는
비율이다. 정답 ID는 검출된 사람 크롭을 팀에서 육안으로 확인하여 부여한 수기 라벨이며, 집계
또한 결과를 직접 세어가며 검토하였다.

여기서 예상하지 못한 결과를 확인하였다. **검출기 성능이 순서 선택을 역전시킨다.**
검출기가 약한 YOLOv5m에서는 먼저 복원하여 검출 실패를 줄이는 편이 유리하고(80.06%),
검출기가 강한 YOLOv11m에서는 사람 영역만 추출한 뒤 복원하는 편이 낫다(84.33%). 약한 검출기로
순서를 바꾸면 60.52%까지 하락한다. 후자는 전체 프레임이 아니라 크롭만 복원하므로 빠르고,
전자는 성능 변동이 적어 안정적이다. **최적 구성이 하나로 정해지지 않고 보유한 검출기에 따라
달라진다**는 점이 본 과제에서 얻은 가장 흥미로운 결론이다.

### 3.3 메모리 제약 대응 및 경량화

11 GB 예산은 자동으로 충족되지 않았다. 복원 모델 중 LMQFormer는 1920×1080 프레임을 입력하면
**23.5 GB를 요구하여 24 GB 카드에서도 OOM이 발생**한다. 프레임을 4등분하여 각각 복원한 뒤
재조립하는 경로를 구성해 3.78 GB로 낮추었다. MPRNet 역시 7.46 GB에서 1.91 GB로 감소한다.
반면 C2PNet과 RetinexFormer는 전체 프레임 처리가 가능하여 분할 경로를 두지 않았다.

가중치가 가장 큰 재식별 모델에는 INT8 양자화를 적용하여 **168.6 MB에서 47.4 MB(28%)로**
줄였다. 다만 한계가 있다. 저장 시에만 양자화가 적용되고 **추론 시에는 원래 precision으로
연산이 수행되어 추론 시간은 단축되지 않았다.** 연산 자체를 저정밀도로 전환하는 것이 남은 과제이다.

---

## 4. 결론 및 추후 과제

### 4.1 연구의 의의

**시스템의 필요성을 스스로 정량적으로 입증한 뒤 착수하였다.** "악천후에서 재식별이 저하될
것"을 전제로 두지 않고, 환경별로 얼마나 저하되는지 먼저 측정한 다음 복원으로 얼마나 회복되는지
제시하였다. 저조도 41% → 88%가 그 근거이다.

**존재하지 않는 데이터를 직접 구축한 것이 결과를 결정하였다.** 감마 변환 합성본으로 학습·평가
하였다면 21.53% 수준의 결론에 그쳤을 것이다. 데이터 합성 방법을 바꾼 것이 논문으로 이어졌고
성과의 근거가 되었다.

**벤치마크에서 멈추지 않았다.** 9개 지점에 삼각대를 설치하고 15명을 섭외해 촬영한 영상으로
전체 시스템을 구동하였기에, 순서에 따라 성능이 역전된다는 점과 통신이 실제 병목이라는 점을
확인할 수 있었다. Market-1501만 사용하였다면 두 가지 모두 파악하지 못하였을 것이다.

**이상적인 설계를 포기하는 판단을 경험하였다.** 단일 모델이 구조적으로 우아하지만 11 GB 제약을
충족하지 못하고 현장에 이관할 수 없다. 모듈 연결을 택하고 그 대가를 감수한 것이 본 과제에서
얻은 가장 실무적인 경험이라고 생각한다.

### 4.2 한계 및 개선 방향

**측정 조건을 기록하지 않았다.** 어떤 입력에 어떤 가중치로 측정한 수치인지 남기지 않아,
나중에 결과의 근거를 되짚기 어려웠다. 평가 절차 자체를 코드로 남기지 않은 것도 같은 문제이다.

**경로를 하드코딩하였다.** 18개 파일에 절대경로가 포함되어 있어, 실행 환경이 바뀌면 그대로
동작하지 않는다. 실제로 이 때문에 산출물 하나가 의도와 다른 입력으로 실행된 적이 있다.

**구조 2용 분류기의 학습 데이터가 부적절하였다.** 합성 크롭으로 학습한 뒤 실촬영 크롭에
적용하였는데, 야간 크롭에서 정확도가 32%까지 하락한다. 실환경에 적용하려면 재학습이 필요하다.

**양자화가 연산까지 이어지지 않았다.** 가중치 크기만 줄이고 추론 속도를 개선하지 못한 것은
목표의 절반만 달성한 것이다.

---

## 5. 실행 방법

### 5.1 환경 구성

**파이프라인 전 단계가 하나의 가상환경에서 동작한다.** 검출(YOLO)·날씨 분류(ResNet-18)·
복원 4종(Retinexformer, LMQFormer, MPRNet, C2PNet)·재식별(LUPerson/fast-reid)이 모두 동일한
Python 3.8 / torch 2.0 위에서 실행된다.

```bash
conda create -n capstone python=3.8 && conda activate capstone
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 \
    --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics==8.3.4 opencv-python==4.10.0.84 numpy==1.24.4 \
    scikit-image==0.21.0 natsort yacs termcolor faiss-gpu ptflops \
    sympy tqdm matplotlib importlib_resources
```

원 개발 환경은 Ubuntu 20.04 LTS / RTX 3090 Ti / CUDA 11.8이다.

> **ultralytics는 8.3.4로 고정해야 한다.** 8.4부터 `save_crop` 출력 경로가
> `{project}/{name}/{class}/`에서 `{project}/crops/{class}/`로 변경되어,
> `yolo_custom_test.py`의 후처리가 `FileNotFoundError`로 중단된다. 검출 결과 자체는 동일하다.

### 5.2 외부 모델 clone

외부 모델 코드는 본 저장소에 포함하지 않았다. 파이프라인 스크립트는 아래 저장소들이 `models/`
아래에 clone되어 있다고 가정한다.

```bash
mkdir -p models && cd models
git clone https://github.com/swz30/MPRNet.git                          # 비/흔들림 제거
git clone https://github.com/YuZheng9/C2PNet.git                       # 안개 제거
git clone https://github.com/StephenLinn/LMQFormer.git                 # 눈 제거
git clone https://github.com/caiyuanhao1998/Retinexformer.git          # 저조도 개선
git clone https://github.com/DengpanFu/LUPerson.git                    # ReID 사전학습
git clone https://github.com/JDAI-CV/fast-reid.git LUPerson/fast-reid  # ReID 프레임워크
git clone https://github.com/ultralytics/yolov5.git
```

clone 후 [`reid-pipeline/integration/`](reid-pipeline/integration/)의 진입점 스크립트를 각
저장소 폴더로 복사해야 파이프라인이 동작한다. 폴더 단위 배치 추론, 4분할 재조립, 날씨 분기는
외부 저장소에 없는 기능이므로 모델마다 진입점을 별도로 작성하였다. 이 중 `custom_test.py`
4종은 각 저장소의 추론 스크립트를 개조한 **파생 코드**이고 `rank_{1,2}.py` 2종만 신규 작성분이다
([저작 구분](reid-pipeline/integration/README.md#저작-구분)).

### 5.3 파이프라인 실행

두 구조를 각각 스크립트 하나로 실행한다.

```bash
bash script/det_res.sh      # 구조 2 — 검출 → 분류 → 복원 → 재식별
bash script/res_det.sh      # 구조 1 — 분류 → 복원 → 검출 → 재식별
bash script/get_reid_vec_1.sh && bash script/rank_1.sh   # 특징 추출 및 랭킹
python script/test_1.py                                   # GT 대조
```

`det_res.sh`가 날씨 코드(**5비트 `RSBHL`** — Rain/Snow/Blur/Haze/Low-light, 예: `01001`은
야간에 눈)를 확인하여 복원기를 분기 호출한다. 맑음(`00000`)이면 복원을 건너뛴다.

> **분류기 가중치는 구조별로 다르다.** 전체 프레임을 입력받는 구조 1은 stride 2
> (`resnet_18_1280_new2.pth`), 사람 크롭을 입력받는 구조 2는 stride 1
> (`resnet_18_val_98_71_test_99_06.pth`)을 사용한다. 짝을 맞추지 않으면 5개 레이어가 무작위
> 초기화된 상태로 동작하여 정확도가 90%대에서 14%로 하락한다.

### 5.4 결과 재현 스크립트

| 스크립트 | 용도 |
|---|---|
| [`repro_reid.py`](repro_reid.py) | Market-1501 Rank-k — 3.1절 표 |
| [`benchmark_inference.py`](benchmark_inference.py) | 복원 모델 추론 시간 및 VRAM |
| [`verify_pipeline.py`](verify_pipeline.py) | 합성·분류·복원 실동작 확인 |

---

## 6. 저장소 구성

### 6.1 디렉토리 구조

```
weather-reid/
├── final/                     날씨 분류기 초기 버전
├── reid-pipeline/
│   ├── dataset_yolo.py        bbox CSV → YOLO 형식 변환 (단일 클래스)
│   ├── train_yolo.py          YOLO11 보행자 검출 학습
│   ├── test_yolo.py           검출 추론
│   ├── resize.py              배치 리사이즈
│   ├── luperson.ipynb         LUPerson/fast-reid 특징 추출·랭킹 실험
│   ├── ResNet.ipynb           날씨 분류기 학습 (Colab)
│   ├── models/
│   │   ├── ResNet/               최종 날씨 분류기
│   │   │   ├── models.py         IBN(절반 IN + 절반 BN) ResNet + SE + Non-local
│   │   │   ├── data.py           날씨 분류 데이터셋
│   │   │   └── custom_test_*.py  구조 1/2 각각의 추론 스크립트
│   │   ├── yolo_custom_test.py   폴더 단위 검출 + JSON 직렬화
│   │   ├── rescale_image.py      4분할
│   │   └── integrate_image.py    4분할 결과 재통합
│   ├── integration/           외부 모델 진입점 (clone 후 복사)
│   ├── experiments/           실행 산출물 — 순서 비교 실험
│   ├── label/make_json.py     수기 라벨(.ods) + 검출 JSON 병합 → 평가 GT
│   ├── data/dataset.py        복원 모델용 Dataset (320px 패치)
│   └── script/                파이프라인 오케스트레이션 (5.3절 참조)
├── data-synthesis/            학습·평가 데이터 합성
│   ├── synthesize_rain_snow.py           비/폭우/눈 (ResDerainGAN 방식)
│   ├── depth_midas.py                    MiDaS DPT_Large depth map 추출
│   ├── fog_synthesis_fohis.ipynb         depth + FoHIS 안개 합성
│   ├── lowlight_sample_filter.ipynb      저조도 샘플 선별 (평균 강도 20~30)
│   ├── lowlight_histogram_analysis.ipynb 합성 vs 실제 저조도 히스토그램 대조
│   └── extract_frames.py                 촬영 영상 → 프레임
├── windows-app/               Qt 6 데스크톱 클라이언트 (팀원 저작)
├── repro_reid.py              Market-1501 Rank-k 재현
├── benchmark_inference.py     복원 모델 추론 시간·VRAM 측정
└── verify_pipeline.py         합성·분류·복원 실동작 검증
```

### 6.2 팀 구성과 담당 범위

4인 팀으로 수행하였으며, 본 저장소에는 **본인이 담당한 우분투 측 모델 시스템**을 담았다.

| 담당 | 내용 | 본 저장소 |
|---|---|---|
| **본인 (팀장)** | 전체 시스템 통합, 주요 모델 학습, 데이터 합성 방법 설계, 데이터 준비 및 라벨링 | `reid-pipeline/`, `data-synthesis/` |
| 팀원 | 경량 모델 학습·최적화(Colab), 데이터셋 준비 및 라벨링 주도 | 일부 전처리 스크립트 |
| 팀원 | 윈도우 클라이언트 전담 | `windows-app/` (**팀원 저작**) |

`windows-app/`은 CCTV 영상을 입력받아 프레임을 추출하고, SSH/SFTP로 우분투 서버에 전송하여
모델 시스템을 실행한 뒤, 반환된 랭킹 결과를 갤러리·쿼리·결과 세 영역의 GUI로 제공하는 Qt 6
애플리케이션이다. 수기 작성 C++ 소스는 원본에 남아 있지 않아 빌드 산출물과 Qt 자동생성 파일만
포함하였다. 예시 영상은 번호를 적은 메모지를 촬영한 더미이며 실제 CCTV 데이터가 아니다.

### 6.3 사용 데이터셋

모두 미포함이다. 각 배포처에서 받아 `data/` 아래에 배치하면 된다.

| 용도 | 데이터셋 |
|---|---|
| ReID | Market-1501 · DukeMTMC-ReID · CUHK03 |
| 비 제거 | rain_data_train/test (Heavy/Light) · raindrop_data |
| 안개 제거 | ITS_v2 (RESIDE) |
| 저조도 | LOLv1 · NTIRE 2024 |
| 실촬영 | 캡스톤 자체 촬영 CCTV 영상 — **초상권 문제로 미공개** |

<details>
<summary>과제 진행 중 비교·검토한 저장소 전체</summary>

| 분야 | 저장소 |
|---|---|
| 재식별 | [fast-reid](https://github.com/JDAI-CV/fast-reid) · [LUPerson](https://github.com/DengpanFu/LUPerson) · [LA-Transformer](https://github.com/SiddhantKapil/LA-Transformer) · [ABD-Net](https://github.com/VITA-Group/ABD-Net) · [reid-strong-baseline](https://github.com/michuanhaohao/reid-strong-baseline) · [Person_reID_baseline_pytorch](https://github.com/layumi/Person_reID_baseline_pytorch) · [Spatial-Temporal-Re-identification](https://github.com/Wanggcong/Spatial-Temporal-Re-identification) · [ISM-ReID](https://github.com/pangjian123/ISM-ReID) · [ReID.template.pytorch](https://github.com/huangzh13/ReID.template.pytorch) · [Multi-Camera-Person-Re-Identification](https://github.com/SurajDonthi/Multi-Camera-Person-Re-Identification) |
| 안개 제거 | [AECR-Net](https://github.com/GlassyWu/AECR-Net) · [C2PNet](https://github.com/YuZheng9/C2PNet) · [MixDehazeNet](https://github.com/AmeryXiong/MixDehazeNet) |
| 눈 제거 | [DesnowNet](https://github.com/linYDTHU/DesnowNet_Context-Aware_Deep_Network_for_Snow_Removal) · [LMQFormer](https://github.com/StephenLinn/LMQFormer) · [HDCWNet](https://github.com/weitingchen83/ICCV2021-Single-Image-Desnowing-HDCWNet) · [InvDSNet](https://github.com/csxhtan/InvDSNet) |
| 비/흔들림 제거 | [MPRNet](https://github.com/swz30/MPRNet) · [Restormer](https://github.com/swz30/Restormer) · [HI-Diff](https://github.com/zhengchen1999/HI-Diff) · [ChaIR](https://github.com/c-yn/ChaIR) · [FSNet](https://github.com/c-yn/FSNet) |
| 저조도 개선 | [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) · [SCI](https://github.com/vis-opt-group/SCI) · [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet) · [GSAD](https://github.com/jinnh/GSAD) · [CVPR-2020-Semi-Low-Light](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) · [LIR](https://github.com/Dongqi-Fan/LIR) |
| 도메인 적응 | [ZeroShotDayNightDA](https://github.com/Red-Fairy/ZeroShotDayNightDA) · [CIConv](https://github.com/Attila94/CIConv) |
| 통합 복원 | [maxim](https://github.com/google-research/maxim) · [maxim-pytorch](https://github.com/vztu/maxim-pytorch) · [image-restoration-sde](https://github.com/Algolzw/image-restoration-sde) · [Two-stage-Knowledge](https://github.com/fingerk28/Two-stage-Knowledge-For-Multiple-Adverse-Weather-Removal) |
| 안개 합성 | [Foggy-CycleGAN](https://github.com/ghaiszaher/Foggy-CycleGAN) · [FoggySynscapes](https://github.com/MartinHahner/FoggySynscapes) · [fog_simulation-SFSU](https://github.com/sakaridis/fog_simulation-SFSU_synthetic) |

</details>
