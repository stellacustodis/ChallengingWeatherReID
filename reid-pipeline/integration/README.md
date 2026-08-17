# 외부 모델 통합 계층

파이프라인(`script/det_res.sh`, `script/res_det.sh`, `script/rank_*.sh`)이 호출하는
진입점 스크립트입니다. 외부 모델의 기본 추론 스크립트는 단일 이미지나 자체 데이터셋 규격을
전제하는데, 이 시스템은 *폴더 단위 배치 + 4분할/재조립 + 날씨 분기 라우팅*이 필요해
모델마다 진입점을 따로 두었습니다.

## 저작 구분

**`custom_test.py` 4종은 각 외부 저장소의 추론 스크립트를 개조한 파생 코드입니다.**
원본 헤더와 라이선스 고지를 그대로 두었습니다. 아래 "상류와 동일" 비율은 라인 단위 대조값입니다.

| 파일 | 파생 원본 | 상류와 동일 | 상류 라이선스 |
|---|---|---:|---|
| `C2PNet/custom_test.py` | [C2PNet](https://github.com/YuZheng9/C2PNet) `dehaze.py` | 40/74줄 (54%) | 저장소에 LICENSE 없음 |
| `MPRNet/custom_test.py` | [MPRNet](https://github.com/swz30/MPRNet) `demo.py` | 70/121줄 (57%) | ACADEMIC PUBLIC LICENSE |
| `LMQFormer/custom_test.py` | [LMQFormer](https://github.com/StephenLinn/LMQFormer) `test.py` | 142/197줄 (72%) | MIT (© 2023 Junhong Lin) |
| `Retinexformer/custom_test.py` | [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer) `Enhancement/test_from_dataset.py` | 115/179줄 (64%) | MIT (© 2023 Yuanhao Cai) |

수정한 부분은 **폴더 단위 배치 추론, 4분할 결과의 재조립 연결(`rescale_image`/`integrate_image`),
가중치·입출력 경로의 `argparse` 노출, `--task` 기반 가중치 분기**(MPRNet)입니다.

**`LUPerson/rank_{1,2}.py` 2종은 신규 작성분입니다.** upstream fast-reid의 `demo/`에는
대응 파일이 없습니다. `demo/demo.py`가 저장해 둔 query·gallery 특징 벡터(`.npy`)를 읽어
L2 정규화 후 `1 − q·gᵀ`(코사인 거리)로 정렬하고, 상위 3개를 윈도우 클라이언트가 읽는
`top3_ranked_results.txt` + `rank_{1,2,3}.jpg` 형태로 저장합니다.
`rank_1.py`는 구조 1, `rank_2.py`는 구조 2용입니다.

## 사용법

외부 저장소 코드는 이 저장소에 포함하지 않았습니다.
[상위 README의 clone 절차](../../README.md#52-외부-모델-clone)를 수행한 뒤 아래 위치로 복사하십시오.

| 파일 | 복사 위치 |
|---|---|
| `C2PNet/custom_test.py` | `models/C2PNet/` |
| `MPRNet/custom_test.py` | `models/MPRNet/` |
| `LMQFormer/custom_test.py` | `models/LMQFormer/` |
| `Retinexformer/custom_test.py` | `models/Retinexformer/Enhancement/` |
| `LUPerson/rank_{1,2}.py` | `models/LUPerson/fast-reid/demo/` |

> **경로 하드코딩** — 이 파일들에도 작성 당시의 절대 경로(`/home/<user>/...`)가 남아 있습니다.
> 가중치 경로와 `argparse` 기본값을 환경에 맞게 수정한 뒤 사용하십시오.
