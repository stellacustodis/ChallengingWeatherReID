# 파이프라인 순서 비교 실험 — 실행 산출물

`script/res_det.sh`(복원 먼저)와 `script/det_res.sh`(검출 먼저)를 동일한 입력에 순서만 바꿔
실행하고 `script/test_{1,2}.py`로 평가한 결과이다. 상위 README의
[3.2절 전체 시스템 성능](../../../README.md#32-전체-시스템-성능--파이프라인-순서-비교)이 다루는 실험이다.

| 폴더 | 대응 구조 | 실행 스크립트 |
|---|---|---|
| `CLS-RES-DET/` | 구조 1 — 분류 → 복원 → 검출 → 재식별 | `script/res_det.sh` |
| `DET-CLS-RES/` | 구조 2 — 검출 → 분류 → 복원 → 재식별 | `script/det_res.sh` |

## 두 구조의 차이

스크립트 이름의 `_1`/`_2`는 구조 번호가 아니라 **ReID 특징을 어디서 추출하는지**를 가리킨다.

| 구조 | ReID 입력 | 특징 추출 · 랭킹 · 평가 |
|---|---|---|
| 구조 1 · CLS-RES-DET | `detect_data/` — 복원된 프레임에서 잘라낸 크롭 | `get_reid_vec_2.sh` · `rank_2.py` · `test_2.py` |
| 구조 2 · DET-CLS-RES | `result_data/*/restore_image/` — 복원된 크롭 | `get_reid_vec_1.sh` · `rank_1.py` · `test_1.py` |

구조 1은 복원된 프레임에서 검출하므로 박스 좌표가 원본과 달라진다. 이 때문에 `test_2.py`는
GT를 `label/night_enhanced/`에서 읽는다.

## 파일

| 파일 | 내용 |
|---|---|
| `query_closest_matches.json` | 쿼리 CCTV에서 검출된 인물별 최근접 GT 클래스와 거리 |
| `gallery_closest_labels.json` | 갤러리 CCTV 4대 각각의 rank 1–3 후보와 코사인 거리 |
| `match_results.json` | 후보와 GT 라벨의 대조 결과 (`MATCH` / `MISMATCH`) |

정답 ID는 검출된 사람 크롭을 육안으로 확인해 부여한 수기 라벨(인물 a–o 15명 및
그림자·자전거 등 비인물)이며, `label/make_json.py`가 라벨 스프레드시트와 검출 JSON을
병합해 생성한다. 평가 시에는 검출 박스 중심에서 가장 가까운 GT 박스의 클래스를 가져온다.

> 원 산출물에는 쿼리·랭킹 결과의 **인물 크롭 이미지**가 포함되어 있었으나 초상권 문제로
> 제외하고, 좌표·거리·라벨만 담긴 JSON만 담았다.
