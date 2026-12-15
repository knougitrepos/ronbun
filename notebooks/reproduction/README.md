# SurvFace AdaFace B3 E10 · 새 FBCC 실행 및 결과 해석 안내

FaceX-Zoo의 `fine-tune/notebooks/reproduction/01_clean_v3_parent.ipynb`와 `02_survface_adaface_b3.ipynb`가 1·2번입니다. 이 레포의 [03_survface_b3_fbcc.ipynb](03_survface_b3_fbcc.ipynb)가 3번입니다. 두 레포에서 같은 `run_id`를 사용합니다.

## 연구 질문과 비교 조건

- 같은 압축 프로파일에서 품질 조건부 임계값인 FBCC(`continuous_fiqa`)와 상수 임계값(`continuous_const`)을 비교합니다. 임계값은 순위를 바꾸지 않습니다. 같은 오탐 수에서 회복한 정답 수와 독립 보정 뒤 실제 FPIR을 따로 읽습니다. Origin은 1,024차원 cosine, PQ32·PQ64는 각각 벡터당 32·64바이트의 코드에 대한 ADC 점수입니다. 코드북과 인덱스는 별도 저장 비용입니다.
- **고정 분할**: FR 학습 4,255명(176,205장), PQ 코드북 학습 `pq_development` 1,255명(52,227장, `fr_train==1` 부분집합), FBCC 적합 `calibration_fit` 744명(33,754장), 독립 안전 보정 `calibration_safety` 320명(10,929장), 공식 시험 `test_gallery` 3,000명(60,294장) · `test_registered_probe` 3,000명(60,423장) · `test_unknown_probe` 121,736장(기명 2,319명 + 익명 28,476장).
- **금지 사항**: 5,319명 대조 모델 진입 금지, 방향 제거 금지, 원본 exact fallback 금지, Origin cosine 임계값의 PQ ADC 재사용 금지, 공식 시험을 이용한 보정·모델 선택 금지.

## 실행 설정과 입력 준비

- 기본 `RUN_FRESH=False`: 고정 입력과 분할 해시를 확인하고, 새 `handoff.json`이 있을 때만 학습 측 1장 CPU 추론을 점검합니다.
- `RUN_FRESH=True`: FaceX-Zoo가 새로 내보낸 `handoff.json`의 Parent E24, `training/plan.json`(`implementation`, `study_code_sha256`, 레시피, 열화 정책), `export_code_sha256`, E10 체크포인트, `backbone.pt`, 4,255명 역할 목록을 모두 검증한 뒤 새 1,024D 임베딩과 PQ32/PQ64 코드북을 생성합니다. 24 GiB 여유 공간과 CUDA가 필요합니다.
- **독립 이미지 전수검증**: 평가를 시작하지 않고 463,341장 전체의 누락·손상·SHA-256을 점검하려면 `VERIFY_ALL_IMAGES=True` 또는 다음 명령을 사용합니다.
  ```powershell
  py -3.11 -B -m research.experiments.reproduce_survface_b3 verify-images --data-root F:/face_datasets
  ```
- **입력 번들(`INPUT_MODE`)**:
  1. `verify`(기본): `reproduction/survface_v1`의 `manifest.json`, `COMPLETED`, `population.csv`, `image_hashes.jsonl`, `quality.npy`를 검증합니다.
  2. `migrate`: `QUALITY_CACHE`의 완료 상태와 고정 해시를 검증해 이미지 원장과 CR-FIQA 품질 배열만 이관합니다(기존 임베딩·PQ 코드북·점수 미이관).
  3. `generate`: 원본 이미지와 `CR-FIQA(L).pth`, CUDA로 원장과 품질을 새로 생성합니다(RGB bicubic 112×112, batch 16, raw logit).

이미지 전수검증은 `INPUT_MODE="verify"`에서 단독으로 실행합니다. `VERIFY_ALL_IMAGES=True`와 `RUN_FRESH`, `SMOKE_REFERENCE`, 입력 이관·생성을 동시에 선택하면 실행 전에 중단합니다. `--report-out`에는 새 파일 경로를 지정합니다.

## 실행 출처와 완료 확인

03은 픽셀 준비 전에 `plan.json`에 입력·인계 파일 해시, 모델 정보, 실행 설정과 두 저장소의 Git 상태를 기록합니다. `source_snapshot/`은 실행에 사용한 ronbun 모듈, FaceX-Zoo의 검증 대상 모듈, 03 셀 소스를 로컬에 보관합니다. 01·02의 사본은 각 모델 실행 폴더에 있습니다. `git` 기록은 실제 실행 코드(`execution_file_sha256`)와 시작 시점 노트북 셀 사본(`notebook_file_sha256`)을 구분하며, 실행 종료 시 라이브 대조(`live_integrity_scope="execution_code_and_recipe_only"`)는 Python 모듈에만 적용합니다. 따라서 평가 도중 디스크의 `03` 노트북을 저장해도 완료 게시가 막히지 않으며, 반대로 Python 모듈이 바뀌면 완료 전 즉시 차단됩니다. `summary/provenance.json`에서 `training_sources`는 학습 단계별 Git 정보와 소스 사본 해시이고, `git`은 03 시작 당시의 저장소 상태입니다. 신규 Parent(`parent_mode="new"`) 인계는 완전한 Parent 출처(`start.json`, `parent.zip`, `parent_reproduction_provenance.json`)를 필수로 요구하며, 명시적으로 과거 Parent를 쓴 경우(`parent_mode="historical"`)와 구분해 검증합니다. Git에 아직 추가하지 않은 파일과 스테이징한 파일도 실행 시점의 작업 폴더 내용으로 저장합니다. 노트북 출력, 데이터셋, 가중치는 이 사본에 포함하지 않습니다. 업로드할 때는 아래 요약 다섯 파일만 선택합니다.

`experiment_summary.json`의 `status`는 프로파일 3개 × 운영점 4개의 집계 상태를 나타냅니다. `summary/validation_summary.json`은 디스크의 `fixed.csv`와 `matched_fp.csv`를 읽어 비교표 44행을 다시 구성하고 방법·분모·실패 분해·신뢰구간과 36개 임계값 모델의 식별자, PQ 코드북을 검사한 기록입니다. 36개는 세 프로파일과 네 운영점에 대한 Global-safe, Constant, FBCC입니다. 비교표 B에 표시하는 방법은 Constant와 FBCC입니다.

검증 기록까지 쓴 후 출력 루트의 `bundle_manifest.json`에 다섯 파일의 최종 SHA-256·크기·예상 토큰 합계를 적습니다. 파일별 추정 기준은 UTF-8 바이트 수를 3으로 나눈 정수입니다. `COMPLETED.json`이 이 목록까지 봉인합니다. 요약 검증이 통과했어도 캐시 정리 또는 게시가 중단되면 미완료입니다. 03은 현재 모델과 입력에 연결된 완료 결과만 표시합니다. `verify-result`는 인계 파일과 결과 계획을 대조하고 입력 번들의 `COMPLETED`, 생성 방식, `population.csv`, `image_hashes.jsonl`, `quality.npy`의 SHA-256을 확인합니다. 원본 이미지 바이트 전수검사는 별도 단계입니다. 기존 형식의 표는 보존하며 새 완료 기록을 소급해 작성하지 않습니다.

모델 로드나 평가 없이 게시 결과를 확인하는 예입니다. ronbun 루트에서 해당 실행 ID와 경로를 지정합니다.

```powershell
$run = "b3_reproduction_v1"
$handoff = "F:/models/facex/clean_ucface/$run/survface_b3_4255/handoff.json"
$results = "F:/ronbun_results/facex_workflow"
py -3.11 -B -m research.experiments.reproduce_survface_b3 verify-result --handoff $handoff --input-dir "$results/reproduction/survface_v1" --output "$results/derived/fbcc_$run"
```

## ChatGPT 분석용 요약본(`summary/`) 구성과 권장 업로드 순서

완료 시 `<RONBUN_RESULTS_ROOT>/derived/fbcc_<run_id>/summary/`에 다음 5개 파일이 생성되며, `validation_summary.json`이 원본 `fixed.csv`·`matched_fp.csv`와의 44행 정합성을 자동 검증합니다.

| 순서 | 파일 | 역할 |
|---:|---|---|
| 1 | `summary/HOW_TO_READ.md` | 본 해석 안내 (지표 정의·실패 분해·신뢰구간·한계) |
| 2 | `summary/experiment_summary.json` | 비교 조건, 작업 수, 분모, 보존 정책, 외부 파일 목록 위치 |
| 3 | `summary/comparison.csv` | 44행 확장 비교표 (Origin 12행 + PQ32 16행 + PQ64 16행) |
| 4 | `summary/validation_summary.json` | 44행 등식·목표 판정·A/B CI 분리·원본 집계 일치 자동 검증 영수증 |
| 5 | `summary/provenance.json` | 양 저장소 Git SHA/브랜치/dirty 상태, 실행 환경, Parent/B3/Input/Codec/임계값 모델 UID |

CSV의 비율과 신뢰구간은 0~1 단위이고, 노트북은 백분율로 표시합니다. 목표 충족 여부는 반올림 전 건수로 판정합니다. 하위 호환을 위해 경량 `comparison.csv`와 `HOW_TO_READ.md`는 출력 폴더 최상위에도 함께 둡니다.

## 결과표 열 정의, 실패 분해 및 불확실성 해석

- **프로토콜 구분**:
  - `A_matched_fp_diagnostic` (20행): 시험셋 미등록 질의에서 `floor(target * 121,736)` 이내의 컷오프를 선택합니다. Origin은 ROC 한 행입니다. 각 PQ에서 두 방법의 동점군을 보존하며 공통으로 가능한 최대 오탐 수를 맞춥니다.
  - `B_frozen` (24행): 744명 적합 + 320명 안전 보정으로 고정한 임계값을 공식 시험에 1회 적용한 실제 운영 성능(`continuous_const`, `continuous_fiqa`).
- **핵심 지표와 단위**:
  - `tpir_at_20 = tp / 60,423` (비율 0~1; 정답 신원이 Top-20에 포함되고 `true_identity_score >= threshold`를 모두 만족한 건수만 인정; Top-1 점수로 대체하지 않음).
  - `actual_fpir = fp / 121,736` (비율 0~1), `target_met = (fp / 121,736 <= target_fpir)` (반올림 전 float64 판정).
- **실패 분해 등식** (모든 44행에서 자동 검증):
  - `top20_count = registered - rank_fail`, `top20_rate = top20_count / registered`
  - `rank_fail = registered - top20_count` (압축·검색 순위 탈락)
  - `threshold_fail = top20_count - tp` (Top-20 통과 후 임계값 탈락)
  - `registered = tp + rank_fail + threshold_fail`
- **신뢰구간(CI) 정책 및 해석 한계**:
  - **B 프로토콜**: `tpir_ci_low`, `tpir_ci_high`, `delta_vs_const_ci_low`, `delta_vs_const_ci_high`는 등록 신원 3,000명 단위 쿼리 가중 클러스터 부트스트랩 95% 백분위 구간(500회, seed 8972)입니다. 이는 **고정된 갤러리와 보정 고정 임계값 조건부**의 등록 신원 표본 불확실성만 반영하며, 보정 임계값 추정 불확실성·갤러리 변동·다중 비교 보정은 포함하지 않습니다.
  - **A 프로토콜**: 시험셋 미등록 질의에서 in-sample로 컷오프를 결정하는 진단 표이므로 B의 신뢰구간을 절대 공유하지 않으며, `tpir_ci_method="not_computed"`와 사유(`tpir_ci_omission_reason`)를 명시합니다.
  - **FPIR 신뢰구간 한계**: 공식 `test_unknown_probe`에 익명 질의 28,476건이 포함되어 신원 단위 클러스터 부트스트랩을 산출할 수 없으므로, 신원 의존성을 무시하는 질의 단위 Wilson 구간을 공식 신뢰구간으로 제시하지 않습니다.
  - **보장 범위**: B 프로토콜의 경험적 안전 보정은 **정식 split-conformal 또는 분포 이동 하 수학적 FPIR 보장이 아닙니다**. 동일 평가 코호트를 공유하는 반복 실행을 독립 표본으로 간주하지 마세요.

## 원본 보존 정책 (`KEEP_RAW_RESULTS` vs `KEEP_PIXEL_CACHE`)

| 설정 | 보존되는 핵심 산출물 | 개별 질의 점수 (`safety_and_test_scores.csv.gz`) | 대용량 임시 픽셀 캐시 (`scratch/pixels`, ~17.4 GB) |
|---|---|---|---|
| `KEEP_RAW_RESULTS=False, KEEP_PIXEL_CACHE=False` (기본) | `summary/`, `plan.json`, `fixed.csv`, `matched_fp.csv`, `codecs/`, `COMPLETED.json` | 미생성 | 완료 검증 후 자동 정리 |
| `KEEP_RAW_RESULTS=True, KEEP_PIXEL_CACHE=False` (권장 상세 보존) | 위 항목 전부 | **보존** (약 160 MB/프로파일) | 완료 검증 후 자동 정리 |
| `KEEP_RAW_RESULTS=False, KEEP_PIXEL_CACHE=True` | 위 핵심 산출물 | 미생성 | **보존** |
| `KEEP_RAW_RESULTS=True, KEEP_PIXEL_CACHE=True` | 위 항목 전부 | **보존** | **보존** |

- 기존 `KEEP_SCORES` 변수는 `KEEP_RAW_RESULTS`의 호환 별칭으로 유지됩니다.
- `KEEP_RAW_RESULTS=False`인 요약본만으로는 대안 임계값 재계산이나 개별 질의 단위 중복 민감도 분석을 재현할 수 없으며, 해당 분석에는 `safety_and_test_scores.csv.gz`가 필요합니다.
- 중단된 실행은 `COMPLETED.json`이 생성되지 않으며, 재시도 시 새 출력 경로를 사용합니다.

## 동일 이미지 중복 민감도 분석 (보충 분석)

공식 SurvFace 분할에는 명명 신원 분리(교집합 0)와 별개로 바이트 일치(SHA-256) 중복 이미지가 존재합니다(`fr_train↔test_unknown_probe` 87건, `test_registered_probe↔test_unknown_probe` 126건, `calibration_fit/safety↔official_test` 0건). 보충 민감도 분석은 기존 공식 결과를 변경하지 않고 별도 경로에 실행할 수 있습니다.

```powershell
$derived = "F:/ronbun_results/facex_workflow/derived"
py -3.11 -B -m research.experiments.reproduce_survface_b3 duplicate-analysis --pq32-dir "$derived/stage3_fbcc_pq32_b3e10_v1" --pq64-dir "$derived/stage3_fbcc_pq64_b3e10_v1" --output "$derived/survface_b3_duplicate_sensitivity_new"
```

이 명령은 기존 PQ32 완료 기록과 PQ64 비교표 복구 기록의 연결을 확인합니다. 새 출력 경로가 필요합니다. 저장 점수의 24개 조건에서 각각 182,159건의 질의 ID·순서·신원·역할을 원장과 맞춥니다. 같은 프로파일 안에서 검색 점수와 순위도 일치해야 합니다. 공식 44행의 분모·정답·오탐·실제 FPIR·목표 충족 여부를 대조한 뒤 네 조건을 176행으로 기록합니다. B는 고정 임계값을 유지하고 A만 새 분모에서 오탐 예산을 다시 산출합니다. 제외 효과는 시험 측 미등록 질의에 한정되며 학습 중복의 인과효과나 익명 질의의 근사 중복은 판단할 수 없습니다.

03의 소량 검증과 실제 GPU 재현은 별개입니다. 전체 재실행 전에는 새 모델이 과거 성능과 일치한다고 보고하지 않습니다.
