# SurvFace B3 E10 · PQ64 실패 분해 및 AdaFace C0 E40 `raw_full744` 대조 결과 해석 안내

이 문서는 `research/experiments/survface_c0_pq64_contrast.py`가 생성하는 두 종류의 번들—① 기존 B3 E10·PQ64 저장 점수 기반 분리 표 및 1% 실패 분해 번들(`analyze-b3-pq64`), ② AdaFace C0 E40(`4,255명`) `raw_full744` 대조 실행 번들(`run-c0`)—을 읽고 해석하는 기준을 설명한다.

## 1. 연구 질문과 비교 범위

- **핵심 연구 질문**: `B3가 C0보다 좋은가?`가 아니라, **PQ64(`negative_squared_l2_adc`) 점수 공간에서 Constant 대비 FIQA 조건부 임계값(FBCC, `continuous_fiqa`)의 TPIR@20 개선이 C0 E40에서도 나타나는가?**를 점검한다.
- **주 판단점**: **`FPIR 1%` (`target_fpir = 0.01`)**. 보조 지점으로 `20%`, `10%`, `5%`를 함께 보고한다.
- **모델 내부 공정 비교**: 각 모델(B3 또는 C0) 안에서 Constant(`continuous_const`)와 FBCC(`continuous_fiqa`)는 **동일한 임베딩, 동일한 PQ64 코덱, 동일한 갤러리 템플릿(3,000명 60,294장), 동일한 시험 질의(등록 60,423장 + 미등록 121,736장)**를 공유한다.
- **코덱 적합 원칙**: C0용 PQ64(`m=64, nbits=8, seed=8972, min_points=39`)는 B3의 코드북을 재사용하지 않고, C0 임베딩의 동일한 `pq_development` 52,227장(4,255명 학습 분할 내 1,255명)으로 새로 적합한다.
- **제외 정책**: 3,487명 개발 모델과 5,319명 UCFace 비교 모델은 사용하지 않는다. 방향 제거(`no_direction_removal=True`)와 원본 exact fallback(`no_origin_fallback=True`)은 모두 비활성화한다.

## 2. 데이터 분할과 신원 분리

| 역할(`role`) | 이미지 수 | 신원 수 | 용도 |
| --- | ---: | ---: | --- |
| `fr_train == 1` 전체 | 176,205 | 4,255 | FR 모델(B3 E10 / C0 E40) 학습 분할 |
| `pq_development` (`fr_train == 1` 부분집합) | 52,227 | 1,255 | PQ64 코드북 적합 전용 |
| `calibration_fit` | 33,754 | 744 | `raw_full744` FBCC/Constant 임계값 적합 |
| `calibration_safety` | 10,929 | 320 | 경험적 안전 보정(held-out safety calibration) |
| `test_gallery` | 60,294 | 3,000 | 공식 1:N 갤러리(신원별 템플릿) |
| `test_registered_probe` | 60,423 | 3,000 | 공식 시험 등록 질의(TPIR@20 분모) |
| `test_unknown_probe` | 121,736 | 익명 | 공식 시험 미등록 질의(FPIR 분모) |

- 학습(4,255명), FBCC 적합(744명), 안전 보정(320명), 공식 시험 등록 신원(3,000명) 사이에는 신원 겹침이 없다.
- 공식 시험 데이터는 임계값·모델 적합이나 안전 보정에 사용하지 않는다.

## 3. 프로토콜 A와 프로토콜 B의 구분 (절대 혼동 금지)

### 프로토콜 A — 동일 오탐 예산 진단 (`protocol_a_matched_fp.csv`, `A_matched_fp_diagnostic`)

- 시험셋 미등록 질의(121,736장)에서 목표 FPIR(`20, 10, 5, 1%`)에 해당하는 오탐 예산 `requested_fp = floor(121,736 × target_fpir)`에 맞춰 **in-sample cutoff**를 이동시켜 두 방법의 TPIR@20을 같은 오탐 건수에서 진단 비교한다.
- PQ64의 경우 `facex_direction_calibration.matched_fp` 규칙에 따라 **residual 공간** `(score - threshold) >= residual_offset`으로 판정한다. 동점(tie) 때문에 실제 오탐 건수(`fp`)가 `requested_fp`와 다를 수 있으며, 이때 `tie_adjusted = True`와 실제 `fp`, `actual_fpir`을 함께 기록한다.
- 시험셋 미등록 질의를 cutoff 선택에 사용하므로 **독립 평가(generalization) 지표가 아닌 사후 진단(diagnostic-only)**이다. 따라서 프로토콜 B의 클러스터 부트스트랩 신뢰구간을 공유하지 않으며 `ci_method = "not_computed"`로 비워 둔다.

### 프로토콜 B — 독립 보정 후 고정 임계값 평가 (`protocol_b_frozen.csv`, `B_frozen`)

- 744명(`calibration_fit`)과 320명(`calibration_safety`)만으로 결정한 고정 임계값을 공식 시험에 그대로 적용해 **실제 FPIR(`actual_fpir = fp / 121,736`)**, **목표 충족 여부(`target_met`, 반올림 전 `fp / unknown <= target_fpir`)**, **TPIR@20(`tp / 60,423`)**을 평가한다.
- `tpir_ci_low`, `tpir_ci_high`, `delta_vs_const_ci_low`, `delta_vs_const_ci_high`는 등록 신원 3,000명을 클러스터 단위로 한 95% 부트스트랩 신뢰구간이다.
- **중요**: 320명 `calibration_safety` 보정은 **경험적 안전 보정(empirical safety calibration)**이며, 정식 split-conformal prediction이나 분포 무관(distribution-free) 수학적 FPIR 보장을 뜻하지 않는다.

## 4. 1% 실패 건수 분해 표 (`fpir_1pct_failure_decomposition.csv`) 해석 주의

모든 등록 시험 질의 `60,423`건은 다음 항등식으로 분해된다.

```text
registered (60,423)
  = tp
  + outside_top20_rank_fail       (= registered - top20_count)
  + inside_top20_threshold_fail   (= top20_count - tp)
```

- `top20_count`: 정답 신원이 Top-20 후보 안에 포함된 등록 질의 수.
- `tp`: 정답 신원이 Top-20 후보 안에 포함되고 **동시에** 정답 신원의 점수(`true_identity_score`)가 해당 질의의 임계값을 통과한 건수 (Top-1 점수 통과만으로 대체하지 않음).
- `outside_top20_rank_fail`: 정답 신원이 Top-20 후보 밖으로 밀린 건수.
- `inside_top20_threshold_fail`: 정답 신원은 Top-20 안에 있으나 정답 신원 점수가 임계값에 미달한 건수.
- **인과 주장 금지**: 이 분해는 저장된 시험 질의에 대한 **관찰 건수 회계 분해(observational accounting identity)**이다. 압축하지 않은 `origin_1024`에서도 이미 Top-20 밖이거나 저품질로 임계값에 미달하는 질의가 다수 존재하므로, 이 표만으로 압축 손실의 인과효과를 입증했다고 해석해서는 안 된다.

## 5. B3 E10 vs C0 E40 비교 해석 한계

- B3 E10(저화질 열화 증강, 10 epoch)과 C0 E40(기본 `resize_only`, 40 epoch)은 **증강과 학습 epoch가 함께 다르다**.
- 따라서 C0에서 FBCC 개선이 나타나거나 나타나지 않더라도, 이를 "저화질 증강만의 단독 효과"나 "모든 모델에 대한 보편적 일반화 보장"으로 해석하지 않는다.
- 가능한 결과 해석 구분:
  1. **C0에서도 1% A/B 모두 개선 & B 목표 충족**: PQ64에서 FBCC의 1% 개선이 B3 전용 현상이 아님을 지지하는 대조 근거(단, epoch·증강 공변량 한계 병기).
  2. **C0에서는 1% 개선 없음**: FBCC의 PQ64 개선이 모델/학습 조건(예: B3의 점수·품질 분포)에 의존할 가능성 시사.
  3. **동일 오탐(A)에서는 개선되지만 고정 임계값(B)은 목표 FPIR 초과**: 점수-품질 조건부 분리는 작동하지만 320명 안전 보정의 임계값 보정 정확도(calibration transfer)에 한계가 있음을 시사.

## 6. 주요 파일 및 권장 읽기·업로드 순서 (ChatGPT 분석용)

1. `HOW_TO_READ.md` — 본 해석 안내.
2. `analysis_summary.json` (B3 분석 번들) 또는 `summary/experiment_summary.json` (C0 실행 번들) — 조건·출처 해시·핵심 1% 요약.
3. `fpir_1pct_failure_decomposition.csv` — 주 판단점 1%의 실제 FP·TP·실패 분해 및 질의 전환(`both_tp_with_const`, `fbcc_only_tp_vs_const`, `const_only_tp_vs_fbcc`).
4. `protocol_a_matched_fp.csv` — 20·10·5·1% 동일 오탐 진단 표(12행).
5. `protocol_b_frozen.csv` — 20·10·5·1% 독립 보정 고정 임계값 표(16행).
6. `summary/validation_summary.json`, `summary/provenance.json`, `bundle_manifest.json` — 자동 검증 결과, Git/실행 환경 출처, 파일 해시 및 예상 토큰량.

## 7. 원본 결과 보존 정책 (`run-c0`)

- `--keep-raw-results` (별칭 `--keep-scores`, 기본 `False`): `True`일 때 개별 질의 점수(`safety_and_test_scores.csv.gz`)를 보존한다. `False`여도 요약본(`summary/`), 분리 표, 1% 질의 전환 통계, PQ64 코덱, 출처 기록과 `COMPLETED.json`은 남는다. 단, `False`에서는 완료 후 신규 임계값 사후 재시뮬레이션이나 개별 질의 단위 재분석이 불가능하며 재추출/재평가가 필요하다.
- `--keep-pixel-cache` (기본 `False`): `True`일 때 임시 전처리 픽셀(`scratch/pixels/`, 약 17.4 GB)을 남긴다. 기본값 `False`에서는 검증 완료 후 자동 정리된다.
- 완료 여부는 `COMPLETED.json`과 `bundle_manifest.json`의 해시 일치로 판별하며, 완료 전 중단된 디렉터리는 부분 실행으로 취급한다.
