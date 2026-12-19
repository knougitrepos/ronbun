# SurvFace B3 E10 비압축 Origin vs PQ64 동일 오탐 FBCC 이득 대조 해석 안내

이 문서는 `research/experiments/survface_origin_pq64_gain.py`가 생성한 파생 분석 번들(`survface_b3_origin_vs_pq64_fbcc_gain_20261219_v1`)의 해석 기준과 한계를 설명한다.

## 1. 연구 질문과 기존 산출물과의 차이

- **핵심 질문**: 같은 모델(`B3 E10`, `4,255명`, `raw_full744`)에서 **FBCC(`continuous_fiqa`)의 Constant(`continuous_const`) 대비 TPIR@20 이득이 비압축 Origin(`origin_1024`)보다 PQ64(`pq_1024_m64_b8`)에서 더 큰가?**
- **주 판단점**: **`FPIR 1%` (`target_fpir = 0.01`)**. 보조 지점으로 `20%`, `10%`, `5%`를 함께 보고한다.
- **기존 산출물로 답할 수 없었던 이유**:
  - `stage3_fbcc_pq64_b3e10_v1/matched_fp.csv`는 `origin_1024`에 대해 `origin_cosine_roc` 1줄만 기록했고 `Origin FBCC`의 동일 오탐 결과를 계산하지 않았다.
  - `fixed.csv`(프로토콜 B, 독립 보정 고정 임계값)는 조건마다 실제 FPIR이 달라(`1%`: Origin `0.9997%` vs `1.0367%`, PQ64 `0.8592%` vs `0.9529%`) 동일 오탐 이득 비교로 쓸 수 없다.
  - 과거 `clean_v3_transfer_study_v1`의 `survface_fbcc_vs_const_iso_fp.csv`는 방향 추정 분리를 위해 적합 신원의 절반만 사용한 `raw_split372`(372명 적합) 결과이므로 본실험의 `raw_full744`(744명 적합)와 계약이 다르다.

## 2. 4조건 공통 동일 오탐 비교 규칙 (비분할 동점 교집합)

- **비교 대상 4조건**: `Origin Constant`, `Origin FBCC`, `PQ64 Constant`, `PQ64 FBCC`.
- **시험 데이터 재적합 금지**: 네 조건 모두 744명 적합 + 320명 안전 보정(`raw_full744`)에서 이미 고정된 임계값 함수 $\tau_c(q_i)$를 그대로 사용한다. 시험 데이터로 품질 곡선이나 고정 임계값을 다시 적합하지 않는다.
- **잔차 오프셋 통제**: 각 조건 $c$의 미등록 질의(`121,736`건) 잔차 $u_{c,i} = s_{c,i} - \tau_c(q_i)$에서 동점군을 자르지 않고 달성 가능한 오탐 건수 집합을 구한 뒤, **네 조건의 교집합** 중 요청 예산 `floor(121,736 × target_fpir)` 이하의 최댓값 `common_matched_fp`를 선택한다.
- **성공 판정**: 각 프로파일의 자체 `top_k_correct`와 정답 신원 점수 잔차 `true_identity_score - threshold >= residual_offset`를 모두 만족할 때만 TP로 집계한다(`Origin Constant`는 기존 `origin_cosine_roc`와 정확히 일치).

## 3. 개선폭, 개선폭 차이 및 절대 성능 회복 구분

- `origin_gain_tp` / `origin_gain_pp`: `Origin FBCC − Origin Constant` (건수 및 `%p`).
- `pq64_gain_tp` / `pq64_gain_pp`: `PQ64 FBCC − PQ64 Constant` (건수 및 `%p`).
- `pq64_minus_origin_gain_tp` / `pq64_minus_origin_gain_pp`: `(PQ64 FBCC − PQ64 Constant) − (Origin FBCC − Origin Constant)`.
  - 이 값이 0 이하(음수)이면 가법적 건수/`%p` 기준으로 PQ64에서의 FBCC 이득이 비압축 Origin보다 더 크지 않음을 뜻한다.
- **절대 성능 회복과의 구분**: `pq64_fbcc_minus_origin_const_tp` (`PQ64 FBCC − Origin Constant`)와 `pq64_fbcc_minus_origin_fbcc_tp` (`PQ64 FBCC − Origin FBCC`)를 별도로 보고한다. PQ64 내부에서 FBCC가 Constant 대비 크게 개선되더라도, 비압축 Origin 수준의 절대 TPIR@20을 회복했다는 주장으로 혼동하지 않는다.

## 4. 불확실성(신뢰구간)과 프로토콜 B 분리 표의 해석 한계

- **조건부 짝지은 클러스터 부트스트랩 95% CI**: 동일 등록 신원 `3,000`명을 클러스터 단위로 `2,000`회 공동 리샘플링(`seed=8972`)해 산출했다. 이 구간은 **고정된 시험 오탐 예산(`common_matched_fp`)·고정된 적합 모델·고정된 갤러리에 조건부인 등록 질의 표본 변동**만 반영하는 사후 진단 구간이며, 미등록 cutoff 추정 변동이나 보정 분할 재추출 변동을 포함하지 않는다.
- **프로토콜 B 분리 표 (`protocol_b_frozen_separate.csv`)**: 744명 적합 + 320명 경험적 안전 보정(정식 split-conformal 보장이 아님) 후 고정 임계값의 실제 FPIR과 목표 충족 여부를 별도로 보여준다. 실제 FPIR이 조건마다 다르므로 이 표의 정답 증가를 동일 오탐에서의 증거로 해석하지 않는다.
- **C0 E40 보존 자료 감사 (`c0_preservation_audit.json`)**: `stage3_fbcc_pq64_c0e40_v1`은 `keep_raw_results=false`로 개별 시험 점수가 저장되지 않았으므로 집계표로 4조건 동일 오탐을 추정하지 않고, 부족 항목과 재실행 필요성 판단만 기록한다.

## 5. 권장 읽기·업로드 순서 (ChatGPT 분석용)

1. `HOW_TO_READ.md`
2. `analysis_summary.json`
3. `matched_fp_gain_comparison.csv` (4행 핵심 요약: 20·10·5·1% 개선폭 및 `PQ64 − Origin` 차이)
4. `matched_fp_four_way_conditions.csv` (16행: 4지점 × 4조건 상세)
5. `protocol_b_frozen_separate.csv` (16행: 고정 임계값 실제 FPIR 및 목표 충족)
6. `c0_preservation_audit.json`
7. `bundle_manifest.json`
