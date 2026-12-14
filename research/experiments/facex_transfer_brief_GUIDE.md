# SurvFace 2차 실험 핵심 표

이 폴더는 완료한 실험의 집계만 다시 정리했다. `manifest.json`의 `contract.source_run`이 같은 상위 폴더의 전체 결과다. 이 id와 manifest SHA-256이 맞고 양쪽 `COMPLETED`가 유효한 경우에만 비교한다. 토큰 수는 각 파일의 바이트를 3으로 나누어 올림한 추정치다.

## 먼저 볼 표

1. `method_counts.csv`는 네 목표 오탐률별 조건 수다. `raw_split372`와 `auto_gate_split372`는 각각 헤드 4개 × 프로파일 5개다. `unique_views`는 원본과 자동 게이트가 **실제로 투영한 결과만** 센다. 세 행을 합산하면 중복이다. 각 조건은 동일한 시험 집단을 공유한다.
2. `origin_prior.csv`에서 구형과 신규의 방향 제거 전 TPIR@20, 미등록 코사인 0.95 이상 건수, 평균 방향 길이와 상위 10% 길이를 비교한다. 시험 미등록 점수로 경계를 맞춘 ROC 진단이다. 구형과 신규 C0는 Parent와 학습 레시피가 함께 다르다. A1은 C0의 Epoch 4, B3은 학습에만 저해상도 열화를 추가한 Epoch 10이다. C0 Epoch 40과 B3의 차이에는 학습 기간도 포함된다.
3. `origin_full744.csv`는 목표 10%의 방향 제거 전 Global-safe다. 신규 372명 적합 결과와 기존 본실험 744명 적합 결과를 구분했다. 같은 372명 적합 비교에는 `phase1_10.csv`와 `survface_10.csv`를 사용한다. 공통 키는 head, arm, profile, target이다. `transformed`는 실제 투영 여부이므로 신구 간 달라질 수 있다.
4. `survface_10.csv`를 먼저 보고 `survface_01.csv`, `survface_05.csv`, `survface_20.csv`로 확장한다. 등록 60,423건 중 Top-20 포함과 정답 점수 통과를 함께 만족한 건수가 tp이고 TPIR@20은 tp/registered다. 미등록 121,736건 중 최고 점수 통과가 fp이고 FPIR은 fp/non_mated다. 임계값 실패는 registered − rank_fail − tp다. 프로파일은 1,024차원 원본, PCA 256차원, PQ 128·64·32바이트다. PQ는 자체 ADC 공간에서 재보정했다.
5. `transfer_origin_fbcc_10.csv`는 1대1 정렬 LFW와 그룹별 RFW의 비압축 FBCC다. TAR은 tp/3,000, FMR은 fp/3,000이다. 목표 FMR 10%의 전체 충족 여부와 초과 fold 수, 최대 fold FMR을 구분한다. 다른 프로파일과 보정 단계는 전체 결과의 `transfer_summary_*`를 참조한다.

## FBCC 해석

- `safe`는 Global-safe, `const`는 상수 화질 입력, `fbcc`는 continuous_fiqa다. 실제 FPIR 목표 충족은 원래 정수 건수로 판정한다. `op_pp`는 고정 운영점에서 FBCC − const의 TPIR 차이(%p)다. `low_pp`, `high_pp`는 동일 등록 인물을 500회 짝지어 재표집한 운영점 차이의 조건부 95% 구간이다. 적합과 seed 변동, 다중비교는 반영하지 않았다.
- `matched_fp`는 시험 자료에서 맞춘 공통 오탐 건수다. `*_tp_iso`와 `iso_pp`는 이때의 성공 건수와 FBCC − const 차이(%p)다. Iso-FP는 운영 경계로 사용할 수 없다.
- `both_met`는 const와 FBCC 양쪽의 목표 충족 수, `op_win`은 이 중 운영 TPIR 상승 수, `iso_win`은 전체의 Iso-FP 상승 수다. `joint`는 두 상승 조건의 교집합이다. `joint_ci`는 그중 운영 구간 하한도 0을 넘은 수다. `vs_safe`와 `vs_safe_iso`는 같은 원칙으로 Global-safe와 비교한 두 상승 수다. 차이가 양수인 경우를 세므로 크기는 각 행에서 별도로 확인한다.

개발 3,487명 학습, 256명 등록, 미등록 128명씩 네 집단에서 조건을 선택한 뒤 4,255명을 학습했다. 공식 보정은 미등록 372명으로 방향, 다른 372명으로 임계값, 320명으로 안전 경계를 추정했다. 방향 적합 집단에서 전체 평균 길이 0.50 미만이고 상위 10% 길이 0.90 이상일 때만 자동 게이트가 투영한다. 공식 등록 보정 신원은 FR 학습 집단에 속한다. 관측한 FPIR을 미래 보장으로 해석하지 않는다.

재생성은 프로젝트 루트에서 `py -3.11 -B -m research.experiments.facex_transfer_brief <완료 번들 절대 경로>`로 한다. 이 집계는 학습·추론을 수행하지 않으며 개별 결과를 생성하거나 지우지 않는다. 원 실험의 보존 선택은 `source_keep_raw_results`에 있다. 개별 판정 재구성에는 해당 원본 또는 재추론이 필요하다.
