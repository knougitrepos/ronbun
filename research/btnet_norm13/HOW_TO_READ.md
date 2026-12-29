# BTNet FT PQ64 · 13단계 복원 노름과 검색 일치도 읽기

[사전 명세](../../publish/support/btnet_stage13_norm_20261229_v1/02_protocol.md) · [설정](../../configs/experiments/btnet_norm13_v1.json) · [결과 폴더](F:/ronbun_results/btnet_pq_fbcc_v1/btnet_pq_norm_diagnostic_20261229_v1) · [감사 기록](../../publish/support/btnet_stage13_norm_20261229_v1/)

## 먼저 확인할 내용

1. F 드라이브의 run_manifest.json에서 status가 completed이고 그 파일의 SHA-256이 COMPLETED와 같아야 계산·감사 완료다. COMPUTED.json만 있으면 집계 저장까지, checks/04_progress_*.json만 있으면 부분 진행이다. C의 지원 폴더는 별도 문서·검산 봉인을 가진다. HOLD.json은 중단 기록이다.
2. FT 개발 비등록 질의 496명 21,533장으로 3,000개 고정 Gd 템플릿을 비교한다. 실제 정답이 없는 질의다. 모든 일치는 **원래 검색한 이웃을 얼마나 보존하는가**를 의미한다. 운영 임계값, FPIR 목표·실측, TPIR, 수락 여부, 등록자 순위 실패나 복구가 정의되지 않는다. P는 동결 코드북 검산용이다. Gd 템플릿은 분기순 원벡터 평균 후 단위화한다.
3. E는 비압축 코사인, A는 실제 FP32 ADC를 1+S/2로 옮긴 값, H는 같은 거리의 FP64 대조, I는 노름항 제거 내적, C는 복원 방향 코사인이다. C는 과거 Resolution+Norm 보정의 약칭과 구별한다. 여기서 복원 노름은 압축된 갤러리 코드의 길이이며 질의 원벡터 노름과도 다르다. 큰 값 우선, 동률은 이전 신원 인덱스 순서다. 각 표의 group은 전체, 긴 변 ≤14, 15~28, ≥29다. 한 신원이 여러 구간에 나타날 수 있어 ids는 더하지 않는다.

## 권장 읽기 순서

|summary 안의 파일|읽는 법|
|---|---|
|paired.csv|4개 사전 대비. fixed_A_abs는 같은 ADC 후보의 절대오차 변화로 음수가 유리하다. top20_fraction은 E와의 상위 20 교집합 비율 변화로 양수가 유리하다. 비율에 100을 곱하면 %p 차이다. 496명 단위 대응 복원추출 2,000회. 95% 및 조정한 명목 98.75% 조건부 구간, 후자로 방향을 판독한다.|
|errors.csv|fixed_A, fixed_E, own은 각각 A 1위, E 1위, 각 방식 1위를 고정하고 그 후보의 E를 뺀다. max_gap은 각자의 최고점끼리 뺀 차이, regret은 E가 선택한 최고점에서 해당 방식 1위의 E 점수를 뺀 값이다. mean(max_gap)=mean(own)−mean(regret)이다. peak와 code_norm은 각각 최대점수와 선택된 후보의 복원 노름 자체다. 각 행에서 positive/negative/zero는 값의 부호다. MAE와 RMSE는 0 기준이다.|
|overlap.csv · ranks.csv|두 방법의 Top-k 교집합 크기 합계/가능한 전체 자리 수. k=1이면 같은 1위가 된 질의 비율이다. equal_set은 교집합 크기가 k인 질의 수, 경계 동점은 k와 k+1위가 같은 질의 수다. ranks는 왼쪽 방식의 승자를 상대 방식에서 찾은 순위(1부터 3,000)를 요약한다.|
|decomposition.csv · switch.csv|원래 음의 제곱거리 단위로 N=‖x‖²−‖c‖², R=2qᵀ(x−c), D=N−R. selection은 선택 기준이다. D의 양수와 −R의 양수는 방향 통계다. N2, R2 및 음의 두 배 교차항을 모두 더한다. switch는 H→I 변경과 E 승자 진입·이탈을 센다. 변경 집단에서 내적 증가와 제곱노름 차 절반의 관계를 본다.|
|all_pairs.csv|질의당 3,000개 전 후보 또는 A의 21~250위 230개. 점수 차 평균과 MAE·RMSE·양수 쌍 수는 모든 해당 쌍 기준이다. query_mean_pXX는 질의별 평균의 선형 분위수다. 후보쌍을 독립 시행으로 해석할 수 없다.|
|norms.json · norm_selection.csv · norm_fixed.csv|Gd 노름 분포, 고정 Gd 사분위 범위별 승자 점유율과 A가 선택한 후보 구간에서의 오차. 경계 동률은 아래 구간이다. 구간별 선택은 사후 조건부 통계다.|
|precision.csv · timing.csv|수치 표현에 따른 1위 인덱스 변경 수와 블록 수·초. I32_I는 원래 ADC에서 노름을 뺀 결과 대 정밀 내적이다. Origin32_E는 기존 단위화와 FP32 내적 대 정밀 코사인이다. 시간은 검산 포함 CPU 분석 시간이며 서비스 지연 측정이 아니다.|

## 재현과 보존

저장소 루트에서 `py -3.11 -B -m research.btnet_norm13.run`은 계획만 표시한다. 합성 확인은 `py -3.11 -B -m pytest tests/research/test_btnet_norm13.py -q --confcutdir=tests/research -p no:cacheprovider`로 수행한다. 승인된 새 실행에만 C의 테스트 기록과 04_freeze로 동결하고 명시한 SHA를 넘긴다. 실제 실행 명령·스레드·시각은 지원 폴더 인계에 기록한다. 실행기가 동명 경로를 거부한다. 별도 승인이 있는 재현은 기존 상태를 보존하고 새 ID와 경로 및 재봉인을 요구한다. 모델, DB, GPU, 노트북은 사용하지 않는다.

KEEP_RAW_RESULTS=false를 설정과 실행 양쪽에서 강제한다. 승인된 배열은 원본과 별도 보관 사본의 지정된 구간만 읽는다. 새 개별 ID·질의 결과·벡터·단일 후보별 자료·추출 표본은 저장하지 않는다. 계산 중단 시 부분 로그만으로 질의 단위 재개는 불가능하다. 집계 완료 뒤에는 저장된 표의 산술 검산과 결과 해석이 가능하다. 공식 평가·독립 확증·임계값 적합과 후속 단계는 이 실행의 범위에 없다. 외부 공유와 재배포를 금지한다.
