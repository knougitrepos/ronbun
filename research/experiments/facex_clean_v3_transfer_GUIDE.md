# clean_v3 SurvFace 전이학습·압축·FBCC 결과 읽기

## 개발 선별과 본 평가

개발 실험은 4,255명 FR 허용 풀에서 분리한 학습 3,487명, 등록 개발 256명, 미등록 개발 512명을 사용했다. 미등록자는 128명씩 방향 추정, 임계값 적합, safety, 실제 FPIR 측정에 배정했다. 공식 보정·시험 이미지는 개발 모델 훈련·Epoch·전처리 선택에 사용하지 않았다. 등록 개발과 네 미등록 개발 집단 모두 전이학습 신원 경계 밖에 있다. Parent 사전학습 얼굴과의 신원 중복은 조사하지 않았다.

개발 선별 결과를 봉인한 뒤, 같은 Parent로 4,255명 전체에서 새 C0 4개 헤드 및 승격된 최대 2개 조건을 학습했다. 공식 보정의 미등록 direction 372명, threshold 372명, safety 320명은 해당 얼굴인식 학습에서 제외됐다. 보정 등록 갤러리·질의는 기존 1차와 동일하게 FR 학습 신원에 속한다. 공식 시험 역할·정렬된 LFW/RFW 이미지와 그룹·fold는 기존 실행에 고정된 입력을 썼다.

## 권장 읽기 순서

1. `promotion_decision.json`과 `promotion_gate.csv`에서 후보별 등록 성공·미등록 오탐과 쌍별 95% 구간, 게이트 통과 여부, 결합 대조 실행 여부, 최종 Epoch와 전처리를 확인한다. 개발 bootstrap은 등록 신원 단위이며 후보 선택에 따른 다중비교 보정을 하지 않았다.
2. `development_trajectory.csv`에서 warmup Epoch 1·3 및 이후 Epoch의 원본/자동 게이트 분포를 본다. `development_training.csv`는 매 Epoch 손실과 학습률, feature 동결을 보여 준다. `stage1_*_geometry.json`은 PFLD 정렬·폴백 건수와 원본 긴 변 구간이다. B3는 Table I 레시피와 별개의 도메인 격차 완화 개입이다.
3. `survface_origin_roc.csv`와 `origin_direction_vs_prior.csv`는 Origin 시험 ROC와 미등록 방향 통계다. 같은 FPIR 예산의 기술 비교이며 배포용 임계값은 여기서 구하지 않는다. `lineage_and_direction.json`에는 모델별 자동 게이트와 ArcFace의 초기 고정 Epoch 관측이 있다. 이전 구형 모델과 새 C0 차이는 Parent와 미세조정 레시피의 합성 효과다. 새 C0와 승격 팔 간 비교에서는 Parent를 고정했다.
4. `survface_operating.csv`에서 TPIR@20, 실제 FPIR, 등록·미등록 분모, `rank_fail`, `threshold_fail`을 확인한다. `survface_vs_prior.csv`는 같은 372명 보정 구조의 1차 비교를 연결한다. `survface_vs_original_full744.csv`는 원래 본실험의 744명 적합 결과를 별도로 연결한다. `survface_vs_new_c0.csv`는 같은 Parent와 공식 코호트의 대조다. 이 파일들의 모델 간 차이는 공통 코호트의 집계 수준 차이다.
5. `survface_iso_fp.csv` 및 `survface_fbcc_vs_const_iso_fp.csv`는 같은 오탐 건수에서 계산한 결과다. 화질을 쓴 `continuous_fiqa`와 퀄리티 입력을 상수로 둔 `continuous_const`를 비교한다. 시험 자료로 잔차를 맞춘 사후 진단이다.
6. `transfer_origin_summary.csv`와 `transfer_summary_*`는 1:1 TAR/FMR, 목표 초과 fold 수와 최대 fold FMR이다. 집계는 같은 그룹의 열 fold다. `transfer_<dataset>_<group>_<training_arm>_<head>_<profile>.csv`와 대응 Iso-FP 및 원래 본실험 비교를 필요한 조건만 추가해 읽는다. 동일 fold와 seed는 독립 반복이 아니다.
7. `codec_cost.csv`와 `gpu_cost.csv`의 payload와 코드북, CPU 적합, GPU 임베딩 배치 시간을 확인한다. DB 저장과 검색 지연은 측정 범위에 포함되지 않는다. `lineage_and_direction.json`은 화질 캐시 재사용이나 새 기하 입력에서의 화질 추론을 기록한다.

`raw_split372`와 `auto_gate_split372`에서 같은 표현이 선택되면 수치가 동일하다. 0-A는 Origin fit 경계를 고정하며 PQ ADC에서는 적용 불가다. 0-B는 변환 공간별 fit 임계값이고 Global-safe는 safety 경계를 반영한다. 단계별 목표와 실현 FPIR/FMR의 차이는 반올림 전 값으로 판단한다. 0.1은 10%다. `tp_rate`는 SurvFace에서 TPIR@20, LFW·RFW에서 TAR다. 조건부 bootstrap 구간은 학습 seed·갤러리·임계값 적합의 변동을 포함하지 않는다. 관측된 FPIR/FMR은 미래 분포 또는 그룹에 대한 수학적 보장을 뜻하지 않는다.

## 보존·완료·재현

`manifest.json`의 `pfld_by_long_side_px`는 B2를 실행한 단계마다 원본 긴 변 구간과 전체(`all`)의 정렬률 및 폴백률을 기록한다. 정렬률은 기하 유효성 기준을 충족한 비율이다. `contract.B3_lowres_degradation_aug`에 학습 전용 열화 증강의 목적과 적용 설정이 있다. 개발 단계의 별도 manifest와 안내는 각각 `development_manifest.json`, `development_HOW_TO_READ.md`로 복사했다.

`manifest.json`의 상태, 지정된 manifest SHA-256을 담은 `COMPLETED`, 모든 게시 파일의 해시를 확인한 뒤 분석한다. 실패 또는 부분 실행의 디렉터리는 완료 번들이 아니다. 바이트의 3분의 1은 대략적인 토큰 추정치이며 모델에 따라 달라진다. `KEEP_RAW_RESULTS=False`는 기존 원본과 가중치에 영향이 없고 이번 파생 평가의 개별 임베딩·점수·임시 입력을 정리한다. 경량 집계와 최종 모델 export는 남는다. 개별 판정이나 새 보정은 해당 export와 원본에서 재계산해야 한다.

학습을 재개한 경우 `manifest.json`의 `contract.development_restarts`와 `contract.full_training_restarts`에서 개발 학습과 본 학습의 기록을 구분한다. 연결된 `recovery-*.json`과 `full-recovery-*.json`에 재개 시각, 마지막으로 저장된 Epoch 및 체크포인트 SHA-256을 기록한다.
