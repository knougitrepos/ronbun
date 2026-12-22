# clean_v3 통합 압축 성능표 읽기

PDF·HTML 1쪽과 3쪽의 동일 오탐 표에서 **압축**은 PQ − Origin, **보정**은 같은 행의 FBCC − Constant다. 아랫줄은 모두 직전 단계 대비 변화량(%p)이며 주황색 −는 하락, 초록색 +는 상승이다. 보정이 양수여도 최종 성능은 원본보다 낮을 수 있다. 3쪽의 Origin 행에는 보정 변화만 표시한다. 2쪽과 3쪽의 고정 임계값 표에서 별표와 함께 칠한 주황색 배경은 목표 FPIR 초과를 뜻한다.

CSV의 `loss_pp`는 손실 크기를 나타내는 기존 정의(Origin − PQ)를 유지한다. PDF와 HTML의 **압축** 값은 `−loss_pp`이고 **보정** 값은 `fbcc_delta_pp`다. 원본 대비 최종 변화는 `fbcc_delta_pp − loss_pp`다. 반올림 전 수치로 계산한다.

1. 완료 폴더에서 `COMPLETED` 내용이 `manifest.json`의 SHA-256이고 status가 completed인지 확인한다. `progress.json`과 `events.jsonl`은 실행 기록이며 부분 결과의 근거다. `FAILED.json`이 생기면 실패 단계와 오류를 먼저 본다.
2. `summary/table_I.html` 또는 PDF의 1쪽과 `table_I.csv`를 본다. 논문은 Ahn 등 [IEEE TIFS 2024 Table I](https://doi.org/10.1109/TIFS.2024.3426973) p. 7182의 VGGFace2 · MobileFaceNet 일반 분류기 미세조정 5회 평균이다. 본문 ArcFace SurvFace 5%·1%는 19.90·13.16이다. 부록 기반의 기존 비교 상수 18.84·12.21은 사용하지 않았다. 로컬은 clean_v3 E24 · seed 8972 단일 실행이며 학습·분할의 완전한 논문 재현을 주장하지 않는다.
3. TinyFace·SCFace는 E40에서 폐쇄형 Rank-1을 측정한다. TinyFace는 PFLD 5점과 4,443장 갤러리, 3,728장 질의, 방해 이미지 153,428장 제외(wo)·포함(with)을 평가한다. SCFace는 양안 정렬, 갤러리 80장, 거리별 400장이다. avg는 전체 1,200장의 비율이다. 저장한 affine과 원본 바이트 해시를 대조하고 BGR 112×112를 (x−127.5)/128로 변환한다. CUDA FP32 추론 후 L2 정규화한다. 질의별 정답 최고점이 다른 신원의 최고점보다 커야 성공한다. 별도 threshold, FPIR, FBCC는 해당 없다.
4. 모델별 PQ는 고정한 pq_development 역할만 적합한다. TinyFace 2,570명 7,804장(서로 다른 파일 해시 7,654개)·7비트, SCFace 50명 800장·4비트다. 중복 행을 포함한 기존 분할을 유지한다. 알려진 개발·시험 신원과 이미지 바이트의 교집합을 차단한다. 익명 방해 인물과 Parent 학습 집단의 실제 신원 중복 여부는 확정할 수 없다. M=32/64/128, seed 8972, 중심당 최소 39행이다. 질의는 1,024차원 원본이고 갤러리만 압축한다. 압축 갤러리에서 Faiss ADC의 음의 제곱 L2로 순위를 매긴다. 원본 검색 재시도는 없다.
5. `closed_rank1.csv`의 tp/n은 정답 수/질의 수, gained와 lost는 같은 질의의 오답→정답, 정답→오답 수다. top_two_tied는 PQ 상위 두 이미지가 동점인 건수이며 두 이미지가 같은 신원일 수 있다. rank1은 비율, loss_pp는 100×(Origin TP−PQ TP)/n이다. 95% 구간은 질의 신원 단위 1,000회 paired bootstrap이며 갤러리·모델·코드북을 고정한다. 다른 seed나 학습 집단의 불확실성을 포함하지 않는다.
6. SurvFace는 B3 E10 4,255명 모델의 기존 집계만 사용한다. 등록 질의 60,423건, 미등록 121,736건, 갤러리 60,294장에서 신원별 정규화 평균 템플릿 3,000개를 만든 조건이다. TP는 정답이 Top-20에 포함되고 그 점수가 임계값을 통과한 건수다. FP는 미등록 질의 최고점이 임계값을 통과한 건수다. FPIR=FP/121,736, TPIR@20=TP/60,423이다. 재추론·재점수화·재보정은 하지 않는다.
7. `survface_iso_372.csv`는 방향 제거 없는 raw_split372에서 시험 잔차 오프셋으로 오탐 수를 맞춘 사후 진단이다. 프로파일별 Constant는 품질을 상수로 둔 대조이며 Origin Constant는 비압축 ROC와 정수 일치한다. fbcc_delta_pp는 100×(FBCC TP−Constant TP)/60,423이다. 손실은 양수면 악화, 보정 변화는 양수면 개선이다. `table_I.csv`만 성능을 퍼센트로 표시한다. 다른 CSV에서 비율은 0~1, *_pct와 target_pct는 %, *_pp는 %p이다. 논문 행의 빈칸은 미제공이다.
8. `survface_fixed_372.csv`는 점수 공간별 보정 함수를 고정한 시험이다. continuous_const와 continuous_fiqa(FBCC)의 threshold_min/max는 질의별 임계값 범위다. target_met은 반올림 전 실제 FPIR이 목표 이하인지 나타낸다. rank_fail은 Top-20 밖, threshold_fail은 안에 들어갔으나 임계값을 통과하지 못한 건수다. tp_ci와 delta_vs_const는 기존 조건부 구간(비율)이다. 고정 임계값의 두 방법은 실제 FPIR이 다를 수 있다. 경험적 안전 보정은 수학적 보장이 아니다.
9. 372명 적합(18,870건)은 별도 372명을 방향 추정에 배정한 분할이다. 744명 적합(33,754건)은 AdaFace만, 별도 *744.csv 두 표로 본다. 안전 보정은 각각 320명(10,929건)이다. 744명 PQ32는 stage3 완료본, Origin·PQ64는 비교 보고 단계 오류가 복구된 v2 완료본과 고정 임계값 원자료를 대조했다. 744명 PQ128은 미측정이다. 5,319명 모델은 기존 보정 신원을 학습에 포함하므로 `survface_5319_origin.csv`의 AdaFace E10·E40 비압축 ROC로만 비교한다. 같은 시험 집단을 독립 반복으로 합치지 않는다.
10. `storage.csv`의 total_bytes는 갤러리 payload_bytes + float32 코드북 파라미터, serialized_bytes는 payload_bytes + 저장 코덱 파일이다. 코드를 벡터당 ceil(M×bits/8) 바이트, 코드북을 4×1,024×2^bits 바이트로 계산한다. SurvFace는 8비트다. 쿼리·ID·DB 페이지·인덱스·새 추론 캐시·보정 파라미터·원본 fallback 비용은 포함하지 않는다. DB 용량과 지연을 실측한 값이 아니다.

## 실행과 보존

프로젝트 루트에서 `py -3.11 -m research.experiments.facex_table1_pq check --run-id clean_v3_table1_pq_20261222_v1`로 확인한다. 실행 동사는 run(신규), resume(동일 계획), verify(완료본 재검증)다. 출력은 F:/ronbun_results/facex_workflow/derived/ 아래 지정 run ID로 제한한다. 완료본과 잠금을 덮어쓰지 않는다. 재개 시 이전 계획·코드·입력·체크포인트·완료 단위 해시를 대조한다. 비정상 종료로 잠금이 남으면 PID와 호스트로 실행 종료를 확인한 뒤 해당 잠금만 별도 보관한다. 부분 단위는 완료로 간주하지 않는다. Origin 정답 수가 다르면 원인을 확인하기 전 PQ를 실행하지 않는다.

KEEP_RAW_RESULTS 기본값은 True다. --keep-raw-results는 units/ 아래 모델별 임베딩·원본 정답 마스크·질의별 결과·갤러리 코드와 재개용 코덱을 보존한다. --no-keep-raw-results는 상세 결과를 디스크에 생성하지 않고 벡터와 정답 마스크는 메모리에서만 사용한다. 재개 시 필요한 Origin을 다시 추론하며 새 질의 분석에는 재계산이 필요하다. 두 모드 모두 코드북·출처·집계·안내를 남긴다. 입력 원본이나 과거 캐시를 지우지 않는다. CLI 전용이라 노트북 재시작은 필요 없다.

ChatGPT에는 chatgpt_index.json 순서로 안내와 통합 CSV를 먼저 올리고 필요한 분할별 CSV를 추가한다. 색인은 텍스트 파일의 UTF-8 바이트/3 올림으로 토큰 수를 추정한다. provenance.json은 원본 경로와 해시, summary.json은 전체 집계다. 집계만으로 다른 분할의 재적합이나 개별 질의 판정 복원은 불가능하다.
