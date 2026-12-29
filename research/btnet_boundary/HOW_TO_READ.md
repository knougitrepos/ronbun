# BTNet 개발 질의 분기 교차 진단을 읽는 법

## 먼저 확인할 것

같은 개발 이미지의 입력과 가중치를 reso14에서 reso28로 함께 바꾸면 어떤 수락과 오탐이 달라지는지 측정한다. 1단계의 검증 신원 중 원본의 긴 변이 14px 또는 15px인 Kd 2,156장과 미등록 fit 1,140장을 양쪽 경로에 모두 넣는다. 원래 경로는 14px에서 reso14, 15px에서 reso28이다. 학습용 P·등록 Gd·safety의 얼굴은 재추론하지 않는다. 공식 시험은 제외한다.

1. 루트의 run_manifest.json에서 status가 completed인지, COMPLETED의 내용이 그 JSON의 SHA-256인지 확인한다. 하나라도 없으면 부분 실행이다. checks 폴더에서 시작·PASS·HOLD 영수증과 연결된 지문을 확인한다. WSL과 호스트의 시계 차이는 Windows KST와 단조 경과 초로 처리한다.
2. summary/overview.json, population.csv, primary.csv, primary_effects.csv 순으로 본다. 인원과 장수의 분모가 다르다. primary는 PQ64, 목표 1%, Global-safe, cluster95, fixed_item의 네 가지 쌍이다. 분기별 열 이름의 14·28은 강제 분기다. px는 물리 크기다. 변화는 28에서 14를 뺀 값이다.
3. ranks.csv에서 정답 순위와 진입·이탈을 확인한다. geometry.csv는 두 원벡터의 방향 유사도와 길이, scores.csv는 등록 정답 점수 또는 미등록 최대 점수다. retrieval.csv와 native_embeddings.csv는 기존 결과 대조다. execution.csv는 격리 실행별 비용이다.

## 지표와 비교

Gd 3,000명을 원벡터 평균 후 L2 정규화한다. 질의도 L2 정규화한다. Origin 코사인과 갤러리 전용 PQ32·64·128의 음의 제곱 L2 ADC는 각자 원래 점수 공간에서 판단한다. PQ 숫자는 템플릿당 코드 바이트다. 코드북·색인 등 전체 저장 비용은 포함하지 않는다. 점수가 같으면 기존 갤러리 순서를 따른다.

- fixed.csv의 B는 Kd·fit 내부에서 정하고 별도 safety로 보정했던 1단계 규칙을 그대로 쓴다. 조건당 두 분기를 한 행에 담는다. fixed_item은 원래 노름을 고정하고 update_norm은 강제 분기에서 나온 노름을 대입한다. 해상도·FIQA·신원·갤러리·규칙은 같은 값이다. norm_policy.csv는 원래 경로의 반대편에서 발생한 두 정책의 차이를 집계한다. Global-safe 등 노름을 쓰지 않는 방법에서는 중복된 정책 행을 별도의 증거로 세지 않는다.
- nk는 등록 분모, nu는 미등록 분모다. tp는 정답 순위가 20 이내이고 정답 잔차가 경계 이상인 수다. 순위 실패와 임계값 실패가 나머지를 나눈다. fp는 미등록 최대 잔차가 경계 이상인 수다. tpir_pct와 fpir_pct는 백분율이다. delta의 pp는 %p다. added와 removed는 같은 이미지의 전환 수다. 목표 target은 %이며 met는 fp가 floor(nu × target / 100) 이하인지 판정한다. 목표는 원래 보정 전체에 적용했다. 부분집단마다 지킨다는 보장이 없다. id_pct는 해당 크기의 신원을 균등하게 센 평균이다. fp_top5는 상위 다섯 신원이 낸 오탐 건수다.
- matched.csv의 A는 같은 크기·방법 안에서 두 분기가 동점을 깨지 않고 동시에 달성할 수 있는 최대 예산 이하의 FP 수를 맞춘 진단이다. 경계는 각 분기의 같은 검증 표본에서 다시 읽으므로 운영에 쓸 수 없다. unused는 남은 건수다. primary_matched.csv 및 matched_redraw.csv는 주 비교에서 신원 재표집마다 두 경계를 다시 정한 결과다. under_five_pct는 예산의 5% 이상을 쓰지 못한 반복의 수다. natural_A·B는 이전 전체 검증 경계의 재현 검사다.
- decomposition.csv에서 TPIR·FPIR는 1%, cluster95다. 순위·점수·노름은 임계값에 독립적이다. m14_28은 14px 이미지의 강제 28 평균이다. route_at14와 route_at15는 동일 이미지의 분기 차이, size_at14와 size_at28은 분기를 고정한 15px−14px 차이다. route와 size는 각각 앞의 두 차이를 동등하게 평균한다. 자연 경계의 차이 natural = m15_28 − m14_14 = route + size다. interaction은 route_at15 − route_at14다. 각 비율의 차이는 %p다. 점수와 노름은 해당 단위다. 순위는 작을수록 좋다.
- images는 전체 이미지를 합산한다. common_ids는 두 크기 모두 있는 신원 안에서 각 크기를 평균하고 사람마다 같은 가중치를 준다. lo·hi는 신원 군집 2,000회 백분위 95% 구간이다. A 재표집은 크기별로 등록과 미등록을 독립적으로 추출한다. 갤러리와 규칙을 고정한 탐색적 결과다. 같은 신원들의 반복, 희소 오탐과 0건, 다중 비교에 주의한다. 촬영 조건, 카메라 및 FR 노출의 인과효과를 추정하지 않는다. FT는 학습 노출 조건이고 Parent 중복은 미확인이다.

## 보관과 재현

연구자 승인 범위의 로컬 비영리 연구에서 사용한다. 기관 IRB 판단과 Duke·MS1M 계보 및 투고처 적합성은 미확인이다. 원본, 가중치, 원벡터, 개별 응답을 외부로 내보내지 않는다. summary의 brief.zip은 집계 요약, 가족·프로파일별 ZIP은 상세 집계, aggregates.zip은 전체 집계다. packages.json에 크기·토큰 추정 방식·해시가 있다. 서로 포함 관계인 파일을 합산하지 않는다. 자동 업로드하지 않는다.

재현 시 별도 승인 범위와 새 run ID를 쓰고 Windows의 C:\ronbun에서 실행한다. 기본은 계획 출력이며 기존 실행은 덮어쓸 수 없다. 새 실행에는 Python 3.11, 사전 검증된 WSL Ubuntu 실행 환경과 동일 GPU·원장·설정·이전 실행이 필요하다.

```powershell
py -3.11 -B -m research.btnet_boundary.run plan
py -3.11 -B -X utf8 -u -m research.btnet_boundary.run prepare --through publish --run-id btnet_boundary_dev_REPRO_01 --keep-raw-results --approved-development-only
```

prepare, FT14, FT28, Parent14, Parent28, retrieve, fixed, matched, audit, publish 순으로 각각 명시할 수 있다. 성공한 단계 직후에는 다음 단계와 같은 run ID·보존 설정으로 이어간다. 중단된 단계의 미완료 파일, HOLD, 코드나 지문 변경이 있으면 해당 실행을 보존하고 원인을 검토한다. 기존 영수증이나 티켓은 재사용하지 않는다.

KEEP_RAW_RESULTS 기본값은 true다. F:\ronbun_results\btnet_pq_fbcc_v1 아래 전용 실행의 private에 선택 인덱스, 원벡터, 질의별 정답·최대 점수와 순위, 잔차, 판정, 재표집 수를 남긴다. 전체 3,000열 점수 행렬이나 이미지 복제본은 저장하지 않는다. --no-keep-raw-results는 새 실행의 요약 생성·검산 후 등록된 개별 배열만 제거한다. 이때 집계·출처·검산 영수증은 남지만 개별 재분석에는 재실행이 필요하다. 원본 데이터·다른 실행에는 적용하지 않는다. 결과 경로는 Git 작업 트리 밖이다.
