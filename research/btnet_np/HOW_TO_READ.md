# 개발 신원 분리 오탐 예산 실험 읽는 법

**범위** · 기존 BTNet을 고정한다. FT와 Parent의 A1b Origin은 코사인, 갤러리만 압축한 PQ32·64·128은 음의 제곱 L2 ADC를 각각 사용한다. Gd 3,000명은 공통으로 고정한다. 7·14 분기를 묶고 28, 112를 각각 별도 구간으로 둔다. 임계값은 검색이 끝난 뒤에 적용하며 순위를 바꾸지 않는다. 기존에 관측된 개발 자료의 추가 탐색이다. FT 노출 가능성과 기관 판단 미확인을 유지하며 독립 모집단 성능·FPIR 보장을 주장하지 않는다.

## 권장 순서

1. primary.zip의 overview.json, partition.csv, pq64_1pct.csv와 A_redraw.csv를 읽는다. 전체 표는 summary_bundle.zip에 있다. archive 및 예상 텍스트 토큰 수는 run_manifest.json의 bundles에 있고 추정 기준은 UTF-8 바이트 수를 3으로 나눈 값이다. 전체 압축본은 필요한 CSV만 선택해 사용한다.
2. B_conditions.csv는 동결 후 검증이다. 각 방법에 대해 empirical은 safety에서 경험적 FP 예산, iid95는 이미지 독립 가정 이항 경계, cluster95는 동일인 프레임을 묶어 2,000회 재표집한 95% 경계까지 포함한 가장 보수적인 규칙이다. 세 방법 모두 경계를 낮추지 않는다. 실제 목표 충족은 fp × 100 ≤ target × n_u로 판정한다. fpir_pct, tpir_pct, CI는 %, 차이는 %p다. B_guard_cost는 cluster95에서 empirical을 뺀 값이다.
3. A_conditions.csv는 검증 미등록 표본을 이용해 각 모델·목표 내 모든 방법과 프로파일의 FP 수를 맞춘 진단이다. 경계를 B에 재사용하지 않는다. TP 조건은 정답 순위 ≤20과 정답 잔차 ≥ offset이다. tp + rank_fail + threshold_fail = n_k이며 FP는 최대 잔차가 경계를 통과한 미등록 질의 수다. 동점은 분할하지 않는다.
4. Global-safe는 전역 경험적 경계, Constant는 평활 상수 분위수, FBCC는 FIQA 단독, C는 해상도와 노름, D는 C에 FIQA를 추가한다. Equal-U는 구간별 동일 목표율이다. NP는 Global-safe 기준, NP-FBCC·NP-C·NP-D는 해당 기준의 잔차에 대한 구간별 경험적 예산 재배분이다. full은 전량 적용, 나머지는 내부 4분할로 축소한 값이다. allocation.csv의 full_fp는 내부 훈련 시의 전량 배분이며 선택 규칙의 검증 FP와 다르다. cv.csv는 폴드별 선택 이력이다.
5. contrasts의 delta는 method에서 reference를 뺀 값이다. gained와 lost는 같은 질의의 쌍체 변화다. interactions는 PQ의 효과 차이에서 Origin의 효과 차이를 뺀 값이다. B의 both_met 및 all_met가 거짓이면 서로 같은 목표를 달성했다고 해석할 수 없다. groups의 group 0·1·2는 최대 변 기준 14 이하·15~28·29 이상이다. macro는 신원 균등, low2·high2는 해당 그룹 두 배 가중이다. mix_shift_pp와 within_shift_pp의 합은 검증 FPIR에서 safety FPIR을 뺀 값이다.
6. 일반 CI는 고정된 학습 규칙과 관측 경계에 조건부인 신원 단위 2,000회 쌍체 재표집 95% 백분위 구간이다. A_redraw는 PQ64 1%의 네 기본식과 네 NP 방법에 한해 등록·미등록을 각각 신원 단위 재표집하고 매회 공통 오탐 경계를 재계산한다. 갤러리, 학습, 규칙 선택은 고정이다. positive_share는 p값이 아니다.

## 재현과 보존

프로젝트 루트에서 다음 명령은 기본적으로 계획만 출력한다. 실제 실행은 승인 범위 내에서 마지막 인수를 순차적으로 preflight, inner, selection, safety, freeze, validation, fixed, matched, audit, publish로 교체한다. 완료 경로에서는 다시 실행하지 않는다.

```powershell
py -3.11 -B -X utf8 -u -c "import os,runpy,sys;os.environ.update(CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1');sys.argv=sys.argv[1:];runpy.run_module(sys.argv[0],run_name='__main__')" research.btnet_np.run plan
```

설정은 configs/experiments/btnet_np_dev_v1.json이다. 기본 KEEP_RAW_RESULTS는 true다. 새 실험은 모든 단계에 같은 --run-id btnet_np_dev_새이름 과 필요시 --output-root 외부경로 및 --no-keep-raw-results를 지정한다. 저장 경로는 두 저장소 밖이다. private의 원장 번호, 질의 점수·순위·특징, 잔차, 판정 비트, 재표집 원본은 외부 공유·Git 반영을 금한다. np.packbits의 기본 비트 순서를 쓰고 방법 순서는 checks/parameters.json의 methods다. 보존 해제는 새 실행의 감사와 요약 검증 후에만 이 파일들을 정리한다. 함수와 집계는 남지만 질의 단위 재분석에는 새 계산이 필요하다. 선택과 동결 함수는 rules에 있다. checks의 단계별 영수증을 확인하고 최종 status completed와 COMPLETED가 manifest 해시와 일치할 때만 전체 완료다. 중단된 결과를 덮어쓰지 않는다.
