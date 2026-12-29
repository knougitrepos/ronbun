# BTNet × QMUL-SurvFace G3 공식 Origin 성능 재현 실행·해석 안내

- **상태**: **준비 및 합성 검증 완료 (`real_faces=0`, `G3_official_executed=False`, 승인 대기)**
- **대상 패키지**: [research/btnet_g3](file:///C:/ronbun/research/btnet_g3/)
- **연계 기준선**: G2 메타데이터 완료 실행 `btnet_sf_shared_S_20261225T045329_a9e2543ece8c` (`a43ade41...`), G2 2단계 GPU 전달 영수증 `07_stage2_final.json` (`ebc912fd...`)

## 1. 연구 질문과 비교 조건

- **목표**: 저자 공개 BTNet SurvFace FT (`max+ceil`) 체크포인트가 공식 QMUL-SurvFace 1:N open-set 프로토콜(A0)에서 공개 수치를 재현하는지 검증하고, 미공개 5% 지점 및 Parent 모델 기준선을 신규 측정한다.
- **데이터 분할 및 전처리**:
  - 공식 시험 셋만 사용 (`G`: 3,000명 / 60,294장, `K`: 3,000명 / 60,423장, `U`: 121,736장; 총 242,453장).
  - 개발·보정·격리 역할(`P`, `Gd`, `Kd`, `fit`, `safety`, `quarantine`) 혼입은 `validate_official_roster`에서 즉시 차단.
  - 원본 긴 변 `max(w, h)` 기준 `max+ceil` 라우팅 (`1~7→7`, `8~14→14`, `15~28→28`, `29~1000→112`), 원 배치 `200` 슬라이싱 후 분기 필터링 (`112→28→14→7`), 확장자 무관 매직 바이트 RGB 디코딩(JPEG 및 `.jpg` 내 PNG 110,561장 대응), PIL 기본 정사각 resize(BICUBIC), `(x/255 - 0.5)/0.5`.
  - 갤러리 템플릿: 분기·원 `G` 순서 FP32 순차 합산 후 장수로 나누고 L2 정규화 (`single_image_id` 988명 포함).

## 2. 지표 정의·단위 및 판정 기준

| 지표 | 공식 기준 (BTNet FT `max+ceil`) | 출처 / 구분 |
| --- | ---: | --- |
| TPIR@20 @ FPIR 30% | `31.2%` | BMVC 2023 Table 2 & README (재현 판정 대상) |
| TPIR@20 @ FPIR 20% | `26.9%` | BMVC 2023 Table 2 & README (재현 판정 대상) |
| TPIR@20 @ FPIR 10% | `20.6%` | BMVC 2023 Table 2 & README (재현 판정 대상) |
| TPIR@20 @ FPIR 5% | **미공개** | 논문·README 미보고 (신규 기준선 측정, 재현 합격 게이트 제외) |
| TPIR@20 @ FPIR 1% | `2.5%` | 공식 README 단독 보고 (논문 본문 미보고, 재현 판정 대상) |
| AUC (관측 1,000점 사다리꼴) | `35.4%` | BMVC 2023 Table 2 & README (보조 진단) |

- **TPIR@20**: 정답 신원이 `torch.topk(k=20)`에 포함되고 **정답 신원 점수 > `th`**인 K 질의 비율 (`100 × TP / 60,423`). Top-1 점수만으로 대신하지 않는다.
- **목표 FPIR vs 실현 FPIR**: `realized_fpir = 100 × FP / 121,736` (U 이미지당 최댓값 1개 기준). 1,000점 격자에서 목표에 가장 가까운 **첫** 인덱스를 사용하므로 `fpir_gap_pp`가 `±0.05%p` 초과이면 인접 칸·동점·플래토를 재점검한다.
- **실패 분해 항등식**: `TP + rank_fail + threshold_fail == 60,423`.
- **재현 판정 기준(로드맵 5.2절, 반올림 전 원 수치)**:
  - 보고 4점(30/20/10/1%) 소수 첫째 자리 일치 → `DISPLAY_MATCH`
  - 불일치하나 모두 `±0.10%p` 이내 → `HOLD_NEAR`
  - 1점이라도 `>0.10%p` → `STOP_MISMATCH` (`>0.30%p` 시 전면 재검산)
  - FPIR 편차 `>0.05%p` → `HOLD_GRID_RECHECK`
  - 무결성·라벨·분모 실패 → `STOP_INTEGRITY`

## 3. 원본 결과 보존(`KEEP_RAW_RESULTS`) 및 요약본 읽기 순서

- 기본 출력 루트: `F:/ronbun_results/btnet_g3_v1/<run_id>/` (기존 완료 폴더 덮어쓰기 금지)
- `KEEP_RAW_RESULTS=True` (기본): `raw/`에 원벡터·갤러리 템플릿·Top-20·정답 점수/순위·U 최댓점 `.npy` 및 1,000점 격자 CSV를 보존(`keep_full_score_matrix=False`, 모델당 약 `755 MiB`).
- `KEEP_RAW_RESULTS=False`: 요약본과 해석 안내 일치 검증 후 `raw/`를 남기지 않음(모델당 약 `2 MiB`). **불가능해지는 분석**: A1a/A1b/A1c 재집계, 질의 단위 순위/동점 재분석, PQ/FBCC 후속 적합.
- **ChatGPT 분석용 요약본(`summary_bundle.zip`) 권장 읽기 순서**:
  1. `HOW_TO_READ.md`
  2. `summary.json`
  3. `comparison_table.csv` (또는 `comparison_table.md`)
  4. `operating_points_diagnostics.json`
  5. `retention_manifest.json` (`bundle_index.json`에 바이트·추정 토큰 수 기록)

## 4. 진입 조건 및 해석 한계

- 실제 얼굴 추론·공식 G3 실행은 `require_g3_production_authorization()`이 다음 두 영수증을 모두 확인할 때만 열린다:
  1. 기관 데이터 이용 근거 확인 (`real_face_authority_confirmed=true`)
  2. 명시적 G3 승인 (`G3_approved=true`, 토큰, `07_stage2_final.json` 및 근거 파일 해시 일치)
- A0 시험 격자 임계값은 사후 진단용이며 보정/배포 규칙(`fixed_B`)으로 사용할 수 없다.
- FT 체크포인트는 SurvFace 학습 5,319명 잠재 노출 가능성이 있고, 공식 표기 총량 대비 로컬 −166장 차이 및 원천(DukeMTMC4ReID/MS-Celeb-1M) 검토 한계가 남는다.
