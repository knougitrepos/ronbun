# TinyFace Python 합성 검증 안내

이 모듈은 이미지 단위 식별의 순위와 평균 정밀도를 확인한다. 실제 TinyFace 이미지·원본 라벨·체크포인트·학습 경로를 호출하지 않는다. Python 두 구현 및 독립 산술 검산을 통과해도 MATLAB의 실행 결과와 일치했다고 단정할 수 없다.

## 읽는 순서

1. [선고정 규약과 줄별 대응표](../../publish/support/btnet_tinyface_python_synthetic_20261226_v1/01_contract.md)에서 입력과 판정 기준을 확인한다.
2. [검증 보고서](../../publish/SurvFace_BTNet_TinyFace_Python_독립평가기_합성검증_20261226_v1.md)와 [요약](../../publish/support/btnet_tinyface_python_synthetic_20261226_v1/summary/README.md)을 읽는다.
3. [실행 결과](../../publish/support/btnet_tinyface_python_synthetic_20261226_v1/validation_01/final.json), [별도 검산](../../publish/support/btnet_tinyface_python_synthetic_20261226_v1/08_audit.json), [한 사례의 Python 기대값](../../publish/support/btnet_tinyface_python_synthetic_20261226_v1/10_plain_fixture/expected.json)에서 수치와 지문을 확인한다.

## 구현과 지표

- `mat_io.py`는 이 연구에서 생성한 신뢰 가능한 Level 5 MAT 바이트만 대상으로 한다. 2개 메타데이터와 3개 특징행렬의 키·자료형·행수·행 순서 지문을 검사한다. `expected_row_digest`는 직렬화 전 독립적으로 고정한다. 임의로 받은 파일의 출처 또는 안전성을 증명하지 않는다. HDF5/v7.3은 지원하지 않는다.
- `evaluator.py`의 `evaluate_features`는 [사진 수, 특징 차원] 배열을 받고 그 값을 정규화하지 않는다. 등록 갤러리 뒤에 방해 사진 전체를 붙인다. `evaluate_matrix`의 합성 대조용 [전체 갤러리 수, 질의 수] 행렬은 `kind="distance"`이면 작은 값, `kind="score"`이면 큰 값이 앞선다.
- 기본값은 `block_size=16`, `trace=False`다. 이때 정렬은 질의마다 전체 후보에 대해 수행하며 결과에 거리·정렬 전행렬은 남기지 않는다. `trace=True`는 작은 합성 대조용으로 전체 거리 또는 입력 점수와 1 기반 정렬 위치를 보관한다.
- `positives`는 질의별 정답 위치 전체다. `cmc_counts[k-1]`는 첫 정답이 k위 이내인 질의 수, `cmc[k-1]`는 이 수를 질의 수로 나눈 값이다. `ap`는 질의별 사다리꼴 면적, `mean_ap`는 신원 수와 무관하게 모든 질의의 AP를 평균한다. `boundary_ties[k]`는 k위와 k+1위가 같은 질의 수다. 점수는 [0,1] 비율로 저장한다.
- 미등록 질의가 없으므로 FPIR, TPIR@FPIR, 수락 임계값, FBCC는 계산하지 않는다. 숫자는 계산 검증용이다. 모집단 성능·통계적 유의성·신뢰구간을 추정할 수 없다.
- `literal_reference.py`는 별도의 순차 Python 구현이다. `synthetic.py`는 익명 합성 자료만 생성한다. `verify_synthetic.py`에는 외부 입력 경로 옵션이 없다.

## 독립 재현

프로젝트 루트의 Python 3.11 환경에서 실행한다. 아래 명령은 합성 검사만 수행한다. `--out`은 존재하지 않는 별도 경로여야 한다. 아래 예시를 다시 사용할 때는 마지막 경로를 바꾼다.

```powershell
py -3.11 -B -X utf8 -m pytest --disable-plugin-autoload -p no:cacheprovider -q -ra --tb=short tests/research/test_btnet_tinyface_synthetic.py
py -3.11 -B -X utf8 -m research.btnet_tinyface.verify_synthetic --out publish/support/tinyface_synthetic_replay_NEW --keep-raw-results
```

`--keep-raw-results`가 기본값이다. `raw/*.npz`에는 숫자형 합성 입력, 정답 행과 모든 정답 위치, 거리·인덱스, AP 및 CMC, MAT 조건의 생성 바이트를 저장한다. `--no-keep-raw-results`는 이를 생략하고 `cases/*.json`의 집계·비교 오차·순서 지문을 보존한다. 행별 독립 감사를 다시 하려면 상세 자료를 보존하거나 같은 설정으로 재생성해야 한다. 기존 완료본은 변경되지 않는다.

`run_manifest.json`은 시작 설정이다. 이 전용 검증기의 완료 기준은 `final.json`의 `status=PASS`, 그 SHA-256과 `COMPLETED`의 일치 및 사례별 지문 일치다. `matrix_complete.json`·`mat_complete.json`은 중간 영수증이다. 예외 시 `failure.json`과 완료된 사례를 확인한다. 실패한 폴더를 이어 쓰지 않고 새 경로로 재현한다. 원본 검산 스크립트 `08_audit.py`는 저장된 `validation_01`에 고정되어 있다. 새 실행이 기존 감사의 인증을 자동으로 승계하지 않는다.
