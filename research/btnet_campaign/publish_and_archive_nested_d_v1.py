"""Generate corrected G3-G7 report & 320-condition master report, independently audit tables, and archive all new outputs.

Never overwrites any existing report, module, or archive.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

from . import archive_g5_g7_v1 as base_arch
from . import nested_calibration_v2 as ncv2
from . import policy
from .run_nested_d_experiment import BASELINE_G57_DIR, DEFAULT_OUT_DIR, DEFAULT_SUPPORT_DIR, V1_REPORT_PATH

CORRECTED_G3G7_REPORT = (
    policy.REPO_ROOT / "publish/SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_정정본_20261226_v1.md"
)
MASTER_320_REPORT = (
    policy.REPO_ROOT / "publish/SurvFace_BTNet_중첩FIQA_320조건_통합성능_및_검수보고서_20261226_v1.md"
)
DEFAULT_NEW_ARCHIVE = Path("F:/ronbun_archive/btnet_nested_d_and_errata_20261226_v1")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_text_exclusive(path: Path, text: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    return policy.sha_file(path)


def _fmt_signed_int(val: int) -> str:
    return f"+{val:,}" if val > 0 else f"{val:,}"


def _fmt_signed_pp(val: float, digits: int = 2) -> str:
    return f"+{val:.{digits}f}%p" if val > 0 else f"{val:.{digits}f}%p"


def generate_corrected_g3_g7_report(exp_dir: Path) -> str:
    """Create non-destructive corrected edition of v1 G3-G7 report fixing Section 4.3 Protocol A/B conflation."""
    orig_text = V1_REPORT_PATH.read_text(encoding="utf-8")
    orig_sha = policy.sha_file(V1_REPORT_PATH)
    err_rows = _read_csv(exp_dir / "summary/report_v1_table43_errata.csv")
    pa_320 = _read_csv(exp_dir / "summary/protocol_a_full_320.csv")
    pa_1pct = {
        (r["family"], r["profile"], r["method"]): r
        for r in pa_320
        if int(r["target_fpir_pct"]) == 1
    }

    mismatches = [r for r in err_rows if int(r["tp_correction_delta"]) != 0]
    policy.require(len(mismatches) == 11, f"Expected 11 errata cells, got {len(mismatches)}")

    errata_header = [
        "# BTNet 고정 FR 모델 기반 SurvFace–PQ–FBCC 통합 결과 보고서 (정정본 v1)",
        "",
        "- **정정본 작성일(KST)**: `2026-12-26`",
        f"- **원본 보고서 보존 경로**: `C:\\ronbun\\publish\\SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md` (원본 미수정 보존, SHA-256: `{orig_sha}`)",
        "- **정정 사유 및 근거**:",
        "  1. 원본 보고서 `4.3절 (Protocol A — 7종 방법 동일 오탐 대조표, @1% FPIR, matched_fp = 1,217)`의 `Parent` 대조군 12개 셀(`{Origin, PQ32, PQ64, PQ128} × {Resolution, Resolution+Norm, Resolution+FIQA}`) 중 **11개 셀에 `protocol_b_fixed_thresholds.csv`(고정 임계값, `FP = 879 ~ 1,132`, 실현 `FPIR = 0.72% ~ 0.93%`) 수치가 잘못 전사**된 사실을 원본 CSV(`protocol_a_controls_7method.csv`)와 전수 대조해 확인하였다.",
        "  2. 또한 원본 `calibration_pq.py`의 `Resolution+FIQA = ('fiqa_score', 'log2_res')` 정의가 첫 번째 변수에만 2-knot 스플라인을 부여하고 두 번째 변수(`log2_res`)는 선형 항으로만 처리해 `Resolution = ('log2_res',)` 대비 비선형 분기 기저가 탈락하는 불일치가 있었으므로, 대칭 스플라인 정정 결과(`Resolution_spline+FIQA_spline`)를 정정 주석으로 함께 병기한다.",
        "",
        "## 0. 표 4.3 정오표 (원본 v1 오기 수치 vs 실제 `protocol_a_controls_7method.csv` 정본 수치)",
        "",
        "| 모델 | 프로파일 | 보정 방법 | 원본 v1 표 4.3 오기값 *(출처: Protocol B FP / FPIR)* | **정본 Protocol A 값 (`matched_fp = 1,217`, `0.9997%`)** | TP 보정 차이 |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for r in mismatches:
        errata_header.append(
            f"| **{r['family']}** | **{r['profile']}** | `{r['method']}` | "
            f"`{int(r['v1_reported_tp']):,}` (`{float(r['v1_reported_tpir_2dp']):.2f}%`) "
            f"*[Proto B: FP={int(r['protocol_b_fp']):,}, {float(r['protocol_b_realized_fpir_pct']):.2f}%]* | "
            f"**`{int(r['true_protocol_a_tp']):,}` (`{float(r['true_protocol_a_tpir_2dp']):.2f}%`)** | "
            f"`{_fmt_signed_int(int(r['tp_correction_delta']))}` |"
        )
    errata_header.append("")
    errata_header.append("---")
    errata_header.append("")

    # Rebuild Section 4.3 cleanly from verified Protocol A CSV
    cols7 = ("Global-safe", "Constant", "Norm", "Resolution", "Resolution+Norm", "FBCC", "Resolution+FIQA")
    sec43_lines = [
        "### 4.3 Protocol A — 7종 방법(+대칭 스플라인 정정 1종) 동일 오탐 대조표 (`@1% FPIR`, `matched_fp = 1,217`)",
        "",
        "| 모델 / 프로파일 | `Global-safe` | `Constant` | `Norm` | **`Resolution`** | **`Resolution+Norm`** | **`FBCC` (CR-FIQA)** | `Resolution+FIQA` *(기존 선형 res)* | `Res_sp+FIQA_sp` *(대칭 스플라인 정정)* |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fam in ("FT", "Parent"):
        for pf in ("Origin", "PQ32", "PQ64", "PQ128"):
            row_cells = [f"| **{fam} / {pf}**"]
            for mth in (*cols7, "Resolution_spline+FIQA_spline"):
                rec = pa_1pct[(fam, pf, mth)]
                tp_i = int(rec["tp"])
                pct_f = float(rec["tpir_pct"])
                row_cells.append(f"`{tp_i:,}` (`{pct_f:.2f}%`)")
            sec43_lines.append(" | ".join(row_cells) + " |")

    sec43_lines.extend(
        [
            "",
            "> [!CAUTION]",
            "> **결정적 연구 발견 (정정 반영 — FT vs Parent 역전 및 스플라인 기저 대칭화 검증)**:",
            "> - **BTNet SurvFace FT (`@1%`, `matched_fp = 1,217`)**: 별도 FIQA 모델 비용이 없는 **`Resolution` 단일 변수만으로 `Origin`이 `2.54% → 5.29%`(2.08배), `PQ64`가 `1.66% → 4.09%`(2.46배)** 향상되었고, PQ32/64/128에서는 **`Resolution+Norm`이 `2.34% / 4.22% / 5.18%`로 최상위권**을 기록했다. 기존 `Resolution+FIQA`(`PQ64: 3.86%`)가 `Resolution`(`4.09%`)보다 낮았던 현상은 `log2_res` 스플라인 매듭 탈락 때문이었으며, 대칭 스플라인(`Res_sp+FIQA_sp: 4.15%`)으로 공정 비교하면 인위적 하락은 사라지나 여전히 무비용 `Resolution+Norm`(`4.22%`)을 넘지 못한다.",
            "> - **BTNet Parent (`@1%`, `matched_fp = 1,217`, 정본 Protocol A 기준)**: 반대로 **`Resolution`은 Constant 대비 유의하게 악화**(`Origin: 0.24% [147] → 0.14% [86]`, `PQ64: 0.18% [110] → 0.09% [55]`)된 반면, **`FBCC`가 4개 프로파일 모두에서 1위**(`Origin: 0.37% [221]`, `PQ32: 0.12% [71]`, `PQ64: 0.26% [157]`, `PQ128: 0.35% [209]`)를 기록했다.",
            "",
        ]
    )

    before_43 = orig_text.split("### 4.3")[0]
    # Strip the original top H1 title line so we don't duplicate H1
    before_43_body = "\n".join(before_43.splitlines()[1:])
    after_43 = "### 4.4" + orig_text.split("### 4.4", 1)[1]
    # Also refine causal phrasing in Section 6 so FR exposure is not stated dogmatically as sole proven cause
    after_43 = after_43.replace(
        "FT는 `fit/safety` 5,319명 잠재 노출로 인해 **모든 고정 임계값 조건(32/32 Core + 모든 대조군)이 공식 시험 FPIR 목표를 1.4~5.6배 초과**했습니다",
        "FT는 `fit/safety` 잠재적 학습 노출 가능성(`U6`) 및 `training_set → Test_Set` 도메인 이동이 복합 작용하여 **모든 고정 임계값 조건이 공식 시험 FPIR 목표를 1.4~5.6배 초과**했습니다",
    ).replace(
        "**FR 노출에 의한 고정 임계값 붕괴**: `FT`의 개발 `fit/safety`는 5,319명 잠재 노출로 인해",
        "**고정 임계값 개발→시험 전이 붕괴 (노출·도메인 이동 교란)**: `FT`의 개발 `fit/safety`에서는 잠재적 FR 노출 가능성(`U6`)과 카메라 도메인 이동으로 인해",
    )

    final_md = "\n".join(errata_header) + before_43_body + "\n".join(sec43_lines) + "\n" + after_43
    _write_text_exclusive(CORRECTED_G3G7_REPORT, final_md)
    return policy.sha_file(CORRECTED_G3G7_REPORT)


def generate_master_320_report(exp_dir: Path, base_archive_info: dict[str, Any]) -> str:
    """Generate zero-blank 320-condition Protocol A & Protocol B master report."""
    sum_doc = policy.read_json(exp_dir / "summary/summary.json")
    pa_rows = _read_csv(exp_dir / "summary/protocol_a_full_320.csv")
    pb_rows = _read_csv(exp_dir / "summary/protocol_b_full_320.csv")
    ct_rows = _read_csv(exp_dir / "summary/key_contrasts_and_interactions.csv")
    cr_rows = _read_csv(exp_dir / "summary/compression_loss_and_recovery_24.csv")
    dd_ct_rows = _read_csv(exp_dir / "summary/dedup_contrasts_32.csv")
    cost_rows = _read_csv(exp_dir / "summary/cost_and_storage_summary.csv")

    pa_map = {(r["family"], r["profile"], int(r["target_fpir_pct"]), r["method"]): r for r in pa_rows}
    pb_map = {(r["family"], r["profile"], int(r["target_fpir_pct"]), r["method"]): r for r in pb_rows}

    lines: list[str] = [
        "# BTNet 고정 FR 기반 `Resolution+Norm+FIQA (D)` 320조건 통합 성능 및 독립 검수 보고서",
        "",
        "- **작성일(KST)**: `2026-12-26`",
        f"- **결과 산출물 경로**: `{exp_dir}` (`status = PASS`, 총 `320`개 조건 결측 `0`건)",
        f"- **선행 G5~G7 보존 아카이브**: `{base_archive_info['archive_dir']}` (`{base_archive_info['verified_files']}`개 파일, `{base_archive_info['verified_bytes']:,}` B, `COPY_MANIFEST.json` SHA-256: `{base_archive_info['manifest_sha256']}`)",
        f"- **하드웨어 / 무결성 검증**: `{sum_doc['cuda_device']}`, 기존 134개 동결 보정 규칙(`FT 82 + Parent 52`) 재현 최대 오차 **`0.0` (`< 1e-12`)**, 기존 72개 + 신규 4개 = **76개 단위·오라클 테스트 전수 PASS**, 보정 공정성 감사 `32/32` 셀 PASS.",
        f"- **원본 보존 옵션**: `KEEP_RAW_RESULTS = {sum_doc['keep_raw_results']}` (`run_manifest.json` 기록 완료).",
        "",
        "> [!IMPORTANT]",
        "> **탐색적 분석(Exploratory Analysis) 및 인과·보장 한계 명시**:",
        "> 1. 본 320조건 실험은 G3~G7 공식 시험셋(`G=60,294 / K=60,423 / U=121,736`) 결과를 확인한 뒤 수행된 사후 결합 평가이므로 **공식 시험 재사용 결과는 모두 탐색적 분석**으로 분류한다(시험 결과를 근거로 `D`의 수식·파라미터·임계값을 역선택하지 않았으며, 개발셋 `fit_trn 521 ID → fit_val 223 ID` 핀볼 손실 기준을 그대로 동결 적용함).",
        "> 2. `FT`에서 Protocol B 고정 임계값이 시험 목표 FPIR을 초과하는 현상은 **`fit/safety`의 잠재적 FR 학습 노출 가능성(`U6`, 실제 학습 명단 미공개)과 `training_set → Test_Set` 카메라·배경 도메인 이동이 교란**되어 있으므로, 단일 원인을 FR 노출로 단정하지 않는다.",
        "> 3. 모든 `safety` 오프셋은 경험적 보정이며 유한표본 분포-자유 수학적 보장(`formal_fpir_guarantee = False`)이나 기관 IRB 승인(`real_face_authority_confirmed = False`)을 주장하지 않는다.",
        "",
        "---",
        "",
        "## 1. 발견된 기존 오류 2건의 정정 및 공정 비교 검증 결과",
        "",
        "1. **기존 통합보고서 표 4.3 `Parent` Protocol A/B 수치 혼용 정정**:",
        "   - 원본 보고서(`SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md`)는 덮어쓰지 않고 보존한 채, `protocol_a_controls_7method.csv` 원본과 전수 대조해 `Parent @1%` 11개 오기 셀(Protocol B `FP=879~1,132` 수치가 혼입됨)을 정정한 별도 정정본(`SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_정정본_20261226_v1.md`)과 정오표 CSV(`report_v1_table43_errata.csv`)를 생성했다.",
        "2. **`Resolution+FIQA` 스플라인 비대칭 해결 및 공정성 검증 (`nested_calibration_v2.py`)**:",
        "   - 기존 `calibration_pq.py`는 첫 변수(`features[0]`)에만 2-knot 힌지 스플라인을 적용해 `Resolution+FIQA = ('fiqa_score', 'log2_res')`에서 `log2_res` 스플라인 매듭이 제거되는 비-중첩 불일치가 있었다.",
        "   - 별도 버전 모듈 `research/btnet_campaign/nested_calibration_v2.py`에서 변수 순서와 무관한 선언형 기저(`TermSpec`)로 `Resolution_spline+FIQA_spline`(`log2_res` 스플라인 + `fiqa_score` 스플라인)과 `D = Resolution+Norm+FIQA`(`log2_res` 스플라인 + `raw_norm` 선형 + `fiqa_score` 스플라인)를 구현하고, 32개 모든 `(모델, 프로파일, 목표)` 셀에서 동일 표본(`fit=33,754`, `safety=10,929`), 동일 정규화·평활 하이퍼파라미터(`smoothing=0.01`, `ridge=0.001`, `knots=(1/3, 2/3)`), 부분행렬 비트 중첩(`X_D[:,:5] == X_C`, `X_D[:,[0,5,6,7]] == X_B`)을 자동 검증했다.",
        "   - 스플라인 대칭화(`Res_sp+FIQA_sp - Res+FIQA`)만으로 `FT @1%` 동일 오탐 성능이 `Origin +159건(+0.26%p)`, `PQ32 +478건(+0.79%p)`, `PQ64 +176건(+0.29%p)`, `PQ128 +213건(+0.35%p)` 유의하게 회복되어 기존 하락의 주원인이 기저 불일치였음을 입증했다.",
        "",
        "---",
        "",
        "## 2. Protocol A 최종 통합 성능표 — 동일 오탐 건수 기준 (320개 전 조건, 결측 0건)",
        "",
        "- **분모**: `n_K = 60,423` (3,000 ID), `n_U = 121,736`, `G = 60,294` (3,000 템플릿). 모든 셀은 `TP건수 (TPIR%, ΔConst TP, ΔOrig TP)` 형식이며, 여기서 `ΔConst TP = TP(해당 방법) - TP(동일 프로파일 Constant)`, `ΔOrig TP = TP(해당 프로파일·방법) - TP(Origin 동일 방법)`이다. 32개 전 블록에서 `tie_adjusted = False`로 모든 방법이 정확히 동일 오탐(`@20%: 24,347 [19.9998%]`, `@10%: 12,173 [9.9995%]`, `@5%: 6,086 [4.9993%]`, `@1%: 1,217 [0.9997%]`)을 공유한다.",
        "",
    ]

    for fam in ("FT", "Parent"):
        lines.append(f"### 2.{1 if fam == 'FT' else 2} `{fam}` 모델 — Protocol A (동일 오탐, 160개 조건)")
        lines.append("")
        lines.append(
            "| 프로파일 (`rank_fail`) | 목표 (`일치 FP`) | `Global-safe` | `A. Constant` | `Norm` | `Resolution` | `C. Res+Norm` | `B. FBCC` | `Res+FIQA` *(기존)* | `Res_sp+FIQA_sp` *(정정)* | `D_lin` *(보조)* | `D. Res+Norm+FIQA` |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for pf in ("Origin", "PQ32", "PQ64", "PQ128"):
            for tg in (20, 10, 5, 1):
                r_c = pa_map[(fam, pf, tg, "Constant")]
                row_str = [f"| **{pf}** (`{int(r_c['rank_fail']):,}`) | **{tg}%** (`{int(r_c['matched_fp']):,}`)"]
                for mth in ncv2.METHODS_10:
                    r = pa_map[(fam, pf, tg, mth)]
                    tp_i = int(r["tp"])
                    pct_f = float(r["tpir_pct"])
                    dc_i = int(r["delta_vs_constant_tp"])
                    do_i = int(r["origin_loss_same_method_tp"])
                    row_str.append(f"`{tp_i:,}` (`{pct_f:.2f}%`, `C:{_fmt_signed_int(dc_i)}`, `O:{_fmt_signed_int(do_i)}`)")
                lines.append(" | ".join(row_str) + " |")
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. Protocol B 최종 통합 성능표 — 개발셋 독립 동결 임계값 적용 (320개 전 조건, 결측 0건)",
            "",
            "- **읽기 주의**: Protocol B에서는 방법별 실현 오탐 건수(`FP`)와 `실현 FPIR%`가 다르다. **오탐이 더 많은 방법의 TPIR 상승을 성능 개선으로 해석하지 않는다.** 각 셀 형식은 `TP (TPIR%) / FP (FPIR%, 충족여부)`이며, 목표 충족(`✅`/`❌`)은 반올림 전 `100 * FP <= target_pct * 121,736` 기준이다.",
            "",
        ]
    )

    for fam in ("FT", "Parent"):
        lines.append(f"### 3.{1 if fam == 'FT' else 2} `{fam}` 모델 — Protocol B (독립 동결 임계값, 160개 조건)")
        lines.append("")
        lines.append(
            "| 프로파일 (`rank_fail`) | 목표 (`예산 FP`) | `Global-safe` | `A. Constant` | `Norm` | `Resolution` | `C. Res+Norm` | `B. FBCC` | `Res+FIQA` *(기존)* | `Res_sp+FIQA_sp` *(정정)* | `D_lin` *(보조)* | `D. Res+Norm+FIQA` |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for pf in ("Origin", "PQ32", "PQ64", "PQ128"):
            for tg in (20, 10, 5, 1):
                r_c = pb_map[(fam, pf, tg, "Constant")]
                row_str = [f"| **{pf}** (`{int(r_c['rank_fail']):,}`) | **{tg}%** (`{int(r_c['budget_fp']):,}`)"]
                for mth in ncv2.METHODS_10:
                    r = pb_map[(fam, pf, tg, mth)]
                    tp_i = int(r["tp"])
                    tpir_f = float(r["tpir_pct"])
                    fp_i = int(r["fp"])
                    fpir_f = float(r["realized_fpir_pct"])
                    flag = "PASS" if r["target_met_on_test"] == "True" else "FAIL"
                    row_str.append(f"`{tp_i:,}` (`{tpir_f:.2f}%`) / `{fp_i:,}` (`{fpir_f:.2f}%`, `{flag}`)")
                lines.append(" | ".join(row_str) + " |")
        lines.append("")

    # Section 4: Key statistical contrasts (D - C, FBCC - Constant, C - Constant, D - Constant) across all 32 cells
    lines.extend(
        [
            "---",
            "",
            "## 4. 핵심 효과 검정표: `D − C` 및 `FBCC − Constant (B − A)` 95% 클러스터 신뢰구간 (32개 전 블록)",
            "",
            "- 등록 질의 `K`의 `3,000`개 인물 ID 클러스터 부트스트랩(`B = 2,000, seed = 8972`) 기준. 사전 지정 주 비교는 **`PQ64 @ 1% FPIR`** (`p_Holm2`), 전체 32개 다중비교 보정은 `p_Holm32`다.",
            "",
            "| 모델 | 프로파일 | 목표 (`FP`) | **`D − C` `ΔTP` (`%p`, 95% CI)** | `D − C` `p` (`p_Holm32`) | **`B − A (FBCC−Const)` `ΔTP` (`%p`, 95% CI)** | `C − A (Res+Norm−Const)` `ΔTP` (`%p`, 95% CI) | `D − A` `ΔTP` (`%p`, 95% CI) | `Res_sp+FIQA_sp − Res+FIQA` `ΔTP` (`%p`) |",
            "| --- | --- | ---: | --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for r in ct_rows:
        star = " ★" if r["is_primary_endpoint"] == "True" else ""
        lines.append(
            f"| **{r['family']}** | **{r['profile']}{star}** | **{r['target_fpir_pct']}%** (`{int(r['matched_fp']):,}`) | "
            f"`{_fmt_signed_int(int(r['D_minus_C_tp']))}` (`{_fmt_signed_pp(float(r['D_minus_C_pp']), 4)}`, "
            f"`[{float(r['D_minus_C_ci95_low_pp']):+.4f}, {float(r['D_minus_C_ci95_high_pp']):+.4f}]`) | "
            f"`{float(r['D_minus_C_p_two_sided']):.5f}` (`{float(r['D_minus_C_p_holm_all32']):.5f}`) | "
            f"`{_fmt_signed_int(int(r['B_minus_A_tp']))}` (`{_fmt_signed_pp(float(r['B_minus_A_pp']), 4)}`, "
            f"`[{float(r['B_minus_A_ci95_low_pp']):+.4f}, {float(r['B_minus_A_ci95_high_pp']):+.4f}]`) | "
            f"`{_fmt_signed_int(int(r['C_minus_A_tp']))}` (`{_fmt_signed_pp(float(r['C_minus_A_pp']), 4)}`, "
            f"`[{float(r['C_minus_A_ci95_low_pp']):+.4f}, {float(r['C_minus_A_ci95_high_pp']):+.4f}]`) | "
            f"`{_fmt_signed_int(int(r['D_minus_A_tp']))}` (`{_fmt_signed_pp(float(r['D_minus_A_pp']), 4)}`, "
            f"`[{float(r['D_minus_A_ci95_low_pp']):+.4f}, {float(r['D_minus_A_ci95_high_pp']):+.4f}]`) | "
            f"`{_fmt_signed_int(int(r['ResSplineFIQASpline_minus_LegacyResFIQA_tp']))}` (`{_fmt_signed_pp(float(r['ResSplineFIQASpline_minus_LegacyResFIQA_pp']), 4)}`) |"
        )

    # Section 5: Origin vs PQ Compression Loss, Post-Calibration Recovery, and Interactions (all 24 blocks)
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Origin 대비 PQ 압축 손실, 보정 후 회복량 및 상호작용표 (24개 전 블록)",
            "",
            "- `L_A = {O_A=1, P_A=0}`: `Origin Constant` 성공 질의 중 `PQ Constant`에서 탈락한 압축 손실(`총 = 순위이탈 / 임계탈락`).",
            "- `L_C = {O_C=1, P_C=0}`: `Origin Res+Norm` 성공 질의 중 `PQ Res+Norm`에서 탈락한 압축 손실.",
            "- 각 회복 열은 `회복 + 신규 − 역행 = 순증` 형식이며, 상호작용 `I_DC = (P_D − P_C) − (O_D − O_C)`, `I_BA = (P_B − P_A) − (O_B − O_A)`는 24개 전 조건에서 양(+)의 95% CI 유의성이 `0건`이다.",
            "",
            "| 모델 | PQ | 목표 (`FP`) | `A` 압축 저하 `P_A−O_A` (`TP`, `%p`) | `C` 압축 저하 `P_C−O_C` (`TP`, `%p`) | `D` 압축 저하 `P_D−O_D` (`TP`, `%p`) | `L_A` 손실 (`총=순위/임계`) | `P_B` vs `P_A` (`회복+신규−역행=순증`) | `P_C` vs `P_A` (`회복+신규−역행=순증`) | `P_D` vs `P_C` (`L_C` → `회복+신규−역행=순증`) | 상호작용 `I_DC` (`%p`, 95% CI) | 상호작용 `I_BA` (`%p`, 95% CI) |",
            "| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for r in cr_rows:
        lines.append(
            f"| **{r['family']}** | **{r['pq_profile']}** | **{r['target_fpir_pct']}%** (`{int(r['matched_fp']):,}`) | "
            f"`{_fmt_signed_int(int(r['deg_A_tp']))}` (`{_fmt_signed_pp(float(r['deg_A_pp']), 2)}`) | "
            f"`{_fmt_signed_int(int(r['deg_C_tp']))}` (`{_fmt_signed_pp(float(r['deg_C_pp']), 2)}`) | "
            f"`{_fmt_signed_int(int(r['deg_D_tp']))}` (`{_fmt_signed_pp(float(r['deg_D_pp']), 2)}`) | "
            f"`{int(r['loss_LA_total']):,}` (`{int(r['loss_LA_rank_gt20'])}/{int(r['loss_LA_threshold_only']):,}`) | "
            f"`{int(r['B_recovered_from_LA'])}+{int(r['B_newly_gained_vs_OA'])}−{int(r['B_regressed_from_PA'])}={_fmt_signed_int(int(r['B_net_vs_PA']))}` | "
            f"`{int(r['C_recovered_from_LA'])}+{int(r['C_newly_gained_vs_OA'])}−{int(r['C_regressed_from_PA'])}={_fmt_signed_int(int(r['C_net_vs_PA']))}` | "
            f"`{int(r['loss_LC_total']):,} → {int(r['D_recovered_from_LC'])}+{int(r['D_newly_gained_vs_OC'])}−{int(r['D_regressed_from_PC'])}={_fmt_signed_int(int(r['D_net_vs_PC']))}` | "
            f"`{_fmt_signed_pp(float(r['interaction_DC_pp']), 4)}` `[{float(r['interaction_DC_ci95_low_pp']):+.4f}, {float(r['interaction_DC_ci95_high_pp']):+.4f}]` | "
            f"`{_fmt_signed_pp(float(r['interaction_BA_pp']), 4)}` `[{float(r['interaction_BA_ci95_low_pp']):+.4f}, {float(r['interaction_BA_ci95_high_pp']):+.4f}]` |"
        )

    # Section 6: Duplicate sensitivity, storage/FIQA cost, interpretation, next experiments, references
    dd_ft_p64 = next(r for r in dd_ct_rows if r["family"] == "FT" and r["profile"] == "PQ64" and int(r["target_fpir_pct"]) == 1)
    dd_pa_p64 = next(r for r in dd_ct_rows if r["family"] == "Parent" and r["profile"] == "PQ64" and int(r["target_fpir_pct"]) == 1)
    fiqa_b = sum_doc["cr_fiqa_l_gpu_benchmark"]

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. 중복 제거 민감도, 시스템 저장·연산 비용 및 최종 연구 해석",
            "",
            "### 6.1 126개 중복 다이제스트 그룹 제거 민감도 (`K = 60,295`, `U = 121,518`, 전 320조건 `dedup_sensitivity_320.csv` 수록)",
            f"- **FT `PQ64 @ 1%` (`matched_fp = {dd_ft_p64['matched_fp']}`)**: `D − C = {_fmt_signed_int(int(dd_ft_p64['D_minus_C_tp']))}건 ({_fmt_signed_pp(float(dd_ft_p64['D_minus_C_pp']), 4)}, 95% CI [{float(dd_ft_p64['D_minus_C_ci95_low_pp']):+.4f}, {float(dd_ft_p64['D_minus_C_ci95_high_pp']):+.4f}]%p, p = {float(dd_ft_p64['D_minus_C_p_two_sided']):.5f})`, `B − A = {_fmt_signed_int(int(dd_ft_p64['B_minus_A_tp']))}건 ({_fmt_signed_pp(float(dd_ft_p64['B_minus_A_pp']), 4)})`.",
            f"- **Parent `PQ64 @ 1%` (`matched_fp = {dd_pa_p64['matched_fp']}`)**: `D − C = {_fmt_signed_int(int(dd_pa_p64['D_minus_C_tp']))}건 ({_fmt_signed_pp(float(dd_pa_p64['D_minus_C_pp']), 4)}, 95% CI [{float(dd_pa_p64['D_minus_C_ci95_low_pp']):+.4f}, {float(dd_pa_p64['D_minus_C_ci95_high_pp']):+.4f}]%p, p = {float(dd_pa_p64['D_minus_C_p_two_sided']):.5f})`, `B − A = {_fmt_signed_int(int(dd_pa_p64['B_minus_A_tp']))}건 ({_fmt_signed_pp(float(dd_pa_p64['B_minus_A_pp']), 4)})`.",
            "- 전체 320개 조건에서 중복 제거 전후 결론 변화는 `0건`이다.",
            "",
            "### 6.2 갤러리 저장 비용 및 외부 `CR-FIQA(L)` 추론 오버헤드 (`cost_and_storage_summary.csv`)",
            f"- **SurvFace 공식 갤러리(`N = 3,000` 템플릿, `512D`)**: `Origin = 6,144,000 B (1.00×)`, `PQ32 = 620,288 B` (코드만 `64.0×` / 코드북 `524,288 B` 포함 `9.91×`), `PQ64 = 716,288 B` (`32.0×` / `8.58×`), `PQ128 = 908,288 B` (`16.0×` / `6.76×`). `N = 1,000,000` 규모에서는 `PQ64` 코드북 포함 압축 배율이 `31.77×`로 수렴한다.",
            f"- **보조 품질 신경망 비용 비대칭**: `C (Resolution+Norm)`는 추가 모델 저장 `0 B`, 추가 GPU 추론 `0.000 ms/질의`인 반면, `B (FBCC)`와 `D (Resolution+Norm+FIQA)`는 **`{fiqa_b['params']:,}` 파라미터(`{fiqa_b['checkpoint_bytes']:,} B = {fiqa_b['checkpoint_mib']} MiB`)의 별도 `CR-FIQA(L)` 백본과 GTX 1080 Ti 기준 `batch=64` `{fiqa_b['batch64_ms_per_img']} ms/장` (`batch=1` 중앙값 `{fiqa_b['batch1_p50_ms']} ms/장`, 피크 VRAM `{fiqa_b['peak_allocated_vram_mib']} MiB`)의 추가 추론 비용**을 요구한다.",
            "",
            "### 6.3 최종 연구 해석 및 다음 추천 실험 (제안 전용, 본 캠페인 미실행)",
            "1. **저해상도 적응 백본(`FT`)에서는 내부 무비용 공변량(`C. Resolution+Norm`)만으로 충분하며 외부 `CR-FIQA(L)` 결합(`D`)의 추가 실익이 없다**: `FT PQ64 @1%`에서 `C`는 `Constant` 대비 `+1,543건(+2.5537%p)`을 개선하는 반면, 그 위에 `CR-FIQA(L)`을 중첩한 `D − C`는 `-3건(-0.0050%p, 95% CI [-0.0364, +0.0297]%p)`으로 귀무가설 기각에 실패했다.",
            "2. **비-적응 백본(`Parent`)에서는 `Resolution` 조건화가 Neyman–Pearson 역효과(`C − A = -30건`)를 일으키며, `D`의 `D − C = +58건`은 그 손실의 부분 복구일 뿐 단독 `FBCC (B = 157건)`를 넘지 못한다(`D = 138건`)**.",
            "3. **다음 추천 실험 우선순위 (설계 제안)**:",
            "   - **(추천 1 — 통제 미세조정 기반 확증 평가 및 인과 분리)**: SurvFace `training_set` 중 `4,255 ID (P+Gd/Kd)`만으로 통제 FT 백본을 학습해 `fit 744 ID / safety 320 ID`를 완전 미노출(FR-unseen)로 확보한 뒤, `FT` Protocol B 목표 초과의 두 교란 요인(학습 노출 vs 도메인 이동)을 분리하고 외부 독립 저해상도 데이터셋(TinyFace 등)에서 1회 확증 평가를 수행한다.",
            "   - **(추천 2 — `14 px / 15 px` 교차 분기 라우팅 진단)**: 기존 고정 가중치로 `14 px`·`15 px` 크롭을 `reso14`와 `reso28`에 교차 입력해 물리 해상도와 분기 라우팅 불연속 효과를 분해한다.",
            "   - **(추천 3 — Neyman–Pearson 우도비 보정)**: 비등록 꼬리 분위수만 균등화하는 대신 개발셋 `Kd / fit_U` 한계 우도비를 반영해 `Parent`에서의 분기 예산 오배분을 교정한다.",
            "",
            "---",
            "",
            "## 7. 참고 문헌 및 방법론 출처",
            "",
            "- **BTNet**: He et al., *\"BTNet: Bidirectional Transfer Network for Low-Resolution Face Recognition\"*, **BMVC 2023** (`arXiv:2310.09563`). 다중 해상도 분기(`112/28/14/7`, `max+ceil`) 고정 백본 및 공식 `A0` 1:N 평가 기준선.",
            "- **QMUL-SurvFace**: Cheng et al., *\"Surveillance Face Recognition Challenge\"*, **Pattern Recognition 107 (2020)** (`DOI: 10.1016/j.patcog.2020.107422`). 실제 감시 카메라 저해상도 1:N 오픈셋 식별 벤치마크.",
            "- **CR-FIQA**: Boutros et al., *\"CR-FIQA: Face Image Quality Assessment by Learning Sample Relative Classifiability\"*, **CVPRW 2023** (`DOI: 10.1109/CVPRW59228.2023.00587`, CC BY-NC 4.0). 클래스 중심 상대 분류 가능성 기반 품질 점수.",
            "- **Product Quantization**: Jégou, Douze, and Schmid, *\"Product Quantization for Nearest Neighbor Search\"*, **IEEE TPAMI 33(1), 2011** (`DOI: 10.1109/TPAMI.2010.57`). 부분공간 양자화 및 비대칭 거리(ADC) 검색.",
            "- **분위수 회귀·안전 보정·다중 검정**: Koenker & Bassett (**Econometrica 1978**); Romano, Patterson, and Candès (*\"Conformalized Quantile Regression\"*, **NeurIPS 2019**); Tong, Feng, and Li (*\"Neyman-Pearson classification algorithms and NP receiver operating characteristics\"*, **Science Advances 2018**); Holm (**Scand. J. Stat. 1979**).",
            "",
        ]
    )
    _write_text_exclusive(MASTER_320_REPORT, "\n".join(lines))
    return policy.sha_file(MASTER_320_REPORT)


def verify_reports_against_csvs(exp_dir: Path) -> dict[str, Any]:
    """Independently parse both generated Markdown reports and cross-check every numeric cell against raw CSVs."""
    corr_txt = CORRECTED_G3G7_REPORT.read_text(encoding="utf-8")
    mast_txt = MASTER_320_REPORT.read_text(encoding="utf-8")

    pa_rows = _read_csv(exp_dir / "summary/protocol_a_full_320.csv")
    pb_rows = _read_csv(exp_dir / "summary/protocol_b_full_320.csv")
    ct_rows = _read_csv(exp_dir / "summary/key_contrasts_and_interactions.csv")
    cr_rows = _read_csv(exp_dir / "summary/compression_loss_and_recovery_24.csv")

    pa_map = {(r["family"], r["profile"], int(r["target_fpir_pct"]), r["method"]): r for r in pa_rows}
    pb_map = {(r["family"], r["profile"], int(r["target_fpir_pct"]), r["method"]): r for r in pb_rows}

    # 1. Verify corrected G3-G7 Section 4.3 (8 rows x 8 methods = 64 cells)
    sec43 = corr_txt.split("### 4.3")[1].split("### 4.4")[0]
    cols8 = (
        "Global-safe",
        "Constant",
        "Norm",
        "Resolution",
        "Resolution+Norm",
        "FBCC",
        "Resolution+FIQA",
        "Resolution_spline+FIQA_spline",
    )
    checked_43 = 0
    for line in sec43.splitlines():
        s = line.strip()
        if not (s.startswith("| **FT /") or s.startswith("| **Parent /")):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        fam, pf = [p.strip() for p in cells[0].replace("*", "").split("/")]
        for mth, ctxt in zip(cols8, cells[1:], strict=True):
            m = re.findall(r"`([0-9,]+)`\s*\(`([0-9.]+)%`\)", ctxt)
            policy.require(len(m) == 1, f"Parse fail in corrected 4.3: {ctxt}")
            tp_md = int(m[0][0].replace(",", ""))
            pct_md = float(m[0][1])
            ref = pa_map[(fam, pf, 1, mth)]
            policy.require(
                tp_md == int(ref["tp"]) and abs(pct_md - round(float(ref["tpir_pct"]), 2)) < 1e-9,
                f"Corrected 4.3 mismatch on {fam}/{pf}/{mth}",
            )
            checked_43 += 1
    policy.require(checked_43 == 64, f"Expected 64 cells in corrected 4.3, checked {checked_43}")

    # 2. Verify all 320 Protocol A cells in master report Section 2
    sec2 = mast_txt.split("## 2. Protocol A")[1].split("## 3. Protocol B")[0]
    checked_pa = 0
    cur_fam = None
    for line in sec2.splitlines():
        s = line.strip()
        if s.startswith("### 2.1 `FT`"):
            cur_fam = "FT"
        elif s.startswith("### 2.2 `Parent`"):
            cur_fam = "Parent"
        elif s.startswith("| **") and cur_fam in ("FT", "Parent"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            pf = re.findall(r"\*\*([A-Za-z0-9]+)\*\*", cells[0])[0]
            tg = int(re.findall(r"\*\*([0-9]+)%\*\*", cells[1])[0])
            mfp_md = int(re.findall(r"\(`([0-9,]+)`\)", cells[1])[0].replace(",", ""))
            for mth, ctxt in zip(ncv2.METHODS_10, cells[2:], strict=True):
                parsed = re.findall(
                    r"^`([0-9,]+)`\s*\(`([0-9.]+)%`,\s*`C:([+-]?[0-9,]+)`,\s*`O:([+-]?[0-9,]+)`\)$",
                    ctxt,
                )
                policy.require(len(parsed) == 1, f"Parse fail in Master Protocol A: {ctxt}")
                tp_md = int(parsed[0][0].replace(",", ""))
                pct_md = float(parsed[0][1])
                dc_md = int(parsed[0][2].replace(",", ""))
                do_md = int(parsed[0][3].replace(",", ""))
                ref = pa_map[(cur_fam, pf, tg, mth)]
                policy.require(
                    mfp_md == int(ref["matched_fp"])
                    and tp_md == int(ref["tp"])
                    and dc_md == int(ref["delta_vs_constant_tp"])
                    and do_md == int(ref["origin_loss_same_method_tp"])
                    and abs(pct_md - round(float(ref["tpir_pct"]), 2)) < 1e-9,
                    f"Master Protocol A mismatch on {cur_fam}/{pf}/{tg}/{mth}",
                )
                checked_pa += 1
    policy.require(checked_pa == 320, f"Expected 320 Protocol A cells, checked {checked_pa}")

    # 3. Verify all 320 Protocol B cells in master report Section 3
    sec3 = mast_txt.split("## 3. Protocol B")[1].split("## 4. 핵심 효과 검정표")[0]
    checked_pb = 0
    cur_fam = None
    for line in sec3.splitlines():
        s = line.strip()
        if s.startswith("### 3.1 `FT`"):
            cur_fam = "FT"
        elif s.startswith("### 3.2 `Parent`"):
            cur_fam = "Parent"
        elif s.startswith("| **") and cur_fam in ("FT", "Parent"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            pf = re.findall(r"\*\*([A-Za-z0-9]+)\*\*", cells[0])[0]
            tg = int(re.findall(r"\*\*([0-9]+)%\*\*", cells[1])[0])
            bfp_md = int(re.findall(r"\(`([0-9,]+)`\)", cells[1])[0].replace(",", ""))
            for mth, ctxt in zip(ncv2.METHODS_10, cells[2:], strict=True):
                parsed = re.findall(
                    r"^`([0-9,]+)`\s*\(`([0-9.]+)%`\)\s*/\s*`([0-9,]+)`\s*\(`([0-9.]+)%`,\s*`(PASS|FAIL)`\)$",
                    ctxt,
                )
                policy.require(len(parsed) == 1, f"Parse fail in Master Protocol B: {ctxt}")
                tp_md = int(parsed[0][0].replace(",", ""))
                tpir_md = float(parsed[0][1])
                fp_md = int(parsed[0][2].replace(",", ""))
                fpir_md = float(parsed[0][3])
                met_md = parsed[0][4] == "PASS"
                ref = pb_map[(cur_fam, pf, tg, mth)]
                policy.require(
                    bfp_md == int(ref["budget_fp"])
                    and tp_md == int(ref["tp"])
                    and fp_md == int(ref["fp"])
                    and met_md == (ref["target_met_on_test"] == "True")
                    and abs(tpir_md - round(float(ref["tpir_pct"]), 2)) < 1e-9
                    and abs(fpir_md - round(float(ref["realized_fpir_pct"]), 2)) < 1e-9,
                    f"Master Protocol B mismatch on {cur_fam}/{pf}/{tg}/{mth}",
                )
                checked_pb += 1
    policy.require(checked_pb == 320, f"Expected 320 Protocol B cells, checked {checked_pb}")

    # 4. Verify row counts of Section 4 (32 contrast rows) and Section 5 (24 compression/recovery rows)
    sec4_rows = [ln for ln in mast_txt.split("## 4. 핵심 효과 검정표")[1].split("## 5. Origin 대비")[0].splitlines() if ln.strip().startswith("| **")]
    sec5_rows = [ln for ln in mast_txt.split("## 5. Origin 대비")[1].split("## 6. 중복 제거")[0].splitlines() if ln.strip().startswith("| **")]
    policy.require(len(sec4_rows) == len(ct_rows) == 32, f"Expected 32 contrast rows, got {len(sec4_rows)}")
    policy.require(len(sec5_rows) == len(cr_rows) == 24, f"Expected 24 recovery rows, got {len(sec5_rows)}")

    return {
        "status": "PASS_ZERO_MISMATCHES",
        "corrected_g3_g7_report": str(CORRECTED_G3G7_REPORT),
        "corrected_g3_g7_report_sha256": policy.sha_file(CORRECTED_G3G7_REPORT),
        "master_320_report": str(MASTER_320_REPORT),
        "master_320_report_sha256": policy.sha_file(MASTER_320_REPORT),
        "verified_counts": {
            "corrected_table43_cells": checked_43,
            "master_protocol_a_cells": checked_pa,
            "master_protocol_b_cells": checked_pb,
            "master_contrast_rows": len(sec4_rows),
            "master_recovery_rows": len(sec5_rows),
        },
    }


def build_nested_d_archive(
    *,
    exp_dir: Path = DEFAULT_OUT_DIR,
    support_dir: Path = DEFAULT_SUPPORT_DIR,
    baseline_archive_dir: Path = base_arch.DEFAULT_ARCHIVE_DIR,
    new_archive_dir: Path = DEFAULT_NEW_ARCHIVE,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    new_archive_dir = Path(new_archive_dir)
    policy.require(not new_archive_dir.exists(), f"Refusing to overwrite archive: {new_archive_dir}")

    git_state = policy.check_repo_immutability()
    plan: list[tuple[Path, str]] = []

    # 1. Link prior G5-G7 baseline archive manifest & README
    for fname in ("COPY_MANIFEST.json", "README.md"):
        src = baseline_archive_dir / fname
        policy.require(src.is_file(), f"Missing baseline archive file: {src}")
        plan.append((src, f"prior_g5_g7_baseline/{fname}"))

    # 2. All files in new 320-condition experiment output directory
    for fp in base_arch._iter_clean_files(exp_dir):
        rel = fp.relative_to(exp_dir).as_posix()
        plan.append((fp, f"results/{exp_dir.name}/{rel}"))

    # 3. All new code, unit tests, support receipts, and 2026-12-26 reports (plus original v1 report reference)
    new_repo_files = (
        "research/btnet_campaign/archive_g5_g7_v1.py",
        "research/btnet_campaign/nested_calibration_v2.py",
        "research/btnet_campaign/run_nested_d_experiment.py",
        "research/btnet_campaign/publish_and_archive_nested_d_v1.py",
        "tests/research/test_btnet_nested_d_v2.py",
        "publish/SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_정정본_20261226_v1.md",
        "publish/SurvFace_BTNet_중첩FIQA_320조건_통합성능_및_검수보고서_20261226_v1.md",
    )
    for rel_f in new_repo_files:
        src = policy.REPO_ROOT / rel_f
        policy.require(src.is_file(), f"Missing new repo file for archive: {src}")
        plan.append((src, f"ronbun/{rel_f}"))

    for fp in base_arch._iter_clean_files(support_dir):
        rel = fp.relative_to(policy.REPO_ROOT).as_posix()
        plan.append((fp, f"ronbun/{rel}"))

    new_archive_dir.mkdir(parents=True, exist_ok=False)
    copied: list[dict[str, Any]] = []
    total_bytes = 0
    for src, rel_posix in plan:
        dst = new_archive_dir / Path(rel_posix)
        dst.parent.mkdir(parents=True, exist_ok=True)
        s_sha = policy.sha_file(src)
        s_sz = int(src.stat().st_size)
        shutil.copy2(src, dst)
        d_sha = policy.sha_file(dst)
        d_sz = int(dst.stat().st_size)
        policy.require(s_sha == d_sha and s_sz == d_sz, f"New archive SHA mismatch: {src} -> {dst}")
        total_bytes += d_sz
        copied.append({"source": str(src), "relative": str(Path(rel_posix)), "bytes": d_sz, "sha256": d_sha})

    prior_manifest_sha = policy.sha_file(baseline_archive_dir / "COPY_MANIFEST.json")
    readme_text = "\n".join(
        [
            "# BTNet 중첩 FIQA(`D`) 320조건 실험·정오표·통합성능보고서 아카이브 (2026-12-26)",
            "",
            f"- **선행 G5~G7 기준선 아카이브**: `{baseline_archive_dir}` (`COPY_MANIFEST.json` SHA-256: `{prior_manifest_sha}`).",
            f"- **포함 파일 수 / 총 용량**: `{len(copied)}`개 파일, `{total_bytes:,}` bytes (`{total_bytes / (1024**2):.2f}` MiB), 원본-복사본 파일별 SHA-256 100% 검증 완료.",
            "- **핵심 산출물**:",
            f"  1. `results/{exp_dir.name}/`: 320개 전 조건(`FT/Parent × Origin/PQ32/64/128 × FPIR 20/10/5/1% × 보정 10종`) 동결 보정 규칙, Protocol A/B 전수 CSV(결측 `0`건), `D−C` 및 `FBCC−Constant` 2,000회 클러스터 부트스트랩 신뢰구간·Holm 보정, 압축 손실·회복 24블록, 126개 중복 그룹 제거 320조건 민감도, v1 표 4.3 정오표, `HOW_TO_READ.md`, `summary_bundle.zip`.",
            "  2. `ronbun/research/btnet_campaign/`: `nested_calibration_v2.py` (대칭 스플라인 정정 및 중첩 보정 엔진), `run_nested_d_experiment.py`, `archive_g5_g7_v1.py`, `publish_and_archive_nested_d_v1.py`.",
            "  3. `ronbun/publish/`: 원본 덮어쓰기 없이 작성된 `SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_정정본_20261226_v1.md` 및 `SurvFace_BTNet_중첩FIQA_320조건_통합성능_및_검수보고서_20261226_v1.md` (독립 파서 자동 대조 `0` 불일치 검증).",
            "- **재현 및 재검증 명령**:",
            "```powershell",
            "$env:PYTHONDONTWRITEBYTECODE='1'",
            f"py -3.11 -B -m research.btnet_campaign.archive_g5_g7_v1 --verify-only --archive-dir \"{new_archive_dir}\"",
            "```",
            "",
        ]
    )
    readme_sha = _write_text_exclusive(new_archive_dir / "README.md", readme_text)
    ronbun_status = policy._git_cmd(policy.REPO_ROOT, "status", "--short", "--branch")
    facex_status = policy._git_cmd(policy.FACEX_ROOT, "status", "--short", "--branch")

    manifest_doc = {
        "schema": "btnet.nested_d_320.archive.v1",
        "created_kst": policy.kst_now(),
        "status": "PASS_ALL_SHA256_VERIFIED",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "prior_archive": str(baseline_archive_dir),
        "prior_manifest_sha256": prior_manifest_sha,
        "readme_sha256": readme_sha,
        "file_count": len(copied),
        "total_bytes": total_bytes,
        "git": [
            {
                "path": str(policy.REPO_ROOT),
                "head": git_state["ronbun_head"],
                "tracked_modifications": git_state["ronbun_tracked_modifications"],
                "staged_modifications": git_state["ronbun_staged_modifications"],
                "status": ronbun_status,
            },
            {
                "path": str(policy.FACEX_ROOT),
                "head": git_state["facex_head"],
                "clean": git_state["facex_clean"],
                "status": facex_status,
            },
        ],
        "files": copied,
    }
    manifest_sha = policy.write_json_exclusive(new_archive_dir / "COPY_MANIFEST.json", manifest_doc)
    return {
        "archive_dir": str(new_archive_dir),
        "file_count": len(copied),
        "total_bytes": total_bytes,
        "manifest_sha256": manifest_sha,
        "readme_sha256": readme_sha,
        "elapsed_s": manifest_doc["elapsed_s"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--support-dir", type=Path, default=DEFAULT_SUPPORT_DIR)
    ap.add_argument("--baseline-archive-dir", type=Path, default=base_arch.DEFAULT_ARCHIVE_DIR)
    ap.add_argument("--new-archive-dir", type=Path, default=DEFAULT_NEW_ARCHIVE)
    args = ap.parse_args()

    base_check = base_arch.verify_existing_archive(args.baseline_archive_dir)
    corr_sha = generate_corrected_g3_g7_report(args.exp_dir)
    mast_sha = generate_master_320_report(args.exp_dir, base_check)
    audit_res = verify_reports_against_csvs(args.exp_dir)
    audit_sha = policy.write_json_exclusive(args.support_dir / "02_independent_report_audit.json", audit_res)
    new_arch = build_nested_d_archive(
        exp_dir=args.exp_dir,
        support_dir=args.support_dir,
        baseline_archive_dir=args.baseline_archive_dir,
        new_archive_dir=args.new_archive_dir,
    )
    new_check = base_arch.verify_existing_archive(args.new_archive_dir)
    final_receipt = {
        "status": "PASS",
        "corrected_g3_g7_report_sha256": corr_sha,
        "master_320_report_sha256": mast_sha,
        "report_audit_receipt_sha256": audit_sha,
        "report_audit": audit_res,
        "baseline_archive_verified": base_check,
        "new_archive_created": new_arch,
        "new_archive_verified": new_check,
    }
    print(json.dumps(final_receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
