"""Re-run and permanently save the full 320-condition nested FIQA (D) experiment & Table 4.3 errata audit.

Strictly reuses cached G3/G5 embeddings, CR-FIQA(L) triple-key scores, G2 partitions, and G5-G7 PQ codebooks/scores
without modifying any existing file, retraining any FR model, or tuning any formula/hyperparameter on official test.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from research.btnet_survface.decisions import fp_budget
from research.btnet_survface.design import storage as theoretical_storage
from research.evaluation.cluster_bootstrap import cluster_rate_draws

from . import calibration_pq as cpq
from . import nested_calibration_v2 as ncv2
from . import policy
from .stage5_7_pq_fbcc import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    PROFILES,
    TARGETS,
    _build_dev_gallery_templates,
    _joint_matched_block,
    _load_and_verify_fiqa,
    _read_csv_rows,
    _role_features,
    _verify_emb_manifest,
)

DEFAULT_OUT_DIR = policy.G4_G7_OUT_ROOT / "btnet_g5_g7_nested_d_20261226_v1"
DEFAULT_SUPPORT_DIR = policy.REPO_ROOT / "publish/support/survface_btnet_nested_d_20261226_v1"
BASELINE_G57_DIR = policy.G4_G7_OUT_ROOT / "btnet_g5_g7_pq_fbcc_20261225_v1"
V1_REPORT_PATH = policy.REPO_ROOT / "publish/SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md"


def _write_csv_exclusive(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    for idx, row in enumerate(rows):
        for c in cols:
            val = row.get(c)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                raise ValueError(f"Blank cell forbidden in {path.name} row {idx} col {c}")
    with path.open("x", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())
    return policy.sha_file(path)


def _write_text_exclusive(path: Path, content: str) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    return policy.sha_file(path)


def _audit_v1_report_table43() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare v1 report Section 4.3 against protocol_a_controls_7method.csv & protocol_b_fixed_thresholds.csv."""
    txt = V1_REPORT_PATH.read_text(encoding="utf-8")
    sec43 = txt.split("### 4.3")[1].split("### 4.4")[0]
    pa_rows = _read_csv_rows(BASELINE_G57_DIR / "summary/protocol_a_controls_7method.csv")
    pb_rows = _read_csv_rows(BASELINE_G57_DIR / "summary/protocol_b_fixed_thresholds.csv")

    pa_map = {(r["block"], r["method"]): r for r in pa_rows if int(r["target_fpir_pct"]) == 1}
    pb_map = {
        (r["family"], r["profile"], r["method"]): r
        for r in pb_rows
        if r["subset"] == "official_all" and int(r["target_fpir_pct"]) == 1
    }

    col_order = ("Global-safe", "Constant", "Norm", "Resolution", "Resolution+Norm", "FBCC", "Resolution+FIQA")
    audit_rows: list[dict[str, Any]] = []
    mismatch_count = 0

    for line in sec43.splitlines():
        s = line.strip()
        if not (s.startswith("| **FT /") or s.startswith("| **Parent /")):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        label = cells[0].replace("*", "").strip()
        fam, prof = [p.strip() for p in label.split("/")]
        for mth, cell_txt in zip(col_order, cells[1:], strict=True):
            nums = re.findall(r"`([0-9,]+)`\s*\(`([0-9.]+)%`\)", cell_txt)
            policy.require(len(nums) == 1, f"Failed to parse Table 4.3 cell: {cell_txt}")
            rep_tp = int(nums[0][0].replace(",", ""))
            rep_pct = float(nums[0][1])

            pa = pa_map[(f"{fam}_ctrl7_{prof}_1pct", mth)]
            pb = pb_map[(fam, prof, mth)]
            true_pa_tp = int(pa["tp"])
            true_pa_pct = round(float(pa["tpir_pct"]), 4)
            true_pa_fp = int(pa["fp"])
            pb_tp = int(pb["tp"])
            pb_fp = int(pb["fp"])
            pb_fpir_pct = round(float(pb["realized_fpir_pct"]), 4)

            is_mismatch = rep_tp != true_pa_tp
            copied_from_pb = bool(is_mismatch and rep_tp == pb_tp)
            if is_mismatch:
                mismatch_count += 1

            audit_rows.append(
                {
                    "family": fam,
                    "profile": prof,
                    "target_fpir_pct": 1,
                    "method": mth,
                    "v1_reported_tp": rep_tp,
                    "v1_reported_tpir_2dp": rep_pct,
                    "true_protocol_a_tp": true_pa_tp,
                    "true_protocol_a_tpir_pct": true_pa_pct,
                    "true_protocol_a_tpir_2dp": round(true_pa_pct, 2),
                    "true_protocol_a_matched_fp": true_pa_fp,
                    "protocol_b_tp": pb_tp,
                    "protocol_b_fp": pb_fp,
                    "protocol_b_realized_fpir_pct": pb_fpir_pct,
                    "status": "ERRATA_PROTOCOL_B_CONFLATION" if copied_from_pb else ("MISMATCH" if is_mismatch else "OK"),
                    "tp_correction_delta": true_pa_tp - rep_tp,
                }
            )

    policy.require(len(audit_rows) == 56, f"Expected 56 Table 4.3 cells, parsed {len(audit_rows)}")
    policy.require(mismatch_count == 11, f"Expected 11 Table 4.3 mismatches, found {mismatch_count}")
    summary = {
        "v1_report_path": str(V1_REPORT_PATH),
        "v1_report_sha256": policy.sha_file(V1_REPORT_PATH),
        "cells_audited": len(audit_rows),
        "mismatches_found": mismatch_count,
        "all_mismatches_explained_by_protocol_b_copy": all(
            r["status"] == "ERRATA_PROTOCOL_B_CONFLATION" for r in audit_rows if r["tp_correction_delta"] != 0
        ),
        "mismatched_cells": [r for r in audit_rows if r["tp_correction_delta"] != 0],
    }
    return summary, audit_rows


def _dev_only_structure_selection(
    *,
    fit_rows: list[dict[str, str]],
    kd_rows: list[dict[str, str]],
    kd_labels: np.ndarray,
    dev_data: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Reproduce development-only (fit_trn 521 IDs -> fit_val 223 IDs + Kd 3,000 IDs) structural selection."""
    fit_ids_sorted = sorted({r["source_id"] for r in fit_rows})
    policy.require(len(fit_ids_sorted) == 744, f"Expected 744 fit IDs, got {len(fit_ids_sorted)}")
    rng = np.random.default_rng(8972)
    perm = rng.permutation(len(fit_ids_sorted))
    trn_set = {fit_ids_sorted[i] for i in perm[:521]}
    is_trn = np.array([r["source_id"] in trn_set for r in fit_rows], dtype=bool)
    is_val = ~is_trn

    out: dict[str, Any] = {
        "selection_contract": "dev_only_fit_trn_521_ids_to_fit_val_223_ids_and_Kd_3000_ids",
        "safety_accessed": False,
        "official_test_accessed": False,
        "primary_profile_and_target": "PQ64 @ 1% FPIR",
        "selected_D_structure": "Resolution+Norm+FIQA (log2_res 2-knot spline + raw_norm linear + fiqa_score 2-knot spline)",
        "models": {},
    }

    for fam in ("FT", "Parent"):
        fit_y = np.asarray(dev_data[fam]["scores"]["PQ64"]["fit_u"], dtype=np.float64)
        kd_sc = dev_data[fam]["scores"]["PQ64"]["kd"]
        ff = dev_data[fam]["fit_feat"]
        kf = dev_data[fam]["kd_feat"]

        ff_trn = {k: v[is_trn] for k, v in ff.items()}
        ff_val = {k: v[is_val] for k, v in ff.items()}
        y_trn = fit_y[is_trn]
        y_val = fit_y[is_val]
        val_budget = int(len(y_val) * 1 // 100)

        fam_res = {}
        for mth in ("Resolution+Norm", "Resolution+Norm+FIQA_linear", "Resolution+Norm+FIQA"):
            terms = ncv2.fit_terms_on_fit(ncv2.METHOD_SPECS_V2[mth], ff_trn)
            x_trn = ncv2.build_design_matrix(terms, ff_trn)
            x_val = ncv2.build_design_matrix(terms, ff_val)
            x_kd = ncv2.build_design_matrix(terms, kf)

            yc = float(np.median(y_trn))
            ys = max(float(np.std(y_trn)), 1e-6)
            yn = (y_trn - yc) / ys
            ql = 0.99

            def obj(b: np.ndarray):
                r = yn - x_trn @ b
                loss = np.mean(0.01 * np.logaddexp(0.0, r / 0.01) + (ql - 1.0) * r) + 0.001 * (b[1:] @ b[1:]) / 2.0
                g = -(x_trn.T @ (expit(r / 0.01) + ql - 1.0)) / len(x_trn)
                g[1:] += 0.001 * b[1:]
                return loss, g

            init = np.zeros(x_trn.shape[1], dtype=np.float64)
            init[0] = np.quantile(yn, ql)
            with threadpool_limits(limits=1, user_api="blas"):
                opt = minimize(obj, init, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8})
            beta = opt.x.astype(np.float64)
            tau_val = yc + ys * (x_val @ beta)
            tau_kd = yc + ys * (x_kd @ beta)
            err_val = y_val - tau_val
            val_pinball = float(np.mean(np.maximum(0.99 * err_val, -0.01 * err_val)))
            cut_val, _ = cpq.non_splitting_cutoff(err_val, val_budget)
            kd_tp = int(((kd_sc["true_ranks"] <= 20) & ((kd_sc["true_scores"].astype(np.float64) - tau_kd) >= cut_val)).sum())
            fam_res[mth] = {
                "fit_trn_n": int(is_trn.sum()),
                "fit_val_n": int(is_val.sum()),
                "val_matched_fp": val_budget,
                "val_exact_pinball_loss": round(val_pinball, 8),
                "kd_matched_tp": kd_tp,
                "kd_n": int(len(kd_labels)),
                "kd_matched_tpir_pct": round(100.0 * kd_tp / len(kd_labels), 4),
            }
        out["models"][fam] = fam_res
    return out


def _benchmark_cr_fiqa_l_gpu() -> dict[str, Any]:
    """Measure CR-FIQA(L) architecture inference cost on GTX 1080 Ti without loading pickle weights."""
    from research.fiqa.cr_fiqa import CRFIQABackbone

    ckpt_bytes = int(policy.FIQA_CKPT_PATH.stat().st_size)
    dev = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(dev)
    model = CRFIQABackbone("L").to(dev).eval()
    n_params = int(sum(p.numel() for p in model.parameters()))
    x1 = torch.zeros((1, 3, 112, 112), dtype=torch.float32, device=dev)
    x64 = torch.zeros((64, 3, 112, 112), dtype=torch.float32, device=dev)
    with torch.no_grad():
        for _ in range(8):
            _ = model(x1)
            _ = model(x64)
        torch.cuda.synchronize(dev)
        b1_times = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = model(x1)
            torch.cuda.synchronize(dev)
            b1_times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        for _ in range(16):
            _ = model(x64)
        torch.cuda.synchronize(dev)
        dt64 = time.perf_counter() - t0
    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    del model, x1, x64
    torch.cuda.empty_cache()
    img_per_s = (16 * 64) / dt64
    return {
        "architecture": "CR-FIQA(L) iResNet-100",
        "params": n_params,
        "checkpoint_bytes": ckpt_bytes,
        "checkpoint_mib": round(ckpt_bytes / (1024.0 ** 2), 2),
        "batch1_p50_ms": round(float(np.median(b1_times)), 3),
        "batch1_p95_ms": round(float(np.quantile(b1_times, 0.95)), 3),
        "batch64_img_per_s": round(img_per_s, 2),
        "batch64_ms_per_img": round(1000.0 / img_per_s, 3),
        "peak_allocated_vram_mib": round(peak_mib, 2),
    }


def _build_how_to_read_md() -> str:
    return """# BTNet SurvFace–PQ–중첩 FIQA(D) 320조건 통합 결과 해석 안내 (`HOW_TO_READ.md`)

## 1. 연구 질문과 비교 조건
- **핵심 연구 질문**: 해상도(`log2(max(w,h))`)와 정규화 전 특징 노름(`raw_norm`)을 이미 활용했을 때(`C. Resolution+Norm`), 외부 얼굴 품질 모델 `CR-FIQA(L)`(`D. Resolution+Norm+FIQA`)이 추가적인 1:N 오픈셋 식별 성능(`TPIR@20`) 개선을 제공하는가?
- **실험 격자 (총 320개 조건, 빈 항목 0건)**:
  - 모델 2종: `FT` (BTNet SurvFace 미세조정 고정 가중치) vs `Parent` (BTNet MS1MV3 사전학습 고정 가중치)
  - 갤러리 표현 4종: `Origin` (`512D float32` 코사인) vs `PQ32`, `PQ64`, `PQ128` (`M ∈ {32, 64, 128}`, `8-bit` 비대칭 거리 `negative_squared_l2_adc`, 코드북은 개발 `P` 51,620장 단독 학습)
  - 목표 FPIR 4종: `20%`, `10%`, `5%`, `1%`
  - 보정 방법 10종:
    1. `Global-safe`: `max(fit_cut, safety_cut)` 단일 전역 안전 임계값
    2. `Constant` (**A**): 절편만 사용하는 평활 분위수 회귀 + `safety` 오프셋
    3. `Norm`: `raw_norm` 2-knot 스플라인
    4. `Resolution`: `log2_res` 2-knot 스플라인
    5. `Resolution+Norm` (**C**): `log2_res` 2-knot 스플라인 + `raw_norm` 선형
    6. `FBCC` (**B**): `fiqa_score` 2-knot 스플라인
    7. `Resolution+FIQA`: 기존 G5~G7 위치 의존 순서(`fiqa_score` 스플라인 + `log2_res` 선형; 하위 호환 및 손실 정량화용 보존)
    8. `Resolution_spline+FIQA_spline`: **정정 대칭 기저**(`log2_res` 스플라인 + `fiqa_score` 스플라인; `Resolution`과 `FBCC`를 동시에 중첩)
    9. `Resolution+Norm+FIQA_linear` (`D_lin`): 보조 절제(`C` + 선형 `fiqa_score`)
    10. `Resolution+Norm+FIQA` (**D**, 주 결합 방법): 개발셋(`fit_trn→fit_val` 핀볼 손실)에서 사전 확정된 중첩 가법 스플라인(`C` + `fiqa_score` 2-knot 스플라인; FIQA 항 제거 시 `C`, 해상도·노름 상수 시 `B`와 `< 1e-12` 일치)

## 2. 데이터 분할 및 평가 프로토콜 구분 (Protocol A vs Protocol B)
- **개발 분할 (`5,315 ID / 220,281장`, 격리 `4 ID / 607장` 배제)**: `P` (`51,620장`, PQ 코드북 학습), `Gd` (`3,000 ID / 61,433장`, 개발 갤러리), `Kd` (`3,000 ID / 62,545장`, 개발 등록 질의), `fit` (`744 ID / 33,754장`, 분위수 회귀 적합), `safety` (`320 ID / 10,929장`, 단방향 오프셋 보정).
- **공식 시험셋 (`242,453장`)**: `G` (`3,000 ID / 60,294장`), `K` (`3,000 ID / 60,423장`), `U` (`121,736장`: 명목 프록시 ID `2,319명` + 익명 distractor `28,476장`).
- **Protocol B (`protocol_b_full_320.csv`, 운영 고정 임계값)**: 개발셋(`fit`+`safety`)에서만 추정한 동결 규칙 $\\hat{\\tau}(x)$를 공식 시험셋에 1회 직접 적용한다. 방법마다 실현 오탐 건수(`fp`)와 `realized_fpir_pct`가 다르므로, **오탐이 더 많은 방법의 TPIR 상승을 성능 개선으로 해석하면 안 된다**. `target_met_on_test`는 반올림 전 `100 * fp <= target_pct * 121,736` 기준이다.
- **Protocol A (`protocol_a_full_320.csv`, 동일 오탐 ROC 진단)**: 잔차 $u = s - \\hat{\\tau}(x)$에서 동점 비분할(`non_splitting_cutoff`) 공통 오탐 예산(`@20%: 24,347`, `@10%: 12,173`, `@5%: 6,086`, `@1%: 1,217`)을 강제 일치시킨 순수 순위화 품질 비교다.

## 3. 지표 정의, 실패 분해 및 불확실성 읽는 법
- **`TPIR@20` (%)**: 정답 갤러리 ID가 Top-20 안에 포함(`1 <= true_rank <= 20`)되고 동시에 정답 템플릿 점수가 임계값을 통과(`true_score >= tau`)한 비율(`tp / 60,423 * 100`). 항상 `tp + rank_fail + threshold_fail == 60,423` 항등식이 성립한다.
- **신뢰구간 및 다중비교**:
  - `TPIR` 및 방법 간 차이(`D - C`, `B - A` 등): 등록 질의 `K`의 `3,000`개 인물 ID 클러스터 대응 다항 부트스트랩(`B = 2,000, seed = 8972`) 95% 백분위 신뢰구간 및 Holm–Bonferroni 보정 p-값(`p_holm_primary2`: 사전 지정 주 비교 `FT/Parent PQ64 @1%` 2건; `p_holm_all32`: 전체 32건).
  - `FPIR` 신뢰구간: 이미지 독립 가정 참고치(`fpir_wilson95_*`)와 `U` 내 식별 가능한 `2,319`개 프록시 ID + `28,476`개 익명 단건 클러스터(`총 30,795 클러스터`) 부트스트랩(`fpir_u_proxy_cluster95_*`)을 병기한다. 익명 `28,476장`의 실제 인물 군집은 원천 데이터에서 확인 불가하므로 이미지 수준 한계가 남는다.

## 4. 해석 한계 및 권장 읽기 순서
- **탐색적 분석(Exploratory) 지위**: 이미 G3~G7 공식 시험 결과를 확인한 후 수행한 재평가이므로 모든 시험셋 비교는 탐색적 분석이다.
- **인과 단정 금지**: `FT`의 Protocol B 목표 초과(`160/160` 미충족)는 `fit/safety`의 잠재적 FR 학습 노출 가능성(`U6`)과 `training_set → Test_Set` 카메라·배경 도메인 이동이 교란되어 있으므로 단일 원인으로 단정하지 않는다. 또한 모든 보정은 경험적 안전 오프셋이며 수학적 유한표본 보장(`formal_fpir_guarantee = False`)을 주장하지 않는다.
- **원본 보존 정책(`KEEP_RAW_RESULTS`)**: 요약본(`summary/` 및 `summary_bundle.zip`)만으로 320조건 전 표·신뢰구간·상호작용·중복 민감도·비용 비교를 완전 재확인할 수 있으나, 개별 질의(182,159건) 임계값 배열 재분석은 `KEEP_RAW_RESULTS=True`일 때 생성되는 `raw/*.npz`가 필요하다.
- **권장 읽기 순서**: `HOW_TO_READ.md` → `summary.json` → `key_contrasts_and_interactions.csv` → `protocol_a_full_320.csv` → `protocol_b_full_320.csv` → `compression_loss_and_recovery_24.csv` → `report_v1_table43_errata.csv` → `dedup_sensitivity_320.csv` → `cost_and_storage_summary.csv`.
"""


def run_experiment(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    support_dir: Path = DEFAULT_SUPPORT_DIR,
    keep_raw_results: bool = True,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    began_kst = policy.kst_now()
    out_dir = Path(out_dir)
    support_dir = Path(support_dir)
    policy.require(not out_dir.exists(), f"Refusing to overwrite existing out_dir: {out_dir}")
    policy.require(not support_dir.exists(), f"Refusing to overwrite existing support_dir: {support_dir}")
    policy.require(torch.cuda.is_available(), "CUDA GPU (GTX 1080 Ti) required for verified execution")

    device_name = torch.cuda.get_device_name(0)
    free_f_bytes = shutil.disk_usage(out_dir.anchor).free
    policy.require(free_f_bytes >= 5 * (1024 ** 3), f"Insufficient free space on {out_dir.anchor}: {free_f_bytes}")

    git_state = policy.check_repo_immutability()
    errata_summary, errata_rows = _audit_v1_report_table43()
    fiqa_bench = _benchmark_cr_fiqa_l_gpu()
    fiqa_lookup = _load_and_verify_fiqa()

    # Load G2 rosters (quarantine never loaded)
    gd_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/Gd.csv")
    kd_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/Kd.csv")
    fit_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/fit.csv")
    saf_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/safety.csv")
    k_rows = _read_csv_rows(policy.G2_RUN_DIR / "official/K.csv")
    u_rows = _read_csv_rows(policy.G2_RUN_DIR / "official/U.csv")

    k_nondup = np.array([r["repeated_in_full_source"] == "0" for r in k_rows], dtype=bool)
    u_nondup = np.array([r["repeated_in_full_source"] == "0" for r in u_rows], dtype=bool)
    policy.require(int(k_nondup.sum()) == 60295 and int(u_nondup.sum()) == 121518, "Duplicate mask count drift")

    k_ids = np.array([r["source_id"] for r in k_rows], dtype=str)
    k_ids_dedup = k_ids[k_nondup]
    saf_ids = np.array([r["source_id"] for r in saf_rows], dtype=str)
    u_cluster_ids = np.array(
        [
            f"named:{r['source_id']}"
            if r["source_id"].strip() and not r["source_id"].startswith("unmated")
            else f"anon:{idx}"
            for idx, r in enumerate(u_rows)
        ],
        dtype=str,
    )
    policy.require(len(set(u_cluster_ids)) == 30795, "Expected 30,795 U proxy+singleton clusters")
    k_branches = np.array([int(r["branch"]) for r in k_rows], dtype=np.int32)
    u_branches = np.array([int(r["branch"]) for r in u_rows], dtype=np.int32)

    fam_paths = {
        "FT": {
            "dev_emb": policy.G4_G7_OUT_ROOT / "btnet_g5_ft_dev_emb_20261225_v1",
            "test_emb": policy.G3_OUT_ROOT / "btnet_g3a_ft_official_emb_20261225_v3",
            "legacy_rules": BASELINE_G57_DIR / "frozen_rules/FT_frozen_rules.json",
        },
        "Parent": {
            "dev_emb": policy.G4_G7_OUT_ROOT / "btnet_g5_parent_dev_emb_20261225_v1",
            "test_emb": policy.G3_OUT_ROOT / "btnet_g3b_parent_official_emb_20261225_v1",
            "legacy_rules": BASELINE_G57_DIR / "frozen_rules/Parent_frozen_rules.json",
        },
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    sum_dir = out_dir / "summary"
    rules_dir = out_dir / "frozen_rules"
    err_dir = out_dir / "errata"
    dev_sel_dir = out_dir / "dev_selection"
    for d in (sum_dir, rules_dir, err_dir, dev_sel_dir):
        d.mkdir(parents=True, exist_ok=False)

    # 1. Compute dev retrieval scores & covariates (strictly before loading official test scores)
    dev_data: dict[str, dict[str, Any]] = {}
    kd_labels_shared: np.ndarray | None = None

    for fam, pcfg in fam_paths.items():
        _verify_emb_manifest(pcfg["dev_emb"], fam, "dev")
        _verify_emb_manifest(pcfg["test_emb"], fam, "official")

        gd_unit, gd_id_map = _build_dev_gallery_templates(
            np.load(pcfg["dev_emb"] / "Gd_raw.npy"),
            gd_rows,
            np.load(pcfg["dev_emb"] / "Gd_branch_order.npy"),
        )
        kd_labels = np.array([gd_id_map[r["source_id"]] for r in kd_rows], dtype=np.int64)
        kd_labels_shared = kd_labels

        kd_unit = F.normalize(torch.from_numpy(np.load(pcfg["dev_emb"] / "Kd_raw.npy")), dim=1).numpy().astype(np.float32)
        fit_unit = F.normalize(torch.from_numpy(np.load(pcfg["dev_emb"] / "fit_raw.npy")), dim=1).numpy().astype(np.float32)
        saf_unit = F.normalize(torch.from_numpy(np.load(pcfg["dev_emb"] / "safety_raw.npy")), dim=1).numpy().astype(np.float32)

        kd_feat = _role_features(kd_rows, np.load(pcfg["dev_emb"] / "Kd_raw_norm.npy"), fiqa_lookup)
        fit_feat = _role_features(fit_rows, np.load(pcfg["dev_emb"] / "fit_raw_norm.npy"), fiqa_lookup)
        saf_feat = _role_features(saf_rows, np.load(pcfg["dev_emb"] / "safety_raw_norm.npy"), fiqa_lookup)

        sc_by_prof: dict[str, dict[str, Any]] = {
            "Origin": {
                "fit_u": cpq.search_origin_a1b(fit_unit, gd_unit)["u_max"],
                "saf_u": cpq.search_origin_a1b(saf_unit, gd_unit)["u_max"],
                "kd": cpq.search_origin_a1b(kd_unit, gd_unit, query_labels=kd_labels),
            }
        }
        for m_sub in (32, 64, 128):
            pf = f"PQ{m_sub}"
            cents = np.load(BASELINE_G57_DIR / f"raw/{fam}/{pf}_centroids.npy")
            gd_codes = np.load(BASELINE_G57_DIR / f"raw/{fam}/{pf}_gd_codes.npy")
            sc_by_prof[pf] = {
                "fit_u": ncv2.fast_adc_top1(fit_unit, cents, gd_codes),
                "saf_u": ncv2.fast_adc_top1(saf_unit, cents, gd_codes),
                "kd": ncv2.fast_adc_mated(kd_unit, cents, gd_codes, kd_labels),
            }
        dev_data[fam] = {
            "kd_labels": kd_labels,
            "kd_feat": kd_feat,
            "fit_feat": fit_feat,
            "saf_feat": saf_feat,
            "scores": sc_by_prof,
        }

    assert kd_labels_shared is not None
    dev_sel_doc = _dev_only_structure_selection(
        fit_rows=fit_rows, kd_rows=kd_rows, kd_labels=kd_labels_shared, dev_data=dev_data
    )
    dev_sel_sha = policy.write_json_exclusive(dev_sel_dir / "dev_structure_selection_pq64_1pct.json", dev_sel_doc)

    # 2. Fit all 320 rules on dev (fit + safety), verify 134 legacy rules (< 1e-12) & fairness, then SEAL frozen rules
    rules_db: dict[tuple[str, str, int, str], ncv2.NestedFrozenRule] = {}
    kd_diag_rows: list[dict[str, Any]] = []
    fairness_audits: dict[str, Any] = {}
    safety_id_conc: dict[str, Any] = {}
    legacy_checked = 0
    max_legacy_beta_diff = 0.0
    max_legacy_offset_diff = 0.0
    max_legacy_tau_diff = 0.0
    frozen_rule_shas: dict[str, str] = {}

    for fam, pcfg in fam_paths.items():
        dd = dev_data[fam]
        legacy_doc = policy.read_json(pcfg["legacy_rules"])["rules"]
        fam_payload: dict[str, dict[str, dict[str, Any]]] = {}

        for pf in PROFILES:
            space = "cosine" if pf == "Origin" else "negative_squared_l2_adc"
            fit_u = dd["scores"][pf]["fit_u"]
            saf_u = dd["scores"][pf]["saf_u"]
            kd_sc = dd["scores"][pf]["kd"]
            kd_rf_base = int((kd_sc["true_ranks"] > 20).sum())
            fam_payload[pf] = {}

            for tg in TARGETS:
                cell_rules: dict[str, ncv2.NestedFrozenRule] = {}
                for mth in ncv2.METHODS_10:
                    rule = ncv2.fit_nested_threshold_rule(
                        model=fam,
                        profile=pf,
                        score_space=space,
                        method=mth,
                        target_pct=tg,
                        fit_scores=fit_u,
                        fit_features=dd["fit_feat"],
                        safety_scores=saf_u,
                        safety_features=dd["saf_feat"],
                    )
                    cell_rules[mth] = rule
                    rules_db[(fam, pf, tg, mth)] = rule

                    # Legacy 134-rule parity check
                    if mth in legacy_doc.get(pf, {}).get(str(tg), {}):
                        ld = legacy_doc[pf][str(tg)][mth]
                        lo = cpq.FrozenRule(**{k: tuple(v) if isinstance(v, list) else v for k, v in ld.items()})
                        b_diff = (
                            float(np.max(np.abs(np.asarray(rule.coefficients) - np.asarray(lo.coefficients))))
                            if rule.coefficients
                            else 0.0
                        )
                        o_diff = abs(float(rule.safety_offset) - float(lo.safety_offset))
                        t_diff = float(
                            np.max(np.abs(ncv2.predict_nested_rule(rule, dd["saf_feat"]) - cpq.predict_rule(lo, dd["saf_feat"])))
                        )
                        max_legacy_beta_diff = max(max_legacy_beta_diff, b_diff)
                        max_legacy_offset_diff = max(max_legacy_offset_diff, o_diff)
                        max_legacy_tau_diff = max(max_legacy_tau_diff, t_diff)
                        policy.require(
                            b_diff < 1e-12 and o_diff < 1e-12 and t_diff < 1e-12,
                            f"Legacy rule parity failed for {fam}/{pf}/{tg}/{mth}: {b_diff}, {o_diff}, {t_diff}",
                        )
                        legacy_checked += 1

                    # Kd dev diagnostic
                    kd_tau = ncv2.predict_nested_rule(rule, dd["kd_feat"])
                    kd_ok = (kd_sc["true_ranks"] <= 20) & (kd_sc["true_scores"].astype(np.float64) >= kd_tau)
                    kd_tp = int(kd_ok.sum())
                    kd_tf = int(((kd_sc["true_ranks"] <= 20) & (~kd_ok)).sum())
                    policy.require(kd_tp + kd_rf_base + kd_tf == len(dd["kd_labels"]), "Kd failure identity broken")

                    saf_tau = ncv2.predict_nested_rule(rule, dd["saf_feat"])
                    saf_mask = saf_u.astype(np.float64) >= saf_tau
                    if tg == 1 and pf in ("Origin", "PQ64") and mth in ncv2.METHODS_ABCD:
                        cnt = Counter(saf_ids[saf_mask])
                        safety_id_conc[f"{fam}_{pf}_{mth}"] = {
                            "safety_fp": int(saf_mask.sum()),
                            "unique_ids": len(cnt),
                            "top1_id_fp": int(cnt.most_common(1)[0][1]) if cnt else 0,
                            "top5_share_pct": round(
                                100.0 * sum(v for _, v in cnt.most_common(5)) / max(1, int(saf_mask.sum())), 2
                            ),
                        }

                    kd_diag_rows.append(
                        {
                            "family": fam,
                            "profile": pf,
                            "target_fpir_pct": tg,
                            "method": mth,
                            "kd_tp": kd_tp,
                            "kd_n": len(dd["kd_labels"]),
                            "kd_tpir_pct": round(100.0 * kd_tp / len(dd["kd_labels"]), 4),
                            "kd_rank_fail": kd_rf_base,
                            "kd_threshold_fail": kd_tf,
                            "safety_fp_before": rule.safety_fp_before_offset,
                            "safety_fp_after": rule.safety_fp,
                            "safety_n": rule.safety_non_mated_count,
                            "safety_fpir_pct": round(100.0 * rule.safety_realized_fpir, 4),
                            "safety_offset": round(rule.safety_offset, 8),
                            "safety_target_met": rule.safety_target_met,
                        }
                    )

                fairness_audits[f"{fam}_{pf}_{tg}"] = ncv2.audit_method_fairness(
                    cell_rules, dd["fit_feat"], dd["saf_feat"]
                )
                fam_payload[pf][str(tg)] = {m: r.as_dict() for m, r in cell_rules.items()}

        frozen_rule_shas[fam] = policy.write_json_exclusive(
            rules_dir / f"{fam}_nested_160_rules.json",
            {
                "schema": "btnet-campaign.nested-frozen-rules.v2",
                "family": fam,
                "rule_count": 160,
                "sealed_before_test_eval": True,
                "formal_fpir_guarantee": False,
                "threshold_fit_on_test": False,
                "rules": fam_payload,
            },
        )

    policy.require(legacy_checked == 134, f"Expected 134 legacy frozen rules, checked {legacy_checked}")

    # 3. Official Test Evaluation (Exploratory re-evaluation of frozen 320 rules)
    test_k_scores: dict[tuple[str, str], np.ndarray] = {}
    test_k_ranks: dict[tuple[str, str], np.ndarray] = {}
    test_u_max: dict[tuple[str, str], np.ndarray] = {}
    test_k_taus: dict[tuple[str, str, int, str], np.ndarray] = {}
    test_u_taus: dict[tuple[str, str, int, str], np.ndarray] = {}
    cpu_predict_latency: dict[str, Any] = {}

    for fam, pcfg in fam_paths.items():
        kf = _role_features(k_rows, np.load(pcfg["test_emb"] / "K_raw_norm.npy"), fiqa_lookup)
        uf = _role_features(u_rows, np.load(pcfg["test_emb"] / "U_raw_norm.npy"), fiqa_lookup)
        for pf in PROFILES:
            test_k_scores[(fam, pf)] = np.load(BASELINE_G57_DIR / f"raw/{fam}/test_{pf}_k_scores.npy")
            test_k_ranks[(fam, pf)] = np.load(BASELINE_G57_DIR / f"raw/{fam}/test_{pf}_k_ranks.npy")
            test_u_max[(fam, pf)] = np.load(BASELINE_G57_DIR / f"raw/{fam}/test_{pf}_u_max.npy")
            for tg in TARGETS:
                for mth in ncv2.METHODS_10:
                    rule = rules_db[(fam, pf, tg, mth)]
                    tk = ncv2.predict_nested_rule(rule, kf)
                    tu = ncv2.predict_nested_rule(rule, uf)
                    test_k_taus[(fam, pf, tg, mth)] = tk
                    test_u_taus[(fam, pf, tg, mth)] = tu
        if fam == "FT":
            for mth in ncv2.METHODS_ABCD:
                rb = rules_db[("FT", "PQ64", 1, mth)]
                t0 = time.perf_counter()
                for _ in range(5):
                    _ = ncv2.predict_nested_rule(rb, kf)
                    _ = ncv2.predict_nested_rule(rb, uf)
                dt = (time.perf_counter() - t0) / 5.0
                cpu_predict_latency[mth] = {
                    "total_182159_ms": round(dt * 1000.0, 3),
                    "us_per_query": round(dt * 1e6 / 182159.0, 4),
                }

    # 3A. Protocol B across all 320 conditions (with K-cluster TPIR CI & U-proxy-cluster FPIR CI)
    pb_temp: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for fam in ("FT", "Parent"):
        for pf in PROFILES:
            ks = test_k_scores[(fam, pf)]
            kr = test_k_ranks[(fam, pf)]
            us = test_u_max[(fam, pf)]
            t20 = kr <= 20
            for tg in TARGETS:
                k_ev_mat = np.column_stack(
                    [(t20 & (ks.astype(np.float64) >= test_k_taus[(fam, pf, tg, m)])).astype(np.int8) for m in ncv2.METHODS_10]
                )
                u_ev_mat = np.column_stack(
                    [(us.astype(np.float64) >= test_u_taus[(fam, pf, tg, m)]).astype(np.int8) for m in ncv2.METHODS_10]
                )
                k_draws = cluster_rate_draws(k_ids, k_ev_mat, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
                u_draws = cluster_rate_draws(u_cluster_ids, u_ev_mat, resamples=1000, seed=BOOTSTRAP_SEED)

                for idx_m, mth in enumerate(ncv2.METHODS_10):
                    rule = rules_db[(fam, pf, tg, mth)]
                    ka = k_ev_mat[:, idx_m].astype(bool)
                    ua = u_ev_mat[:, idx_m].astype(bool)
                    tp = int(ka.sum())
                    fp = int(ua.sum())
                    rf = int((~t20).sum())
                    tf = int((t20 & (~ka)).sum())
                    policy.require(tp + rf + tf == len(ks), "Protocol B identity broken")
                    w_lo, w_hi = cpq.wilson_ci95(fp, len(us))
                    kc_lo, kc_hi = (100.0 * float(v) for v in np.quantile(k_draws[:, idx_m], [0.025, 0.975]))
                    uc_lo, uc_hi = (100.0 * float(v) for v in np.quantile(u_draws[:, idx_m], [0.025, 0.975]))
                    pb_temp[(fam, pf, tg, mth)] = {
                        "analysis_status": "exploratory_official_test_reuse",
                        "protocol": "B_frozen",
                        "family": fam,
                        "profile": pf,
                        "score_space": rule.score_space,
                        "target_fpir_pct": tg,
                        "method": mth,
                        "tp": tp,
                        "n_k": len(ks),
                        "tpir_pct": round(100.0 * tp / len(ks), 4),
                        "tpir_ci95_low_pct": round(kc_lo, 4),
                        "tpir_ci95_high_pct": round(kc_hi, 4),
                        "fp": fp,
                        "budget_fp": fp_budget(len(us), tg),
                        "n_u": len(us),
                        "realized_fpir_pct": round(100.0 * fp / len(us), 4),
                        "fpir_wilson95_low_pct": round(w_lo, 4),
                        "fpir_wilson95_high_pct": round(w_hi, 4),
                        "fpir_u_proxy_cluster95_low_pct": round(uc_lo, 4),
                        "fpir_u_proxy_cluster95_high_pct": round(uc_hi, 4),
                        "target_met_on_test": bool(fp * 100 <= tg * len(us)),
                        "fpir_excess_pp": round(100.0 * fp / len(us) - tg, 4),
                        "rank_fail": rf,
                        "threshold_fail": tf,
                        "safety_fp_before": rule.safety_fp_before_offset,
                        "safety_fp_after": rule.safety_fp,
                        "safety_offset": round(rule.safety_offset, 8),
                        "formal_fpir_guarantee": False,
                    }

    protocol_b_rows: list[dict[str, Any]] = []
    for fam in ("FT", "Parent"):
        for pf in PROFILES:
            for tg in TARGETS:
                const_tp = pb_temp[(fam, pf, tg, "Constant")]["tp"]
                for mth in ncv2.METHODS_10:
                    row = dict(pb_temp[(fam, pf, tg, mth)])
                    orig_tp = pb_temp[(fam, "Origin", tg, mth)]["tp"]
                    row["delta_vs_constant_tp"] = row["tp"] - const_tp
                    row["delta_vs_constant_pp"] = round(100.0 * (row["tp"] - const_tp) / row["n_k"], 4)
                    row["origin_loss_same_method_tp"] = row["tp"] - orig_tp
                    row["origin_loss_same_method_pp"] = round(100.0 * (row["tp"] - orig_tp) / row["n_k"], 4)
                    protocol_b_rows.append(row)

    # 3B. Protocol A across all 320 conditions + 32 contrast rows + 320 branch rows (@1%)
    pa_temp: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    contrast_rows: list[dict[str, Any]] = []
    branch_rows_1pct: list[dict[str, Any]] = []
    idx_of = {m: i for i, m in enumerate(ncv2.METHODS_10)}

    for fam in ("FT", "Parent"):
        for pf in PROFILES:
            ks = test_k_scores[(fam, pf)].astype(np.float64)
            kr = test_k_ranks[(fam, pf)]
            us = test_u_max[(fam, pf)].astype(np.float64)
            space = "cosine" if pf == "Origin" else "negative_squared_l2_adc"

            for tg in TARGETS:
                entries = {
                    m: {
                        "k_res": ks - test_k_taus[(fam, pf, tg, m)],
                        "u_res": us - test_u_taus[(fam, pf, tg, m)],
                        "k_ranks": kr,
                    }
                    for m in ncv2.METHODS_10
                }
                blk = _joint_matched_block(block_name=f"{fam}_{pf}_{tg}", target_pct=tg, entries=entries, k_ids=k_ids)
                cnd = blk["conditions"]
                ev = blk["_events"]
                ev_mat = np.column_stack([ev[m].astype(np.int8) for m in ncv2.METHODS_10])
                draws = cluster_rate_draws(k_ids, ev_mat, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)

                for idx_m, mth in enumerate(ncv2.METHODS_10):
                    c_lo, c_hi = (100.0 * float(v) for v in np.quantile(draws[:, idx_m], [0.025, 0.975]))
                    diff_const = draws[:, idx_m] - draws[:, idx_of["Constant"]]
                    dc_lo, dc_hi = (100.0 * float(v) for v in np.quantile(diff_const, [0.025, 0.975]))
                    dtp_c = cnd[mth]["tp"] - cnd["Constant"]["tp"]
                    pa_temp[(fam, pf, tg, mth)] = {
                        "analysis_status": "exploratory_official_test_reuse",
                        "protocol": "A_matched_fp",
                        "family": fam,
                        "profile": pf,
                        "score_space": space,
                        "target_fpir_pct": tg,
                        "method": mth,
                        "tp": cnd[mth]["tp"],
                        "n_k": len(ks),
                        "tpir_pct": round(cnd[mth]["tpir_pct"], 4),
                        "tpir_ci95_low_pct": round(c_lo, 4),
                        "tpir_ci95_high_pct": round(c_hi, 4),
                        "matched_fp": blk["matched_fp"],
                        "requested_fp": blk["requested_fp"],
                        "n_u": len(us),
                        "realized_fpir_pct": round(cnd[mth]["realized_fpir_pct"], 4),
                        "tie_adjusted": blk["tie_adjusted"],
                        "boundary_ties_u": cnd[mth]["boundary_ties_u"],
                        "rank_fail": cnd[mth]["rank_fail"],
                        "threshold_fail": cnd[mth]["threshold_fail"],
                        "delta_vs_constant_tp": dtp_c,
                        "delta_vs_constant_pp": round(100.0 * dtp_c / len(ks), 4),
                        "delta_vs_constant_ci95_low_pp": round(dc_lo, 4),
                        "delta_vs_constant_ci95_high_pp": round(dc_hi, 4),
                    }

                def _pstat(ref_m: str, cand_m: str) -> dict[str, Any]:
                    ir, ic = idx_of[ref_m], idx_of[cand_m]
                    return ncv2.paired_cluster_diff_summary(
                        draws[:, ic] - draws[:, ir],
                        cnd[cand_m]["tp"] - cnd[ref_m]["tp"],
                        len(ks),
                        ev[ref_m],
                        ev[cand_m],
                        k_ids,
                    )

                dc = _pstat("Resolution+Norm", "Resolution+Norm+FIQA")
                dlinc = _pstat("Resolution+Norm", "Resolution+Norm+FIQA_linear")
                ba = _pstat("Constant", "FBCC")
                ca = _pstat("Constant", "Resolution+Norm")
                da = _pstat("Constant", "Resolution+Norm+FIQA")
                rffix = _pstat("Resolution+FIQA", "Resolution_spline+FIQA_spline")

                contrast_rows.append(
                    {
                        "analysis_status": "exploratory_official_test_reuse",
                        "family": fam,
                        "profile": pf,
                        "target_fpir_pct": tg,
                        "is_primary_endpoint": bool(pf == "PQ64" and tg == 1),
                        "matched_fp": blk["matched_fp"],
                        "realized_fpir_pct": round(cnd["Constant"]["realized_fpir_pct"], 4),
                        "A_Constant_tp": cnd["Constant"]["tp"],
                        "B_FBCC_tp": cnd["FBCC"]["tp"],
                        "C_ResNorm_tp": cnd["Resolution+Norm"]["tp"],
                        "D_ResNormFIQA_tp": cnd["Resolution+Norm+FIQA"]["tp"],
                        "Dlin_ResNormFIQAlin_tp": cnd["Resolution+Norm+FIQA_linear"]["tp"],
                        "D_minus_C_tp": dc["delta_tp"],
                        "D_minus_C_pp": round(dc["delta_pp"], 4),
                        "D_minus_C_ci95_low_pp": round(dc["ci95_low_pp"], 4),
                        "D_minus_C_ci95_high_pp": round(dc["ci95_high_pp"], 4),
                        "D_minus_C_ci95_excludes_0": dc["ci95_excludes_0"],
                        "D_minus_C_gained_queries": dc["gained_queries"],
                        "D_minus_C_lost_queries": dc["lost_queries"],
                        "D_minus_C_improved_ids": dc["improved_ids"],
                        "D_minus_C_worsened_ids": dc["worsened_ids"],
                        "D_minus_C_p_two_sided": round(dc["p_two_sided"], 5),
                        "Dlin_minus_C_tp": dlinc["delta_tp"],
                        "Dlin_minus_C_pp": round(dlinc["delta_pp"], 4),
                        "Dlin_minus_C_ci95_low_pp": round(dlinc["ci95_low_pp"], 4),
                        "Dlin_minus_C_ci95_high_pp": round(dlinc["ci95_high_pp"], 4),
                        "B_minus_A_tp": ba["delta_tp"],
                        "B_minus_A_pp": round(ba["delta_pp"], 4),
                        "B_minus_A_ci95_low_pp": round(ba["ci95_low_pp"], 4),
                        "B_minus_A_ci95_high_pp": round(ba["ci95_high_pp"], 4),
                        "B_minus_A_ci95_excludes_0": ba["ci95_excludes_0"],
                        "C_minus_A_tp": ca["delta_tp"],
                        "C_minus_A_pp": round(ca["delta_pp"], 4),
                        "C_minus_A_ci95_low_pp": round(ca["ci95_low_pp"], 4),
                        "C_minus_A_ci95_high_pp": round(ca["ci95_high_pp"], 4),
                        "D_minus_A_tp": da["delta_tp"],
                        "D_minus_A_pp": round(da["delta_pp"], 4),
                        "D_minus_A_ci95_low_pp": round(da["ci95_low_pp"], 4),
                        "D_minus_A_ci95_high_pp": round(da["ci95_high_pp"], 4),
                        "ResSplineFIQASpline_minus_LegacyResFIQA_tp": rffix["delta_tp"],
                        "ResSplineFIQASpline_minus_LegacyResFIQA_pp": round(rffix["delta_pp"], 4),
                        "ResSplineFIQASpline_minus_LegacyResFIQA_ci95_low_pp": round(rffix["ci95_low_pp"], 4),
                        "ResSplineFIQASpline_minus_LegacyResFIQA_ci95_high_pp": round(rffix["ci95_high_pp"], 4),
                    }
                )

                if tg == 1:
                    for br in (112, 28, 14, 7):
                        km = k_branches == br
                        um = u_branches == br
                        kn, un = int(km.sum()), int(um.sum())
                        t20_br = int((kr[km] <= 20).sum())
                        for mth in ncv2.METHODS_10:
                            ua_a = entries[mth]["u_res"] >= cnd[mth]["residual_offset"]
                            tp_a = int(ev[mth][km].sum())
                            fp_a = int(ua_a[um].sum())
                            ka_b = (kr[km] <= 20) & (ks[km] >= test_k_taus[(fam, pf, 1, mth)][km])
                            ua_b = us[um] >= test_u_taus[(fam, pf, 1, mth)][um]
                            tp_b = int(ka_b.sum())
                            fp_b = int(ua_b.sum())
                            branch_rows_1pct.append(
                                {
                                    "family": fam,
                                    "profile": pf,
                                    "target_fpir_pct": 1,
                                    "branch": br,
                                    "method": mth,
                                    "k_n": kn,
                                    "u_n": un,
                                    "top20_hits": t20_br,
                                    "proto_a_tp": tp_a,
                                    "proto_a_tpir_pct": round(100.0 * tp_a / max(1, kn), 4),
                                    "proto_a_fp": fp_a,
                                    "proto_a_fpir_pct": round(100.0 * fp_a / max(1, un), 4),
                                    "proto_b_tp": tp_b,
                                    "proto_b_tpir_pct": round(100.0 * tp_b / max(1, kn), 4),
                                    "proto_b_fp": fp_b,
                                    "proto_b_fpir_pct": round(100.0 * fp_b / max(1, un), 4),
                                }
                            )

    # Multiplicity adjustments on D - C
    prim_indices = [i for i, r in enumerate(contrast_rows) if r["is_primary_endpoint"]]
    holm2 = ncv2.holm_bonferroni([contrast_rows[i]["D_minus_C_p_two_sided"] for i in prim_indices])
    holm32 = ncv2.holm_bonferroni([r["D_minus_C_p_two_sided"] for r in contrast_rows])
    prim_lookup = {idx: round(float(val), 5) for idx, val in zip(prim_indices, holm2, strict=True)}
    for i, r in enumerate(contrast_rows):
        r["D_minus_C_p_holm_primary2"] = prim_lookup.get(i, "not_primary")
        r["D_minus_C_p_holm_all32"] = round(float(holm32[i]), 5)

    protocol_a_rows: list[dict[str, Any]] = []
    for fam in ("FT", "Parent"):
        for pf in PROFILES:
            for tg in TARGETS:
                for mth in ncv2.METHODS_10:
                    row = dict(pa_temp[(fam, pf, tg, mth)])
                    orig_row = pa_temp[(fam, "Origin", tg, mth)]
                    policy.require(row["matched_fp"] == orig_row["matched_fp"], "Matched FP drift vs Origin")
                    row["origin_loss_same_method_tp"] = row["tp"] - orig_row["tp"]
                    row["origin_loss_same_method_pp"] = round(100.0 * (row["tp"] - orig_row["tp"]) / row["n_k"], 4)
                    protocol_a_rows.append(row)

    # 3C. Joint 8-Way Origin-vs-PQ Compression Loss, Recovery & Interactions (24 rows)
    comp_recovery_rows: list[dict[str, Any]] = []
    for fam in ("FT", "Parent"):
        oks = test_k_scores[(fam, "Origin")].astype(np.float64)
        okr = test_k_ranks[(fam, "Origin")]
        ous = test_u_max[(fam, "Origin")].astype(np.float64)
        nk = len(oks)
        for m_sub in (32, 64, 128):
            pf = f"PQ{m_sub}"
            pks = test_k_scores[(fam, pf)].astype(np.float64)
            pkr = test_k_ranks[(fam, pf)]
            pus = test_u_max[(fam, pf)].astype(np.float64)
            pt20 = pkr <= 20
            for tg in TARGETS:
                c8 = {}
                for mth in ncv2.METHODS_ABCD:
                    c8[f"O_{mth}"] = {
                        "k_res": oks - test_k_taus[(fam, "Origin", tg, mth)],
                        "u_res": ous - test_u_taus[(fam, "Origin", tg, mth)],
                        "k_ranks": okr,
                    }
                    c8[f"P_{mth}"] = {
                        "k_res": pks - test_k_taus[(fam, pf, tg, mth)],
                        "u_res": pus - test_u_taus[(fam, pf, tg, mth)],
                        "k_ranks": pkr,
                    }
                blk8 = _joint_matched_block(block_name=f"{fam}_O_{pf}_{tg}", target_pct=tg, entries=c8, k_ids=k_ids)
                cnd8, ev8 = blk8["conditions"], blk8["_events"]
                keys8 = [f"O_{m}" for m in ncv2.METHODS_ABCD] + [f"P_{m}" for m in ncv2.METHODS_ABCD]
                dr8 = cluster_rate_draws(
                    k_ids,
                    np.column_stack([ev8[k].astype(np.int8) for k in keys8]),
                    resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )
                i8 = {k: i for i, k in enumerate(keys8)}

                def _ci(vec: np.ndarray, dtp: int) -> dict[str, Any]:
                    return ncv2.paired_cluster_diff_summary(vec, dtp, nk)

                deg_a = _ci(dr8[:, i8["P_Constant"]] - dr8[:, i8["O_Constant"]], cnd8["P_Constant"]["tp"] - cnd8["O_Constant"]["tp"])
                deg_b = _ci(dr8[:, i8["P_FBCC"]] - dr8[:, i8["O_FBCC"]], cnd8["P_FBCC"]["tp"] - cnd8["O_FBCC"]["tp"])
                deg_c = _ci(
                    dr8[:, i8["P_Resolution+Norm"]] - dr8[:, i8["O_Resolution+Norm"]],
                    cnd8["P_Resolution+Norm"]["tp"] - cnd8["O_Resolution+Norm"]["tp"],
                )
                deg_d = _ci(
                    dr8[:, i8["P_Resolution+Norm+FIQA"]] - dr8[:, i8["O_Resolution+Norm+FIQA"]],
                    cnd8["P_Resolution+Norm+FIQA"]["tp"] - cnd8["O_Resolution+Norm+FIQA"]["tp"],
                )
                i_dc = _ci(
                    (dr8[:, i8["P_Resolution+Norm+FIQA"]] - dr8[:, i8["P_Resolution+Norm"]])
                    - (dr8[:, i8["O_Resolution+Norm+FIQA"]] - dr8[:, i8["O_Resolution+Norm"]]),
                    (cnd8["P_Resolution+Norm+FIQA"]["tp"] - cnd8["P_Resolution+Norm"]["tp"])
                    - (cnd8["O_Resolution+Norm+FIQA"]["tp"] - cnd8["O_Resolution+Norm"]["tp"]),
                )
                i_ba = _ci(
                    (dr8[:, i8["P_FBCC"]] - dr8[:, i8["P_Constant"]])
                    - (dr8[:, i8["O_FBCC"]] - dr8[:, i8["O_Constant"]]),
                    (cnd8["P_FBCC"]["tp"] - cnd8["P_Constant"]["tp"])
                    - (cnd8["O_FBCC"]["tp"] - cnd8["O_Constant"]["tp"]),
                )
                i_ca = _ci(
                    (dr8[:, i8["P_Resolution+Norm"]] - dr8[:, i8["P_Constant"]])
                    - (dr8[:, i8["O_Resolution+Norm"]] - dr8[:, i8["O_Constant"]]),
                    (cnd8["P_Resolution+Norm"]["tp"] - cnd8["P_Constant"]["tp"])
                    - (cnd8["O_Resolution+Norm"]["tp"] - cnd8["O_Constant"]["tp"]),
                )

                oa, pa = ev8["O_Constant"], ev8["P_Constant"]
                lost_a = oa & (~pa)
                oc, pc, pd = ev8["O_Resolution+Norm"], ev8["P_Resolution+Norm"], ev8["P_Resolution+Norm+FIQA"]
                lost_c = oc & (~pc)

                comp_recovery_rows.append(
                    {
                        "family": fam,
                        "pq_profile": pf,
                        "target_fpir_pct": tg,
                        "matched_fp": blk8["matched_fp"],
                        "O_Constant_tp": cnd8["O_Constant"]["tp"],
                        "P_Constant_tp": cnd8["P_Constant"]["tp"],
                        "O_FBCC_tp": cnd8["O_FBCC"]["tp"],
                        "P_FBCC_tp": cnd8["P_FBCC"]["tp"],
                        "O_ResNorm_tp": cnd8["O_Resolution+Norm"]["tp"],
                        "P_ResNorm_tp": cnd8["P_Resolution+Norm"]["tp"],
                        "O_ResNormFIQA_tp": cnd8["O_Resolution+Norm+FIQA"]["tp"],
                        "P_ResNormFIQA_tp": cnd8["P_Resolution+Norm+FIQA"]["tp"],
                        "deg_A_tp": deg_a["delta_tp"],
                        "deg_A_pp": round(deg_a["delta_pp"], 4),
                        "deg_A_ci95_low_pp": round(deg_a["ci95_low_pp"], 4),
                        "deg_A_ci95_high_pp": round(deg_a["ci95_high_pp"], 4),
                        "deg_B_tp": deg_b["delta_tp"],
                        "deg_B_pp": round(deg_b["delta_pp"], 4),
                        "deg_C_tp": deg_c["delta_tp"],
                        "deg_C_pp": round(deg_c["delta_pp"], 4),
                        "deg_C_ci95_low_pp": round(deg_c["ci95_low_pp"], 4),
                        "deg_C_ci95_high_pp": round(deg_c["ci95_high_pp"], 4),
                        "deg_D_tp": deg_d["delta_tp"],
                        "deg_D_pp": round(deg_d["delta_pp"], 4),
                        "deg_D_ci95_low_pp": round(deg_d["ci95_low_pp"], 4),
                        "deg_D_ci95_high_pp": round(deg_d["ci95_high_pp"], 4),
                        "interaction_DC_tp": i_dc["delta_tp"],
                        "interaction_DC_pp": round(i_dc["delta_pp"], 4),
                        "interaction_DC_ci95_low_pp": round(i_dc["ci95_low_pp"], 4),
                        "interaction_DC_ci95_high_pp": round(i_dc["ci95_high_pp"], 4),
                        "interaction_DC_p_two_sided": round(i_dc["p_two_sided"], 5),
                        "interaction_BA_tp": i_ba["delta_tp"],
                        "interaction_BA_pp": round(i_ba["delta_pp"], 4),
                        "interaction_BA_ci95_low_pp": round(i_ba["ci95_low_pp"], 4),
                        "interaction_BA_ci95_high_pp": round(i_ba["ci95_high_pp"], 4),
                        "interaction_BA_p_two_sided": round(i_ba["p_two_sided"], 5),
                        "interaction_CA_tp": i_ca["delta_tp"],
                        "interaction_CA_pp": round(i_ca["delta_pp"], 4),
                        "loss_LA_total": int(lost_a.sum()),
                        "loss_LA_rank_gt20": int((lost_a & (~pt20)).sum()),
                        "loss_LA_threshold_only": int((lost_a & pt20).sum()),
                        "B_recovered_from_LA": int((lost_a & ev8["P_FBCC"]).sum()),
                        "B_newly_gained_vs_OA": int(((~oa) & (~pa) & ev8["P_FBCC"]).sum()),
                        "B_regressed_from_PA": int((pa & (~ev8["P_FBCC"])).sum()),
                        "B_net_vs_PA": cnd8["P_FBCC"]["tp"] - cnd8["P_Constant"]["tp"],
                        "C_recovered_from_LA": int((lost_a & pc).sum()),
                        "C_newly_gained_vs_OA": int(((~oa) & (~pa) & pc).sum()),
                        "C_regressed_from_PA": int((pa & (~pc)).sum()),
                        "C_net_vs_PA": cnd8["P_Resolution+Norm"]["tp"] - cnd8["P_Constant"]["tp"],
                        "D_recovered_from_LA": int((lost_a & pd).sum()),
                        "D_newly_gained_vs_OA": int(((~oa) & (~pa) & pd).sum()),
                        "D_regressed_from_PA": int((pa & (~pd)).sum()),
                        "D_net_vs_PA": cnd8["P_Resolution+Norm+FIQA"]["tp"] - cnd8["P_Constant"]["tp"],
                        "loss_LC_total": int(lost_c.sum()),
                        "loss_LC_rank_gt20": int((lost_c & (~pt20)).sum()),
                        "loss_LC_threshold_only": int((lost_c & pt20).sum()),
                        "D_recovered_from_LC": int((lost_c & pd).sum()),
                        "D_newly_gained_vs_OC": int(((~oc) & (~pc) & pd).sum()),
                        "D_regressed_from_PC": int((pc & (~pd)).sum()),
                        "D_net_vs_PC": cnd8["P_Resolution+Norm+FIQA"]["tp"] - cnd8["P_Resolution+Norm"]["tp"],
                    }
                )

    # 3D. 126-Duplicate-Group Exclusion Sensitivity across ALL 320 conditions
    dedup_rows_320: list[dict[str, Any]] = []
    dedup_contrasts_32: list[dict[str, Any]] = []
    for fam in ("FT", "Parent"):
        for pf in PROFILES:
            ks_d = test_k_scores[(fam, pf)][k_nondup].astype(np.float64)
            kr_d = test_k_ranks[(fam, pf)][k_nondup]
            us_d = test_u_max[(fam, pf)][u_nondup].astype(np.float64)
            t20_d = kr_d <= 20
            for tg in TARGETS:
                ent_d = {
                    m: {
                        "k_res": ks_d - test_k_taus[(fam, pf, tg, m)][k_nondup],
                        "u_res": us_d - test_u_taus[(fam, pf, tg, m)][u_nondup],
                        "k_ranks": kr_d,
                    }
                    for m in ncv2.METHODS_10
                }
                blk_d = _joint_matched_block(block_name=f"dedup_{fam}_{pf}_{tg}", target_pct=tg, entries=ent_d, k_ids=k_ids_dedup)
                cnd_d, ev_d = blk_d["conditions"], blk_d["_events"]
                dr_d = cluster_rate_draws(
                    k_ids_dedup,
                    np.column_stack([ev_d[m].astype(np.int8) for m in ncv2.METHODS_10]),
                    resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )

                for mth in ncv2.METHODS_10:
                    ka_b = t20_d & (ks_d >= test_k_taus[(fam, pf, tg, mth)][k_nondup])
                    ua_b = us_d >= test_u_taus[(fam, pf, tg, mth)][u_nondup]
                    tp_b = int(ka_b.sum())
                    fp_b = int(ua_b.sum())
                    dedup_rows_320.append(
                        {
                            "subset": "dedup_mask_126groups_excluded",
                            "family": fam,
                            "profile": pf,
                            "target_fpir_pct": tg,
                            "method": mth,
                            "n_k": len(ks_d),
                            "n_u": len(us_d),
                            "proto_a_matched_fp": blk_d["matched_fp"],
                            "proto_a_realized_fpir_pct": round(cnd_d[mth]["realized_fpir_pct"], 4),
                            "proto_a_tp": cnd_d[mth]["tp"],
                            "proto_a_tpir_pct": round(cnd_d[mth]["tpir_pct"], 4),
                            "proto_b_fp": fp_b,
                            "proto_b_realized_fpir_pct": round(100.0 * fp_b / len(us_d), 4),
                            "proto_b_target_met": bool(fp_b * 100 <= tg * len(us_d)),
                            "proto_b_tp": tp_b,
                            "proto_b_tpir_pct": round(100.0 * tp_b / len(ks_d), 4),
                        }
                    )

                dc_dd = ncv2.paired_cluster_diff_summary(
                    dr_d[:, idx_of["Resolution+Norm+FIQA"]] - dr_d[:, idx_of["Resolution+Norm"]],
                    cnd_d["Resolution+Norm+FIQA"]["tp"] - cnd_d["Resolution+Norm"]["tp"],
                    len(ks_d),
                )
                ba_dd = ncv2.paired_cluster_diff_summary(
                    dr_d[:, idx_of["FBCC"]] - dr_d[:, idx_of["Constant"]],
                    cnd_d["FBCC"]["tp"] - cnd_d["Constant"]["tp"],
                    len(ks_d),
                )
                dedup_contrasts_32.append(
                    {
                        "subset": "dedup_mask_126groups_excluded",
                        "family": fam,
                        "profile": pf,
                        "target_fpir_pct": tg,
                        "matched_fp": blk_d["matched_fp"],
                        "D_minus_C_tp": dc_dd["delta_tp"],
                        "D_minus_C_pp": round(dc_dd["delta_pp"], 4),
                        "D_minus_C_ci95_low_pp": round(dc_dd["ci95_low_pp"], 4),
                        "D_minus_C_ci95_high_pp": round(dc_dd["ci95_high_pp"], 4),
                        "D_minus_C_p_two_sided": round(dc_dd["p_two_sided"], 5),
                        "B_minus_A_tp": ba_dd["delta_tp"],
                        "B_minus_A_pp": round(ba_dd["delta_pp"], 4),
                        "B_minus_A_ci95_low_pp": round(ba_dd["ci95_low_pp"], 4),
                        "B_minus_A_ci95_high_pp": round(ba_dd["ci95_high_pp"], 4),
                    }
                )

    # 3E. Storage + Auxiliary FIQA Inference Cost Table
    cost_rows: list[dict[str, Any]] = []
    for n_gal in (3000, 100000, 1000000):
        for m_val in (None, 32, 64, 128):
            st = theoretical_storage(512, m_val, n_gal)
            for mth in ncv2.METHODS_ABCD:
                needs_fiqa = mth in ("FBCC", "Resolution+Norm+FIQA")
                aux_bytes = fiqa_bench["checkpoint_bytes"] if needs_fiqa else 0
                cost_rows.append(
                    {
                        "gallery_templates": n_gal,
                        "profile": "Origin" if m_val is None else f"PQ{m_val}",
                        "method": mth,
                        "payload_bytes": st["payload_bytes"],
                        "codebook_bytes": st["centroid_bytes"],
                        "gallery_index_total_bytes": st["total_bytes"],
                        "codes_only_ratio": round(float(st["nominal_ratio"]), 4),
                        "index_with_codebook_ratio": round(float(st["including_book_ratio"]), 4),
                        "requires_external_fiqa_backbone": needs_fiqa,
                        "fiqa_model_bytes": aux_bytes,
                        "system_total_bytes_with_fiqa_model": st["total_bytes"] + aux_bytes,
                        "extra_gpu_fiqa_batch64_ms_per_query": fiqa_bench["batch64_ms_per_img"] if needs_fiqa else 0.0,
                        "extra_gpu_fiqa_batch1_p50_ms_per_query": fiqa_bench["batch1_p50_ms"] if needs_fiqa else 0.0,
                        "cpu_threshold_predict_us_per_query": cpu_predict_latency[mth]["us_per_query"],
                    }
                )

    # 4. Optionally save raw predicted thresholds on F: when keep_raw_results=True
    raw_files_saved: dict[str, str] = {}
    if keep_raw_results:
        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=False)
        for fam in ("FT", "Parent"):
            npz_path = raw_dir / f"{fam}_predicted_thresholds_160.npz"
            arrays = {}
            for pf in PROFILES:
                for tg in TARGETS:
                    for mth in ncv2.METHODS_10:
                        safe_m = mth.replace("+", "_plus_").replace("-", "_")
                        arrays[f"{pf}_fpir{tg}_{safe_m}_k_tau"] = test_k_taus[(fam, pf, tg, mth)]
                        arrays[f"{pf}_fpir{tg}_{safe_m}_u_tau"] = test_u_taus[(fam, pf, tg, mth)]
            np.savez_compressed(npz_path, **arrays)
            raw_files_saved[npz_path.name] = policy.sha_file(npz_path)

    # 5. Write all summary CSVs, JSONs, HOW_TO_READ.md, and ChatGPT summary_bundle.zip
    err_json_sha = policy.write_json_exclusive(err_dir / "report_v1_table43_errata.json", errata_summary)
    summary_shas = {
        "HOW_TO_READ.md": _write_text_exclusive(sum_dir / "HOW_TO_READ.md", _build_how_to_read_md()),
        "protocol_a_full_320.csv": _write_csv_exclusive(sum_dir / "protocol_a_full_320.csv", protocol_a_rows),
        "protocol_b_full_320.csv": _write_csv_exclusive(sum_dir / "protocol_b_full_320.csv", protocol_b_rows),
        "key_contrasts_and_interactions.csv": _write_csv_exclusive(
            sum_dir / "key_contrasts_and_interactions.csv", contrast_rows
        ),
        "compression_loss_and_recovery_24.csv": _write_csv_exclusive(
            sum_dir / "compression_loss_and_recovery_24.csv", comp_recovery_rows
        ),
        "branch_breakdown_1pct.csv": _write_csv_exclusive(sum_dir / "branch_breakdown_1pct.csv", branch_rows_1pct),
        "dedup_sensitivity_320.csv": _write_csv_exclusive(sum_dir / "dedup_sensitivity_320.csv", dedup_rows_320),
        "dedup_contrasts_32.csv": _write_csv_exclusive(sum_dir / "dedup_contrasts_32.csv", dedup_contrasts_32),
        "g5_dev_kd_safety_320.csv": _write_csv_exclusive(sum_dir / "g5_dev_kd_safety_320.csv", kd_diag_rows),
        "report_v1_table43_errata.csv": _write_csv_exclusive(sum_dir / "report_v1_table43_errata.csv", errata_rows),
        "cost_and_storage_summary.csv": _write_csv_exclusive(sum_dir / "cost_and_storage_summary.csv", cost_rows),
    }

    primary_endpoints = [r for r in contrast_rows if r["is_primary_endpoint"]]
    summary_doc = {
        "schema": "btnet-campaign.nested-d-320.v1",
        "status": "PASS",
        "analysis_status": "exploratory_official_test_reuse",
        "began_kst": began_kst,
        "ended_kst": policy.kst_now(),
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "cuda_device": device_name,
        "keep_raw_results": keep_raw_results,
        "real_face_authority_confirmed": False,
        "institutional_irb_determination": "unverified_pending_before_submission",
        "formal_fpir_guarantee": False,
        "total_conditions_evaluated": 320,
        "legacy_134_parity": {
            "checked_rules": legacy_checked,
            "max_beta_abs_diff": max_legacy_beta_diff,
            "max_safety_offset_abs_diff": max_legacy_offset_diff,
            "max_predicted_tau_abs_diff": max_legacy_tau_diff,
        },
        "fairness_cells_verified": len(fairness_audits),
        "dev_structure_selection": dev_sel_doc,
        "primary_endpoints_pq64_1pct": primary_endpoints,
        "v1_report_table43_errata_summary": {
            "cells_audited": errata_summary["cells_audited"],
            "mismatches_found": errata_summary["mismatches_found"],
            "all_explained_by_protocol_b_copy": errata_summary["all_mismatches_explained_by_protocol_b_copy"],
        },
        "safety_id_concentration_at_1pct": safety_id_conc,
        "cr_fiqa_l_gpu_benchmark": fiqa_bench,
        "cpu_predict_latency": cpu_predict_latency,
        "frozen_rule_shas": frozen_rule_shas,
        "summary_file_shas": summary_shas,
    }
    summary_json_sha = policy.write_json_exclusive(sum_dir / "summary.json", summary_doc)
    summary_shas["summary.json"] = summary_json_sha

    # Estimate uncompressed bytes & tokens (~4 chars/token) for ChatGPT upload bundle
    bundle_files = []
    uncompressed_total = 0
    for fname in sorted(summary_shas.keys()):
        fp = sum_dir / fname
        sz = int(fp.stat().st_size)
        uncompressed_total += sz
        bundle_files.append(
            {
                "name": fname,
                "bytes": sz,
                "approx_tokens_4chars": int(math.ceil(sz / 4.0)),
                "sha256": summary_shas[fname],
            }
        )
    bundle_index = {
        "schema": "btnet-campaign.chatgpt-summary-bundle.v1",
        "token_estimation_basis": "ceil(utf8_bytes / 4)",
        "file_count": len(bundle_files),
        "total_uncompressed_bytes": uncompressed_total,
        "total_approx_tokens": int(math.ceil(uncompressed_total / 4.0)),
        "recommended_upload_order": [
            "HOW_TO_READ.md",
            "summary.json",
            "key_contrasts_and_interactions.csv",
            "protocol_a_full_320.csv",
            "protocol_b_full_320.csv",
            "compression_loss_and_recovery_24.csv",
            "report_v1_table43_errata.csv",
            "dedup_contrasts_32.csv",
            "cost_and_storage_summary.csv",
        ],
        "cannot_reproduce_from_summary_alone": [
            "Per-query (182,159 rows) score-minus-threshold residual histograms (requires raw/*.npz and baseline raw/*_scores.npy)"
        ],
        "files": bundle_files,
    }
    bundle_index_sha = policy.write_json_exclusive(sum_dir / "bundle_index.json", bundle_index)
    summary_shas["bundle_index.json"] = bundle_index_sha

    zip_path = out_dir / "summary_bundle.zip"
    with zipfile.ZipFile(zip_path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for fname in sorted(summary_shas.keys()):
            zf.write(sum_dir / fname, arcname=fname)
    bundle_zip_sha = policy.sha_file(zip_path)

    manifest_doc = {
        "schema": "btnet-campaign.nested-d-run-manifest.v1",
        "status": "completed",
        "began_kst": began_kst,
        "ended_kst": policy.kst_now(),
        "elapsed_s": round(time.perf_counter() - t_all, 3),
        "cuda_device": device_name,
        "keep_raw_results": keep_raw_results,
        "git_state": git_state,
        "input_lineage": {
            "g2_manifest_sha256": policy.G2_MANIFEST_SHA256,
            "fiqa_ckpt_sha256": policy.FIQA_CKPT_SHA256,
            "fiqa_quality_sha256": policy.FIQA_QUALITY_SHA256,
            "baseline_g57_dir": str(BASELINE_G57_DIR),
            "baseline_ft_frozen_rules_sha256": policy.sha_file(fam_paths["FT"]["legacy_rules"]),
            "baseline_parent_frozen_rules_sha256": policy.sha_file(fam_paths["Parent"]["legacy_rules"]),
        },
        "outputs": {
            "dev_structure_selection_sha256": dev_sel_sha,
            "errata_json_sha256": err_json_sha,
            "frozen_rules": frozen_rule_shas,
            "summary_files": summary_shas,
            "summary_bundle_zip_sha256": bundle_zip_sha,
            "summary_bundle_zip_bytes": int(zip_path.stat().st_size),
            "raw_files": raw_files_saved,
        },
    }
    manifest_sha = policy.write_json_exclusive(out_dir / "run_manifest.json", manifest_doc)
    _write_text_exclusive(out_dir / "COMPLETED", manifest_sha + "\n")

    receipt_doc = {
        "schema": "btnet-campaign.nested-d-receipt.v1",
        "status": "PASS",
        "created_kst": policy.kst_now(),
        "out_dir": str(out_dir),
        "elapsed_s": manifest_doc["elapsed_s"],
        "keep_raw_results": keep_raw_results,
        "conditions_evaluated": 320,
        "legacy_134_max_diff": max(max_legacy_beta_diff, max_legacy_offset_diff, max_legacy_tau_diff),
        "run_manifest_sha256": manifest_sha,
        "summary_json_sha256": summary_json_sha,
        "summary_bundle_zip_sha256": bundle_zip_sha,
        "ft_nested_160_rules_sha256": frozen_rule_shas["FT"],
        "parent_nested_160_rules_sha256": frozen_rule_shas["Parent"],
        "errata_json_sha256": err_json_sha,
    }
    receipt_sha = policy.write_json_exclusive(support_dir / "01_nested_d_320_receipt.json", receipt_doc)
    return {**receipt_doc, "receipt_sha256": receipt_sha}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--support-dir", type=Path, default=DEFAULT_SUPPORT_DIR)
    ap.add_argument("--keep-raw-results", action="store_true", default=True)
    ap.add_argument("--no-keep-raw-results", dest="keep_raw_results", action="store_false")
    args = ap.parse_args()
    res = run_experiment(out_dir=args.out_dir, support_dir=args.support_dir, keep_raw_results=args.keep_raw_results)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
