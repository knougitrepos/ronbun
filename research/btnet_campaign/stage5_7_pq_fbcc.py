"""G5-G7 end-to-end PQ codebook, 7-method calibration, Protocol B/A official test, sensitivity & summary bundle.

Reuses extracted dev (P/Gd/Kd/fit/safety) and official test (G/K/U) embeddings from FT and Parent
with strict per-model isolation (never shares vectors, codebooks, scores, statistics, or thresholds across models).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.btnet_g3.evaluator import accumulate_gallery_templates
from research.btnet_survface.decisions import fp_budget
from research.btnet_survface.design import storage as theoretical_storage
from research.evaluation.cluster_bootstrap import cluster_rate_draws

from . import calibration_pq as cpq
from . import policy

TARGETS = (20, 10, 5, 1)
PQ_MS = (32, 64, 128)
PROFILES = ("Origin", "PQ32", "PQ64", "PQ128")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 8972


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_and_verify_fiqa() -> dict[tuple[str, str, str], float]:
    """Load legacy CR-FIQA(L) quality.npy via strict (uid, relative_path, sha256) triple-key join."""
    q_path = policy.LEGACY_FIQA_DIR / "quality.npy"
    pop_path = policy.LEGACY_FIQA_DIR / "population.csv"
    hash_path = policy.LEGACY_FIQA_DIR / "image_hashes.jsonl"

    policy.require(policy.sha_file(policy.FIQA_CKPT_PATH) == policy.FIQA_CKPT_SHA256, "CR-FIQA(L) ckpt SHA drift")
    policy.require(policy.sha_file(q_path) == policy.FIQA_QUALITY_SHA256, "quality.npy SHA drift")
    policy.require(policy.sha_file(pop_path) == policy.FIQA_POP_SHA256, "population.csv SHA drift")
    policy.require(policy.sha_file(hash_path) == policy.FIQA_HASHES_SHA256, "image_hashes.jsonl SHA drift")

    q = np.load(q_path)
    policy.require(q.shape == (463341,) and np.isfinite(q).all(), f"Bad quality.npy: {q.shape}")

    lookup: dict[tuple[str, str, str], float] = {}
    with pop_path.open("r", encoding="utf-8", newline="") as pf, hash_path.open("r", encoding="utf-8") as hf:
        reader = csv.DictReader(pf)
        for idx, (prow, hline) in enumerate(zip(reader, hf, strict=True)):
            hrec = json.loads(hline)
            policy.require(prow["image_id"] == hrec["image_id"], f"FIQA row alignment break at {idx}")
            key = (prow["image_id"], prow["image_path"], hrec["sha256"])
            policy.require(key not in lookup, f"Duplicate FIQA triple key: {key}")
            lookup[key] = float(q[idx])
    policy.require(len(lookup) == 463341, f"FIQA lookup count mismatch: {len(lookup)}")
    return lookup


def _role_features(rows: list[dict[str, str]], raw_norm: np.ndarray, fiqa_lookup: dict[tuple[str, str, str], float]) -> dict[str, np.ndarray]:
    fiqa = np.empty(len(rows), dtype=np.float64)
    log2_res = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        key = (r["uid"], r["relative_path"], r["sha256"])
        val = fiqa_lookup.get(key)
        if val is None or not math.isfinite(val):
            raise ValueError(f"Missing or non-finite CR-FIQA score for {key}")
        fiqa[i] = val
        w, h = int(r["width"]), int(r["height"])
        log2_res[i] = math.log2(max(w, h))
    rn = np.asarray(raw_norm, dtype=np.float64)
    policy.require(np.isfinite(rn).all() and len(rn) == len(rows), "Bad raw_norm features")
    return {"fiqa_score": fiqa, "log2_res": log2_res, "raw_norm": rn}


def _verify_emb_manifest(emb_dir: Path, family: str, target: str) -> dict:
    m_path = emb_dir / "extraction_manifest.json"
    m = policy.read_json(m_path)
    policy.require(m.get("status") == "PASS" and m.get("family") == family and m.get("target") == target, f"Bad manifest {emb_dir}")
    for fname, info in m["files"].items():
        policy.require(policy.sha_file(emb_dir / fname) == info["sha256"], f"SHA drift: {emb_dir/fname}")
    return m


def _build_dev_gallery_templates(gd_raw: np.ndarray, gd_rows: list[dict[str, str]], gd_order: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    # Build contiguous gallery index 0..2999 in first-appearance order matching G2 source_id order
    id_to_idx: dict[str, int] = {}
    lbls_src = np.empty(len(gd_rows), dtype=np.int64)
    for i, r in enumerate(gd_rows):
        sid = r["source_id"]
        if sid not in id_to_idx:
            id_to_idx[sid] = len(id_to_idx)
        lbls_src[i] = id_to_idx[sid]
    policy.require(len(id_to_idx) == 3000, f"Expected 3000 Gd identities, got {len(id_to_idx)}")
    tmpl = accumulate_gallery_templates(
        torch.from_numpy(np.ascontiguousarray(gd_raw[gd_order], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(lbls_src[gd_order], dtype=np.int64)),
        3000,
    )
    return tmpl.unit.numpy().astype(np.float32), id_to_idx


def _methods_for(family: str, profile: str, target_pct: int) -> tuple[str, ...]:
    if family == "FT" and profile in ("Origin", "PQ64"):
        return cpq.METHODS_ALL
    if target_pct == 1:
        return cpq.METHODS_ALL
    return cpq.METHODS_CORE


def _compute_b_row(
    *,
    family: str,
    profile: str,
    method: str,
    target_pct: int,
    rule: cpq.FrozenRule,
    k_scores: np.ndarray,
    k_ranks: np.ndarray,
    k_ids: np.ndarray,
    u_max: np.ndarray,
    k_tau: np.ndarray,
    u_tau: np.ndarray,
    k_mask: np.ndarray | None = None,
    u_mask: np.ndarray | None = None,
    subset_tag: str = "official_all",
) -> tuple[dict, np.ndarray, np.ndarray]:
    if k_mask is not None:
        k_scores, k_ranks, k_ids, k_tau = k_scores[k_mask], k_ranks[k_mask], k_ids[k_mask], k_tau[k_mask]
    if u_mask is not None:
        u_max, u_tau = u_max[u_mask], u_tau[u_mask]
    n_k, n_u = len(k_scores), len(u_max)
    k_ok = (k_ranks <= 20) & (k_scores.astype(np.float64) >= k_tau)
    u_fp = u_max.astype(np.float64) >= u_tau
    tp = int(k_ok.sum())
    fp = int(u_fp.sum())
    rf = int((k_ranks > 20).sum())
    tf = int(((k_ranks <= 20) & (k_scores.astype(np.float64) < k_tau)).sum())
    policy.require(tp + rf + tf == n_k, f"B identity failed {family}/{profile}/{method}/{target_pct}")
    target_met = bool(fp * 100 <= target_pct * n_u)
    w_lo, w_hi = cpq.wilson_ci95(fp, n_u)
    draws = cluster_rate_draws(k_ids, k_ok.astype(np.int64)[:, None], resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)[:, 0]
    c_lo, c_hi = (float(x) * 100.0 for x in np.quantile(draws, [0.025, 0.975]))
    row = {
        "subset": subset_tag,
        "protocol": "B_frozen",
        "family": family,
        "profile": profile,
        "score_space": rule.score_space,
        "method": method,
        "target_fpir_pct": target_pct,
        "tp": tp,
        "n_k": n_k,
        "tpir_pct": 100.0 * tp / n_k,
        "tpir_ci95_low_pct": c_lo,
        "tpir_ci95_high_pct": c_hi,
        "fp": fp,
        "n_u": n_u,
        "budget_fp": fp_budget(n_u, target_pct),
        "realized_fpir_pct": 100.0 * fp / n_u,
        "fpir_wilson_ref_low_pct": w_lo,
        "fpir_wilson_ref_high_pct": w_hi,
        "target_met_on_test": target_met,
        "fpir_excess_pp": 100.0 * fp / n_u - target_pct,
        "rank_fail": rf,
        "threshold_fail": tf,
        "top20_recall_pct": 100.0 * (n_k - rf) / n_k,
        "safety_fp": rule.safety_fp,
        "safety_realized_fpir_pct": 100.0 * rule.safety_realized_fpir,
        "formal_fpir_guarantee": False,
        "fr_exposure": "potential_fr_exposed_5319" if family == "FT" else "no_survface_ft_pretrain_unknown",
    }
    return row, k_ok, u_fp


def _joint_matched_block(
    *,
    block_name: str,
    target_pct: int,
    entries: dict[str, dict[str, Any]],
    k_ids: np.ndarray,
) -> dict[str, Any]:
    """Compute exact non-splitting tie-safe joint matched-FP block."""
    first = next(iter(entries.values()))
    n_u = len(first["u_res"])
    n_k = len(first["k_res"])
    budget = fp_budget(n_u, target_pct)
    common = None
    for e in entries.values():
        opts = set(cpq.attainable_counts(e["u_res"]).tolist())
        common = opts if common is None else common.intersection(opts)
    b = max(c for c in common if c <= budget)
    conds = {}
    events = {}
    for name, e in entries.items():
        cut, ties = cpq.non_splitting_cutoff(e["u_res"], b)
        ok = (e["k_ranks"] <= 20) & (e["k_res"] >= cut)
        fp_chk = int((e["u_res"] >= cut).sum())
        policy.require(fp_chk == b, f"Matched FP replay break in {block_name}/{name}")
        tp = int(ok.sum())
        rf = int((e["k_ranks"] > 20).sum())
        tf = int(((e["k_ranks"] <= 20) & (e["k_res"] < cut)).sum())
        policy.require(tp + rf + tf == n_k, "Matched failure identity broken")
        events[name] = ok
        conds[name] = {
            "tp": tp,
            "n_k": n_k,
            "tpir_pct": 100.0 * tp / n_k,
            "fp": b,
            "n_u": n_u,
            "realized_fpir_pct": 100.0 * b / n_u,
            "rank_fail": rf,
            "threshold_fail": tf,
            "residual_offset": cut,
            "residual_offset_hex": cut.hex(),
            "boundary_ties_u": ties,
        }
    return {
        "block": block_name,
        "target_fpir_pct": target_pct,
        "requested_fp": budget,
        "matched_fp": b,
        "tie_adjusted": b != budget,
        "fp_gap": budget - b,
        "hold_primary": b == 0 or 20 * (budget - b) >= budget,
        "n_k": n_k,
        "n_u": n_u,
        "conditions": conds,
        "_events": events,
    }


def _four_way_transition(
    family: str,
    m: int,
    target_pct: int,
    blk: dict[str, Any],
    o_ranks: np.ndarray,
    p_ranks: np.ndarray,
    k_ids: np.ndarray,
) -> dict[str, Any]:
    ev = blk["_events"]
    o0, o1, p0, p1 = ev["O0"], ev["O1"], ev["P0"], ev["P1"]
    n_k = len(o0)
    # 16 combinations keyed by (o0, o1, p0, p1) bitstring
    combos = {f"{a}{b}{c}{d}": 0 for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)}
    codes = (o0.astype(int) << 3) | (o1.astype(int) << 2) | (p0.astype(int) << 1) | p1.astype(int)
    for val in range(16):
        combos[f"{val:04b}"] = int((codes == val).sum())

    loss_mask = o0 & (~p0)
    rank_loss_mask = loss_mask & (p_ranks > 20)
    thresh_loss_mask = loss_mask & (p_ranks <= 20)
    recovered_mask = loss_mask & p1
    new_success_mask = (~o0) & (~p0) & p1
    regressed_mask = p0 & (~p1)
    pq_new_vs_o0 = (~o0) & p0

    loss_n = int(loss_mask.sum())
    rl_n = int(rank_loss_mask.sum())
    tl_n = int(thresh_loss_mask.sum())
    rec_n = int(recovered_mask.sum())
    new_n = int(new_success_mask.sum())
    reg_n = int(regressed_mask.sum())
    policy.require(int((rank_loss_mask & p1).sum()) == 0, "Rank-miss recovered?! Impossible!")

    dp = int(p1.sum()) - int(p0.sum())
    do = int(o1.sum()) - int(o0.sum())
    policy.require(dp == rec_n + new_n - reg_n, "Transition accounting mismatch")

    mat = np.column_stack([o0, o1, p0, p1]).astype(np.int64)
    draws = cluster_rate_draws(k_ids, mat, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
    d_o = (draws[:, 1] - draws[:, 0]) * 100.0
    d_p = (draws[:, 3] - draws[:, 2]) * 100.0
    d_i = d_p - d_o
    ci = lambda arr: [float(x) for x in np.quantile(arr, [0.025, 0.975])]

    return {
        "family": family,
        "profile": f"PQ{m}",
        "target_fpir_pct": target_pct,
        "requested_fp": blk["requested_fp"],
        "matched_fp": blk["matched_fp"],
        "tie_adjusted": blk["tie_adjusted"],
        "hold_primary": blk["hold_primary"],
        "realized_fpir_pct": 100.0 * blk["matched_fp"] / blk["n_u"],
        "n_k": n_k,
        "n_u": blk["n_u"],
        "O0_tp": int(o0.sum()), "O0_tpir_pct": 100.0 * int(o0.sum()) / n_k,
        "O1_tp": int(o1.sum()), "O1_tpir_pct": 100.0 * int(o1.sum()) / n_k,
        "P0_tp": int(p0.sum()), "P0_tpir_pct": 100.0 * int(p0.sum()) / n_k,
        "P1_tp": int(p1.sum()), "P1_tpir_pct": 100.0 * int(p1.sum()) / n_k,
        "delta_O_tp": do, "delta_O_pp": 100.0 * do / n_k, "delta_O_ci95_pp": ci(d_o),
        "delta_P_tp": dp, "delta_P_pp": 100.0 * dp / n_k, "delta_P_ci95_pp": ci(d_p),
        "interaction_tp": dp - do, "interaction_pp": 100.0 * (dp - do) / n_k, "interaction_ci95_pp": ci(d_i),
        "loss_L": loss_n,
        "loss_rank_fail": rl_n,
        "loss_threshold_fail": tl_n,
        "recovered_count": rec_n,
        "total_recovery_rate": (rec_n / loss_n) if loss_n > 0 else None,
        "recoverable_recovery_rate": (rec_n / tl_n) if tl_n > 0 else None,
        "new_success_count": new_n,
        "regressed_count": reg_n,
        "pq_gained_vs_o0": int(pq_new_vs_o0.sum()),
        "combos_16": combos,
        "conditions": blk["conditions"],
    }


def _strip_events(blk: dict) -> dict:
    return {k: v for k, v in blk.items() if k != "_events"}


def _process_model(
    family: str,
    dev_emb_dir: Path,
    test_emb_dir: Path,
    fiqa_lookup: dict[tuple[str, str, str], float],
    out_dir: Path,
    keep_raw: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    dev_m = _verify_emb_manifest(dev_emb_dir, family, "dev")
    test_m = _verify_emb_manifest(test_emb_dir, family, "official")

    # Load rosters (strict separation: never reads quarantine.csv)
    p_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/P.csv")
    gd_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/Gd.csv")
    kd_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/Kd.csv")
    fit_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/fit.csv")
    saf_rows = _read_csv_rows(policy.G2_RUN_DIR / "development/safety.csv")
    g_rows = _read_csv_rows(policy.G2_RUN_DIR / "official/G.csv")
    k_rows = _read_csv_rows(policy.G2_RUN_DIR / "official/K.csv")
    u_rows = _read_csv_rows(policy.G2_RUN_DIR / "official/U.csv")

    # Load arrays
    p_raw = np.load(dev_emb_dir / "P_raw.npy")
    gd_raw = np.load(dev_emb_dir / "Gd_raw.npy")
    gd_order = np.load(dev_emb_dir / "Gd_branch_order.npy")
    kd_raw = np.load(dev_emb_dir / "Kd_raw.npy")
    kd_norm = np.load(dev_emb_dir / "Kd_raw_norm.npy")
    fit_raw = np.load(dev_emb_dir / "fit_raw.npy")
    fit_norm = np.load(dev_emb_dir / "fit_raw_norm.npy")
    saf_raw = np.load(dev_emb_dir / "safety_raw.npy")
    saf_norm = np.load(dev_emb_dir / "safety_raw_norm.npy")

    g_raw = np.load(test_emb_dir / "G_raw.npy")
    g_order = np.load(test_emb_dir / "G_branch_order.npy")
    k_raw = np.load(test_emb_dir / "K_raw.npy")
    k_norm = np.load(test_emb_dir / "K_raw_norm.npy")
    u_raw = np.load(test_emb_dir / "U_raw.npy")
    u_norm = np.load(test_emb_dir / "U_raw_norm.npy")

    # Unit vectors (queries are NEVER compressed)
    p_unit = F.normalize(torch.from_numpy(p_raw), dim=1).numpy().astype(np.float32)
    kd_unit = F.normalize(torch.from_numpy(kd_raw), dim=1).numpy().astype(np.float32)
    fit_unit = F.normalize(torch.from_numpy(fit_raw), dim=1).numpy().astype(np.float32)
    saf_unit = F.normalize(torch.from_numpy(saf_raw), dim=1).numpy().astype(np.float32)
    k_unit = F.normalize(torch.from_numpy(k_raw), dim=1).numpy().astype(np.float32)
    u_unit = F.normalize(torch.from_numpy(u_raw), dim=1).numpy().astype(np.float32)
    del p_raw, kd_raw, fit_raw, saf_raw, k_raw, u_raw

    # Gallery templates (A1b: raw mean -> L2 in official branch order)
    gd_unit, gd_id_map = _build_dev_gallery_templates(gd_raw, gd_rows, gd_order)
    kd_labels = np.array([gd_id_map[r["source_id"]] for r in kd_rows], dtype=np.int64)
    g_labels_src = np.array([int(r["gallery_index"]) for r in g_rows], dtype=np.int64)
    k_labels = np.array([int(r["gallery_index"]) for r in k_rows], dtype=np.int64)
    k_ids = np.array([r["source_id"] for r in k_rows], dtype=str)
    g_unit = accumulate_gallery_templates(
        torch.from_numpy(np.ascontiguousarray(g_raw[g_order], dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(g_labels_src[g_order], dtype=np.int64)),
        3000,
    ).unit.numpy().astype(np.float32)
    del gd_raw, g_raw

    # Duplicate sensitivity masks on official test (roadmap §4.2: K=60,295 / U=121,518)
    k_nondup = np.array([r["repeated_in_full_source"] == "0" for r in k_rows], dtype=bool)
    u_nondup = np.array([r["repeated_in_full_source"] == "0" for r in u_rows], dtype=bool)
    policy.require(int(k_nondup.sum()) == 60295 and int(u_nondup.sum()) == 121518, "Duplicate mask counts mismatch")

    # Features for calibration & prediction (triple-key FIQA join)
    kd_feat = _role_features(kd_rows, kd_norm, fiqa_lookup)
    fit_feat = _role_features(fit_rows, fit_norm, fiqa_lookup)
    saf_feat = _role_features(saf_rows, saf_norm, fiqa_lookup)
    k_feat = _role_features(k_rows, k_norm, fiqa_lookup)
    u_feat = _role_features(u_rows, u_norm, fiqa_lookup)

    # 1. Fit independent PQ codebooks strictly on P unit vectors (M=32, 64, 128)
    codecs: dict[str, tuple[Any, np.ndarray, dict]] = {}
    codec_stats = {}
    for m in PQ_MS:
        t_c0 = time.monotonic()
        idx, cents, info = cpq.fit_pq_codec(p_unit, m, nbits=8, seed=8972, niter=25, nredo=1)
        gd_codes = idx.sa_encode(np.ascontiguousarray(gd_unit, dtype=np.float32))
        g_codes = idx.sa_encode(np.ascontiguousarray(g_unit, dtype=np.float32))
        gd_rec = idx.sa_decode(gd_codes)
        g_rec = idx.sa_decode(g_codes)
        info["gd_reconstruction_sq_l2_mean"] = float(np.mean(np.sum((gd_unit - gd_rec) ** 2, axis=1)))
        info["g_reconstruction_sq_l2_mean"] = float(np.mean(np.sum((g_unit - g_rec) ** 2, axis=1)))
        info["gd_codes_bytes"] = int(gd_codes.nbytes)
        info["g_codes_bytes"] = int(g_codes.nbytes)
        info["fit_elapsed_s"] = round(time.monotonic() - t_c0, 3)
        # Cross-verify LUT ADC vs native Faiss IndexPQ.search on 256 fit queries
        info["faiss_adc_parity"] = cpq.verify_adc_against_faiss(idx, cents, gd_codes, fit_unit[:256])
        codecs[f"PQ{m}"] = (idx, cents, {"gd_codes": gd_codes, "g_codes": g_codes})
        codec_stats[f"PQ{m}"] = info
        print(
            f"CODEC {family} PQ{m} PASS p_mse={info['p_reconstruction_sq_l2_mean']:.4f} "
            f"gd_mse={info['gd_reconstruction_sq_l2_mean']:.4f} g_mse={info['g_reconstruction_sq_l2_mean']:.4f} "
            f"adc_diff={info['faiss_adc_parity']['max_abs_diff']:.2e} s={info['fit_elapsed_s']}",
            flush=True,
        )
    del p_unit

    # 2. G5 Dev retrieval + Rule fitting & freezing (ZERO test scores touched here!)
    dev_scores: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    frozen_rules: dict[str, dict[str, dict[str, cpq.FrozenRule]]] = {}
    kd_diagnostics: list[dict] = []

    for prof in PROFILES:
        t_p0 = time.monotonic()
        space = "cosine" if prof == "Origin" else "negative_squared_l2_adc"
        if prof == "Origin":
            fit_sc = cpq.search_origin_a1b(fit_unit, gd_unit)["u_max"]
            saf_sc = cpq.search_origin_a1b(saf_unit, gd_unit)["u_max"]
            kd_sc = cpq.search_origin_a1b(kd_unit, gd_unit, query_labels=kd_labels)
        else:
            _idx, cents, cd = codecs[prof]
            fit_sc = cpq.search_pq_adc_a1b(fit_unit, cents, cd["gd_codes"])["u_max"]
            saf_sc = cpq.search_pq_adc_a1b(saf_unit, cents, cd["gd_codes"])["u_max"]
            kd_sc = cpq.search_pq_adc_a1b(kd_unit, cents, cd["gd_codes"], query_labels=kd_labels)
        dev_scores[prof] = {"fit_u": fit_sc, "saf_u": saf_sc, "kd": kd_sc}

        frozen_rules[prof] = {}
        kd_rf_base = int((kd_sc["true_ranks"] > 20).sum())
        for pct in TARGETS:
            frozen_rules[prof][str(pct)] = {}
            for method in _methods_for(family, prof, pct):
                rule = cpq.fit_threshold_rule(
                    model=family, profile=prof, score_space=space, method=method, target_pct=pct,
                    fit_scores=fit_sc, fit_features=fit_feat,
                    safety_scores=saf_sc, safety_features=saf_feat,
                )
                frozen_rules[prof][str(pct)][method] = rule
                # Kd diagnostic (verify rank_fail invariance)
                kd_tau = cpq.predict_rule(rule, kd_feat)
                kd_tp = int(((kd_sc["true_ranks"] <= 20) & (kd_sc["true_scores"].astype(np.float64) >= kd_tau)).sum())
                kd_rf = int((kd_sc["true_ranks"] > 20).sum())
                kd_tf = int(((kd_sc["true_ranks"] <= 20) & (kd_sc["true_scores"].astype(np.float64) < kd_tau)).sum())
                policy.require(kd_rf == kd_rf_base and kd_tp + kd_rf + kd_tf == len(kd_labels), "Kd rank invariance failed")
                kd_diagnostics.append({
                    "family": family, "profile": prof, "method": method, "target_fpir_pct": pct,
                    "kd_tp": kd_tp, "kd_n": len(kd_labels), "kd_tpir_pct": 100.0 * kd_tp / len(kd_labels),
                    "kd_rank_fail": kd_rf, "kd_threshold_fail": kd_tf,
                    "safety_fp": rule.safety_fp, "safety_n_u": rule.safety_non_mated_count,
                    "safety_fpir_pct": 100.0 * rule.safety_realized_fpir,
                    "safety_target_met": rule.safety_target_met,
                })
        print(f"G5_FIT {family} {prof} PASS kd_rank_fail={kd_rf_base} s={time.monotonic()-t_p0:.1f}", flush=True)

    # Seal frozen rules BEFORE touching official test scores
    rules_dir = out_dir / "frozen_rules"
    rules_dir.mkdir(parents=True, exist_ok=True)
    rules_payload = {
        prof: {pct: {m: r.as_dict() for m, r in mdict.items()} for pct, mdict in pdict.items()}
        for prof, pdict in frozen_rules.items()
    }
    rules_sha = policy.write_json_exclusive(rules_dir / f"{family}_frozen_rules.json", {
        "family": family,
        "sealed_before_test_eval": True,
        "fr_exposure": "potential_fr_exposed_5319" if family == "FT" else "no_survface_ft_pretrain_unknown",
        "fr_unseen_verified": False,
        "formal_fpir_guarantee": False,
        "rules": rules_payload,
    })

    # 3. Official G6/G7 test retrieval (exact A1b Origin cosine & PQ ADC)
    test_res: dict[str, dict[str, np.ndarray]] = {}
    for prof in PROFILES:
        t_t0 = time.monotonic()
        if prof == "Origin":
            k_sc = cpq.search_origin_a1b(k_unit, g_unit, query_labels=k_labels)
            u_sc = cpq.search_origin_a1b(u_unit, g_unit)
        else:
            _idx, cents, cd = codecs[prof]
            k_sc = cpq.search_pq_adc_a1b(k_unit, cents, cd["g_codes"], query_labels=k_labels)
            u_sc = cpq.search_pq_adc_a1b(u_unit, cents, cd["g_codes"])
        test_res[prof] = {
            "k_scores": k_sc["true_scores"],
            "k_ranks": k_sc["true_ranks"],
            "u_max": u_sc["u_max"],
        }
        print(f"TEST_SEARCH {family} {prof} top20={(k_sc['true_ranks']<=20).sum()}/{len(k_labels)} s={time.monotonic()-t_t0:.1f}", flush=True)

    # 4. Protocol B (Frozen threshold, FIRST) on official_all & dedup_mask sensitivity
    protocol_b_rows: list[dict] = []
    protocol_b_dedup_rows: list[dict] = []
    residuals_cache: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}

    for prof in PROFILES:
        ts = test_res[prof]
        for pct in TARGETS:
            for method, rule in frozen_rules[prof][str(pct)].items():
                k_tau = cpq.predict_rule(rule, k_feat)
                u_tau = cpq.predict_rule(rule, u_feat)
                residuals_cache[(prof, str(pct), method)] = {
                    "k_res": ts["k_scores"].astype(np.float64) - k_tau,
                    "u_res": ts["u_max"].astype(np.float64) - u_tau,
                    "k_ranks": ts["k_ranks"],
                }
                b_row, _, _ = _compute_b_row(
                    family=family, profile=prof, method=method, target_pct=pct, rule=rule,
                    k_scores=ts["k_scores"], k_ranks=ts["k_ranks"], k_ids=k_ids, u_max=ts["u_max"],
                    k_tau=k_tau, u_tau=u_tau, subset_tag="official_all",
                )
                protocol_b_rows.append(b_row)
                bd_row, _, _ = _compute_b_row(
                    family=family, profile=prof, method=method, target_pct=pct, rule=rule,
                    k_scores=ts["k_scores"], k_ranks=ts["k_ranks"], k_ids=k_ids, u_max=ts["u_max"],
                    k_tau=k_tau, u_tau=u_tau, k_mask=k_nondup, u_mask=u_nondup, subset_tag="dedup_mask",
                )
                protocol_b_dedup_rows.append(bd_row)

    # 5. Protocol A (Matched-FP ROC diagnostic, SEPARATE)
    four_way_core: list[dict] = []
    four_way_dedup: list[dict] = []
    eight_way_blocks: list[dict] = []
    control_blocks: list[dict] = []

    for pct in TARGETS:
        ps = str(pct)
        # 4-way core blocks (O0=Origin Constant, O1=Origin FBCC, P0=PQ_M Constant, P1=PQ_M FBCC)
        for m in PQ_MS:
            pf = f"PQ{m}"
            entries = {
                "O0": residuals_cache[("Origin", ps, "Constant")],
                "O1": residuals_cache[("Origin", ps, "FBCC")],
                "P0": residuals_cache[(pf, ps, "Constant")],
                "P1": residuals_cache[(pf, ps, "FBCC")],
            }
            blk = _joint_matched_block(block_name=f"{family}_4way_{pf}_{pct}pct", target_pct=pct, entries=entries, k_ids=k_ids)
            four_way_core.append(_four_way_transition(
                family, m, pct, blk, test_res["Origin"]["k_ranks"], test_res[pf]["k_ranks"], k_ids
            ))

            # Duplicate-masked sensitivity 4-way block
            entries_d = {
                k: {"k_res": v["k_res"][k_nondup], "u_res": v["u_res"][u_nondup], "k_ranks": v["k_ranks"][k_nondup]}
                for k, v in entries.items()
            }
            blk_d = _joint_matched_block(block_name=f"{family}_4way_dedup_{pf}_{pct}pct", target_pct=pct, entries=entries_d, k_ids=k_ids[k_nondup])
            four_way_dedup.append(_four_way_transition(
                family, m, pct, blk_d, test_res["Origin"]["k_ranks"][k_nondup], test_res[pf]["k_ranks"][k_nondup], k_ids[k_nondup]
            ))

        # 8-way M comparison block (all 4 profiles x Constant/FBCC)
        e8 = {
            f"{prof}_{meth}": residuals_cache[(prof, ps, meth)]
            for prof in PROFILES for meth in cpq.METHODS_CORE
        }
        eight_way_blocks.append(_strip_events(_joint_matched_block(block_name=f"{family}_8way_{pct}pct", target_pct=pct, entries=e8, k_ids=k_ids)))

        # 7-method control comparison block where all 7 methods exist
        for prof in PROFILES:
            ms = _methods_for(family, prof, pct)
            if set(ms) == set(cpq.METHODS_ALL):
                ec = {meth: residuals_cache[(prof, ps, meth)] for meth in cpq.METHODS_ALL}
                control_blocks.append(_strip_events(_joint_matched_block(block_name=f"{family}_ctrl7_{prof}_{pct}pct", target_pct=pct, entries=ec, k_ids=k_ids)))

    # 6. Optionally save raw per-profile scores & codebooks on F:
    if keep_raw:
        raw_mod_dir = out_dir / "raw" / family
        raw_mod_dir.mkdir(parents=True, exist_ok=True)
        for prof in PROFILES:
            np.save(raw_mod_dir / f"test_{prof}_k_scores.npy", test_res[prof]["k_scores"], allow_pickle=False)
            np.save(raw_mod_dir / f"test_{prof}_k_ranks.npy", test_res[prof]["k_ranks"], allow_pickle=False)
            np.save(raw_mod_dir / f"test_{prof}_u_max.npy", test_res[prof]["u_max"], allow_pickle=False)
            if prof != "Origin":
                _idx, cents, cd = codecs[prof]
                np.save(raw_mod_dir / f"{prof}_centroids.npy", cents, allow_pickle=False)
                np.save(raw_mod_dir / f"{prof}_g_codes.npy", cd["g_codes"], allow_pickle=False)
                np.save(raw_mod_dir / f"{prof}_gd_codes.npy", cd["gd_codes"], allow_pickle=False)

    return {
        "family": family,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "frozen_rules_sha256": rules_sha,
        "dev_extract_manifest_sha256": policy.sha_file(dev_emb_dir / "extraction_manifest.json"),
        "test_extract_manifest_sha256": policy.sha_file(test_emb_dir / "extraction_manifest.json"),
        "codec_stats": codec_stats,
        "kd_diagnostics": kd_diagnostics,
        "protocol_b": protocol_b_rows,
        "protocol_b_dedup": protocol_b_dedup_rows,
        "protocol_a_4way": four_way_core,
        "protocol_a_4way_dedup": four_way_dedup,
        "protocol_a_8way": eight_way_blocks,
        "protocol_a_controls7": control_blocks,
    }


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-dev-emb", type=Path, required=True)
    ap.add_argument("--ft-test-emb", type=Path, required=True)
    ap.add_argument("--parent-dev-emb", type=Path, required=True)
    ap.add_argument("--parent-test-emb", type=Path, required=True)
    ap.add_argument("--g4-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--keep-raw-results", action="store_true", default=True)
    ap.add_argument("--no-keep-raw-results", dest="keep_raw_results", action="store_false")
    args = ap.parse_args()

    t_all = time.monotonic()
    began = policy.kst_now()
    policy.require(not args.out_dir.exists(), f"Refusing to overwrite {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    sum_dir = args.out_dir / "summary"
    sum_dir.mkdir(parents=True, exist_ok=False)

    print("FIQA_LOAD verifying CR-FIQA(L) bundle...", flush=True)
    fiqa_lookup = _load_and_verify_fiqa()
    print(f"FIQA_LOAD OK entries={len(fiqa_lookup)}", flush=True)

    ft_res = _process_model("FT", args.ft_dev_emb, args.ft_test_emb, fiqa_lookup, args.out_dir, args.keep_raw_results)
    pa_res = _process_model("Parent", args.parent_dev_emb, args.parent_test_emb, fiqa_lookup, args.out_dir, args.keep_raw_results)

    # Storage cost table (theoretical 512D + 1024D reference arithmetic)
    cost_rows = [theoretical_storage(d, m, 3000) for d in (512, 1024) for m in (None, 32, 64, 128)]

    # Flatten CSVs into summary/
    all_b = ft_res["protocol_b"] + pa_res["protocol_b"]
    all_b_dedup = ft_res["protocol_b_dedup"] + pa_res["protocol_b_dedup"]
    all_a4 = ft_res["protocol_a_4way"] + pa_res["protocol_a_4way"]
    all_a4_dedup = ft_res["protocol_a_4way_dedup"] + pa_res["protocol_a_4way_dedup"]
    all_kd = ft_res["kd_diagnostics"] + pa_res["kd_diagnostics"]

    _write_csv(sum_dir / "protocol_b_fixed_thresholds.csv", all_b)
    _write_csv(sum_dir / "protocol_b_dedup_sensitivity.csv", all_b_dedup)
    _write_csv(sum_dir / "protocol_a_4way_core.csv", [
        {k: v for k, v in r.items() if k not in ("conditions", "combos_16", "delta_O_ci95_pp", "delta_P_ci95_pp", "interaction_ci95_pp")}
        | {
            "delta_O_ci95_low": r["delta_O_ci95_pp"][0], "delta_O_ci95_high": r["delta_O_ci95_pp"][1],
            "delta_P_ci95_low": r["delta_P_ci95_pp"][0], "delta_P_ci95_high": r["delta_P_ci95_pp"][1],
            "interaction_ci95_low": r["interaction_ci95_pp"][0], "interaction_ci95_high": r["interaction_ci95_pp"][1],
        }
        for r in all_a4
    ])
    _write_csv(sum_dir / "protocol_a_4way_dedup.csv", [
        {k: v for k, v in r.items() if k not in ("conditions", "combos_16", "delta_O_ci95_pp", "delta_P_ci95_pp", "interaction_ci95_pp")}
        | {
            "delta_O_ci95_low": r["delta_O_ci95_pp"][0], "delta_O_ci95_high": r["delta_O_ci95_pp"][1],
            "delta_P_ci95_low": r["delta_P_ci95_pp"][0], "delta_P_ci95_high": r["delta_P_ci95_pp"][1],
            "interaction_ci95_low": r["interaction_ci95_pp"][0], "interaction_ci95_high": r["interaction_ci95_pp"][1],
        }
        for r in all_a4_dedup
    ])
    _write_csv(sum_dir / "g5_kd_safety_diagnostics.csv", all_kd)
    _write_csv(sum_dir / "storage_cost_comparison.csv", cost_rows)

    ctrl_rows = []
    for blk in ft_res["protocol_a_controls7"] + pa_res["protocol_a_controls7"]:
        for meth, c in blk["conditions"].items():
            ctrl_rows.append({
                "block": blk["block"], "target_fpir_pct": blk["target_fpir_pct"],
                "requested_fp": blk["requested_fp"], "matched_fp": blk["matched_fp"],
                "tie_adjusted": blk["tie_adjusted"], "method": meth, **c,
            })
    _write_csv(sum_dir / "protocol_a_controls_7method.csv", ctrl_rows)

    e8_rows = []
    for blk in ft_res["protocol_a_8way"] + pa_res["protocol_a_8way"]:
        for name, c in blk["conditions"].items():
            e8_rows.append({
                "block": blk["block"], "target_fpir_pct": blk["target_fpir_pct"],
                "requested_fp": blk["requested_fp"], "matched_fp": blk["matched_fp"],
                "tie_adjusted": blk["tie_adjusted"], "condition": name, **c,
            })
    _write_csv(sum_dir / "protocol_a_8way_m_comparison.csv", e8_rows)

    full_summary = {
        "schema": "btnet-campaign.g5-g7.v1",
        "status": "PASS",
        "began_kst": began,
        "ended_kst": policy.kst_now(),
        "elapsed_s": round(time.monotonic() - t_all, 3),
        "keep_raw_results": args.keep_raw_results,
        "policy_mode": "academic_distribution_basis_researcher_override",
        "real_face_authority_confirmed": False,
        "institutional_irb_determination": "unverified_pending_before_submission",
        "formal_fpir_guarantee": False,
        "g4_summary_sha256": policy.sha_file(args.g4_dir / "g4_crossval_summary.json"),
        "fiqa_attribution": "CR-FIQA(L), Boutros et al., CVPRW 2023, Fraunhofer IGD, CC BY-NC 4.0, MS1MV2 lineage",
        "fiqa_quality_npy_sha256": policy.FIQA_QUALITY_SHA256,
        "FT_meta": {
            "elapsed_s": ft_res["elapsed_s"],
            "frozen_rules_sha256": ft_res["frozen_rules_sha256"],
            "dev_extract_manifest_sha256": ft_res["dev_extract_manifest_sha256"],
            "test_extract_manifest_sha256": ft_res["test_extract_manifest_sha256"],
            "codec_stats": ft_res["codec_stats"],
        },
        "Parent_meta": {
            "elapsed_s": pa_res["elapsed_s"],
            "frozen_rules_sha256": pa_res["frozen_rules_sha256"],
            "dev_extract_manifest_sha256": pa_res["dev_extract_manifest_sha256"],
            "test_extract_manifest_sha256": pa_res["test_extract_manifest_sha256"],
            "codec_stats": pa_res["codec_stats"],
        },
        "protocol_a_4way_core": all_a4,
        "protocol_a_8way": ft_res["protocol_a_8way"] + pa_res["protocol_a_8way"],
        "protocol_a_controls7": ft_res["protocol_a_controls7"] + pa_res["protocol_a_controls7"],
        "storage_cost": cost_rows,
    }
    policy.write_json_exclusive(sum_dir / "summary.json", full_summary)

    how_to_read = """# BTNet SurvFace G5–G7 PQ & FBCC 결과 해석 안내

1. **파일 읽기 순서**: `HOW_TO_READ.md` → `summary.json` → `protocol_a_4way_core.csv` → `protocol_a_controls_7method.csv` → `protocol_b_fixed_thresholds.csv` → `protocol_a_8way_m_comparison.csv` → `protocol_a_4way_dedup.csv` → `storage_cost_comparison.csv`.
2. **Protocol A vs Protocol B 분리**:
   - `protocol_a_*`: 시험 U의 사후 잔차 절단점으로 오탐 수(`matched_fp`)를 동일하게 맞춘 **ROC 진단**입니다. 배포·보정 규칙으로 사용할 수 없습니다.
   - `protocol_b_*`: G5 개발 분할(`fit` 744명 / `safety` 320명)에서 동결한 `tau(q)`를 시험 `K/U`에 그대로 적용한 **독립 보정 고정 임계값** 결과입니다. `target_met_on_test`는 반올림 전 `100 * FP <= target_pct * n_U`로 판정합니다.
3. **한계 명시**:
   - BTNet FT의 개발 분할(`P/Gd/Kd/fit/safety`)은 FR 학습 5,319명 잠재 노출 가능성이 있어 `fr_unseen_verified=False`로 기록합니다.
   - 모든 안전 보정은 경험적 `safety`이며 `formal_fpir_guarantee=False`입니다.
   - Gate 0은 학술 배포 근거 기반 연구자 명시 승인으로 수행했으며 기관 IRB 판정은 투고 전 별도 확인이 필요합니다.
"""
    (sum_dir / "HOW_TO_READ.md").write_text(how_to_read, encoding="utf-8", newline="\n")

    bundle_files = sorted(p for p in sum_dir.iterdir() if p.is_file())
    uncomp = sum(p.stat().st_size for p in bundle_files)
    bundle_path = args.out_dir / "summary_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in bundle_files:
            zf.write(p, arcname=p.name)
    bundle_index = {
        "bundle_file": bundle_path.name,
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": policy.sha_file(bundle_path),
        "file_count": len(bundle_files),
        "uncompressed_bytes": uncomp,
        "estimated_tokens_utf8_div3": math.ceil(uncomp / 3),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": policy.sha_file(p)} for p in bundle_files},
    }
    policy.write_json_exclusive(sum_dir / "bundle_index.json", bundle_index)

    rec_sha = policy.write_json_exclusive(policy.CAMPAIGN_SUPPORT_DIR / "05_g5_g7_receipt.json", {
        "schema": "btnet-campaign.g5-g7-receipt.v1",
        "status": "PASS",
        "out_dir": str(args.out_dir),
        "elapsed_s": full_summary["elapsed_s"],
        "summary_sha256": policy.sha_file(sum_dir / "summary.json"),
        "summary_bundle_sha256": bundle_index["bundle_sha256"],
        "ft_frozen_rules_sha256": ft_res["frozen_rules_sha256"],
        "parent_frozen_rules_sha256": pa_res["frozen_rules_sha256"],
    })
    print(f"G5_G7_ALL PASS elapsed={full_summary['elapsed_s']}s bundle={bundle_path.stat().st_size}B receipt_sha={rec_sha}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
