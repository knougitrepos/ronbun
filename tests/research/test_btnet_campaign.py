"""Unit tests for research.btnet_campaign (no real faces, no BTNet weights loaded)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from research.btnet_campaign import calibration_pq as cpq
from research.btnet_campaign import policy
from research.btnet_campaign.stage5_7_pq_fbcc import _four_way_transition, _joint_matched_block
from research.btnet_g3.evaluator import evaluate_full_a0
from research.btnet_survface.decisions import FrozenValues, Panel, matched_A, recovery
from research.calibration.continuous import fit_continuous_threshold


def test_gate0_receipt_academic_override_does_not_fabricate_institutional_approval(tmp_path: Path):
    p, digest = policy.write_gate0_academic_basis_receipt(support_dir=tmp_path)
    doc = policy.read_json(p)
    assert doc["academic_distribution_basis_confirmed"] is True
    assert doc["researcher_override_approved"] is True
    assert doc["real_face_authority_confirmed"] is False
    assert doc["institutional_irb_determination"] == "unverified_pending_before_submission"
    assert len(digest) == 64

    app_path, _ = policy.write_stage_approval_receipt(
        "test_app.json",
        "Gate1_P_smoke_FT_8",
        "tok_12345678",
        {"gate0": digest},
        {"max_images": 8},
        support_dir=tmp_path,
    )
    info = policy.verify_stage_authorization(
        app_path, p, "Gate1_P_smoke_FT_8", expected_token="tok_12345678"
    )
    assert info["authorized"] is True
    assert info["real_face_authority_confirmed"] is False


def test_calibration_matches_existing_continuous_module_and_all_7_methods_converge():
    rng = np.random.default_rng(1234)
    n_fit, n_saf = 400, 200
    fit_fiqa = rng.normal(0.5, 0.3, size=n_fit)
    saf_fiqa = rng.normal(0.5, 0.3, size=n_saf)
    fit_res = np.log2(rng.integers(10, 60, size=n_fit))
    saf_res = np.log2(rng.integers(10, 60, size=n_saf))
    fit_norm = rng.normal(13.0, 1.0, size=n_fit)
    saf_norm = rng.normal(13.0, 1.0, size=n_saf)
    fit_sc = 0.25 + 0.08 * fit_fiqa + rng.normal(0, 0.05, size=n_fit)
    saf_sc = 0.25 + 0.08 * saf_fiqa + rng.normal(0, 0.05, size=n_saf)

    # Compare Constant & FBCC against research.calibration.continuous (add 2 dummy mated rows ignored by fit/safety)
    cal_df = pd.DataFrame({
        "sample_id": [f"s{i}" for i in range(n_fit + n_saf)] + ["m0", "m1"],
        "identity_id": [f"id{i}" for i in range(n_fit + n_saf)] + ["mid0", "mid1"],
        "is_mated": [False] * (n_fit + n_saf) + [True, True],
        "score": np.concatenate([fit_sc, saf_sc, [0.9, 0.9]]),
        "fiqa_score": np.concatenate([fit_fiqa, saf_fiqa, [1.0, 1.0]]),
    })
    labels = pd.Series(["fit"] * n_fit + ["safety"] * n_saf + ["fit", "safety"], index=cal_df.index)

    for legacy_m, new_m in (("continuous_const", "Constant"), ("continuous_fiqa", "FBCC")):
        ref = fit_continuous_threshold(
            cal_df, target_fpir=0.05, method=legacy_m, score_space="cosine", partition_labels=labels
        )
        got = cpq.fit_threshold_rule(
            model="FT", profile="Origin", score_space="cosine", method=new_m, target_pct=5,
            fit_scores=fit_sc, fit_features={"fiqa_score": fit_fiqa},
            safety_scores=saf_sc, safety_features={"fiqa_score": saf_fiqa},
        )
        ref_tau = ref.predict(cal_df.iloc[n_fit:n_fit + n_saf])
        got_tau = cpq.predict_rule(got, {"fiqa_score": saf_fiqa})
        assert np.max(np.abs(ref_tau - got_tau)) < 1e-12
        assert got.safety_target_met is True

    # Ensure all 7 methods converge & satisfy safety budget
    fit_f = {"fiqa_score": fit_fiqa, "log2_res": fit_res, "raw_norm": fit_norm}
    saf_f = {"fiqa_score": saf_fiqa, "log2_res": saf_res, "raw_norm": saf_norm}
    for m in cpq.METHODS_ALL:
        r = cpq.fit_threshold_rule(
            model="FT", profile="Origin", score_space="cosine", method=m, target_pct=5,
            fit_scores=fit_sc, fit_features=fit_f, safety_scores=saf_sc, safety_features=saf_f,
        )
        assert r.optimizer_success is True
        assert r.safety_target_met is True
        assert r.safety_fp * 100 <= 5 * n_saf


def test_pq_adc_lut_matches_faiss_and_ranks_beyond_20():
    rng = np.random.default_rng(77)
    p = rng.normal(size=(600, 512)).astype(np.float32)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    g = rng.normal(size=(40, 512)).astype(np.float32)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    q = rng.normal(size=(30, 512)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    labels = rng.integers(0, 40, size=30, dtype=np.int64)

    idx, cents, info = cpq.fit_pq_codec(p, m=32, nbits=8, seed=8972, niter=5, nredo=1)
    assert info["centroid_bytes"] == 512 * 256 * 4
    codes = idx.sa_encode(g)
    parity = cpq.verify_adc_against_faiss(idx, cents, codes, q, atol=1e-5)
    assert parity["ok"] is True

    res = cpq.search_pq_adc_a1b(q, cents, codes, query_labels=labels, chunk_size=10)
    assert res["true_ranks"].shape == (30,)
    assert np.all((res["true_ranks"] >= 1) & (res["true_ranks"] <= 40))
    assert np.all(np.isfinite(res["true_scores"]))
    assert np.any(res["true_ranks"] > 20)


def test_matched_a_and_recovery_agree_with_g2_reference():
    rng = np.random.default_rng(2026)
    nk, nu = 50, 80
    k_keys = tuple(f"k{i}" for i in range(nk))
    u_keys = tuple(f"u{i}" for i in range(nu))
    k_ids = np.array([f"id{i%10}" for i in range(nk)], dtype=str)

    o_ranks = rng.integers(1, 35, size=nk)
    p_ranks = rng.integers(1, 35, size=nk)
    o_k = rng.normal(0.5, 0.2, size=nk)
    o_u = np.round(rng.normal(0.2, 0.2, size=nu), 2)  # deliberate ties
    p_k = rng.normal(0.4, 0.2, size=nk)
    p_u = np.round(rng.normal(0.15, 0.2, size=nu), 2)
    tau_o0_k, tau_o0_u = np.zeros(nk), np.zeros(nu)
    tau_o1_k, tau_o1_u = rng.normal(0, 0.05, size=nk), rng.normal(0, 0.05, size=nu)
    tau_p0_k, tau_p0_u = np.zeros(nk), np.zeros(nu)
    tau_p1_k, tau_p1_u = rng.normal(0, 0.05, size=nk), rng.normal(0, 0.05, size=nu)

    pan_o = Panel(k_keys, u_keys, tuple(int(x) for x in o_ranks), tuple(float(x) for x in o_k), tuple(float(x) for x in o_u))
    pan_p = Panel(k_keys, u_keys, tuple(int(x) for x in p_ranks), tuple(float(x) for x in p_k), tuple(float(x) for x in p_u))
    ref_blk = matched_A({
        "O0": (pan_o, FrozenValues(tuple(tau_o0_k), tuple(tau_o0_u))),
        "O1": (pan_o, FrozenValues(tuple(tau_o1_k), tuple(tau_o1_u))),
        "P0": (pan_p, FrozenValues(tuple(tau_p0_k), tuple(tau_p0_u))),
        "P1": (pan_p, FrozenValues(tuple(tau_p1_k), tuple(tau_p1_u))),
    }, 10)
    ref_rec = recovery(pan_o, pan_p, ref_blk)

    got_blk = _joint_matched_block(
        block_name="test", target_pct=10, k_ids=k_ids,
        entries={
            "O0": {"k_res": o_k - tau_o0_k, "u_res": o_u - tau_o0_u, "k_ranks": o_ranks},
            "O1": {"k_res": o_k - tau_o1_k, "u_res": o_u - tau_o1_u, "k_ranks": o_ranks},
            "P0": {"k_res": p_k - tau_p0_k, "u_res": p_u - tau_p0_u, "k_ranks": p_ranks},
            "P1": {"k_res": p_k - tau_p1_k, "u_res": p_u - tau_p1_u, "k_ranks": p_ranks},
        },
    )
    got_tr = _four_way_transition("FT", 64, 10, got_blk, o_ranks, p_ranks, k_ids)

    assert got_blk["matched_fp"] == ref_blk["matched_fp"]
    assert got_tr["loss_L"] == ref_rec["loss"]
    assert got_tr["loss_rank_fail"] == ref_rec["rank_loss"]
    assert got_tr["recovered_count"] == ref_rec["recovery_count"]
    assert got_tr["delta_P_tp"] == ref_rec["delta_p_count"]
    assert got_tr["delta_O_tp"] == ref_rec["delta_o_count"]
    assert sum(got_tr["combos_16"].values()) == nk
    assert math.isclose(got_tr["interaction_pp"], ref_rec["interaction_pp"], abs_tol=1e-12)


def test_g_branch_reordering_preserves_a0_exactness():
    rng = torch.Generator().manual_seed(99)
    g_raw = torch.randn(50, 512, generator=rng) * 0.5 + 1.0
    g_lbl = torch.cat([torch.arange(25), torch.randint(0, 25, (25,), generator=rng)])
    k_raw = torch.randn(40, 512, generator=rng)
    k_lbl = torch.randint(0, 25, (40,), generator=rng)
    u_raw = torch.randn(60, 512, generator=rng)
    perm = torch.randperm(50, generator=rng)
    inv = torch.argsort(perm)
    # Simulate saving in source order and reordering via g_branch_order
    g_saved = g_raw[inv]
    r1 = evaluate_full_a0(g_raw, g_lbl, k_raw, k_lbl, u_raw, 25, model_uid="m1", is_ft=False)
    r2 = evaluate_full_a0(g_saved[perm], g_lbl[inv][perm], k_raw, k_lbl, u_raw, 25, model_uid="m2", is_ft=False)
    assert torch.equal(r1["gallery_templates"].unit, r2["gallery_templates"].unit)
    assert r1["grid_result"]["auc"] == r2["grid_result"]["auc"]
