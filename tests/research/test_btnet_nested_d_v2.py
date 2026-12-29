"""Unit and synthetic oracle tests for ``research.btnet_campaign.nested_calibration_v2``."""

from __future__ import annotations

import numpy as np
import pytest

from research.btnet_campaign import calibration_pq as cpq
from research.btnet_campaign import nested_calibration_v2 as ncv2


def _synthetic_cal_data(seed: int = 20261226):
    rng = np.random.default_rng(seed)
    n_fit, n_saf = 600, 300
    fit_res = np.log2(rng.integers(8, 80, size=n_fit))
    saf_res = np.log2(rng.integers(8, 80, size=n_saf))
    fit_norm = rng.normal(19.0, 2.4, size=n_fit)
    saf_norm = rng.normal(19.0, 2.4, size=n_saf)
    fit_fiqa = rng.normal(0.7, 0.35, size=n_fit)
    saf_fiqa = rng.normal(0.7, 0.35, size=n_saf)
    # Piecewise jump at 14.5 px (log2=3.858) + inverted-U FIQA + norm effect
    step_fit = np.where(fit_res <= np.log2(14.5), 0.16, 0.0)
    step_saf = np.where(saf_res <= np.log2(14.5), 0.16, 0.0)
    fit_sc = (
        0.42
        + step_fit
        - 0.03 * (fit_res - 4.5)
        - 0.08 * (fit_fiqa - 0.7) ** 2
        - 0.01 * (fit_norm - 19.0)
        + rng.normal(0.0, 0.03, size=n_fit)
    )
    saf_sc = (
        0.42
        + step_saf
        - 0.03 * (saf_res - 4.5)
        - 0.08 * (saf_fiqa - 0.7) ** 2
        - 0.01 * (saf_norm - 19.0)
        + rng.normal(0.0, 0.03, size=n_saf)
    )
    return (
        fit_sc,
        {"log2_res": fit_res, "raw_norm": fit_norm, "fiqa_score": fit_fiqa},
        saf_sc,
        {"log2_res": saf_res, "raw_norm": saf_norm, "fiqa_score": saf_fiqa},
    )


def test_legacy_7_methods_exact_parity_with_calibration_pq():
    fit_sc, fit_f, saf_sc, saf_f = _synthetic_cal_data()
    for mth in ncv2.METHODS_LEGACY_7:
        for tgt in (20, 5, 1):
            r_old = cpq.fit_threshold_rule(
                model="FT",
                profile="PQ64",
                score_space="negative_squared_l2_adc",
                method=mth,
                target_pct=tgt,
                fit_scores=fit_sc,
                fit_features=fit_f,
                safety_scores=saf_sc,
                safety_features=saf_f,
            )
            r_new = ncv2.fit_nested_threshold_rule(
                model="FT",
                profile="PQ64",
                score_space="negative_squared_l2_adc",
                method=mth,
                target_pct=tgt,
                fit_scores=fit_sc,
                fit_features=fit_f,
                safety_scores=saf_sc,
                safety_features=saf_f,
            )
            tau_old = cpq.predict_rule(r_old, saf_f)
            tau_new = ncv2.predict_nested_rule(r_new, saf_f)
            assert np.max(np.abs(tau_old - tau_new)) < 1e-12
            assert abs(r_old.safety_offset - r_new.safety_offset) < 1e-12


def test_exact_nesting_reduction_d_to_c_and_d_to_b():
    fit_sc, fit_f, saf_sc, saf_f = _synthetic_cal_data()

    # 1. Constant FIQA -> D and D_lin reduce identically to C (< 1e-12)
    zf_fit = dict(fit_f, fiqa_score=np.full_like(fit_f["fiqa_score"], 0.65))
    zf_saf = dict(saf_f, fiqa_score=np.full_like(saf_f["fiqa_score"], 0.65))
    rc = ncv2.fit_nested_threshold_rule(
        model="FT", profile="PQ64", score_space="negative_squared_l2_adc",
        method="Resolution+Norm", target_pct=5,
        fit_scores=fit_sc, fit_features=zf_fit, safety_scores=saf_sc, safety_features=zf_saf,
    )
    rd = ncv2.fit_nested_threshold_rule(
        model="FT", profile="PQ64", score_space="negative_squared_l2_adc",
        method="Resolution+Norm+FIQA", target_pct=5,
        fit_scores=fit_sc, fit_features=zf_fit, safety_scores=saf_sc, safety_features=zf_saf,
    )
    rdlin = ncv2.fit_nested_threshold_rule(
        model="FT", profile="PQ64", score_space="negative_squared_l2_adc",
        method="Resolution+Norm+FIQA_linear", target_pct=5,
        fit_scores=fit_sc, fit_features=zf_fit, safety_scores=saf_sc, safety_features=zf_saf,
    )
    assert np.all(np.asarray(rd.coefficients[5:]) == 0.0)
    assert abs(rdlin.coefficients[5]) == 0.0
    assert np.max(np.abs(ncv2.predict_nested_rule(rc, zf_saf) - ncv2.predict_nested_rule(rd, zf_saf))) < 1e-12
    assert np.max(np.abs(ncv2.predict_nested_rule(rc, zf_saf) - ncv2.predict_nested_rule(rdlin, zf_saf))) < 1e-12

    # 2. Constant Resolution & Norm -> D reduces identically to B (FBCC) (< 1e-12)
    zr_fit = {
        "log2_res": np.full_like(fit_f["log2_res"], 4.5),
        "raw_norm": np.full_like(fit_f["raw_norm"], 19.0),
        "fiqa_score": fit_f["fiqa_score"],
    }
    zr_saf = {
        "log2_res": np.full_like(saf_f["log2_res"], 4.5),
        "raw_norm": np.full_like(saf_f["raw_norm"], 19.0),
        "fiqa_score": saf_f["fiqa_score"],
    }
    rb = ncv2.fit_nested_threshold_rule(
        model="Parent", profile="PQ64", score_space="negative_squared_l2_adc",
        method="FBCC", target_pct=5,
        fit_scores=fit_sc, fit_features=zr_fit, safety_scores=saf_sc, safety_features=zr_saf,
    )
    rdb = ncv2.fit_nested_threshold_rule(
        model="Parent", profile="PQ64", score_space="negative_squared_l2_adc",
        method="Resolution+Norm+FIQA", target_pct=5,
        fit_scores=fit_sc, fit_features=zr_fit, safety_scores=saf_sc, safety_features=zr_saf,
    )
    assert np.all(np.asarray(rdb.coefficients[1:5]) == 0.0)
    assert np.max(np.abs(ncv2.predict_nested_rule(rb, zr_saf) - ncv2.predict_nested_rule(rdb, zr_saf))) < 1e-12


def test_symmetric_spline_fixes_legacy_resolution_fiqa_step_loss():
    rng = np.random.default_rng(77)
    n = 800
    res = np.log2(rng.choice([12, 14, 24, 48], size=n))
    fiqa = rng.normal(0.5, 0.3, size=n)
    # Sharp step jump below log2(15) that requires hinge spline on log2_res
    y = np.where(res < np.log2(15), 0.70, 0.35) + rng.normal(0.0, 0.015, size=n)
    ff = {"log2_res": res[:500], "raw_norm": np.ones(500), "fiqa_score": fiqa[:500]}
    vf = {"log2_res": res[500:], "raw_norm": np.ones(300), "fiqa_score": fiqa[500:]}
    fy, vy = y[:500], y[500:]

    r_legacy = ncv2.fit_nested_threshold_rule(
        model="FT", profile="Origin", score_space="cosine",
        method="Resolution+FIQA", target_pct=5,
        fit_scores=fy, fit_features=ff, safety_scores=vy, safety_features=vf,
    )
    r_fixed = ncv2.fit_nested_threshold_rule(
        model="FT", profile="Origin", score_space="cosine",
        method="Resolution_spline+FIQA_spline", target_pct=5,
        fit_scores=fy, fit_features=ff, safety_scores=vy, safety_features=vf,
    )
    # Evaluate raw un-offset fit pinball loss on held-out slice
    e_leg = vy - (ncv2.predict_nested_rule(r_legacy, vf) - r_legacy.safety_offset)
    e_fix = vy - (ncv2.predict_nested_rule(r_fixed, vf) - r_fixed.safety_offset)
    pin_leg = float(np.mean(np.maximum(0.95 * e_leg, -0.05 * e_leg)))
    pin_fix = float(np.mean(np.maximum(0.95 * e_fix, -0.05 * e_fix)))
    assert pin_fix < pin_leg * 0.75


def test_fairness_audit_and_fast_adc_and_holm():
    fit_sc, fit_f, saf_sc, saf_f = _synthetic_cal_data()
    rules = {
        m: ncv2.fit_nested_threshold_rule(
            model="FT", profile="PQ64", score_space="negative_squared_l2_adc",
            method=m, target_pct=5,
            fit_scores=fit_sc, fit_features=fit_f, safety_scores=saf_sc, safety_features=saf_f,
        )
        for m in ncv2.METHODS_10
    }
    audit = ncv2.audit_method_fairness(rules, fit_f, saf_f)
    assert audit["fairness_verified"] is True and audit["submatrix_nesting_bit_exact"] is True

    # 0-ULP fast_adc_top1 parity
    rng = np.random.default_rng(8972)
    q = rng.normal(size=(96, 512)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for m_sub in (32, 64, 128):
        cents = rng.normal(size=(m_sub, 256, 512 // m_sub)).astype(np.float32)
        gcodes = rng.integers(0, 256, size=(120, m_sub), dtype=np.uint8)
        ref = cpq._adc_scores_chunk(q, cents, gcodes).max(axis=1)
        got = ncv2.fast_adc_top1(q, cents, gcodes, chunk_size=32)
        assert np.array_equal(ref, got)
        lbls = rng.integers(0, 120, size=96, dtype=np.int64)
        _t20, ref_ts, ref_rk = cpq._rank_block_a1b_np(cpq._adc_scores_chunk(q, cents, gcodes), lbls)
        got_m = ncv2.fast_adc_mated(q, cents, gcodes, lbls, chunk_size=32)
        assert np.array_equal(ref_ts, got_m["true_scores"]) and np.array_equal(ref_rk, got_m["true_ranks"])

    # Holm-Bonferroni monotonicity & step-down exact check
    adj = ncv2.holm_bonferroni([0.04, 0.001, 0.20, 0.015])
    assert np.allclose(adj, [0.08, 0.004, 0.20, 0.045])
