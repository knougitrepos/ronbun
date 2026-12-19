"""CPU unit tests for four-way Origin vs PQ64 equal-FP FBCC gain comparison."""
from __future__ import annotations

import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.experiments import survface_origin_pq64_gain as mod


# Unmodified score/threshold tokens and v1 offsets at CSV lines 2041672,
# 1483486, 3243803 and 285028. The 5% case is PQ64, the others are Origin.
BOUNDARIES = {
    0.20: ("0.60479956865310669", "0.60725688934326194", "-0.0024573206901553619"),
    0.10: ("0.66325575113296509", "0.66510277986526511", "-0.0018470287323001375"),
    0.05: ("-0.65160548686981201", "-0.65358650684356667", "0.0019810199737545502"),
    0.01: ("0.82586580514907837", "0.82594410393158302", "-7.8298782504759843e-05"),
}


def _boundary_scores(path: Path, *, missing_hit=False):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow("target profile stage threshold sample_id identity_id role is_mated "
                   "top_k_correct score true_identity_score".split())
        for target, (score, threshold, _) in BOUNDARIES.items():
            budget = int(100 * target)
            above = math.nextafter(float(score), math.inf)
            for profile, method in mod.FOUR_CONDITIONS:
                prefix = [target, profile, method, threshold]
                # The original decimal is exactly the first rejected unknown.
                for i in range(100):
                    s = above if i < budget else score if i == budget else -1
                    w.writerow([*prefix, f"u{i}", "", "test_unknown_probe", False, False, s, ""])
                # A high Top-1 score cannot substitute for acceptance of the genuine identity.
                for i, g in enumerate(("" if missing_hit else score, above, "")):
                    w.writerow([*prefix, f"r{i}", f"id{i}", "test_registered_probe", True, i < 2, 1, g])


def test_raw_decimal_boundaries_and_saved_offsets_replay(tmp_path):
    scores = tmp_path / mod.SCORES_FILE
    _boundary_scores(scores)
    arrays = mod._read_test_residuals(scores)
    rows, gains = [], []
    for target, (score, threshold, old_offset) in BOUNDARIES.items():
        first_rejected = float(score) - float(threshold)
        expected = math.nextafter(first_rejected, math.inf)
        assert first_rejected >= float(old_offset)
        # Adding the offset first incorrectly accepts this rejected boundary.
        assert float(score) >= float(threshold) + expected
        for a in arrays[target].values():
            assert a["unknown_residuals"][int(100 * target)] == first_rejected
            assert a["mated_residuals"][0] == first_rejected
            assert np.isnan(a["mated_residuals"][2])
        conditions, gain = mod.compute_four_way_matched_fp(arrays[target], target_fpir=target, resamples=100)
        assert all(r["residual_offset"] == expected and r["tp"] == 1 for r in conditions)
        assert gain["common_matched_fp"] == int(100 * target)
        rows.extend(conditions)
        gains.append(gain)
    mod._write_csv(tmp_path / mod.CONDITIONS_FILE, pd.DataFrame(rows))
    mod._write_csv(tmp_path / mod.GAIN_FILE, pd.DataFrame(gains))
    replay = mod.replay_saved_counts(scores, tmp_path)
    assert replay["verified_conditions"] == 16
    for check, row in zip(replay["checks"], rows, strict=True):
        assert check["offset_hex"] == row["residual_offset"].hex()
        assert (check["fp"], check["tp"]) == (row["common_matched_fp"], 1)

    # Replay must use the stored offset, even if recalculating it would pass.
    off = rows[0]["residual_offset"]
    rows[0]["residual_offset"] = math.nextafter(off, -math.inf)
    mod._write_csv(tmp_path / mod.CONDITIONS_FILE, pd.DataFrame(rows))
    with pytest.raises(ValueError, match="A replay mismatch"):
        mod.replay_saved_counts(scores, tmp_path)
    rows[0]["residual_offset"] = math.nextafter(off, math.inf)
    mod._write_csv(tmp_path / mod.CONDITIONS_FILE, pd.DataFrame(rows))
    with pytest.raises(ValueError, match="Noncanonical"):
        mod.replay_saved_counts(scores, tmp_path)


def test_missing_top20_genuine_is_invalid(tmp_path):
    scores = tmp_path / mod.SCORES_FILE
    _boundary_scores(scores, missing_hit=True)
    with pytest.raises(ValueError, match="Invalid score"):
        mod._read_test_residuals(scores)


def _synthetic_four_way(*, tie_block_on_pq: bool = False):
    rng = np.random.default_rng(42)
    n_unk = 200
    n_reg = 120
    ids = np.array([f"id_{i // 4:03d}" for i in range(n_reg)], dtype=str)

    # Unknown residuals
    u_oc = rng.normal(0.0, 1.0, size=n_unk)
    u_of = rng.normal(0.0, 1.0, size=n_unk)
    u_pc = rng.normal(0.0, 1.0, size=n_unk)
    u_pf = rng.normal(0.0, 1.0, size=n_unk)
    if tie_block_on_pq:
        # Force a 5-way tie spanning the 10% (20) cutoff in pq_const so common_matched_fp drops below 20
        u_pc_sorted = np.sort(u_pc)
        tie_val = u_pc_sorted[-20]
        u_pc = u_pc_sorted.copy()
        u_pc[-22:-17] = tie_val

    topk_o = np.ones(n_reg, dtype=bool)
    topk_p = np.ones(n_reg, dtype=bool)
    topk_p[:10] = False

    # Construct mated residuals so Origin gain > PQ64 gain (negative DiD)
    m_oc = np.full(n_reg, -10.0)
    m_of = np.full(n_reg, -10.0)
    m_pc = np.full(n_reg, -10.0)
    m_pf = np.full(n_reg, -10.0)
    m_oc[:30] = 10.0
    m_of[:50] = 10.0  # Origin gain = +20
    m_pc[10:20] = 10.0
    m_pf[10:28] = 10.0  # PQ64 gain = +8 -> DiD = -12

    return {
        ("origin_1024", "continuous_const"): dict(
            unknown_residuals=u_oc, mated_residuals=m_oc, top_k_correct=topk_o,
            mated_identities=ids, threshold_min=0.5, threshold_max=0.5,
        ),
        ("origin_1024", "continuous_fiqa"): dict(
            unknown_residuals=u_of, mated_residuals=m_of, top_k_correct=topk_o,
            mated_identities=ids, threshold_min=0.4, threshold_max=0.6,
        ),
        ("pq_1024_m64_b8", "continuous_const"): dict(
            unknown_residuals=u_pc, mated_residuals=m_pc, top_k_correct=topk_p,
            mated_identities=ids, threshold_min=-0.5, threshold_max=-0.5,
        ),
        ("pq_1024_m64_b8", "continuous_fiqa"): dict(
            unknown_residuals=u_pf, mated_residuals=m_pf, top_k_correct=topk_p,
            mated_identities=ids, threshold_min=-0.7, threshold_max=-0.3,
        ),
    }


def test_four_way_equal_fp_negative_did_and_non_splitting_ties():
    arrays = _synthetic_four_way(tie_block_on_pq=True)
    cond_rows, gain_row = mod.compute_four_way_matched_fp(arrays, target_fpir=0.10, resamples=200, seed=8972)

    assert len(cond_rows) == 4
    # Requested budget is 20, but a 5-way tie spans ranks 18..22 -> must drop to 17 without splitting
    assert gain_row["requested_fp"] == 20
    assert gain_row["common_matched_fp"] == 17
    assert gain_row["tie_adjusted"] is True
    assert all(r["common_matched_fp"] == 17 for r in cond_rows)
    for row in cond_rows:
        neg = arrays[row["profile"], row["method"]]["unknown_residuals"]
        assert np.count_nonzero(neg >= row["residual_offset"]) == 17
        assert row["residual_offset"] == math.nextafter(float(np.sort(neg)[-18]), math.inf)

    # Verify exact TP, gains, and negative DiD are reported faithfully
    assert gain_row["origin_const_tp"] == 30
    assert gain_row["origin_fbcc_tp"] == 50
    assert gain_row["origin_gain_tp"] == 20
    assert gain_row["pq64_const_tp"] == 10
    assert gain_row["pq64_fbcc_tp"] == 18
    assert gain_row["pq64_gain_tp"] == 8
    assert gain_row["pq64_minus_origin_gain_tp"] == -12
    assert gain_row["pq64_fbcc_minus_origin_const_tp"] == -12
    assert gain_row["ci_conditioning_note"] == mod.CI_CONDITIONING_NOTE


def test_tied_highest_group_can_force_zero_fp_and_genuine_equality_is_accepted():
    arrays = _synthetic_four_way()
    first_rejected = 0.125
    offset = math.nextafter(first_rejected, math.inf)
    for a in arrays.values():
        a["unknown_residuals"][:] = first_rejected
        a["mated_residuals"][:] = first_rejected
        a["mated_residuals"][0] = offset
    conditions, gain = mod.compute_four_way_matched_fp(arrays, target_fpir=0.01, resamples=100)
    assert (gain["requested_fp"], gain["common_matched_fp"], gain["tie_adjusted"]) == (2, 0, True)
    assert all(r["residual_offset"] == offset for r in conditions)
    # First probe is inside Top-20 for Origin, outside Top-20 for PQ64.
    assert [r["tp"] for r in conditions] == [1, 1, 0, 0]


def test_audit_c0_preservation_detects_missing_raw_scores(tmp_path: Path):
    c0 = tmp_path / "stage3_fbcc_pq64_c0e40_v1"
    c0.mkdir()
    (c0 / "COMPLETED.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    (c0 / "plan.json").write_text(
        json.dumps({"retention_policy": {"keep_raw_results": False}}), encoding="utf-8"
    )
    audit = mod.audit_c0_preservation(c0)
    assert audit["keep_raw_results"] is False
    assert audit["safety_and_test_scores_present"] is False
    assert audit["four_way_equal_fp_possible_from_preserved_files"] is False
    assert audit["aggregate_estimation_prohibited"] is True
    assert len(audit["missing_for_four_way_equal_fp"]) == 3


@pytest.mark.skipif(
    not mod.DEFAULT_OUT_DIR.is_dir(),
    reason="Derived B3 Origin-vs-PQ64 gain bundle not generated yet",
)
def test_real_b3_origin_vs_pq64_bundle_verified_and_tamper_rejected(tmp_path: Path):
    verified = mod.verify_bundle(mod.DEFAULT_OUT_DIR)
    assert verified["status"] == "verified"
    assert verified["rows"] == dict(gain=4, conditions=16, protocol_b=16)

    # Copy bundle to tmp_path and verify 1-byte tamper breaks verify_bundle
    copy_dir = tmp_path / "bundle_copy"
    copy_dir.mkdir()
    for p in mod.DEFAULT_OUT_DIR.iterdir():
        if p.is_file():
            (copy_dir / p.name).write_bytes(p.read_bytes())
    assert mod.verify_bundle(copy_dir)["status"] == "verified"
    (copy_dir / "matched_fp_gain_comparison.csv").write_text(
        (copy_dir / "matched_fp_gain_comparison.csv").read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="integrity check failed"):
        mod.verify_bundle(copy_dir)
