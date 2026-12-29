"""Synthetic operating-point examples with exact integers and tied false positives."""

import itertools
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from research.btnet_survface.common import ContractError, config
from research.btnet_survface.decisions import (
    FrozenValues,
    Panel,
    a0_gate,
    attainable,
    boundary,
    fixed_B,
    fp_budget,
    matched_A,
    recovery,
)
from research.btnet_survface.design import RuleKey, ScoreSpace, plan, planned_conditions, storage


def example(ranks=(1, 20, 21, 3000), g=(0.25, 0.5, 0.51, 0.9), u=(0.8, 0.7, 0.6, 0.4, 0.1)):
    return Panel(
        tuple(f"K{x}" for x in range(len(g))),
        tuple(f"U{x}" for x in range(len(u))),
        tuple(ranks),
        tuple(g),
        tuple(u),
    )


def constant(p, t):
    return FrozenValues((t,) * len(p.k_keys), (t,) * len(p.u_keys))


def test_exact_official_and_safety_budgets_and_realized_threshold():
    assert plan()["budgets"] == {
        "U": {"20": 24347, "10": 12173, "5": 6086, "1": 1217},
        "safety": {"20": 2185, "10": 1092, "5": 546, "1": 109},
        "fit": {"20": 6750, "10": 3375, "5": 1687, "1": 337},
    }
    assert fp_budget(121518, 1) == 1215 and fp_budget(121736, 30) == 36520
    assert 1217 * 100 <= 121736 < 1218 * 100
    assert fp_budget(2326, 1) == 23
    for n, pct in [(0, 1), (20, 3), (5, 0.1), (-20, 5), (1, True)]:
        with pytest.raises(ContractError):
            fp_budget(n, pct)


def test_a1b_accepts_on_equality_insists_on_genuine_and_splits_failures():
    p = example()
    result = fixed_B(p, constant(p, 0.5), 20)
    assert result.accepted_k == (False, True, False, False)
    assert (result.tp, result.threshold_fail, result.rank_fail) == (1, 1, 2)
    assert result.fp == 3 and not result.target_met
    assert fixed_B(p, constant(p, 0.8), 20).target_met
    assert fixed_B(p, constant(p, -0.1), 20).rank_fail == 2
    with pytest.raises(ContractError):
        fixed_B(p, 1.0, 20)


def test_resolution_of_tied_budgets_no_fractional_or_random_fp():
    two = [5.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    assert attainable(two) == {0, 2, 3, 4, 5, 6}
    assert boundary(two, 0) == (math.nextafter(5.0, math.inf), 2)
    assert boundary(two, 2) == (math.nextafter(4.0, math.inf), 1)
    with pytest.raises(ContractError):
        boundary(two, 1)
    for values in ([], [float("inf")], [float("nan")]):
        with pytest.raises(ContractError):
            attainable(values)


def test_common_budget_uses_all_blocks_and_keeps_frozen_b_unchanged():
    one = example(u=[1.0, 0.8, 0.5, 0.45, 0.4, 0.3, 0.1, 0.0, -0.2, -0.5])
    two = replace(one, maxima=(1.0, 0.5, 0.5, 0.3, 0.25, 0.1, 0.05, 0.04, 0.02, 0.01))
    data = {
        "O0": (one, constant(one, 0.1)),
        "O1": (one, constant(one, 0.25)),
        "P0": (two, constant(two, 0.25)),
        "P1": (two, constant(two, 0.3)),
    }
    before = fixed_B(*data["P1"], 20)
    answer = matched_A(data, 20)
    assert (answer["requested_fp"], answer["matched_fp"], answer["fp_gap"]) == (2, 1, 1)
    assert answer["tie_adjusted"] and answer["hold_primary"]
    assert all(m.fp == 1 and m.rank_fail == 2 for m, _, _ in answer["conditions"].values())
    assert fixed_B(*data["P1"], 20) == before and before.fp == 4
    assert matched_A(data, 1)["hold_primary"]
    with pytest.raises(ContractError):
        matched_A(dict(data, O1=data["P1"]), 20)
    with pytest.raises(ContractError):
        matched_A({"a": data["P0"], "b": (replace(two, u_keys=two.u_keys[::-1]), data["P1"][1])}, 20)


def test_exhaustive_small_tied_grids_independent_attainability():
    possible = list(itertools.combinations_with_replacement([0.0, 1.0, 2.0], 5))
    for a, b in itertools.product(possible, repeat=2):
        x, y = example(u=a), example(u=b)
        common = matched_A({"a": (x, constant(x, 0)), "b": (y, constant(y, 0))}, 20)

        def brute(v):
            return {sum(p >= t for p in v) for t in (0.0, 1.0, 2.0, 3.0)}

        assert common["matched_fp"] == max(brute(a) & brute(b) & {0, 1})


def test_aligned_global_constant_replay_and_zero_false_positives():
    p = example(u=[5.0, 4.0, 3.0, 2.0, 1.0])
    rows = matched_A({"Constant": (p, constant(p, 2)), "Global-safe": (p, constant(p, 3))}, 20)
    left, right = rows["conditions"].values()
    assert left[0] == right[0] and left[0].fp == 1 and left[1] != right[1]
    tied = example(u=[1.0, 1.0, 1.0, 0.0, 0.0])
    assert matched_A({"a": (tied, constant(tied, 0))}, 20)["matched_fp"] == 0


def test_paired_recovery_cannot_restore_a_rank_failure():
    u = (2.0, 1.0, 0.0, -1.0, -2.0)
    o = example((1, 1, 1, 1), [2.0, 2.0, 0.0, 0.0], u)
    p = example((21, 20, 1, 1), [3.0, 0.5, 0.0, 2.0], u)
    data = {
        "O0": (o, constant(o, 0)),
        "O1": (o, constant(o, 0)),
        "P0": (p, constant(p, 0)),
        "P1": (p, FrozenValues((-3.0, -2.0, -2.0, 2.0), (0.0,) * 5)),
    }
    block = matched_A(data, 20)
    diag = recovery(o, p, block)
    assert (diag["loss"], diag["rank_loss"], diag["threshold_loss"]) == (2, 1, 1)
    assert (diag["recovery_count"], diag["new_success"], diag["regressed"]) == (1, 1, 1)
    assert diag["recovery_rate"] == 0.5 and diag["recoverable_rate"] == 1
    assert diag["interaction_pp"] == 25
    same = matched_A({k: data["O0"] for k in data}, 20)
    assert recovery(o, o, same)["recovery_rate"] is None


def test_nonfinite_missing_and_repeated_keys_do_not_pass():
    p = example()
    for fields in [
        {"genuine": (1.0, 0.4, 0.0, math.nan)},
        {"rank": (1, 1, 3001, 5)},
        {"u_keys": ("u",) * 5},
        {"k_keys": p.k_keys[:-1]},
    ]:
        with pytest.raises(ContractError):
            replace(p, **fields)
    with pytest.raises(ValueError):
        fixed_B(p, FrozenValues((0.0,), (0.0,) * 5), 1)
    with pytest.raises(ContractError):
        fixed_B(p, constant(p, math.nan), 20)


def _reference_rows():
    return {
        pct: dict(n_k=60423, n_u=121736, fp=fp_budget(121736, pct), tp=round(Fraction(val) * 60423 / 100))
        for pct, val in [(30, "31.2"), (20, "26.9"), (10, "20.6"), (5, "0"), (1, "2.5")]
    }


def test_g3_stopping_rules_use_original_roadmap_no_neighbor_cherry_pick():
    x = _reference_rows()
    c = config()
    assert a0_gate(x, c, integrity_passed=False)["state"] == "STOP_INTEGRITY"
    assert a0_gate(x, c, integrity_passed=True)["state"] == "DISPLAY_MATCH"
    x[5]["tp"] = 60423
    assert a0_gate(x, c, integrity_passed=True)["points"][5] == {"origin": "new", "recheck_fpir": False}
    x[5]["fp"] += 100
    assert a0_gate(x, c, integrity_passed=True)["state"] == "HOLD_GRID_RECHECK"
    x = _reference_rows()
    x[1]["tp"] += 49
    assert a0_gate(x, c, integrity_passed=True)["state"] == "HOLD_NEAR"
    x[1]["tp"] += 25
    stop = a0_gate(x, c, integrity_passed=True)
    assert stop["state"] == "STOP_MISMATCH" and stop["points"][1]["origin"] == "README"
    x[1]["tp"] += 200
    assert a0_gate(x, c, integrity_passed=True)["points"][1]["full_reaudit"]
    x[1]["n_u"] -= 1
    assert a0_gate(x, c, integrity_passed=True)["state"] == "STOP_INTEGRITY"


def test_design_and_gallery_only_storage_no_codec_run():
    cfg = config()
    grid = list(planned_conditions(cfg))
    assert len(set(grid)) == 70
    assert sum(row[0] == "minimal" for row in grid) == 16
    assert sum(row[0] == "control" for row in grid) == 6
    assert len({v[3] for v in grid}) == 5
    assert storage(512, 64)["total_bytes"] == 716288
    assert storage(512, None)["payload_bytes"] == 6144000
    for m in (32, 64, 128):
        assert storage(512, m)["payload_bytes"] == storage(1024, m)["payload_bytes"]
        assert storage(512, m)["centroid_bytes"] * 2 == storage(1024, m)["centroid_bytes"]
    for m in (32, 64):
        small, large = storage(512, m), storage(1024, m * 2)
        assert small["nominal_ratio"] == large["nominal_ratio"]
        assert small["subspace"] == large["subspace"]
    with pytest.raises(ContractError):
        storage(1024, 256)
    codec = cfg["comparison"]["codec"]
    assert not codec["query_compressed"] and not codec["normalize_reconstruction"]
    assert codec["train"] == "P" and codec["encode"] == "only final gallery templates"


def test_profile_model_and_fit_lineage_are_not_transferable():
    origin = ScoreSpace("FT", "weights", "A1b", "Origin", None, "cosine")
    pq = ScoreSpace("FT", "weights", "A1b", "PQ64", "book", "negative_squared_L2_ADC")
    key = RuleKey(origin, "Constant", 1, None, "g", "f", "s")
    key.require_exact(key)
    for wrong in (
        replace(key, space=replace(origin, model="Parent")),
        replace(key, space=pq, P_or_null="P"),
        replace(key, gallery_uid="new"),
        replace(key, fit_uid="new"),
        replace(key, safety_uid="new"),
        replace(key, target_pct=5),
        replace(key, method="Norm"),
    ):
        with pytest.raises(ContractError):
            key.require_exact(wrong)
    for wrong in ({"codec_uid": None}, {"metric": "cosine"}, {"aggregation": "A1c"}):
        with pytest.raises(ContractError):
            replace(pq, **wrong)
    with pytest.raises(ContractError):
        replace(key, fit_uid="s")
