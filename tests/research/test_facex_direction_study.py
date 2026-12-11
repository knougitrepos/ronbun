import numpy as np
import pandas as pd
import pytest

from research.experiments.facex_direction_calibration import matched_fp, pair_rollup, stage_boundaries
from research.experiments.origin_vs_pq_calibration import OriginPQSettings
from research.experiments.facex_direction_study import (
    calibration_cut, estimate_direction, origin_point, project, select_early_epoch, split_ids,
)


def test_identity_split_is_balanced_and_order_invariant():
    frame = pd.DataFrame([
        (f"fit-{subject}", "calibration_fit", "0") for subject in range(744) for _ in range(2)
    ] + [("safety-0", "calibration_safety", "0"), ("gallery-0", "calibration_gallery", "1")],
        columns=["identity_id", "role", "fr_train"])
    a, b = split_ids(frame)
    assert len(set(frame.identity_id[a])) == len(set(frame.identity_id[b])) == 372
    assert not set(frame.identity_id[a]) & set(frame.identity_id[b])
    assert np.array_equal(a | b, frame.role.eq("calibration_fit"))
    shuffled = frame.sample(frac=1, random_state=13)
    again, _ = split_ids(shuffled)
    assert set(shuffled.identity_id[again]) == set(frame.identity_id[a])
    frame.loc[0, "fr_train"] = "1"
    with pytest.raises(ValueError, match="FR-unseen"):
        split_ids(frame)


def test_projection_gate_distinguishes_tail_and_global_concentration():
    vectors = np.array([[1, 0]]*2 + [[0, 1], [0, -1]]*9, dtype=np.float32)
    scores = np.arange(20, dtype=float)[::-1]
    axis, evidence = estimate_direction(vectors, scores)
    assert evidence["top10_count"] == 2
    assert evidence["fit_all_length"] == pytest.approx(.1)
    assert evidence["gate_applies"]
    _, global_evidence = estimate_direction(np.tile([1., 0.], (20, 1)), scores)
    assert not global_evidence["gate_applies"]
    projected = project(np.array([[.6, .8], [-.6, -.8]], dtype=np.float32), axis)
    np.testing.assert_allclose(projected @ axis, 0)
    np.testing.assert_allclose(np.linalg.norm(projected, axis=1), 1)


def test_tied_false_accepts_match_across_stages():
    residuals = {"0-B": (np.array([.9, .9, .1, 0.]), np.array([.8, 1.])),
                 "global_safe": (np.array([.9, .8, .1, 0.]), np.array([.5, .9]))}
    zero = matched_fp(residuals, np.array([True, False]), .25)
    assert {row["matched_fp"] for row in zero} == {0}
    two = matched_fp(residuals, np.array([True, False]), .50)
    assert {row["matched_fp"] for row in two} == {2}
    assert {row["tp"] for row in two} == {1}


def test_correct_identity_score_and_rank_drive_tpir():
    frame = pd.DataFrame(dict(score=[.99, .99, .96, .5], is_mated=[True, True, True, False],
                             top_k_correct=[True, False, True, False],
                             true_identity_score=[.7, np.nan, .94, np.nan]))
    result = origin_point(frame, .9)
    assert result["true_positive_count"] == 1
    assert result["rank_failure_count"] == result["threshold_failure_count"] == 1


def test_threshold_selection_safety_and_early_tie_break():
    frame = pd.DataFrame(dict(role=["calibration_fit"]*2 + ["calibration_safety"]*2,
                             score=[.9, .1, .95, .2], is_mated=[False]*4))
    fit = frame.role.eq("calibration_fit")
    assert calibration_cut(frame, fit, .5, safety=False) == np.nextafter(.1, np.inf)
    assert calibration_cut(frame, fit, .5) == np.nextafter(.2, np.inf)
    rows = [dict(epoch=e, tpir=tp, realized_fpir=fp)
            for e, tp, fp in [(1,.1,.10),(3,.3,.10),(4,.3,.10),(5,.9,.11),(40,.9,.09)]]
    assert select_early_epoch(rows) == 3


def test_pq_has_no_frozen_cosine_boundary():
    n = 64
    frame = pd.DataFrame(dict(sample_id=[f"p{i}" for i in range(n)], score=np.linspace(-3, -.2, n),
        identity_id=[f"id{i}" for i in range(n)], fiqa_score=np.linspace(.1, .9, n),
        is_mated=np.arange(n) % 4 == 0))
    labels = np.where(np.arange(n) < n//2, "fit", "safety")
    boundaries = stage_boundaries(frame, frame, "negative_squared_l2_adc", labels, .1, .7)
    assert boundaries["0-A"] is None
    assert np.all(boundaries["global_safe"] >= boundaries["0-B"])
    assert set(boundaries) == {"0-A", "0-B", "global_safe", "continuous_const", "continuous_fiqa"}
    pair_boundaries = stage_boundaries(frame, frame, "cosine", labels, .1, .7, settings=OriginPQSettings())
    assert np.all(pair_boundaries["0-A"] == .7)


def test_pair_rollup_exposes_unsafe_fold_even_when_aggregate_meets():
    condition = dict(dataset="rfw", group="Asian", head="adaface", arm="raw_split372",
                     transformed=False, profile="origin_1024", score_space="cosine", target=.10,
                     stage="global_safe", applicable=True, registered=300, non_mated=300, tp=250)
    frame = pd.DataFrame([dict(**condition, fp=60, fp_rate=.20), dict(**condition, fp=0, fp_rate=0.)])
    row = pair_rollup(frame).iloc[0]
    assert row.target_met and row.exceeded_folds == 1
    assert row.max_fold_fmr == pytest.approx(.2)
