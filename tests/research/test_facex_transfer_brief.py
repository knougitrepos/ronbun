import pandas as pd
import pytest

from research.experiments.facex_transfer_brief import METHODS, REPRESENTATIONS, describe, paired_counts


def examples(*, projected=False, fp=10, low=.01):
    op, iso = [], []
    for arm in REPRESENTATIONS:
        for method, alias in METHODS.items():
            predicted = 17 if alias == "fbcc" else 15
            base = dict(model_arm="C0", head="adaface", arm=arm, stage=method,
                        transformed=projected and arm == REPRESENTATIONS[1],
                        profile="origin_1024", target=.1, registered=50, non_mated=100)
            false = fp if alias == "fbcc" else 10
            op.append(dict(**base, tp=predicted, fp=false, rank_fail=20, threshold_fail=30-predicted,
                           target_met=false <= 10, delta_vs_const_low=low, delta_vs_const_high=.08))
            iso.append(dict(**base, tp=predicted-1, matched_fp=10))
    return pd.DataFrame(op), pd.DataFrame(iso)


@pytest.mark.parametrize("projected, expected", [(False, 1), (True, 2)])
def test_unique_views_only_count_a_real_projection_twice(projected, expected):
    pairs = paired_counts(*examples(projected=projected))
    assert pairs.op_pp.eq(4).all() and pairs.iso_pp.eq(4).all()
    assert pairs.low_pp.eq(1).all()
    counts = describe(pairs).set_index("arm")
    assert counts.loc["unique_views", "n"] == expected
    assert counts.loc["unique_views", "joint_ci"] == expected
    assert counts.loc["auto_gate_split372", "vs_safe"] == 1


@pytest.mark.parametrize("fp, low, joint", [(11, .01, False), (10, 0, True), (10, -.01, True)])
def test_fp_constraint_and_paired_intervals_are_distinct(fp, low, joint):
    rows = paired_counts(*examples(fp=fp, low=low))
    assert rows.joint.eq(joint).all()
    assert rows.iso_pp.gt(0).all()
    assert not rows.joint_ci.any()


def test_mismatched_comparisons_fail_closed():
    op, iso = examples()
    with pytest.raises(ValueError, match="method rows"):
        paired_counts(op.iloc[1:], iso)
    iso.loc[0, "matched_fp"] = 9
    with pytest.raises(ValueError, match="budget"):
        paired_counts(op, iso)
    iso.loc[0, "matched_fp"] = 10
    iso.loc[0, "tp"] += 1
    with pytest.raises(ValueError, match="Inactive gate"):
        paired_counts(op, iso)
    op.loc[0, "threshold_fail"] -= 1
    with pytest.raises(ValueError, match="operating counts"):
        paired_counts(op, iso)
