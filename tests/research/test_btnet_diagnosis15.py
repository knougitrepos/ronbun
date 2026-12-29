"""No real data, all assertions synthetic."""

import numpy as np
import pytest
from research.btnet_diagnosis15.sources import allowed, HIST, C, canonical
from research.btnet_diagnosis15.engine import a, margin, fit_extra, Population
from research.btnet_diagnosis15.metrics import (
    pair,
    icc,
    score_rows,
    decomposition,
    recovery,
    groups,
)
from research.btnet_d0.contract import Hold
from research.btnet_transfer14b.statistics import events


def sample():
    x = np.arange(400)
    r = np.random.default_rng(17)
    u = x % 3
    return a.Queries(
        x // 2,
        u,
        np.zeros(len(x)),
        r.normal(size=len(x)),
        x * 0,
        dict(
            log2_res=r.normal(size=len(x)),
            fiqa_score=r.normal(size=len(x)),
            raw_norm=r.uniform(1, 5, size=len(x)),
        ),
        x,
    )


@pytest.mark.parametrize(
    "name,term", [("Resolution", "log2_res"), ("Norm", "raw_norm")]
)
def test_terms(name, term):
    q = sample()
    prev = a.SPECS.copy()
    z = fit_extra(q, name)
    assert a.SPECS == prev and name not in prev and z["terms"][0]["feature"] == term
    assert np.isfinite(margin(q, {"shape": {name: z}}, name)).all()


def test_reject():
    with pytest.raises(Hold):
        fit_extra(sample(), "C")


def test_allowed():
    assert len(allowed()) == 24 and not C["KEEP_RAW_RESULTS"]
    assert all(
        x.startswith("summary/") for n in ("legacy", "official") for x in HIST[n]
    )
    assert all("inner_Parent_Kd" not in x for x in allowed())


def test_equal():
    q = sample()
    z = {
        "shape": {"Global-safe": {"value": 0.5}},
        "plan": {"Global-safe": {"equal": [2.0, 3.0, 4.0]}},
    }
    assert np.allclose(margin(q, z, "Equal-U"), q.score - (q.group + 2.5))


def test_tie():
    r = np.array([0.1, 0.2, 0.2, 0.4])
    n, h = a.common_boundaries([r, r + 0.5], 2)
    assert n == 1 and np.count_nonzero(r >= h[0]) == 1
    fp, tp, rf, tf = events(r, r, np.array([1, 20, 21, 21]), 0.2)
    assert (fp.sum(), tp.sum(), rf.sum(), tf.sum()) == (3, 1, 2, 1)


@pytest.mark.parametrize("rid", [0, 1, 2, 3])
def test_decomposition(rid):
    def make(n, c):
        return {g: dict(n_u=a, fp=b) for g, a, b in zip((7, 14, 28, 112), n, c)}

    d = make([0, 10, 30, 60], [0, 5, 3, 6])
    t = make([1, 30, 20, 49], [1, 15, 2, 9])
    db, tb = (None, None) if rid == 0 else (d, t)
    r = decomposition(d, t, "fp", db, tb)
    assert r[-1]["test_pp"] - r[-1]["dev_pp"] == pytest.approx(13 if not rid else 0)
    assert r[0]["unsupported_pp"] == (1 if not rid else 0)
    assert r[0]["dev_rate"] is None
    if not rid:
        assert r[-1]["standardized_pp"] == pytest.approx(5 + 3 + 60 * 9 / 49)


def test_paired():
    x = np.arange(8)
    o, a0, v = [(x & mask) > 0 for mask in (4, 2, 1)]
    pp = Population(x // 2, np.full(8, 14), 97, 100)
    row = list(recovery({}, pp, o, a0, v))[0]
    assert (
        row["regained"],
        row["actual_lost"],
        row["net"],
        row["rejected_adc"],
        row["new_both_missed"],
    ) == (1, 2, 0, 2, 1)
    r = list(pair({}, pp, a0, v, "tp"))
    assert r[0]["delta"] == 0 and r[0]["gains"] == r[0]["losses"] == 2
    assert r[1]["pp"] is None and r[2]["n"] == 8


def test_icc():
    n = np.array([2.0, 2.0])
    assert icc(n, np.array([0.0, 2.0])) == pytest.approx(1.0)
    assert icc(n, np.array([1.0, 1.0])) == pytest.approx(-1.0)
    assert icc(n, n) is None


def test_rank_filter():
    q = sample()
    q.rank[:] = 21
    q.rank[0] = 20
    br = np.full(len(q), 28)
    x = list(score_rows({}, q, br, "K"))
    assert x[0]["n"] == 400 and x[1]["n"] == 1 and x[2]["p99"] is None
    assert len(list(groups(br))) == 5


def test_mismatched_cohort():
    with pytest.raises(Hold):
        canonical(
            dict(
                family="FT",
                profile="PQ64",
                target=1,
                method="C",
                fp=1,
                tp=1,
                n_u=1,
                n_k=1,
                rank_fail=0,
                threshold_fail=0,
            ),
            "dev",
            "A",
        )
