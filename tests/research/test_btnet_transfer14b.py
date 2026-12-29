"""Synthetic-only 14-B contract checks, including tied budgets and data flow."""

from pathlib import Path
import os
import numpy as np
import pytest
from research.btnet_d0.contract import Hold, dump, read
from research.btnet_np.allocation import Queries, common_boundaries, budget
from research.btnet_np import guard
from research.btnet_rank14a.scores import Engine
from research.btnet_transfer14b.contract import (
    settings,
    Gate,
    PHASES,
    MODS,
    SCORES,
    METHODS,
    TARGETS,
)
from research.btnet_transfer14b import rules as rule
from research.btnet_transfer14b.retrieval import score_all
from research.btnet_transfer14b import statistics as stats


def fake(seed=14, n=520, kind="inner"):
    rng = np.random.default_rng(seed)
    identity = np.arange(n, dtype=int) // 2
    group = rng.integers(3, size=n, dtype=np.int8)
    fold = (
        identity % 4 if kind == "inner" else np.full(n, -2 if kind == "safety" else -1)
    )
    feats = dict(
        raw_norm=rng.uniform(1, 3, n),
        log2_res=3 + group + rng.uniform(0, 0.6, n),
        fiqa_score=rng.normal(size=n),
    )
    rank = rng.integers(1, 30, n) if kind == "known" else np.zeros(n, int)
    return Queries(
        identity, group, fold, rng.normal(0.4, 0.25, n), rank, feats, np.arange(n)
    )


def test_settings():
    x = settings()
    assert (
        not x["KEEP_RAW_RESULTS"]
        and not x["official"]
        and x["primary"]["contrast"] == "IP-ADC"
    )


@pytest.mark.parametrize("t,b", [(1, 122), (5, 611), (10, 1222), (20, 2444)])
def test_caps(t, b):
    assert budget(12221, t) == b
    assert b * 100 <= 12221 * t < (b + 1) * 100


def test_tied_common_budget():
    a = np.array([9.0, 8, 7, 6, 5, 4, 3, 2])
    b = np.array([8.0, 6, 6, 3, 3, 2, 2, 1])
    n, off = common_boundaries([a, b], 2)
    assert n == 1 and [np.count_nonzero(x >= t) for x, t in zip([a, b], off)] == [1, 1]
    n, _ = common_boundaries([a, np.zeros(8)], 4)
    assert n == 0


def test_equal_ties():
    r = np.tile([9.0, 8, 8, 3, 1], 3)
    g = np.repeat([0, 1, 2], 5)
    s = rule.equal_shifts(r, g, 40)
    assert np.array_equal(np.bincount(g[r >= np.take(s, g)]), [1, 1, 1])


def test_gate_input_only():
    gate = object.__new__(Gate)
    gate.allowed = {Path("F:/x/fit.npy")}
    gate.opened = set()
    gate.guard("open", ("F:/x/fit.npy", "r", os.O_RDONLY))
    assert gate.opened == gate.allowed
    for v in ["F:/x/valid.npy", "F:/x/safety.npy", "F:/x/official.csv"]:
        with pytest.raises(Hold):
            gate.guard("open", (v, "r", os.O_RDONLY))
    with pytest.raises(Hold):
        gate.guard("open", ("F:/x/fit.npy", "w", os.O_WRONLY))
    with pytest.raises(Hold):
        gate.guard("socket.connect", ())


@pytest.mark.parametrize("x", ["validation_u", "validation_k", "safety", "diagnostic"])
def test_order(x):
    gate = object.__new__(Gate)
    gate.step = -1
    gate.opened = set()
    gate.allowed = set()
    with pytest.raises(Hold):
        gate.enter(x)


@pytest.mark.parametrize("k", ["known", "safety", "val"])
def test_refuse_fit(k):
    with pytest.raises(Hold):
        rule.train_one(fake(kind=k), 1)


@pytest.mark.parametrize("t", [1, 5, 10, 20])
def test_serial_and_conditioning(tmp_path, t):
    u = fake(187, 1000)
    m = rule.train_one(u, t)
    z = rule.predict(u, m)
    assert set(z) == set(METHODS)
    p = tmp_path / "rule.json"
    dump(p, m)
    prior = read(p)
    assert rule.compare_tree(m, prior) == 0
    assert all(np.array_equal(z[k], rule.predict(u, prior)[k]) for k in METHODS)
    b = fake(187, 1000)
    b.feats["fiqa_score"] += 3
    w = rule.predict(b, prior)
    assert all(np.array_equal(z[k], w[k]) for k in ("Constant", "C", "Equal-U"))
    assert not np.array_equal(z["FBCC"], w["FBCC"])
    for j in range(3):
        mask = u.group == j
        assert int((z["Equal-U"][mask] >= 0).sum()) == budget(mask.sum(), t)
    prior["shape"]["C"]["coef"][0] += 1e-6
    with pytest.raises(Hold):
        rule.compare_tree(m, prior)


@pytest.mark.parametrize("t", TARGETS)
def test_offsets(t):
    n = 10929
    rng = np.random.default_rng(32)
    ids = np.arange(n) % 320
    cluster, w, den = guard.draws(ids, 2000, 26122601)
    scores = np.round(rng.normal(size=n), 2)
    opt = guard.offsets(scores, t, cluster, w, den, guard.iid_cap(n, t))
    for k in ("empirical", "cluster95"):
        r = opt[k]
        assert (
            r["fp"] == int(np.sum(scores >= r["offset"])) <= r["limit"] <= budget(n, t)
        )
        if k == "cluster95":
            assert r["boot_pass"] >= 1900
    assert opt["cluster95"]["offset"] >= opt["empirical"]["offset"] >= 0


def test_negative_guard_never_lowers():
    ids = np.repeat(np.arange(90), 12)
    v = -np.arange(len(ids)) - 1.0
    o = guard.offsets(v, 5, *guard.draws(ids, 200, 123), guard.iid_cap(len(ids), 5))
    assert all(x["offset"] == 0 and x["fp"] == 0 for x in o.values())


def test_event_and_true_score():
    u = np.array([-0.5, 0.0, 1.0])
    k = np.array([0.25, 0.0, 1.0, -0.4, -0.5])
    fp, tp, rf, tf = stats.events(u, k, np.array([1, 20, 21, 20, 3000]), 0.0)
    assert fp.tolist() == [False, True, True]
    assert tp.tolist() == [True, True, False, False, False]
    assert rf.tolist() == [False, False, True, False, True]
    assert tf.tolist() == [False, False, False, True, False]


@pytest.mark.parametrize("x", [np.nan, np.inf, -np.inf])
def test_unsafe_score(x):
    with pytest.raises(Hold):
        stats.events(np.array([x]), np.array([0.0]), np.array([1]), 0.0)


@pytest.mark.parametrize("bit", range(8))
def test_intersection(bit):
    h = [np.array([bool(bit & k)]) for k in (4, 2, 1)]
    a = stats.triple({}, *h)
    assert a[f"n_{bit:03b}"] == 1 and a["net"] == int(h[2][0]) - int(h[1][0])
    assert a["regained"] == int(bit == 5) and a["new_both_missed"] == int(bit == 1)
    assert (a["recovery_pct"] is not None) == (bit in (4, 5))


def test_cluster_ci_denominators():
    ids = np.array([3, 7, 7, 7])
    g = stats.Population(ids, np.array([14, 28, 28, 28]), 1, 100)
    _, hits, rate, lo, hi, rep = g.measure(ids == 7)
    assert (
        hits == 3
        and rate == 75
        and lo == 0
        and hi == 100
        and set(rep) == {0.0, 75.0, 100.0}
    )
    assert g.measure(ids == 7, 112) == (0, 0, None, None, None, None)
    assert g.measure(ids == 7, 28)[3] is None


@pytest.mark.parametrize(
    "fp,base,net,lo,expected",
    [
        (15, 16, 103, 0.1, "SIGNAL"),
        (122, 122, 103, 0.01, "SIGNAL"),
        (122, 120, 110, 0.15, "HOLD"),
        (123, 123, 500, 2.0, "HOLD"),
        (0, 0, 300, 1.0, "HOLD"),
        (60, 70, 102, 3.0, "HOLD"),
        (40, 50, 110, 0.0, "HOLD"),
    ],
)
def test_verdict(fp, base, net, lo, expected):
    def row(x):
        return dict(n_k=20563, fp_budget=122, met=x <= 122, tp=453, fp=x)

    assert (
        stats.primary(row(fp), row(base), dict(tp_diff=net, tp_lo95=lo), settings())[
            "status"
        ]
        == expected
    )


@pytest.mark.parametrize("known", [True, False])
def test_scores(known):
    rng = np.random.default_rng(17)

    def unit(n):
        y = rng.normal(size=(n, 512))
        return (y / np.linalg.norm(y, axis=1)[:, None]).astype(np.float32)

    q = unit(19)
    g = unit(3000)
    cent = rng.normal(0, 0.035, size=(64, 256, 8)).astype(np.float32)
    codes = rng.integers(0, 256, size=(len(g), 64), dtype=np.uint8)
    codes[-1] = codes[1]
    c = cent[np.arange(64)[None, :], codes].reshape(len(g), 512).astype(float)
    engine = Engine(g, cent, codes)
    lab = np.arange(len(q))
    lab[-1] = 2999
    y, r, m, t = score_all(
        q, lab if known else None, (engine, g.astype(float), c), lambda *_: None
    )
    for k, rep in zip(SCORES, ("S_orig", "S_l2adc", "S_ip", "S_rcos")):
        raw = engine.score(rep, q)
        if known:
            assert np.array_equal(y[k], raw[np.arange(len(q)), lab])
            assert np.array_equal(
                r[k],
                np.argmax(np.argsort(-raw, kind="stable") == lab[:, None], axis=1) + 1,
            )
        else:
            assert np.array_equal(y[k], raw.max(1)) and r[k].sum() == 0
    assert m["rcos"] < 2e-12


def test_synthetic_full_design(monkeypatch):
    cfg = settings()
    monkeypatch.setattr(stats, "primary", lambda *a: {"status": "synthetic"})
    shape = rule.train_one(fake(17, 1500), 1)
    models = {rule.tag(f, p, t): shape for f in MODS for p in SCORES for t in TARGETS}
    q = {"validation_u": fake(54, 140, "val"), "validation_k": fake(32, 120, "known")}
    guests = {a: {f: {p: v for p in SCORES} for f in MODS} for a, v in q.items()}
    pop = [
        stats.Population(y.identity, np.take([14, 28, 112], y.group), 87, 35)
        for y in q.values()
    ]
    guards = {
        k: {
            m: {
                g: dict(offset=0.02 if g == "empirical" else 0.05)
                for g in ("empirical", "cluster95")
            }
            for m in METHODS
        }
        for k in models
    }

    def tick(*_):
        return None

    for mode, off, n in [("B", guards, 256), ("A", None, 128)]:
        out, main = stats.analysis(mode, guests, models, off, pop, cfg, tick)
        assert len(out["conditions"]) == n and len(out["intersections"]) == n // 2
        assert all(r["net"] == 0 for r in out["intersections"])
        if mode == "A":
            assert all(
                a["fp"] == a["equal_diagnostic_budget"] for a in out["conditions"]
            )
        assert (mode == "B") == bool(main)
    assert list(PHASES).index("diagnostic") > list(PHASES).index("parity")
