"""Synthetic-only controls, including ties, empty cells and cluster weights."""

from pathlib import Path
import os

import numpy as np
import pytest

from research.btnet_d0.contract import Hold, selected_read
from research.btnet_norm13.contract import accepted
from research.btnet_rank14a.scores import (
    Engine,
    rank,
    oracle,
    code_norm,
    METHODS,
    evaluate,
)
from research.btnet_rank14a.aggregate import (
    ci,
    decide,
    weights,
    breakdown,
    aggregate,
    cost_rows,
)
from research.btnet_rank14a.contract import config
from research.btnet_rank14a.inputs import val_raw


def fake(n=13, m=17, seed=44):
    rng = np.random.default_rng(seed)

    def unit(rows):
        a = rng.normal(size=(rows, 512))
        return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)

    q = unit(n)
    g = unit(m)
    centers = (rng.normal(size=(64, 256, 8)) * 0.03).astype(np.float32)
    codes = rng.integers(256, size=(m, 64), dtype=np.uint8)
    codes[-1] = codes[0]
    c = centers[np.arange(64)[None, :], codes].reshape(m, 512)
    lab = rng.integers(m, size=n, dtype=np.int32)
    lab[-1] = m - 1
    return q, g, c, centers, codes, lab


def test_contract_and_count():
    cfg = config()
    assert cfg["KEEP_RAW_RESULTS"] is False
    assert (
        int(np.ceil(cfg["primary"]["minimum_pp"] * cfg["cohort"]["rows"] / 100)) == 103
    )


@pytest.mark.parametrize("n", [1, 2, 31, 256])
def test_oracle(n):
    q, g, c, cent, codes, lab = fake(n)
    e = Engine(g, cent, codes)
    mat = {m: e.score(m, q) for m in METHODS}
    diff, h = oracle(q, g.astype(float), c.astype(float), e.norm, mat)
    assert h == min(n, 8) and diff["ip"] < 1e-12
    for m, v in mat.items():
        a, t, dups = rank(v, lab, True)
        scalar = [
            sorted(range(len(g)), key=lambda j: (-float(row[j]), j)).index(k) + 1
            for row, k in zip(v, lab, strict=True)
        ]
        assert np.array_equal(a, scalar)
        if m != "S_orig":
            assert dups > 0
    assert np.allclose(
        mat["S_l2adc"],
        -np.sum((q[:, None, :].astype(float) - c[None]) ** 2, axis=2),
        atol=1e-5,
        rtol=0,
    )
    assert np.array_equal(
        rank(mat["S_l2adc"], lab)[0],
        rank(1.0 + mat["S_l2adc"].astype(float) / 2, lab)[0],
    )


def test_known_counterexample():
    q = np.array([[1.0, 0.0]])
    c = np.array([[0.8, 0.5], [0.45, 0], [0.65, 0.02]])
    a = -((c - q) ** 2).sum(1)
    p = (q @ c.T)[0]
    u = p / np.linalg.norm(c, axis=1)
    assert (a.argmax(), p.argmax(), u.argmax()) == (2, 0, 1)
    assert np.allclose(1.0 + a / 2, p + (1.0 - np.sum(c * c, axis=1)) / 2)


@pytest.mark.parametrize("i", [0, 1, 2, 3, 4])
def test_ledger_ties(i):
    z = np.full((1, 5), 0.2)
    r, t, h = rank(z, np.array([i]), True)
    assert r.item() == i + 1 and t.item() == 0.2 and h == 1


@pytest.mark.parametrize("i", [-1, 3, 1.1])
def test_bad_labels(i):
    with pytest.raises(Hold):
        rank(np.zeros((1, 3)), np.array([i]))


@pytest.mark.parametrize("x", [np.nan, np.inf, -np.inf])
def test_invalid_scores(x):
    with pytest.raises(Hold):
        rank(np.array([[x, 0.0]]), np.array([1]))


def test_norm_guard():
    with pytest.raises(Hold):
        code_norm(np.zeros((1, 256, 8)), np.zeros((1, 1), dtype=int))


def test_bad_legacy():
    q, g, c, cent, codes, lab = fake()
    e = Engine(g, cent, codes)

    class Mon:
        def mark(self, *args, **kw):
            pass

    prior = {}
    for m in METHODS[:2]:
        r, t, _ = rank(e.score(m, q), lab)
        prior[m] = dict(rank=r, score=t)
    evaluate("test", q, g, c, lab, e, prior, Mon())
    prior["S_l2adc"]["rank"][0] = 0
    with pytest.raises(Hold):
        evaluate("test", q, g, c, lab, e, prior, Mon())


def test_individual_recovery():
    d = breakdown([10, 3, 1, 2, 8, 4, 2, 17])
    assert d["original_hit_adc_miss"] == 12 and d["regained"] == 4 and d["net"] == 4
    assert d["recovery_pct"] == pytest.approx(400 / 12)


@pytest.mark.parametrize("j", range(8))
def test_single_cell(j):
    bits = np.eye(8, dtype=int)[j]
    d = breakdown(bits)
    assert d["net"] == int(bool(j & 1)) - int(bool(j & 2))
    assert (d["recovery_pct"] is not None) == (j in (4, 5))


@pytest.mark.parametrize(
    "net,lo,result",
    [
        (102, 0.8, "HOLD"),
        (103, 0, "HOLD"),
        (103, -0.1, "HOLD"),
        (103, 0.001, "CONDITIONAL_GO"),
    ],
)
def test_gates(net, lo, result):
    row = dict(n=20563, vs_adc_n=net, vs_adc_lo95=lo)
    assert decide(row, config()["primary"])["review14b"] == result


def test_weights_cluster_imbalance():
    idx, n, d, w, den = weights(np.array([40, 10, 40, 40]), 250, 8972)
    assert np.array_equal(n, [1, 3])
    assert set(den) == {2, 4, 6}
    assert np.array_equal(den, w @ n) and np.array_equal(w[:, 1], (d == 1).sum(1))
    assert ci(np.arange(101)) == pytest.approx((2.5, 97.5))


def test_zero_recovery_and_net_identity():
    cfg = config()
    cfg["cohort"].update(rows=8, identities=4)
    cfg["primary"]["minimum_net_count"] = 1
    labs = np.repeat(np.arange(4), 2)
    r = {
        m: np.array([1 if j & (4, 2, 1, 1)[i] else 30 for j in range(8)])
        for i, m in enumerate(METHODS)
    }
    out = aggregate({fam: r for fam in cfg["models"]}, labs, cfg)
    assert all(
        b["net"] == 0 and b["regained"] == 1 and b["lost_adc_hits"] == 2 for b in out[2]
    )
    assert all(b["count"] == 1 for b in out[1])
    assert out[4]["review14b"] == "HOLD"
    r = {m: np.ones(8, dtype=int) for m in METHODS}
    out = aggregate({fam: r for fam in cfg["models"]}, labs, cfg)
    assert all(
        b["recovery_pct"] is None and b["resamples_with_no_losses"] == 2000
        for b in out[2]
    )
    assert all(b["vs_adc_lo95"] == b["vs_adc_hi95"] == 0 for b in out[0])


def test_no_mixed_file_read_on_invalid():
    with pytest.raises(Hold):
        val_raw(None, None, np.array([2, 2, 3]))


def test_selective_read(tmp_path):
    raw = np.full((10, 3), np.nan, np.float32)
    ix = np.array([0, 1, 5, 9])
    raw[ix] = 1
    p = tmp_path / "mixed.npy"
    np.save(p, raw)
    sub, e = selected_read(p, ix, total=10, width=3)
    assert e["payload_bytes"] == 48 and np.all(sub == 1) and e["runs"] == 3
    with pytest.raises(Hold):
        selected_read(p, np.array([1, 2]), total=10, width=3)


@pytest.mark.parametrize("forbidden", ["K", "U", "G", "fit", "safety", "inner"])
def test_restrict_path(forbidden):
    root = Path("F:/unit_input")
    allow = {root / "Gd"}
    run = Path("F:/unit_results")
    accepted(root / "Gd", os.O_RDONLY, allow, run)
    with pytest.raises(Hold):
        accepted(root / forbidden, os.O_RDONLY, allow, run)
    with pytest.raises(Hold):
        accepted(root / "Gd", os.O_RDWR, allow, run)


def test_bytes():
    timing = [
        dict(family="Parent", method=m, order=r % 4 + 1, cpu_ms=10.0, wall_ms=12.0)
        for m in METHODS
        for r in range(12)
    ]
    meta = dict(
        family="Parent",
        origin_payload_bytes=6144000,
        code_bytes=192000,
        codebook_bytes=524288,
        code_file_bytes=192128,
        codebook_file_bytes=524416,
    )
    costs, s = cost_rows(timing, [meta])
    assert len(costs) == 4 and [r["total_with_cache_bytes"] for r in s[-4:]] == [
        716288,
        722288,
        728288,
        740288,
    ]


def test_synthetic_timing_smoke():
    import torch
    from research.btnet_rank14a.scores import benchmark

    q, g, c, cent, codes, label = fake(512, 28)
    torch.set_num_threads(4)
    e = Engine(g, cent, codes)
    ranks = {m: rank(e.score(m, q), label)[0] for m in METHODS}
    times, pools = benchmark("Parent", e, q, label, ranks, config()["timing"])
    assert len(times) == 48 and all(n == 1 for _, n in pools)
    for m in METHODS:
        assert (
            sorted(t["order"] for t in times if t["method"] == m)
            == [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3
        )


def test_full_gallery_synthetic_shape_and_last_position():
    q, g, c, cent, codes, label = fake(4, 3000)
    e = Engine(g, cent, codes)
    z = {m: e.score(m, q) for m in METHODS}
    oracle(q, g.astype(float), c.astype(float), e.norm, z)
    for m in METHODS:
        assert z[m].shape == (4, 3000)
        r, t, ties = rank(z[m], label, True)
        assert r.shape == (4,) and (m == "S_orig" or ties > 0)
    r, t, ties = rank(np.zeros((1, 3000)), np.array([2999]), True)
    assert r[0] == 3000
