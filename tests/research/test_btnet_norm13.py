"""Synthetic-only controls. No archive, biometric vector or real identity enters these tests."""

import os
from pathlib import Path
import numpy as np
import pytest
from research.btnet_d0.contract import Hold, selected_read
from research.btnet_d0.diagnose import original_adc
from research.btnet_norm13 import scores, summary, audit, contract
from research.btnet_norm13.run import combine


def unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


def simple():
    q = np.array([[1.0, 0.0]])
    x = np.array([[0.8, 0.6], [0.6, 0.8]])
    c = np.array([[0.3, 0.0], [0.4, 0.8]])
    z = -np.sum((q[:, None, :] - c) ** 2, axis=-1).astype(np.float32)
    return q, x, c, z


def synthetic(n=24, g=277, w=8):
    rng = np.random.default_rng(128)
    q = unit(rng.normal(size=(n, w)))
    x = unit(rng.normal(size=(g, w)))
    c = (x + rng.normal(size=x.shape) * 0.14) * rng.uniform(0.62, 0.91, size=(g, 1))
    raw = -np.sum((q[:, None, :] - c) ** 2, axis=-1).astype(np.float32)
    return q, x, c, raw


def test_hand_diagram():
    sc, ip, ch = scores.compare(*simple())
    np.testing.assert_allclose(sc["E"], [[0.8, 0.6]])
    np.testing.assert_allclose(sc["I"], [[0.3, 0.4]])
    np.testing.assert_allclose(sc["H"], [[0.755, 0.5]])
    np.testing.assert_allclose(sc["C"], [[1.0, 1 / np.sqrt(5)]])
    assert [sc[k].argmax() for k in scores.METHODS] == [0, 0, 0, 1, 0]
    np.testing.assert_allclose(ip, sc["I"], atol=1e-7)
    assert ch["algebra_abs"] < 2e-12


def test_unit_reconstruction_equals_cosine():
    q, x, c, z = synthetic()
    z = -np.sum((q[:, None] - x) ** 2, axis=-1).astype(np.float32)
    sc, _, _ = scores.compare(q, x, x, z)
    for k in "HIC":
        np.testing.assert_allclose(sc[k], sc["E"], atol=2e-12)


def test_uniform_norm_preserves_order():
    q, x, _, _ = synthetic()
    c = x * 0.6
    z = -np.sum((q[:, None] - c) ** 2, axis=-1).astype(np.float32)
    sc, _, _ = scores.compare(q, x, c, z)
    np.testing.assert_allclose(sc["H"] - sc["I"], 0.32, atol=2e-12)
    np.testing.assert_array_equal(sc["I"].argsort(axis=1), sc["H"].argsort(axis=1))
    np.testing.assert_allclose(sc["C"], sc["E"], atol=1e-12)


def test_negative_cosine():
    q, x, c, z = simple()
    z = -np.sum((-q[:, None] - c) ** 2, axis=-1).astype(np.float32)
    sc, _, _ = scores.compare(-q, x, c, z)
    np.testing.assert_allclose(sc["C"], [[-1.0, -1 / np.sqrt(5)]])


def test_nominal_fp32_offset():
    q, x, c, _ = simple()
    q *= 1.00000011
    z = -np.sum((q[:, None] - c) ** 2, axis=-1).astype(np.float32)
    sc, _, _ = scores.compare(q, x, c, z)
    np.testing.assert_allclose(
        2 * (sc["H"] - 1) + scores.sq(c) - 1, 2 * sc["I"] - scores.sq(q) - 1, atol=2e-12
    )


@pytest.mark.parametrize("bad", ["q", "x", "c", "nan", "changed", "matrix", "precision"])
def test_reject_corrupt(bad):
    q, x, c, z = simple()
    if bad in ("q", "x", "c"):
        {"q": q, "x": x, "c": c}[bad][0] = 0
    elif bad == "nan":
        z[0, 0] = np.nan
    elif bad == "changed":
        z[0, 1] += 0.01
    elif bad == "matrix":
        x = x[:1]
    else:
        z = z.astype(float)
    with pytest.raises(Hold):
        scores.compare(q, x, c, z)


def test_tie_rule_and_affine():
    z = np.array([[-2.0, -1.0, -1.0, -2.0, -1.0]])
    order, inv, ties = scores.ordered(z, (1, 2, 3, 4))
    assert order.tolist() == [[1, 2, 4, 0, 3]] and inv.tolist() == [[3, 0, 1, 4, 2]]
    assert ties.tolist() == [[True, True, False, True]]
    np.testing.assert_array_equal(scores.ordered(1 + z / 2, (1,))[0], order)


def test_inverse_overlap_distinct_order():
    a = np.array([[0, 1, 2, 3, 4]])
    b = np.array([[3, 1, 0, 4, 2]])
    assert scores.intersections(a, b, (1, 2, 3, 4)).tolist() == [[0, 1, 2, 3]]


@pytest.mark.parametrize("z", [np.ones((1, 250)), np.array([[np.nan] * 260]), np.empty((0, 301))])
def test_invalid_order(z):
    with pytest.raises(Hold):
        scores.ordered(z)


def test_decomposition_sign():
    q, x, c, _ = simple()
    n, r, d = scores.one_view(q, x, c, np.array([0]))
    np.testing.assert_allclose([n[0], r[0], d[0]], [0.91, 1.0, -0.09])


def test_no_raw_product_db():
    q, x, c, z = synthetic()
    data, ch = scores.matrix_diagnostics(q, x, c, z, q @ x.T, True)
    assert ch["direct_set_checks"] == 180 and ch["affine_rows"] == len(q)
    assert all(v.shape[0] == len(q) and (v.ndim == 1 or v.shape[1] < len(c)) for v in data.values())
    assert np.all(data["regret", "I"] >= 0) and np.all(data["overlap", "A", "H"][:, 0] == 1)
    np.testing.assert_allclose(data["max_gap", "I"], data["error", "own", "I"] - data["regret", "I"])


@pytest.mark.parametrize("g,w", [(277, 8), (251, 512), (3000, 512)])
def test_all_six_boundaries_tie(g, w):
    q, x, c, z = synthetic(n=3, g=g, w=w)
    c[:] = c[0]
    raw = -np.sum((q[:, None] - c) ** 2, axis=-1).astype(np.float32)
    data, _ = scores.matrix_diagnostics(q, x, c, raw, q @ x.T, True)
    for key in "AHIC":
        assert data["ties", key].all()
    assert np.all(data["overlap", "A", "I"] == np.array(scores.KS))


def test_cluster_resampling_unequal_sizes():
    ids = np.array([2, 2, 2, 7, 9, 9])
    v = np.array([1.0, 2.0, 3.0, 0.0, 1.0, 0.0])
    data = {("error", "fixed_A", k): v if k == "I" else np.zeros(len(v)) for k in "HIC"}
    for k in "HIC":
        data["overlap", "E", k] = np.zeros((len(v), 6), int)
    rows, r = summary.paired(data, ids, reps=30)
    assert r["independent_repeats"] == 30 and r["min_frames"] < r["max_frames"]
    assert rows[0]["delta"] == pytest.approx(v.mean()) and rows[1]["direction"] == "unresolved"
    assert r["direct_max_abs"] < 2e-12


def test_missing_cluster():
    q, x, c, z = synthetic()
    data, _ = scores.matrix_diagnostics(q, x, c, z, q @ x.T, False)
    with pytest.raises(Hold):
        summary.paired(data, np.ones(len(q)), reps=12)


def test_join_and_reduce():
    assert summary.join([{"m": np.ones(2)}, {"m": np.zeros(1)}])["m"].tolist() == [1, 1, 0]
    with pytest.raises(Hold):
        summary.join([{"x": np.ones(2)}, {}])
    with pytest.raises(Hold):
        summary.join([{"x": np.array([np.nan])}])
    assert combine([dict(d_abs=2, n=3), dict(d_abs=3, n=4)]) == dict(d_abs=3, n=7)


@pytest.mark.parametrize("failure", ["none", "origin", "adc"])
def test_float32_witness(failure):
    import torch

    rng = np.random.default_rng(9)
    q, x, _, _ = synthetic(5, 260, 16)
    centers = (rng.normal(size=(2, 256, 8)) * 0.2).astype("f")
    codes = rng.integers(0, 256, size=(len(x), 2), dtype=np.uint8)
    c = centers[np.arange(2)[None, :], codes].reshape(len(x), 16)
    q, x = q.astype("f"), x.astype("f")
    a = original_adc(q, centers, codes).max(axis=1)
    e = (torch.from_numpy(q) @ torch.from_numpy(x).T).numpy().max(axis=1)
    if failure == "origin":
        e[-1] += 0.1
    if failure == "adc":
        a[0] = np.nextafter(a[0], np.float32(0))
    args = (q, x, c, centers, codes, e, a, False)
    if failure == "none":
        assert scores.measured_block(*args)[1]["adc_bit_matches"] == len(q)
    else:
        with pytest.raises(Hold):
            scores.measured_block(*args)


def test_mock_ranges(tmp_path):
    x = np.arange(42, dtype=np.float32).reshape(14, 3)
    f = tmp_path / "test.npy"
    np.save(f, x)
    idx = np.array([1, 3, 4, 12])
    take, ev = selected_read(f, idx, total=14, width=3)
    assert np.array_equal(take, x[idx]) and ev["runs"] == 3 and not ev["whole_mixed_file_read"]
    with pytest.raises(Hold):
        selected_read(f, idx[::-1], total=14, width=3)


@pytest.mark.skipif(os.name != "nt", reason="Windows paths")
@pytest.mark.parametrize("mode", [os.O_WRONLY, os.O_RDWR, os.O_CREAT, os.O_TRUNC, os.O_APPEND])
def test_no_source_write(mode):
    f = Path("F:/fake/input")
    target = Path("F:/fake/result")
    contract.accepted(f, os.O_RDONLY, {f}, target)
    contract.accepted(target / "a", mode, {f}, target)
    with pytest.raises(Hold):
        contract.accepted(f, mode, {f}, target)
    with pytest.raises(Hold):
        contract.accepted(Path("F:/fake/other"), os.O_RDONLY, {f}, target)


@pytest.mark.parametrize(
    "field,value",
    [
        ("KEEP_RAW_RESULTS", True),
        ("family", "Parent"),
        ("profile", "PQ32"),
        ("scope", ["P", "Gd"]),
        ("reps", 20),
        ("stage", 14),
    ],
)
def test_fail_closed_config(monkeypatch, field, value):
    cfg = contract.config()
    cfg[field] = value
    monkeypatch.setattr(contract, "read", lambda _: cfg)
    with pytest.raises(Hold):
        contract.config()


def test_frozen_production_adc_synthetic_shape():
    import torch
    from research.btnet_campaign.calibration_pq import _adc_scores_chunk

    rng = np.random.default_rng(1313)
    q = unit(rng.normal(size=(6, 512))).astype("f")
    x = unit(rng.normal(size=(3000, 512))).astype("f")
    centers = (rng.normal(size=(64, 256, 8)) * 0.035).astype("f")
    codes = rng.integers(0, 256, (3000, 64), dtype="uint8")
    c = centers[np.arange(64)[None, :], codes].reshape(3000, 512)
    z = _adc_scores_chunk(q, centers, codes)
    origin = (torch.from_numpy(q) @ torch.from_numpy(x).T).numpy()
    res, checks = scores.measured_block(q, x, c, centers, codes, origin.max(axis=1), z.max(axis=1), True)
    assert checks["adc_bit_matches"] == checks["legacy_rows"] == 6 and checks["direct_set_checks"] == 180
    assert np.all(res["rank", "A", "I"] >= 1)


def test_reject_other_role_and_range():
    cfg = contract.config()
    rep = dict(
        counts=cfg["counts"],
        fit_read_each=dict(whole_mixed_file_read=False, runs=171, payload_bytes=44099584),
    )
    ft = dict(group=np.repeat([0, 1, 2], cfg["groups"]), branch=np.repeat([7, 14, 28, 112], cfg["branches"]))
    contract.roles(rep, ft, rep, cfg)
    with pytest.raises(Hold):
        contract.roles(rep, {**ft, "branch": ft["branch"][1:]}, rep, cfg)
    rep["fit_read_each"]["whole_mixed_file_read"] = True
    with pytest.raises(Hold):
        contract.roles(rep, ft, rep, cfg)


def test_duplicate_and_discrepancy():
    with pytest.raises(Hold):
        audit.lookup([{"A": 1}, {"A": 1}], "A")
    with pytest.raises(Hold):
        audit.close(1, 0.9999)
    with pytest.raises(Hold):
        audit.check_tables({}, {})


def test_synthetic_reduction_and_audit(tmp_path):
    # Construct full-sized *denominators* by cycling 36 synthetic vectors, never real samples.
    q, x, c, z = synthetic(36, 3000, 8)
    one, _ = scores.matrix_diagnostics(q, x, c, z, q @ x.T, True)
    take = np.arange(21533) % len(q)
    data = {k: v[take] for k, v in one.items()}
    ft = dict(identity=np.arange(21533) % 496, group=np.repeat([0, 1, 2], [4326, 9419, 7788]))
    rows, norm = summary.summarize(data, ft, c)
    rows["paired"], _ = summary.paired(data, ft["identity"], reps=64)
    rows["timing"] = [
        dict(block=i + 1, rows=n, pairs=n * 3000, seconds=0.02) for i, n in enumerate([256] * 84 + [29])
    ]
    for k, v in rows.items():
        f = tmp_path / (k + ".csv")
        contract.old.table(f, v)
        rows[k] = audit.records(f)
    audit.check_tables(rows, norm)
    rows["overlap"][0]["total_common"] = "1"
    with pytest.raises(Hold):
        audit.check_tables(rows, norm)
