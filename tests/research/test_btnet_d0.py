"""Synthetic-only verification of D0. Do not use data from any research split."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np
import pytest

from research.btnet_d0.contract import Hold, selected_read, dump, roster, numeric_npz, npy, config
from research.btnet_d0.cells import (
    unit,
    gallery,
    fixed_encoding,
    cell_stats,
    fallback_audit,
    oracle_cells,
    describe_gallery,
)
from research.btnet_d0.diagnose import Diagnostic, ordering, paired_fields, original_adc, oracle_winners
from research.btnet_d0.statistics import bootstrap, point, decision, tail_by_multiplicity, summarize
from research.btnet_d0.run import combined


def test_default_plan(capsys, monkeypatch):
    import research.btnet_d0.run as api

    monkeypatch.setattr("sys.argv", ["program"])
    monkeypatch.setattr(api, "execute", lambda *_: pytest.fail("started experiment"))
    api.main()
    assert "PLAN ONLY" in capsys.readouterr().out
    cfg = config()
    assert cfg["KEEP_RAW_RESULTS"] is False and not any(cfg["restricted"].values())


@pytest.mark.parametrize(
    "function,param",
    [
        (roster, ("fit",)),
        (roster, ("Kd",)),
        (npy, ("fit_raw",)),
        (numeric_npz, ("validation_FT_fit_PQ64", [])),
        (numeric_npz, ("roster_fit", [])),
        (npy, ("safety_raw",)),
    ],
)
def test_disallowed_data(function, param):
    with pytest.raises(Hold):
        function(*param)


def test_append_only(tmp_path):
    f = tmp_path / "x.json"
    dump(f, {"e": 7})
    with pytest.raises(FileExistsError):
        dump(f, {"e": 8})
    with pytest.raises(ValueError):
        dump(tmp_path / "bad", {"e": np.nan})
    assert "7" in f.read_text() and not (tmp_path / "bad").exists()


def test_sparse_read_has_no_neighbor_reads(tmp_path, monkeypatch):
    f = tmp_path / "synthetic.npy"
    x = np.arange(120, dtype=np.float32).reshape(30, 4)
    idx = np.array([0, 1, 5, 8, 9, 10, 29], dtype=np.int32)
    np.save(f, x)
    src = Path.open
    seen = []

    class Trace:
        def __init__(self, h):
            self.h = h

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.h.close()

        def tell(self):
            return self.h.tell()

        def seek(self, n):
            return self.h.seek(n)

        def read(self, n):
            seen.append((self.tell(), n))
            return self.h.read(n)

        def readinto(self, b):
            seen.append((self.tell(), len(b)))
            return self.h.readinto(b)

    def trace(self, mode, buffering):
        assert mode == "rb" and buffering == 0
        return Trace(src(self, mode, buffering=0))

    monkeypatch.setattr(Path, "open", trace)
    y, log = selected_read(f, idx, total=30, width=4)
    expected = set(range(log["header"]))
    for i in idx:
        offset = log["header"] + 16 * i
        expected.update(range(offset, offset + 16))
    touched = set(a + v for a, n in seen for v in range(n))
    assert touched == expected and log["runs"] == 4 and np.array_equal(y, x[idx])


@pytest.mark.parametrize("ind", [[3, 2], [1, 1], [-1, 2], [0, 4], [], [1.5]])
def test_selected_fails_before_open(ind):
    with pytest.raises(Hold):
        selected_read(None, np.asarray(ind), total=4, width=1)


@pytest.mark.parametrize("dtype", ["float64", "int32"])
def test_bad_container(tmp_path, dtype):
    f = tmp_path / "wrong.npy"
    np.save(f, np.ones((5, 2), dtype=dtype))
    with pytest.raises(Hold):
        selected_read(f, np.array([1]), total=5, width=2)


def test_gallery_order_raw_mean():
    rng = np.random.default_rng(9)
    raw = rng.normal(size=(18, 512)).astype("f4") * np.arange(1, 19, dtype="f4")[:, None]
    label = np.tile([1, 0, 2], 6)
    route = rng.permutation(len(label))
    g, err = gallery(raw, label, route, 3)
    avg = np.stack([raw[label == i].astype(float).mean(axis=0) for i in range(3)])
    avg /= np.linalg.norm(avg, axis=1)[:, None]
    assert err < 1e-6 and np.allclose(g, avg, atol=2e-7)


def test_fixed_faiss_without_training():
    import faiss

    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(13)
    cent = rng.normal(size=(4, 256, 8)).astype("f4")
    ix = rng.integers(0, 256, (97, 4), dtype="u1")
    g = cent[np.arange(4)[None, :], ix].reshape(len(ix), -1)
    pc, dec, audit = fixed_encoding(g, g, cent, ix, 2e-6)
    assert np.array_equal(pc, ix) and np.array_equal(g, dec) and audit["assignment_max_gap"] == 0
    ix[0, 0] ^= 1
    with pytest.raises(Hold, match="reassignment"):
        fixed_encoding(g, g, cent, ix, 2e-6)


def test_cells_sparse_branch_threshold():
    # Cell 0 has ten distinct identities. Cell 1 has more frames but just nine IDs. Cell 2 is empty.
    x = np.r_[np.ones(10), np.repeat(2.0, 18)].reshape(-1, 1)
    lab = np.r_[np.arange(10), np.tile(np.arange(9), 2)]
    codes = np.r_[np.zeros(10), np.ones(18)].astype("u1")[:, None]
    cent = np.zeros((1, 3, 1))
    v, vb, s, e, rows = cell_stats(x, lab, codes, cent)
    assert v[0, 0] == 1 and v[0, 1] == vb[0] == v[0, 2] and np.isclose(vb[0], 82 / 28)
    assert s.tolist() == [[False, True, True]] and e.sum() == 1 and rows[0]["p_under10"] == 2
    assert oracle_cells(x, lab, codes, cent, v, vb, s, 10)["cells"] == 3
    gc = np.zeros((20, 1), dtype="u1")
    gc[0] = 2
    assert fallback_audit(s, e, gc, 0.05)["passed"]
    gc[1] = 1
    assert not fallback_audit(s, e, gc, 0.05)["passed"]
    c = v.copy()
    gd = np.ones((20, 1))
    a = describe_gallery(gd, cent, gc, gd * 0, v, vb, s, e, rows, 0.05)
    assert a["substitutions"] == 2 and np.array_equal(c, v)


def test_all_sparse_or_zero():
    for x, code in [(np.ones((12, 1)), np.arange(12) % 2), (np.zeros((12, 1)), np.zeros(12, dtype=int))]:
        with pytest.raises(Hold, match="invalid"):
            cell_stats(x, np.arange(12), code[:, None], np.zeros((1, 2, 1)))


def test_exact_error_and_sign():
    q = np.array([[1.0, 0.0], [1.0, 0.0]])
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    c = np.array([[0.5, 0.5], [0.0, 1.0]])
    data = paired_fields(q, x, c)
    np.testing.assert_allclose(data["r"], [-1.0, 2.0])
    np.testing.assert_allclose(data["over"], [1.5, -2.0])
    np.testing.assert_allclose(data["bias"], [-0.5, 0.0])
    np.testing.assert_allclose(data["excess"], [1.0, 0.0])
    assert not data["expanded_error"].any() and not data["unit_error"].any()


def test_tied_order_and_mad():
    x = np.arange(300, 0, -1, dtype=np.float32)[None, :]
    x[:, [1, 20, 250]] = x[:, [0, 19, 249]]
    order, b, counts = ordering(x)
    assert np.array_equal(order[0], np.arange(300)) and list(counts.values()) == [1, 1, 1]
    expected = x[0, 20:250].astype(float)
    assert b[0] == 1.4826 * np.median(abs(expected - np.median(expected)))
    with pytest.raises(Hold, match="MAD"):
        ordering(x * 0)


def test_block_full_numerical_path():
    import torch

    torch.set_num_threads(2)
    rng = np.random.default_rng(311)
    m, k, w = 64, 256, 8
    g = unit(rng.normal(size=(3000, 512)).astype("f4"))
    q = unit(rng.normal(size=(11, 512)).astype("f4"))
    cent = (rng.normal(size=(m, k, w)) * 0.032).astype("f4")
    codes = rng.integers(0, k, (len(g), m), dtype="u1")
    dec = cent[np.arange(m)[None, :], codes].reshape(len(g), -1)
    v = (rng.uniform(size=(m, k)) + 0.25) / 2000
    model = Diagnostic(g, dec, cent, codes, v, v.mean(axis=1), config()["limits"])
    scores = original_adc(q, cent, codes)
    om = (q @ g.T).max(axis=1)
    qm = scores.max(axis=1)
    a, t, _ = model.check_block(q, om, qm, True)
    assert t["legacy_lex_rows"] == len(q)
    assert (
        oracle_winners(q, g, dec, cent, codes, v, v.mean(axis=1), a, np.arange(len(q)))["oracle_abs_max"]
        < 2e-12
    )
    x = t.copy()
    assert combined([t, x])["pq_bit_matches"] == 2 * len(q)
    scope, dist, views = summarize(a, np.arange(len(q)), np.full(len(q), 28))
    assert scope[0]["n"] == len(q) and len(views) == 14 and len(dist) == 15
    assert scope[4]["n"] == 0 and scope[4]["mean_r"] is None
    with pytest.raises(Hold, match="PQ"):
        model.check_block(q, om, np.nextafter(qm, np.inf, dtype=np.float32), False)
    with pytest.raises(Hold, match="original"):
        model.check_block(q, om + 1, qm, False)
    assert not torch.cuda.is_initialized()


def test_percentile_ties_and_identity_counts():
    u = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0])
    z = point(np.ones(len(u)), u, u)
    assert z["low_n"] == 3 and z["high_n"] == 3
    assert z["positive_difference"] == 3.0
    with pytest.raises(Hold, match="inseparable"):
        point(u, u * 0, u)
    with pytest.raises(Hold):
        tail_by_multiplicity(u, u, np.zeros_like(u, dtype=int))


@pytest.mark.parametrize("seed", [4, 5, 9, 20, 8972])
def test_multiplicity_quartiles(seed):
    rng = np.random.default_rng(seed)
    for n in range(40, 48):
        u = np.sort(rng.integers(0, 40, n).astype(float))
        y = rng.random(n)
        w = rng.integers(0, 4, n)
        ix = np.repeat(np.arange(n), w)
        ref = point(u[ix], u[ix], y[ix])["positive_difference"]
        assert abs(tail_by_multiplicity(u, y, w) - ref) < 1e-12


def test_paired_bootstrap_literal_and_order():
    from research.btnet_d0.statistics import reference_draw

    seq = np.arange(1, 20)
    ids = np.repeat(seq * 2, seq)
    x = np.linspace(0.01, 0.5, len(ids))
    d = -x * x
    out = bootstrap(ids, d, x, x, reps=72)
    draws = np.random.default_rng(8972).integers(0, len(seq), (72, len(seq)))
    literal = []
    for t in draws:
        idx = np.hstack([np.where(ids == seq[i] * 2)[0] for i in t])
        literal.append(reference_draw(d[idx], x[idx], x[idx], np.ones(len(idx), dtype=int)))
    assert out["status"] == "PASS" and out["min_frames"] != out["max_frames"]
    np.testing.assert_allclose(
        out["oracle_bounds"],
        [np.quantile(np.array(literal)[:, 0], 0.975), np.quantile(np.array(literal)[:, 1], 0.025)],
        atol=1e-15,
    )
    rev = bootstrap(ids[::-1], d[::-1], x[::-1], x[::-1], reps=72)
    np.testing.assert_allclose(out["oracle_bounds"], rev["oracle_bounds"], atol=1e-15)
    assert out["draw_digest"] == rev["draw_digest"]


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (-1.0, 1.0, "PASS"),
        (0.0, 1.0, "FAIL"),
        (-1.0, 0.0, "FAIL"),
        (1.0, 1.0, "FAIL"),
        (-1.0, -1.0, "FAIL"),
        (0.0, 0.0, "FAIL"),
    ],
)
def test_strict_decision(a, b, expected):
    assert decision(a, b) == expected


def test_nan_no_replacement():
    with pytest.raises(Hold):
        decision(np.nan, 1)
    with pytest.raises(Hold):
        point(np.array([0.0, 1.0]), np.array([np.nan, 0.0]), np.zeros(2))
