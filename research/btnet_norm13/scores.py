"""Blockwise comparisons on the same unlabelled candidates. No scoring rule is fitted."""

from itertools import combinations
import numpy as np
from research.btnet_d0.contract import need
from research.btnet_d0.diagnose import original_adc

METHODS = ("E", "A", "H", "I", "C")
PAIRS = tuple(combinations(METHODS, 2))
KS = (1, 5, 10, 20, 100, 250)
EPS = 2e-12


def sq(x):
    return np.einsum("ij,ij->i", x, x)


def largest(x):
    return float(np.max(np.abs(x)))


def ordered(s, ks=KS):
    need(
        s.ndim == 2 and len(s) > 0 and s.shape[1] > max(ks) and np.isfinite(s).all(),
        "nonfinite or incomplete scores",
    )
    perm = np.argsort(-s, axis=1, kind="stable")
    sorted_values = np.take_along_axis(s, perm, axis=1)
    ties = sorted_values[:, :-1] == sorted_values[:, 1:]
    need(
        not np.any((sorted_values[:, 1:] > sorted_values[:, :-1]) | (ties & (perm[:, 1:] < perm[:, :-1]))),
        "order/tie break",
    )
    inverse = np.empty_like(perm, dtype=np.int32)
    inverse[np.arange(len(s))[:, None], perm] = np.arange(s.shape[1], dtype=np.int32)
    return perm, inverse, ties[:, np.asarray(ks) - 1].copy()


def intersections(first, inverse, ks=KS):
    """Intersection counts from membership in the other list, never rounded scores."""
    places = np.take_along_axis(inverse, first[:, : max(ks)], axis=1)
    result = np.column_stack([(places[:, :k] < k).sum(axis=1) for k in ks])
    need(np.all(np.diff(result, axis=1) >= 0) and np.all(result <= ks), "intersection counts")
    return result


def compare(q, x, c, raw):
    """Inputs are nominal FP32 units q,x represented in float64, and decoded c."""
    need(q.dtype == x.dtype == c.dtype == np.float64 and raw.dtype == np.float32, "arithmetic dtype")
    need(
        q.ndim == x.ndim == c.ndim == 2
        and x.shape == c.shape
        and q.shape[1] == x.shape[1]
        and raw.shape == (len(q), len(x))
        and len(q) > 0
        and len(x) > 0,
        "input shapes",
    )
    a, b, d = sq(q)[:, None], sq(x)[None, :], sq(c)[None, :]
    need(
        min(a.min(), b.min(), d.min()) > 1e-24
        and max(largest(np.sqrt(a) - 1), largest(np.sqrt(b) - 1)) <= 1e-6,
        "zero norm or unit drift",
    )
    # Fix the reduction path across columns. BLAS remainder tiles can split exact duplicates.
    t = np.einsum("ik,jk->ij", q, x, optimize=False)
    ip = np.einsum("ik,jk->ij", q, c, optimize=False)
    z = raw.astype(np.float64)
    h = ip + (2.0 - a - d) / 2
    e = t / np.sqrt(a * b)
    cos = ip / np.sqrt(a * d)
    scores = dict(E=e, A=1.0 + z / 2, H=h, I=ip, C=cos)
    exact = 2 * t - a - b
    reconstructed = 2 * ip - a - d
    r = 2 * np.einsum("ik,jk->ij", q, x - c, optimize=False)
    diff = reconstructed - exact
    checks = dict(
        adc32_abs=largest(z - reconstructed),
        ip_from_adc_abs=largest((z + a + d) / 2 - ip),
        algebra_abs=max(
            largest(diff - (b - d - r)),
            largest(h - e - (diff / 2 + 1.0 - (a + b) / 2 + t - e)),
            largest((reconstructed + a + d) / 2 - ip),
            largest(ip - (h - (2.0 - a - d) / 2)),
        ),
        unit_approx_abs=max(largest(diff - (1.0 - d - r)), largest(h - e - diff / 2), largest(e - t)),
    )
    need(checks["adc32_abs"] <= 1e-5 and checks["ip_from_adc_abs"] <= 5e-6, "historical ADC vs float64")
    need(checks["algebra_abs"] <= EPS and checks["unit_approx_abs"] <= 2.5e-6, "score decomposition")
    need(
        all(np.isfinite(s).all() for s in scores.values()) and max(largest(e), largest(cos)) <= 1 + EPS,
        "finite scores",
    )
    return scores, (z + a + d) / 2, checks


def oracle(q, x, c, sc, perms, metrics):
    """Direct FP64 squared differences and explicit unit directions, no GEMM.
    Verify full lists by lexicographic sorting and independent Python set intersections.
    """
    hi = 0.0
    cnt = 0
    ix = np.arange(len(x))
    xn = x / np.linalg.norm(x, axis=1)[:, None]
    cn = c / np.linalg.norm(c, axis=1)[:, None]
    for i in np.unique(np.linspace(0, len(q) - 1, min(3, len(q)), dtype=int)):
        row = q[i]
        qr = row / np.linalg.norm(row)
        dist = np.sum(np.square(c - row), axis=1)
        orig = np.sum(np.square(x - row), axis=1)
        norm_c = np.sum(c * c, axis=1)
        norm_q = np.sum(row * row)
        val = dict(
            E=np.sum(xn * qr, axis=1),
            H=1.0 - dist / 2,
            I=(norm_q + norm_c - dist) / 2,
            C=np.sum(cn * qr, axis=1),
        )
        residual = 2 * np.sum(row * (x - c), axis=1)
        hi = max(hi, largest((orig - dist) - (np.sum(x * x, axis=1) - norm_c - residual)))
        for key, v in val.items():
            hi = max(hi, largest(sc[key][i] - v))
        # Direct formula can differ by a few ULPs. Do not resolve ties by rounded scores.
        for key in METHODS:
            order = np.lexsort((ix, -sc[key][i]))
            need(np.array_equal(order, perms[key][i]), "independent lexicographic order")
            if key in val:
                need(np.max(np.diff(val[key][order])) <= 2 * EPS, "direct numeric order")
        for l, r in PAIRS:
            for j, k in enumerate(KS):
                cnt += 1
                need(
                    len(set(perms[l][i, :k]) & set(perms[r][i, :k])) == metrics["overlap", l, r][i, j],
                    "independent top-k",
                )
    need(hi <= EPS, "direct oracle")
    return hi, cnt


def one_view(q, x, c, winners):
    """Exact decomposition at one supplied candidate per row, in negative squared L2."""
    u, v = x[winners], c[winners]
    n = sq(u) - sq(v)
    r = 2 * np.einsum("ij,ij->i", q, u - v)
    actual = sq(q - u) - sq(q - v)
    need(largest(actual - (n - r)) <= EPS, "selected-candidate identity")
    return n, r, actual


def matrix_diagnostics(q, x, c, raw, raw_origin, check_direct):
    sc, ip32, checks = compare(q, x, c, raw)
    rows = np.arange(len(q))
    vals = {}
    perm, pos = {}, {}
    for key in METHODS:
        perm[key], pos[key], ties = ordered(sc[key])
        vals["ties", key] = ties
        vals["code_norm", key] = np.sqrt(sq(c))[perm[key][:, 0]]
    need(np.array_equal(np.argsort(-raw, axis=1, kind="stable"), perm["A"]), "affine rank error")
    need(np.array_equal((1.0 + raw.astype(float) / 2 - 1) * 2, raw.astype(float)), "affine not reversible")
    vals["numeric", "A_H"] = perm["A"][:, 0] != perm["H"][:, 0]
    vals["numeric", "I32_I"] = np.argmax(ip32, axis=1) != perm["I"][:, 0]
    vals["numeric", "Origin32_E"] = np.argmax(raw_origin, axis=1) != perm["E"][:, 0]
    for l, r in PAIRS:
        vals["overlap", l, r] = intersections(perm[l], pos[r])
        for f, t in ((l, r), (r, l)):
            vals["rank", f, t] = pos[t][rows, perm[f][:, 0]] + 1
        need(np.array_equal(vals["rank", l, r] == 1, vals["overlap", l, r][:, 0] == 1), "agreement")
    ew = perm["E"][:, 0]
    em = sc["E"][rows, ew]
    for key, s in sc.items():
        own = perm[key][:, 0]
        for label, idx in (("fixed_A", perm["A"][:, 0]), ("fixed_E", ew), ("own", own)):
            vals["error", label, key] = s[rows, idx] - sc["E"][rows, idx]
        regret = em - sc["E"][rows, own]
        gap = s[rows, own] - em
        need(
            (regret >= 0).all() and largest(gap - vals["error", "own", key] + regret) <= EPS,
            "max gap vs same candidate",
        )
        vals["regret", key] = regret
        vals["max_gap", key] = gap
        vals["peak", key] = s[rows, own]
        err = s - sc["E"]
        for view, v in (
            ("all_pairs", err),
            ("A21_250", np.take_along_axis(err, perm["A"][:, 20:250], axis=1)),
        ):
            vals["moment", view, key] = np.column_stack(
                (
                    v.mean(axis=1),
                    np.abs(v).mean(axis=1),
                    np.mean(v * v, axis=1),
                    np.count_nonzero(v > 0, axis=1),
                )
            )
    for anchor in METHODS:
        n, r, diff = one_view(q, x, c, perm[anchor][:, 0])
        vals["raw", anchor] = np.column_stack((n, r, diff))
    i, h = perm["I"][:, 0], perm["H"][:, 0]
    advantage = sc["I"][rows, i] - sc["I"][rows, h]
    norm_adv = (sq(c)[i] - sq(c)[h]) / 2
    need(
        np.min(advantage) >= 0
        and np.min(norm_adv - advantage) >= -EPS
        and largest(sc["H"][rows, h] - sc["H"][rows, i] - norm_adv + advantage) <= EPS,
        "norm reversal",
    )
    vals["switch_gain",] = advantage
    vals["switch_cost",] = norm_adv
    checks["direct_abs"], checks["direct_set_checks"] = (
        oracle(q, x, c, sc, perm, vals) if check_direct else (0.0, 0)
    )
    checks["affine_rows"] = len(rows)
    return vals, checks


def measured_block(q, gd, c, centers, codes, prior_E, prior_A, direct):
    import torch

    need(
        q.dtype == gd.dtype == c.dtype == np.float32
        and len(q) == len(prior_A) == len(prior_E)
        and prior_A.dtype == prior_E.dtype == np.float32,
        "fixed float32 vectors and historical maxima",
    )
    orig = (torch.from_numpy(q) @ torch.from_numpy(gd).T).numpy()
    max_e = largest(orig.max(axis=1).astype(float) - prior_E)
    need(max_e <= 2e-6, "stored Origin maximum")
    raw = original_adc(q, centers, codes)
    need(np.array_equal(raw.max(axis=1).view(np.uint32), prior_A.view(np.uint32)), "stored ADC maximum")
    m = 0
    if direct:
        from research.btnet_campaign.calibration_pq import _adc_scores_chunk

        m = min(len(q), 32)
        ref = _adc_scores_chunk(q[:m], centers, codes)
        need(np.array_equal(raw[:m].view(np.uint32), ref.view(np.uint32)), "original ADC implementation")
    vals, ch = matrix_diagnostics(q.astype(float), gd.astype(float), c.astype(float), raw, orig, direct)
    ch.update(origin32_abs=max_e, adc_bit_matches=len(q), legacy_rows=m, pairs=len(q) * len(gd))
    return vals, ch
