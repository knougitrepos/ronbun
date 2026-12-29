"""Image-weighted statistics with paired, whole-identity cluster resampling."""

import numpy as np
from .contract import need, digest


def quartiles(u):
    low, high = np.quantile(u, [0.25, 0.75], method="linear")
    need(np.isfinite([low, high]).all() and low < high, "inseparable quartiles")
    return float(low), float(high)


def point(delta, u, positive):
    need(len(delta) == len(u) == len(positive) and np.isfinite([delta, u, positive]).all(), "point inputs")
    lo, hi = quartiles(u)
    left = u <= lo
    right = u >= hi
    need(left.any() and right.any() and not (left & right).any(), "tail definition")
    p0 = positive[left].mean()
    p1 = positive[right].mean()
    return dict(
        loss_difference=float(delta.mean()),
        positive_difference=float(p1 - p0),
        q25=lo,
        q75=hi,
        low_positive=float(p0),
        high_positive=float(p1),
        low_n=int(left.sum()),
        high_n=int(right.sum()),
        tie_q25=int((u == lo).sum()),
        tie_q75=int((u == hi).sum()),
    )


def tail_by_multiplicity(u, y, w):
    """Exactly the type-7 quartiles of the expanded sorted multiset, retaining ties."""
    counts = np.cumsum(w, dtype=np.int64)
    last = counts[-1] - 1
    need(last >= 1, "empty resample")
    chunks = np.array([last, 3 * last], dtype=np.int64)
    low = chunks // 4
    frac = (chunks % 4) * 0.25
    loc = np.searchsorted(counts, np.r_[low, np.minimum(low + 1, last)], side="right")
    x, z = u[loc[:2]], u[loc[2:]]
    cut = np.where(frac < 0.5, x + (z - x) * frac, z - (z - x) * (1.0 - frac))
    need(cut[0] < cut[1], "inseparable bootstrap quartiles")
    a = np.searchsorted(u, cut[0], side="right")
    b = np.searchsorted(u, cut[1], side="left")
    ln = counts[a - 1] if a > 0 else 0
    rn = last + 1 - (counts[b - 1] if b else 0)
    need(a <= b and ln and rn, "missing bootstrap tail")
    return float(np.sum(y[b:] * w[b:]) / rn - np.sum(y[:a] * w[:a]) / ln)


def reference_draw(delta, u, positive, multiplicity):
    """Independent explicitly repeated frames. Used only for numerical auditing."""
    index = np.repeat(np.arange(len(u)), multiplicity)
    uu, yy = u[index], positive[index]
    # Order statistics by partial selection; compare against the CDF routine.
    parts = (len(index) - 1) * np.array([0.25, 0.75])
    lo = np.floor(parts).astype(int)
    hi = np.ceil(parts).astype(int)
    values = np.partition(uu, np.r_[lo, hi])
    q = values[lo] + (values[hi] - values[lo]) * (parts - lo)
    low = uu <= q[0]
    high = uu >= q[1]
    need(q[0] < q[1] and low.any() and high.any(), "oracle quartiles")
    return np.array([delta[index].mean(), yy[high].mean() - yy[low].mean()])


def decision(upper, lower):
    need(np.isfinite([upper, lower]).all(), "invalid bound")
    return "PASS" if upper < 0.0 and lower > 0.0 else "FAIL"


def bootstrap(identity, delta, u, positive, *, reps=2000, seed=8972, monitor=None):
    theta = point(delta, u, positive)
    names, inv = np.unique(identity, return_inverse=True)
    k = len(names)
    need(len(inv) == len(u) and k >= 2 and reps >= 2, "identity block")
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(0, k, size=(reps, k), dtype=np.int64)
    summed = np.bincount(inv, weights=delta, minlength=k)
    size = np.bincount(inv, minlength=k)
    order = np.argsort(u, kind="stable")
    sorted_id, uu, yy = inv[order], u[order], positive[order]
    estimates = np.empty((reps, 2), np.float64)
    errors = []
    sizes = []
    check_at = set(np.linspace(0, reps - 1, min(32, reps), dtype=int))
    for i, draw in enumerate(draws):
        count = np.bincount(draw, minlength=k)
        n = int(size @ count)
        sizes.append(n)
        estimates[i, 0] = float(summed @ count) / n
        estimates[i, 1] = tail_by_multiplicity(uu, yy, count[sorted_id])
        if i in check_at:
            alt = reference_draw(delta, u, positive, count[inv])
            errors.append(np.max(np.abs(alt - estimates[i])))
        if monitor is not None and (i + 1) % 500 == 0:
            monitor.check()
    need(np.isfinite(estimates).all() and max(errors) < 2e-12, "bootstrap reference")
    upper = float(np.quantile(estimates[:, 0], 0.975, method="linear"))
    lower = float(np.quantile(estimates[:, 1], 0.025, method="linear"))

    # Second implementation of the confidence endpoints.
    def at(x, p):
        j = (len(x) - 1) * p
        a = int(np.floor(j))
        b = int(np.ceil(j))
        return x[a] + (x[b] - x[a]) * (j - a)

    oracle = [at(sorted(estimates[:, i]), p) for i, p in enumerate([0.975, 0.025])]
    need(np.max(np.abs(np.array([upper, lower]) - oracle)) < 2e-12, "confidence endpoints")
    status = decision(upper, lower)
    need(decision(*oracle) == status, "boundary consistency")
    return dict(
        status=status,
        methods="paired identity bootstrap, all frames, empirical quartiles recomputed, type 7",
        ids=k,
        n=len(delta),
        repetitions=reps,
        seed=seed,
        bitgen="PCG64",
        draw_digest=digest(draws),
        min_frames=min(sizes),
        max_frames=max(sizes),
        valid=len(estimates),
        one_tail=0.025,
        family_alpha=0.05,
        point=theta,
        loss_upper_975=upper,
        tail_lower_025=lower,
        loss_pass=upper < 0,
        tail_pass=lower > 0,
        oracle_replicates=len(errors),
        oracle_max_abs=max(errors),
        oracle_bounds=oracle,
        independent_confirmation=False,
        fpir_guarantee=False,
        downstream_authorized=False,
    )


def summarize(result, ids, branch):
    hist = point(result["delta"], result["u"], result["positive"])
    qlo, qhi = hist["q25"], hist["q75"]
    u = result["u"]
    groups = {
        "all": np.ones(len(u), bool),
        "low_u": u <= qlo,
        "middle_u": (u > qlo) & (u < qhi),
        "high_u": u >= qhi,
    }
    groups.update({"branch_" + str(b): branch == b for b in (7, 14, 28, 112)})
    rows = []
    for label, take in groups.items():
        n = int(take.sum())
        out = dict(group=label, n=n, ids=int(len(np.unique(ids[take]))))
        for k in (
            "u",
            "u_block",
            "r",
            "r2",
            "bias",
            "actual_over",
            "raw_over",
            "adjusted_over",
            "positive",
            "v_cell",
            "v_block",
            "loss_cell",
            "loss_block",
            "delta",
        ):
            out["mean_" + k] = float(result[k][take].mean()) if n else None
        for k in ["raw_over", "adjusted_over", "actual_over"]:
            vals = result[k][take]
            out[k + "_positive_n"] = int((vals > 0).sum())
            out[k + "_positive_fraction"] = float(np.mean(vals > 0)) if n else None
            out[k + "_abs_mean"] = float(np.mean(np.abs(vals))) if n else None
            out[k + "_positive_part_mean"] = float(np.mean(np.maximum(vals, 0))) if n else None
        rows.append(out)
    distributions = []
    for k in (
        "u",
        "u_block",
        "r",
        "bias",
        "raw_over",
        "actual_over",
        "adjusted_over",
        "positive",
        "r2",
        "v_cell",
        "v_block",
        "delta",
        "loss_block",
        "loss_cell",
        "mad_scale",
    ):
        x = result[k]
        q = np.quantile(x, [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0], method="linear")
        distributions.append(
            dict(
                field=k,
                mean=x.mean(),
                sd=x.std(),
                **dict(zip(("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max"), q)),
            )
        )
    secondary = []
    for prefix, cnt in [("all_", 3000), ("rank21_250_", 230)]:
        for k in ("u", "bias", "over", "abs_over", "positive", "r2", "distortion_delta"):
            x = result[prefix + k]
            secondary.append(
                dict(
                    scope=prefix.rstrip("_"),
                    metric=k,
                    queries=len(x),
                    candidates_per_query=cnt,
                    mean_of_query_means=x.mean(),
                    p50_query_mean=np.median(x),
                    p95_query_mean=np.quantile(x, 0.95),
                )
            )
    return rows, distributions, secondary
