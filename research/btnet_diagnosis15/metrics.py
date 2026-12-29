"""Fixed-score descriptive analyses. Nothing here chooses a score, threshold or model."""

import numpy as np
from scipy.stats import rankdata
from research.btnet_d0.contract import need
from research.btnet_transfer14b.statistics import interval, triple

LEVELS = (7, 14, 28, 112)


def groups(br):
    yield "all", np.ones(len(br), bool)
    for g in LEVELS:
        yield g, br == g


def corr(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / d) if d > 0 else None


def demean(x, i, n):
    return x - (np.bincount(i, weights=x) / n)[i]


def icc(n, y):
    """Unbalanced one-way random-effects method of moments for binary outcomes."""
    a = len(n)
    N = n.sum()
    if a < 2 or N <= a:
        return None
    msw = (y.sum() - (y * y / n).sum()) / (N - a)
    msb = ((y * y / n).sum() - y.sum() ** 2 / N) / (a - 1)
    size = (N - n @ n / N) / (a - 1)
    den = msb + (size - 1) * msw
    return float((msb - msw) / den) if den > 0 else None


def describe(v):
    if not len(v):
        return dict.fromkeys(["mean", "sd", "p05", "p50", "p90", "p95", "p99", "p999"])
    need(np.isfinite(v).all(), "nonfinite score")
    return dict(
        mean=v.mean(),
        sd=v.std(),
        **dict(
            zip(
                ["p05", "p50", "p90", "p95", "p99", "p999"],
                np.quantile(v, [0.05, 0.5, 0.9, 0.95, 0.99, 0.999]),
                strict=True,
            )
        ),
    )


def score_rows(meta, q, br, role):
    for g, idx in groups(br):
        for label in (
            ("max",) if role in ("U", "inner", "safety") else ("genuine", "eligible")
        ):
            mask = idx & (q.rank <= 20) if label == "eligible" else idx
            z = q.score[mask]
            ids = q.identity[mask]
            n = len(z)
            a, i, c = np.unique(ids, return_inverse=True, return_counts=True)
            out = dict(
                **meta,
                role=role,
                branch=g,
                subset=label,
                n=n,
                n_ids=len(a),
                max_images=int(c.max()) if n else 0,
                **describe(z),
            )
            out["tail_top_1pct_ids"] = (
                int(np.unique(ids[z >= out["p99"]]).size) if n else None
            )
            out["tail_n_inclusive"] = int(np.sum(z >= out["p99"])) if n else None
            for key in ("fiqa_norm", "fiqa_score", "norm_score"):
                out["rho_" + key] = out["within_id_" + key] = None
            out["multi_ids"] = int((c > 1).sum())
            if n >= 10 and len(a) >= 3:
                f, h, t = [
                    rankdata(x)
                    for x in (q.feats["fiqa_score"][mask], q.feats["raw_norm"][mask], z)
                ]
                for k, x, y in (
                    ("fiqa_norm", f, h),
                    ("fiqa_score", f, t),
                    ("norm_score", h, t),
                ):
                    out["rho_" + k] = corr(x, y)
                    if (c > 1).sum() >= 3:
                        out["within_id_" + k] = corr(demean(x, i, c), demean(y, i, c))
            yield out


def risks(meta, pop, q, r, off, bits, role):
    for g, mask in groups(pop.branch):
        eligible = mask & (q.rank <= 20)
        n = int(mask.sum())
        ne = int(eligible.sum())
        c = bits[mask]
        _, i, a = np.unique(q.identity[mask], return_inverse=True, return_counts=True)
        y = np.bincount(i[c], minlength=len(a)).astype(float)
        # Summaries only. Use the exact staged residual comparison for actual events.
        cuts = (q.score[eligible] - r[eligible]) + off
        diff = r[eligible] - off
        need(int(c.sum()) == int((diff >= 0).sum()), "threshold replay")
        res = dict(
            **meta,
            role=role,
            branch=g,
            n=n,
            eligible=ne,
            accepted=int(c.sum()),
            accept_eligible_pct=100 * c.sum() / ne if ne else None,
            n_ids=len(a),
            active_ids=int((y > 0).sum()),
            max_id_hits=int(y.max()) if n else None,
            top5_share_pct=100 * np.sort(y)[-5:].sum() / y.sum() if y.sum() else None,
            macro_pct=100 * np.mean(y / a) if n else None,
            icc1=icc(a.astype(float), y) if n else None,
            **{
                "cut_" + k: v
                for k, v in describe(cuts).items()
                if k in ("p05", "p50", "p95", "mean")
            },
            **{
                "gap_" + k: v
                for k, v in describe(diff).items()
                if k in ("p50", "p95", "p99")
            },
        )
        yield res


def pair(meta, pop, before, after, kind):
    need(before.shape == after.shape == (pop.n,), "pair shape")
    for g, m in groups(pop.branch):
        n = int(m.sum())
        gains = int((m & after & ~before).sum())
        losses = int((m & before & ~after).sum())
        z = pop.sim_count(after & m) - pop.sim_count(before & m)
        denom = pop.den if g == "all" else pop.bd[g]
        ci = interval(100 * z / denom) if denom.min() > 0 else (None, None)
        y = np.bincount(pop.cluster[m & after], minlength=len(pop.ids)) - np.bincount(
            pop.cluster[m & before], minlength=len(pop.ids)
        )
        need(gains - losses == int(y.sum()), "pair counts")
        yield dict(
            **meta,
            event=kind,
            branch=g,
            n=n,
            gains=gains,
            losses=losses,
            delta=gains - losses,
            pp=100 * (gains - losses) / n if n else None,
            lo95=ci[0],
            hi95=ci[1],
            ids_up=(y > 0).sum(),
            ids_down=(y < 0).sum(),
            abs_max_id_delta=int(abs(y).max()),
            leave_one_id_min_delta=int(y.sum() - y.max()),
            leave_one_id_max_delta=int(y.sum() - y.min()),
        )


def recovery(meta, pop, o, a, v):
    for g, m in groups(pop.branch):
        z = triple(dict(**meta, branch=g), o[m], a[m], v[m])
        den = pop.sim_count(m & o & ~a)
        ci = (
            interval(100 * pop.sim_count(m & o & ~a & v) / den)
            if den.min() > 0
            else (None, None)
        )
        yield dict(**z, lo95=ci[0], hi95=ci[1])


def decomposition(d, t, kind, db=None, tb=None):
    """Target weights replaced by development weights. No missing-stratum extrapolation."""
    key = "n_u" if kind == "fp" else "n_k"
    nd = sum(int(x[key]) for x in d.values())
    nt = sum(int(x[key]) for x in t.values())
    rows = []
    for g in LEVELS:
        a = int(d[g][key])
        b = int(t[g][key])
        need(not a or b, "missing official stratum")

        def count(x, z):
            if z is not None:
                need(int(z[g][key]) == int(x[g][key]), "baseline denominator")
            return int(x[g][kind]) - (int(z[g][kind]) if z is not None else 0)

        xd = count(d, db)
        xt = count(t, tb)
        wd = a / nd
        wt = b / nt
        pd = 100 * xd / a if a else None
        pt = 100 * xt / b if b else None
        rows.append(
            dict(
                branch=g,
                n_dev=a,
                n_test=b,
                w_dev=wd,
                w_test=wt,
                dev_rate=pd,
                test_rate=pt,
                dev_pp=100 * xd / nd,
                test_pp=100 * xt / nt,
                standardized_pp=wd * pt if a else 0.0,
                mix_pp=(wt - wd) * pt if a else 0.0,
                within_pp=wd * (pt - pd) if a else 0.0,
                unsupported_pp=100 * xt / nt if not a else 0.0,
            )
        )
    totals = {
        k: sum(x[k] for x in rows)
        for k in (
            "dev_pp",
            "test_pp",
            "standardized_pp",
            "mix_pp",
            "within_pp",
            "unsupported_pp",
        )
    }
    need(
        abs(
            totals["test_pp"]
            - totals["dev_pp"]
            - sum(totals[k] for k in ("within_pp", "mix_pp", "unsupported_pp"))
        )
        < 1e-9,
        "decomposition",
    )
    return rows + [
        dict(
            branch="all",
            n_dev=nd,
            n_test=nt,
            w_dev=1,
            w_test=1,
            dev_rate=totals["dev_pp"],
            test_rate=totals["test_pp"],
            **totals,
        )
    ]
