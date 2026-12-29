"""Memory-only identity block resampling and disclosure-limited aggregate tables."""

import numpy as np
from research.btnet_d0.contract import need, digest
from .scores import METHODS, PAIRS, KS, EPS, largest

GROUPS = ("all", "le14", "15_28", "ge29")
CONTRASTS = (("fixed_A_abs", "I"), ("fixed_A_abs", "C"), ("top20_fraction", "I"), ("top20_fraction", "C"))
QUANTILES = (1, 5, 25, 50, 75, 95, 99)


def parts(v):
    need(len(v) > 1 and np.isfinite(v).all() and v.ndim == 1, "aggregate only")
    return {
        f"p{k:02d}": float(q)
        for k, q in zip(QUANTILES, np.quantile(v, np.array(QUANTILES) / 100, method="linear"), strict=True)
    }


def dist(v):
    return dict(
        positive=int(np.sum(v > 0)),
        negative=int(np.sum(v < 0)),
        zero=int(np.sum(v == 0)),
        mean=float(v.mean()),
        mae=float(np.abs(v).mean()),
        rmse=float(np.sqrt(np.mean(v * v))),
        **parts(v),
    )


def join(pieces):
    need(pieces and all(p.keys() == pieces[0].keys() for p in pieces), "inconsistent blocks")
    data = {k: np.concatenate([p[k] for p in pieces], axis=0) for k in pieces[0]}
    n = len(next(iter(data.values())))
    need(n > 0 and all(len(v) == n and np.isfinite(v).all() for v in data.values()), "aggregate denominators")
    return data


def contrasts(data):
    output = []
    for var, key in CONTRASTS:
        if var == "top20_fraction":

            def value(m):
                return data["overlap", "E", m][:, KS.index(20)].astype(float) / 20
        else:

            def value(m):
                return np.abs(data["error", "fixed_A", m])

        output.append(value(key) - value("H"))
    return np.column_stack(output)


def paired(data, ids, reps=2000, seed=8972):
    change = contrasts(data)
    lab, inv = np.unique(ids, return_inverse=True)
    k = len(lab)
    need(k >= 2 and reps >= 2 and len(ids) == len(change) and np.isfinite(change).all(), "bootstrap scope")
    step = np.random.Generator(np.random.PCG64(seed)).integers(0, k, size=(reps, k), dtype=np.int64)
    weights = np.stack([np.bincount(d, minlength=k) for d in step])
    totals = np.zeros((k, len(CONTRASTS)), float)
    np.add.at(totals, inv, change)
    denom = weights @ np.bincount(inv, minlength=k)
    need(np.min(denom) > 0 and np.all(weights.sum(axis=1) == k), "cluster sizes")
    means = weights @ totals / denom[:, None]
    point = change.mean(axis=0)
    need(largest(totals.sum(axis=0) / len(ids) - point) <= EPS and np.isfinite(means).all(), "paired means")
    checks = np.linspace(0, reps - 1, min(32, reps), dtype=int)
    frames = [np.flatnonzero(inv == j) for j in range(k)]
    high = 0.0
    for i in checks:
        v = np.concatenate([frames[j] for j in step[i]])
        high = max(high, largest(change[v].mean(axis=0) - means[i]))
        need(len(v) == denom[i], "oracle sample size")
    need(high <= EPS, "direct frame repeats")
    rows = []
    for col, (metric, key) in enumerate(CONTRASTS):
        lo, cl, ch, hi = np.quantile(means[:, col], [0.00625, 0.025, 0.975, 0.99375], method="linear")
        want = -1 if metric == "fixed_A_abs" else 1
        band = np.array([lo, hi]) * want
        direction = "expected" if min(band) > 0 else "opposite" if max(band) < 0 else "unresolved"
        rows.append(
            dict(
                metric=metric,
                method=key,
                reference="H",
                n=len(ids),
                ids=k,
                delta=point[col],
                lo95=cl,
                hi95=ch,
                lo98_75=lo,
                hi98_75=hi,
                expected_sign=want,
                direction=direction,
            )
        )
    audit = dict(
        reps=reps,
        seed=seed,
        generator="PCG64",
        draw_digest=digest(step),
        min_frames=int(min(denom)),
        max_frames=int(max(denom)),
        independent_repeats=len(checks),
        direct_max_abs=high,
        all_finite=bool(np.isfinite(means).all()),
        family_alpha=0.05,
        contrasts=len(CONTRASTS),
    )
    return rows, audit


def segment(ids, mask, group):
    return dict(group=group, n=int(mask.sum()), ids=int(len(np.unique(ids[mask]))))


def summarize(data, ft, decoded):
    ids = ft["identity"]
    n = len(ids)
    norm = np.sqrt(np.einsum("ij,ij->i", decoded.astype(float), decoded.astype(float)))
    cuts = np.quantile(norm, [0.25, 0.5, 0.75], method="linear")
    need(
        np.min(norm) > 1e-12 and np.all(np.diff(cuts) > 0) and np.all(np.isin(ft["group"], [0, 1, 2])),
        "norm bands",
    )
    bands = np.searchsorted(cuts, norm, side="left")
    chosen = {key: np.searchsorted(cuts, data["code_norm", key], side="left") for key in METHODS}
    strata = [(GROUPS[0], np.ones(n, dtype=bool))] + [(g, ft["group"] == i) for i, g in enumerate(GROUPS[1:])]
    rows = {
        k: []
        for k in [
            "errors",
            "all_pairs",
            "overlap",
            "ranks",
            "precision",
            "decomposition",
            "switch",
            "norm_selection",
            "norm_fixed",
        ]
    }
    for group, mask in strata:
        meta = segment(ids, mask, group)
        count = meta["n"]
        need(count > 1 and meta["ids"] > 1, "insufficient group")
        for key in METHODS:
            for view in ("fixed_A", "fixed_E", "own"):
                v = data["error", view, key][mask]
                rows["errors"].append(dict(**meta, method=key, quantity=view, **dist(v)))
            for view in ("max_gap", "regret", "peak", "code_norm"):
                rows["errors"].append(dict(**meta, method=key, quantity=view, **dist(data[view, key][mask])))
            for view, width in (("all_pairs", len(norm)), ("A21_250", 230)):
                v = data["moment", view, key][mask]
                rows["all_pairs"].append(
                    dict(
                        **meta,
                        method=key,
                        view=view,
                        per_query=width,
                        pairs=count * width,
                        positive_pairs=int(v[:, 3].sum()),
                        mean=v[:, 0].mean(),
                        mae=v[:, 1].mean(),
                        rmse=np.sqrt(v[:, 2].mean()),
                        **{"query_mean_" + k: t for k, t in parts(v[:, 0]).items()},
                    )
                )
            raw = data["raw", key][mask]
            nn, rr, dd = raw.T
            n2 = (nn * nn).mean()
            r2 = (rr * rr).mean()
            cross = -2 * (nn * rr).mean()
            mse = (dd * dd).mean()
            need(abs(mse - (n2 + r2 + cross)) <= EPS, "MSE identity")
            rows["decomposition"].append(
                dict(
                    **meta,
                    selection=key,
                    mean_N=nn.mean(),
                    mean_R=rr.mean(),
                    mean_D=dd.mean(),
                    mean_minus_R=-rr.mean(),
                    D_positive=int((dd > 0).sum()),
                    minus_R_positive=int((rr < 0).sum()),
                    mae_D=np.abs(dd).mean(),
                    mae_minus_R=np.abs(rr).mean(),
                    N2=n2,
                    R2=r2,
                    minus_2NR=cross,
                    D2=mse,
                )
            )
            for b in range(4):
                sel = mask & (chosen[key] == b)
                rows["norm_selection"].append(
                    dict(
                        **meta,
                        method=key,
                        band=b + 1,
                        gallery=int((bands == b).sum()),
                        winners=int(sel.sum()),
                        winner_fraction=sel.sum() / count,
                    )
                )
        for l, r in PAIRS:
            counts = data["overlap", l, r][mask]
            for j, k in enumerate(KS):
                hits = counts[:, j]
                rows["overlap"].append(
                    dict(
                        **meta,
                        left=l,
                        right=r,
                        k=k,
                        total_common=int(hits.sum()),
                        possible=count * k,
                        mean_common=hits.mean(),
                        fraction=hits.sum() / (count * k),
                        equal_set=int((hits == k).sum()),
                        disjoint=int((hits == 0).sum()),
                        left_boundary_ties=int(data["ties", l][mask, j].sum()),
                        right_boundary_ties=int(data["ties", r][mask, j].sum()),
                    )
                )
            for f, t in ((l, r), (r, l)):
                v = data["rank", f, t][mask]
                rows["ranks"].append(
                    dict(
                        **meta,
                        winner=f,
                        ranked_in=t,
                        mean_rank=v.mean(),
                        top1=int((v == 1).sum()),
                        within20=int((v <= 20).sum()),
                        within250=int((v <= 250).sum()),
                        **parts(v),
                    )
                )
        rows["precision"].append(
            dict(
                **meta,
                affine_changed=0,
                **{k: int(data["numeric", k][mask].sum()) for k in ("A_H", "I32_I", "Origin32_E")},
            )
        )
        h = data["rank", "H", "E"] == 1
        i = data["rank", "I", "E"] == 1
        sw = mask & (data["rank", "H", "I"] != 1)
        rw = dict(
            **meta,
            changed=int(sw.sum()),
            unchanged=int((mask & ~sw).sum()),
            changed_to_E=int((sw & i).sum()),
            changed_from_E=int((sw & h).sum()),
            neither=int((sw & ~i & ~h).sum()),
        )
        valid = sw.sum() >= 2 and len(np.unique(ids[sw])) >= 2
        gain = data["switch_gain",][sw]
        cost = data["switch_cost",][sw]
        rows["switch"].append(
            dict(
                **rw,
                mean_ip_gain=gain.mean() if valid else None,
                mean_half_sqnorm_cost=cost.mean() if valid else None,
                mean_H_loss=(cost - gain).mean() if valid else None,
            )
        )
    for b in range(4):
        sel = chosen["A"] == b
        meta = segment(ids, sel, "Q" + str(b + 1))
        good = meta["n"] >= 2 and meta["ids"] >= 2
        for key in METHODS:
            val = data["error", "fixed_A", key][sel]
            measures = dist(val) if good else {k: None for k in dist(np.zeros(2))}
            rows["norm_fixed"].append(dict(**meta, method=key, available=good, **measures))
    gd = dict(
        n=len(norm),
        minimum=norm.min(),
        maximum=norm.max(),
        mean=norm.mean(),
        sd=norm.std(),
        squared_norm_mean=np.mean(norm**2),
        sd_half_squared=np.std(0.5 * norm**2),
        cuts=cuts.tolist(),
        counts=np.bincount(bands, minlength=4).tolist(),
        **parts(norm),
    )
    return rows, gd
