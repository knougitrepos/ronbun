"""Fit independently on inner U only. Safety and prior records never enter the fit."""

import numpy as np

from research.btnet_np import allocation as alloc
from research.btnet_np import guard
from research.btnet_d0.contract import need, read, NP
from .contract import MODS, SCORES, METHODS, TARGETS, GUARDS, PRIOR


def tag(fam, profile, target):
    return alloc.key(fam, profile, target)


def equal_shifts(res, groups, t):
    out = []
    for j in range(3):
        x = res[groups == j]
        need(len(x) > 0, "missing Equal-U stratum")
        off = alloc.cutoff(np.sort(x)[::-1], alloc.budget(len(x), t))
        need((x >= off).sum() <= alloc.budget(len(x), t), "equal FP count")
        out.append(off)
    return out


def train_one(u, t):
    need(np.all(u.fold >= 0) and not u.rank.any(), "training must use inner U")
    shapes = {
        m: alloc.fit_shape(u, t, m) for m in ("Constant", "Global-safe", "C", "FBCC")
    }
    margins = alloc.residual(u, shapes["Global-safe"])
    return dict(shape=shapes, equal=equal_shifts(margins, u.group, t))


def predict(q, block):
    r = {
        m: alloc.residual(q, shape)
        for m, shape in block["shape"].items()
        if m != "Global-safe"
    }
    r["Equal-U"] = alloc.residual(q, block["shape"]["Global-safe"]) - np.take(
        block["equal"], q.group
    )
    need(
        set(r) == set(METHODS)
        and all(v.shape == (len(q),) and np.isfinite(v).all() for v in r.values()),
        "residual shapes",
    )
    return r


def fit_all(packs):
    spec = {}
    for fam in MODS:
        for p in SCORES:
            u = packs[fam][p]
            need(
                len(u) == 21533
                and len(np.unique(u.identity)) == 496
                and set(np.unique(u.fold)) == set(range(4)),
                "fit cohort",
            )
            for t in TARGETS:
                b = train_one(u, t)
                predict(u, b)
                spec[tag(fam, p, t)] = b
    need(len(spec) == 32, "shape coverage")
    return spec


def compare_tree(x, y):
    if isinstance(x, dict):
        need(isinstance(y, dict) and x.keys() == y.keys(), "reference json keys")
        return max([0.0] + [compare_tree(x[k], y[k]) for k in x])
    if isinstance(x, (list, tuple)):
        need(
            isinstance(y, (list, tuple)) and len(x) == len(y),
            "reference vector lengths",
        )
        return max([0.0] + [compare_tree(a, b) for a, b in zip(x, y, strict=True)])
    if isinstance(x, (float, np.floating)):
        delta = abs(x - y)
        need(np.isfinite(delta) and delta <= 1e-9, "reference float drift")
        return float(delta)
    need(x == y, "reference int/label drift")
    return 0.0


def shape_check(shapes):
    # Already estimated and written, previous selected shapes are audit references only.
    old = read(NP / "rules/selected.json")
    dif = []
    for fam in MODS:
        for score, prior in PRIOR.items():
            for t in TARGETS:
                block = old[tag(fam, prior, t)]
                current = shapes[tag(fam, score, t)]
                expected = dict(
                    shape={m: block["shape"][m] for m in current["shape"]},
                    equal=block["plan"]["Global-safe"]["equal"],
                )
                dif.append(compare_tree(current, expected))
    return dict(
        status="PASS",
        max_abs=max(dif),
        blocks=len(dif),
        previous_rules_consumed_for_fit=False,
    )


def calibration(packs, shapes, cfg):
    ids = packs["Parent"]["ADC"].identity
    boot = guard.draws(ids, cfg["replicates"], cfg["seed"]["safety"])
    frozen = {}
    summary = []
    caps = {t: guard.iid_cap(len(ids), t) for t in TARGETS}
    for fam in MODS:
        for p in SCORES:
            u = packs[fam][p]
            need(
                np.array_equal(u.identity, ids)
                and (u.fold == -2).all()
                and not u.rank.any()
                and len(u) == 10929
                and len(np.unique(ids)) == 320,
                "safety restriction",
            )
            for t in TARGETS:
                key = tag(fam, p, t)
                margins = predict(u, shapes[key])
                frozen[key] = {}
                for m in METHODS:
                    v = margins[m]
                    opt = guard.offsets(v, t, *boot, caps[t])
                    frozen[key][m] = opt
                    for g in GUARDS:
                        a = opt[g]
                        limit = int(a["limit"])
                        off = a["offset"]
                        first = np.sort(v)[::-1][limit]
                        need(
                            off == max(0.0, np.nextafter(first, np.inf))
                            and a["fp"] == int((v >= off).sum()) <= limit,
                            "guard threshold",
                        )
                        need(g == "empirical" or a["boot_pass"] >= 1900, "coverage")
                        summary.append(
                            dict(
                                family=fam,
                                score=p,
                                target=t,
                                method=m,
                                guard=g,
                                n=len(v),
                                nominal=alloc.budget(len(v), t),
                                pre_fp=int((v >= 0).sum()),
                                tied_at_boundary=int((v == first).sum()),
                                **a,
                                realized_pct=100 * a["fp"] / len(v),
                            )
                        )
    need(len(summary) == 256, "safety matrix")
    return frozen, summary


def safety_check(frozen):
    old = read(NP / "rules/frozen.json")
    dif = []
    for fam in MODS:
        for p, pf in PRIOR.items():
            for t in TARGETS:
                prior = old[tag(fam, pf, t)]
                x = frozen[tag(fam, p, t)]
                dif.append(compare_tree(x, {m: prior[m] for m in METHODS}))
    return dict(
        status="PASS",
        max_abs=max(dif),
        blocks=len(dif),
        guards_checked_including_intermediate=len(dif) * 12,
    )


def reference_counts(table, previous, mode):
    key = {
        (
            r["family"],
            r["profile"],
            int(r["target"]),
            r["method"],
            r["guard"] if mode == "B" else "matched",
        ): r
        for r in previous
    }
    count = 0
    skip = 0
    for r in table:
        if r["score"] not in PRIOR:
            continue
        v = key[r["family"], PRIOR[r["score"]], r["target"], r["method"], r["guard"]]
        if mode == "A" and int(v["fp"]) != r["fp"]:
            skip += 1
            continue
        for col in ("n_k", "n_u", "fp", "tp", "rank_fail", "threshold_fail"):
            need(int(v[col]) == r[col], f"{mode} validation count drift {col}")
        if mode == "B":
            need(abs(float(v["offset"]) - r["offset"]) <= 1e-9, "B offset drift")
        count += 1
    need(count + skip == (128 if mode == "B" else 64), "legacy comparison coverage")
    return dict(
        mode=mode,
        matched_rows=count,
        not_comparable_due_to_achieved_fp=skip,
        mismatches=0,
    )
