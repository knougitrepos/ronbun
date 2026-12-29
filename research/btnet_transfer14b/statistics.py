"""Fixed-rule paired resampling, including per-branch uncertainty and a separate common-FP diagnosis."""

from __future__ import annotations
import numpy as np
from research.btnet_d0.contract import need, digest
from research.btnet_np.allocation import budget, common_boundaries
from research.btnet_np.guard import draws
from .contract import MODS, SCORES, METHODS, GUARDS, TARGETS
from .rules import tag, predict


def interval(v, alpha=0.05):
    if v is None:
        return None, None
    return tuple(
        float(x) for x in np.quantile(v, [alpha / 2, 1 - alpha / 2], method="linear")
    )


class Population:
    def __init__(self, ids, branch, seed, reps=2000):
        self.n = len(ids)
        self.ids, self.counts = np.unique(ids, return_counts=True)
        self.cluster, w, self.den = draws(ids, reps, seed)
        need(
            len(ids) == len(branch)
            and self.den.min() > 0
            and np.array_equal(w @ self.counts, self.den),
            "draw denominators",
        )
        self.w = w.astype(float)
        self.branch = branch
        self.draw_hash = digest(w)
        self.masks = {b: branch == b for b in (7, 14, 28, 112)}
        self.bd = {b: self.sim_count(v) for b, v in self.masks.items()}
        self.seed = seed

    def sim_count(self, bits):
        need(bits.dtype == np.bool_ and len(bits) == self.n, "event mask")
        counts = np.bincount(self.cluster[bits], minlength=len(self.ids))
        sims = self.w @ counts
        need(
            int(counts.sum()) == int(bits.sum())
            and np.array_equal(sims[:8], np.sum(self.w[:8] * counts, axis=1)),
            "count oracle",
        )
        return sims

    def measure(self, bits, branch=None):
        if branch is None:
            n = self.n
            den = self.den
            x = bits
        else:
            n = int(self.masks[branch].sum())
            den = self.bd[branch]
            x = bits & self.masks[branch]
        y = int(x.sum())
        if n == 0:
            return (0, 0, None, None, None, None)
        rates = 100 * self.sim_count(x) / den if den.min() > 0 else None
        lo, hi = interval(rates)
        return n, y, 100 * y / n, lo, hi, rates

    def describe(self):
        return dict(
            n=self.n,
            ids=len(self.ids),
            min_images=int(self.counts.min()),
            max_images=int(self.counts.max()),
            seed=self.seed,
            draw_hash=self.draw_hash,
            draws=len(self.den),
            sample_n=[int(self.den.min()), int(self.den.max())],
            groups={str(k): int(v.sum()) for k, v in self.masks.items()},
        )


def events(ru, rk, k_rank, offset):
    need(
        np.isfinite(offset)
        and np.isfinite(ru).all()
        and np.isfinite(rk).all()
        and k_rank.shape == rk.shape
        and (k_rank > 0).all()
        and (k_rank <= 3000).all(),
        "decision inputs",
    )
    eligible = k_rank <= 20
    fp = ru >= offset
    tp = eligible & (rk >= offset)
    rf = ~eligible
    tf = eligible & (rk < offset)
    need(np.all(tp.astype(int) + rf + tf == 1), "threshold/rank split")
    return fp, tp, rf, tf


def condition(meta, u, k, ru, rk, rank, off, common=None):
    fp, tp, rf, tf = events(ru, rk, rank, off)
    t = meta["target"]
    cap = budget(u.n, t)
    nu, f, fpr, fl, fh, us = u.measure(fp)
    nk, h, tpr, tl, th, ks = k.measure(tp)
    if common is not None:
        need(f == common <= cap, "common count")
    need(h + rf.sum() + tf.sum() == nk, "TP sum")
    contrib = np.bincount(u.cluster[fp], minlength=len(u.ids))
    row = dict(
        **meta,
        n_u=nu,
        n_k=nk,
        fp_budget=cap,
        fp=f,
        fpir_pct=fpr,
        fpir_lo95=fl,
        fpir_hi95=fh,
        met=f * 100 <= nu * t,
        fpir_upper_within=fh <= t,
        tp=h,
        tpir20_pct=tpr,
        tpir_lo95=tl,
        tpir_hi95=th,
        rank_hit=nk - int(rf.sum()),
        rank_fail=int(rf.sum()),
        threshold_fail=int(tf.sum()),
        offset=off,
        tied_u=int((ru == off).sum()),
        tied_k_eligible=int(((rk == off) & (rank <= 20)).sum()),
        n_fp_ids=int(np.sum(contrib > 0)),
        max_fp_one_id=int(contrib.max()),
        excess_fp=f - cap,
        all_reject=not (f or h),
        equal_diagnostic_budget=common,
    )
    branch = []
    for level in u.masks:
        n, a, p, left, r, _ = u.measure(fp, level)
        v, b, q, j, z, _ = k.measure(tp, level)
        branch.append(
            dict(
                **meta,
                branch=level,
                n_u=n,
                fp=a,
                fpir_pct=p,
                fpir_lo95=left,
                fpir_hi95=r,
                n_k=v,
                tp=b,
                tpir20_pct=q,
                tpir_lo95=j,
                tpir_hi95=z,
                rank_fail=int((rf & k.masks[level]).sum()),
                threshold_fail=int((tf & k.masks[level]).sum()),
            )
        )
    for col in ("n_u", "n_k", "tp", "fp", "rank_fail", "threshold_fail"):
        need(sum(g[col] for g in branch) == row[col], "branch sum")
    return dict(row=row, u=fp, k=tp, us=us, ks=ks), branch


def difference(alt, base, ref):
    a = alt["row"]
    b = base["row"]
    fields = ("family", "score", "target", "method", "guard")
    need(
        all(a[x] == b[x] for x in ("family", "target", "guard", "n_u", "n_k")),
        "unpaired",
    )
    out = {c: a[c] for c in fields}
    out.update(
        reference=ref,
        ref_method=b["method"],
        ref_score=b["score"],
        both_met=a["met"] and b["met"],
        same_fp=a["fp"] == b["fp"],
    )
    for pop, field, met in (("u", "fp", "fpir_pct"), ("k", "tp", "tpir20_pct")):
        sim = alt[pop + "s"] - base[pop + "s"]
        pos = int(np.sum(alt[pop] & ~base[pop]))
        neg = int(np.sum(~alt[pop] & base[pop]))
        n = a[field] - b[field]
        need(pos - neg == n, "paired decomposition")
        lo, hi = interval(sim)
        low, high = (
            interval(sim, 0.05 / 4)
            if a["target"] == 1
            and a["guard"] == "empirical"
            and a["method"] == "Constant"
            and a["score"] in ("IP", "Rcos")
            and ref == "ADC"
            and pop == "k"
            else (None, None)
        )
        out.update(
            {
                field + "_diff": n,
                field + "_pp": a[met] - b[met],
                field + "_lo95": lo,
                field + "_hi95": hi,
                field + "_lo9875": low,
                field + "_hi9875": high,
                field + "_gain": pos,
                field + "_loss": neg,
            }
        )
    out.update(
        rank_gain=b["rank_fail"] - a["rank_fail"],
        threshold_loss_change=a["threshold_fail"] - b["threshold_fail"],
    )
    need(
        out["tp_diff"] == out["rank_gain"] - out["threshold_loss_change"],
        "rank and threshold change",
    )
    return out


def triple(meta, o, a, v):
    need(
        o.dtype == a.dtype == v.dtype == np.bool_ and o.shape == a.shape == v.shape,
        "three hits",
    )
    bits = 4 * o.astype(np.int8) + 2 * a + v
    b = [int(x) for x in np.bincount(bits, minlength=8)]
    n = b[4] + b[5]
    net = b[5] + b[1] - b[2] - b[6]
    need(
        sum(b) == len(o)
        and net == int(v.sum()) - int(a.sum())
        and n == int((o & ~a).sum())
        and b[5] == int((o & ~a & v).sum())
        and b[1] == int((~o & ~a & v).sum()),
        "triple counts",
    )
    return dict(
        **meta,
        n_k=len(o),
        **{f"n_{i:03b}": count for i, count in enumerate(b)},
        actual_lost=n,
        regained=b[5],
        recovery_pct=100 * b[5] / n if n else None,
        new_both_missed=b[1],
        lost_shared=b[6],
        lost_adc_only=b[2],
        rejected_adc=b[2] + b[6],
        net=net,
    )


def primary(row, ref, diff, cfg):
    spec = cfg["primary"]
    need(
        spec["min_tp_gain_count"]
        == int(np.ceil(spec["min_tp_gain_pp"] * row["n_k"] / 100))
        and row["fp_budget"] == spec["fp_budget"],
        "primary denominator",
    )
    tests = dict(
        both_met=bool(row["met"] and ref["met"]),
        fp_no_higher=row["fp"] <= ref["fp"],
        min_gain=diff["tp_diff"] >= spec["min_tp_gain_count"],
        lower_positive=diff["tp_lo95"] > 0,
        nondegenerate=min(row["tp"], row["fp"], ref["tp"], ref["fp"]) > 0,
    )
    return dict(
        status="SIGNAL" if all(tests.values()) else "HOLD",
        checks=tests,
        failures=[k for k, v in tests.items() if not v],
        candidate=row,
        baseline=ref,
        contrast=diff,
        not_equal_fp=row["fp"] != ref["fp"],
        formal_guarantee=False,
    )


def analysis(mode, guests, shapes, frozen, pops, cfg, progress):
    need(mode in ("B", "A"), "protocol")
    fixed = mode == "B"
    result = {k: [] for k in ("conditions", "branches", "paired", "intersections")}
    u, k = pops
    main = None
    for f in MODS:
        neg = guests["validation_u"][f]
        pos = guests["validation_k"][f]
        for t in TARGETS:
            vals = {}
            for score in SCORES:
                key = tag(f, score, t)
                r = predict(neg[score], shapes[key])
                v = predict(pos[score], shapes[key])
                for m in METHODS:
                    vals[score, m] = r[m], v[m]
            shared = None
            if not fixed:
                need(frozen is None, "A should not load B offsets")
                shared, cuts = common_boundaries(
                    [rr for rr, _ in vals.values()], budget(u.n, t)
                )
                bounds = dict(zip(vals, cuts, strict=True))
            for guard in GUARDS if fixed else ("matched",):
                trace = {}
                for (score, m), (ru, rk) in vals.items():
                    meta = dict(family=f, score=score, target=t, method=m, guard=guard)
                    off = (
                        frozen[tag(f, score, t)][m][guard]["offset"]
                        if fixed
                        else bounds[score, m]
                    )
                    rec, br = condition(
                        meta, u, k, ru, rk, pos[score].rank, off, shared
                    )
                    result["conditions"].append(rec["row"])
                    result["branches"].extend(br)
                    trace[score, m] = rec
                for (score, m), rec in trace.items():
                    for name, key in (
                        ("Origin+Constant", ("Origin", "Constant")),
                        ("same_score_Constant", (score, "Constant")),
                        ("same_method_Origin", ("Origin", m)),
                        ("ADC", ("ADC", m)),
                    ):
                        contrast = difference(rec, trace[key], name)
                        result["paired"].append(contrast)
                        if fixed and (f, t, score, m, guard, name) == (
                            "Parent",
                            1,
                            "IP",
                            "Constant",
                            "empirical",
                            "ADC",
                        ):
                            need(main is None, "primary duplicated")
                            main = primary(rec["row"], trace[key]["row"], contrast, cfg)
                    if score in ("IP", "Rcos"):
                        meta = dict(
                            family=f, score=score, target=t, method=m, guard=guard
                        )
                        result["intersections"].append(
                            triple(
                                meta,
                                trace["Origin", m]["k"],
                                trace["ADC", m]["k"],
                                rec["k"],
                            )
                        )
            progress(mode, f, t, len(result["conditions"]))
    n = 256 if fixed else 128
    need(
        [len(x) for x in result.values()] == [n, 4 * n, 4 * n, n // 2]
        and (main is not None) == fixed,
        "evaluation coverage",
    )
    return result, main
