"""Aggregate only. Cluster resampling conditions on the same fixed gallery and thresholds are absent."""

from itertools import product
import numpy as np
from research.btnet_d0.contract import need, digest
from .scores import METHODS, KS


def breakdown(bits):
    b = np.asarray(bits)
    need(
        b.shape == (8,) and np.all(b >= 0) and b.dtype.kind in "ui", "8 disjoint cells"
    )
    miss = int(b[4]) + int(b[5])
    recovered = int(b[5])
    new = int(b[1])
    lost = int(b[2]) + int(b[6])
    return dict(
        original_hit_adc_miss=miss,
        regained=recovered,
        recovery_pct=None if miss == 0 else 100 * recovered / miss,
        new_from_both_miss=new,
        lost_adc_hits=lost,
        lost_from_both_hit=int(b[6]),
        lost_from_adc_only=int(b[2]),
        gains=recovered + new,
        net=recovered + new - lost,
    )


def ci(a, alpha=0.05):
    lo, hi = np.quantile(a, [alpha / 2, 1 - alpha / 2], method="linear")
    return float(lo), float(hi)


def weights(labels, rep, seed):
    ids, idx, n = np.unique(labels, return_inverse=True, return_counts=True)
    size = len(ids)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(size, size=(rep, size), dtype=np.int64)
    w = np.stack([np.bincount(ix, minlength=size) for ix in draws])
    den = w @ n
    need(
        np.all(w.sum(1) == size)
        and np.all(den > 0)
        and np.array_equal(n[draws].sum(1), den),
        "resampled denominators",
    )
    return idx, n, draws, w, den


def percent(x, n):
    return 100.0 * x / n


def aggregate(ranks, labels, cfg):
    models = cfg["models"]
    n = len(labels)
    rep = cfg["bootstrap"]["draws"]
    seed = cfg["bootstrap"]["seed"]
    idx, counts, draws, w, den = weights(labels, rep, seed)
    need(
        len(counts) == cfg["cohort"]["identities"] and n == cfg["cohort"]["rows"],
        "boot cohort",
    )
    nt = 0

    def boot(x):
        nonlocal nt
        y = np.bincount(idx[x], minlength=len(counts))
        num = w @ y
        need(
            int(y.sum()) == int(x.sum())
            and np.array_equal(num[:32], y[draws[:32]].sum(1)),
            "independent bootstrap numerator",
        )
        nt += 1
        return num

    rates = []
    triples = []
    changes = []
    for fam in models:
        data = ranks[fam]
        need(
            set(data) == set(METHODS)
            and all(
                r.shape == (n,)
                and r.dtype.kind in "iu"
                and r.min() > 0
                and r.max() <= cfg["cohort"]["gd"]
                for r in data.values()
            ),
            "rank roster",
        )
        for k in KS:
            hit = {m: data[m] <= k for m in METHODS}
            h = {m: int(v.sum()) for m, v in hit.items()}
            b = {m: boot(v) for m, v in hit.items()}
            o = hit["S_orig"]
            a = hit["S_l2adc"]
            for m in METHODS:
                meta = dict(family=fam, k=k, method=m)
                d = h[m] - h["S_l2adc"]
                od = h[m] - h["S_orig"]
                gap = percent(b[m] - b["S_l2adc"], den)
                ci1 = ci(percent(b[m], den))
                ci2 = ci(gap)
                ci3 = ci(percent(b[m] - b["S_orig"], den))
                ci4 = (
                    ci(gap, 0.05 / 4) if k == 20 and m in METHODS[2:] else (None, None)
                )
                rates.append(
                    dict(
                        **meta,
                        n=n,
                        ids=len(counts),
                        hit=h[m],
                        miss=n - h[m],
                        rank_pct=percent(h[m], n),
                        lo95_pct=ci1[0],
                        hi95_pct=ci1[1],
                        vs_origin_n=od,
                        vs_origin_pp=percent(od, n),
                        vs_origin_lo95=ci3[0],
                        vs_origin_hi95=ci3[1],
                        vs_adc_n=d,
                        vs_adc_pp=percent(d, n),
                        vs_adc_lo95=ci2[0],
                        vs_adc_hi95=ci2[1],
                        vs_adc_lo9875=ci4[0],
                        vs_adc_hi9875=ci4[1],
                    )
                )
                if m not in METHODS[2:]:
                    continue
                v = hit[m]
                code = 4 * o.astype(np.int8) + 2 * a + v
                bits = np.bincount(code, minlength=8)
                for j, (orig, adc, alt) in enumerate(product((0, 1), repeat=3)):
                    mask = (o == orig) & (a == adc) & (v == alt)
                    need(bits[j] == mask.sum(), "cell allocation")
                    triples.append(
                        dict(
                            **meta,
                            orig_hit=orig,
                            adc_hit=adc,
                            alt_hit=alt,
                            cell=f"{j:03b}",
                            count=int(bits[j]),
                            n=n,
                            pct=percent(int(bits[j]), n),
                        )
                    )
                split = breakdown(bits)
                need(
                    bits.sum() == n
                    and d == split["net"]
                    and (o & ~a).sum() == split["original_hit_adc_miss"]
                    and (v & ~a).sum() == split["gains"]
                    and (a & ~v).sum() == split["lost_adc_hits"],
                    "addition identity",
                )
                re = boot(o & ~a & v)
                base = boot(o & ~a)
                valid = base > 0
                rec = (
                    ci(percent(re[valid], base[valid])) if valid.all() else (None, None)
                )
                need(
                    np.array_equal(
                        re + boot(~o & ~a & v) - boot(a & ~v), b[m] - b["S_l2adc"]
                    ),
                    "paired recovery decomposition",
                )
                changes.append(
                    dict(
                        **meta,
                        n=n,
                        **split,
                        change_pp=percent(d, n),
                        lo95_pp=ci2[0],
                        hi95_pp=ci2[1],
                        recovery_lo95_pct=rec[0],
                        recovery_hi95_pct=rec[1],
                        resamples_with_no_losses=int((~valid).sum()),
                    )
                )
    need(
        len(triples) == len(changes) * 8 and len(rates) == len(models) * 16, "coverage"
    )
    p = cfg["primary"]
    (r,) = [
        v
        for v in rates
        if (v["family"], v["method"], v["k"]) == (p["family"], p["method"], p["k"])
    ]
    verdict = decide(r, p)
    checks = dict(
        samples=rep,
        seed=seed,
        ordered_ids=len(counts),
        images=n,
        draw_sha256=digest(draws),
        min_draw_images=int(den.min()),
        max_draw_images=int(den.max()),
        min_per_id=int(counts.min()),
        max_per_id=int(counts.max()),
        median_per_id=float(np.median(counts)),
        independent_numerators=32 * nt,
        paired_all_models=True,
        percentile_method="linear",
        image_weighted=True,
        gallery_fixed=True,
        conditional_recovery_ci_if_any_empty="NA",
    )
    return rates, triples, changes, checks, verdict


def decide(r, p):
    count = int(np.ceil(r["n"] * p["minimum_pp"] / 100))
    need(count == p["minimum_net_count"], "minimum count")
    practical = r["vs_adc_n"] >= count
    positive = r["vs_adc_lo95"] > p["ci_lower_must_exceed"]
    return dict(
        primary=r,
        minimum_count=count,
        minimum_pp=p["minimum_pp"],
        observed_gate=practical,
        ci_gate=positive,
        lower_bound_above_minimum=r["vs_adc_lo95"] > p["minimum_pp"],
        review14b="CONDITIONAL_GO" if practical and positive else "HOLD",
        winner_selected=False,
        stage14b_started=False,
        cn_qac="HOLD",
    )


def cost_rows(timing, inputs):
    costs = []
    space = []
    for meta in inputs:
        fam = meta["family"]
        orig = meta["origin_payload_bytes"]
        code = meta["code_bytes"]
        book = meta["codebook_bytes"]
        need((orig, code, book) == (6144000, 192000, 524288), "bytes")
        for m in METHODS:
            bench = [r for r in timing if r["family"] == fam and r["method"] == m]
            need(
                len(bench) == 12
                and sorted(t["order"] for t in bench) == sorted([1, 2, 3, 4] * 3),
                "benchmark balance",
            )
            row = dict(
                family=fam, method=m, rounds=len(bench), batch=256, threads=1, warmup=3
            )
            for key in ("wall_ms", "cpu_ms"):
                z = np.array([r[key] for r in bench])
                need(np.isfinite(z).all() and z.sum() > 0 and z.min() >= 0, "clock")
                row.update(
                    {
                        f"{key}_{label}": float(v)
                        for label, v in zip(
                            ("q25", "median", "q75"),
                            np.quantile(z, [0.25, 0.5, 0.75]),
                            strict=True,
                        )
                    }
                )
                row[key + "_mean_per_query"] = float(z.sum() / (len(z) * 256))
            costs.append(row)
            for cache, size in (
                [
                    ("derive", 0),
                    ("fp16_hypothetical", 2),
                    ("fp32_hypothetical", 4),
                    ("fp64_runtime", 8),
                ]
                if m == "S_rcos"
                else [("none", 0)]
            ):
                pay = orig if m == "S_orig" else code
                shared = 0 if m == "S_orig" else book
                extra = size * 3000
                total = pay + shared + extra
                space.append(
                    dict(
                        family=fam,
                        method=m,
                        norm_policy=cache,
                        n_templates=3000,
                        raw_or_code_bytes=pay,
                        bytes_per_template=pay // 3000,
                        book_bytes=shared,
                        norm_bytes=extra,
                        total_with_cache_bytes=total,
                        ratio_vs_f32=orig / total,
                        existing_npy_bytes=None
                        if m == "S_orig"
                        else meta["code_file_bytes"] + meta["codebook_file_bytes"],
                        measured_accuracy_cache="no"
                        if "hypothetical" in cache
                        else ("on_load_fp64" if m == "S_rcos" else "none"),
                    )
                )
    return costs, space
