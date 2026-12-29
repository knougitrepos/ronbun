"""Run exactly one diagnostic over development non-mates and mates, on CPU."""

from __future__ import annotations
from types import FunctionType
import time
import numpy as np
from threadpoolctl import threadpool_limits
from research.btnet_d0.contract import (
    need,
    digest,
    read,
    now,
    entry,
    pin,
    dump,
    table,
    ROOT,
)
from research.btnet_np import allocation as a, guard
from research.btnet_transfer14b.statistics import Population, condition, interval
from .sources import (
    C,
    S,
    SUMMARY,
    DEV,
    P,
    F,
    M,
    G,
    CFG,
    grid,
    allowed,
    digest_obj,
    rows,
    lock,
    BASE,
)
from .metrics import pair, recovery, risks, score_rows, decomposition

ALL = M + C["supplement"]


def fit_extra(q, name):
    """Call the pinned solver with only a local copy of its existing term-name dispatch."""
    need(
        name in ("Resolution", "Norm") and name in a.nested.METHOD_SPECS_V2,
        "supplement",
    )
    f = a.fit_shape
    fit = FunctionType(f.__code__, dict(f.__globals__, SPECS={name: name}), f.__name__)
    return fit(q, 1, name)


def margin(q, b, m):
    if m == "Equal-U":
        return a.residual(q, b["shape"]["Global-safe"]) - np.take(
            b["plan"]["Global-safe"]["equal"], q.group
        )
    return a.residual(q, b["shape"][m])


class Panels:
    def __init__(self):
        self.files = read(DEV / "run_manifest.json")["files"]
        self.seen = {}
        self.data = {}
        self.branch = {}
        self.meta = read(ROOT / C["ledger"][0])["selected"]
        self.ids = {}
        self.pos = {}

    def verify(self, rel):
        need(rel in allowed(), "unapproved cohort")
        p = DEV / rel
        if rel not in self.seen:
            self.seen[rel] = pin(p, self.files[rel])
        return p

    def read_roles(self, roles):
        for label in roles:
            scope, role, nid, n = C["roles"][label]
            for fam in F:
                x = a.load(self.verify(grid(scope, fam, role, "features")))
                need(
                    all(
                        digest(x[k]) == h
                        for k, h in self.meta[label]["digests"].items()
                    ),
                    label + " role digest",
                )
                need(
                    len(x["identity"]) == n
                    and np.unique(x["identity"]).size == nid
                    and len(np.unique(x["source"])) == n,
                    "role cardinalities",
                )
                need(
                    np.array_equal(
                        x["group"],
                        np.select([x["branch"] <= 14, x["branch"] == 28], [0, 1], 2),
                    ),
                    "strata",
                )
                self.branch[label] = x["branch"]
                self.ids[label] = set(x["identity"])
                self.pos[label] = set(x["source"])
                for pf in P:
                    self.verify(grid(scope, fam, role, pf))
                    q = a.queries(DEV, scope, fam, pf, role)
                    need(
                        all(np.isfinite(y).all() for y in q.feats.values())
                        and (q.feats["raw_norm"] > 0).all(),
                        "features",
                    )
                    self.data[label, fam, pf] = q
            for k in self.ids:
                if k != label:
                    need(
                        (
                            C["roles"][k][1] != role
                            or self.ids[k].isdisjoint(self.ids[label])
                        )
                        and self.pos[k].isdisjoint(self.pos[label]),
                        "role overlap",
                    )

    def pop(self, label, seed):
        q = self.data[label, F[0], P[0]]
        return Population(
            q.identity, self.branch[label], C["seed"][seed], C["replicates"]
        )


def freeze(data, distributions):
    shapes = read(DEV / "rules/selected.json")
    offsets = read(DEV / "rules/frozen.json")
    syn = data.data["safety", F[0], P[0]]
    boot = guard.draws(syn.identity, C["replicates"], C["seed"]["safety"])
    cap = guard.iid_cap(len(syn.identity), 1)
    extra = {}
    stats = []
    for fam in F:
        for pf in P:
            k = f"{fam}_{pf}_1"
            u = data.data["inner", fam, pf]
            s = data.data["safety", fam, pf]
            for label, q in (("inner", u), ("safety", s)):
                distributions.extend(
                    score_rows(
                        dict(family=fam, profile=pf), q, data.branch[label], label
                    )
                )
            for m in C["supplement"]:
                z = fit_extra(u, m)
                shapes[k]["shape"][m] = z
                r = margin(s, shapes[k], m)
                v = guard.offsets(r, 1, *boot, cap)
                offsets[k][m] = v
                extra[k + "_" + m] = digest_obj([z, v])
            for m in ALL:
                r = margin(s, shapes[k], m)
                for gd in G[:2]:
                    z = offsets[k][m][gd]
                    need(
                        int((r >= z["offset"]).sum()) == z["fp"] <= z["limit"] <= 109,
                        "safety parity",
                    )
                    stats.append(
                        dict(
                            family=fam,
                            profile=pf,
                            method=m,
                            guard=gd,
                            source="dev_only_extra"
                            if m in C["supplement"]
                            else "sealed",
                            **z,
                        )
                    )
    need(len(extra) == 8 and len(stats) == 56, "freeze")
    table(SUMMARY / "safety.csv", stats)
    dump(
        S / "04_frozen.json",
        dict(
            at=now(),
            status="PASS",
            extra_sha256=extra,
            extra_fit_rows=21533,
            safety_rows=10929,
            only_inner_safety=len(data.seen) == 12,
            dev_inputs=list(data.seen.values()),
            rules_before_validation=digest_obj([shapes, offsets]),
            safety=entry(SUMMARY / "safety.csv"),
            eta_minutes=6,
        ),
    )
    return shapes, offsets


def past():
    d = {}
    for pr in "AB":
        for x in rows(DEV / f"summary/{pr}_conditions.csv"):
            if (
                x["target"] == "1"
                and x["profile"] in P
                and x["method"] in M
                and x["guard"] in G
            ):
                d[x["family"], x["profile"], x["method"], x["guard"]] = x
    need(len(d) == 60, "dev comparison")
    return d


def historical_branches():
    d = {}
    f = BASE / C["pins"]["official"][0] / "summary/branches.csv"
    for x in rows(f):
        if (
            x["target_pct"] == "1"
            and x["profile"] in P
            and x["method"] in M
            and x["guard"] in G
        ):
            d.setdefault((x["family"], x["profile"], x["method"], x["guard"]), {})[
                int(x["branch"])
            ] = x
    need(len(d) == 60 and all(len(r) == 4 for r in d.values()), "branch coverage")
    return d


def process(proto, data, u, k, raw, offsets, dev, official):
    main = []
    br = []
    tails = []
    pairs = []
    tri = []
    std = []
    contr = []
    aligned = 0
    for fam in F:
        if proto == "A":
            # A always uses U alone after B. No application of these cutoffs elsewhere.
            keys = [(pf, m) for pf in P for m in ALL]
            common, h = a.common_boundaries(
                [raw[fam, pf, m][0] for pf, m in keys], u.n // 100
            )
            cuts = dict(zip(keys, h, strict=True))
            need(common == 122, "new tie at previous common count")
        for gd in G[:2] if proto == "B" else G[2:]:
            ev = {}
            bb = {}
            header = dict(protocol=proto, family=fam, guard=gd, target=1)
            for pf in P:
                z = offsets[f"{fam}_{pf}_1"]
                non = data.data["validation_u", fam, pf]
                pos = data.data["validation_k", fam, pf]
                for m in ALL:
                    meta = dict(**header, score=pf, method=m)
                    ru, rk = raw[fam, pf, m]
                    off = z[m][gd]["offset"] if proto == "B" else cuts[pf, m]
                    tr, branch = condition(
                        meta,
                        u,
                        k,
                        ru,
                        rk,
                        pos.rank,
                        off,
                        None if proto == "B" else common,
                    )
                    x = tr["row"]
                    ev[pf, m] = tr
                    bb[pf, m] = {v["branch"]: v for v in branch}
                    if m in M:
                        ref = dev[fam, pf, m, gd]
                        need(
                            all(
                                x[c] == int(ref[c])
                                for c in (
                                    "n_u",
                                    "n_k",
                                    "fp",
                                    "tp",
                                    "rank_fail",
                                    "threshold_fail",
                                )
                            )
                            and off == float(ref["offset"]),
                            "prior parity " + str(meta),
                        )
                        aligned += 1
                    main.append(x)
                    br.extend(branch)
                    for pop, q, r, event, label in (
                        (u, non, ru, "u", "U"),
                        (k, pos, rk, "k", "K"),
                    ):
                        tails.extend(risks(meta, pop, q, r, off, tr[event], label))
                for alt, base in C["comparisons"]:
                    hd = dict(**header, profile=pf, method=alt, reference=base)
                    for pop, code, kind in ((u, "u", "fp"), (k, "k", "tp")):
                        pairs.extend(
                            pair(hd, pop, ev[pf, base][code], ev[pf, alt][code], kind)
                        )
                for m in M:
                    for kind in ("fp", "tp"):
                        for mode in ("absolute", "vs_Constant"):
                            if m == "Constant" and mode != "absolute":
                                continue
                            ref = mode != "absolute"
                            vv = decomposition(
                                bb[pf, m],
                                official[fam, pf, m, gd],
                                kind,
                                bb[pf, "Constant"] if ref else None,
                                official[fam, pf, "Constant", gd] if ref else None,
                            )
                            std.extend(
                                dict(
                                    **header,
                                    profile=pf,
                                    method=m,
                                    event=kind,
                                    contrast=mode,
                                    **x,
                                )
                                for x in vv
                            )
            for m in ALL:
                tri.extend(
                    recovery(
                        dict(**header, method=m),
                        k,
                        ev["Origin", "Constant"]["k"],
                        ev["PQ64", "Constant"]["k"],
                        ev["PQ64", m]["k"],
                    )
                )
                for pop, code, kind in ((u, "u", "fp"), (k, "k", "tp")):
                    before = ev["Origin", "Constant"][code]
                    pairs.extend(
                        pair(
                            dict(
                                **header,
                                profile="PQ64",
                                method=m,
                                reference="Origin_Constant",
                            ),
                            pop,
                            before,
                            ev["PQ64", m][code],
                            kind,
                        )
                    )
                    if m == "Constant":
                        continue

                    def delta(pf):
                        v = ev[pf, m][code].astype(int) - ev[pf, "Constant"][
                            code
                        ].astype(int)
                        w = ev[pf, m][code + "s"] - ev[pf, "Constant"][code + "s"]
                        return v.sum(), w

                    x, xx = delta("PQ64")
                    y, yy = delta("Origin")
                    lower, h = interval(xx - yy)
                    contr.append(
                        dict(
                            **header,
                            method=m,
                            event=kind,
                            pq_delta=x,
                            origin_delta=y,
                            interaction_count=x - y,
                            pp=100 * (x - y) / pop.n,
                            lo95=lower,
                            hi95=h,
                        )
                    )
    saved = {}
    for n, rs in zip(
        (
            "conditions",
            "branches",
            "thresholds",
            "pairs",
            "recovery",
            "standardized",
            "interaction",
        ),
        (main, br, tails, pairs, tri, std, contr),
        strict=True,
    ):
        p = SUMMARY / f"{proto}_{n}.csv"
        table(p, rs)
        saved[n] = dict(n=len(rs), **entry(p))
    need(aligned == (40 if proto == "B" else 20), "missing prior matches")
    dump(
        S / ("05_B.json" if proto == "B" else "06_A.json"),
        dict(status="PASS", at=now(), aligned=aligned, files=saved, eta_minutes=5),
    )


def run():
    t = time.perf_counter()
    start = now()
    lock()
    pre = read(S / "01_sources.json")
    for w in pre["inputs"] + [pre["config"]] + read(S / "03_preseal.json")["code"]:
        pin(ROOT / w["path"], w)
    need(
        CFG.is_file()
        and not C["KEEP_RAW_RESULTS"]
        and not (S / "04_frozen.json").exists(),
        "once",
    )
    # Local ID integers restart by role. Only fit-in/fit-val share a code space.
    ledger = read(ROOT / C["ledger"][0])
    need(
        all(
            ledger["identity_intersections"][key] == 0
            for key in ("Kd_fit", "Kd_safety", "fit_safety")
        ),
        "cross-role IDs",
    )
    data = Panels()
    data.read_roles(["inner", "safety"])
    distributions = []
    shapes, offsets = freeze(data, distributions)
    print("Frozen 8/8 supplementary controls, checked 56/56 safety counts", flush=True)
    data.read_roles(["validation_u", "validation_k"])
    u = data.pop("validation_u", "u")
    k = data.pop("validation_k", "k")
    need(len(data.seen) == 24, "private input count")
    raw = {}
    for fam in F:
        for pf in P:
            q = [data.data[x, fam, pf] for x in ("validation_u", "validation_k")]
            for pop, v, label in zip((u, k), q, ("U", "K"), strict=True):
                distributions.extend(
                    score_rows(dict(family=fam, profile=pf), v, pop.branch, label)
                )
            for m in ALL:
                raw[fam, pf, m] = tuple(
                    margin(z, shapes[f"{fam}_{pf}_1"], m) for z in q
                )
    table(SUMMARY / "distributions.csv", distributions)
    dev, official = past(), historical_branches()
    for proto in ("B", "A"):
        process(proto, data, u, k, raw, offsets, dev, official)
        print(proto, "sealed", now(), flush=True)
    dump(
        S / "06_done.json",
        dict(
            status="PASS",
            start=start,
            end=now(),
            wall_s=time.perf_counter() - t,
            private_inputs=list(data.seen.values()),
            population_U=u.describe(),
            population_K=k.describe(),
            aggregate_only=True,
            official_private=False,
            official_evaluation=False,
            conditions=84,
            n_matched_old=60,
            not_independent=True,
            eta_minutes=5,
        ),
    )


if __name__ == "__main__":
    try:
        with threadpool_limits(1):
            run()
    except Exception as exc:
        if not (S / "06_failure.json").exists():
            dump(S / "06_failure.json", dict(at=now(), state="HOLD", error=repr(exc)))
        raise
