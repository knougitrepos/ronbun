"""Independent arithmetic audit of aggregate records only. No decisions are recomputed."""

from math import isclose
from research.btnet_d0.contract import (
    read,
    need,
    now,
    entry,
    pin,
    dump,
    table,
    BASE,
    ROOT,
)
from .sources import C, S, SUMMARY as O, rows, M


def close(a, b):
    need(isclose(float(a), float(b), abs_tol=1e-9), f"value mismatch {a} vs {b}")


def key(x):
    return x["family"], x.get("score", x.get("profile")), x["guard"], x["method"]


def run():
    for dep in read(S / "03_preseal.json")["code"]:
        pin(ROOT / dep["path"], dep)
    need(read(S / "04_frozen.json")["only_inner_safety"], "premature data access")
    need(
        read(S / "04_frozen.json")["at"]
        < read(S / "05_B.json")["at"]
        < read(S / "06_A.json")["at"],
        "B first",
    )
    prior = rows(O / "prior.csv")
    prev = {(x["source"], *key(x)): x for x in prior if x["target"] == "1"}
    seven = [x for x in prior if x["source"] == "official" and x["protocol"] == "B"]
    rr = BASE / C["pins"]["last"][0]
    files = read(rr / "run_manifest.json")["files"]
    sources = []
    diagnostics = []
    totals = []
    old = 0
    ci = 0
    checks = {}
    for pr, n in (("B", 56), ("A", 28)):

        def get(k):
            return rows(O / f"{pr}_{k}.csv")

        rc = read(S / ("05_B.json" if pr == "B" else "06_A.json"))
        for r in rc["files"].values():
            pin(ROOT / r["path"], r)
        y = {key(x): x for x in get("conditions")}
        b = {(*key(x), x["branch"]): x for x in get("branches")}
        need(len(y) == n and len(b) == 4 * n, "grid")
        for kk, x in y.items():
            for c in ("n_u", "n_k", "fp", "tp", "rank_fail", "threshold_fail"):
                close(sum(int(b[*kk, i][c]) for i in ("7", "14", "28", "112")), x[c])
            need(
                int(x["tp"]) + int(x["threshold_fail"]) + int(x["rank_fail"]) == 20563,
                "partition",
            )
            need((int(x["fp"]) <= 122) == (x["met"] == "True"), "integer budget")
            if pr == "A":
                need(x["fp"] == "122", "same-FP")
            if x["method"] in M:
                base = prev["dev", *kk]
                for c in ("fp", "tp", "rank_fail", "threshold_fail"):
                    close(x[c], base[c])
            totals.append(
                {
                    k: x[k]
                    for k in (
                        "protocol",
                        "family",
                        "score",
                        "guard",
                        "method",
                        "fp",
                        "fpir_pct",
                        "tp",
                        "tpir20_pct",
                        "rank_fail",
                        "threshold_fail",
                    )
                }
            )
        for sub in ("conditions", "branches"):
            rel = f"summary/{pr}_{sub}.csv"
            sources.append(pin(rr / rel, files[rel]))
            for x in rows(rr / rel):
                if x["score"] not in ("Origin", "ADC") or x["target"] != "1":
                    continue
                q = (
                    x["family"],
                    x["score"].replace("ADC", "PQ64"),
                    x["guard"],
                    x["method"],
                )
                new = b[*q, x["branch"]] if sub == "branches" else y[q]
                for c in ("n_u", "n_k", "fp", "tp", "rank_fail", "threshold_fail"):
                    close(x[c], new[c])
                for c in ("fpir_lo95", "fpir_hi95", "tpir_lo95", "tpir_hi95"):
                    if x[c]:
                        close(x[c], new[c])
                        ci += 1
                    else:
                        need(not new[c], "empty CI")
                old += 1
        for r in get("thresholds"):
            v = y[key(r)] if r["branch"] == "all" else b[*key(r), r["branch"]]
            u = r["role"] == "U"
            close(r["accepted"], v["fp" if u else "tp"])
            close(r["eligible"], v["n_u"] if u else int(v["n_k"]) - int(v["rank_fail"]))
        for r in get("pairs"):
            f, p, g, m = key(r)
            a = r["reference"]

            def count(p, m):
                v = (
                    y[f, p, g, m]
                    if r["branch"] == "all"
                    else b[f, p, g, m, r["branch"]]
                )
                return int(v[r["event"]])

            d = count(p, m) - (
                count("Origin", "Constant") if a == "Origin_Constant" else count(p, a)
            )
            close(d, r["delta"])
            close(d, int(r["gains"]) - int(r["losses"]))
        for r in get("recovery"):
            f, g, m, h = (r[k] for k in ("family", "guard", "method", "branch"))
            vals = [int(r[f"n_{i:03b}"]) for i in range(8)]
            close(sum(vals), r["n_k"])
            for p, alt, mask in (
                ("Origin", "Constant", 4),
                ("PQ64", "Constant", 2),
                ("PQ64", m, 1),
            ):
                close(
                    sum(v for i, v in enumerate(vals) if i & mask),
                    (y[f, p, g, alt] if h == "all" else b[f, p, g, alt, h])["tp"],
                )
            close(vals[5] + vals[1] - vals[2] - vals[6], r["net"])
            close(vals[5] + vals[4], r["actual_lost"])
        for r in get("interaction"):
            f, m, g, ev = [r[i] for i in ("family", "method", "guard", "event")]

            def gain(p):
                return int(y[f, p, g, m][ev]) - int(y[f, p, g, "Constant"][ev])

            close(gain("PQ64") - gain("Origin"), r["interaction_count"])
        for r in get("standardized"):
            close(
                float(r["test_pp"]) - float(r["dev_pp"]),
                sum(float(r[k]) for k in ("mix_pp", "within_pp", "unsupported_pp")),
            )
            if r["branch"] != "all":
                continue
            f, p, g, m = key(r)
            t = r["event"]
            for source, col in (("dev", "dev_pp"), ("official", "test_pp")):

                def rate(m):
                    w = prev[source, f, p, g, m]
                    return 100 * int(w[t]) / int(w["n_u" if t == "fp" else "n_k"])

                close(
                    r[col],
                    rate(m)
                    - (rate("Constant") if r["contrast"] == "vs_Constant" else 0),
                )
            if r["contrast"] == "absolute" and p == "PQ64" and t == "fp":
                diagnostics.append(r)
        checks[pr] = {name: len(get(name)) for name in rc["files"]}
    need(old == 240 and ci == 768, "prior CIs")
    for row in rows(O / "distributions.csv"):
        if int(row["n"]):
            qs = [float(row[k]) for k in ("p05", "p50", "p90", "p95", "p99", "p999")]
            need(qs == sorted(qs), "quantiles")
    need(len(totals) == 84 and len(diagnostics) == 30, "overview")
    table(O / "overview.csv", totals)
    table(O / "transfer_overview.csv", diagnostics)
    dump(
        S / "07_audit.json",
        dict(
            status="PASS",
            at=now(),
            stage14B_rows=old,
            nonempty_ci_endpoints=ci,
            stage14B_inputs=sources,
            checks=checks,
            stage7_subset={
                f: [
                    sum(r["met_B"] == "True" for r in seven if r["family"] == f),
                    sum(r["family"] == f for r in seven),
                ]
                for f in ("FT", "Parent")
            },
            raw_access=False,
            source_decisions_recomputed=False,
            aggregates=[entry(p) for p in sorted(O.glob("*.csv"))],
            eta_minutes=4,
        ),
    )


if __name__ == "__main__":
    run()
