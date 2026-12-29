"""Validate saved aggregates independently of query data. No payload reader is called here."""

from pathlib import Path
from itertools import combinations
import csv, math, json
from research.btnet_d0 import contract as old
from research.btnet_d0.contract import need, pin, read, sha, dump, entry, now
from .contract import ID, RUN, SEAL, SUP, config, plan_files

KEYS = "EAHIC"
GROUPS = ("all", "le14", "15_28", "ge29")
SIZES = (21533, 4326, 9419, 7788)
K = (1, 5, 10, 20, 100, 250)
ROWS = dict(
    errors=140,
    all_pairs=40,
    overlap=240,
    ranks=80,
    precision=4,
    decomposition=20,
    switch=4,
    norm_selection=80,
    norm_fixed=20,
    paired=4,
    timing=85,
)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    need(rows and all(None not in r and None not in r.values() for r in rows), "csv width")
    return rows


def close(a, b):
    need(math.isclose(float(a), float(b), abs_tol=2e-12, rel_tol=2e-12), "aggregate consistency")


def lookup(rows, *keys):
    indexed = {tuple(r[k] for k in keys): r for r in rows}
    need(len(indexed) == len(rows), "duplicate aggregate")
    return indexed


def check_tables(data, norm):
    need({k: len(v) for k, v in data.items()} == ROWS, "matrix dimensions")
    for name, rows in data.items():
        for row in rows:
            need(
                not any(
                    k in row
                    for k in ("identity", "query", "source_id", "winner_id", "file", "path", "embedding")
                ),
                "private column",
            )
            for k, v in row.items():
                if k in (
                    "method",
                    "quantity",
                    "group",
                    "winner",
                    "ranked_in",
                    "selection",
                    "left",
                    "right",
                    "view",
                    "metric",
                    "reference",
                    "direction",
                    "available",
                ):
                    continue
                if v == "" and name in ("norm_fixed", "switch"):
                    continue
                need(math.isfinite(float(v)), "nonfinite summary")
            if name != "norm_fixed" and "group" in row:
                need(
                    int(row["n"]) == SIZES[GROUPS.index(row["group"])]
                    and 2 <= int(row["ids"]) <= 496
                    and (row["group"] != "all" or int(row["ids"]) == 496),
                    "group sizes",
                )
            if "positive" in row and row.get("available") != "False":
                need(
                    sum(int(row[k]) for k in ("positive", "negative", "zero")) == int(row["n"])
                    and abs(float(row["mean"])) <= float(row["mae"]) + 2e-12 <= float(row["rmse"]) + 4e-12,
                    "signs and norms",
                )
    e = lookup(data["errors"], "group", "method", "quantity")
    o = lookup(data["overlap"], "group", "left", "right", "k")
    p = lookup(data["ranks"], "group", "winner", "ranked_in")
    n = lookup(data["norm_selection"], "group", "method", "band")
    b = lookup(data["all_pairs"], "group", "method", "view")
    d = lookup(data["decomposition"], "group", "selection")
    w = lookup(data["switch"], "group")
    for g, size in zip(GROUPS, SIZES, strict=True):

        def val(m, q, field="mean"):
            return float(e[g, m, q][field])

        close(val("E", "own", "mae"), 0)
        close(val("E", "regret"), 0)
        for m in KEYS:
            close(val(m, "max_gap"), val(m, "own") - val(m, "regret"))
            close(val(m, "max_gap"), val(m, "peak") - val("E", "peak"))
            if m in ("A", "E"):
                for measure in ("mean", "mae", "rmse", "positive", "negative"):
                    close(val(m, "own", measure), val(m, "fixed_" + m, measure))
            need(int(e[g, m, "regret"]["negative"]) == 0, "negative regret")
            dd = d[g, m]
            close(dd["mean_D"], float(dd["mean_N"]) - float(dd["mean_R"]))
            close(dd["D2"], sum(float(dd[x]) for x in ("N2", "R2", "minus_2NR")))
            nn = [n[g, m, str(i)] for i in range(1, 5)]
            need(
                [int(x["gallery"]) for x in nn] == norm["counts"]
                and sum(int(x["winners"]) for x in nn) == size,
                "winner norms",
            )
            for view, width in (("all_pairs", 3000), ("A21_250", 230)):
                rr = b[g, m, view]
                need(
                    int(rr["pairs"]) == size * width and 0 <= int(rr["positive_pairs"]) <= size * width,
                    "pair counts",
                )
            if g == "all":
                for q in ["peak", "fixed_E", "fixed_A", "own", "max_gap", "regret", "code_norm"]:
                    for moment, exp in [("mean", 1), ("mae", 1), ("rmse", 2)]:
                        close(
                            val(m, q, moment) ** exp,
                            sum(float(e[t, m, q][moment]) ** exp * u for t, u in zip(GROUPS[1:], SIZES[1:]))
                            / size,
                        )
        for l, r in combinations(KEYS, 2):
            for kk in K:
                v = o[g, l, r, str(kk)]
                num = int(v["total_common"])
                need(
                    0 <= num <= size * kk == int(v["possible"])
                    and 0 <= int(v["equal_set"]) + int(v["disjoint"]) <= size,
                    "fraction bounds",
                )
                close(v["fraction"], num / (size * kk))
                close(v["mean_common"], num / size)
                if kk == 1:
                    need(
                        int(v["equal_set"]) == num == int(p[g, l, r]["top1"]) == int(p[g, r, l]["top1"]),
                        "paired top1",
                    )
                if g == "all":
                    for label in (
                        "total_common",
                        "equal_set",
                        "disjoint",
                        "left_boundary_ties",
                        "right_boundary_ties",
                    ):
                        need(
                            int(v[label]) == sum(int(o[sub, l, r, str(kk)][label]) for sub in GROUPS[1:]),
                            "overlap segment addition",
                        )
        sw = w[g,]
        need(
            int(sw["changed"]) + int(sw["unchanged"]) == size
            and int(sw["unchanged"]) == int(p[g, "I", "H"]["top1"])
            and sum(int(sw[k]) for k in ("changed_to_E", "changed_from_E", "neither")) == int(sw["changed"])
            and int(sw["changed_to_E"]) - int(sw["changed_from_E"])
            == int(p[g, "I", "E"]["top1"]) - int(p[g, "H", "E"]["top1"]),
            "winner switch accounting",
        )
        if sw["mean_H_loss"] != "":
            close(sw["mean_H_loss"], float(sw["mean_half_sqnorm_cost"]) - float(sw["mean_ip_gain"]))
    for m in KEYS:
        fixed = [z for z in data["norm_fixed"] if z["method"] == m]
        need(
            sum(int(z["n"]) for z in fixed) == 21533
            and all(int(z["n"]) == int(n["all", "A", z["group"][1:]]["winners"]) for z in fixed),
            "fixed quartiles",
        )
        if all(z["available"] == "True" for z in fixed):
            close(sum(int(z["n"]) * float(z["mae"]) for z in fixed) / 21533, e["all", m, "fixed_A"]["mae"])
    contrasts = lookup(data["paired"], "method", "metric")
    for m in "IC":
        for metric in ("fixed_A_abs", "top20_fraction"):
            rec = contrasts[m, metric]

            def score(key):
                return float(
                    e["all", key, "fixed_A"]["mae"]
                    if metric == "fixed_A_abs"
                    else o["all", "E", key, "20"]["fraction"]
                )

            close(rec["delta"], score(m) - score("H"))
            lo, cl, ch, hi = [float(rec[k]) for k in ("lo98_75", "lo95", "hi95", "hi98_75")]
            need(
                lo <= cl <= ch <= hi and int(rec["ids"]) == 496 and int(rec["n"]) == 21533, "paired interval"
            )
            orientation = 1 if lo > 0 else -1 if hi < 0 else 0
            expected = -1 if metric == "fixed_A_abs" else 1
            need(
                rec["direction"]
                == (
                    "unresolved" if not orientation else "expected" if orientation == expected else "opposite"
                ),
                "direction",
            )
    need(
        [int(r["block"]) for r in data["timing"]] == list(range(1, 86))
        and [int(r["rows"]) for r in data["timing"]] == [256] * 84 + [29]
        and sum(int(r["pairs"]) for r in data["timing"]) == 64599000,
        "timings",
    )
    return d, o, b


def audit():
    need(
        not (RUN / "HOLD.json").exists()
        and not (RUN / "COMPLETED").exists()
        and not (RUN / "run_manifest.json").exists(),
        "not an unsealed computation",
    )
    receipt = read(RUN / "COMPUTED.json")
    cfg = config()
    pin(SEAL, receipt["freeze_sha256"])
    seal = read(SEAL)
    need(
        [entry(p) for p in plan_files()] == seal["plan"]
        and cfg == seal["config"]
        and receipt["keep_raw_results"] is False,
        "compiled plan",
    )
    need(
        sha(SEAL) == read(SUP / "04_pin.json")["freeze"]["sha256"]
        and read(RUN / "start.json")["freeze"] == sha(SEAL),
        "plan lock",
    )
    for rec in receipt["records"]:
        f = Path(rec["path"])
        need(RUN in f.resolve().parents and f.suffix in (".json", ".jsonl", ".csv"), "unexpected receipt")
        pin(f, rec)
    actual = {p for p in RUN.rglob("*") if p.is_file()}
    need(actual == {Path(v["path"]) for v in receipt["records"]} | {RUN / "COMPUTED.json"}, "foreign output")
    src = read(SUP / "01_prior.json")
    for rec in src["anchors"]:
        pin(Path(rec["path"]), rec)
    prior = records(old.RUN / "summary/descriptive.csv")[0]
    views = lookup(records(old.RUN / "summary/candidate_views.csv"), "scope", "metric")
    data = {k: records(RUN / "summary" / (k + ".csv")) for k in ROWS}
    norm = read(RUN / "summary/norms.json")
    need(sum(norm["counts"]) == norm["n"] == 3000 and norm["minimum"] > 1e-12, "gallery norms")
    d, o, b = check_tables(data, norm)
    current = d["all", "A"]
    for oldkey, newkey in [
        ("mean_raw_over", "mean_D"),
        ("mean_adjusted_over", "mean_minus_R"),
        ("raw_over_abs_mean", "mae_D"),
        ("adjusted_over_abs_mean", "mae_minus_R"),
        ("mean_r2", "R2"),
    ]:
        close(prior[oldkey], current[newkey])
    close(float(prior["mean_bias"]), -float(current["mean_N"]))
    need(
        int(current["D_positive"]) == int(prior["raw_over_positive_n"]) == 21243
        and int(current["minus_R_positive"]) == int(prior["adjusted_over_positive_n"]) == 193,
        "D0 direction counts",
    )
    for s, t in (("all", "all_pairs"), ("rank21_250", "A21_250")):
        need(
            abs(float(views[s, "over"]["mean_of_query_means"]) / 2 - float(b["all", "H", t]["mean"]))
            <= 2.5e-6,
            "D0 pair moment",
        )
    check = RUN / "checks"
    ref = seal["baseline"]
    for name in ("01_inputs", "02_codec"):
        j = read(check / (name + ".json"))
        need(all(j[k] == v for k, v in ref[name].items() if k != "at"), "D0 inputs or codec")
    for k in (1, 20, 250):
        need(
            int(o["all", "E", "A", str(k)]["right_boundary_ties"]) == ref["06_numeric"][f"tie_{k}_{k + 1}"],
            "D0 tie parity",
        )
    boot = read(check / "06_bootstrap.json")
    need(
        boot["reps"] == 2000
        and boot["independent_repeats"] == 32
        and boot["draw_digest"] == ref["screen"]["draw_digest"]
        and boot["direct_max_abs"] <= 2e-12,
        "paired resampling",
    )
    pr = [json.loads(v) for v in (RUN / "progress.jsonl").read_text().splitlines()]
    need(
        [v["completed"] for v in pr if v["phase"] == "blocks"]
        == [512, 4096, 8192, 12288, 16384, 20480, 21533]
        and pr[-1]["phase"] == "computed",
        "progress coverage",
    )
    ac = read(check / "07_access.json")
    need(
        ac["payload_paths"] == 17 and ac["no_test"] and not ac["raw_retained"] and not ac["cuda_initialized"],
        "scope",
    )
    num = read(check / "05_numeric.json")
    need(
        num["pairs"] == 64599000
        and num["direct_set_checks"] == 720
        and num["adc_bit_matches"] == num["affine_rows"] == 21533
        and num["legacy_rows"] == 125,
        "numerical coverage",
    )
    for key, tol in dict(
        direct_abs=2e-12,
        adc32_abs=1e-5,
        ip_from_adc_abs=5e-6,
        origin32_abs=2e-6,
        unit_approx_abs=2.5e-6,
        algebra_abs=2e-12,
    ).items():
        need(0 <= num[key] <= tol, "precision guard")
    result = dict(
        at=now(),
        status="PASS",
        aggregate_only=True,
        checks=[
            "pins",
            "coverage",
            "access",
            "denominators",
            "signs",
            "weighted decomposition",
            "top-k",
            "rank accounting",
            "norm selection",
            "paired estimands",
            "CI direction",
            "D0 reference",
            "timing",
        ],
        queries=21533,
        identity_clusters=496,
        pairs=64599000,
        conditions=4,
        rows=ROWS,
        approval_next=False,
        operating_metrics=False,
    )
    dump(check / "08_audit.json", result)
    manifest = dict(
        schema="norm13.v1",
        status="completed",
        run_id=ID,
        created=now(),
        started=read(RUN / "start.json")["kst"],
        freeze=entry(SEAL),
        model="BTNet FT",
        profile="PQ64",
        scope=cfg["scope"],
        counts=cfg["counts"],
        KEEP_RAW_RESULTS=False,
        audit=result,
        applicable_to_official_test=False,
        downstream_authorized=False,
        files={f.relative_to(RUN).as_posix(): entry(f) for f in sorted(RUN.rglob("*")) if f.is_file()},
    )
    path = RUN / "run_manifest.json"
    dump(path, manifest)
    for key, v in read(path)["files"].items():
        pin(RUN / key, v)
    with (RUN / "COMPLETED").open("x", encoding="ascii") as stream:
        stream.write(sha(path) + "\n")
    print("AGGREGATE_AUDIT_PASS", len(manifest["files"]), sha(path))


if __name__ == "__main__":
    audit()
