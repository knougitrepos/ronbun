"""Only allowlisted summaries of the two official evaluations, never query arrays."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from research.btnet_d0.contract import (
    ROOT,
    BASE,
    read,
    dump,
    need,
    entry,
    pin,
    now,
    table,
)

CFG = ROOT / "configs/experiments/btnet_diagnosis15_v1.json"
C = read(CFG)
S = ROOT / C["support"]
R = Path(C["run"])
SUMMARY = R / "summary"
DEV = BASE / C["pins"]["dev"][0]
P = ("Origin", "PQ64")
F = ("Parent", "FT")
M = C["frozen"]
G = ("empirical", "cluster95", "matched")
HIST = {
    "last": (
        "summary/A_conditions.csv",
        "summary/B_conditions.csv",
        "rules/fit.json",
        "rules/frozen.json",
    ),
    "official": (
        "summary/all_conditions.csv",
        "summary/branches.csv",
        "summary/B_thresholds.csv",
    ),
    "legacy": ("summary/protocol_a_full_320.csv", "summary/protocol_b_full_320.csv"),
    "dev": (
        "summary/A_conditions.csv",
        "summary/B_conditions.csv",
        "rules/selected.json",
        "rules/frozen.json",
        "checks/selection.json",
        "checks/freeze.json",
    ),
}
OLD_NAMES = {"Resolution+Norm": "C", "Resolution+Norm+FIQA": "D"}


def digest_obj(o):
    return hashlib.sha256(
        json.dumps(o, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def grid(scope, fam, role, p):
    return f"private/{scope}_{fam}_{role}_{p}.npz"


def allowed():
    return {
        grid(scope, fam, role, name)
        for scope, role, _, _ in C["roles"].values()
        for fam in F
        for name in (*P, "features")
    }


def lock():
    """Restrict local data reads to pinned logical names. No network or external writes."""
    paths = set()
    for name, items in HIST.items():
        d = BASE / C["pins"][name][0]
        paths.update(d / i for i in (*items, "COMPLETED", "run_manifest.json"))
    paths.update(DEV / i for i in allowed())

    def gate(ev, args):
        if ev in ("socket.connect", "socket.getaddrinfo", "socket.bind"):
            raise PermissionError("local only")
        if ev != "open" or not isinstance(args[0], str):
            return
        p = Path(args[0]).absolute()
        if p.drive.lower() == "f:" and not (p in paths or p.is_relative_to(R)):
            raise PermissionError("not an allowlisted F input")
        if p in paths and any(x in str(args[1]) for x in ("a", "w", "x", "+")):
            raise PermissionError("immutable inputs")

    sys.addaudithook(gate)


def rows(f):
    with Path(f).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def read_fixed():
    v = {}
    pins = []
    for name, (rid, h) in C["pins"].items():
        d = BASE / rid
        pins.append(pin(d / "run_manifest.json", h))
        m = read(d / "run_manifest.json")
        need(
            m["status"] == "completed" and (d / "COMPLETED").read_text().strip() == h,
            rid,
        )
        for rel in HIST[name]:
            path = d / rel
            e = (
                m["outputs"]["summary_files"][path.name]
                if name == "legacy"
                else m["files"][rel]
            )
            pins.append(pin(path, e))
            v[name, path.stem] = rows(path) if path.suffix == ".csv" else read(path)
    return v, pins


def canonical(x, source, proto):
    fam = x["family"]
    pf = x.get("profile", x.get("score", "")).replace("ADC", "PQ64")
    t = int(x.get("target", x.get("target_pct", x.get("target_fpir_pct", 0))))
    gd = x.get("guard", "matched" if proto == "A" else "empirical")
    m = OLD_NAMES.get(x["method"], x["method"])
    fp = int(x.get("fp", x.get("matched_fp")))
    tp = int(x["tp"])
    u, k, rf, tf = [int(x[n]) for n in ("n_u", "n_k", "rank_fail", "threshold_fail")]
    need(
        (u, k) == ((12221, 20563) if source in ("dev", "last") else (121736, 60423)),
        "cohort",
    )
    need(
        t in (1, 5, 10, 20)
        and (gd == "matched") == (proto == "A")
        and 0 <= fp <= u
        and min(rf, tf, tp) >= 0
        and tp + rf + tf == k,
        "metric counts",
    )
    need(proto != "A" or fp <= u * t // 100, "matched")
    for a, r in [
        (100 * fp / u, x.get("fpir_pct", x.get("realized_fpir_pct"))),
        (100 * tp / k, x.get("tpir_pct", x.get("tpir20_pct"))),
    ]:
        need(abs(a - float(r)) <= 0.000051, "stored rates")
    key = (fam, pf, t, gd, m)
    return key, dict(
        source=source,
        fit_ids=744 if source == "legacy" else 496,
        protocol=proto,
        family=fam,
        profile=pf,
        target=t,
        guard=gd,
        method=m,
        n_u=u,
        n_k=k,
        fp=fp,
        tp=tp,
        fpir_pct=100 * fp / u,
        tpir20_pct=100 * tp / k,
        met_B=(100 * fp <= u * t if proto == "B" else None),
        rank_fail=rf,
        threshold_fail=tf,
    )


def gate():
    need(
        not C["KEEP_RAW_RESULTS"] and C["supplement"] == ["Resolution", "Norm"], "scope"
    )
    lock()
    vals, pins = read_fixed()
    led = ROOT / C["ledger"][0]
    pins.append(pin(led, C["ledger"][1]))
    ledger = read(led)
    need(
        ledger["status"] == "PASS"
        and ledger["stored_fit_val_id_overlap"] == 0
        and ledger["rights"]["local_only"],
        "roles",
    )
    a, b = vals["dev", "selection"]["result"], vals["dev", "freeze"]["result"]
    need(
        a["training_ids"]["fit"] == 496
        and (b["n"], b["ids"]) == (10929, 320)
        and not any(q[i] for q in (a, b) for i in ("heldout_used", "official_used"))
        and not a["safety_used"],
        "train split",
    )
    man = read(DEV / "run_manifest.json")
    for i in ("allocation.py", "guard.py", "contract.py"):
        pins.append(pin(ROOT / "research/btnet_np" / i, man["code"][i]))
    for i in (
        "btnet_campaign/nested_calibration_v2.py",
        "btnet_campaign/run_nested_d_experiment.py",
        "btnet_transfer14b/statistics.py",
        "btnet_transfer7/lineage.py",
        "btnet_transfer7/methods.py",
        "btnet_d0/contract.py",
    ):
        pins.append(entry(ROOT / "research" / i))
    by = {n: {} for n in HIST}
    offsets = {}
    for name in HIST:
        for proto in ("B", "A"):
            fn = {
                "legacy": f"protocol_{proto.lower()}_full_320",
                "official": "all_conditions",
            }.get(name, proto + "_conditions")
            for x in vals[name, fn]:
                if name == "official" and x["protocol"] != proto:
                    continue
                key, row = canonical(x, name, proto)
                need(key not in by[name], "duplicate condition")
                by[name][key] = row
                if "offset" in x:
                    offsets[name, key] = float(x["offset"])
    sizes = {k: len(v) for k, v in by.items()}
    need(sizes == dict(legacy=640, dev=1792, official=776, last=384), str(sizes))
    compared = 0
    for key, r in by["last"].items():
        if key[1] in P:
            need(
                dict(r, source="dev") == by["dev"][key]
                and offsets["last", key] == offsets["dev", key],
                "14B counts or offsets",
            )
            compared += 1
    v = vals["dev", "selected"]
    z = vals["dev", "frozen"]
    shared = 0
    for key, w in vals["last", "fit"].items():
        if key.split("_")[1] not in ("Origin", "ADC"):
            continue
        nk = key.replace("ADC", "PQ64")
        ref = v[nk]
        need(
            all(t == ref["shape"][k] for k, t in w["shape"].items())
            and w["equal"] == ref["plan"]["Global-safe"]["equal"],
            "14B shape",
        )
        for m, gd in vals["last", "frozen"]["offsets"][key].items():
            need(all(gd[i] == z[nk][m][i] for i in G[:2]), "14B safety")
        shared += 1
    seven = 0
    for x in vals["official", "B_thresholds"]:
        if x["method"] not in M or x["guard"] not in G[:2]:
            continue
        k = "_".join(x[t] for t in ("family", "profile", "target_pct"))
        w = z[k][x["method"]][x["guard"]]
        need(
            w["offset"].hex() == x["hex"] and w["fp"] == int(x["safety_fp"]),
            "official aggregate offset",
        )
        seven += 1
    need((compared, shared, seven) == (192, 16, 320), "alignment")
    keep = []
    for name in ("dev", "official", "legacy"):
        for (fam, pf, t, gd, m), row in by[name].items():
            if pf in P and m in M + C["supplement"] and gd in G:
                keep.append(row)
    need(len(keep) == 672, "history coverage")
    S.mkdir(exist_ok=True, parents=True)
    SUMMARY.mkdir(parents=True, exist_ok=False)
    table(SUMMARY / "prior.csv", keep)
    dump(
        S / "01_sources.json",
        dict(
            status="PASS",
            at=now(),
            sizes=sizes,
            counts_14b=compared,
            shape_blocks=shared,
            stage7_offset_checks=seven,
            official="aggregate only",
            rights=ledger["rights"],
            fit_ids=[496, 744],
            inputs=pins,
            config=entry(CFG),
            historical_rows=len(keep),
            planned_dev_files=len(allowed()),
            eta_minutes=14,
        ),
    )


if __name__ == "__main__":
    gate()
