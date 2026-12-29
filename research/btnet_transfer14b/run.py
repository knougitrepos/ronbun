"""One-way 14-B execution, staged role access, write-once receipts, no raw persistence."""

import argparse
from pathlib import Path
import os
import sys
import time
import traceback

import faiss
import torch
from threadpoolctl import threadpool_limits

from research.btnet_d0.contract import (
    need,
    Monitor,
    read,
    dump,
    table,
    entry,
    pin,
    now,
    NP,
)
from .contract import (
    RUN,
    SUP,
    SEAL,
    A,
    Gate,
    COUNTS,
    MODS,
    PHASES,
    PROFILE,
    verify,
    rows,
)
from .ledger import select, describe
from .retrieval import engine, collect
from . import rules
from .statistics import Population, analysis

CK = RUN / "checks"
SM = RUN / "summary"
RULE = RUN / "rules"


def check_ranks(positive):
    old = rows(A / "summary/ranks.csv")
    visits = set()
    for r in old:
        (p,) = [n for n, v in PROFILE.items() if v == r["method"]]
        k = int(r["k"])
        f = r["family"]
        rank = positive[f][p].rank
        need(
            int(r["n"]) == len(rank) == 20563
            and int((rank <= k).sum()) == int(r["hit"])
            and k in (1, 5, 10, 20),
            "14-A accuracy parity",
        )
        visits.add((f, p, k))
    need(len(visits) == len(old) == 32, "14-A coverage")
    return dict(status="PASS", rank_rows=len(visits), mismatches=0)


def execute(cfg, spec, mon):
    gate = Gate(spec)
    gate.enter("ledger")
    meta = select()
    report = read(SUP / "02_ledger.json")
    need(
        {k: describe(v) for k, v in meta.items()} == report["selected"],
        "metadata changed",
    )
    dump(
        CK / "01_inputs.json",
        dict(
            at=now(),
            metadata=entry(SUP / "02_ledger.json"),
            thread_limit_blas=1,
            interop=torch.get_num_interop_threads(),
            cpu=torch.get_num_threads(),
            faiss=faiss.omp_get_max_threads(),
            seal=entry(SEAL),
            auth=spec["rights"],
            KEEP_RAW_RESULTS=False,
        ),
    )
    gate.enter("gallery")
    engines = {}
    for fam in MODS:
        eng, codec = engine(fam, meta["gallery"])
        engines[fam] = eng
        dump(CK / f"02_{fam}_gd.json", codec)
    total = 2 * sum(q[1] for q in COUNTS.values())
    done = 0
    mon.mark(
        "inputs_and_gallery",
        matched_gd_code_bytes=384000,
        total=total,
        remaining_estimate_s=450,
    )

    def retrieve(stage):
        nonlocal done
        gate.enter(stage)
        results = {}
        fiqa = None
        for family in MODS:

            def progress(j, n, elapsed):
                eta = (n - j) * elapsed / j
                remaining = total - (done + j)
                estimate = remaining * elapsed / j + 12
                if stage != "validation_k":
                    estimate += 65
                mon.mark(
                    "CPU",
                    stage=stage,
                    family=family,
                    rows=j,
                    of=n,
                    done=done + j,
                    total=total,
                    qps=round(j / elapsed, 1),
                    phase_eta_s=round(eta, 1),
                    estimated_remaining_s=round(estimate, 1),
                )

            pack, info = collect(
                stage, family, meta[stage], spec, engines[family], progress
            )
            if fiqa is None:
                fiqa = info["fiqa_hash"]
            need(fiqa == info["fiqa_hash"], "FIQA differs across models")
            results[family] = pack
            done += info["n"]
            dump(CK / f"03_{stage}_{family}.json", dict(at=now(), **info))
        gate.close()
        return results

    inner = retrieve("inner")
    fit = rules.fit_all(inner)
    del inner
    fitfile = RULE / "fit.json"
    dump(fitfile, fit)
    pinfit = entry(fitfile)
    gate.enter("fit_check")
    model = read(fitfile)
    checked = rules.shape_check(model)
    dump(
        CK / "04_fit.json",
        dict(
            at=now(),
            fit=pinfit,
            fit_blocks=len(model),
            shapes=128,
            comparison=checked,
            safety_opened=False,
            validation=False,
        ),
    )
    mon.mark(
        "fit_sealed",
        done=done,
        total=total,
        legacy_blocks=checked["blocks"],
        max_abs=checked["max_abs"],
    )
    safety = retrieve("safety")
    offsets, safety_table = rules.calibration(safety, model, cfg)
    del safety
    table(SM / "safety.csv", safety_table)
    lock = RULE / "frozen.json"
    dump(
        lock,
        dict(
            at=now(),
            fit=pinfit,
            offsets=offsets,
            prohibit_refit=True,
            validation_opened=False,
            operational_guards=["empirical", "cluster95"],
            iid95_role="internal cap only",
        ),
    )
    sealed = entry(lock)
    gate.enter("freeze_check")
    check = rules.safety_check(offsets)
    dump(
        CK / "05_frozen.json",
        dict(
            at=now(),
            rule=sealed,
            comparison=check,
            active=256,
            validation_opened=False,
            fit=pinfit,
            safety=entry(SM / "safety.csv"),
        ),
    )
    mon.mark(
        "rules_sealed",
        done=done,
        total=total,
        guards=256,
        sha256=sealed["sha256"],
        legacy_error=check["max_abs"],
    )
    del fit, offsets, model
    pin(fitfile, pinfit)
    pin(lock, sealed)
    frozen = read(lock)
    model = read(fitfile)
    need(frozen["fit"] == pinfit, "rule linkage")
    val = {}
    for stage in ("validation_u", "validation_k"):
        val[stage] = retrieve(stage)
    need(done == total, "complete retrieval")
    engines.clear()
    gate.enter("parity")
    parity = check_ranks(val["validation_k"])
    dump(CK / "06_rank_parity.json", dict(at=now(), **parity))
    pin(lock, sealed)
    pin(fitfile, pinfit)
    pops = tuple(
        Population(
            meta[st]["identity"],
            meta[st]["branch"],
            cfg["seed"][seed],
            cfg["replicates"],
        )
        for st, seed in (("validation_u", "u"), ("validation_k", "k"))
    )
    dump(
        CK / "06_bootstrap.json",
        dict(at=now(), unknown=pops[0].describe(), known=pops[1].describe()),
    )

    def tick(phase, family, t, n):
        mon.mark(
            "evaluation",
            protocol=phase,
            family=family,
            target=t,
            conditions=n,
            total=256 if phase == "B" else 128,
        )

    def publish(mode, offsets):
        tables, primary = analysis(mode, val, model, offsets, pops, cfg, tick)
        control = rules.reference_counts(
            tables["conditions"], rows(NP / f"summary/{mode}_conditions.csv"), mode
        )
        saved = []
        for name, values in tables.items():
            out = SM / f"{mode}_{name}.csv"
            table(out, values)
            saved.append(entry(out))
        if primary is not None:
            dump(SM / "primary.json", primary)
            saved.append(entry(SM / "primary.json"))
        path = CK / ("07_B_sealed.json" if mode == "B" else "08_A_diagnostic.json")
        dump(
            path,
            dict(
                at=now(),
                mode=mode,
                legacy=control,
                counts={k: len(v) for k, v in tables.items()},
                frozen=sealed,
                results=saved,
                diagnostic=(mode == "A"),
            ),
        )
        mon.mark(
            "protocol_sealed",
            protocol=mode,
            conditions=len(tables["conditions"]),
            sha256=entry(path)["sha256"],
        )
        return entry(path)

    b_receipt = publish("B", frozen["offsets"])
    pin(Path(b_receipt["path"]), b_receipt)
    for v in read(Path(b_receipt["path"]))["results"]:
        pin(Path(v["path"]), v)
    gate.enter("diagnostic")
    a_receipt = publish("A", None)
    gate.close()
    need(gate.step == len(PHASES) - 1 and not torch.cuda.is_initialized(), "end access")
    pin(lock, sealed)
    pin(fitfile, pinfit)
    final = mon.mark(
        "computed", done=total, total=total, B=256, A=128, remaining_estimate_s=0
    )
    dump(
        CK / "09_computed.json",
        dict(
            status="COMPUTED",
            at=now(),
            final=final,
            phase_order=PHASES,
            B=b_receipt,
            A=a_receipt,
            regular=sealed,
            KEEP_RAW_RESULTS=False,
            face_access=False,
            official=False,
            local_only=True,
            process_time_s=time.process_time(),
            stage_next=False,
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seal", required=True)
    args = p.parse_args()
    try:
        cfg, spec = verify(args.seal)
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        faiss.omp_set_num_threads(1)
        need(
            torch.get_num_threads() == 4 and not torch.cuda.is_initialized(), "CPU mode"
        )
        RUN.mkdir(exist_ok=False)
        for path in (SM, CK, RULE):
            path.mkdir()
        mon = Monitor(RUN, cfg)
        mon.mark("start", seal=args.seal, pid_run=os.getpid(), estimated_s=450)
        with torch.no_grad(), threadpool_limits(limits=1, user_api="blas"):
            execute(cfg, spec, mon)
    except Exception as ex:
        tb = [
            dict(file=Path(fr.filename).name, function=fr.name, line=fr.lineno)
            for fr in traceback.extract_tb(ex.__traceback__)
        ]
        safe = (
            str(ex)[:140]
            if type(ex).__name__in("Hold", "RuntimeError", "AssertionError")
            else type(ex).__name__
        )
        dump(
            SUP / f"HOLD_{time.time_ns()}.json",
            dict(
                at=now(),
                stage="14-B",
                status="HOLD",
                type=type(ex).__name__,
                message=safe,
                stack=tb,
                seal=args.seal,
                proceed=False,
            ),
        )
        print("HOLD", type(ex).__name__, safe, tb[-3:], file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
