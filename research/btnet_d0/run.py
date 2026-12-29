"""D0-only entry point. Default invocation prints the plan, never starts data access."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from .contract import (
    CFG,
    ROOT,
    ID,
    RUN,
    SUP,
    NP,
    BASE,
    G2,
    Monitor,
    dump,
    table,
    now,
    sha,
    read,
    pin,
    entry,
    config,
    reference_sources,
    verify_inputs,
    load_authorized,
    need,
    Hold,
)
from .cells import unit, gallery, fixed_encoding, cell_stats, describe_gallery, oracle_cells
from .diagnose import Diagnostic, oracle_winners
from .statistics import bootstrap, summarize


def dependencies():
    import faiss, torch, psutil, threadpoolctl

    return {
        "python": sys.version,
        "executable": sys.executable,
        "versions": {
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "faiss": faiss.__version__,
            "psutil": psutil.__version__,
            "threadpoolctl": threadpoolctl.__version__,
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_initialized": torch.cuda.is_initialized(),
    }


def plan_files():
    selected = [
        CFG,
        ROOT / "tests/research/test_btnet_d0.py",
        ROOT / "architect/20261229.md",
        SUP / "00_start.json",
        SUP / "01_authority.json",
        SUP / "02_protocol.md",
        SUP / "03_tests.json",
    ]
    return (
        selected
        + sorted((ROOT / "research/btnet_d0").glob("*.py"))
        + [ROOT / "research/btnet_d0/HOW_TO_READ.md"]
    )


def freeze():
    cfg = config()
    need(not RUN.exists(), "new run location required")
    qa = read(SUP / "03_tests.json")
    need(qa["status"] == "PASS" and qa["passed"] >= 20 and qa["synthetic_only"], "preflight tests")
    for f in qa["tested"]:
        pin(Path(f["path"]), f)
    spec = reference_sources(cfg)
    env = dependencies()
    need(not env["cuda_initialized"] and env["cuda_visible_devices"] == "", "CPU only")
    doc = dict(
        at=now(),
        protocol="D0 only",
        run_id=ID,
        source_spec=spec,
        code_and_approval=[entry(f) for f in plan_files()],
        environment=env,
        config=cfg,
        decision="bonferroni loss upper < 0 AND tail lower > 0; HOLD on integrity issue",
        reviewed_data=False,
        allows_followup=False,
    )
    f = SUP / "04_freeze.json"
    dump(f, doc)
    dump(
        SUP / "04_pin.json",
        dict(at=now(), freeze=entry(f), status="SEALED_BEFORE_INPUT", eta_cpu_minutes=[10, 35]),
    )
    print("SEALED", sha(f), len(spec["sources"]), "allowlisted files")


def check_freeze(expected):
    f = SUP / "04_freeze.json"
    need(
        len(expected) == 64 and expected == read(SUP / "04_pin.json")["freeze"]["sha256"], "explicit freeze"
    )
    pin(f, expected)
    doc = read(f)
    need(doc["run_id"] == ID and doc["config"] == config(), "config drift")
    for record in doc["code_and_approval"]:
        pin(Path(record["path"]), record)
    need([entry(q) for q in plan_files()] == doc["code_and_approval"], "module inventory")
    need(doc["environment"] == dependencies(), "runtime drift")
    return doc


def guard_open(spec):
    """Application-layer access boundary. This is not an OS sandbox."""
    allowed = {Path(k) for k in spec["sources"]}
    allowed.update(Path(v["path"]) for v in spec["metadata"])
    allowed.update([NP / "COMPLETED", G2 / "COMPLETED"])
    seen = set()

    def gate(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.bind", "socket.getaddrinfo"):
            raise Hold("network operation")
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.drive.upper() != "F:":
            return
        if RUN in p.parents:
            return
        flags = args[2]
        need(
            p in allowed and not (flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT)),
            "outside development allowlist",
        )
        seen.add(p)

    sys.addaudithook(gate)
    return seen


def combined(checks):
    keys = checks[0]
    sums = {
        "pq_bit_matches",
        "candidate_pairs",
        "legacy_lex_rows",
        "legacy_lex_pairs",
        "tie_1_2",
        "tie_20_21",
        "tie_250_251",
    }
    return {
        k: (sum if k in sums else min if k == "min_scaled_mad" else max)(v[k] for v in checks) for k in keys
    }


def screen(cfg, monitor):
    import torch, faiss, threadpoolctl

    torch.set_num_threads(cfg["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    faiss.omp_set_num_threads(1)
    lim = cfg["limits"]
    stats = RUN / "summary"
    checks = RUN / "checks"
    p, pid, g, labels, order, fit, ft, centers, codes, audit = load_authorized()
    dump(checks / "01_inputs.json", dict(at=now(), **audit))
    monitor.mark("authorized_rows_checked", fit=audit["counts"]["inner"][1])
    with torch.no_grad():
        p = unit(p)
        q = unit(fit)
        gd, err = gallery(g, labels, order, 3000)
    del g, fit
    pc, dec, codec = fixed_encoding(p, gd, centers, codes, lim["nearest_sq_gap"])
    codec.update(
        gallery_abs_max=err,
        norm_error_max=max(np.max(np.abs(np.linalg.norm(a.astype(float), axis=1) - 1)) for a in (p, q, gd)),
    )
    need(codec["norm_error_max"] <= lim["unit_error"], "unit deviation")
    dump(checks / "02_codec.json", dict(at=now(), **codec))
    v, vb, sparse, empty, blocks = cell_stats(p, pid, pc, centers, lim["sparse_min_distinct_p"])
    validate = oracle_cells(p, pid, pc, centers, v, vb, sparse, lim["sparse_min_distinct_p"])
    report = describe_gallery(
        gd, centers, codes, dec, v, vb, sparse, empty, blocks, lim["max_gd_fallback_fraction"]
    )
    dump(checks / "03_cell_audit.json", dict(at=now(), **validate))
    dump(stats / "occupancy.json", report)
    table(stats / "blocks.csv", blocks)
    monitor.mark(
        "cells",
        p_cells=report["cells"],
        fallback=report["substitutions"],
        gd_positions=report["total_positions"],
        passed=report["passed"],
    )
    need(report["passed"], "sparse substitution share above 5 percent")
    del pc, p
    calc = Diagnostic(gd, dec, centers, codes, v, vb, lim)
    step = cfg["batch"]
    total = (len(q) + step - 1) // step
    prefix = cfg["prefix"]
    need(step == 256 and prefix == step * 2 and len(q) == 21533, "frozen batch")
    start = time.perf_counter()
    arrivals = []
    pieces = []
    timings = []
    counters = []
    with threadpoolctl.threadpool_limits(limits=cfg["blas_threads"], user_api="blas"):
        dump(
            checks / "04_runtime.json",
            dict(
                at=now(),
                environment=dependencies(),
                cpu_only=True,
                blas=[
                    {s: item.get(s) for s in ("internal_api", "num_threads", "version", "architecture")}
                    for item in threadpoolctl.threadpool_info()
                ],
                torch_threads=torch.get_num_threads(),
                torch_interop=torch.get_num_interop_threads(),
                faiss_threads=faiss.omp_get_max_threads(),
                batch=step,
            ),
        )
        for i, a in enumerate(range(0, len(q), step), 1):
            tic = time.perf_counter()
            end = min(a + step, len(q))
            sl = slice(a, end)
            compare = i in (1, 2, total - 1, total)
            part, check, t = calc.check_block(q[sl], ft["Origin"][sl], ft["PQ64"][sl], compare)
            counters.append(check)
            pieces.append(part)
            dt = time.perf_counter() - tic
            timings.append(dict(block=i, first_ordinal=a, stop_exclusive=end, seconds=dt, **t))
            monitor.check()
            arrivals.append(dt)
            if end == prefix or i % 16 == 0 or i == total:
                median = float(np.median(arrivals[1:]))
                eta = (total - i) * median
                log = monitor.mark(
                    "prefix_512" if end == prefix else "full_blocks",
                    completed_queries=end,
                    total_queries=len(q),
                    blocks=i,
                    total_blocks=total,
                    median_after_first_s=median,
                    queries_per_s=end / (time.perf_counter() - start),
                    remaining_blocks_s=round(eta, 3),
                    remaining_with_statistics_s=[round(eta + 10, 2), round(eta + 60, 2)],
                )
                dump(
                    checks / ("05_progress_%03d.json" % i),
                    dict(
                        **log,
                        first_block_s=arrivals[0],
                        aggregated_checks=combined(counters),
                        timing_latest=timings[-1],
                        no_row_checkpoint=True,
                    ),
                )
    all_checks = combined(counters)
    need(
        all_checks["pq_bit_matches"] == len(q) and all_checks["candidate_pairs"] == len(q) * 3000,
        "coverage",
    )
    table(stats / "timing.csv", timings)
    data = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    need(all(len(a) == len(q) for a in data.values()), "rows count")
    sel = np.unique(np.r_[0, 255, 256, 511, 512, np.linspace(0, len(q) - 1, 64, dtype=int)])
    cross = oracle_winners(q, gd, dec, centers, codes, v, vb, data, sel)
    dump(
        checks / "06_numeric.json",
        dict(
            at=now(),
            **all_checks,
            secondary_oracle=cross,
            compute_s=float(sum(arrivals)),
            component_s={k: sum(row[k] for row in timings) for k in t},
        ),
    )
    monitor.mark("numeric_parity", queries=len(q), oracle_queries=len(sel))
    groups, distributions, secondary = summarize(data, ft["identity"], ft["branch"])
    table(stats / "descriptive.csv", groups)
    table(stats / "quantiles.csv", distributions)
    table(stats / "candidate_views.csv", secondary)
    bstart = time.perf_counter()
    screen = bootstrap(
        ft["identity"],
        data["delta"],
        data["u"],
        data["positive"],
        reps=cfg["bootstrap"]["B"],
        seed=cfg["bootstrap"]["seed"],
        monitor=monitor,
    )
    screen["elapsed_s"] = time.perf_counter() - bstart
    need(screen["valid"] == 2000 and screen["ids"] == 496, "bootstrap completeness")
    dump(stats / "screen.json", screen)
    monitor.mark("paired_bootstrap", valid=screen["valid"], technical_screen=screen["status"])
    return screen


def execute(expected):
    seal = check_freeze(expected)
    need(not RUN.exists() and BASE.resolve() == BASE and RUN.parent == BASE, "output collision")
    RUN.mkdir(exist_ok=False)
    phase = "startup"
    try:
        cfg = config()
        (RUN / "checks").mkdir()
        (RUN / "summary").mkdir()
        monitor = Monitor(RUN, cfg)
        monitor.mark(phase, freeze=expected)
        dump(
            RUN / "start.json",
            dict(kst=now(), run_id=ID, freeze=expected, scope=seal["protocol"], pid=os.getpid()),
        )
        phase = "integrity"
        spec = seal["source_spec"]
        seen = guard_open(spec)
        need(reference_sources(cfg) == spec, "metadata lineage drift")
        verify_inputs(spec)
        monitor.mark("lineage_pins", allowed=len(spec["sources"]))
        phase = "D0"
        results = screen(cfg, monitor)
        phase = "finish"
        used = {Path(q) for q in spec["sources"]}.intersection(seen)
        need(len(used) == len(spec["sources"]), "input coverage")
        need(not dependencies()["cuda_initialized"], "CUDA initialized")
        dump(
            RUN / "checks/07_access.json",
            dict(
                at=now(),
                python_audit_hook=True,
                os_sandbox_claim=False,
                all_input_payloads_opened=len(used),
                previous_data_read_only=True,
                raw_kept=False,
                shared_arrays_restricted=True,
                no_gamma_or_reordering=True,
                cuda_initialized=False,
            ),
        )
        event = monitor.mark("computed", status=results["status"])
        dump(
            RUN / "COMPUTED.json",
            dict(
                **event,
                freeze_sha256=expected,
                keep_raw_results=False,
                records=[entry(x) for x in sorted(RUN.rglob("*")) if x.is_file()],
                pending="aggregate audit and completion",
            ),
        )
        print("D0_COMPUTED", results["status"], flush=True)
    except BaseException as exc:
        reason = str(exc) if isinstance(exc, Hold) else type(exc).__name__
        frames = [
            {"module": Path(v.filename).name, "function": v.name, "line": v.lineno}
            for v in traceback.extract_tb(exc.__traceback__)
        ]
        dump(
            RUN / "HOLD.json",
            dict(
                at=now(),
                phase=phase,
                reason=reason,
                frames=frames,
                no_evidence_excluded=True,
                no_next_step=True,
                checkpoint="existing aggregate receipts only",
            ),
        )
        print("D0_HOLD", phase, reason, flush=True)
        raise


def main():
    p = argparse.ArgumentParser()
    a = p.add_mutually_exclusive_group()
    a.add_argument("--freeze", action="store_true")
    a.add_argument("--execute-d0", metavar="FREEZE_SHA256")
    args = p.parse_args()
    if args.freeze:
        freeze()
    elif args.execute_d0:
        execute(args.execute_d0)
    else:
        print("PLAN ONLY", ID, "No payload opened. Read HOW_TO_READ.md.")


if __name__ == "__main__":
    main()
