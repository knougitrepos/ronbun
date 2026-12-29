"""Plan by default. A signed-off plan digest is necessary to launch a single CPU run."""

import argparse
import os
import time
import traceback
from pathlib import Path
import numpy as np
from research.btnet_d0 import contract as old
from research.btnet_d0.contract import Monitor, need, Hold, now, dump, table, entry, BASE
from research.btnet_d0.cells import unit, gallery, fixed_encoding
from .contract import RUN, ID, config, freeze, verify, guard, roles, environment
from .scores import measured_block
from .summary import join, paired, summarize


def combine(checks):
    need(len(checks) > 0 and all(v.keys() == checks[0].keys() for v in checks), "numeric block fields")
    return {k: (max if k.endswith("_abs") else sum)(v[k] for v in checks) for k in checks[0]}


def inputs(frozen, monitor):
    import torch, faiss

    cfg = frozen["config"]
    old.verify_inputs(frozen["spec"])
    torch.set_num_threads(cfg["torch_threads"])
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    faiss.omp_set_num_threads(1)
    p, pid, raw, labels, order, fit, ft, centers, codes, audit = old.load_authorized()
    roles(audit, ft, frozen["baseline"]["01_inputs"], cfg)
    dump(RUN / "checks/01_inputs.json", dict(at=now(), **audit))
    monitor.mark("roles", completed=3, total=3, queries_left=len(fit), eta_s=[60, 360])
    p = unit(p)
    q = unit(fit)
    gd, err = gallery(raw, labels, order, 3000)
    del raw, fit, pid
    pc, dec, codec = fixed_encoding(p, gd, centers, codes, cfg["limits"]["nearest_sq_gap"])
    codec.update(
        gallery_abs_max=err,
        norm_error_max=max(np.max(np.abs(np.linalg.norm(a.astype(float), axis=1) - 1)) for a in (p, q, gd)),
    )
    need(
        codec == {k: v for k, v in frozen["baseline"]["02_codec"].items() if k != "at"}
        and codec["norm_error_max"] <= 1e-6,
        "frozen codec and unitization",
    )
    del pc, p
    dump(RUN / "checks/02_codec.json", dict(at=now(), **codec))
    monitor.mark(
        "codec", completed=codec["matched_byte_positions"], total=192000, queries_left=len(q), eta_s=[60, 360]
    )
    return q, gd, dec, centers, codes, ft


def compute(frozen, monitor):
    import threadpoolctl, torch, faiss

    cfg = frozen["config"]
    q, gd, dec, centers, codes, ft = inputs(frozen, monitor)
    step = cfg["batch"]
    total = len(q)
    blocks = (total + step - 1) // step
    need(total == 21533 and blocks == 85 and len(gd) == 3000, "all rows")
    timings, checks, pieces = [], [], []
    with threadpoolctl.threadpool_limits(limits=cfg["blas_threads"], user_api="blas"):
        pools = [
            {k: p.get(k) for k in ("internal_api", "num_threads", "version", "architecture")}
            for p in threadpoolctl.threadpool_info()
        ]
        dump(
            RUN / "checks/03_runtime.json",
            dict(
                at=now(),
                environment=environment(),
                blas=pools,
                torch_threads=torch.get_num_threads(),
                torch_interop=torch.get_num_interop_threads(),
                faiss_threads=faiss.omp_get_max_threads(),
                batch=step,
                cpu_only=True,
            ),
        )
        for block, begin in enumerate(range(0, total, step), 1):
            tic = time.perf_counter()
            stop = min(begin + step, total)
            sl = slice(begin, stop)
            values, ch = measured_block(
                q[sl],
                gd,
                dec,
                centers,
                codes,
                ft["Origin"][sl],
                ft["PQ64"][sl],
                block in (1, 2, blocks - 1, blocks),
            )
            checks.append(ch)
            pieces.append(values)
            timings.append(time.perf_counter() - tic)
            monitor.check()
            if stop == cfg["prefix"] or block % 16 == 0 or block == blocks:
                med = float(np.median(timings[1:]))
                eta = med * (blocks - block)
                event = monitor.mark(
                    "blocks",
                    completed=stop,
                    total=total,
                    block=block,
                    blocks=blocks,
                    pairs=stop * len(gd),
                    first_s=timings[0],
                    last_s=timings[-1],
                    median_s=med,
                    q_per_s=stop / sum(timings),
                    eta_s=[round(eta + 5), round(eta + 30)],
                )
                dump(RUN / "checks" / f"04_progress_{block:03}.json", dict(**event, numeric=combine(checks)))
        data = join(pieces)
        pieces.clear()
        nums = combine(checks)
        need(
            nums["adc_bit_matches"] == nums["affine_rows"] == 21533
            and nums["pairs"] == 64599000
            and nums["legacy_rows"] == 125
            and nums["direct_set_checks"] == 720,
            "reference coverage",
        )
        dump(
            RUN / "checks/05_numeric.json",
            dict(at=now(), **nums, block_seconds=sum(timings), blocks=blocks, prefix_reused=True),
        )
        table(
            RUN / "summary/timing.csv",
            [
                dict(block=i + 1, rows=ch["affine_rows"], seconds=t, pairs=ch["pairs"])
                for i, (t, ch) in enumerate(zip(timings, checks, strict=True))
            ],
        )
        rows, norms = summarize(data, ft, dec)
        rows["paired"], boot = paired(data, ft["identity"], cfg["reps"], cfg["seed"])
        need(
            all(
                boot[k] == frozen["baseline"]["screen"][k]
                for k in ("draw_digest", "min_frames", "max_frames")
            ),
            "resampling convention",
        )
        for file, records in rows.items():
            table(RUN / "summary" / (file + ".csv"), records)
        dump(RUN / "summary/norms.json", norms)
        dump(RUN / "checks/06_bootstrap.json", dict(at=now(), **boot))
        monitor.mark(
            "cluster_resampling",
            completed=boot["reps"],
            total=cfg["reps"],
            direct=boot["independent_repeats"],
            eta_s=[1, 5],
        )
        return {k: len(v) for k, v in rows.items()}


def execute(expected):
    f = verify(expected)
    need(not RUN.exists() and BASE.resolve() == BASE and RUN.parent == BASE, "immutable output")
    RUN.mkdir(exist_ok=False)
    phase = "startup"
    try:
        (RUN / "checks").mkdir()
        (RUN / "summary").mkdir()
        monitor = Monitor(RUN, f["config"])
        start = monitor.mark(phase, completed=0, total=21533, eta_s=[60, 360])
        dump(
            RUN / "start.json",
            dict(
                kst=start["at"],
                run_id=ID,
                pid=os.getpid(),
                freeze=expected,
                scope=f["config"]["scope"],
                keep_raw_results=False,
            ),
        )
        phase = "integrity_and_compute"
        used = guard(f["spec"], RUN)
        sizes = compute(f, monitor)
        phase = "finish"
        nread = len({Path(p) for p in f["spec"]["sources"]}.intersection(used))
        need(nread == 17 and not environment()["cuda_initialized"], "input coverage or GPU")
        dump(
            RUN / "checks/07_access.json",
            dict(
                at=now(),
                payload_paths=nread,
                allowlisted_only=True,
                application_hook=True,
                os_sandbox_claim=False,
                raw_retained=False,
                restricted_ranges=True,
                cuda_initialized=False,
                no_training=True,
                no_fit_of_calibration=True,
                no_threshold_or_gamma=True,
                no_test=True,
            ),
        )
        event = monitor.mark("computed", completed=21533, total=21533, eta_s=[0, 0])
        dump(
            RUN / "COMPUTED.json",
            dict(
                **event,
                freeze_sha256=expected,
                keep_raw_results=False,
                rows=sizes,
                records=[entry(x) for x in sorted(RUN.rglob("*")) if x.is_file()],
                pending="verify aggregates and seal",
            ),
        )
    except BaseException as exc:
        msg = str(exc) if isinstance(exc, Hold) else type(exc).__name__
        frames = [
            dict(module=Path(t.filename).name, function=t.name, line=t.lineno)
            for t in traceback.extract_tb(exc.__traceback__)
        ]
        dump(
            RUN / "HOLD.json",
            dict(at=now(), phase=phase, status="HOLD", reason=msg, trace=frames, keep_raw_results=False),
        )
        raise SystemExit("Stage 13 HOLD " + msg) from None


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--execute", metavar="SHA256")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.execute:
        execute(args.execute)
    else:
        cfg = config()
        print("PLAN_ONLY", ID, cfg["scope"], "KEEP_RAW_RESULTS=false", RUN)


if __name__ == "__main__":
    main()
