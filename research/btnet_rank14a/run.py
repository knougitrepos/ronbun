"""Entry point for one new CPU-only development analysis."""

import argparse
import os
import sys
import time
import traceback
import platform
from pathlib import Path

import faiss
import torch
from threadpoolctl import threadpool_limits
from research.btnet_d0.contract import need, Monitor, dump, table, entry, now
from research.btnet_norm13.contract import guard, environment
from .contract import RUN, SUP, PKG, verify, FREEZE
from .inputs import validate_roster, verify_whole, load
from .scores import Engine, evaluate, benchmark
from .aggregate import aggregate, cost_rows


def run(expected):
    cfg, spec = verify(expected)
    need(
        not RUN.exists()
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and not torch.cuda.is_initialized(),
        "new CPU run only",
    )
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    faiss.omp_set_num_threads(1)
    need(
        torch.get_num_threads() == 4 and torch.get_num_interop_threads() == 1, "threads"
    )
    mon = Monitor(RUN, cfg)
    allowed = {**spec["sources"], **spec["mixed"]}
    used = guard(dict(sources=allowed, metadata=[]), RUN)
    RUN.mkdir(exist_ok=False)
    sm = RUN / "summary"
    ck = RUN / "checks"
    sm.mkdir()
    ck.mkdir()
    mon.mark(
        "started", run_id=RUN.name, queries=2 * 20563, scans=8, raw=False, seal=expected
    )
    data_time = time.perf_counter()
    verify_whole(spec)
    rows, roles = validate_roster()
    dump(
        ck / "01_inputs.json",
        dict(
            roles=roles,
            freeze_sha256=expected,
            rights=spec["rights"],
            input_pins_checked=len(spec["sources"]),
            mixed_selected_only=len(spec["mixed"]),
            processor=platform.processor(),
            platform=platform.platform(),
            env=environment(),
            process_clock_resolution=time.get_clock_info("process_time").resolution,
            perf_counter_resolution=time.get_clock_info("perf_counter").resolution,
            torch_threads=torch.get_num_threads(),
            inter_op=torch.get_num_interop_threads(),
            faiss=faiss.omp_get_max_threads(),
            verify_and_ledger_s=time.perf_counter() - data_time,
            KEEP_RAW_RESULTS=cfg["KEEP_RAW_RESULTS"],
        ),
    )
    mon.mark(
        "input_verified",
        validation=20563,
        images_in_three_ledgers=roles["positions"],
        identities=1000,
    )
    labels = rows["Kd"]["identity"]
    ranks = {}
    rawtime = []
    meta = []
    with torch.no_grad(), threadpool_limits(limits=1, user_api="blas"):
        for family in cfg["models"]:
            q, g, centers, codes, dec, prior, receipt = load(family, rows, spec)
            eng = Engine(g, centers, codes)
            receipt.update(
                norm_runtime_bytes=eng.norm.nbytes,
                norm_prepare_s=eng.norm_seconds,
                decoded_norm_min=float(eng.norm.min()),
                decoded_norm_max=float(eng.norm.max()),
                shared_centroids_f64_runtime_bytes=eng.c64.nbytes,
                shared_codes_i64_runtime_bytes=eng.by_m.nbytes,
            )
            dump(ck / f"02_{family}_codec.json", receipt)
            meta.append(receipt)
            mon.mark(
                "codec_ok",
                model=family,
                matched_codes=receipt["codec"]["matched_byte_positions"],
                query_archive_pairs=receipt["selected"]["selected_rows"],
            )
            ranks[family], result = evaluate(
                family, q, g, dec, labels, eng, prior, mon, cfg["block"]
            )
            dump(ck / f"03_{family}_rank.json", result)
            mon.mark(
                "rank_checked",
                model=family,
                queries=len(q),
                wall_s=round(result["wall_s"], 2),
            )
            timing, pools = benchmark(
                family, eng, q, labels, ranks[family], cfg["timing"]
            )
            rawtime += timing
            dump(
                ck / f"04_{family}_timing.json",
                dict(
                    measured=len(timing),
                    prewarm=12,
                    pools=pools,
                    timing_scope="in-memory production arithmetic + exact target rank, no I/O, no stable sort, no bootstrap",
                ),
            )
            mon.mark("timing_checked", model=family, measured=len(timing), warmup=12)
            del q, g, centers, codes, dec, prior, eng
    need(
        not torch.cuda.is_initialized() and used == set(map(Path, allowed)),
        "CPU or allowlist mismatch",
    )
    metrics, triples, diffs, paired, decision = aggregate(ranks, labels, cfg)
    del ranks, labels, rows
    dump(ck / "05_bootstrap.json", paired)
    mon.mark(
        "bootstrap_checked",
        replicates=paired["samples"],
        n=paired["images"],
        metrics=len(metrics),
    )
    costs, bytes_ = cost_rows(rawtime, meta)
    for name, records in (
        ("ranks", metrics),
        ("intersections", triples),
        ("changes", diffs),
        ("timing", costs),
        ("storage", bytes_),
        ("timing_repeats", rawtime),
    ):
        table(sm / (name + ".csv"), records)
    dump(sm / "primary.json", decision)
    dump(
        sm / "scope.json",
        dict(
            id=cfg["id"],
            source_np="btnet_np_dev_20261226_v1",
            prior_diagnostic="btnet_pq_norm_diagnostic_20261229_v1",
            seal=entry(FREEZE),
            scope=roles["primary"],
            previously_observed=True,
            gallery=3000,
            methods=cfg["methods"],
            models=cfg["models"],
            ks=cfg["ks"],
            KEEP_RAW_RESULTS=False,
            thresholds=False,
            target_fpir=None,
            realized_fpir=None,
            tpir=None,
            training=False,
            new_inference=False,
            official=False,
            standalone_confirmation=False,
            evaluation="development mated ranks only",
            institutional_approval_verified=False,
            elapsed_to_result_s=mon.measure()["elapsed_s"],
            paired=paired,
        ),
    )
    with (sm / "HOW_TO_READ.md").open("xb") as f:
        f.write((PKG / "HOW_TO_READ.md").read_bytes())
    stats = mon.mark(
        "computed",
        completed_model_queries=2 * 20563,
        metric_rows=32,
        intersection_rows=128,
        measured_batches=len(rawtime),
        proofs=len(used),
        pending="independent audit and report",
    )
    dump(
        ck / "06_computed.json",
        dict(
            status="COMPUTED",
            state=stats,
            at=now(),
            elapsed_cpu_process_s=time.process_time(),
            read_inputs=len(used),
            pinned_files=[entry(p) for p in sorted(sm.iterdir())],
            settings=entry(FREEZE),
            keep_raw_results=False,
            official_access=False,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", required=True)
    args = parser.parse_args()
    try:
        run(args.seal)
    except Exception as e:
        tb = [
            dict(file=Path(x.filename).name, function=x.name, line=x.lineno)
            for x in traceback.extract_tb(e.__traceback__)
        ]
        failure = SUP / (
            "HOLD_" + str(os.getpid()) + "_" + str(time.time_ns()) + ".json"
        )
        dump(
            failure,
            dict(
                at=now(),
                status="HOLD",
                error=type(e).__name__,
                frames=tb,
                seal=args.seal,
                results_not_final=True,
                stage14b=False,
            ),
        )
        print(
            "HOLD", failure, type(e).__name__, str(e)[:140], file=sys.stderr, flush=True
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
