"""Reproduce the anonymous TinyFace checks from a fresh output directory.

No real-data CLI or model path. Files from a prior stage are never modified.
A failed/interrupted run is diagnosable from the completed per-case receipts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import scipy

from . import literal_reference
from .evaluator import RANKS, evaluate_features, evaluate_matrix
from .mat_io import read_synthetic_mat
from .synthetic import SEED, feature_cases, mat_fixture, matrix_cases

ATOL, DATOL, DRTOL = 1e-10, 1e-12, 1e-12
KST = timezone(timedelta(hours=9))


def stamp():
    return datetime.now(KST).isoformat(timespec="milliseconds")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


def need(condition, what):
    if not condition:
        raise AssertionError(what)


def compare(observed, ref):
    need(observed.positives == ref["positives"], "all positive ranks")
    need(np.array_equal(observed.order_1based.T, ref["orders"]), "full stable permutation")
    need(np.array_equal(observed.cmc_counts, ref["counts"]), "full CMC counts")
    need(observed.boundary_ties == ref["ties"], "cutoff ties")
    need(all(observed.hit_counts[k] == ref["counts"][k - 1] for k in RANKS), "hit counts")
    ref_d = np.asarray(ref["distances"], dtype=np.float64)
    delta = np.abs(observed.values - ref_d)
    need(np.isfinite(ref_d).all() and np.all(delta <= DATOL + DRTOL * np.abs(ref_d)),
         "distance tolerance")
    err = dict(ap=float(np.max(np.abs(observed.ap - ref["ap"]))),
               cmc=float(np.max(np.abs(observed.cmc - ref["cmc"]))),
               mAP=abs(observed.mean_ap - ref["mean_ap"]),
               distance=float(np.max(delta)))
    need(all(err[k] <= ATOL for k in ("ap", "cmc", "mAP")), "metric tolerance")
    return err


def invariant(a, b, *, trace=True, same_input=True):
    need(a.positives == b.positives and a.boundary_ties == b.boundary_ties,
         "repeat/score positive ranks and ties")
    for name in ("ap", "cmc_counts", "cmc"):
        need(np.array_equal(getattr(a, name), getattr(b, name)), "repeat/score " + name)
    need(a.mean_ap == b.mean_ap, "repeat/score mAP")
    if trace:
        need(np.array_equal(a.order_1based, b.order_1based), "repeat/score order")
        if same_input:
            need(np.array_equal(a.values, b.values), "repeat distance")
    else:
        need(b.values is None and b.order_1based is None, "unnecessary full matrices")


def check_matrix(case):
    def run(values, direction):
        return evaluate_matrix(values, case.enrolled, case.probes, distractors=case.nd,
                               kind=direction, trace=True)
    observed = run(case.values, "distance")
    ref = literal_reference.from_distances(case.values.tolist(), case.enrolled.tolist(),
                                           case.probes.tolist(), case.nd)
    err = compare(observed, ref)
    invariant(observed, run(case.values.copy(), "distance"))
    invariant(observed, run(-case.values, "score"), same_input=False)
    if case.expected_positions:
        need(observed.positives == case.expected_positions, "hand-derived ranks")
        need(tuple(observed.hit_counts.values()) == case.expected_hits, "hand-derived counts")
        exact = case.expected_map or sum(case.expected_ap) / len(case.probes)
        need(abs(observed.mean_ap - float(exact)) <= ATOL, "hand-derived mAP")
        need(all(abs(y - float(x)) <= ATOL for x, y in zip(case.expected_ap, observed.ap, strict=True)),
             "hand-derived AP")
    return observed, err, dict(hand_checked=bool(case.expected_positions), direction_checked=True), {}


def check_features(data, compressed):
    streams, digest = mat_fixture(data, compressed=compressed)
    parsed = read_synthetic_mat(streams, expected_row_digest=digest)
    for field in data.__dataclass_fields__:
        need(np.array_equal(getattr(data, field), getattr(parsed, field)), "MAT order " + field)
    ref = literal_reference.from_mat(streams)
    result = evaluate_features(parsed, block_size=2, trace=True)
    err = compare(result, ref)
    for step in (1, 2, 16):
        invariant(result, evaluate_features(parsed, block_size=step, trace=True))
    invariant(result, evaluate_features(parsed, block_size=3), trace=False)
    raw = {f"mat_{i}": np.frombuffer(value, dtype=np.uint8)
           for i, value in enumerate(streams.values())}
    meta = dict(hand_checked=False, direction_checked=False, width=int(parsed.probe.shape[1]),
                compressed=compressed, dtype=str(data.probe.dtype), row_sha256=digest,
                mat_files={f"mat_{i}": {"path": p, "sha256": sha(b), "bytes": len(b)}
                           for i, (p, b) in enumerate(streams.items())},
                block_sizes=[1, 2, 3, 16], trace_off_matched=True)
    return result, err, meta, raw


def persist(root, name, kind, t, enrolled, probes, nd, outcome, keep_raw):
    result, err, extra, raw = outcome
    g, q = result.values.shape
    rec = dict(name=name, category=kind, status="PASS", queries=q, gallery=g,
               gallery_match=len(enrolled), gallery_distractor=nd, pairs=g*q,
               exact_order=True, all_integer_counts=True, repeat=True,
               hits=result.hit_counts, ranks=result.ranks, mAP=result.mean_ap,
               boundary_ties=result.boundary_ties, max_abs=err,
               has_multi=any(len(p) > 1 for p in result.positives),
               has_late=any(p[-1] > 20 for p in result.positives),
               order_sha256=sha(result.order_1based.astype("<i8").tobytes()),
               cmc_counts_sha256=sha(result.cmc_counts.astype("<i8").tobytes()),
               **extra)
    if keep_raw:
        # All entries are tiny numeric arrays, including unsigned MAT byte streams.
        buffer = BytesIO()
        np.savez_compressed(buffer, gallery_ids=np.asarray(enrolled), probe_ids=np.asarray(probes),
                            distances=result.values, order=result.order_1based,
                            cmc_counts=result.cmc_counts, cmc=result.cmc, ap=result.ap,
                            positive_ranks=np.array([r for row in result.positives for r in row]),
                            positive_lengths=np.array([len(r) for r in result.positives]), **raw)
        data = buffer.getvalue()
        path = root / "raw" / (name + ".npz")
        with path.open("xb") as handle:
            handle.write(data)
        rec["raw"] = dict(path=path.relative_to(root).as_posix(), bytes=len(data), sha256=sha(data))
    rec["elapsed_s"] = round(time.perf_counter() - t, 6)
    save(root/"cases"/(name+".json"), rec)
    return rec


def run(root: Path, *, keep_raw_results: bool) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "cases").mkdir()
    if keep_raw_results:
        (root / "raw").mkdir()
    start = time.perf_counter()
    src = {p.name: sha(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}
    save(root / "run_manifest.json", dict(start=stamp(), status="PLANNED_SYNTHETIC_ONLY",
         python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
         module_sha256=src, seed=SEED, metric_atol=ATOL, distance_atol=DATOL,
         distance_rtol=DRTOL, KEEP_RAW_RESULTS=keep_raw_results, external_input=False,
         executable=sys.executable, argv=sys.argv, matlab_parity="UNVERIFIED",
         real_data="HOLD", completion="Require final.json with PASS and COMPLETED"))
    cases = []
    current = "start"
    try:
        for c in matrix_cases():
            current, t = c.name, time.perf_counter()
            rec = persist(root, current, "matrix", t, c.enrolled, c.probes, c.nd,
                          check_matrix(c), keep_raw_results)
            cases.append(rec)
        matrix_n = len(cases)
        need(matrix_n >= 64, "matrix design coverage")
        save(root/"matrix_complete.json", dict(time=stamp(), cases=matrix_n,
             queries=sum(c["queries"] for c in cases), status="PASS"))
        print("Matrix checks complete", matrix_n, flush=True)
        for i, (name, data) in enumerate(feature_cases()):
            current, t = name, time.perf_counter()
            rec = persist(root, name, "MAT", t, data.gallery_ids, data.probe_ids,
                          len(data.distractor), check_features(data, i % 2 == 0),
                          keep_raw_results)
            cases.append(rec)
        mat_n = len(cases) - matrix_n
        need(mat_n >= 8, "MAT design coverage")
        save(root/"mat_complete.json", dict(time=stamp(), cases=mat_n,
             queries=sum(c["queries"] for c in cases[matrix_n:]), status="PASS"))
        print("Synthetic MAT checks complete", mat_n, flush=True)
        summary = dict(status="PASS", scope="anonymous synthetic inputs only", end=stamp(),
                       n_cases=len(cases), matrix=matrix_n, feature_mat=mat_n,
                       total_queries=sum(c["queries"] for c in cases),
                       pairs=sum(c["pairs"] for c in cases),
                       exact_rank_disagreements=0, tie_or_count_disagreements=0,
                       raw_bytes=sum(c.get("raw", {}).get("bytes", 0) for c in cases),
                       max_abs={k:max(c["max_abs"][k] for c in cases)
                                for k in ("ap","cmc","mAP","distance")},
                       elapsed_s=round(time.perf_counter()-start, 6),
                       matlab_runtime_parity="UNVERIFIED", official_test="NOT_RUN",
                       cases_with_multiple=sum(c["has_multi"] for c in cases),
                       cases_with_positive_past_20=sum(c["has_late"] for c in cases),
                       details={r["name"]:sha((root/"cases"/(r["name"]+".json")).read_bytes())
                                for r in cases})
        save(root/"final.json", summary)
        with (root/"COMPLETED").open("x", encoding="ascii") as f:
            f.write(sha((root/"final.json").read_bytes()) + "\n")
        return summary
    except Exception:
        save(root/"failure.json",dict(status="HOLD",case=current,completed=len(cases),at=stamp(),
                                      traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory, never overwrite.")
    parser.add_argument("--keep-raw-results", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    report = run(args.out, keep_raw_results=args.keep_raw_results)
    print(json.dumps({k:v for k,v in report.items() if k!="details"}))
