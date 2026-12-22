"""Run and verify the sealed, single-GPU Table I comparison. See facex_table1_pq_GUIDE.md."""
import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import cv2
import faiss
import numpy as np
from threadpoolctl import threadpool_limits

from research.experiments import facex_table1_closed as closed
from research.experiments.facex_inputs import write_json
from research.experiments.facex_table1_closed import (
    DERIVED, INVENTORY, MATRIX, MS, PARENT, SEED, SPECS, check, read, require,
)
from research.experiments.facex_table1_report import publish, validate_summary
from research.experiments.facex_table1_reuse import reuse
from research.runtime.hashing import canonical_sha256, sha256_file
from research.runtime.source_fingerprints import source_fingerprints
from research.runtime.storage import artifact_lock

KEEP_RAW_RESULTS = True
PROJECT = Path(__file__).resolve().parents[2]
GUIDE = Path(__file__).with_name("facex_table1_pq_GUIDE.md")
KST = timezone(timedelta(hours=9))


def now():
    return datetime.now(KST).isoformat(timespec="seconds")


def commit(folder):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()


def folder_for(run_id):
    require(re.fullmatch(r"clean_v3_table1_pq_\d{8}_v[1-9]\d*", run_id), "Invalid dedicated run ID")
    folder = DERIVED/run_id
    require(folder.resolve() == DERIVED.resolve()/run_id, "Output outside dedicated path")
    return folder


def contract(run_id, keep, models, sources):
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Single CUDA device required")
    device = torch.cuda.get_device_name(0)
    require("1080 Ti" in device and torch.version.cuda == "11.8", "CUDA runtime/device differs")
    modules = source_fingerprints("research.experiments.facex_table1_pq",
                                  "research.embeddings.pytorch.facex_zoo")
    return dict(schema="clean-v3-table1-pq-v1", run_id=run_id, output=str(folder_for(run_id)),
                keep_raw_results=keep, seed=SEED, parent_sha256=PARENT, parent_epoch=24,
                inventory=str(MATRIX/"inventory.json"), inventory_sha256=INVENTORY,
                origin_reference_sha256=sha256_file(MATRIX/"summary.json"), models=models,
                closed_set=SPECS, m=list(MS), minimum_points_per_centroid=39,
                query="original float32 unit vector", gallery="packed Faiss ADC only for PQ",
                fallback=False, calibration=False, rank=1, ties="nonmatching equal best fails",
                order="all eight Origin gates before any development-only fit",
                batch=closed.BATCH, bootstrap=dict(unit="probe_identity", resamples=1000, seed=SEED),
                survface_read_only=sources, ronbun_commit=commit(PROJECT), facex_commit=commit("F:/FaceX-Zoo"),
                code=modules, guide_sha256=sha256_file(GUIDE), device=device, torch=str(torch.__version__),
                cuda=torch.version.cuda, faiss=faiss.__version__, opencv=cv2.__version__, numpy=np.__version__,
                python=sys.executable, cpu_threads=2)


class Events:
    def __init__(self, root):
        self.root = root
        self.start = time.monotonic()
        self.done = 0
        self.stage = "start"

    def __call__(self, stage, **fields):
        self.stage = stage
        dt = time.monotonic() - self.start
        item = dict(time_kst=now(), pid=os.getpid(), stage=stage, seconds_since_launch=round(dt, 3),
                    completed_units=self.done, planned_units=32, **fields)
        if fields.get("done") and fields.get("elapsed"):
            item["stage_eta_s"] = round(fields["elapsed"] * (fields["total"]/fields["done"] - 1))
        record = json.dumps(item, ensure_ascii=False, allow_nan=False)
        with (self.root/"events.jsonl").open("a", encoding="utf-8") as f:
            f.write(record+"\n")
        write_json(self.root/"progress.json", item)
        print(record, flush=True)


def unit_dir(root, model, m):
    closed.check_job(model["dataset"], model["head"], m)
    name = f"{model['dataset']}_{model['head']}_{model['input_uid'][:20]}"
    return root/"units"/name/(f"pq{m}" if m else "origin")


def receipt(folder, plan_sha, model, m):
    check(folder/"unit.json", (folder/"COMPLETED").read_text().strip())
    unit = read(folder/"unit.json")
    require(unit["plan_sha256"] == plan_sha and unit["input_uid"] == model["input_uid"]
            and unit["m"] == m and unit["status"] == "completed", "Mismatched resume receipt")
    for file, digest in unit["files"].items():
        require(Path(file).name == file, "Unexpected unit path")
        check(folder/file, digest)
    return unit


def finish_unit(folder, plan_sha, model, m, rows, info, **meta):
    files = {p.name: sha256_file(p) for p in folder.iterdir() if p.is_file()}
    unit = dict(status="completed", plan_sha256=plan_sha, input_uid=model["input_uid"], m=m,
                rows=rows, info=info, files=files, **meta)
    write_json(folder/"unit.json", unit)
    (folder/"COMPLETED").write_text(sha256_file(folder/"unit.json"), encoding="ascii")
    return unit


def run_matrix(root, plan, log):
    """Only completed units from this same sealed plan may be reused."""
    from tempfile import mkdtemp
    plan_sha = sha256_file(root/"plan.json")
    keep = plan["keep_raw_results"]
    all_rows, origin_units, cache, audits = [], {}, {}, {}
    models = plan["models"]

    def completed_unit(model, m, compute):
        dest = unit_dir(root, model, m)
        label = (model["dataset"], model["head"], m)
        log("unit_begin", job=label)
        started = time.monotonic()
        if dest.exists():
            unit = receipt(dest, plan_sha, model, m)
            reused = True
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            work = Path(mkdtemp(prefix=dest.name+".partial-", dir=dest.parent))
            unit = compute(work)
            work.rename(dest)
            reused = False
        log.done += 1
        log("unit_verified" if reused else "unit_completed", job=label, elapsed=time.monotonic()-started,
            counts={r["condition"]: [r["tp"], r["n"]] for r in unit["rows"]})
        all_rows.extend(unit["rows"])
        return unit

    for ds in SPECS:
        batch = [model for model in models if model["dataset"] == ds]
        base, pop, transforms, audit = closed.roster(ds, batch[0])
        audits[ds] = audit
        pixels = None
        for model in batch:
            uid = model["input_uid"]
            dest = unit_dir(root, model, 0)
            missing = not dest.exists()
            if missing and pixels is None:
                log("verify_raw_images", dataset=ds)
                pixels, pixel_sha = closed.decode_panel(base, pop, transforms, log)
            def compute(work):
                x = closed.extract(model, pop, pixels, log)
                log("origin_rank1", model=model["run_id"])
                rows, hits, info = closed.evaluate(model, pop, x, 0, work, keep)
                if keep:
                    np.save(work/"embeddings.npy", x, allow_pickle=False)
                    np.savez(work/"origin_hits.npz", **hits)
                else:
                    cache[uid] = (x, hits)
                return finish_unit(work, plan_sha, model, 0, rows, info, pixel_sha256=pixel_sha,
                                   embeddings_sha256=vector_digest(x), hit_sha256=hit_digest(hits))
            unit = completed_unit(model, 0, compute)
            if not keep and not missing:
                # No on-disk raw cache in this mode. Recreate only if an unfitted profile remains.
                if any(not unit_dir(root, model, m).exists() for m in MS):
                    if pixels is None:
                        pixels, pixel_sha = closed.decode_panel(base, pop, transforms, log)
                    x = closed.extract(model, pop, pixels, log)
                    _, hits, _ = closed.evaluate(model, pop, x, 0, dest, False)
                    require(vector_digest(x) == unit["embeddings_sha256"]
                            and hit_digest(hits) == unit["hit_sha256"], "Reconstructed inputs differ")
                    cache[uid] = (x, hits)
            origin_units[uid] = unit
        require(len({origin_units[x["input_uid"]]["pixel_sha256"] for x in batch}) == 1,
                "Different aligned inputs across heads")
        pixels = transforms = None

    closed.verify_gate(models, all_rows)
    gate = dict(status="passed", plan_sha256=plan_sha, models=8, counts=all_rows, role_audits=audits)
    if (root/"ORIGIN_VERIFIED.json").exists():
        require(read(root/"ORIGIN_VERIFIED.json") == gate, "Origin receipt changed")
    else:
        write_json(root/"ORIGIN_VERIFIED.json", gate)
    log("origin_verified", models=8, cells=24)

    for ds, spec in SPECS.items():
        base = closed.DATA/spec["folder"]/"protocols/shared_v1"/spec["version"]
        import pandas as pd
        check(base/"protocol.json", spec["protocol"])
        check(base/"roles.csv", read(base/"protocol.json")["roles_sha256"])
        pop = pd.read_csv(base/"roles.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        for model in (item for item in models if item["dataset"] == ds):
            uid = model["input_uid"]
            source = unit_dir(root, model, 0)
            unit = origin_units[uid]
            if keep:
                x = np.load(source/"embeddings.npy", mmap_mode="r", allow_pickle=False)
                with np.load(source/"origin_hits.npz", allow_pickle=False) as arrays:
                    hits = dict(arrays)
            else:
                x, hits = cache.pop(uid, (None, None))
            if x is not None:
                require(unit["embeddings_sha256"] == vector_digest(x)
                        and unit["hit_sha256"] == hit_digest(hits), "Unverified Origin cache")
            for m in MS:
                def fit(work):
                    log("pq_fit_adc", dataset=ds, head=model["head"], m=m, nbits=spec["bits"],
                        fit_images=spec["counts"][closed.DEV])
                    rows, _, info = closed.evaluate(model, pop, x, m, work, keep, origin_hits=hits)
                    return finish_unit(work, plan_sha, model, m, rows, info,
                                       embeddings_sha256=unit["embeddings_sha256"],
                                       gate_sha256=sha256_file(root/"ORIGIN_VERIFIED.json"))
                result = completed_unit(model, m, fit)
                require(result["embeddings_sha256"] == unit["embeddings_sha256"]
                        and result["gate_sha256"] == sha256_file(root/"ORIGIN_VERIFIED.json"),
                        "Codec lineage mismatch")
            x = hits = None
    return all_rows


def vector_digest(x):
    import hashlib
    return hashlib.sha256(memoryview(x)).hexdigest()


def hit_digest(hits):
    return canonical_sha256({key: vector_digest(value) for key,value in hits.items()})


def verify(root):
    check(root/"manifest.json", (root/"COMPLETED").read_text().strip())
    manifest = read(root/"manifest.json")
    require(manifest["status"] == "completed" and manifest["run_id"] == root.name
            and manifest["completed_units"] == 32, "Incomplete run")
    for name, sha in manifest["files"].items():
        require((root/name).resolve().is_relative_to(root.resolve()), "Invalid published path")
        check(root/name, sha)
    validate_summary(root/"summary")
    return manifest


def execute(root, keep, resume):
    require(not (root/"COMPLETED").exists(), "Completed run is immutable. Use verify.")
    require(resume == (root/"plan.json").is_file(), "Use resume for an existing plan, run for a new plan")
    if not resume and root.exists():
        require(all(p.name in ("tmp", "logs") for p in root.iterdir()), "Run directory already occupied")
    root.mkdir(parents=True, exist_ok=True)
    log = Events(root)
    if (root/"FAILED.json").is_file():
        (root/"FAILED.json").rename(root/f"failure_{time.time_ns()}.json")
    try:
        log("preflight", run_id=root.name, free_bytes=shutil.disk_usage(root).free, estimated_bytes=4_000_000_000)
        require(shutil.disk_usage(root).free >= 4_000_000_000, "Insufficient free space")
        cv2.setNumThreads(1)
        faiss.omp_set_num_threads(2)
        with threadpool_limits(limits=2):
            models = closed.models()
            historical = reuse()
            plan = contract(root.name, keep, models, historical["provenance"])
            if resume:
                check(root/"plan.json", (root/"PLAN.sha256").read_text().strip())
                require(read(root/"plan.json") == plan, "Resume requires unchanged sources and settings")
            else:
                write_json(root/"plan.json", plan)
                (root/"PLAN.sha256").write_text(sha256_file(root/"plan.json"), encoding="ascii")
            for key, digest in plan["code"].items():
                if "facex_table1_" in key:
                    dst = root/"source_snapshot"/Path(key).name
                    dst.parent.mkdir(exist_ok=True)
                    if not dst.exists():
                        shutil.copyfile(PROJECT/key, dst)
                    check(dst, digest)
            log("preflight_passed", device=plan["device"], cuda=plan["cuda"], models=8, completed_source_rows=312)
            rows = run_matrix(root, plan, log)
        log("report")
        publish(root, rows, historical, plan)
        validate_summary(root/"summary")
        check(root/"plan.json", (root/"PLAN.sha256").read_text().strip())
        for key, digest in plan["code"].items():
            check(PROJECT/key, digest)
        for key, digest in historical["provenance"]["sources"].items():
            check(key, digest)
        require(log.done == 32 and len(rows) == 96, "Incomplete computation")
        log("sealing")
        paths = [root/f for f in ("plan.json", "PLAN.sha256", "ORIGIN_VERIFIED.json")]
        for sub in ("source_snapshot", "summary"):
            paths.extend(p for p in (root/sub).rglob("*") if p.is_file())
        for model in models:
            for m in (0, *MS):
                dest = unit_dir(root, model, m)
                receipt(dest, sha256_file(root/"plan.json"), model, m)
                paths.extend(p for p in dest.iterdir() if p.is_file())
        files = {p.relative_to(root).as_posix(): sha256_file(p) for p in paths}
        manifest = dict(schema="table1-pq-results-v1", status="completed", run_id=root.name,
                        finished_kst=now(), planned_units=32, completed_units=32, keep_raw_results=keep,
                        closed_rank1_cells=96, iso_rows=152, fixed_rows=152, full_origin_rows=8,
                        plan_sha256=files["plan.json"], files=files, total_bytes=sum(p.stat().st_size for p in paths))
        write_json(root/"manifest.json", manifest)
        marker = root/"COMPLETED.tmp"
        marker.write_text(sha256_file(root/"manifest.json"), encoding="ascii")
        marker.replace(root/"COMPLETED")
        log("completed", summary=str(root/"summary"), manifest_sha256=sha256_file(root/"manifest.json"))
    except BaseException as exc:
        if not (root/"COMPLETED").exists():
            write_json(root/"FAILED.json", dict(time=now(), stage=log.stage, error=str(exc),
                                                traceback=traceback.format_exc(), completed_units=log.done))
            log("failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run", "resume", "verify"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--keep-raw-results", action=argparse.BooleanOptionalAction, default=KEEP_RAW_RESULTS)
    args = parser.parse_args()
    root = folder_for(args.run_id)
    if args.action == "verify":
        print(verify(root)["status"], root)
    elif args.action == "check":
        models = closed.models()
        historic = reuse()
        plan = contract(root.name, args.keep_raw_results, models, historic["provenance"])
        for ds in SPECS:
            _, _, _, audit = closed.roster(ds, next(r for r in models if r["dataset"] == ds))
            print(ds, audit)
        print("checked", root, plan["device"], len(models), "models", len(plan["code"]), "source hashes")
    else:
        with artifact_lock(root):
            execute(root, args.keep_raw_results, args.action == "resume")


if __name__ == "__main__":
    main()
