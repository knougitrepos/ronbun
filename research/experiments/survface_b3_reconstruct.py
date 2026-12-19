"""Rebuild the B3 raw_full744 thresholds from calibration inputs only.

score -> fit -> compare -> verify.  The comparison consumes archived numbers only.
No notebook, training workflow, test image or live benchmark is an entry point.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import cv2
import faiss
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from research.calibration.continuous import fit_continuous_threshold
from research.compression.profiles import PQCompressor
from research.experiments import facex_clean_v3_transfer as transfer
from research.experiments import survface_b3_inputs as data
from research.experiments.survface_b3_metrics import METHODS, TARGETS, scored
from research.experiments.survface_b3_provenance import (
    capture_sources, collect_runtime_environment, kst_now_iso, verify_sources,
)
from research.runtime.hashing import canonical_sha256, sha256_file as sha
from research.runtime.storage import artifact_lock

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("F:/ronbun_results/facex_workflow")
OLD = ROOT / "derived/stage3_fbcc_pq64_b3e10_v1"
CACHE = OLD / "scratch/pixels/survface_resize_only"
CODEC = OLD / "codecs/pq_1024_m64_b8.joblib"
HISTORY = OLD / "safety_and_test_scores.csv.gz"
INPUT = ROOT / "reproduction/survface_v1"
CONTROL = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/clean-v3-controls-s8972-v1")
EXPORT = CONTROL / "exports/B3_lowres_degradation_aug/adaface"
SOURCE_REPORT = ROOT / "reports/facex-ee4ea2091ff94d40dedafd71/run_manifest.json"
FACEX = Path("F:/FaceX-Zoo")
GUIDE = Path(__file__).with_name("survface_b3_reconstruct_GUIDE.md")
PROFILES = {"origin_1024": "cosine", "pq_1024_m64_b8": "negative_squared_l2_adc"}
FIT, SAFE = "calibration_fit", "calibration_safety"
GAL, REG = "calibration_gallery", "calibration_registered_probe"
COUNTS = {GAL: (61433, 3000), REG: (62545, 3000), FIT: (33754, 744), SAFE: (10929, 320)}
BATCH = 128
KEEP_RAW_RESULTS = True
ARM = "raw_full744"
SCORE_SHA = "28dcbd112020f55e5cf19126a15c34310df9dd08ad4fd23558ab23b0fa255f17"
FIXED_SHA = "b2228432ef968e3edf2ba766c564c4d169f671ee93ae6c8f1dbccd5f06fd2649"
CODEC_SHA = "bb5a35c77b35e4452706ec085febf7b1da920d6d1ecc57594ddfea2a818f3662"
PLAN_SHA = "088c62b94b4b4325443027e28dc1125c6093d8af1885efa7b29f06c86f68546e"
WEIGHT_SHA = "970b7165eb1fdeb42151ccb21fccfe93811722b58647131b473529a887a5f148"
SNAPSHOT = (
    "experiments/survface_b3_reconstruct.py", "experiments/survface_b3_reconstruction_verify.py",
    "experiments/survface_b3_metrics.py", "experiments/survface_b3_inputs.py",
    "experiments/survface_b3_provenance.py", "experiments/facex_clean_v3_transfer.py",
    "experiments/facex_workflow.py", "experiments/facex_direction_calibration.py",
    "embeddings/pytorch/facex_backbone.py", "compression/profiles.py",
    "calibration/continuous.py", "calibration/conditional.py", "calibration/rejection.py",
    "runtime/hashing.py", "runtime/storage.py",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(payload)


def log(text):
    print(kst_now_iso(), text, flush=True)


def pinned_inputs():
    pins = {
        OLD / "plan.json": PLAN_SHA, CODEC: CODEC_SHA, HISTORY: SCORE_SHA,
        OLD / "report_recovery_v1/REPORT_RECOVERED.json":
            "0ef08505fc4bbefa184fc845bc672c03adcf5e0997fc251db9334d76507f6efc",
        CONTROL / "inventory.json": "616815f5e365ef8927597fea5bc82047f6b47c9c90ad677cb34a013d23334c4a",
        EXPORT / "backbone.pt": WEIGHT_SHA,
        EXPORT / "export.json": "3b3162de2d8141adc1b005c1443a161c19e57c00340fe8bcc786b4f82c1187f4",
        INPUT / "manifest.json": "bee2dfe80c8af1d1986bf0992f1a7c73484577b486413befc948bef0dd2049e1",
        CACHE / "receipt.json": "6e7eefdff0a968f1e46bae9e03ccbb85c786e403e7b940764cf0fc855c6ff89d",
        SOURCE_REPORT: "c8e9dae5be9b542e55c0c0415b69a79d42b70a36874b6290bdb074a034d43818",
        REPO / "research/experiments/survface_b3_metrics.py":
            "52687590ba386341814b15674f1bee1e10d817f89758b6abba45c80d7a8d1705",
    }
    for path, digest in pins.items():
        data.check(path, digest)
    plan, receipt = read(OLD / "plan.json"), read(CACHE / "receipt.json")
    report, model = read(SOURCE_REPORT), plan["model"]
    require((SOURCE_REPORT.parent / "COMPLETED").is_file() and report["status"] == "completed"
            and report["completed_jobs"] == report["expected_jobs"], "source report incomplete")
    require(model in read(CONTROL / "inventory.json")["models"]
            and Path(model["path"]).resolve() == EXPORT.resolve()
            and model["roles_sha256"] == data.ROLES and model["weights_sha256"] == WEIGHT_SHA
            and model["epoch"] == 10 and model["classes"] == 4255
            and all(model.get(k) == v for k, v in read(EXPORT / "export.json").items()),
            "wrong B3 export")
    data.check(EXPORT / "export.json", (EXPORT / "COMPLETED").read_text().strip())
    data.check(CONTROL / "inventory.json", (CONTROL / "FULL_TRAINING_COMPLETED").read_text().strip())
    data.check(OLD / "run_stage3.py", plan["code_sha"])
    require(plan["targets"] == list(TARGETS) and not plan["direction_removal"]
            and list(METHODS) == ["continuous_const", "continuous_fiqa"], "policy mismatch")
    for mod, digest in plan["source_hashes"].items():
        data.check(REPO / (mod.replace(".", "/") + ".py"), digest)
    for key, digest in report["contract"]["science"].items():
        data.check(REPO / key, digest)
    src = report["contract"]["inputs"]["inputs"]["survface_adaface_resize_only_s8972/survface"]
    original = Path(src["path"])
    data.check(original / "manifest.json", plan["input_manifest_sha"])
    data.check(original / "population.csv", receipt["contract"]["population"])
    require(receipt["contract"]["reuse_quality"] and receipt["contract"]["geometry"] == "resize_only"
            and receipt["contract"]["image_ledger"] == data.LEDGER
            and receipt["quality_sha256"] == data.QUALITY, "wrong pixel cache")
    data.check(CACHE / "quality.npy", data.QUALITY)
    log("Checking full read-only pixel cache SHA-256")
    data.check(CACHE / "pixels.npy", receipt["pixel_sha256"])
    files = {str(k): v for k, v in pins.items()}
    files.update({str(CACHE / "pixels.npy"): receipt["pixel_sha256"],
                  str(CACHE / "quality.npy"): data.QUALITY, str(OLD / "run_stage3.py"): plan["code_sha"]})
    return plan, files


def select_calibration(pop):
    """Return increasing original positions, never a contiguous train/test slice."""
    idx = np.flatnonzero(pop.role.isin(COUNTS).to_numpy())
    cal = pop.iloc[idx][["image_id", "identity_id", "role", "fr_train"]].reset_index(drop=True)
    require(cal.image_id.is_unique and cal.identity_id.ne("").all(), "invalid calibration keys")
    people = {}
    for role, (count, n_ids) in COUNTS.items():
        block = cal.loc[cal.role.eq(role)]
        people[role] = set(block.identity_id)
        require((len(block), len(people[role])) == (count, n_ids), f"wrong {role} coverage")
        require(block.fr_train.eq("0" if role in (FIT, SAFE) else "1").all(),
                f"unexpected FR membership {role}")
    require(people[GAL] == people[REG] and not people[FIT] & people[SAFE]
            and not (people[FIT] | people[SAFE]) & people[GAL], "invalid identity partition")
    return idx, cal


def selected_batches(pixels, idx, batch=BATCH):
    """Only gather approved pixels. Preserve slot and shape for historical GPU math."""
    require(len(idx) > 0 and idx[0] >= 0 and idx[-1] < len(pixels)
            and np.all(np.diff(idx) > 0), "invalid or unordered pixel indices")
    groups = np.flatnonzero(np.diff(idx // batch)) + 1
    for group in np.split(idx, groups):
        slots = group % batch
        buffer = np.zeros((batch, *pixels.shape[1:]), dtype=pixels.dtype)
        buffer[slots] = pixels[group]
        yield buffer, slots


def extract(model, pixels, idx):
    net = transfer.load_new_backbone(model)
    require(not net.training and next(net.parameters()).is_cuda, "not CUDA evaluation mode")
    output = np.empty((len(idx), 1024), dtype=np.float32)
    count = batches = 0
    for buf, slots in selected_batches(pixels, idx):
        vectors = transfer.infer(net, buf, batch=BATCH)
        output[count:count + len(slots)] = vectors[slots]
        count += len(slots)
        batches += 1
        if batches % 200 == 0 or count == len(idx):
            log(f"Calibration CUDA {count}/{len(idx)} records ({batches} batches)")
    require(count == len(idx), "incomplete CUDA pass")
    return output, dict(images=count, batches=batches, padding=batches * BATCH - count,
                        official_test_images=0, pq_development_images=0)


def float_differences(a, b):
    a, b = (np.asarray(v, dtype=np.float64) for v in (a, b))
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "bad float data")
    return int(np.count_nonzero(a.view(np.uint64) != b.view(np.uint64)))


def safety_reference():
    """Read only key, score, winner and FIQA fields from non-mated safety rows."""
    data.check(HISTORY, SCORE_SHA)
    observed = {}
    with gzip.open(HISTORY, "rb") as stream:
        names = next(stream).decode().strip().split(",")
        require(names[:5] == ["sample_id", "identity_id", "role", "score", "is_mated"]
                and names[8:15] == ["winning_gallery_key", "fiqa_score", "profile", "score_space",
                                    "target", "calibration_arm", "stage"], "score schema changed")
        # The pinned file contains only plain identifiers (no quoting or delimiters in IDs).
        for line in stream:
            if line.split(b",", 3)[2] != b"calibration_safety":
                continue
            fields = line.split(b",", 15)
            if fields[12] != b"0.01" or fields[14] != b"continuous_fiqa":
                continue
            key = fields[10].decode()
            require(fields[4] == b"False" and fields[13].decode() == ARM
                    and fields[11].decode() == PROFILES[key], "unexpected safety source")
            observed.setdefault(key, []).append((fields[0].decode(), fields[1].decode(),
                float(fields[3]), fields[8].decode(), float(fields[9])))
    require(set(observed) == set(PROFILES), "missing reference profile")
    return {k: pd.DataFrame(v, columns=["sample_id", "identity_id", "score",
                                        "winning_gallery_key", "fiqa_score"]) for k, v in observed.items()}


def check_safety(frames, refs, expected=10929):
    require(set(frames) == set(refs) == set(PROFILES), "both profiles required")
    checks = {}
    for name, frame in frames.items():
        trial = frame.loc[frame.role.eq(SAFE)].reset_index(drop=True)
        old = refs[name].reset_index(drop=True)
        require(len(trial) == len(old) == expected and trial.sample_id.is_unique
                and old.sample_id.is_unique and not trial.is_mated.any(), "invalid safety cohort")
        errors = {field: int(np.count_nonzero(trial[field].to_numpy() != old[field].to_numpy()))
                  for field in ("sample_id", "identity_id", "winning_gallery_key")}
        for field in ("fiqa_score", "score"):
            errors[field] = float_differences(trial[field], old[field])
        checks[name] = dict(queries=expected, differences=errors,
                            max_abs_score_diff=float(np.max(np.abs(trial.score - old.score))),
                            score_sha256=hashlib.sha256(trial.score.to_numpy(dtype=">f8").tobytes()).hexdigest(),
                            passed=not any(errors.values()))
    return checks


def validate_frame(frame, queries, qualities):
    require(len(frame) == len(queries) == 107228, "wrong search batch")
    for key in ("identity_id", "role", "sample_id"):
        expected = queries["image_id" if key == "sample_id" else key].to_numpy()
        require(np.array_equal(frame[key].to_numpy(), expected), f"{key} order changed")
    require(np.array_equal(frame.is_mated.to_numpy(), queries.role.eq(REG).to_numpy())
            and frame.sample_id.is_unique and np.isfinite(frame.score).all()
            and not float_differences(frame.fiqa_score, qualities), "invalid calibration rows")


def population():
    data.check(INPUT / "manifest.json", "bee2dfe80c8af1d1986bf0992f1a7c73484577b486413befc948bef0dd2049e1")
    meta, pop, _ = data.load_bundle(INPUT, Path("F:/face_datasets"))
    idx, cal = select_calibration(pop)
    quality = np.load(INPUT / "quality.npy", allow_pickle=False)[idx]
    require(len(pop) == 463341 and len(idx) == 168661 and meta["files"]["quality.npy"] == data.QUALITY,
            "unexpected population")
    return idx, cal, quality


def validate_scores(frames):
    _, cal, q = population()
    mask = cal.role.ne(GAL).to_numpy()
    for frame in frames.values():
        validate_frame(frame, cal[mask], q[mask])


def gate(frames, out=None):
    validate_scores(frames)
    checks = check_safety(frames, safety_reference())
    if out is not None:
        save(out / "safety_gate.json", checks)
    for name, result in checks.items():
        log(f"{name} {result}")
    require(all(x["passed"] for x in checks.values()), "STOP before fitting: safety mismatch")
    return checks


def file_seal(out, filename, files, **meta):
    save(out / filename, dict(at_kst=kst_now_iso(), files={f: sha(out / f) for f in files}, **meta))


def validate_seal(out, filename):
    body = read(out / filename)
    for rel, digest in body["files"].items():
        data.check(out / rel, digest)
    return body


def runtime():
    info = collect_runtime_environment(seed=8972, batch_size=BATCH)
    info["threadpools"] = threadpool_info()
    info["cuda_settings"] = dict(benchmark=torch.backends.cudnn.benchmark,
                                 deterministic=torch.backends.cudnn.deterministic,
                                 tf32=torch.backends.cudnn.allow_tf32)
    return info


def score(out, keep):
    start = time.monotonic()
    require(os.name == "nt" and torch.cuda.is_available()
            and torch.cuda.get_device_name(0) == "NVIDIA GeForce GTX 1080 Ti", "pinned CUDA device required")
    require(shutil.disk_usage(out).free > 2 * 2**30, "less than 2 GiB available")
    plan, files = pinned_inputs()
    idx, cal, q = population()
    pixels = np.load(CACHE / "pixels.npy", mmap_mode="r", allow_pickle=False)
    require(pixels.shape == (463341, 112, 112, 3) and pixels.dtype == np.uint8, "bad pixels")
    codec = PQCompressor.load(CODEC)
    require(codec.index.is_trained and codec.index.ntotal == 0 and codec.index.metric_type == faiss.METRIC_L2
            and (codec.index.d, codec.index.pq.M, codec.index.pq.nbits) == (1024, 64, 8), "wrong PQ index")
    sources = capture_sources(REPO, [REPO / "research" / f for f in SNAPSHOT], out, "ronbun")
    fx = capture_sources(FACEX, [FACEX / "fine-tune/modules/survface_clean_v3_controls.py"], out, "facex_zoo")
    require(fx["tracked_file_sha256"]["fine-tune/modules/survface_clean_v3_controls.py"]
            == read(CACHE / "receipt.json")["contract"]["face_geometry_sha256"], "geometry mismatch")
    settings = dict(arm=ARM, profiles=PROFILES, methods=METHODS, target_fpir=TARGETS, roles=COUNTS,
                    keep_raw_results=keep, batch_size=BATCH, original_slot_padding="zero_uint8",
                    quality_sha256=data.QUALITY, population_sha256=data.ROLES, score_source=OLD.name,
                    safety_gate="both profiles: exact IDs, order, float64 bits, winning ID and FIQA",
                    comparison="post-seal only; float64 bits and decisions; no tolerance",
                    fit_only=FIT, safety_only=SAFE, no_test_images=True, no_codebook_fit=True)
    save(out / "plan.json", dict(start_kst=kst_now_iso(), historical_files=files, settings=settings,
                                  historical_git=plan["audit"]["git"], model=plan["model"],
                                  runtime=runtime(), ronbun=sources, facex_zoo=fx,
                                  calibration_key_sha256=canonical_sha256(cal.image_id.tolist())))
    log("Pinned inputs verified. Starting calibration-only CUDA pass.")
    vectors, counts = extract(plan["model"], pixels, idx)
    counts["elapsed_through_cuda_s"] = time.monotonic() - start
    frames = {}
    output_files = ["plan.json", "safety_gate.json", "source_snapshot/ronbun.zip",
                    "source_snapshot/facex_zoo.zip", "HOW_TO_READ.md"]
    if keep:
        (out / "raw").mkdir()
        (out / "raw/.gitignore").write_text("*\n", encoding="utf-8")
        output_files.append("raw/.gitignore")
    for name, item in zip(PROFILES, [None, codec], strict=True):
        log(f"Scoring {name}: 107228 calibration probes vs 3000 templates")
        frame = scored(cal, vectors, q, item, "cal")
        frame = frame[["sample_id", "identity_id", "role", "is_mated", "score",
                       "winning_gallery_key", "fiqa_score"]]
        if keep:
            rel = f"raw/{name}.parquet"
            frame.to_parquet(out / rel, index=False, engine="pyarrow")
            output_files.append(rel)
            checked = pd.read_parquet(out / rel, engine="pyarrow")
            pd.testing.assert_frame_equal(frame, checked, check_exact=True)
            frame = checked
        frames[name] = frame
    gate(frames, out)
    for label, snapshot, repo in (("ronbun", sources, REPO), ("facex_zoo", fx, FACEX)):
        verify_sources(out, snapshot, label, live_repo=repo)
    counts["elapsed_through_gate_s"] = time.monotonic() - start
    file_seal(out, "SCORED.json", output_files, counts=counts, safety_passed=True)
    return frames


def restore(out):
    receipt = validate_seal(out, "SCORED.json")
    plan = read(out / "plan.json")
    require(receipt["safety_passed"] and plan["settings"]["keep_raw_results"], "no sealed scores")
    verify_sources(out, plan["ronbun"], "ronbun", live_repo=REPO)
    frames = {name: pd.read_parquet(out / f"raw/{name}.parquet", engine="pyarrow") for name in PROFILES}
    require(gate(frames) == read(out / "safety_gate.json"), "safety receipt changed")
    return frames


def fit_models(out, frames):
    # Both score paths pass the joint exact gate before this first optimizer call.
    validate_seal(out, "SCORED.json")
    checks = read(out / "safety_gate.json")
    require(set(checks) == set(PROFILES) and all(x["passed"] for x in checks.values()),
            "STOP before fitting: missing safety pass")
    models = []
    for name, space in PROFILES.items():
        cal = frames[name]
        # The historical API validates mated rows, then filters them out of BOTH fit and safety.
        labels = np.where(cal.role.eq(SAFE), "safety", "fit")
        for target in TARGETS:
            for method in METHODS:
                model = fit_continuous_threshold(cal, method=method, score_space=space,
                                                 target_fpir=target, partition_labels=labels)
                st = model.settings
                require(st["fit_non_mated_count"] == 33754 and st["safety_non_mated_count"] == 10929
                        and st["safety_target_met"] and st["optimizer_success"], "fit failed")
                models.append(dict(profile=name, target_fpir=target, method=method,
                                   model_uid=model.model_uid, model=model.as_dict()))
        log(f"Reconstructed {name}: 4 targets x 2 methods")
    save(out / "threshold_models.json", dict(
        status="reconstructed", original_model_identical_unproven=True,
        calibration_arm=ARM, historical_plan_sha256=PLAN_SHA, backbone_sha256=WEIGHT_SHA,
        pq64_sha256=CODEC_SHA, quality_sha256=data.QUALITY, split_sha256=data.ROLES,
        fit_population=COUNTS[FIT], safety_population=COUNTS[SAFE], threshold_models=models))
    save(out / "fit_runtime.json", runtime())
    file_seal(out, "FROZEN.json", ["SCORED.json", "threshold_models.json", "fit_runtime.json"],
              models=len(models), comparison_started=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("score", "fit", "run", "compare", "verify"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-raw-results", action=argparse.BooleanOptionalAction,
                        default=KEEP_RAW_RESULTS, help="Retain calibration scores. Disabling requires run.")
    args = parser.parse_args(argv)
    out, phase = args.out.resolve(), args.phase
    require(args.keep_raw_results or phase == "run", "use run to omit saved calibration scores")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    with threadpool_limits(4):
        if phase == "verify":
            from research.experiments.survface_b3_reconstruction_verify import verify
            verify(out)
            return
        with artifact_lock(out):
            if phase in ("score", "run"):
                out.mkdir(exist_ok=False)
                shutil.copyfile(GUIDE, out / "HOW_TO_READ.md")
            else:
                require((out / "SCORED.json").is_file(), "missing score seal")
            require(not (out / "COMPLETED.json").exists() and not (out / "FAILED.json").exists(),
                    "closed run: no overwrite")
            if phase == "fit":
                require(not (out / "threshold_models.json").exists(), "models already frozen")
            if phase == "compare":
                require((out / "FROZEN.json").is_file(), "cannot compare before model freeze")
            try:
                if phase in ("run", "score"):
                    frames = score(out, args.keep_raw_results)
                if phase in ("run", "fit"):
                    fit_models(out, restore(out) if phase == "fit" else frames)
                if phase in ("run", "compare"):
                    from research.experiments.survface_b3_reconstruction_verify import compare
                    compare(out)
                log(f"{phase} passed: {out}")
            except BaseException:
                if not (out / "COMPLETED.json").exists():
                    save(out / "FAILED.json", dict(phase=phase, at_kst=kst_now_iso(),
                                                    error=traceback.format_exc()))
                raise


if __name__ == "__main__":
    main()
