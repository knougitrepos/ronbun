"""Portable, FR-independent SurvFace protocol, image ledger and CR-FIQA inputs."""
from collections import Counter
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import pandas as pd
import torch

from research.experiments.facex_inputs import ImageReader, write_json
from research.experiments.survface_b3_provenance import kst_now_iso
from research.fiqa.cr_fiqa import infer_cr_fiqa_scores, load_cr_fiqa
from research.runtime.hashing import sha256_file as sha
from research.runtime.storage import artifact_lock

SCHEMA = "survface-b3-inputs-v1"
ROLE_FILE = "protocols/shared_v1/9aeb13b96df3ae0e1912/roles.csv"
ROLES = "be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c"
LEDGER = "0c5025ee9aa1d0df61f09794376041729392c78a79c6678feabb5a92b33258c1"
QUALITY = "4222e03f578eb87d69517529d2103b27b29ef8553e2b734ec47bdcd552e2b1f6"
CR_FIQA = "5fca24736e4f8df5fbfc0f31ca533fbcca5eb119e2bad8fff751fe72c4c4d0fd"
FILES = ("population.csv", "image_hashes.jsonl", "quality.npy")
FIQA = dict(variant="L", checkpoint_sha256=CR_FIQA, batch_size=16,
            preprocessing="RGB bicubic 112x112 full crop", output="raw_logit")


def check(path, digest):
    if not path.is_file() or sha(path) != digest:
        raise ValueError(f"Missing or changed artifact: {path}")


def population(folder, root):
    check(folder / "population.csv", ROLES)
    pop = pd.read_csv(folder / "population.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    base = root.resolve() / "QMUL-SurvFace"
    pop["image_path"] = [str(base / name) for name in pop.image_path]
    return pop


def generate(folder, root, checkpoint):
    if checkpoint is None or not torch.cuda.is_available():
        raise RuntimeError("Raw FIQA generation requires --fiqa-checkpoint and CUDA")
    check(checkpoint, CR_FIQA)
    pop = population(folder, root)
    reader = ImageReader(root, interpolation="bicubic")
    model, _ = load_cr_fiqa(checkpoint, variant="L", device="cuda")
    quality = np.empty(len(pop), dtype=np.float32)
    try:
        with (folder / "image_hashes.jsonl").open("w", encoding="utf-8", newline="\r\n") as ledger:
            for start in range(0, len(pop), FIQA["batch_size"]):
                part = pop.iloc[start:start + FIQA["batch_size"]]
                decoded = [reader.read(path) for path in part.image_path]
                images = np.stack([pixels for pixels, _ in decoded])
                quality[start:start + len(part)] = infer_cr_fiqa_scores(
                    model, images, batch_size=FIQA["batch_size"], device="cuda")
                for uid, (_, digest) in zip(part.image_id, decoded, strict=True):
                    ledger.write(json.dumps(dict(image_id=str(uid), sha256=digest)) + "\n")
    finally:
        reader.close()
    check(folder / "image_hashes.jsonl", LEDGER)
    np.save(folder / "quality.npy", quality, allow_pickle=False)
    return dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, quality_matches_reference=sha(folder / "quality.npy") == QUALITY)


def load_bundle(folder, root):
    manifest = folder / "manifest.json"
    check(manifest, (folder / "COMPLETED").read_text().strip())
    meta = json.loads(manifest.read_bytes())
    if (meta["schema"] != SCHEMA or meta["status"] != "completed"
            or meta["mode"] not in ("migrate", "generate") or meta["fiqa"] != FIQA):
        raise ValueError("Unexpected SurvFace input contract")
    for name in FILES:
        check(folder / name, meta["files"][name])
    check(folder / "image_hashes.jsonl", LEDGER)
    if meta["mode"] == "migrate":
        check(folder / "quality.npy", QUALITY)
    pop = population(folder, root)
    with (folder / "image_hashes.jsonl").open(encoding="utf-8") as stream:
        ledger = [json.loads(line) for line in stream]
    q = np.load(folder / "quality.npy", allow_pickle=False)
    if (not pop.image_id.is_unique or [item["image_id"] for item in ledger] != pop.image_id.tolist()
            or q.shape != (len(pop),) or q.dtype != np.float32 or not np.isfinite(q).all()):
        raise ValueError("Invalid shared CR-FIQA values or image ledger order")
    return meta, pop, ledger


def prepare_bundle(folder, root, mode, *, cache=None, checkpoint=None):
    if mode not in ("migrate", "generate"):
        raise ValueError("Select migrate or generate")
    source = root / "QMUL-SurvFace" / ROLE_FILE
    check(source, ROLES)
    with artifact_lock(folder):
        if folder.exists():
            raise FileExistsError(folder)
        if shutil.disk_usage(folder.parent).free < 256 * 2**20:
            raise OSError("Need 256 MiB for the input bundle")
        with TemporaryDirectory(dir=folder.parent) as tmp:
            work = Path(tmp) / "inputs"
            work.mkdir()
            shutil.copyfile(source, work / "population.csv")
            if mode == "migrate":
                if cache is None or not (cache / "COMPLETED").is_file():
                    raise ValueError("Supply a completed quality cache via --quality-cache")
                previous = json.loads((cache / "manifest.json").read_bytes())
                if previous["status"] != "completed":
                    raise ValueError("Incomplete quality cache")
                for name, digest in (("image_hashes.jsonl", LEDGER), ("quality.npy", QUALITY)):
                    if previous["files"][name] != digest:
                        raise ValueError("Wrong quality cache")
                    check(cache / name, digest)
                    shutil.copyfile(cache / name, work / name)
                origin = dict(source_manifest_sha256=sha(cache / "manifest.json"))
            else:
                origin = generate(work, root, checkpoint)
            files = {name: sha(work / name) for name in FILES}
            write_json(work / "manifest.json", dict(schema=SCHEMA, status="completed", mode=mode,
                       files=files, fiqa=FIQA, origin=origin, protocol=ROLE_FILE, code_sha256=sha(Path(__file__))))
            (work / "COMPLETED").write_text(sha(work / "manifest.json"), encoding="ascii")
            load_bundle(work, root)
            work.rename(folder)
    print("Verified independent inputs", folder)


def verify_all_images(
    folder: Path,
    root: Path,
    *,
    progress_every: int = 5000,
    max_errors: int = 100,
    report_path: Path | None = None,
    stream=None,
    check_decode: bool = False,
) -> dict:
    """Standalone full SHA-256 and corruption check for SurvFace raw images."""
    if max_errors < 0 or progress_every < 0:
        raise ValueError("max_errors and progress_every must be nonnegative")
    if report_path is not None and Path(report_path).exists():
        raise FileExistsError(f"Verification report already exists: {report_path}")
    out_stream = sys.stdout if stream is None else stream
    folder = Path(folder).resolve()
    root = Path(root).resolve()
    meta, pop, ledger = load_bundle(folder, root)
    expected_total = int(len(pop))
    errors: list[dict] = []
    errors_by_reason: Counter[str] = Counter()
    processed = 0
    verified = 0
    started = time.monotonic()

    def record_error(index: int, image_id: str, role: str, path_str: str, reason: str,
                     expected_sha: str, actual_sha: str | None) -> None:
        errors_by_reason[reason] += 1
        if len(errors) < max_errors:
            errors.append(dict(
                index=index,
                image_id=image_id,
                role=role,
                path=path_str,
                reason=reason,
                expected_sha256=expected_sha,
                actual_sha256=actual_sha,
            ))

    for index, (row, entry) in enumerate(zip(pop.itertuples(index=False), ledger, strict=True)):
        processed += 1
        path = Path(row.image_path)
        image_id = str(row.image_id)
        role = str(getattr(row, "role", ""))
        expected_sha = str(entry["sha256"])
        if not path.is_file():
            record_error(index, image_id, role, path.as_posix(), "missing", expected_sha, None)
        else:
            try:
                blob = path.read_bytes()
            except OSError:
                record_error(index, image_id, role, path.as_posix(), "read_error", expected_sha, None)
            else:
                if not blob:
                    record_error(index, image_id, role, path.as_posix(), "empty_file", expected_sha, None)
                else:
                    actual_sha = hashlib.sha256(blob).hexdigest()
                    if actual_sha != expected_sha:
                        record_error(index, image_id, role, path.as_posix(), "hash_mismatch", expected_sha, actual_sha)
                    elif check_decode:
                        try:
                            decoded = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
                        except cv2.error:
                            decoded = None
                        if decoded is None:
                            record_error(index, image_id, role, path.as_posix(), "decode_error", expected_sha, actual_sha)
                        else:
                            verified += 1
                    else:
                        verified += 1

        if progress_every > 0 and (processed % progress_every == 0 or processed == expected_total):
            elapsed = max(time.monotonic() - started, 1e-9)
            rate = processed / elapsed
            remaining = max(expected_total - processed, 0)
            eta = remaining / rate if rate > 0 else 0.0
            pct = 100.0 * processed / max(expected_total, 1)
            print(
                f"[verify-images] {processed}/{expected_total} ({pct:.2f}%) | "
                f"{rate:.1f} img/s | ETA {eta:.1f}s | errors={sum(errors_by_reason.values())}",
                file=out_stream,
                flush=True,
            )

    elapsed = max(time.monotonic() - started, 1e-9)
    error_count = int(sum(errors_by_reason.values()))
    passed = processed == expected_total and error_count == 0
    summary = dict(
        schema="survface-image-verification-v1",
        status="passed" if passed else "failed",
        full_verification_completed=bool(passed),
        expected_images=expected_total,
        processed_images=processed,
        verified_images=verified,
        error_count=error_count,
        errors_by_reason=dict(errors_by_reason),
        errors=errors,
        errors_truncated=error_count > len(errors),
        elapsed_seconds=round(elapsed, 4),
        images_per_second=round(processed / elapsed, 2),
        input_manifest_sha256=sha(folder / "manifest.json"),
        input_mode=meta["mode"],
        check_decode=bool(check_decode),
        recorded_at_kst=kst_now_iso(),
    )
    if report_path is not None:
        write_json(Path(report_path), summary)
    return summary
