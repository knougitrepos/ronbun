"""Publish immutable ArcFace-aligned LFW/RFW inputs for FaceX pair evaluation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import partial
import hashlib
from itertools import islice
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import mkdtemp

import cv2
import numpy as np
import pandas as pd

from research.datasets.rfw import build_rfw_verification_bundle
from research.datasets.shared_storage import verify_bundle
from research.protocols.facex_handoff import load_pair_dataset
from research.runtime.hashing import sha256_file
from research.runtime.storage import artifact_lock


TEMPLATE = np.array([
    (38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
    (41.5493, 92.3655), (70.7299, 92.2041),
], dtype=np.float64)
POLICIES = {"lfw": "pfld_center144_five_point_arc112_v1", "rfw": "rfw_official_five_point_arc112_v1"}
COUNTS = {"lfw": 13_233, "rfw": 40_607}
SOURCE_SIZES = {"lfw": 250, "rfw": 400}
LFW_IMAGES = "LFW/lfw-deepfunneled/lfw-deepfunneled"
RFW_ARCHIVE = "RFW/images/test.tar.gz"
# Source archive recorded by the original RFW protocol derivation.
RFW_ARCHIVE_SHA256 = "2ec1875599d01888431be83fe51ed9614188a026539fb970653081ca0fbf3e39"
RFW_COORDINATES = [f"{point}_{axis}" for point in (
    "left_eye", "right_eye", "nose", "left_mouth", "right_mouth",
) for axis in ("x", "y")]
SCHEMA = "pair-alignment-arc112-v1"
NAMESPACE = "shared_v1_arc112"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class SourcePlan:
    dataset: str
    root: Path
    columns: list[str]
    rows: list[dict[str, str]]
    output_names: list[str]
    hashes: dict[str, str]
    pairs_file: Path
    pairs: pd.DataFrame
    landmarks: dict[str, np.ndarray] | None

    @property
    def destination(self) -> Path:
        return self.pairs_file.parent.with_name(NAMESPACE)


def similarity_matrix(points: np.ndarray) -> np.ndarray:
    """Least-squares rotation, uniform scale and translation, with no reflection."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Expected five finite 2D landmarks")
    source = points - points.mean(axis=0)
    target = TEMPLATE - TEMPLATE.mean(axis=0)
    energy = np.square(source).sum()
    if energy <= 0 or np.linalg.norm(points[0] - points[1]) <= 0:
        raise ValueError("Degenerate landmarks")
    # Same fit used by FaceX-Zoo's TinyFace 5-point alignment.
    a = (source * target).sum() / energy
    b = (source[:, 0] * target[:, 1] - source[:, 1] * target[:, 0]).sum() / energy
    if not np.isfinite([a, b]).all() or np.hypot(a, b) <= np.finfo(float).eps:
        raise ValueError("Degenerate similarity transform")
    rotation_scale = np.array([[a, -b], [b, a]])
    return np.column_stack((rotation_scale, TEMPLATE.mean(axis=0) - rotation_scale @ points.mean(axis=0)))


def align_bgr(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _read_manifest(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    required = {"image_id", "identity_id", "image_path"}
    if not columns or len(set(columns)) != len(columns) or not required <= set(columns):
        raise ValueError(f"Invalid image manifest columns: {path}")
    if any(None in row or None in row.values() or not all(row[k].strip() for k in required) for row in rows):
        raise ValueError(f"Invalid image manifest row: {path}")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image IDs: {path}")
    return columns, rows


def _snapshot(directory: Path) -> dict[str, str]:
    return {path.name: sha256_file(path) for path in sorted(directory.iterdir()) if path.is_file()}


def _output_name(dataset: str, row: dict[str, str]) -> str:
    raw = row["image_path"]
    if dataset == "lfw":
        relative = PurePosixPath(raw).relative_to(LFW_IMAGES)
    else:
        member = row["archive_member"]
        if raw != f"tar://{RFW_ARCHIVE}#{member}":
            raise ValueError(f"RFW path does not match its official archive member: {raw}")
        relative = PurePosixPath(member).relative_to("test/data")
    if relative.suffix.lower() != ".jpg" or any(p == ".." or "\\" in p or ":" in p for p in relative.parts):
        raise ValueError(f"Invalid source JPEG path: {raw}")
    return (PurePosixPath("images") / relative).with_suffix(".png").as_posix()


def _pair_table(root: Path, manifest: Path, pairs_file: Path, dataset: str) -> pd.DataFrame:
    _, pairs = load_pair_dataset(root, {"image_root": root, "image_manifest": manifest, "pairs_file": pairs_file}, dataset)
    return pairs


def _load_source(root: Path, dataset: str) -> SourcePlan:
    directory = root / dataset.upper() / "protocols/shared_v1"
    verify_bundle(directory)
    hashes = _snapshot(directory)
    manifest = directory / "image_manifest.csv"
    columns, rows = _read_manifest(manifest)
    if len(rows) != COUNTS[dataset]:
        raise ValueError(f"Expected {COUNTS[dataset]} {dataset.upper()} images, found {len(rows)}")
    names = [_output_name(dataset, row) for row in rows]
    if len({name.casefold() for name in names}) != len(rows):
        raise ValueError(f"Duplicate output PNG paths for {dataset}")
    pairs_file = directory / ("pairs.txt" if dataset == "lfw" else "pair_protocol.csv")
    pairs = _pair_table(root, manifest, pairs_file, dataset)
    landmarks = None
    if dataset == "rfw":
        official = build_rfw_verification_bundle(root / RFW_ARCHIVE, root, strict_official=True)
        if official.summary["source_archive_sha256"].lower() != RFW_ARCHIVE_SHA256:
            raise ValueError("RFW archive differs from the original protocol's recorded SHA-256")
        if columns != list(official.manifest) or rows != official.manifest.astype(str).to_dict("records"):
            raise ValueError("RFW shared manifest differs from the official image mapping")
        shared_pairs = pd.read_csv(pairs_file, dtype=str, keep_default_na=False)
        if not shared_pairs.equals(official.pairs.astype(str)):
            raise ValueError("RFW shared pairs differ from the official pair order, endpoints or labels")
        points = official.landmarks[RFW_COORDINATES].to_numpy().reshape(-1, 5, 2)
        landmarks = dict(zip(official.landmarks["image_id"], points, strict=True))
        if landmarks.keys() != {row["image_id"] for row in rows}:
            raise ValueError("RFW official landmark and image IDs differ")
    return SourcePlan(dataset, root, columns, rows, names, hashes, pairs_file, pairs, landmarks)


def _source_bytes(plan: SourcePlan):
    """Yield each original's bytes with its manifest row index; stream RFW once."""
    if plan.dataset == "lfw":
        image_root = (plan.root / LFW_IMAGES).resolve()
        for index, row in enumerate(plan.rows):
            path = (plan.root / row["image_path"]).resolve()
            if not path.is_relative_to(image_root):
                raise ValueError(f"LFW JPEG escapes the original image directory: {path}")
            yield index, path.read_bytes()
        return
    members = {row["archive_member"]: i for i, row in enumerate(plan.rows)}
    seen = set()
    with tarfile.open(plan.root / RFW_ARCHIVE, "r|gz", bufsize=1024 * 1024) as archive:
        for member in archive:
            if member.name not in members:
                continue
            index = members[member.name]
            if index in seen or not member.isfile():
                raise ValueError(f"RFW source member is duplicate or not a file: {member.name}")
            with archive.extractfile(member) as stream:
                payload = stream.read()
            seen.add(index)
            yield index, payload
    if len(seen) != len(plan.rows):
        raise ValueError(f"RFW archive is missing {len(plan.rows) - len(seen)} manifest images")


def _decode(payload: bytes, side: int, image_id: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (side, side, 3):
        raise ValueError(f"Expected a decodable {side}×{side} color image: {image_id}")
    return image


def _new_rows(plan: SourcePlan) -> list[dict[str, str]]:
    prefix = plan.destination.relative_to(plan.root).as_posix()
    return [dict(row, image_path=f"{prefix}/{name}") for row, name in zip(plan.rows, plan.output_names, strict=True)]


def _render(plan: SourcePlan, stage: Path, predict=None, batch_size: int = 64) -> None:
    records = [None] * len(plan.rows)
    source = _source_bytes(plan)
    completed = 0
    while batch := list(islice(source, batch_size)):
        ids = [plan.rows[index]["image_id"] for index, _ in batch]
        pixels = [_decode(raw, SOURCE_SIZES[plan.dataset], image_id) for (_, raw), image_id in zip(batch, ids)]
        points = [plan.landmarks[image_id] for image_id in ids] if plan.landmarks is not None else predict(pixels)
        for (index, raw), image_id, image, landmarks in zip(batch, ids, pixels, points, strict=True):
            matrix = similarity_matrix(landmarks)
            aligned = align_bgr(image, matrix)
            ok, encoded = cv2.imencode(".png", aligned, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                raise ValueError(f"Could not encode PNG: {image_id}")
            png = encoded.tobytes()
            path = stage / plan.output_names[index]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(png)
            records[index] = dict(image_id=image_id, source_path=plan.rows[index]["image_path"],
                                  source_sha256=hashlib.sha256(raw).hexdigest(), landmarks=landmarks.tolist(),
                                  matrix=matrix.tolist(), output_sha256=hashlib.sha256(png).hexdigest())
        completed += len(batch)
        if completed % 2048 == 0 or completed == len(plan.rows):
            print(f"{plan.dataset}: wrote {completed}/{len(plan.rows)} PNGs", flush=True)
    if any(record is None for record in records):
        raise ValueError("Missing rendered images")
    with (stage / "image_manifest.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, plan.columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_new_rows(plan))
    with (stage / "alignment_manifest.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def _eye_summary(values: np.ndarray) -> dict[str, float]:
    return dict(zip(("min", "p05", "median", "p95", "max"), np.quantile(values, (0, .05, .5, .95, 1)).tolist()))


def _validate_pixels(plan: SourcePlan, directory: Path) -> dict:
    manifest = directory / "image_manifest.csv"
    columns, rows = _read_manifest(manifest)
    if columns != plan.columns or rows != _new_rows(plan):
        raise ValueError("Aligned manifest changes fields, order, IDs or paths outside the alignment plan")
    if not _pair_table(plan.root, manifest, plan.pairs_file, plan.dataset).equals(plan.pairs):
        raise ValueError("Aligned pair mapping differs from the original pair mapping")
    expected = set(plan.output_names)
    actual = {p.relative_to(directory).as_posix() for p in (directory / "images").rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError(f"PNG file set mismatch: {len(expected - actual)} missing, {len(actual - expected)} extra")
    with (directory / "alignment_manifest.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != len(rows):
        raise ValueError("Alignment ledger must contain one entry per manifest row")
    side = SOURCE_SIZES[plan.dataset]
    eyes = np.empty((len(rows), 2))
    for checked, (index, raw) in enumerate(_source_bytes(plan), 1):
        record = records[index]
        image_id = rows[index]["image_id"]
        if (record["image_id"] != image_id or record["source_path"] != plan.rows[index]["image_path"]
                or hashlib.sha256(raw).hexdigest() != record["source_sha256"]):
            raise ValueError(f"Original image ID, location or SHA-256 mismatch: {image_id}")
        landmarks = np.asarray(record["landmarks"], dtype=np.float64)
        if plan.landmarks is not None and not np.array_equal(landmarks, plan.landmarks[image_id]):
            raise ValueError(f"RFW landmarks differ from the official source: {image_id}")
        if np.any(landmarks < 0) or np.any(landmarks >= side):
            raise ValueError(f"Landmarks outside the original image: {image_id}")
        matrix = np.asarray(record["matrix"], dtype=np.float64)
        if matrix.shape != (2, 3) or not np.allclose(matrix, similarity_matrix(landmarks), rtol=0, atol=1e-12):
            raise ValueError(f"Recorded affine matrix differs from the five-point fit: {image_id}")
        png = (directory / plan.output_names[index]).read_bytes()
        if not png.startswith(PNG_SIGNATURE) or hashlib.sha256(png).hexdigest() != record["output_sha256"]:
            raise ValueError(f"PNG format or SHA-256 mismatch: {image_id}")
        aligned = _decode(png, 112, image_id)
        if not np.array_equal(aligned, align_bgr(_decode(raw, side, image_id), matrix)):
            raise ValueError(f"PNG pixels differ from the lossless warp: {image_id}")
        eye_delta = landmarks[1] - landmarks[0]
        eyes[index] = np.linalg.norm(eye_delta) * 112 / side, np.linalg.norm(matrix[:, :2] @ eye_delta)
        if checked % 8192 == 0 or checked == len(rows):
            print(f"{plan.dataset}: verified raw bytes and PNG pixels for {checked}/{len(rows)}", flush=True)
    if _snapshot(plan.pairs_file.parent) != plan.hashes:
        raise ValueError("Original shared_v1 files changed during alignment")
    if plan.dataset == "rfw" and sha256_file(plan.root / RFW_ARCHIVE) != RFW_ARCHIVE_SHA256:
        raise ValueError("Original RFW archive changed during alignment")
    return {
        "expected_images": len(rows), "verified_images": len(rows), "failed": 0, "missing": 0,
        "source_sha256_matches": len(rows), "lossless_png_matches": len(rows),
        "pairs": len(plan.pairs), "pair_endpoint_matches": 2 * len(plan.pairs),
        "pairs_by_group": {str(k): int(v) for k, v in plan.pairs["group"].value_counts(sort=False).items()},
        "target_eye_distance_px": float(np.linalg.norm(TEMPLATE[1] - TEMPLATE[0])),
        "whole_image_resize_eye_distance_px": _eye_summary(eyes[:, 0]),
        "aligned_eye_distance_px": _eye_summary(eyes[:, 1]),
    }


def _output_hashes(directory: Path) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in ("image_manifest.csv", "alignment_manifest.jsonl")}


def _verify_completed(plan: SourcePlan) -> Path:
    out = plan.destination
    report = out / "report.json"
    payload = json.loads(report.read_bytes())
    if ((out / "COMPLETED").read_text(encoding="ascii").strip() != sha256_file(report)
            or payload["schema"] != SCHEMA or payload["status"] != "completed"
            or payload["dataset"] != plan.dataset or payload["policy"] != POLICIES[plan.dataset]
            or payload["source_shared_v1_sha256"] != plan.hashes or payload["files"] != _output_hashes(out)):
        raise ValueError(f"Completed alignment bundle provenance mismatch: {out}")
    if payload["validation"] != _validate_pixels(plan, out):
        raise ValueError(f"Completed alignment validation summary mismatch: {out}")
    return out


def prepare(dataset: str, root: Path, *, checkpoint: Path | None = None, verify_only: bool = False) -> Path:
    root = root.resolve(strict=True)
    plan = _load_source(root, dataset)
    out = plan.destination
    if out.parent.resolve() != out.parent or out.resolve() != out:
        raise ValueError(f"Alignment output must stay in its named dataset directory: {out}")
    cv2.setNumThreads(1)
    if verify_only or out.exists():
        return _verify_completed(plan)
    # An uncompressed 112×112 color image plus ledger/checksum overhead per row.
    if shutil.disk_usage(out.parent).free < len(plan.rows) * (112 * 112 * 3 + 4096):
        raise OSError(f"Insufficient output storage for {out}")
    provenance = {"opencv": cv2.__version__, "numpy": np.__version__, "device": "CPU"}
    code = {Path(__file__).name: sha256_file(Path(__file__))}
    predict = None
    if dataset == "lfw":
        import torch
        from research.datasets import pfld106

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this LFW PFLD preparation")
        checkpoint = (checkpoint or pfld106.DEFAULT_CHECKPOINT).resolve(strict=True)
        model = pfld106.load_pfld(checkpoint, "cuda")
        predict = partial(pfld106.lfw_five_points, model)
        provenance.update(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                          batch_size=64, pfld_checkpoint=str(checkpoint), pfld_sha256=pfld106.CHECKPOINT_SHA256,
                          patch_xyxy=[53, 53, 197, 197], landmark_indices=list(pfld106.LANDMARK_INDICES))
        code[Path(pfld106.__file__).name] = sha256_file(pfld106.__file__)
    else:
        provenance.update(rfw_archive=RFW_ARCHIVE, rfw_archive_sha256=RFW_ARCHIVE_SHA256,
                          official_landmark_members="test/txts/<group>/<group>_lmk.txt")
    with artifact_lock(out):
        if out.exists():
            return _verify_completed(plan)
        stage = Path(mkdtemp(prefix=out.name + ".", suffix=".partial", dir=out.parent)).resolve()
        if stage.parent != out.parent:
            raise ValueError(f"Alignment staging directory escaped its dataset: {stage}")
        print(f"{dataset}: preparing {stage}", flush=True)
        _render(plan, stage, predict)
        validation = _validate_pixels(plan, stage)
        report = dict(schema=SCHEMA, status="completed", dataset=dataset, policy=POLICIES[dataset],
                      created_at=datetime.now(timezone(timedelta(hours=9))).isoformat(),
                      source_shared_v1_sha256=plan.hashes, implementation_sha256=code, provenance=provenance,
                      input_contract=dict(size=[112, 112], template=TEMPLATE.tolist(), transform="similarity_no_reflection",
                                          interpolation="INTER_CUBIC", border_mode="BORDER_CONSTANT", border_value=0,
                                          encoding="lossless PNG"),
                      validation=validation, files=_output_hashes(stage))
        report_path = stage / "report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "COMPLETED").write_text(sha256_file(report_path) + "\n", encoding="ascii")
        stage.rename(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=POLICIES)
    parser.add_argument("--dataset-root", type=Path, default=Path("F:/face_datasets"))
    parser.add_argument("--pfld-checkpoint", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    directory = prepare(args.dataset, args.dataset_root, checkpoint=args.pfld_checkpoint, verify_only=args.verify_only)
    print(f"{directory} report_sha256={sha256_file(directory / 'report.json')}")


if __name__ == "__main__":
    main()
