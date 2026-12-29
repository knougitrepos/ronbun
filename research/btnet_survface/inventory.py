"""Prove byte-level agreement between the roster, installed files and original ZIP.

Only SHA-256, file sizes and JPEG/PNG header fields are consumed. Nothing is
extracted, rendered or decoded into pixels, including for the official test.
"""

from __future__ import annotations

import hashlib
import os
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from .common import (
    FOLDERS,
    SOURCE_ROLE,
    TEST_ROOT,
    check_sha,
    hex_hash,
    ordinary,
    read_json,
    require,
    kst,
)
from .evidence import SUPPORT
from .ledger import EVALUATION, ImageRef

MAX_FILE = 2 * 1024 * 1024
READERS = 4


def jpeg_dimensions(raw: bytes) -> tuple[int, int]:
    """Consume JPEG marker lengths only, stopping at an 8-bit three-component SOF."""
    require(raw.startswith(b"\xff\xd8"), "Not a JPEG stream")
    i = 2
    while i + 4 <= len(raw):
        require(raw[i] == 255, "Invalid marker start")
        while i < len(raw) and raw[i] == 255:
            i += 1
        require(i + 3 <= len(raw), "Truncated marker")
        code = raw[i]
        size = int.from_bytes(raw[i + 1 : i + 3], "big")
        require(
            code not in {0, 0xDA, 0xD9} and size >= 2 and i + 1 + size <= len(raw),
            "No valid frame header before image data",
        )
        if code in {0xC0, 0xC1, 0xC2}:
            require(size == 17 and raw[i + 3] == 8 and raw[i + 8] == 3, "Unexpected JPEG components")
            return int.from_bytes(raw[i + 6 : i + 8], "big"), int.from_bytes(raw[i + 4 : i + 6], "big")
        i += 1 + size
    raise ValueError("Missing JPEG SOF")


def image_header(raw: bytes) -> tuple[int, int, str]:
    """A .jpg suffix does not guarantee the container. Do not decode or transcode."""
    if raw.startswith(b"\xff\xd8"):
        return *jpeg_dimensions(raw), "JPEG"
    require(raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) >= 33, "Unknown or truncated image")
    require(
        raw[8:16] == b"\x00\x00\x00\rIHDR" and raw[24:28] == b"\x08\x02\x00\x00" and raw[28] in (0, 1),
        "Expected truecolor 8-bit PNG IHDR",
    )
    require(zlib.crc32(raw[12:29]) == int.from_bytes(raw[29:33], "big"), "PNG header CRC")
    return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big"), "PNG"


def _inventory(base: Path, rows: dict[str, ImageRef]) -> list[str]:
    for root in (base, base / "training_set", base / TEST_ROOT):
        require(ordinary(root.lstat(), directory=True), "Unexpected dataset root type")
    names, dirs = [], []
    with os.scandir(base / "training_set") as it:
        for entry in it:
            require(
                entry.name.isdecimal() and ordinary(entry.stat(follow_symlinks=False), directory=True),
                "Invalid training directory",
            )
            dirs.append("training_set/" + entry.name)
    require(len(dirs) == 5319, "Number of training directories")
    dirs += [TEST_ROOT + "/" + d for d in FOLDERS.values()]
    for folder in sorted(dirs):
        path = base / folder
        require(ordinary(path.lstat(), directory=True), "Invalid data folder")
        with os.scandir(path) as it:
            for entry in it:
                meta = entry.stat(follow_symlinks=False)
                key = folder + "/" + entry.name
                require(
                    ordinary(meta, directory=False) and 0 < meta.st_size <= MAX_FILE and key in rows,
                    "Unexpected file or entry in the identification data",
                )
                names.append(key)
    require(len(names) == len(rows) and set(names) == rows.keys(), "Disk vs ledger coverage")
    return sorted(names)


def _disk_file(base: str, row: ImageRef) -> tuple[str, int, int, int, str]:
    with open(base + "/" + row.path, "rb") as stream:
        before = os.fstat(stream.fileno())
        raw = stream.read(before.st_size)
        after = os.fstat(stream.fileno())
    require(
        ordinary(before, directory=False)
        and len(raw) == before.st_size == after.st_size
        and before.st_mtime_ns == after.st_mtime_ns,
        "Image changed during hashing",
    )
    digest = hex_hash(raw)
    require(digest == row.digest, f"Image SHA-256 differs at {row.uid}")
    w, h, kind = image_header(raw)
    return digest, len(raw), w, h, kind


def _disk(base: Path, rows: dict[str, ImageRef], names: list[str], stage) -> dict:
    digest, total = hashlib.sha256(), 0

    def batch(paths):
        return [_disk_file(str(base), rows[path]) for path in paths]

    # Bounded chunks, no directory watchers or long-lived background tasks.
    with ThreadPoolExecutor(max_workers=READERS) as workers:
        for start in range(0, len(names), 65536):
            here = names[start : start + 65536]
            chunks = [here[i : i + 128] for i in range(0, len(here), 128)]
            for keys, values in zip(chunks, workers.map(batch, chunks), strict=True):
                for path, (checksum, size, w, h, kind) in zip(keys, values, strict=True):
                    ref = rows[path]
                    ref.width, ref.height, ref.container = w, h, kind
                    _ = ref.route
                    total += size
                    digest.update(f"{path}\t{checksum}\n".encode())
            stage(
                f"disk_{start + len(here):06d}",
                dict(files_through=start + len(here), cumulative_sha256=digest.hexdigest(), at=kst()),
            )
    return dict(
        rows=len(names),
        bytes=total,
        sorted_path_and_sha256=digest.hexdigest(),
        workers=READERS,
        encoding="UTF-8 POSIX relative path TAB lowercase SHA256 LF",
    )


def _archive(base: Path, path: Path, rows: dict, disk: dict) -> dict:
    prefix = base.name + "/"
    folders = ("training_set/", TEST_ROOT + "/")
    extras = {"readme.txt"}
    for root in (EVALUATION, TEST_ROOT):
        extras.update(f"{root}/{s}_img_ID_pairs.mat" for s in ("gallery", "mated_probe"))
    count, total, digest = 0, 0, hashlib.sha256()
    with ZipFile(path) as archive:
        members = {}
        for item in archive.infolist():
            if item.is_dir() or not item.filename.startswith(prefix):
                continue
            key = item.filename[len(prefix) :]
            if key in extras:
                require(archive.read(item) == (base / key).read_bytes(), "Installed MAT/readme vs ZIP")
                extras.remove(key)
            elif key.startswith(folders):
                require(
                    key in rows and key not in members and 0 < item.file_size <= MAX_FILE,
                    "Unexpected or repeated ZIP image",
                )
                members[key] = item
        require(not extras and members.keys() == rows.keys(), "ZIP roster mismatch")
        for key in sorted(members):
            # ZipFile verifies CRC for each complete member read.
            raw = archive.read(members[key])
            value = hex_hash(raw)
            require(value == rows[key].digest, f"ZIP checksum differs at {rows[key].uid}")
            digest.update(f"{key}\t{value}\n".encode())
            total += len(raw)
            count += 1
    require(
        total == disk["bytes"]
        and count == disk["rows"]
        and digest.hexdigest() == disk["sorted_path_and_sha256"],
        "ZIP vs installed content",
    )
    return dict(
        rows=count,
        bytes=total,
        sorted_path_and_sha256=digest.hexdigest(),
        metadata_matches=5,
        verification_1_to_1_members_read=0,
    )


def inventory(cfg: dict, rows: dict[str, ImageRef], stage) -> dict:
    base = Path(cfg["roots"]["dataset"])
    path = base.with_name("QMUL-SurvFace-v1.zip")
    pin = check_sha(path, cfg["sha256"]["dataset_zip"])
    names = _inventory(base, rows)
    disk = _disk(base, rows, names, stage)
    stage("disk", disk)
    zipped = _archive(base, path, rows, disk)
    check_sha(path, pin)
    hist = defaultdict(Counter)
    for ref in rows.values():
        hist[ref.origin][str(ref.route)] += 1
    prior = read_json(SUPPORT / "survface_fr_20261222_v1/branch.json")
    expected = {SOURCE_ROLE[name]: v for name, v in prior["counts_by_role"].items()}
    require(dict(hist) == expected and prior["source_zip_sha256"] == pin, "Origin branch counts drift")
    return dict(
        disk=disk,
        archive=zipped,
        zip_sha256=pin,
        ledger_verified=len(rows),
        mismatches=0,
        source_branch_counts=hist,
        min_side_max=min(max(r.width, r.height) for r in rows.values()),
        max_side_max=max(max(r.width, r.height) for r in rows.values()),
        image_headers="8-bit JPEG (3 components) or truecolor PNG IHDR. No decoding.",
        container_counts=dict(Counter(r.container for r in rows.values())),
        images_decoded=0,
        checkpoint_loads=0,
        score_values_read=0,
    )
