"""Narrow file and provenance contracts, shared by the metadata job and verifier."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/btnet_survface_v1.json"
CONFIG_SHA = "a9e2543ece8cff8945092e095f2f648efda8f2b67b3679da09e964b5b78f21e8"
SEED = 8972
BRANCHES = (112, 28, 14, 7)
DEVELOPMENT = ("P", "Gd", "Kd", "fit", "safety")
OFFICIAL = ("G", "K", "U")
QUARANTINE = "quarantine"
SOURCE_ROLE = {
    "pq_development": "P",
    "calibration_gallery": "Gd",
    "calibration_registered_probe": "Kd",
    "calibration_fit": "fit",
    "calibration_safety": "safety",
    "test_gallery": "G",
    "test_registered_probe": "K",
    "test_unknown_probe": "U",
}
TEST_ROOT = "Face_Identification_Test_Set"
FOLDERS = {"G": "gallery", "K": "mated_probe", "U": "unmated_probe"}
SAFE_NAME = re.compile(r"[a-zA-Z0-9_.-]+")


class ContractError(ValueError):
    """A predeclared input or invariant failed. Never skip the affected row."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def kst() -> str:
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="milliseconds")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def hex_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_sha(path: Path, expected: str) -> str:
    actual = sha(path)
    require(actual == expected, f"SHA-256 mismatch for {path}")
    return actual


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def config() -> dict:
    raw = CONFIG.read_bytes()
    require(hex_hash(raw) == CONFIG_SHA, "Locked G2 configuration changed")
    return json.loads(raw)


def dump_json(path: Path, data: Any) -> None:
    raw = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
    with path.open("xb") as stream:
        stream.write((raw + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def contained(base: Path, relative: str) -> Path:
    parts = relative.split("/")
    require(
        bool(parts)
        and all(SAFE_NAME.fullmatch(p) and not p.endswith(".") and p not in {".", ".."} for p in parts),
        "Invalid relative path",
    )
    path = base.joinpath(*parts)
    require(path.resolve().is_relative_to(base.resolve()), "Path escapes its base")
    return path


def ordinary(st: os.stat_result, *, directory: bool) -> bool:
    kind = stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode)
    return kind and not getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def fingerprint(path: Path) -> dict:
    return {"size": path.stat().st_size, "sha256": sha(path)}


def branch(w: int, h: int) -> int:
    require(
        type(w) is int and type(h) is int and 0 < min(w, h) <= max(w, h) <= 1000,
        "Image dimensions outside the max+ceil contract",
    )
    side = max(w, h)
    return 7 if side <= 7 else 14 if side <= 14 else 28 if side <= 28 else 112


def order_key(role: str, *fields: str) -> str:
    """Case-sensitive comma-separated UTF-8, no whitespace or newline."""
    return hex_hash(",".join((str(SEED), role, *fields)).encode("utf-8"))
