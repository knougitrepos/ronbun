"""Official BTNet resolution routing, leak-free roster checks, batching, and preprocessing."""

from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from research.btnet_survface.common import BRANCHES, ContractError, branch, require

from .contract import OFFICIAL_BATCH_SIZE

ALLOWED_OFFICIAL_ROLES = {"G", "K", "U"}
FORBIDDEN_PATH_TOKENS = ("..", "\\", "\x00")


@dataclass(frozen=True)
class EvalRow:
    query_key: str
    role: str
    rel_path: str
    source_position: int
    gallery_index: int  # 0..num_classes-1 for G/K, -1 for U
    subject_key: str | None = None
    width: int | None = None
    height: int | None = None


def route_branch(w: int, h: int) -> int:
    """Official BTNet ``max+ceil`` routing: 1..7->7, 8..14->14, 15..28->28, 29..1000->112."""
    return branch(w, h)


def _check_safe_rel_path(rel_path: str) -> None:
    require(isinstance(rel_path, str) and bool(rel_path), "Empty relative path")
    require(
        not rel_path.startswith(("/", "\\"))
        and ":" not in rel_path
        and not any(tok in rel_path for tok in FORBIDDEN_PATH_TOKENS),
        f"Unsafe path rejected: {rel_path!r}",
    )
    parts = rel_path.split("/")
    require(all(p and p not in (".", "..") for p in parts), f"Noncanonical path: {rel_path!r}")


def validate_official_roster(
    g_rows: Sequence[EvalRow],
    k_rows: Sequence[EvalRow],
    u_rows: Sequence[EvalRow],
    *,
    expected_num_classes: int | None = None,
) -> dict[str, Any]:
    """Fail-closed anti-leakage verification for official G/K/U evaluation rosters."""
    require(len(g_rows) > 0 and len(k_rows) > 0 and len(u_rows) > 0, "Empty official roster")
    seen_keys: set[str] = set()
    seen_paths: set[str] = set()

    def _scan(rows: Sequence[EvalRow], expected_role: str) -> Counter[int]:
        counts: Counter[int] = Counter()
        for expected_pos, row in enumerate(rows):
            require(row.role == expected_role, f"Role leakage: expected {expected_role}, got {row.role}")
            require(row.role in ALLOWED_OFFICIAL_ROLES, f"Disallowed role: {row.role}")
            _check_safe_rel_path(row.rel_path)
            require(row.query_key and row.query_key not in seen_keys, f"Duplicate query_key: {row.query_key}")
            require(row.rel_path not in seen_paths, f"Duplicate rel_path: {row.rel_path}")
            require(row.source_position == expected_pos, f"Non-contiguous source_position for {row.query_key}")
            seen_keys.add(row.query_key)
            seen_paths.add(row.rel_path)
            if expected_role in ("G", "K"):
                require(
                    type(row.gallery_index) is int and row.gallery_index >= 0,
                    f"Invalid gallery_index for {row.query_key}",
                )
                counts[row.gallery_index] += 1
            else:
                require(row.gallery_index == -1, f"U row must have gallery_index=-1: {row.query_key}")
                counts[-1] += 1
        return counts

    g_counts = _scan(g_rows, "G")
    k_counts = _scan(k_rows, "K")
    _scan(u_rows, "U")

    g_ids = set(g_counts.keys())
    k_ids = set(k_counts.keys())
    num_classes = len(g_ids)
    require(g_ids == set(range(num_classes)), "Gallery indices are not contiguous 0..N-1")
    require(k_ids <= g_ids, "Known probe references identity missing from gallery")
    if expected_num_classes is not None:
        require(num_classes == expected_num_classes, f"Expected {expected_num_classes} classes, got {num_classes}")
    require(all(v > 0 for v in g_counts.values()), "Gallery contains zero-image identity")

    return {
        "num_classes": num_classes,
        "G_count": len(g_rows),
        "K_count": len(k_rows),
        "U_count": len(u_rows),
        "G_single_image_ids": sum(1 for v in g_counts.values() if v == 1),
        "K_ids_covered": len(k_ids),
    }


def build_branch_batches(
    rows: Sequence[EvalRow],
    batch_size: int = OFFICIAL_BATCH_SIZE,
) -> list[tuple[int, int, tuple[int, ...]]]:
    """Match official ``QUML_evalset`` + ``my_collate``: slice by source batch THEN filter by branch.

    Returns list of ``(resolution, source_batch_idx, tuple_of_source_indices)`` in branch
    order ``112 -> 28 -> 14 -> 7``. Empty filtered batches are skipped; singleton batches
    are preserved. Every source row must appear exactly once.
    """
    require(bool(rows) and type(batch_size) is int and batch_size > 0, "Invalid rows or batch_size")
    routes: list[int] = []
    for row in rows:
        require(
            row.width is not None and row.height is not None,
            f"Missing header dimensions for {row.query_key}",
        )
        routes.append(route_branch(row.width, row.height))

    plan: list[tuple[int, int, tuple[int, ...]]] = []
    for r in BRANCHES:
        for start in range(0, len(routes), batch_size):
            members = tuple(
                idx for idx in range(start, min(start + batch_size, len(routes))) if routes[idx] == r
            )
            if members:
                plan.append((r, start // batch_size, members))

    visited = sorted(idx for _, _, members in plan for idx in members)
    require(visited == list(range(len(rows))), "Branch batch plan dropped or duplicated rows")
    return plan


def decode_and_preprocess_image(
    source: Path | bytes | bytearray,
    *,
    expected_size: tuple[int, int] | None = None,
    expected_branch: int | None = None,
) -> tuple[int, torch.Tensor]:
    """Decode by content magic (JPEG or PNG-in-.jpg) and match official BTNet preprocessing.

    Official pipeline (``eval_survface_1n_multi_reso.py``):
      - ``Image.open(...)`` (RGB required; no silent L/RGBA conversion)
      - ``r = route_branch(w, h)`` (max+ceil on original dimensions)
      - ``img.resize((r, r))`` (Pillow RGB default BICUBIC)
      - ``ToTensor()`` -> float32 [0, 1] CHW
      - ``Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])`` -> float32 [-1, 1] CHW
    """
    if isinstance(source, (bytes, bytearray)):
        stream: Any = io.BytesIO(source)
        img = Image.open(stream)
    else:
        img = Image.open(Path(source))

    try:
        img.load()
        fmt = img.format
        require(fmt in ("JPEG", "PNG"), f"Unsupported image container: {fmt!r}")
        require(img.mode == "RGB", f"Unexpected image mode {img.mode!r}; RGB required without silent conversion")
        w, h = img.size
        if expected_size is not None:
            require((w, h) == expected_size, f"Decoded size {(w, h)} != expected {expected_size}")
        r = route_branch(w, h)
        if expected_branch is not None:
            require(r == expected_branch, f"Routed branch {r} != expected {expected_branch}")
        resized = img.resize((r, r))
        arr = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).copy()
    finally:
        img.close()

    tensor = torch.from_numpy(arr).to(dtype=torch.float32).div_(255.0)
    tensor.sub_(0.5).div_(0.5)
    require(
        tensor.shape == (3, r, r)
        and tensor.dtype == torch.float32
        and bool(torch.isfinite(tensor).all())
        and tensor.min().item() >= -1.0
        and tensor.max().item() <= 1.0,
        "Preprocessed tensor failed contract checks",
    )
    return r, tensor


def pack_batch_fp32(tensors: Sequence[torch.Tensor], r: int) -> bytes:
    """Pack a list of [3, r, r] CPU FP32 tensors into contiguous little-endian raw bytes."""
    require(bool(tensors) and r in BRANCHES, "Empty batch or unsupported resolution")
    batch = torch.stack(list(tensors), dim=0).contiguous()
    require(
        batch.device.type == "cpu"
        and batch.dtype == torch.float32
        and batch.shape == (len(tensors), 3, r, r)
        and bool(torch.isfinite(batch).all())
        and batch.min().item() >= -1.0
        and batch.max().item() <= 1.0,
        "Batch tensor failed packing contract",
    )
    arr = np.ascontiguousarray(batch.numpy(), dtype="<f4")
    raw = arr.tobytes()
    require(len(raw) == len(tensors) * 3 * r * r * 4, "Packed byte length mismatch")
    return raw
