"""Image-level TinyFace protocol in binary64, without implicit normalization.

This module has no filesystem, model, enrollment or fitting entry points. MATLAB
runtime parity is unverified. Public ranks, including the optional order trace,
are 1-based. Data are gallery rows x probe columns at the matrix interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial.distance import cdist

RANKS = (1, 5, 10, 20)
DISTRACTOR = -100


@dataclass(frozen=True)
class Features:
    gallery: np.ndarray
    probe: np.ndarray
    distractor: np.ndarray
    gallery_ids: np.ndarray
    probe_ids: np.ndarray


@dataclass(frozen=True)
class Identification:
    positives: tuple[tuple[int, ...], ...]
    ap: np.ndarray
    cmc_counts: np.ndarray
    cmc: np.ndarray
    mean_ap: float
    boundary_ties: dict[int, int]
    order_1based: np.ndarray | None
    values: np.ndarray | None

    @property
    def hit_counts(self) -> dict[int, int]:
        return {k: int(self.cmc_counts[k - 1]) for k in RANKS}

    @property
    def ranks(self) -> dict[int, float]:
        return {k: float(self.cmc[k - 1]) for k in RANKS}

    def display(self) -> str:
        metrics = [f"mAP = {self.mean_ap:.6f}"]
        metrics.extend(f"r{k} precision = {self.ranks[k]:.6f}" for k in RANKS)
        return ", ".join(metrics)


def _integer(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _ids(values: np.ndarray, role: str) -> np.ndarray:
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "iuf":
        raise ValueError(f"{role} IDs must be a nonempty real 1D array")
    if not np.all(np.isfinite(x)) or np.any(x >= 2**53) or np.any(x <= -(2**53)):
        raise ValueError(f"{role} IDs must be finite exact integers")
    i = x.astype(np.int64)
    if not np.array_equal(x, i) or np.any(i == DISTRACTOR):
        raise ValueError(f"fractional or reserved {role} ID")
    return i


def _labels(gallery_ids, probe_ids, distractors):
    enrolled = _ids(gallery_ids, "gallery")
    probes = _ids(probe_ids, "probe")
    n = _integer(distractors, "distractors")
    if len(enrolled) + n < max(RANKS) or len(probes) < 2:
        raise ValueError("need >=20 gallery rows and >=2 probes")
    if not np.isin(probes, enrolled).all():
        raise ValueError("each probe must have at least one gallery match")
    return np.concatenate((enrolled, np.full(n, DISTRACTOR, dtype=np.int64))), probes


def _real2d(x, name):
    a = np.asarray(x)
    if a.ndim != 2 or not a.size or a.dtype.kind != "f" or a.dtype.itemsize not in (4, 8):
        raise ValueError(f"{name} must be a nonempty real float32/64 matrix")
    if not np.isfinite(a).all():
        raise ValueError(f"non-finite {name}")
    return np.asarray(a, dtype=np.float64, order="C")


def checked(data: Features) -> Features:
    """Preflight input restrictions, distinct from the author's metric."""
    x, y, z = (_real2d(getattr(data, k), k) for k in ("gallery", "probe", "distractor"))
    labels, ids = _labels(data.gallery_ids, data.probe_ids, len(z))
    if len(labels) != len(x) + len(z) or len(ids) != len(y):
        raise ValueError("label and feature row counts differ")
    if x.shape[1] != y.shape[1] or x.shape[1] != z.shape[1]:
        raise ValueError("feature dimensions differ")
    for a in (x, y, z):
        if not np.all(np.any(a != 0.0, axis=1)):
            raise ValueError("zero feature row under study input policy")
    return Features(x, y, z, labels[:len(x)], ids)


def _trapezoid(positions: tuple[int, ...]) -> float:
    # At positive j at rank r, recall jumps by 1/m. At other ranks it is flat.
    return math.fsum(
        (1.0 if r == 1 else (j - 1) / (r - 1)) + j / r
        for j, r in enumerate(positions, 1)
    ) / (2 * len(positions))


def _aggregate(labels, ids, blocks, *, descending, trace):
    g, q = len(labels), len(ids)
    all_orders = np.empty((g, q), dtype=np.int64) if trace else None
    all_values = np.empty((g, q), dtype=np.float64) if trace else None
    positive_rows = []
    ties = {k: 0 for k in RANKS}
    for start, block in blocks:
        # Each block holds query rows, each row in the original gallery order.
        if not np.isfinite(block).all():
            raise ValueError("distance overflow or non-finite values")
        for offset, column in enumerate(block):
            p = start + offset
            # Sorting -score preserves original order at equality, flipping a
            # completed ascending order would reverse its tied groups.
            order = np.argsort(-column if descending else column, kind="stable")
            positions = tuple((np.flatnonzero(labels[order] == ids[p]) + 1).tolist())
            positive_rows.append(positions)
            for k in RANKS:
                if k < g and column[order[k - 1]] == column[order[k]]:
                    ties[k] += 1
            if trace:
                all_orders[:, p] = order + 1
                all_values[:, p] = column
    counts = np.bincount([r[0] - 1 for r in positive_rows], minlength=g).cumsum(dtype=np.int64)
    ap = np.array([_trapezoid(r) for r in positive_rows], dtype=np.float64)
    return Identification(tuple(positive_rows), ap, counts, counts / q,
                          math.fsum(ap) / q, ties, all_orders, all_values)


def evaluate_features(data: Features, *, block_size: int = 16, trace: bool = False) -> Identification:
    """Use unmodified feature rows. trace=True is intended only for small audits."""
    data = checked(data)
    step = _integer(block_size, "block_size")
    labels, ids = _labels(data.gallery_ids, data.probe_ids, len(data.distractor))
    gallery = np.concatenate((data.gallery, data.distractor), axis=0)
    blocks = ((start, cdist(data.probe[start:start + step], gallery, metric="euclidean"))
              for start in range(0, len(ids), step))
    return _aggregate(labels, ids, blocks, descending=False, trace=trace)


def evaluate_matrix(matrix: np.ndarray, gallery_ids: np.ndarray, probe_ids: np.ndarray,
                    *, distractors: int, kind: Literal["distance", "score"],
                    trace: bool = False) -> Identification:
    """Test interface for explicit G x Q distances or higher-is-better scores."""
    if kind not in ("distance", "score"):
        raise ValueError("kind must be distance or score")
    labels, ids = _labels(gallery_ids, probe_ids, distractors)
    a = _real2d(matrix, "matrix")
    if a.shape != (len(labels), len(ids)):
        raise ValueError("expected [all gallery rows, probes]")
    if kind == "distance" and (a < 0).any():
        raise ValueError("negative distance")
    return _aggregate(labels, ids, [(0, a.T)], descending=(kind == "score"), trace=trace)
