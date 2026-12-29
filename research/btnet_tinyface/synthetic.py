"""Deterministic toy cases. No filesystem inputs, real names, embeddings, or weights."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from io import BytesIO

import numpy as np
from scipy.io import savemat

from .evaluator import Features
from .mat_io import row_digest

SEED = 8972


@dataclass(frozen=True)
class ToyMatrix:
    name: str
    values: np.ndarray
    enrolled: np.ndarray
    probes: np.ndarray
    nd: int
    expected_positions: tuple[tuple[int, ...], ...] = ()
    expected_ap: tuple[F, ...] = ()
    expected_map: F | None = None
    expected_hits: tuple[int, ...] = ()


def hand_cases():
    # A: first gallery row is the only positive in every column.
    ranks = (1, 2, 5, 6, 10, 11, 20, 21, 24)
    a = np.array([[r] + [k for k in range(1, 25) if k != r] for r in ranks], dtype=float).T
    aps = tuple(F(1) if r == 1 else F(1, 2 * r) for r in ranks)
    yield ToyMatrix("A_cutoffs", a, np.array([1]), np.ones(9), 23,
                    tuple((r,) for r in ranks), aps, sum(aps) / 9, (1, 3, 5, 7))
    b = np.tile(np.arange(1, 25, dtype=float)[:, None], (1, 3))
    b[:4, :] = [[2, 2, 1], [1, 1, 2], [4, 3, 3], [3, 4, 4]]
    yield ToyMatrix("B_multiple", b, np.array([1, 2, 1]), np.array([1, 2, 1]), 21,
                    ((2, 4), (1,), (1, 3)), (F(1, 3), F(1), F(19, 24)), F(17, 24),
                    (2, 3, 3, 3))
    yield ToyMatrix("C_equal", np.ones((24, 2)), np.array([1, 2, 1]), np.array([1, 2]), 21,
                    ((1, 3), (2,)), (F(19, 24), F(1, 4)), F(25, 48), (1, 2, 2, 2))


def matrix_cases():
    yield from hand_cases()
    edge = np.full((21, 2), 5.0)
    edge[0] = [np.nextafter(1., 2.), -0.0]
    edge[1] = [1., 0.0]
    yield ToyMatrix("D_adjacent_signed_zero", edge, np.array([1, 2]), np.array([1, 2]), 19,
                    ((2,), (2,)), (F(1, 4), F(1, 4)), F(1, 4), (0, 2, 2, 2))
    tail = np.tile(np.arange(1, 25, dtype=float)[:, None], (1, 2))
    tail[[0, 1, 19, 23], 0] = [20, 24, 1, 2]
    yield ToyMatrix("E_tail", tail, np.array([3, 3, 4]), np.array([3, 4]), 21,
                    ((20, 24), (3,)), (F(1, 80) + (F(1, 23) + F(2, 24)) / 4, F(1, 6)),
                    None, (0, 1, 1, 2))
    for i in range(64):
        rng = np.random.default_rng(SEED + i)
        g = (20, 21, 24, 37, 64, 127, 499, 500)[i % 8]
        registered = int(rng.integers(1, min(32, g)))
        nq = 2 + i % 9
        labels = rng.integers(1, 6, size=registered)
        probes = rng.choice(labels, size=nq)
        distances = (rng.integers(0, i % 7 + 1, size=(g, nq)).astype(float)
                     if i % 3 else rng.random((g, nq)))
        yield ToyMatrix(f"random_{i:02}", distances, labels, probes, g - registered)


def feature_cases():
    # Non-unit and deliberately coincident vectors, including wrong-label ties.
    yield "plain", Features(np.array([[2., 1.], [3., 1.], [2., 1.], [6., 1.]]),
                           np.array([[3., 1.], [2., 1.], [4., 1.]]),
                           np.tile([2., 1.], (20, 1)), np.array([11, 12, 11, 15]),
                           np.array([12, 11, 11]))
    h = 2.0 ** 30
    yield "large_offset", Features(np.array([[h+2], [h+1], [h+8]]), np.array([[h], [h+3]]),
                                  np.full((18, 1), h+15), np.array([5, 6, 5]), np.array([6, 5]))
    for i, (g, d) in enumerate(((20, 1), (21, 3), (24, 4), (43, 17), (113, 64),
                                 (127, 128), (256, 512), (499, 512), (500, 512))):
        rng = np.random.default_rng(SEED + 1000 + i)
        nq = 2 + i % 4
        dtype = np.float32 if i % 2 == 0 else np.float64
        rows = rng.normal(size=(g + nq, d)).astype(dtype)
        # Duplicate a gallery row across the match/distractor boundary.
        rows[-1] = rows[0]
        rows[1] = rows[0]
        if i % 2 == 0:
            rows[8] = rows[0]
        yield f"g{g}_d{d}", Features(rows[:8], rows[8:8+nq], rows[8+nq:],
                                     np.array([8, 12, 8, 2, 6, 1, 9, 5]),
                                     np.array([12, 8, 2, 8, 1])[:nq])


def mat_bytes(variables, compressed=True):
    buf = BytesIO()
    savemat(buf, variables, format="5", do_compression=compressed, oned_as="column")
    # Only replace the generated free-text timestamp header for reproducibility.
    return b"MATLAB 5.0 MAT-file, synthetic anonymous fixture".ljust(116, b" ") + buf.getvalue()[116:]


def mat_fixture(data: Features, *, compressed=True):
    names = {k: tuple(f"{k}_{i:05}" for i in range(len(getattr(data, k))))
             for k in ("gallery", "probe")}
    digest = row_digest(data, names["gallery"], names["probe"])
    files = {}
    for role in ("gallery", "probe"):
        cells = np.asarray(names[role], dtype=object)[:, None]
        ids = np.asarray(getattr(data, role + "_ids"), dtype=np.float64)[:, None]
        path = "gallery_match_img_ID_pairs.mat" if role == "gallery" else "probe_img_ID_pairs.mat"
        files[path] = mat_bytes({role + "_set": cells, role + "_ids": ids}, compressed)
    for role in ("gallery", "probe", "distractor"):
        files[f"features/{role}.mat"] = mat_bytes({role + "_feature_map": getattr(data, role)}, compressed)
    return files, digest
