"""Restricted, in-memory Level 5 MAT interchange for trusted synthetic fixtures.

This is a schema and order check, not a sandbox for downloaded MAT files.
A separately recorded row digest covers names, IDs, matrix bytes and order.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from typing import Mapping
import warnings

import numpy as np
from scipy.io import loadmat, whosmat

from .evaluator import Features, checked

ROLES = ("gallery", "probe", "distractor")
LABEL_FILES = {"gallery": "gallery_match_img_ID_pairs.mat", "probe": "probe_img_ID_pairs.mat"}
FEATURE_FILES = {k: f"features/{k}.mat" for k in ROLES}


def row_digest(data: Features, gallery_names, probe_names) -> str:
    """Bind the two cell orders and all three arrays before MAT serialization."""
    h = hashlib.sha256()
    for role, names in zip(ROLES, (gallery_names, probe_names, None), strict=True):
        h.update(role.encode("ascii"))
        if names is not None:
            for name in names:
                raw = name.encode("utf-8")
                h.update(len(raw).to_bytes(8, "little"))
                h.update(raw)
            h.update(np.asarray(getattr(data, role + "_ids"), dtype="<f8").tobytes())
        a = np.asarray(getattr(data, role))
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        h.update(bytes([a.dtype.itemsize]))
        h.update(np.asarray(a, dtype=f"<f{a.dtype.itemsize}").tobytes())
    return h.hexdigest()


def _variables(raw: bytes, expected: dict[str, set[str]]) -> dict:
    if not isinstance(raw, bytes):
        raise ValueError("only synthetic MAT byte streams are supported")
    if raw.startswith((b"MATLAB 7.3", b"\x89HDF\r\n\x1a\n")):
        raise ValueError("MAT v7.3 / HDF5 unsupported")
    if len(raw) < 128 or raw[126:128] not in (b"IM", b"MI"):
        raise ValueError("expected a Level 5 MAT stream")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = whosmat(BytesIO(raw))
            if len(table) != len(expected) or {x[0] for x in table} != set(expected):
                raise ValueError("missing, extra or duplicate variable")
            for key, shape, kind in table:
                if kind not in expected[key] or len(shape) != 2 or min(shape) <= 0:
                    raise ValueError("invalid MAT class or dimensions")
            # mat_dtype=False keeps complex inputs complex so they can be rejected.
            result = loadmat(BytesIO(raw), squeeze_me=False, chars_as_strings=True,
                             mat_dtype=False, verify_compressed_data_integrity=True)
            if result.get("__globals__"):
                raise ValueError("global MAT variables are unsupported")
            return result
    except Exception as exc:
        raise ValueError(f"invalid synthetic MAT: {exc}") from exc


def _names(cells: np.ndarray) -> tuple[str, ...]:
    names = []
    for entry in cells[:, 0]:
        a = np.asarray(entry)
        if a.dtype.kind != "U" or a.size != 1 or not str(a.item()).strip():
            raise ValueError("invalid image name cell")
        names.append(str(a.item()))
    if len(names) != len(set(names)):
        raise ValueError("duplicate name in MAT role")
    return tuple(names)


def read_synthetic_mat(files: Mapping[str, bytes], *, expected_row_digest: str) -> Features:
    """Read exactly two column-metadata MATs and three real feature MATs."""
    if set(files) != set(LABEL_FILES.values()) | set(FEATURE_FILES.values()):
        raise ValueError("expected exactly five MAT files with protocol-relative names")
    labels, names, matrices = {}, {}, {}
    for role, path in LABEL_FILES.items():
        iid, cell = role + "_ids", role + "_set"
        v = _variables(files[path], {iid: {"double"}, cell: {"cell"}})
        if v[iid].shape[1] != 1 or v[iid].shape != v[cell].shape or v[iid].dtype.kind != "f":
            raise ValueError("expected matching [N,1] real double IDs and cell names")
        names[role] = _names(v[cell])
        labels[role] = v[iid][:, 0]
    for role, path in FEATURE_FILES.items():
        key = role + "_feature_map"
        matrices[role] = _variables(files[path], {key: {"double", "single"}})[key]
    data = Features(**matrices, gallery_ids=labels["gallery"], probe_ids=labels["probe"])
    verified = checked(data)
    if row_digest(data, names["gallery"], names["probe"]) != expected_row_digest:
        raise ValueError("feature, identity or name order differs from the frozen fixture")
    return verified
