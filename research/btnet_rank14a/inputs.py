"""Local, read-only development inputs. Never load a mixed Kd payload wholesale."""

import csv
import time
from pathlib import Path

import numpy as np

from research.btnet_d0.cells import fixed_encoding, gallery, unit
from research.btnet_d0.contract import (
    G2,
    G5,
    NP,
    CONFIG0,
    need,
    norms,
    selected_read,
    pin,
    read,
    digest,
)
from research.btnet_np.contract import assign, strata
from .contract import SUP, dev


def npz(path, names):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in names}


def validate_roster():
    expected = read(SUP / "01_roles.json")["cohorts"]["Kd_val"]
    split = read(CONFIG0)["split"]
    ids = {}
    positions = set()
    digests = set()
    pack = {}
    meta = {}
    for role, n, people in [
        ("P", 51620, 1251),
        ("Gd", 61433, 3000),
        ("Kd", 62545, 3000),
    ]:
        with (G2 / "development" / (role + ".csv")).open(
            encoding="utf-8-sig", newline=""
        ) as f:
            rows = list(csv.DictReader(f))
        sid = [e["source_id"] for e in rows]
        ids[role] = set(sid)
        need(
            len(sid) == n and len(ids[role]) == people and "" not in ids[role],
            "role count",
        )
        pos = np.array([int(e["source_position"]) for e in rows], dtype=np.int32)
        need(
            pos[0] >= 0
            and pos[-1] < 220888
            and np.all(np.diff(pos) > 0)
            and positions.isdisjoint(pos),
            "positions",
        )
        positions.update(pos)
        for e in rows:
            need(
                e["role"] == role
                and e["relative_path"].startswith("training_set/")
                and len(e["sha256"]) == 64
                and e["sha256"] not in digests,
                "non-training or duplicate",
            )
            digests.add(e["sha256"])
        br = np.array([int(e["branch"]) for e in rows], np.int32)
        mx = np.array([max(int(e["width"]), int(e["height"])) for e in rows])
        need(
            mx.min() > 0
            and np.array_equal(
                br, np.select([mx <= 7, mx <= 14, mx <= 28], [7, 14, 28], 112)
            ),
            "routing",
        )
        meta[role] = {"n": n, "ids": people, "ordered_sources": digest(pos)}
        if role == "P":
            continue
        if role == "Gd":
            lookup = {v: i for i, v in enumerate(dict.fromkeys(sid))}
        need(lookup.keys() == ids[role], "gallery labels")
        labels = np.array([lookup[v] for v in sid], np.int32)
        fold = assign(sid, "Kd", split) if role == "Kd" else np.full(n, -2, np.int8)
        ar = dict(
            index=np.arange(n, dtype=np.int32),
            identity=labels,
            source=pos,
            branch=br,
            group=strata(br),
            fold=fold,
            log2_res=np.log2(mx),
        )
        saved = npz(NP / f"private/roster_{role}.npz", ar.keys())
        need(
            all(np.array_equal(saved[k], v) for k, v in ar.items()), "roster keys/roles"
        )
        mask = fold == -1 if role == "Kd" else fold == -2
        pack[role] = {k: v[mask] for k, v in ar.items()}
        if role == "Kd":
            need(
                np.intersect1d(labels[mask], labels[~mask]).size == 0
                and len(set(labels[~mask])) == 2000,
                "split overlap",
            )
    need(
        ids["P"].isdisjoint(ids["Kd"]) and len(positions) == len(digests) == 175598,
        "role overlap",
    )
    kd = pack["Kd"]
    actual = dict(
        n=len(kd["index"]),
        ids=len(np.unique(kd["identity"])),
        branches=[int((kd["branch"] == r).sum()) for r in (7, 14, 28, 112)],
        index_sha256=digest(kd["index"]),
        labels_sha256=digest(kd["identity"]),
        source_sha256=digest(kd["source"]),
    )
    need(
        actual == expected and actual["n"] == 20563 and actual["ids"] == 1000,
        "primary set",
    )
    return pack, dict(
        roles=meta,
        primary=actual,
        positions=len(positions),
        bytes_duplicate=0,
        inner_id_overlap=0,
        official_access=False,
        unregistered_access=False,
        prior_observation=True,
    )


def verify_whole(spec):
    for path, rec in spec["sources"].items():
        pin(Path(path), rec)


def val_raw(first, archive, indices):
    a, m = selected_read(first, indices, total=62545)
    z, backup = selected_read(archive, indices, total=62545)
    need(
        m == backup
        and m["runs"] == 645
        and m["selected_rows"] == 20563
        and np.array_equal(a, z),
        "selected Kd mismatch",
    )
    return a, dict(**m, archive_equal=True)


def load(fam, pack, spec):
    t = time.perf_counter()
    path = dev(fam)

    def array(p):
        v = np.load(p, allow_pickle=False)
        need(np.isfinite(v).all(), "nonfinite source")
        return v

    p = array(path / "P_raw.npy")
    x = array(path / "Gd_raw.npy")
    br = array(path / "Gd_branch.npy")
    order = array(path / "Gd_branch_order.npy")
    xn = array(path / "Gd_raw_norm.npy")
    gd = pack["Gd"]
    kd = pack["Kd"]
    q, selected = val_raw(
        path / "Kd_raw.npy", Path(spec["archive_kd"][fam]), kd["index"]
    )
    prefix = NP / "private" / f"validation_{fam}_Kd"
    f = npz(prefix.with_name(prefix.name + "_features.npz"), [*kd, "raw_norm"])
    prior = {}
    for met, key in [("S_orig", "Origin"), ("S_l2adc", "PQ64")]:
        prev = npz(
            prefix.with_name(prefix.name + "_" + key + ".npz"),
            ("index", "score", "rank"),
        )
        need(
            np.array_equal(prev["index"], kd["index"])
            and prev["score"].shape == prev["rank"].shape == (20563,)
            and prev["score"].dtype == np.float32
            and prev["rank"].dtype == np.int16
            and np.isfinite(prev["score"]).all()
            and np.all((prev["rank"] >= 1) & (prev["rank"] <= 3000)),
            "validation contract",
        )
        prior[met] = prev
    centers = array(G5 / "raw" / fam / "PQ64_centroids.npy")
    codes = array(G5 / "raw" / fam / "PQ64_gd_codes.npy")
    read_s = time.perf_counter() - t
    need(
        centers.shape == (64, 256, 8)
        and centers.dtype == np.float32
        and codes.shape == (3000, 64)
        and codes.dtype == np.uint8,
        "PQ64 format",
    )
    need(
        p.shape == (51620, 512)
        and x.shape == (61433, 512)
        and p.dtype == x.dtype == q.dtype == np.float32,
        "source matrix",
    )
    need(
        np.array_equal(br, gd["branch"])
        and np.array_equal(order, np.argsort(-br, kind="stable")),
        "gallery order",
    )
    need(
        np.array_equal(norms(x), xn)
        and xn.min() > 0
        and np.min(norms(p)) > 0
        and np.array_equal(norms(q), f["raw_norm"])
        and np.min(f["raw_norm"]) > 0,
        "raw norms",
    )
    need(all(np.array_equal(x1, f[k]) for k, x1 in kd.items()), "query alignment")
    q = unit(q)
    g, err = gallery(x, gd["identity"], order, 3000)
    _, decoded, codec = fixed_encoding(unit(p), g, centers, codes, 2e-6)
    if fam == "FT":
        need(codec["p_code_digest"] == spec["ft_p_digest"], "D0 fixed assignment")
    info = dict(
        family=fam,
        read_and_copy_seconds=read_s,
        load_and_prepare_seconds=time.perf_counter() - t,
        selected=selected,
        codec=codec,
        gallery_arithmetic_max=err,
        labels_equal=True,
        codebook_bytes=centers.nbytes,
        code_bytes=codes.nbytes,
        codebook_file_bytes=(G5 / "raw" / fam / "PQ64_centroids.npy").stat().st_size,
        code_file_bytes=(G5 / "raw" / fam / "PQ64_gd_codes.npy").stat().st_size,
        origin_payload_bytes=g.nbytes,
    )
    return q, g, centers, codes, decoded, prior, info
