"""Development-only provenance, staged receipts and identity-locked roster."""
from __future__ import annotations
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parent
DEFAULT = ROOT / "configs/experiments/btnet_np_dev_v1.json"
BASE = Path("F:/ronbun_results")
G2 = BASE / "btnet_survface_v1/btnet_sf_shared_S_20261225T045329_a9e2543ece8c"
POOL = BASE / "btnet_pq_fbcc_v1"
ARCH = Path("F:/ronbun_archive/btnet_g5_g7_pq_fbcc_baseline_20261226_v1")
QUALITY = BASE / "facex_workflow/reproduction/survface_v1"
OLD = ROOT / "publish/support/survface_btnet_campaign_20261225_v1"
DEV = {fam: POOL / f"btnet_g5_{fam.lower()}_dev_emb_20261225_v1" for fam in ("FT", "Parent")}
CODEC = POOL / "btnet_g5_g7_pq_fbcc_20261225_v1/raw"
SIZES = {"P": (1251, 51620), "Gd": (3000, 61433), "Kd": (3000, 62545),
         "fit": (744, 33754), "safety": (320, 10929)}
SCOPES = {"inner": (("Kd", False), ("fit", False)), "safety": (("safety", False),),
          "validation": (("Kd", True), ("fit", True))}
CONFIG_PIN = "0f480dedf4c1b02f01711440942b1f86653762b9338229e7d75ff93d5ede7d87"
PROTOCOL_PIN = "1701aad51e0e59d359df9790a9f4df5bfb0ac7cc26e69d8df43453bb7451877e"
STAGES = ("preflight", "inner", "selection", "safety", "freeze", "validation", "fixed", "matched", "audit")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="milliseconds")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def native(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def write(p, doc):
    with Path(p).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False, default=native)
        f.flush()
        os.fsync(f.fileno())
    return sha(p)


def table(p, rows):
    rows = list(rows)
    require(rows, "empty table")
    keys = list(rows[0])
    with Path(p).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for row in rows:
            require(set(row) == set(keys), f"inconsistent table fields: {p.name}")
            w.writerow(row)
    return sha(p)


def csvrows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(p, **arrays):
    require(all(not np.asarray(x).dtype.hasobject for x in arrays.values()), "no object files")
    with Path(p).open("xb") as f:
        np.savez_compressed(f, **arrays)
    return sha(p)


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def git_state():
    result = {}
    for repo, head in ((ROOT, "cedd4a6ceb3d108ce742688458ab5854d716064b"),
                       (Path("F:/FaceX-Zoo"), "2011b9d2035196a116ec118c4a87b98bf19b2402")):
        def git(*a):
            return subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), *a],
                                           encoding="utf8").strip()
        require(git("rev-parse", "HEAD") == head and git("branch", "--show-current") == "full_change_v1",
                "base revision changed")
        require(not git("status", "--short", "--untracked-files=no"), "tracked or staged change")
        result[str(repo)] = dict(head=head, branch="full_change_v1", tracked_or_staged_changes=False)
    return result


def config():
    require(sha(DEFAULT) == CONFIG_PIN, "use the frozen configuration")
    cfg = read(DEFAULT)
    require(not cfg["official_evaluation"] and not cfg["store_dense_matrix"], "scope")
    return cfg


def check_file(p, pin, size=None):
    require(p.is_file() and not p.is_symlink() and (size is None or p.stat().st_size == size)
            and sha(p) == pin, "file mismatch: " + p.name)


def mark(run, cfg):
    require(run.name.startswith("btnet_np_dev_") and not run.is_symlink(), "run name")
    require(not run.resolve().is_relative_to(ROOT.resolve()) and not run.resolve().is_relative_to(
        Path("F:/FaceX-Zoo").resolve()), "external result directory required")
    require(shutil.disk_usage(run.parent).free >= cfg["limits"]["min_free_gib"] * 2**30, "disk budget")
    return ROOT / "publish/support" / cfg["run_id"] / "01_protocol.md"


def source_pins(cfg):
    src = cfg["source"]
    pins = {}
    def checked(p, pin, n=None):
        check_file(p, pin, n)
        pins[str(p)] = pin
    for name, pin in src["code"].items():
        checked(ROOT / name, pin)
    for folder, key in [(G2, "g2_manifest"), (POOL / src["nested_id"], "nested_manifest"),
                        (QUALITY, "quality_manifest")]:
        p = folder / ("manifest.json" if folder == QUALITY else "run_manifest.json")
        checked(p, src[key])
        require((folder / "COMPLETED").read_text(encoding="utf8").strip() == src[key] and
                read(p)["status"] == "completed", "incomplete source")
    checked(OLD / "00_gate0_authority_academic_basis.json", src["authority_record"])
    checked(OLD / "05_g5_g7_receipt.json", src["g57_receipt"])
    auth = read(OLD / "00_gate0_authority_academic_basis.json")
    require(auth["researcher_override_approved"] and auth["academic_distribution_basis_confirmed"]
            and auth["real_face_authority_confirmed"] is False, "academic scope changed")
    receipt = read(OLD / "05_g5_g7_receipt.json")
    require(receipt["status"] == "PASS" and Path(receipt["out_dir"]) == CODEC.parent, "G5 receipt")
    checked(ARCH / "COPY_MANIFEST.json", src["archive_manifest"])
    archive = read(ARCH / "COPY_MANIFEST.json")
    require(archive["status"] == "PASS_ALL_SHA256_VERIFIED" and len(archive["files"]) == 164, "archive")
    meta = {Path(x["source"]): x for x in archive["files"]}
    def archived(path):
        a = meta[path]
        checked(path, a["sha256"], a["bytes"])
        return a
    for fam, folder in DEV.items():
        p = folder / "extraction_manifest.json"
        archived(p)
        m = read(p)
        require(m["status"] == "PASS" and m["family"] == fam and m["target"] == "dev" and
                m["role_counts"] == {k: v[1] for k,v in SIZES.items()}, "development roles")
        for role in ("Gd", "Kd", "fit", "safety"):
            fields = ["raw", "branch", "branch_order" if role == "Gd" else "raw_norm"]
            for field in fields:
                file = folder / f"{role}_{field}.npy"
                a = archived(file)
                require(a["sha256"] == m["files"][file.name]["sha256"], "emb lineage")
        for profile in ("PQ32", "PQ64", "PQ128"):
            for field in ("centroids", "gd_codes"):
                archived(CODEC / fam / f"{profile}_{field}.npy")
    for name in ("quality.npy", "population.csv", "image_hashes.jsonl"):
        # Opaque whole-container hash. Only authorized development rows are decoded below.
        checked(QUALITY / name, read(QUALITY / "manifest.json")["files"][name])
    for role in SIZES:
        info = read(G2 / "run_manifest.json")["files"]["development/" + role + ".csv"]
        checked(G2 / "development" / f"{role}.csv", info["sha256"], info["size"])
    return pins


def assign(ids, role, split):
    """Return -1 for validation, 0..3 for inner. No row-level randomization."""
    salt = split["salt"]
    order = sorted(set(ids), key=lambda i: (hash_bytes(f"{salt}|{role}|{i}".encode()), i))
    n = split["reserved"][role]
    require(0 < n < len(order) and (len(order)-n) % split["folds"] == 0, "fold size")
    lookup = {key: -1 if j < n else (j-n) % split["folds"] for j,key in enumerate(order)}
    return np.array([lookup[x] for x in ids], dtype=np.int8)


def strata(branch):
    b = np.asarray(branch)
    require(np.isin(b, [7,14,28,112]).all(), "invalid branch")
    return np.select([b <= 14, b == 28], [0,1], 2).astype(np.int8)


def roster(run, cfg):
    ids, hashes, positions, rows, report = {}, set(), set(), {}, []
    for role, expected in SIZES.items():
        cur = csvrows(G2 / "development" / f"{role}.csv")
        sid = [x["source_id"] for x in cur]
        ids[role] = set(sid)
        require((len(ids[role]),len(cur)) == expected and "" not in ids[role], "identity count")
        br = np.array([int(x["branch"]) for x in cur], dtype=np.int32)
        mx = np.array([max(int(x["width"]),int(x["height"])) for x in cur])
        routed = np.select([mx<=7, mx<=14, mx<=28], [7,14,28], 112)
        require((mx>0).all() and np.array_equal(routed,br), "branch boundary")
        pos = np.array([int(x["source_position"]) for x in cur],dtype=np.int32)
        require(pos.min() >= 0 and pos.max() < 220888 and (np.diff(pos)>0).all()
                and positions.isdisjoint(pos), "development source range")
        positions.update(pos)
        for x in cur:
            require(x["role"] == role and x["relative_path"].startswith("training_set/") and
                    x["sha256"] not in hashes, "unexpected role or repeated byte digest")
            hashes.add(x["sha256"])
        if role == "P":continue
        folds = assign(sid,role,cfg["split"]) if role in ("fit","Kd") else np.full(len(cur),-2,dtype=np.int8)
        local = {s:i for i,s in enumerate(dict.fromkeys(sid))}
        if role == "Gd":
            gallery = local
        if role == "Kd":
            require(local.keys()==gallery.keys(), "missing gallery mate")
            local = gallery
        cl = np.array([local[x] for x in sid],dtype=np.int32)
        rows[role] = dict(index=np.arange(len(cur),dtype=np.int32),source=pos,identity=cl,branch=br,
                          group=strata(br),log2_res=np.log2(mx),fold=folds)
        if role in ("fit","Kd"):
            masks = [("inner", folds>=0), ("validation", folds==-1)] + [
                (f"inner_{j}",folds==j) for j in range(4)]
        else:
            masks = [(role,np.ones(len(cur),bool))]
        for label, mask in masks:
            members, counts = np.unique(cl[mask],return_counts=True)
            report.append(dict(role=role,subset=label,ids=len(members),n=int(mask.sum()),
                max_images_one_id=int(counts.max()),**{f"r{b}":int((br[mask]==b).sum()) for b in (7,14,28,112)},
                ordered_source_positions_sha256=hash_bytes(pos[mask].tobytes())))
        save(run / "private" / f"roster_{role}.npz",**rows[role])
    require(len(hashes)==len(positions)==220281 and ids["Gd"]==ids["Kd"] and
            len(set().union(*ids.values()))==5315, "identity/byte overlap")
    table(run / "summary/partition.csv",report)
    return dict(ids=5315,images=len(hashes),shared_identity_roles=["Gd","Kd"],same_image_in_multiple_roles=0,
                assignment="fixed before scores",fr_unseen_verified=False,official_queries=0)


def stage_rows(run, stage):
    require(stage in SCOPES, "not a retrieval stage")
    out = {}
    for role, held in SCOPES[stage]:
        rows = load(run / "private" / f"roster_{role}.npz")
        select = (rows["fold"]==-2 if role=="safety" else
                  rows["fold"]==-1 if held else rows["fold"]>=0)
        out[role] = {k:v[select] for k,v in rows.items()}
        expect = {("inner","Kd"):2000,("inner","fit"):496,("validation","Kd"):1000,
                  ("validation","fit"):248,("safety","safety"):320}
        require(len(np.unique(out[role]["identity"]))==expect[stage,role], "role partition")
    return out


def quality_for_roles(rows):
    """Join selected training indices only. No validation or safety scores at selection."""
    import itertools
    wanted = {}
    for role, sub in rows.items():
        roster_rows = csvrows(G2 / "development" / f"{role}.csv")
        for k,i in zip(sub["source"],sub["index"],strict=True):
            row=roster_rows[i]
            require(k==int(row["source_position"]) and 0<=k<220888 and k not in wanted, "position")
            wanted[int(k)] = (row["uid"],row["relative_path"],row["sha256"])
    with (QUALITY / "population.csv").open(encoding="utf8",newline="") as f, \
         (QUALITY / "image_hashes.jsonl").open(encoding="utf8") as h:
        stream = itertools.islice(zip(csv.DictReader(f),h),max(wanted)+1)
        for i,(x,hl) in enumerate(stream):
            if i not in wanted:continue
            target = wanted.pop(i)
            d = json.loads(hl)
            require(x["image_id"]==d["image_id"] and
                    (x["image_id"],x["image_path"],d["sha256"])==target, "FIQA triple join")
    require(not wanted,"missing training UID")
    q = np.load(QUALITY / "quality.npy",allow_pickle=False,mmap_mode="r")
    require(q.shape==(463341,), "quality source")
    for sub in rows.values():
        values = q[sub["source"]].astype(np.float64)
        require(np.isfinite(values).all(), "quality finite")
        sub["fiqa_score"] = values
