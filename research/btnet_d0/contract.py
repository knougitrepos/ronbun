"""Allow-listed inputs and append-only local receipts for the FT-only D0 screen."""

from __future__ import annotations

import csv
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ID = "btnet_d0_cell_error_20261229_v1"
CFG = ROOT / "configs/experiments/btnet_d0_cell_error_v1.json"
PUB = ROOT / "publish"
SUP = PUB / "support" / ID
PRE = PUB / "support/btnet_stage11_20261228_v1"
DESIGN = PUB / "SurvFace_BTNet_11단계_CN-QAC_이론검토와_조건부_CPU설계_20261228_v1.md"
BASE = Path("F:/ronbun_results/btnet_pq_fbcc_v1")
RUN = BASE / ID
ARCH = Path("F:/ronbun_archive/btnet_g5_g7_pq_fbcc_baseline_20261226_v1")
G2 = BASE.parent / "btnet_survface_v1/btnet_sf_shared_S_20261225T045329_a9e2543ece8c"
DEV = BASE / "btnet_g5_ft_dev_emb_20261225_v1"
NP = BASE / "btnet_np_dev_20261226_v1"
OLD = PUB / "support/survface_btnet_campaign_20261225_v1"
G5 = BASE / "btnet_g5_g7_pq_fbcc_20261225_v1"
CODEC = G5 / "raw/FT"
CONFIG0 = ROOT / "configs/experiments/btnet_np_dev_v1.json"


class Hold(RuntimeError):
    """A technical gate failed; do not select another threshold or another sample."""


def need(ok, msg):
    if not ok:
        raise Hold(msg)


def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="milliseconds")


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def plain(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return v.as_posix()
    raise TypeError(type(v).__name__)


def dump(f, data):
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, default=plain)
    with Path(f).open("x", encoding="utf-8", newline="\n") as out:
        out.write(body + "\n")
        out.flush()
        os.fsync(out.fileno())


def table(f, data):
    need(len(data) > 0, "empty aggregate")
    with Path(f).open("x", newline="", encoding="utf-8-sig") as out:
        w = csv.DictWriter(out, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def sha(f):
    with Path(f).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def entry(f):
    return dict(path=f.resolve().as_posix(), bytes=f.stat().st_size, sha256=sha(f))


def pin(f, expected):
    meta = entry(f)
    record = expected if isinstance(expected, dict) else {"sha256": expected}
    need(
        meta["sha256"] == record["sha256"]
        and meta["bytes"] == record.get("bytes", record.get("size", meta["bytes"])),
        "source mismatch " + f.name,
    )
    return meta


def config():
    cfg = read(CFG)
    need(
        cfg["run_id"] == ID
        and Path(cfg["output_root"]) == BASE
        and cfg["scope"] == ["P", "Gd", "inner_FT_fit"]
        and cfg["family"] == "FT"
        and cfg["profile"] == "PQ64"
        and not any(cfg["restricted"].values()),
        "scope",
    )
    need(cfg["KEEP_RAW_RESULTS"] is False, "raw retention outside D0")
    return cfg


def reference_sources(cfg):
    """Only metadata manifests are visited here. Never enumerate payload directories."""
    checked = []

    def document(f, h):
        checked.append(pin(f, h))
        return read(f)

    def completed(directory, h):
        rec = document(directory / "run_manifest.json", h)
        need(
            rec["status"] == "completed" and (directory / "COMPLETED").read_text().strip() == h,
            "incomplete source",
        )
        return rec

    ref = cfg["references"]
    prev = document(PRE / "09_final.json", ref["stage11_final"])
    need(
        prev["manifest_sha256"]
        == ref["stage11_seal"]
        == sha(PRE / "manifest.json")
        == (PRE / "COMPLETED").read_text().strip(),
        "previous seal",
    )
    checked.append(pin(DESIGN, ref["design"]))
    guide = document(CONFIG0, ref["np_config"])["source"]
    evidence = document(OLD / "00_gate0_authority_academic_basis.json", guide["authority_record"])
    rights = evidence["local_security_and_retention_scope"]
    need(
        evidence["academic_distribution_basis_confirmed"]
        and evidence["researcher_override_approved"]
        and evidence["real_face_authority_confirmed"] is False
        and str(BASE) in rights["storage_roots"]
        and all(
            rights[k]
            for k in (
                "external_sharing_forbidden",
                "redistribution_forbidden",
                "git_commit_push_forbidden",
                "raw_faces_or_embeddings_in_chat_forbidden",
            )
        ),
        "authority drift",
    )
    need(
        read(SUP / "01_authority.json")["limited_decision"]
        == "GO_LOCAL_D0_EXISTING_DEVELOPMENT_DERIVATIVES_ONLY",
        "purpose",
    )
    rec = document(OLD / "05_g5_g7_receipt.json", guide["g57_receipt"])
    need(rec["status"] == "PASS" and Path(rec["out_dir"]) == G5, "G5 gate")
    g2 = completed(G2, guide["g2_manifest"])
    npmeta = completed(NP, ref["np_manifest"])
    hp = "checks/source_hashes.json"
    upstream = document(NP / hp, npmeta["files"][hp])
    need(npmeta["source"] == npmeta["files"][hp]["sha256"], "np source")
    prior = {Path(k): v for k, v in upstream.items()}
    archive = document(ARCH / "COPY_MANIFEST.json", guide["archive_manifest"])
    need(archive["status"] == "PASS_ALL_SHA256_VERIFIED" and len(archive["files"]) == 164, "archive")
    af = {Path(r["source"]): r for r in archive["files"]}
    ex = DEV / "extraction_manifest.json"
    dev = document(ex, af[ex])
    need(
        prior[ex] == af[ex]["sha256"]
        and dev["status"] == "PASS"
        and dev["family"] == "FT"
        and dev["target"] == "dev"
        and dev["authorization"]["authorized"],
        "development lineage",
    )
    for name, key in (
        ("btnet_np/scores.py", "legacy_np"),
        ("btnet_campaign/calibration_pq.py", "legacy_adc"),
        ("btnet_g3/evaluator.py", "legacy_gallery"),
        ("btnet_survface/synthetic.py", "legacy_features"),
    ):
        checked.append(pin(ROOT / "research" / name, ref[key]))
    pins = {}

    def allow(f, r, kind="whole"):
        need(
            f.is_file() and f.resolve() == f and f.stat().st_size == r.get("bytes", r.get("size")),
            "source metadata " + f.name,
        )
        if f in prior:
            need(prior[f] == r["sha256"], "upstream digest")
        pins[f.as_posix()] = dict(bytes=f.stat().st_size, sha256=r["sha256"], mode=kind)

    for role in ["P", "Gd"]:
        name = "development/" + role + ".csv"
        allow(G2 / name, g2["files"][name])
    for name in (
        "roster_Gd.npz",
        "inner_FT_fit_features.npz",
        "inner_FT_fit_PQ64.npz",
        "inner_FT_fit_Origin.npz",
    ):
        allow(NP / "private" / name, npmeta["files"]["private/" + name])
    for role, keys in [
        ("P", ("raw", "raw_norm", "branch")),
        ("Gd", ("raw", "raw_norm", "branch", "branch_order")),
        ("fit", ("raw",)),
    ]:
        for key in keys:
            f = DEV / (role + "_" + key + ".npy")
            meta = af[f]
            need(dev["files"][f.name]["sha256"] == meta["sha256"], "extraction manifest")
            if role == "fit":
                twin = ARCH / "results" / DEV.name / f.name
                need(ARCH / meta["relative"] == twin and not os.path.samefile(f, twin), "archive witness")
                for path in (f, twin):
                    allow(path, meta, "approved_ranges_only")
            else:
                allow(f, meta)
    for item in ("PQ64_centroids.npy", "PQ64_gd_codes.npy"):
        f = CODEC / item
        allow(f, af[f])
    need(
        len(pins) == 17 and list(p["mode"] for p in pins.values()).count("approved_ranges_only") == 2,
        "input allowlist",
    )
    return {
        "metadata": checked,
        "sources": pins,
        "fit_columns": "restricted to 21533 pinned rows; prior whole-file digests are metadata only",
    }


def verify_inputs(spec):
    """Whole hashes for isolated sources only. Mixed fit arrays are checked in selected_read."""
    for path, desc in spec["sources"].items():
        f = Path(path)
        if desc["mode"] == "whole":
            need(f.name != "fit_raw.npy", "do not full-read mixed source")
            pin(f, desc)
        else:
            need(f.name == "fit_raw.npy" and desc["mode"] == "approved_ranges_only", "access type")


def selected_read(path, indices, *, total=33754, width=512):
    """Unbuffered, byte-exact seek/read of contiguous permitted runs. No mmap/readahead by Python."""
    need(
        indices.ndim == 1
        and indices.dtype.kind in "iu"
        and len(indices) > 0
        and int(indices[0]) >= 0
        and int(indices[-1]) < total
        and np.all(indices[1:] > indices[:-1]),
        "selection",
    )
    data = np.empty((len(indices), width), dtype="<f4")
    pos = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, len(indices)]
    with path.open("rb", buffering=0) as src:
        fmt = np.lib.format
        need(fmt.read_magic(src) == (1, 0), "npy version")
        shape, fort, dtype = fmt.read_array_header_1_0(src, max_header_size=1024)
        need(shape == (total, width) and not fort and dtype == np.dtype("<f4"), "npy mixed header")
        h = src.tell()
        need(path.stat().st_size == h + total * width * 4, "mixed byte count")
        for a, b in zip(pos[:-1], pos[1:]):
            size = int(b - a) * width * 4
            offset = h + int(indices[a]) * width * 4
            need(src.seek(offset) == offset, "seek")
            need(src.readinto(memoryview(data[a:b]).cast("B")) == size, "selected read")
    need(np.isfinite(data).all(), "selected finite")
    return data, {
        "runs": len(pos) - 1,
        "selected_rows": len(indices),
        "payload_bytes": data.nbytes,
        "header": h,
        "selection_sha256": digest(indices),
        "selected_sha256": digest(data),
        "whole_mixed_file_read": False,
    }


def roster(role):
    need(role in ("P", "Gd"), "disallowed ledger")
    with (G2 / "development" / (role + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    sid = [r["source_id"] for r in rows]
    key = {x: i for i, x in enumerate(dict.fromkeys(sid))}
    ident = np.array([key[x] for x in sid], dtype=np.int32)
    br = np.array([int(r["branch"]) for r in rows], dtype=np.int32)
    longer = np.array([max(int(r["width"]), int(r["height"])) for r in rows])
    pos = np.array([int(r["source_position"]) for r in rows], dtype=np.int32)
    hashes = {r["sha256"] for r in rows}
    want = (1251, 51620) if role == "P" else (3000, 61433)
    need(
        (len(key), len(rows)) == want
        and "" not in key
        and len(hashes) == len(rows)
        and all(r["role"] == role and r["relative_path"].startswith("training_set/") for r in rows)
        and (longer > 0).all()
        and (np.diff(pos) > 0).all()
        and np.array_equal(br, np.select([longer <= 7, longer <= 14, longer <= 28], [7, 14, 28], 112)),
        "role contract " + role,
    )
    return ident, br, pos, key.keys(), hashes


def numeric_npz(name, names):
    need(
        name in ("inner_FT_fit_features", "roster_Gd", "inner_FT_fit_Origin", "inner_FT_fit_PQ64"),
        "npz whitelist",
    )
    with np.load(NP / "private" / (name + ".npz"), allow_pickle=False) as a:
        values = {k: a[k] for k in names}
    need(
        all(v.ndim == 1 and v.dtype.kind in "iuf" and np.isfinite(v).all() for v in values.values()), "npz"
    )
    return values


def norms(x):
    return np.linalg.norm(x.astype(np.float64), axis=1).astype(np.float32)


def npy(name):
    need(
        name
        in {"P_raw", "P_raw_norm", "P_branch", "Gd_raw", "Gd_raw_norm", "Gd_branch", "Gd_branch_order"},
        "npy whitelist",
    )
    return np.load(DEV / (name + ".npy"), allow_pickle=False)


def load_authorized():
    pid, pb, pp, ps, ph = roster("P")
    gid, gb, gp, gs, gh = roster("Gd")
    need(ph.isdisjoint(gh) and not (ps & gs) and not np.intersect1d(pp, gp).size, "P Gd overlap")
    gd = numeric_npz("roster_Gd", ["index", "identity", "branch", "source"])
    need(
        all(
            np.array_equal(gd[k], x)
            for k, x in (("index", np.arange(len(gp))), ("identity", gid), ("branch", gb), ("source", gp))
        ),
        "Gd order",
    )
    keys = ["index", "identity", "source", "fold", "raw_norm", "branch", "group", "log2_res"]
    ft = numeric_npz("inner_FT_fit_features", keys)
    idx = ft["index"]
    need(
        all(len(v) == 21533 for v in ft.values())
        and (np.diff(idx) > 0).all()
        and idx[0] >= 0
        and idx[-1] < 33754
        and (np.diff(ft["source"]) > 0).all()
        and not np.intersect1d(ft["source"], np.r_[pp, gp]).size,
        "inner fit orders",
    )
    iid, fold = ft["identity"], ft["fold"]
    need(
        len(np.unique(iid)) == 496
        and len(np.unique(np.c_[iid, fold], axis=0)) == 496
        and all(len(np.unique(iid[fold == j])) == 124 for j in range(4)),
        "inner identity folds",
    )
    side = np.rint(2.0 ** ft["log2_res"])
    need(
        (side > 0).all()
        and np.array_equal(np.select([side <= 7, side <= 14, side <= 28], [7, 14, 28], 112), ft["branch"])
        and np.array_equal(ft["group"], np.select([side <= 14, side <= 28], [0, 1], 2)),
        "fit routes",
    )
    for name in ("PQ64", "Origin"):
        v = numeric_npz("inner_FT_fit_" + name, ["index", "score", "rank"])
        need(
            np.array_equal(v["index"], idx)
            and v["score"].shape == (21533,)
            and v["score"].dtype == np.float32
            and not np.any(v["rank"]),
            "stored score key",
        )
        ft[name] = v["score"]
    x, e1 = selected_read(DEV / "fit_raw.npy", idx)
    xt, e2 = selected_read(ARCH / "results" / DEV.name / "fit_raw.npy", idx)
    need(
        e1 == e2 and np.array_equal(x, xt) and np.array_equal(norms(x).astype(np.float64), ft["raw_norm"]),
        "restricted row witness",
    )
    del xt
    loaded = {}
    for role, br in (("P", pb), ("Gd", gb)):
        raw = npy(role + "_raw")
        need(
            raw.shape == (len(br), 512)
            and raw.dtype == np.float32
            and np.isfinite(raw).all()
            and np.array_equal(npy(role + "_branch"), br)
            and np.array_equal(norms(raw), npy(role + "_raw_norm")),
            "raw check " + role,
        )
        loaded[role] = raw
    order = npy("Gd_branch_order")
    need(np.array_equal(order, np.argsort(-gb, kind="stable")), "stable Gd order")
    c = np.load(CODEC / "PQ64_centroids.npy", allow_pickle=False)
    codes = np.load(CODEC / "PQ64_gd_codes.npy", allow_pickle=False)
    need(
        c.shape == (64, 256, 8)
        and c.dtype == np.float32
        and np.isfinite(c).all()
        and codes.shape == (3000, 64)
        and codes.dtype == np.uint8,
        "codec",
    )
    audit = {
        "ordinals_verified": True,
        "counts": {"P": [1251, len(pp)], "Gd": [3000, len(gp)], "inner": [496, len(idx)]},
        "independent_reference_bytes_equal": True,
        "fit_read_each": e1,
        "position_overlap": 0,
        "p_gd_id_overlap": 0,
        "p_gd_byte_overlap": 0,
        "fit_identity_ledger": "prior G2/NP disjointness evidence only",
        "fit_ordinals_sha": digest(iid),
        "gd_order_sha": digest(order),
    }
    return loaded["P"], pid, loaded["Gd"], gid, order, x, ft, c, codes, audit


class Monitor:
    def __init__(self, output, cfg):
        import psutil

        self.p = psutil.Process()
        self.start = time.perf_counter()
        self.f = output / "progress.jsonl"
        self.rss = 0
        self.cfg = cfg

    def measure(self):
        r = self.p.memory_info()
        self.rss = max(self.rss, r.rss, getattr(r, "peak_wset", 0))
        return {
            "at": now(),
            "elapsed_s": round(time.perf_counter() - self.start, 4),
            "rss_bytes": r.rss,
            "peak_rss_bytes": self.rss,
            "pid": os.getpid(),
        }

    def check(self):
        m = self.measure()
        lim = self.cfg["limits"]
        need(
            m["peak_rss_bytes"] <= lim["peak_rss_bytes"]
            and m["elapsed_s"] <= lim["runner_seconds"]
            and shutil.disk_usage(self.f.parent).free >= lim["min_free_bytes"],
            "resource gate",
        )
        return m

    def mark(self, phase, **details):
        event = dict(phase=phase, **self.check(), **details)
        with self.f.open("a", encoding="utf-8") as log:
            log.write(json.dumps(event, allow_nan=False, default=plain) + "\n")
            log.flush()
            os.fsync(log.fileno())
        print(json.dumps(event, default=plain), flush=True)
        return event
