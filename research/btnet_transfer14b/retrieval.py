"""Use the 14-A scoring engine in memory. Each returned pack is a development role only."""

from pathlib import Path
import time

import numpy as np
import faiss

from research.btnet_d0.contract import G5, NP, need, norms, selected_read, digest
from research.btnet_d0.cells import gallery, unit
from research.btnet_rank14a.inputs import npz
from research.btnet_rank14a.scores import Engine, rank, oracle, err
from research.btnet_np.allocation import Queries
from .contract import dev, PRIOR, PROFILE, SCORES, prefix, COUNTS


def load_array(p):
    data = np.load(p, allow_pickle=False)
    need(np.isfinite(data).all(), "nonfinite array")
    return data


def engine(family, meta):
    p = dev(family)
    x = load_array(p / "Gd_raw.npy")
    br = load_array(p / "Gd_branch.npy")
    order = load_array(p / "Gd_branch_order.npy")
    n = load_array(p / "Gd_raw_norm.npy")
    need(
        x.shape == (61433, 512)
        and x.dtype == np.float32
        and n.min() > 0
        and np.array_equal(norms(x), n)
        and np.array_equal(br, meta["branch"])
        and np.array_equal(order, np.argsort(-br, kind="stable")),
        "gallery source",
    )
    g, gap = gallery(x, meta["identity"], order, 3000)
    centers = load_array(G5 / "raw" / family / "PQ64_centroids.npy")
    codes = load_array(G5 / "raw" / family / "PQ64_gd_codes.npy")
    need(
        centers.shape == (64, 256, 8)
        and centers.dtype == g.dtype == np.float32
        and codes.shape == (3000, 64)
        and codes.dtype == np.uint8,
        "fixed PQ",
    )
    pq = faiss.ProductQuantizer(512, 64, 8)
    faiss.copy_array_to_vector(np.ascontiguousarray(centers).ravel(), pq.centroids)
    need(
        np.array_equal(pq.compute_codes(g), codes)
        and np.array_equal(faiss.vector_to_array(pq.centroids), centers.ravel()),
        "Gd fixed codes",
    )
    c = pq.decode(codes)
    need(
        np.array_equal(c, centers[np.arange(64)[None, :], codes, :].reshape(3000, 512)),
        "decode",
    )
    rec = dict(
        family=family,
        matched_bytes=codes.size,
        book_bytes=centers.nbytes,
        gd_templates=len(g),
        order_digest=digest(order),
        max_arithmetic_gap=gap,
        training=False,
    )
    return (Engine(g, centers, codes), g.astype(float), c.astype(float)), rec


def subset(stage, fam, metadata, spec):
    if stage == "safety":
        x = load_array(dev(fam) / "safety_raw.npy")
        receipt = {
            "payload_bytes": x.nbytes,
            "selected_rows": len(x),
            "hash": digest(x),
            "whole_safety_only": True,
        }
    else:
        files = spec["segments"][stage][fam]
        tot = 62545 if stage == "validation_k" else 33754
        x, receipt = selected_read(Path(files["src"]), metadata["index"], total=tot)
        twin, rr = selected_read(Path(files["twin"]), metadata["index"], total=tot)
        need(
            receipt == rr
            and np.array_equal(x, twin)
            and not receipt["whole_mixed_file_read"],
            "selected rows versus archive",
        )
        if stage == "validation_k":
            need(receipt["runs"] == 645, "Kd validation runs")
        receipt["archive_selected_match"] = True
    need(x.shape == (COUNTS[stage][1], 512) and x.dtype == np.float32, "selected shape")
    base = prefix(stage, fam)
    features = npz(NP / (base + "features.npz"), [*metadata, "raw_norm", "fiqa_score"])
    need(
        all(np.array_equal(features[k], v) for k, v in metadata.items()),
        "feature keys/order",
    )
    need(
        np.array_equal(norms(x), features["raw_norm"])
        and features["raw_norm"].min() > 0,
        "raw norm",
    )
    feat = {k: features[k] for k in ("log2_res", "raw_norm", "fiqa_score")}
    need(
        all(v.shape == (len(x),) and np.isfinite(v).all() for v in feat.values()),
        "covariate shape",
    )
    reference = {}
    for name, profile in PRIOR.items():
        prev = npz(NP / (base + profile + ".npz"), ("score", "rank", "index"))
        need(
            prev["score"].dtype == np.float32
            and prev["rank"].dtype == np.int16
            and prev["score"].shape == prev["rank"].shape == (len(x),)
            and np.isfinite(prev["score"]).all()
            and np.array_equal(prev["index"], metadata["index"]),
            "prior row alignment",
        )
        reference[name] = prev
    return unit(x), feat, reference, receipt


def score_all(q, labels, objects, progress):
    engine0, g, c = objects
    n = len(q)
    known = labels is not None
    y = {k: np.empty(n, np.float64) for k in SCORES}
    ranks = {k: np.zeros(n, np.int16) for k in SCORES}
    maxima = {}
    ties = {k: 0 for k in SCORES}
    t0 = time.perf_counter()
    for start in range(0, n, 4096):
        e = min(n, start + 4096)
        orig = engine0.score("S_orig", q[start:e])
        for i in range(start, e, 256):
            j = min(e, i + 256)
            sl = slice(i, j)
            z = dict(
                S_orig=orig[i - start : j - start],
                S_l2adc=engine0.score("S_l2adc", q[sl]),
                S_ip=engine0.score("S_ip", q[sl]),
            )
            z["S_rcos"] = z["S_ip"] / engine0.norm
            check, _ = oracle(q[sl], g, c, engine0.norm, z)
            for a, x in check.items():
                maxima[a] = max(maxima.get(a, 0.0), float(x))
            for k, name in PROFILE.items():
                mat = z[name]
                need(np.isfinite(mat).all(), "score matrix")
                if known:
                    rk, val, tie = rank(mat, labels[sl], True)
                    y[k][sl] = val
                    ranks[k][sl] = rk
                    ties[k] += tie
                else:
                    y[k][sl] = np.max(mat, axis=1)
                    ties[k] += int(np.sum((mat == y[k][sl, None]).sum(1) > 1))
            if j in (512, 8192, 16384, n):
                progress(j, n, time.perf_counter() - t0)
    return y, ranks, maxima, ties


def collect(stage, fam, meta, spec, objects, progress):
    t = time.perf_counter()
    known = stage == "validation_k"
    q, features, ref, receipt = subset(stage, fam, meta, spec)
    u = meta["identity"]
    y, ranks, oracle_max, ties = score_all(q, u if known else None, objects, progress)
    parity = {}
    for k, v in ref.items():
        gap = err(y[k], v["score"])
        need(
            gap <= 2e-6 and np.array_equal(ranks[k], v["rank"]),
            "prior parity " + stage + " " + fam + " " + k,
        )
        parity[k] = dict(
            max_abs=gap,
            non_bit_identical=int((y[k] != v["score"]).sum()),
            rank_mismatch=0,
        )
    feat_hash = digest(features["fiqa_score"])
    data = {
        k: Queries(
            u, meta["group"], meta["fold"], y[k], ranks[k], features, meta["index"]
        )
        for k in SCORES
    }
    detail = dict(
        family=fam,
        stage=stage,
        n=len(q),
        ids=len(np.unique(u)),
        selection=receipt,
        prior=parity,
        oracle_max=oracle_max,
        ties=ties,
        fiqa_hash=feat_hash,
        elapsed_s=time.perf_counter() - t,
    )
    return data, detail
