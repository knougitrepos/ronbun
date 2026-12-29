"""Fixed-codebook diagnostics. No training operation or serialized Faiss objects."""

import numpy as np

from .contract import need, digest


def unit(x):
    import torch
    from torch.nn.functional import normalize

    y = normalize(torch.from_numpy(x), dim=1).numpy()
    need(np.isfinite(y).all() and np.max(np.abs(np.linalg.norm(y, axis=1) - 1)) <= 1e-6, "unit vectors")
    return np.ascontiguousarray(y)


def gallery(raw, label, order, n):
    import torch
    from research.btnet_g3.evaluator import accumulate_gallery_templates

    lab = np.asarray(label[order], dtype=np.int64)
    mat = np.ascontiguousarray(raw[order])
    result = accumulate_gallery_templates(torch.from_numpy(mat), torch.from_numpy(lab), n).unit.numpy()
    # Independent sequential float32 accumulation, no reordering within a template.
    acc = np.zeros((n, raw.shape[1]), np.float32)
    for vec, idx in zip(mat, lab, strict=True):
        acc[idx] += vec
    count = np.bincount(lab, minlength=n)
    need((count > 0).all(), "empty identity")
    ref = acc / count[:, None].astype(np.float32)
    ref = ref.astype(np.float64)
    ref /= np.linalg.norm(ref, axis=1)[:, None]
    err = np.max(np.abs(result.astype(np.float64) - ref))
    need(err <= 1e-6 and np.max(np.abs(np.linalg.norm(result, axis=1) - 1)) <= 1e-6, "gallery arithmetic")
    return np.ascontiguousarray(result), float(err)


def fixed_encoding(p, g, centers, original, atol):
    import faiss

    m, k, w = centers.shape
    need(k == 256 and m * w == p.shape[1] == g.shape[1], "PQ dimensions")
    pq = faiss.ProductQuantizer(m * w, m, 8)
    frozen = np.ascontiguousarray(centers).ravel()
    faiss.copy_array_to_vector(frozen, pq.centroids)
    need(np.array_equal(faiss.vector_to_array(pq.centroids), frozen), "Faiss centroid copy")
    pc = pq.compute_codes(p)
    gc = pq.compute_codes(g)
    need(np.array_equal(gc, original), "Gd reassignment differs from saved code")
    err = 0.0
    for vectors, codes in [(p, pc), (g, gc)]:
        sel = np.unique(np.linspace(0, len(vectors) - 1, min(64, len(vectors)), dtype=int))
        for j in range(m):
            v = vectors[sel, j * w : (j + 1) * w].astype(np.float64)
            d = np.sum((v[:, None] - centers[j, None].astype(np.float64)) ** 2, axis=2)
            err = max(err, float(np.max(d[np.arange(len(sel)), codes[sel, j]] - np.min(d, axis=1))))
    need(err <= atol, "FP64 code assignment distance gap")
    need(np.array_equal(faiss.vector_to_array(pq.centroids), frozen), "centroid mutation")
    dec = pq.decode(gc)
    need(
        np.array_equal(dec, centers[np.arange(m)[None, :], original, :].reshape(len(gc), m * w)),
        "Gd decode parity",
    )
    return (
        pc,
        dec,
        dict(
            assignment_max_gap=err,
            matched_byte_positions=gc.size,
            gd_decode_equal=True,
            centroids_changed=False,
            p_code_digest=digest(pc),
        ),
    )


def cell_stats(p, pid, pcode, centers, min_ids=10):
    """Estimate the table from P alone, never condition the fallback on gallery occupancy."""
    m, k, w = centers.shape
    need(
        p.shape == (len(pid), m * w)
        and pcode.shape == (len(pid), m)
        and (pcode < k).all()
        and (pcode >= 0).all()
        and len(pid) > 0,
        "cell inputs",
    )
    lab = np.unique(pid, return_inverse=True)[1].astype(np.int64)
    ids = int(lab.max()) + 1
    need(ids >= min_ids, "insufficient P identities")
    v = np.empty((m, k), np.float64)
    vb = np.empty(m, np.float64)
    sparse = np.zeros((m, k), bool)
    empty = np.zeros((m, k), bool)
    blocks = []
    for j in range(m):
        code = pcode[:, j].astype(np.int64)
        residual = p[:, w * j : w * (j + 1)].astype(np.float64) - centers[j, code].astype(np.float64)
        sq = np.einsum("ij,ij->i", residual, residual)
        n = np.bincount(code, minlength=k)
        unique, repeat = np.unique(code * ids + lab, return_counts=True)
        id_n = np.bincount(unique // ids, minlength=k)
        top = np.zeros(k, np.int64)
        np.maximum.at(top, unique // ids, repeat)
        hhi = (
            np.bincount(unique // ids, weights=repeat.astype(float) ** 2, minlength=k)
            / np.maximum(n, 1) ** 2
        )
        need(n.sum() == len(p) and np.isfinite(sq).all(), "P counts")
        vb[j] = sq.mean() / w
        sparse[j] = id_n < min_ids
        empty[j] = n == 0
        need(np.isfinite(vb[j]) and vb[j] > 0 and not np.all(sparse[j]), "entire block invalid")
        empirical = np.bincount(code, weights=sq, minlength=k) / (w * np.maximum(n, 1))
        means = np.stack([np.bincount(code, weights=col, minlength=k) for col in residual.T], axis=1)
        means /= np.maximum(n, 1)[:, None]
        mean_sq = np.sum(means**2, axis=1) / w
        v[j] = np.where(sparse[j], vb[j], empirical)
        need(
            np.isfinite(v[j]).all()
            and np.min(v[j]) >= 0
            and abs(np.dot(n, empirical) / len(code) - vb[j]) < 2e-12
            and np.min(empirical - mean_sq) >= -2e-12,
            "cell arithmetic",
        )
        active = n > 0
        blocks.append(
            dict(
                block=j,
                p_n=len(p),
                p_cells=int(active.sum()),
                p_empty=int(empty[j].sum()),
                p_under10=int(sparse[j].sum()),
                p_ids_min=int(id_n.min()),
                p_ids_median=float(np.median(id_n)),
                p_ids_max=int(id_n.max()),
                p_occupied_min=int(n[active].min()),
                p_occupied_max=int(n.max()),
                p_top_identity_share_max=float(np.max(top[active] / n[active])),
                p_identity_hhi_weighted=float(np.dot(n, hhi) / len(p)),
                v_block=vb[j],
                v_cells_min=v[j].min(),
                v_cells_max=v[j].max(),
                p_mean_residual_sq_per_dim=float(n @ mean_sq) / len(p),
                p_centered_per_dim=float(n @ (empirical - mean_sq)) / len(p),
            )
        )
    return v, vb, sparse, empty, blocks


def fallback_audit(sparse, empty, codes, max_fraction):
    ms = np.arange(codes.shape[1])[None, :]
    used = sparse[ms, codes]
    blank = empty[ms, codes]
    need(np.all(~blank | used), "empty cell not substituted")
    count = int(used.sum())
    return dict(
        total_positions=used.size,
        substitutions=count,
        empty_substitutions=int(blank.sum()),
        substituted_fraction=count / used.size,
        affected_templates=int(used.any(axis=1).sum()),
        passed=bool(count <= used.size * max_fraction),
    )


def describe_gallery(g, centers, codes, dec, v, vb, sparse, empty, blocks, limit):
    report = fallback_audit(sparse, empty, codes, limit)
    m, k, w = centers.shape
    gd_error = np.sum((g.astype(np.float64) - dec) ** 2, axis=1)
    for j, data in enumerate(blocks):
        c = codes[:, j]
        counts = np.bincount(c, minlength=k)
        target = g[:, j * w : (j + 1) * w].astype(np.float64) - centers[j, c]
        data.update(
            gd_occupied=int((counts > 0).sum()),
            gd_most_used=int(counts.max()),
            gd_fallback=int(sparse[j, c].sum()),
            gd_empty=int(empty[j, c].sum()),
            gd_real_mse_per_dim=np.mean(target**2),
            gd_predicted_mse_per_dim=v[j, c].mean(),
        )
    report.update(
        sparse_cells=int(sparse.sum()),
        empty_cells=int(empty.sum()),
        cells=sparse.size,
        p_mse_per_dim=float(vb.mean()),
        p_mean_residual_sq_per_dim=np.mean([row["p_mean_residual_sq_per_dim"] for row in blocks]),
        p_weighted_mean_hhi=np.mean([row["p_identity_hhi_weighted"] for row in blocks]),
        gd_mean_sq_l2=gd_error.mean(),
        gd_mse_per_dim=gd_error.mean() / g.shape[1],
        gd_mean_predicted_mse_per_dim=np.mean([x["gd_predicted_mse_per_dim"] for x in blocks]),
        gd_p95_sq_l2=np.quantile(gd_error, 0.95),
        gd_mean_c_norm2=np.mean(np.sum(dec.astype(float) ** 2, axis=1)),
        estimated_from="P_only",
        p_table_sha256_fp64=digest(v),
        p_block_sha256_fp64=digest(vb),
    )
    return report


def oracle_cells(p, pid, pc, centers, v, vb, sparse, min_ids):
    """Independent sort/reduce reference for all P cells using explicit denominators."""
    m, k, w = centers.shape
    maxerr = 0.0
    for j in range(m):
        order = np.lexsort((pid, pc[:, j]))
        labels = pid[order]
        col = pc[order, j].astype(np.int32)
        distinct = np.r_[True, (labels[1:] != labels[:-1]) | (col[1:] != col[:-1])]
        ids = np.zeros(k, int)
        np.add.at(ids, col[distinct], 1)
        need(np.array_equal(ids < min_ids, sparse[j]), "cell identity reference")
        diff = p[order, w * j : w * (j + 1)].astype(float) - centers[j, col]
        sq = (diff * diff).mean(axis=1)
        c0 = np.r_[0, 1 + np.flatnonzero(np.diff(col))]
        out = np.full(k, sq.mean())
        good = ids[col[c0]] >= min_ids
        out[col[c0[good]]] = (np.add.reduceat(sq, c0) / np.diff(np.r_[c0, len(sq)]))[good]
        maxerr = max(maxerr, abs(vb[j] - sq.mean()), np.abs(out - v[j]).max())
    need(maxerr < 2e-12, "independent P calculation")
    return dict(cells=int(v.size), abs_max=maxerr, distinct_id_reference=True)
