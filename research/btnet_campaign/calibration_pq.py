"""PQ codec, exhaustive A1b Origin/ADC retrieval, 7-method calibration, and tie-safe matched-FP analysis."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from research.calibration.rejection import EMPIRICAL_THRESHOLD_RULE, choose_non_mated_fpir_threshold

METHODS_CORE = ("Constant", "FBCC")
METHODS_CONTROLS = ("Global-safe", "Norm", "Resolution", "Resolution+Norm", "Resolution+FIQA")
METHODS_ALL = ("Global-safe", "Constant", "Norm", "Resolution", "Resolution+Norm", "FBCC", "Resolution+FIQA")

# Feature tuple per continuous method: first feature gets 2-knot hinge spline, rest enter linearly.
METHOD_FEATURES: dict[str, tuple[str, ...]] = {
    "Constant": (),
    "Norm": ("raw_norm",),
    "Resolution": ("log2_res",),
    "Resolution+Norm": ("log2_res", "raw_norm"),
    "FBCC": ("fiqa_score",),
    "Resolution+FIQA": ("fiqa_score", "log2_res"),
}


@dataclass(frozen=True)
class FrozenRule:
    model: str
    profile: str
    score_space: str
    method: str
    target_pct: int
    features: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    primary_bounds: tuple[float, ...]
    primary_knots: tuple[float, ...]
    coefficients: tuple[float, ...]
    score_center: float
    score_scale: float
    safety_offset: float
    global_fit_cut: float | None
    global_safety_cut: float | None
    fit_non_mated_count: int
    safety_non_mated_count: int
    safety_fp: int
    safety_realized_fpir: float
    safety_target_met: bool
    optimizer_success: bool
    optimizer_iterations: int
    formal_fpir_guarantee: bool = False
    threshold_fit_on_test: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _design(rule: FrozenRule, features_dict: dict[str, np.ndarray]) -> np.ndarray:
    if not rule.features:
        first_arr = next(iter(features_dict.values()))
        return np.ones((len(first_arr), 1), dtype=np.float64)
    cols = [np.asarray(features_dict[name], dtype=np.float64) for name in rule.features]
    values = np.column_stack(cols)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite features for {rule.method}")
    z = (values - np.asarray(rule.centers, dtype=np.float64)) / np.asarray(rule.scales, dtype=np.float64)
    z[:, 0] = np.clip(z[:, 0], rule.primary_bounds[0], rule.primary_bounds[1])
    parts = [np.ones(len(z), dtype=np.float64), z[:, 0]]
    for knot in rule.primary_knots:
        parts.append(np.maximum(z[:, 0] - knot, 0.0))
    for j in range(1, z.shape[1]):
        parts.append(z[:, j])
    return np.column_stack(parts)


def predict_rule(rule: FrozenRule, features_dict: dict[str, np.ndarray]) -> np.ndarray:
    if rule.method == "Global-safe":
        n = len(next(iter(features_dict.values())))
        return np.full(n, float(rule.safety_offset), dtype=np.float64)
    x = _design(rule, features_dict)
    beta = np.asarray(rule.coefficients, dtype=np.float64)
    tau = rule.score_center + rule.score_scale * (x @ beta) + rule.safety_offset
    if not np.isfinite(tau).all():
        raise ValueError(f"Non-finite predicted thresholds for {rule.method}")
    return tau


def _heldout_safety_offset(scores: np.ndarray, safety_base: np.ndarray, target_fpir: float) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    safety_base = np.asarray(safety_base, dtype=np.float64)
    residual = scores - safety_base
    offset = max(
        0.0,
        float(choose_non_mated_fpir_threshold(residual, np.zeros(len(residual), dtype=bool), target_fpir=target_fpir)),
    )
    adjustment = max(float(np.max(np.abs(np.spacing(safety_base)))), np.finfo(float).eps)
    for _ in range(16):
        if np.mean(scores >= safety_base + offset) <= target_fpir:
            return float(offset)
        offset += adjustment
        adjustment *= 2.0
    raise RuntimeError("Held-out safety rounding guard failed")


def fit_threshold_rule(
    *,
    model: str,
    profile: str,
    score_space: str,
    method: str,
    target_pct: int,
    fit_scores: np.ndarray,
    fit_features: dict[str, np.ndarray],
    safety_scores: np.ndarray,
    safety_features: dict[str, np.ndarray],
    knot_quantiles: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0),
    smoothing: float = 0.01,
    ridge: float = 0.001,
    max_iterations: int = 2000,
) -> FrozenRule:
    """Fit one frozen threshold rule on explicit fit_U + held-out safety_U only."""
    if method not in METHODS_ALL:
        raise ValueError(f"Unknown method: {method}")
    target_fpir = target_pct / 100.0
    fit_y = np.asarray(fit_scores, dtype=np.float64)
    saf_y = np.asarray(safety_scores, dtype=np.float64)
    if len(fit_y) < 20 or len(saf_y) < 20:
        raise ValueError("Insufficient fit/safety samples")
    if not (np.isfinite(fit_y).all() and np.isfinite(saf_y).all()):
        raise ValueError("Non-finite calibration scores")

    if method == "Global-safe":
        fit_cut = float(choose_non_mated_fpir_threshold(fit_y, np.zeros(len(fit_y), dtype=bool), target_fpir=target_fpir))
        saf_cut = float(choose_non_mated_fpir_threshold(saf_y, np.zeros(len(saf_y), dtype=bool), target_fpir=target_fpir))
        final_cut = max(fit_cut, saf_cut)
        saf_fp = int((saf_y >= final_cut).sum())
        saf_fpir = saf_fp / len(saf_y)
        if not (saf_fp * 100 <= target_pct * len(saf_y)):
            raise RuntimeError(f"Global-safe violated safety budget: {saf_fp}/{len(saf_y)} > {target_pct}%")
        return FrozenRule(
            model=model, profile=profile, score_space=score_space, method=method,
            target_pct=target_pct, features=(), centers=(), scales=(),
            primary_bounds=(), primary_knots=(), coefficients=(),
            score_center=0.0, score_scale=1.0, safety_offset=final_cut,
            global_fit_cut=fit_cut, global_safety_cut=saf_cut,
            fit_non_mated_count=len(fit_y), safety_non_mated_count=len(saf_y),
            safety_fp=saf_fp, safety_realized_fpir=saf_fpir, safety_target_met=True,
            optimizer_success=True, optimizer_iterations=0,
        )

    features = METHOD_FEATURES[method]
    centers = scales = bounds = knots = ()
    if features:
        values = np.column_stack([np.asarray(fit_features[f], dtype=np.float64) for f in features])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite fit features for {method}")
        c_arr = np.median(values, axis=0)
        s_arr = np.quantile(values, 0.75, axis=0) - np.quantile(values, 0.25, axis=0)
        s_arr = np.where(s_arr > 1e-12, s_arr, 1.0)
        q0 = (values[:, 0] - c_arr[0]) / s_arr[0]
        bounds = (float(q0.min()), float(q0.max()))
        knots = tuple(float(v) for v in np.quantile(q0, knot_quantiles))
        centers = tuple(float(v) for v in c_arr)
        scales = tuple(float(v) for v in s_arr)

    ycenter = float(np.median(fit_y))
    yscale = max(float(np.std(fit_y)), 1e-6)
    base_model = FrozenRule(
        model=model, profile=profile, score_space=score_space, method=method,
        target_pct=target_pct, features=features, centers=centers, scales=scales,
        primary_bounds=bounds, primary_knots=knots, coefficients=(),
        score_center=ycenter, score_scale=yscale, safety_offset=0.0,
        global_fit_cut=None, global_safety_cut=None,
        fit_non_mated_count=len(fit_y), safety_non_mated_count=len(saf_y),
        safety_fp=0, safety_realized_fpir=0.0, safety_target_met=False,
        optimizer_success=False, optimizer_iterations=0,
    )
    design = _design(base_model, fit_features)
    constant_primary = bool(features) and bounds == (0.0, 0.0) and len(features) == 1
    x = np.ascontiguousarray(design[:, :1]) if constant_primary else design
    y = (fit_y - ycenter) / yscale
    quantile = 1.0 - target_fpir

    def objective(beta: np.ndarray):
        residual = y - x @ beta
        loss = (
            np.mean(smoothing * np.logaddexp(0.0, residual / smoothing) + (quantile - 1.0) * residual)
            + ridge * (beta[1:] @ beta[1:]) / 2.0
        )
        grad = -(x.T @ (expit(residual / smoothing) + quantile - 1.0)) / len(x)
        grad[1:] += ridge * beta[1:]
        return loss, grad

    initial = np.zeros(x.shape[1], dtype=np.float64)
    initial[0] = np.quantile(y, quantile)
    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            objective, initial, jac=True, method="L-BFGS-B",
            options={"maxiter": int(max_iterations), "ftol": 1e-12, "gtol": 1e-8},
        )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Continuous fit did not converge for {model}/{profile}/{method}/{target_pct}%: {result.message}")
    coeffs = tuple(float(v) for v in result.x) + (0.0,) * (design.shape[1] - x.shape[1])
    fitted = FrozenRule(
        **{**base_model.as_dict(), "coefficients": coeffs, "optimizer_success": True, "optimizer_iterations": int(result.nit)}
    )
    safety_base = predict_rule(fitted, safety_features)
    offset = _heldout_safety_offset(saf_y, safety_base, target_fpir)
    final = FrozenRule(**{**fitted.as_dict(), "safety_offset": offset})
    saf_tau = predict_rule(final, safety_features)
    saf_fp = int((saf_y >= saf_tau).sum())
    saf_fpir = saf_fp / len(saf_y)
    if not (saf_fp * 100 <= target_pct * len(saf_y)):
        raise RuntimeError(f"Safety budget violated after offset: {saf_fp}/{len(saf_y)} > {target_pct}%")
    return FrozenRule(
        **{
            **final.as_dict(),
            "safety_fp": saf_fp,
            "safety_realized_fpir": saf_fpir,
            "safety_target_met": True,
        }
    )


def fit_pq_codec(p_unit: np.ndarray, m: int, *, nbits: int = 8, seed: int = 8972, niter: int = 25, nredo: int = 1):
    """Train Faiss IndexPQ strictly on P unit vectors (single-threaded deterministic)."""
    import faiss

    faiss.omp_set_num_threads(1)
    mat = np.ascontiguousarray(p_unit, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[1] != 512 or not np.isfinite(mat).all():
        raise ValueError("Expected finite (N, 512) float32 P unit vectors")
    index = faiss.IndexPQ(512, int(m), int(nbits))
    index.pq.cp.seed = int(seed)
    index.pq.cp.niter = int(niter)
    index.pq.cp.nredo = int(nredo)
    index.train(mat)
    if not index.is_trained:
        raise RuntimeError(f"Faiss PQ train failed M={m}")
    centroids = faiss.vector_to_array(index.pq.centroids).reshape(m, 1 << nbits, 512 // m).astype(np.float32).copy()
    p_codes = index.sa_encode(mat)
    p_rec = index.sa_decode(p_codes)
    p_mse = float(np.mean(np.sum((mat - p_rec) ** 2, axis=1)))
    code_usage = [int(len(np.unique(p_codes[:, j]))) for j in range(m)]
    ser_bytes = int(len(faiss.serialize_index(index)))
    return index, centroids, {
        "m": m,
        "nbits": nbits,
        "subspace_dim": 512 // m,
        "seed": seed,
        "niter": niter,
        "nredo": nredo,
        "p_train_count": int(mat.shape[0]),
        "p_reconstruction_sq_l2_mean": p_mse,
        "p_code_usage_min_mean_max": [min(code_usage), float(np.mean(code_usage)), max(code_usage)],
        "centroid_bytes": int(centroids.nbytes),
        "faiss_serialized_bytes": ser_bytes,
    }


def _adc_scores_chunk(q_chunk: np.ndarray, centroids: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Exact float32 ADC negative-squared-L2 scores ``-sum_m ||q_m - c_{m, code_{g,m}}||^2``.

    ``q_chunk``: (B, 512) float32, ``centroids``: (M, 256, d_s) float32, ``codes``: (G, M) uint8.
    Returns (B, G) float32 negative squared L2 distances (higher is better).
    """
    b = q_chunk.shape[0]
    m, k, d_s = centroids.shape
    g = codes.shape[0]
    q_sub = q_chunk.reshape(b, m, d_s)
    # ||q_m||^2 + ||c||^2 - 2 q_m . c is fast, compute direct diff for maximum numerical match with Faiss
    dist_sq = np.zeros((b, g), dtype=np.float32)
    for j in range(m):
        # qj: (B, d_s), cj: (256, d_s)
        qj = q_sub[:, j, :]
        cj = centroids[j]
        # Exact per-entry squared L2 LUT: (B, 256)
        diff = qj[:, None, :] - cj[None, :, :]
        lut = np.sum(diff * diff, axis=2, dtype=np.float32)
        dist_sq += lut[:, codes[:, j]]
    return -dist_sq


def verify_adc_against_faiss(index, centroids: np.ndarray, gallery_codes: np.ndarray, sample_queries: np.ndarray, *, atol: float = 1e-5) -> dict:
    """Cross-verify LUT ADC scoring against native ``faiss.IndexPQ.search(k=20)``."""
    import faiss

    faiss.omp_set_num_threads(1)
    ser = faiss.serialize_index(index)
    tmp = faiss.deserialize_index(ser)
    codes_u8 = np.ascontiguousarray(gallery_codes, dtype=np.uint8)
    tmp.ntotal = int(codes_u8.shape[0])
    tmp.codes.resize(int(codes_u8.size))
    faiss.copy_array_to_vector(codes_u8.ravel(), tmp.codes)
    q = np.ascontiguousarray(sample_queries[:256], dtype=np.float32)
    faiss_d, faiss_i = tmp.search(q, 20)
    lut_scores = _adc_scores_chunk(q, centroids, codes_u8)
    # Compare exact negative distances at Faiss-returned indices
    lut_at_faiss = np.take_along_axis(lut_scores, faiss_i, axis=1)
    max_abs = float(np.max(np.abs((-faiss_d) - lut_at_faiss)))
    if not (math.isfinite(max_abs) and max_abs <= atol):
        raise RuntimeError(f"PQ ADC LUT vs Faiss mismatch: max_abs={max_abs} > {atol}")
    # Check deterministic top-20 set match (ignore pure float-tie order if score identical)
    exact_id_match = 0
    for row in range(len(q)):
        if np.array_equal(np.argsort(-lut_scores[row], kind="stable")[:20], faiss_i[row]):
            exact_id_match += 1
    return {"samples": len(q), "max_abs_diff": max_abs, "exact_top20_order_match": exact_id_match, "ok": True}


def _rank_block_a1b_np(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic A1b ranking: score desc, gallery_idx asc. Returns (top_ids<=20 flag, true_scores, true_ranks)."""
    n, m = scores.shape
    ts = scores[np.arange(n), labels]
    higher = scores > ts[:, None]
    same = scores == ts[:, None]
    col = np.arange(m, dtype=np.int64)[None, :]
    ranks = 1 + higher.sum(axis=1) + (same & (col < labels[:, None])).sum(axis=1)
    return (ranks <= 20), ts.astype(np.float32), ranks.astype(np.int64)


@torch.no_grad()
def search_origin_a1b(
    query_unit: np.ndarray,
    gallery_unit: np.ndarray,
    *,
    query_labels: np.ndarray | None = None,
    chunk_size: int = 4096,
) -> dict[str, np.ndarray]:
    q_t = torch.from_numpy(np.ascontiguousarray(query_unit, dtype=np.float32))
    g_t = torch.from_numpy(np.ascontiguousarray(gallery_unit, dtype=np.float32))
    n = q_t.shape[0]
    m = g_t.shape[0]
    if query_labels is None:
        u_max = np.empty(n, dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            u_max[s:e] = torch.mm(q_t[s:e], g_t.T).max(dim=1).values.numpy()
        return {"u_max": u_max}
    true_scores = np.empty(n, dtype=np.float32)
    true_ranks = np.empty(n, dtype=np.int64)
    col = torch.arange(m)[None, :]
    lbl_t = torch.from_numpy(np.ascontiguousarray(query_labels, dtype=np.int64))
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        lbl = lbl_t[s:e]
        sim = torch.mm(q_t[s:e], g_t.T)
        ts = sim.gather(1, lbl[:, None])
        rk = 1 + (sim > ts).sum(dim=1) + ((sim == ts) & (col < lbl[:, None])).sum(dim=1)
        true_scores[s:e] = ts[:, 0].numpy()
        true_ranks[s:e] = rk.numpy()
    return {"true_scores": true_scores, "true_ranks": true_ranks, "top20": true_ranks <= 20}


def search_pq_adc_a1b(
    query_unit: np.ndarray,
    centroids: np.ndarray,
    gallery_codes: np.ndarray,
    *,
    query_labels: np.ndarray | None = None,
    chunk_size: int = 2048,
) -> dict[str, np.ndarray]:
    q = np.ascontiguousarray(query_unit, dtype=np.float32)
    codes = np.ascontiguousarray(gallery_codes, dtype=np.uint8)
    n = q.shape[0]
    if query_labels is None:
        u_max = np.empty(n, dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            sc = _adc_scores_chunk(q[s:e], centroids, codes)
            u_max[s:e] = np.max(sc, axis=1)
        return {"u_max": u_max}
    lbls = np.asarray(query_labels, dtype=np.int64)
    true_scores = np.empty(n, dtype=np.float32)
    true_ranks = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        sc = _adc_scores_chunk(q[s:e], centroids, codes)
        _t20, ts, rk = _rank_block_a1b_np(sc, lbls[s:e])
        true_scores[s:e] = ts
        true_ranks[s:e] = rk
    return {"true_scores": true_scores, "true_ranks": true_ranks, "top20": true_ranks <= 20}


def attainable_counts(residuals: np.ndarray) -> np.ndarray:
    _, counts = np.unique(np.asarray(residuals, dtype=np.float64), return_counts=True)
    return np.r_[0, np.cumsum(counts[::-1])]


def non_splitting_cutoff(residuals: np.ndarray, count: int) -> tuple[float, int]:
    u = np.sort(np.asarray(residuals, dtype=np.float64))[::-1]
    n = len(u)
    if not (0 <= count < n):
        raise ValueError(f"Invalid matched FP count {count}/{n}")
    if count > 0 and u[count - 1] == u[count]:
        raise ValueError("Cutoff would split a tie group")
    rejected = float(u[count])
    cut = float(np.nextafter(rejected, math.inf))
    actual_fp = int(np.count_nonzero(u >= cut))
    if actual_fp != count:
        raise RuntimeError(f"Replay FP mismatch: {actual_fp} != {count}")
    ties = int(np.count_nonzero(u == rejected))
    return cut, ties


def wilson_ci95(successes: int, total: int) -> tuple[float, float]:
    """Image-independence reference Wilson 95% CI (proportion in %)."""
    if total <= 0:
        return (math.nan, math.nan)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))
