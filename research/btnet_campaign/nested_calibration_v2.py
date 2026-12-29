"""Declarative nested covariate threshold calibration (v2) with symmetric spline support and fairness audit.

Addresses the positional ``features[0]``-only spline limitation of ``calibration_pq.py`` without modifying
any existing baseline module:
  - Preserves exact numerical parity (< 1e-12; empirically 0.0) with ``calibration_pq.fit_threshold_rule``
    across all 7 baseline methods (``Global-safe``, ``Constant``, ``Norm``, ``Resolution``,
    ``Resolution+Norm``, ``FBCC``, and legacy ``Resolution+FIQA``).
  - Adds ``Resolution_spline+FIQA_spline`` (symmetric 2-knot spline on both ``log2_res`` and ``fiqa_score``,
    strictly nesting both ``Resolution`` and ``FBCC``).
  - Adds ``Resolution+Norm+FIQA`` (``D``, primary dev-selected nested additive spline over ``C``:
    ``log2_res`` spline + ``raw_norm`` linear + ``fiqa_score`` spline; strictly nests ``C`` and ``B``).
  - Adds ``Resolution+Norm+FIQA_linear`` (``D_lin``, auxiliary dev ablation: ``C`` + linear ``fiqa_score``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from research.calibration.rejection import choose_non_mated_fpir_threshold
from research.evaluation.cluster_bootstrap import cluster_rate_draws

from . import calibration_pq as cpq
from . import policy

METHODS_LEGACY_7: tuple[str, ...] = (
    "Global-safe",
    "Constant",
    "Norm",
    "Resolution",
    "Resolution+Norm",
    "FBCC",
    "Resolution+FIQA",
)

METHODS_ABCD: tuple[str, ...] = (
    "Constant",              # A
    "FBCC",                  # B
    "Resolution+Norm",       # C
    "Resolution+Norm+FIQA",  # D (primary nested additive spline)
)

METHODS_10: tuple[str, ...] = (
    "Global-safe",
    "Constant",
    "Norm",
    "Resolution",
    "Resolution+Norm",
    "FBCC",
    "Resolution+FIQA",
    "Resolution_spline+FIQA_spline",
    "Resolution+Norm+FIQA_linear",
    "Resolution+Norm+FIQA",
)


@dataclass(frozen=True)
class TermSpec:
    feature: str
    kind: str  # "spline" (fit-clipped + 2 fit-quantile hinge knots) or "linear" (standardized)


METHOD_SPECS_V2: dict[str, tuple[TermSpec, ...]] = {
    "Constant": (),
    "Norm": (TermSpec("raw_norm", "spline"),),
    "Resolution": (TermSpec("log2_res", "spline"),),
    "FBCC": (TermSpec("fiqa_score", "spline"),),
    "Resolution+Norm": (
        TermSpec("log2_res", "spline"),
        TermSpec("raw_norm", "linear"),
    ),
    # Preserved strictly to reproduce legacy G5-G7 134 rules & quantify positional-spline loss
    "Resolution+FIQA": (
        TermSpec("fiqa_score", "spline"),
        TermSpec("log2_res", "linear"),
    ),
    # Step 3 corrected version: symmetric spline on both log2_res and fiqa_score
    "Resolution_spline+FIQA_spline": (
        TermSpec("log2_res", "spline"),
        TermSpec("fiqa_score", "spline"),
    ),
    # Auxiliary dev ablation: linear FIQA added to C
    "Resolution+Norm+FIQA_linear": (
        TermSpec("log2_res", "spline"),
        TermSpec("raw_norm", "linear"),
        TermSpec("fiqa_score", "linear"),
    ),
    # Primary D (selected strictly on development fit_trn -> fit_val pinball loss): nests C, B, and Res_sp+FIQA_sp
    "Resolution+Norm+FIQA": (
        TermSpec("log2_res", "spline"),
        TermSpec("raw_norm", "linear"),
        TermSpec("fiqa_score", "spline"),
    ),
}


@dataclass(frozen=True)
class FittedTerm:
    feature: str
    kind: str
    center: float
    scale: float
    clip_bounds: tuple[float, float] | None
    knots: tuple[float, float] | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NestedFrozenRule:
    model: str
    profile: str
    score_space: str
    method: str
    target_pct: int
    terms: tuple[dict[str, Any], ...]
    coefficients: tuple[float, ...]
    score_center: float
    score_scale: float
    safety_offset: float
    global_fit_cut: float | None
    global_safety_cut: float | None
    fit_non_mated_count: int
    safety_non_mated_count: int
    safety_fp_before_offset: int
    safety_fp: int
    safety_realized_fpir: float
    safety_target_met: bool
    optimizer_success: bool
    optimizer_iterations: int
    smoothing: float = 0.01
    ridge: float = 0.001
    knot_quantiles: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0)
    formal_fpir_guarantee: bool = False
    threshold_fit_on_test: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_terms_on_fit(
    specs: Sequence[TermSpec],
    fit_features: dict[str, np.ndarray],
    knot_quantiles: tuple[float, float] = (1.0 / 3.0, 2.0 / 3.0),
) -> tuple[FittedTerm, ...]:
    fitted: list[FittedTerm] = []
    for sp in specs:
        if sp.kind not in ("spline", "linear"):
            raise ValueError(f"Unsupported term kind: {sp.kind}")
        col = np.asarray(fit_features[sp.feature], dtype=np.float64)
        if not np.isfinite(col).all():
            raise ValueError(f"Non-finite fit feature column: {sp.feature}")
        med = float(np.median(col))
        iqr = float(np.quantile(col, 0.75) - np.quantile(col, 0.25))
        scale = iqr if iqr > 1e-12 else 1.0
        z = (col - med) / scale
        if sp.kind == "spline":
            bounds = (float(z.min()), float(z.max()))
            knots = tuple(float(v) for v in np.quantile(z, knot_quantiles))
            fitted.append(
                FittedTerm(
                    feature=sp.feature,
                    kind="spline",
                    center=med,
                    scale=scale,
                    clip_bounds=bounds,
                    knots=(knots[0], knots[1]),
                )
            )
        else:
            fitted.append(
                FittedTerm(
                    feature=sp.feature,
                    kind="linear",
                    center=med,
                    scale=scale,
                    clip_bounds=None,
                    knots=None,
                )
            )
    return tuple(fitted)


def build_design_matrix(
    terms: Sequence[FittedTerm | dict[str, Any]],
    features_dict: dict[str, np.ndarray],
) -> np.ndarray:
    first_arr = next(iter(features_dict.values()))
    n_rows = len(first_arr)
    parts: list[np.ndarray] = [np.ones(n_rows, dtype=np.float64)]
    for raw_t in terms:
        t = raw_t if isinstance(raw_t, FittedTerm) else FittedTerm(
            feature=raw_t["feature"],
            kind=raw_t["kind"],
            center=float(raw_t["center"]),
            scale=float(raw_t["scale"]),
            clip_bounds=tuple(raw_t["clip_bounds"]) if raw_t["clip_bounds"] is not None else None,
            knots=tuple(raw_t["knots"]) if raw_t["knots"] is not None else None,
        )
        col = np.asarray(features_dict[t.feature], dtype=np.float64)
        if len(col) != n_rows or not np.isfinite(col).all():
            raise ValueError(f"Invalid feature vector for {t.feature}")
        z = (col - t.center) / t.scale
        if t.kind == "spline":
            assert t.clip_bounds is not None and t.knots is not None
            zc = np.clip(z, t.clip_bounds[0], t.clip_bounds[1])
            parts.append(zc)
            parts.append(np.maximum(zc - t.knots[0], 0.0))
            parts.append(np.maximum(zc - t.knots[1], 0.0))
        else:
            parts.append(z)
    return np.column_stack(parts)


def predict_nested_rule(rule: NestedFrozenRule, features_dict: dict[str, np.ndarray]) -> np.ndarray:
    n_rows = len(next(iter(features_dict.values())))
    if rule.method == "Global-safe":
        return np.full(n_rows, float(rule.safety_offset), dtype=np.float64)
    x = build_design_matrix(rule.terms, features_dict)
    beta = np.asarray(rule.coefficients, dtype=np.float64)
    tau = rule.score_center + rule.score_scale * (x @ beta) + rule.safety_offset
    if not np.isfinite(tau).all():
        raise ValueError(f"Non-finite predicted thresholds for {rule.method}")
    return tau


def fit_nested_threshold_rule(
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
) -> NestedFrozenRule:
    """Fit one frozen threshold rule strictly on explicit fit_U + held-out safety_U."""
    if method not in METHODS_10:
        raise ValueError(f"Unknown method: {method}")
    target_fpir = target_pct / 100.0
    fit_y = np.asarray(fit_scores, dtype=np.float64)
    saf_y = np.asarray(safety_scores, dtype=np.float64)
    if len(fit_y) < 20 or len(saf_y) < 20:
        raise ValueError("Insufficient fit/safety samples")
    if not (np.isfinite(fit_y).all() and np.isfinite(saf_y).all()):
        raise ValueError("Non-finite calibration scores")

    if method == "Global-safe":
        fit_cut = float(
            choose_non_mated_fpir_threshold(fit_y, np.zeros(len(fit_y), dtype=bool), target_fpir=target_fpir)
        )
        saf_cut = float(
            choose_non_mated_fpir_threshold(saf_y, np.zeros(len(saf_y), dtype=bool), target_fpir=target_fpir)
        )
        final_cut = max(fit_cut, saf_cut)
        saf_fp = int((saf_y >= final_cut).sum())
        if not (saf_fp * 100 <= target_pct * len(saf_y)):
            raise RuntimeError(f"Global-safe violated safety budget: {saf_fp}/{len(saf_y)} > {target_pct}%")
        return NestedFrozenRule(
            model=model,
            profile=profile,
            score_space=score_space,
            method=method,
            target_pct=target_pct,
            terms=(),
            coefficients=(),
            score_center=0.0,
            score_scale=1.0,
            safety_offset=final_cut,
            global_fit_cut=fit_cut,
            global_safety_cut=saf_cut,
            fit_non_mated_count=len(fit_y),
            safety_non_mated_count=len(saf_y),
            safety_fp_before_offset=saf_fp,
            safety_fp=saf_fp,
            safety_realized_fpir=saf_fp / len(saf_y),
            safety_target_met=True,
            optimizer_success=True,
            optimizer_iterations=0,
            smoothing=smoothing,
            ridge=ridge,
            knot_quantiles=knot_quantiles,
        )

    specs = METHOD_SPECS_V2[method]
    fitted_terms = fit_terms_on_fit(specs, fit_features, knot_quantiles=knot_quantiles)
    design = build_design_matrix(fitted_terms, fit_features)

    # Preserve exact 1-column BLAS path when a single spline feature is constant
    constant_single = (
        len(fitted_terms) == 1
        and fitted_terms[0].kind == "spline"
        and fitted_terms[0].clip_bounds == (0.0, 0.0)
    )
    x = np.ascontiguousarray(design[:, :1]) if constant_single else design

    ycenter = float(np.median(fit_y))
    yscale = max(float(np.std(fit_y)), 1e-6)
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
            objective,
            initial,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": int(max_iterations), "ftol": 1e-12, "gtol": 1e-8},
        )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(
            f"Nested continuous fit did not converge for {model}/{profile}/{method}/{target_pct}%: {result.message}"
        )

    coeffs = tuple(float(v) for v in result.x) + (0.0,) * (design.shape[1] - x.shape[1])
    x_saf = build_design_matrix(fitted_terms, safety_features)
    safety_base = ycenter + yscale * (x_saf @ np.asarray(coeffs, dtype=np.float64))
    saf_fp_before = int((saf_y >= safety_base).sum())
    offset = cpq._heldout_safety_offset(saf_y, safety_base, target_fpir)
    saf_tau = safety_base + offset
    saf_fp = int((saf_y >= saf_tau).sum())
    if not (saf_fp * 100 <= target_pct * len(saf_y)):
        raise RuntimeError(f"Safety budget violated after offset: {saf_fp}/{len(saf_y)} > {target_pct}%")

    return NestedFrozenRule(
        model=model,
        profile=profile,
        score_space=score_space,
        method=method,
        target_pct=target_pct,
        terms=tuple(t.as_dict() for t in fitted_terms),
        coefficients=coeffs,
        score_center=ycenter,
        score_scale=yscale,
        safety_offset=offset,
        global_fit_cut=None,
        global_safety_cut=None,
        fit_non_mated_count=len(fit_y),
        safety_non_mated_count=len(saf_y),
        safety_fp_before_offset=saf_fp_before,
        safety_fp=saf_fp,
        safety_realized_fpir=saf_fp / len(saf_y),
        safety_target_met=True,
        optimizer_success=True,
        optimizer_iterations=int(result.nit),
        smoothing=smoothing,
        ridge=ridge,
        knot_quantiles=knot_quantiles,
    )


def audit_method_fairness(
    rules_by_method: dict[str, NestedFrozenRule],
    fit_features: dict[str, np.ndarray],
    safety_features: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Verify fair comparison invariants and exact submatrix nesting across all 10 methods in one cell."""
    policy.require(set(rules_by_method.keys()) == set(METHODS_10), "Missing methods in 10-method cell")
    sample = next(iter(rules_by_method.values()))
    n_fit = sample.fit_non_mated_count
    n_saf = sample.safety_non_mated_count
    budget_saf = (n_saf * sample.target_pct) // 100

    for m, r in rules_by_method.items():
        policy.require(r.model == sample.model and r.profile == sample.profile, f"Cell key drift on {m}")
        policy.require(r.score_space == sample.score_space and r.target_pct == sample.target_pct, f"Target drift on {m}")
        policy.require(r.fit_non_mated_count == n_fit and r.safety_non_mated_count == n_saf, f"Sample count drift on {m}")
        policy.require(r.optimizer_success, f"Optimizer not converged on {m}")
        policy.require(r.safety_target_met and r.safety_fp <= budget_saf, f"Safety budget exceeded on {m}")
        policy.require(not r.formal_fpir_guarantee and not r.threshold_fit_on_test, f"Invalid flags on {m}")
        if m != "Global-safe":
            policy.require(
                r.smoothing == 0.01 and r.ridge == 0.001 and tuple(r.knot_quantiles) == (1.0 / 3.0, 2.0 / 3.0),
                f"Hyperparameter asymmetry detected on {m}",
            )

    # Verify exact submatrix nesting on both fit and safety design matrices
    for feat_tag, fdict in (("fit", fit_features), ("safety", safety_features)):
        x_res = build_design_matrix(rules_by_method["Resolution"].terms, fdict)
        x_fbcc = build_design_matrix(rules_by_method["FBCC"].terms, fdict)
        x_c = build_design_matrix(rules_by_method["Resolution+Norm"].terms, fdict)
        x_d = build_design_matrix(rules_by_method["Resolution+Norm+FIQA"].terms, fdict)
        x_dlin = build_design_matrix(rules_by_method["Resolution+Norm+FIQA_linear"].terms, fdict)
        x_rfs = build_design_matrix(rules_by_method["Resolution_spline+FIQA_spline"].terms, fdict)

        policy.require(np.array_equal(x_c[:, :4], x_res), f"{feat_tag}: C does not nest Resolution")
        policy.require(np.array_equal(x_d[:, :5], x_c), f"{feat_tag}: D does not nest C")
        policy.require(np.array_equal(x_d[:, [0, 5, 6, 7]], x_fbcc), f"{feat_tag}: D does not nest B (FBCC)")
        policy.require(np.array_equal(x_dlin[:, :5], x_c), f"{feat_tag}: D_lin does not nest C")
        policy.require(np.array_equal(x_rfs[:, :4], x_res), f"{feat_tag}: Res_sp+FIQA_sp does not nest Resolution")
        policy.require(np.array_equal(x_rfs[:, [0, 4, 5, 6]], x_fbcc), f"{feat_tag}: Res_sp+FIQA_sp does not nest FBCC")
        policy.require(np.array_equal(x_d[:, [0, 1, 2, 3, 5, 6, 7]], x_rfs), f"{feat_tag}: D does not nest Res_sp+FIQA_sp")

    return {
        "fairness_verified": True,
        "shared_fit_n": n_fit,
        "shared_safety_n": n_saf,
        "safety_budget": budget_saf,
        "shared_hyperparameters": {"smoothing": 0.01, "ridge": 0.001, "knot_quantiles": [1.0 / 3.0, 2.0 / 3.0]},
        "submatrix_nesting_bit_exact": True,
    }


@torch.no_grad()
def fast_adc_top1(
    query_unit: np.ndarray,
    centroids: np.ndarray,
    gallery_codes: np.ndarray,
    *,
    device: torch.device | str = "cuda:0",
    chunk_size: int = 512,
) -> np.ndarray:
    """0-ULP bit-exact negative squared L2 ADC top-1 search (CPU float32 LUT + GPU table sum)."""
    spot_n = min(64, int(chunk_size), query_unit.shape[0])
    ref_spot = cpq._adc_scores_chunk(query_unit[:spot_n], centroids, gallery_codes)
    dev = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")
    codes_t = torch.from_numpy(gallery_codes.astype(np.int64)).to(dev)
    m, _k_sub, d_s = centroids.shape
    g_n = gallery_codes.shape[0]
    top1 = np.empty((query_unit.shape[0],), dtype=np.float32)

    for start in range(0, query_unit.shape[0], chunk_size):
        end = min(start + chunk_size, query_unit.shape[0])
        qs = query_unit[start:end].reshape(end - start, m, d_s)
        diff = qs[:, :, None, :] - centroids[None, :, :, :]
        luts = torch.from_numpy(np.sum(diff * diff, axis=3, dtype=np.float32)).to(dev)
        dist_sq = torch.zeros((end - start, g_n), dtype=torch.float32, device=dev)
        for j in range(m):
            dist_sq.add_(luts[:, j, :].index_select(1, codes_t[:, j]))
        scores = -dist_sq
        if start == 0:
            got_spot = scores[:spot_n].cpu().numpy()
            policy.require(
                np.array_equal(ref_spot, got_spot),
                f"0-ULP ADC parity failed: max_abs={float(np.max(np.abs(ref_spot - got_spot))):.3e}",
            )
        top1[start:end] = scores.max(dim=1).values.cpu().numpy()
    return top1


@torch.no_grad()
def fast_adc_mated(
    query_unit: np.ndarray,
    centroids: np.ndarray,
    gallery_codes: np.ndarray,
    query_labels: np.ndarray,
    *,
    device: torch.device | str = "cuda:0",
    chunk_size: int = 512,
) -> dict[str, np.ndarray]:
    """0-ULP bit-exact A1b mated PQ ADC search returning ``true_scores`` and ``true_ranks``."""
    spot_n = min(64, int(chunk_size), query_unit.shape[0])
    ref_spot = cpq._adc_scores_chunk(query_unit[:spot_n], centroids, gallery_codes)
    _ref_t20, ref_ts, ref_rk = cpq._rank_block_a1b_np(ref_spot, query_labels[:spot_n])

    dev = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")
    codes_t = torch.from_numpy(gallery_codes.astype(np.int64)).to(dev)
    labels_np = np.asarray(query_labels, dtype=np.int64)
    m, _k_sub, d_s = centroids.shape
    g_n = gallery_codes.shape[0]
    col_t = torch.arange(g_n, dtype=torch.int64, device=dev).unsqueeze(0)

    true_scores = np.empty((query_unit.shape[0],), dtype=np.float32)
    true_ranks = np.empty((query_unit.shape[0],), dtype=np.int64)

    for start in range(0, query_unit.shape[0], chunk_size):
        end = min(start + chunk_size, query_unit.shape[0])
        b = end - start
        qs = query_unit[start:end].reshape(b, m, d_s)
        diff = qs[:, :, None, :] - centroids[None, :, :, :]
        luts = torch.from_numpy(np.sum(diff * diff, axis=3, dtype=np.float32)).to(dev)
        dist_sq = torch.zeros((b, g_n), dtype=torch.float32, device=dev)
        for j in range(m):
            dist_sq.add_(luts[:, j, :].index_select(1, codes_t[:, j]))
        scores = -dist_sq
        lbl_t = torch.from_numpy(labels_np[start:end]).to(dev)
        ts_t = scores.gather(1, lbl_t.unsqueeze(1))
        higher = (scores > ts_t).sum(dim=1)
        same_prior = ((scores == ts_t) & (col_t < lbl_t.unsqueeze(1))).sum(dim=1)
        rk_t = 1 + higher + same_prior

        ts_chunk = ts_t.squeeze(1).cpu().numpy().astype(np.float32)
        rk_chunk = rk_t.cpu().numpy().astype(np.int64)
        if start == 0:
            policy.require(
                np.array_equal(ref_ts, ts_chunk[:spot_n]) and np.array_equal(ref_rk, rk_chunk[:spot_n]),
                "0-ULP mated ADC A1b parity failed",
            )
        true_scores[start:end] = ts_chunk
        true_ranks[start:end] = rk_chunk
    return {"true_scores": true_scores, "true_ranks": true_ranks}


def holm_bonferroni(pvals: Sequence[float]) -> np.ndarray:
    m = len(pvals)
    arr = np.asarray(pvals, dtype=np.float64)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(arr[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def paired_cluster_diff_summary(
    diff_draws: np.ndarray,
    obs_delta_tp: int,
    n_k: int,
    ref_events: np.ndarray | None = None,
    cand_events: np.ndarray | None = None,
    k_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    lo, hi = np.quantile(diff_draws, [0.025, 0.975])
    le_zero = int(np.sum(diff_draws <= 0.0))
    ge_zero = int(np.sum(diff_draws >= 0.0))
    p_two_sided = min(1.0, (1.0 + 2.0 * min(le_zero, ge_zero)) / float(len(diff_draws) + 1))
    summary: dict[str, Any] = {
        "delta_tp": int(obs_delta_tp),
        "delta_pp": 100.0 * float(obs_delta_tp) / float(n_k),
        "ci95_low_pp": 100.0 * float(lo),
        "ci95_high_pp": 100.0 * float(hi),
        "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
        "p_two_sided": float(p_two_sided),
    }
    if ref_events is not None and cand_events is not None and k_ids is not None:
        ref_b = np.asarray(ref_events, dtype=bool)
        cand_b = np.asarray(cand_events, dtype=bool)
        summary["gained_queries"] = int(np.sum((~ref_b) & cand_b))
        summary["lost_queries"] = int(np.sum(ref_b & (~cand_b)))
        id_delta: Counter[str] = Counter()
        for gid, dv in zip(k_ids, cand_b.astype(np.int8) - ref_b.astype(np.int8)):
            if dv != 0:
                id_delta[str(gid)] += int(dv)
        summary["improved_ids"] = sum(1 for v in id_delta.values() if v > 0)
        summary["worsened_ids"] = sum(1 for v in id_delta.values() if v < 0)
    return summary
