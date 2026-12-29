"""Official BTNet A0 1:N open-set evaluator (exact FP32 order, Rank-20, 1000-step grid, AUC)."""

from __future__ import annotations

import csv
import io
from typing import Any

import torch
import torch.nn.functional as F

from research.btnet_survface.common import require
from research.btnet_survface.synthetic import (
    Features,
    Grid,
    Ranked,
    author_grid,
    features,
)

from .contract import (
    OFFICIAL_BENCHMARK_FT_MAX_CEIL,
    OFFICIAL_TARGETS_PCT,
    evaluate_official_a0_gate,
)


@torch.no_grad()
def accumulate_gallery_templates(
    raw_embeddings: torch.Tensor,
    gallery_indices: torch.Tensor,
    num_classes: int,
) -> Features:
    """Accumulate gallery prototypes in exact official branch/source FP32 sequential order.

    ``raw_embeddings`` must already be ordered in ``112 -> 28 -> 14 -> 7`` branch order
    and original source order within each branch, matching ``eval_survface_1n_multi_reso.py``.
    """
    require(type(num_classes) is int and num_classes > 0, "Invalid num_classes")
    feats = features(raw_embeddings)
    require(
        gallery_indices.device.type == "cpu"
        and gallery_indices.dtype == torch.int64
        and gallery_indices.shape == (raw_embeddings.shape[0],)
        and int(gallery_indices.min().item()) >= 0
        and int(gallery_indices.max().item()) < num_classes,
        "Invalid gallery_indices",
    )
    summed = torch.zeros((num_classes, 512), dtype=torch.float32, device="cpu")
    counts = torch.zeros(num_classes, dtype=torch.int64, device="cpu")
    for row, label in zip(feats.raw, gallery_indices.tolist(), strict=True):
        summed[label].add_(row)
        counts[label] += 1
    require(bool((counts > 0).all()), "Gallery contains empty identity template")
    averaged = torch.div(summed.T, counts).T
    return features(averaged)


@torch.no_grad()
def score_and_rank_origin(
    query_raw: torch.Tensor,
    gallery_unit: torch.Tensor,
    *,
    query_labels: torch.Tensor | None = None,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Chunked exhaustive ``torch.mm`` FP32 cosine scoring matching non-chunked official code.

    For K (``query_labels`` supplied): preserves native ``torch.topk(k=20, dim=1)`` membership
    plus full 1..N genuine rank, genuine score, tie interval [rank_low, rank_high],
    ``boundary_tie``, and ``top1_tie_count``.
    For U (``query_labels is None``): returns one finite maximum per image and ``top1_tie_count``.
    """
    require(type(chunk_size) is int and chunk_size > 0, "Invalid chunk_size")
    q_feats = features(query_raw)
    g_norms = torch.linalg.vector_norm(gallery_unit, dim=1)
    require(
        gallery_unit.device.type == "cpu"
        and gallery_unit.dtype == torch.float32
        and gallery_unit.ndim == 2
        and gallery_unit.shape[1] == 512
        and bool(torch.isfinite(gallery_unit).all())
        and bool(((g_norms - 1.0).abs() <= 1e-6).all()),
        "Expected finite unit-normalized CPU FP32 gallery matrix",
    )

    n = q_feats.unit.shape[0]
    m = gallery_unit.shape[0]

    if query_labels is None:
        max_scores = torch.empty(n, dtype=torch.float32, device="cpu")
        top1_ties = torch.empty(n, dtype=torch.int64, device="cpu")
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sim = torch.mm(q_feats.unit[start:end], gallery_unit.T)
            vals, _ = torch.max(sim, dim=1)
            max_scores[start:end] = vals
            top1_ties[start:end] = (sim == vals[:, None]).sum(dim=1)
        require(bool(torch.isfinite(max_scores).all()), "Non-finite U max score")
        return {
            "raw_norm": q_feats.norm,
            "u_max": max_scores,
            "top1_tie_count": top1_ties,
        }

    require(m >= 21, "Rank-20/21 contract requires at least 21 gallery identities")
    require(
        query_labels.device.type == "cpu"
        and query_labels.dtype == torch.int64
        and query_labels.shape == (n,)
        and int(query_labels.min().item()) >= 0
        and int(query_labels.max().item()) < m,
        "Invalid query_labels",
    )

    top_ids = torch.empty((n, 20), dtype=torch.int64, device="cpu")
    top_scores = torch.empty((n, 20), dtype=torch.float32, device="cpu")
    true_scores = torch.empty(n, dtype=torch.float32, device="cpu")
    true_ranks = torch.empty(n, dtype=torch.int64, device="cpu")
    boundary_tie = torch.empty(n, dtype=torch.bool, device="cpu")
    rank_low = torch.empty(n, dtype=torch.int64, device="cpu")
    rank_high = torch.empty(n, dtype=torch.int64, device="cpu")
    top1_ties = torch.empty(n, dtype=torch.int64, device="cpu")
    col = torch.arange(m, device="cpu")[None, :]

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        lbl = query_labels[start:end]
        sim = torch.mm(q_feats.unit[start:end], gallery_unit.T)
        vals, idxs = torch.topk(sim, k=20, dim=1)
        true_s = sim.gather(1, lbl[:, None])
        higher = sim > true_s
        same = sim == true_s
        low = 1 + higher.sum(dim=1)
        high = low + same.sum(dim=1) - 1
        hit = idxs.eq(lbl[:, None])
        remaining = torch.ones_like(sim, dtype=torch.bool)
        remaining.scatter_(1, idxs, False)
        extension = 21 + ((higher | (same & (col < lbl[:, None]))) & remaining).sum(dim=1)
        rk = torch.where(hit.any(dim=1), hit.long().argmax(dim=1) + 1, extension)
        b_tie = (sim >= vals[:, -1:]).sum(dim=1) > 20
        require(
            bool(((low <= rk) & (rk <= high)).all())
            and torch.equal(rk <= 20, hit.any(dim=1)),
            "Rank membership consistency failed",
        )
        top_ids[start:end] = idxs
        top_scores[start:end] = vals
        true_scores[start:end] = true_s[:, 0]
        true_ranks[start:end] = rk
        boundary_tie[start:end] = b_tie
        rank_low[start:end] = low
        rank_high[start:end] = high
        top1_ties[start:end] = (sim == vals[:, :1]).sum(dim=1)

    ranked = Ranked(
        protocol="A0",
        top_ids=top_ids,
        top_scores=top_scores,
        true_identity_score=true_scores,
        true_identity_rank=true_ranks,
        boundary_tie=boundary_tie,
        rank_low=rank_low,
        rank_high=rank_high,
    )
    return {
        "raw_norm": q_feats.norm,
        "ranked": ranked,
        "top1_tie_count": top1_ties,
    }


def compute_official_a0_grid(ranked_k: Ranked, u_max: torch.Tensor) -> dict[str, Any]:
    """Compute official 1,000-step strict ``>`` FPIR/TPIR grid, AUC, and operating points."""
    grid: Grid = author_grid(ranked_k, u_max)
    operating_points: dict[int, dict[str, Any]] = {}
    for pct in OFFICIAL_TARGETS_PCT:
        cell = grid.nearest(pct)
        idx = cell["index"]
        th = cell["threshold"]
        genuine_ok = ranked_k.true_identity_rank <= 20
        threshold_ties_k = int((ranked_k.true_identity_score[genuine_ok] == th).sum().item())
        threshold_ties_u = int((u_max == th).sum().item())
        fpir_plateau = int((grid.fpir == grid.fpir[idx]).sum().item())
        tp = cell["tp"]
        rank_fail = int((ranked_k.true_identity_rank > 20).sum().item())
        threshold_fail = int(((ranked_k.true_identity_rank <= 20) & (ranked_k.true_identity_score <= th)).sum().item())
        require(tp + rank_fail + threshold_fail == grid.n_k, "A0 failure decomposition mismatch")
        cell.update({
            "target_pct": pct,
            "actual_fpir_pct": 100.0 * cell["actual_fpir"],
            "actual_tpir_pct": 100.0 * cell["actual_tpir"],
            "fpir_gap_pp": 100.0 * cell["actual_fpir"] - pct,
            "rank_fail": rank_fail,
            "threshold_fail": threshold_fail,
            "threshold_ties_k": threshold_ties_k,
            "threshold_ties_u": threshold_ties_u,
            "fpir_plateau_count": fpir_plateau,
            "adjacent_cells": [
                {
                    "index": j,
                    "threshold": float(grid.thresholds[j]),
                    "tp": int(grid.tp[j]),
                    "fp": int(grid.fp[j]),
                    "actual_fpir_pct": 100.0 * (int(grid.fp[j]) / grid.n_u),
                    "actual_tpir_pct": 100.0 * (int(grid.tp[j]) / grid.n_k),
                }
                for j in cell["neighbors"]
            ],
        })
        operating_points[pct] = cell

    return {
        "grid": grid,
        "operating_points": operating_points,
        "auc": grid.auc,
        "auc_pct": 100.0 * grid.auc,
        "n_k": grid.n_k,
        "n_u": grid.n_u,
    }


def build_comparison_table(
    grid_result: dict[str, Any],
    *,
    model_name: str = "BTNet FT (max+ceil)",
    is_ft: bool = True,
    gate_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured comparison rows, Markdown table, and CSV text for FPIR 30/20/10/5/1% + AUC."""
    ops = grid_result["operating_points"]
    rows: list[dict[str, Any]] = []
    for pct in OFFICIAL_TARGETS_PCT:
        ref = OFFICIAL_BENCHMARK_FT_MAX_CEIL[str(pct)]
        cell = ops[pct]
        ref_val = ref["tpir_pct"] if is_ft else None
        diff_pp = (cell["actual_tpir_pct"] - ref_val) if ref_val is not None else None
        gate_pt = gate_result["points"][pct] if (gate_result and "points" in gate_result and pct in gate_result["points"]) else None
        rows.append({
            "metric": f"TPIR@20 @ FPIR {pct}%",
            "target_fpir_pct": pct,
            "official_ref_pct": ref_val,
            "official_source": ref["source"] if is_ft else "신규 측정 (Parent 대조군)",
            "gate_role": ref["gate_role"] if is_ft else "new_measurement_only",
            "measured_tpir_pct": cell["actual_tpir_pct"],
            "realized_fpir_pct": cell["actual_fpir_pct"],
            "fpir_gap_pp": cell["fpir_gap_pp"],
            "diff_pp": diff_pp,
            "tp": cell["tp"],
            "fp": cell["fp"],
            "n_k": cell["n_k"],
            "n_u": cell["n_u"],
            "grid_index": cell["index"],
            "threshold": cell["threshold"],
            "rank_fail": cell["rank_fail"],
            "threshold_fail": cell["threshold_fail"],
            "gate_status": gate_pt,
        })

    auc_ref = OFFICIAL_BENCHMARK_FT_MAX_CEIL["AUC"]
    auc_val = auc_ref["value_pct"] if is_ft else None
    rows.append({
        "metric": "AUC (observed grid)",
        "target_fpir_pct": None,
        "official_ref_pct": auc_val,
        "official_source": auc_ref["source"] if is_ft else "신규 측정 (Parent 대조군)",
        "gate_role": "diagnostic_only",
        "measured_tpir_pct": grid_result["auc_pct"],
        "realized_fpir_pct": None,
        "fpir_gap_pp": None,
        "diff_pp": (grid_result["auc_pct"] - auc_val) if auc_val is not None else None,
        "tp": None,
        "fp": None,
        "n_k": grid_result["n_k"],
        "n_u": grid_result["n_u"],
        "grid_index": None,
        "threshold": None,
        "rank_fail": None,
        "threshold_fail": None,
        "gate_status": None,
    })

    md_lines = [
        f"| 지표 | 공식 기준 ({model_name}) | 출처/구분 | 실측 TPIR/AUC(%) | 실현 FPIR(%) | 차이(%p) | TP / n_K | FP / n_U | 격자 idx |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        ref_s = f"{r['official_ref_pct']:.1f}" if r["official_ref_pct"] is not None else "미공개"
        fpir_s = f"{r['realized_fpir_pct']:.4f}" if r["realized_fpir_pct"] is not None else "—"
        diff_s = f"{r['diff_pp']:+.4f}" if r["diff_pp"] is not None else "—"
        tp_s = f"{r['tp']:,}/{r['n_k']:,}" if r["tp"] is not None else "—"
        fp_s = f"{r['fp']:,}/{r['n_u']:,}" if r["fp"] is not None else "—"
        idx_s = str(r["grid_index"]) if r["grid_index"] is not None else "—"
        md_lines.append(
            f"| {r['metric']} | {ref_s} | {r['official_source']} | {r['measured_tpir_pct']:.4f} | {fpir_s} | {diff_s} | {tp_s} | {fp_s} | {idx_s} |"
        )

    csv_buf = io.StringIO()
    writer = csv.DictWriter(
        csv_buf,
        fieldnames=[
            "metric", "target_fpir_pct", "official_ref_pct", "official_source", "gate_role",
            "measured_tpir_pct", "realized_fpir_pct", "fpir_gap_pp", "diff_pp",
            "tp", "fp", "n_k", "n_u", "grid_index", "threshold", "rank_fail", "threshold_fail",
        ],
    )
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r[k] for k in writer.fieldnames})

    return {
        "rows": rows,
        "markdown": "\n".join(md_lines),
        "csv": csv_buf.getvalue(),
    }


def evaluate_full_a0(
    g_raw: torch.Tensor,
    g_labels: torch.Tensor,
    k_raw: torch.Tensor,
    k_labels: torch.Tensor,
    u_raw: torch.Tensor,
    num_classes: int,
    *,
    model_uid: str,
    model_name: str = "BTNet FT (max+ceil)",
    is_ft: bool = True,
    chunk_size: int = 4096,
) -> dict[str, Any]:
    """Run complete official A0 evaluation from branch-ordered raw FP32 embeddings."""
    require(isinstance(model_uid, str) and bool(model_uid), "model_uid required")
    g_tmpl = accumulate_gallery_templates(g_raw, g_labels, num_classes)
    k_scored = score_and_rank_origin(k_raw, g_tmpl.unit, query_labels=k_labels, chunk_size=chunk_size)
    u_scored = score_and_rank_origin(u_raw, g_tmpl.unit, query_labels=None, chunk_size=chunk_size)
    grid_res = compute_official_a0_grid(k_scored["ranked"], u_scored["u_max"])
    gate = (
        evaluate_official_a0_gate(grid_res["operating_points"], integrity_passed=True)
        if is_ft
        else {"state": "NEW_BASELINE_ONLY", "points": {}}
    )
    table = build_comparison_table(grid_res, model_name=model_name, is_ft=is_ft, gate_result=gate)
    return {
        "model_uid": model_uid,
        "model_name": model_name,
        "is_ft": is_ft,
        "num_classes": num_classes,
        "gallery_templates": g_tmpl,
        "k_raw_norm": k_scored["raw_norm"],
        "k_ranked": k_scored["ranked"],
        "k_top1_tie_count": k_scored["top1_tie_count"],
        "u_raw_norm": u_scored["raw_norm"],
        "u_max": u_scored["u_max"],
        "u_top1_tie_count": u_scored["top1_tie_count"],
        "grid_result": grid_res,
        "gate": gate,
        "comparison_table": table,
    }
