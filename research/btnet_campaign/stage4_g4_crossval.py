"""G4 cross-validation between official A0 and internal A1a / A1b / A1c protocols (no FR re-inference)."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.btnet_g3.evaluator import accumulate_gallery_templates, evaluate_full_a0
from research.btnet_survface.decisions import fp_budget

from . import policy

TARGETS = (30, 20, 10, 5, 1)


def _read_gallery_labels(csv_path: Path) -> np.ndarray:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return np.array([int(r["gallery_index"]) for r in csv.DictReader(f)], dtype=np.int64)


@torch.no_grad()
def _score_a1b_a1c(k_raw: torch.Tensor, k_labels: torch.Tensor, u_raw: torch.Tensor, g_unit: torch.Tensor, chunk_size: int = 4096) -> dict:
    k_unit = F.normalize(k_raw, dim=1)
    u_unit = F.normalize(u_raw, dim=1)
    n_k, n_u, m = k_unit.shape[0], u_unit.shape[0], g_unit.shape[0]
    true_scores = torch.empty(n_k, dtype=torch.float32)
    true_ranks = torch.empty(n_k, dtype=torch.int64)
    boundary_ties = 0
    col = torch.arange(m)[None, :]
    for s in range(0, n_k, chunk_size):
        e = min(s + chunk_size, n_k)
        lbl = k_labels[s:e]
        sim = torch.mm(k_unit[s:e], g_unit.T)
        ts = sim.gather(1, lbl[:, None])
        higher = sim > ts
        same = sim == ts
        rk = 1 + higher.sum(dim=1) + (same & (col < lbl[:, None])).sum(dim=1)
        top20_val = torch.topk(sim, k=20, dim=1).values[:, -1:]
        boundary_ties += int(((sim >= top20_val).sum(dim=1) > 20).sum().item())
        true_scores[s:e] = ts[:, 0]
        true_ranks[s:e] = rk
    u_max = torch.empty(n_u, dtype=torch.float32)
    for s in range(0, n_u, chunk_size):
        e = min(s + chunk_size, n_u)
        u_max[s:e] = torch.mm(u_unit[s:e], g_unit.T).max(dim=1).values
    return {
        "true_scores": true_scores.numpy(),
        "true_ranks": true_ranks.numpy(),
        "u_max": u_max.numpy(),
        "boundary_ties": boundary_ties,
        "top20_count": int((true_ranks <= 20).sum().item()),
    }


def _eval_integer_budget(true_scores: np.ndarray, true_ranks: np.ndarray, u_max: np.ndarray, targets: tuple[int, ...] = TARGETS) -> dict:
    n_k, n_u = len(true_scores), len(u_max)
    u_f64 = u_max.astype(np.float64)
    g_f64 = true_scores.astype(np.float64)
    desc = np.sort(u_f64)[::-1]
    out = {}
    for pct in targets:
        budget = fp_budget(n_u, pct)
        # Non-splitting float64 >= cutoff <= budget
        uniq, cnts = np.unique(u_f64, return_counts=True)
        d_vals = uniq[::-1]
        cum = np.cumsum(cnts[::-1])
        feas = np.flatnonzero(cum <= budget)
        first_rej = 0 if len(feas) == 0 else int(feas[-1]) + 1
        cut = float(np.nextafter(d_vals[first_rej], np.inf))
        fp = int((u_f64 >= cut).sum())
        tp = int(((true_ranks <= 20) & (g_f64 >= cut)).sum())
        rf = int((true_ranks > 20).sum())
        tf = int(((true_ranks <= 20) & (g_f64 < cut)).sum())
        policy.require(tp + rf + tf == n_k and fp <= budget, "A1 identity violated")
        out[str(pct)] = {
            "budget_fp": budget,
            "fp": fp,
            "realized_fpir_pct": 100.0 * fp / n_u,
            "tp": tp,
            "tpir_pct": 100.0 * tp / n_k,
            "rank_fail": rf,
            "threshold_fail": tf,
            "threshold": cut,
            "threshold_hex": cut.hex(),
            "tie_gap_fp": budget - fp,
        }
    return out


def _crossval_one_model(family: str, emb_dir: Path) -> dict:
    g_labels_src = _read_gallery_labels(policy.G2_RUN_DIR / "official/G.csv")
    k_labels_src = _read_gallery_labels(policy.G2_RUN_DIR / "official/K.csv")
    g_order = np.load(emb_dir / "G_branch_order.npy")
    g_raw = torch.from_numpy(np.ascontiguousarray(np.load(emb_dir / "G_raw.npy")[g_order], dtype=np.float32))
    g_lbl = torch.from_numpy(np.ascontiguousarray(g_labels_src[g_order], dtype=np.int64))
    k_raw = torch.from_numpy(np.ascontiguousarray(np.load(emb_dir / "K_raw.npy"), dtype=np.float32))
    k_lbl = torch.from_numpy(np.ascontiguousarray(k_labels_src, dtype=np.int64))
    u_raw = torch.from_numpy(np.ascontiguousarray(np.load(emb_dir / "U_raw.npy"), dtype=np.float32))

    # A0
    a0_full = evaluate_full_a0(
        g_raw, g_lbl, k_raw, k_lbl, u_raw, 3000,
        model_uid=f"g4_{family}", model_name=family, is_ft=(family == "FT"),
    )
    a0_ops = {
        str(p): {
            "fp": c["fp"],
            "realized_fpir_pct": c["actual_fpir_pct"],
            "tp": c["tp"],
            "tpir_pct": c["actual_tpir_pct"],
            "rank_fail": c["rank_fail"],
            "threshold_fail": c["threshold_fail"],
            "threshold": c["threshold"],
        }
        for p, c in a0_full["grid_result"]["operating_points"].items()
    }
    rk0 = a0_full["k_ranked"]
    a0_boundary_ties = int(rk0.boundary_tie.sum().item())
    a0_top20 = int((rk0.true_identity_rank <= 20).sum().item())

    # A1a: identical A0 scores & native topk(20) membership, integer FP budget + >=
    a1a_ops = _eval_integer_budget(
        rk0.true_identity_score.numpy(), rk0.true_identity_rank.numpy(), a0_full["u_max"].numpy()
    )

    # A1b: raw mean -> L2, deterministic (score desc, gallery_idx asc)
    g_raw_mean_unit = a0_full["gallery_templates"].unit
    a1b_sc = _score_a1b_a1c(k_raw, k_lbl, u_raw, g_raw_mean_unit)
    a1b_ops = _eval_integer_budget(a1b_sc["true_scores"], a1b_sc["true_ranks"], a1b_sc["u_max"])

    # A1c: individual L2 -> mean -> L2 (Origin aggregation contrast)
    g_unit_src = F.normalize(g_raw, dim=1)
    g_a1c_tmpl = accumulate_gallery_templates(g_unit_src, g_lbl, 3000).unit
    a1c_sc = _score_a1b_a1c(k_raw, k_lbl, u_raw, g_a1c_tmpl)
    a1c_ops = _eval_integer_budget(a1c_sc["true_scores"], a1c_sc["true_ranks"], a1c_sc["u_max"])

    diffs = {}
    for p in ("20", "10", "5", "1"):
        diffs[p] = {
            "A1a_minus_A0_tpir_pp": a1a_ops[p]["tpir_pct"] - a0_ops[p]["tpir_pct"],
            "A1a_minus_A0_fpir_pp": a1a_ops[p]["realized_fpir_pct"] - a0_ops[p]["realized_fpir_pct"],
            "A1b_minus_A1a_tpir_pp": a1b_ops[p]["tpir_pct"] - a1a_ops[p]["tpir_pct"],
            "A1c_minus_A1b_tpir_pp": a1c_ops[p]["tpir_pct"] - a1b_ops[p]["tpir_pct"],
        }

    return {
        "family": family,
        "A0": {"top20_count": a0_top20, "boundary_ties": a0_boundary_ties, "auc_pct": a0_full["grid_result"]["auc_pct"], "ops": a0_ops},
        "A1a": {"top20_count": a0_top20, "boundary_ties": a0_boundary_ties, "ops": a1a_ops},
        "A1b": {"top20_count": a1b_sc["top20_count"], "boundary_ties": a1b_sc["boundary_ties"], "ops": a1b_ops},
        "A1c": {"top20_count": a1c_sc["top20_count"], "boundary_ties": a1c_sc["boundary_ties"], "ops": a1c_ops},
        "diffs_pp": diffs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft-emb", type=Path, required=True)
    ap.add_argument("--parent-emb", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    began = policy.kst_now()
    policy.require(not args.out_dir.exists(), f"Refusing to overwrite {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    ft_res = _crossval_one_model("FT", args.ft_emb)
    pa_res = _crossval_one_model("Parent", args.parent_emb)

    # Write flat CSV table
    csv_lines = ["family,protocol,target_fpir_pct,tp,fp,realized_fpir_pct,tpir_pct,rank_fail,threshold_fail"]
    for mod in (ft_res, pa_res):
        for proto in ("A0", "A1a", "A1b", "A1c"):
            for pct in ("30", "20", "10", "5", "1"):
                c = mod[proto]["ops"][pct]
                csv_lines.append(
                    f"{mod['family']},{proto},{pct},{c['tp']},{c['fp']},"
                    f"{c['realized_fpir_pct']:.6f},{c['tpir_pct']:.6f},{c['rank_fail']},{c['threshold_fail']}"
                )
    (args.out_dir / "g4_crossval_table.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")

    summary = {
        "schema": "btnet-campaign.g4-crossval.v1",
        "status": "PASS",
        "began_kst": began,
        "ended_kst": policy.kst_now(),
        "elapsed_s": round(time.monotonic() - t0, 3),
        "FT": ft_res,
        "Parent": pa_res,
        "out_dir": str(args.out_dir),
    }
    s_sha = policy.write_json_exclusive(args.out_dir / "g4_crossval_summary.json", summary)
    policy.write_json_exclusive(policy.CAMPAIGN_SUPPORT_DIR / "04_g4_crossval_receipt.json", {
        "status": "PASS",
        "g4_summary_path": str(args.out_dir / "g4_crossval_summary.json"),
        "g4_summary_sha256": s_sha,
        "elapsed_s": summary["elapsed_s"],
    })
    print(f"G4_CROSSVAL PASS elapsed={summary['elapsed_s']}s sha={s_sha}", flush=True)
    for mod in (ft_res, pa_res):
        for proto in ("A0", "A1a", "A1b", "A1c"):
            c1 = mod[proto]["ops"]["1"]
            print(f"  {mod['family']:6s} {proto:3s} @1%: TP={c1['tp']:5d} ({c1['tpir_pct']:.4f}%) FP={c1['fp']:4d} ({c1['realized_fpir_pct']:.4f}%) top20={mod[proto]['top20_count']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
