"""Windows py -3.11 official BTNet A0 evaluator for G3-A (FT) and G3-B (Parent)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from research.btnet_g3.artifacts import save_g3_run_artifacts
from research.btnet_g3.evaluator import evaluate_full_a0
from research.btnet_g3.preprocess import EvalRow, validate_official_roster

from . import policy

BRANCHES = (112, 28, 14, 7)


def _read_eval_rows(csv_path: Path, expected_role: str) -> list[EvalRow]:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                EvalRow(
                    query_key=row["uid"],
                    role=row["role"],
                    rel_path=row["relative_path"],
                    source_position=int(row["source_position"]),
                    gallery_index=int(row["gallery_index"]),
                    subject_key=row["source_id"] or None,
                    width=int(row["width"]),
                    height=int(row["height"]),
                )
            )
    return rows


def _branch_diagnostics(eval_res: dict, g_br: np.ndarray, k_br: np.ndarray, u_br: np.ndarray, k_norm: np.ndarray, u_norm: np.ndarray, g_norm: np.ndarray) -> dict:
    rk = eval_res["k_ranked"]
    true_ranks = rk.true_identity_rank.numpy()
    true_scores = rk.true_identity_score.numpy()
    u_max = eval_res["u_max"].numpy()
    ops = eval_res["grid_result"]["operating_points"]
    out: dict[str, dict] = {}
    for br in BRANCHES:
        gm = g_br == br
        km = k_br == br
        um = u_br == br
        br_info: dict = {
            "g_count": int(gm.sum()),
            "k_count": int(km.sum()),
            "u_count": int(um.sum()),
            "g_raw_norm_mean": float(g_norm[gm].mean()) if gm.any() else None,
            "k_raw_norm_mean": float(k_norm[km].mean()) if km.any() else None,
            "u_raw_norm_mean": float(u_norm[um].mean()) if um.any() else None,
            "k_top20_recall_pct": float(100.0 * (true_ranks[km] <= 20).mean()) if km.any() else None,
            "by_fpir_pct": {},
        }
        for pct in (30, 20, 10, 5, 1):
            th = ops[pct]["threshold"]
            tp_b = int(((true_ranks[km] <= 20) & (true_scores[km] > th)).sum()) if km.any() else 0
            fp_b = int((u_max[um] > th).sum()) if um.any() else 0
            br_info["by_fpir_pct"][str(pct)] = {
                "tp": tp_b,
                "k_denom": int(km.sum()),
                "tpir_pct": float(100.0 * tp_b / km.sum()) if km.any() else None,
                "fp": fp_b,
                "u_denom": int(um.sum()),
                "fpir_pct": float(100.0 * fp_b / um.sum()) if um.any() else None,
            }
        out[str(br)] = br_info
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("FT", "Parent"), required=True)
    ap.add_argument("--emb-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--receipt-name", required=True)
    ap.add_argument("--keep-raw-results", action="store_true", default=True)
    ap.add_argument("--no-keep-raw-results", dest="keep_raw_results", action="store_false")
    args = ap.parse_args()

    t0 = time.monotonic()
    began = policy.kst_now()
    ext_manifest_path = args.emb_dir / "extraction_manifest.json"
    ext_manifest = policy.read_json(ext_manifest_path)
    policy.require(ext_manifest.get("status") == "PASS", "Extraction manifest not PASS")
    policy.require(ext_manifest.get("family") == args.family, "Family mismatch")
    policy.require(ext_manifest.get("target") == "official", "Target must be official")

    # Verify SHA-256 of every extracted array before evaluation
    for fname, info in ext_manifest["files"].items():
        fp = args.emb_dir / fname
        policy.require(policy.sha_file(fp) == info["sha256"], f"Extracted file SHA drift: {fname}")

    g_rows = _read_eval_rows(policy.G2_RUN_DIR / "official/G.csv", "G")
    k_rows = _read_eval_rows(policy.G2_RUN_DIR / "official/K.csv", "K")
    u_rows = _read_eval_rows(policy.G2_RUN_DIR / "official/U.csv", "U")
    roster_stats = validate_official_roster(g_rows, k_rows, u_rows, expected_num_classes=3000)

    g_raw_src = np.load(args.emb_dir / "G_raw.npy", mmap_mode=None)
    g_order = np.load(args.emb_dir / "G_branch_order.npy")
    g_labels_src = np.array([r.gallery_index for r in g_rows], dtype=np.int64)
    k_raw = np.load(args.emb_dir / "K_raw.npy")
    k_labels = np.array([r.gallery_index for r in k_rows], dtype=np.int64)
    u_raw = np.load(args.emb_dir / "U_raw.npy")

    g_norm = np.load(args.emb_dir / "G_raw_norm.npy")
    k_norm = np.load(args.emb_dir / "K_raw_norm.npy")
    u_norm = np.load(args.emb_dir / "U_raw_norm.npy")
    g_br = np.load(args.emb_dir / "G_branch.npy")
    k_br = np.load(args.emb_dir / "K_branch.npy")
    u_br = np.load(args.emb_dir / "U_branch.npy")

    # Exact official branch/source FP32 accumulation order for gallery templates
    g_raw_ordered = torch.from_numpy(np.ascontiguousarray(g_raw_src[g_order], dtype=np.float32))
    g_labels_ordered = torch.from_numpy(np.ascontiguousarray(g_labels_src[g_order], dtype=np.int64))
    k_raw_t = torch.from_numpy(np.ascontiguousarray(k_raw, dtype=np.float32))
    k_labels_t = torch.from_numpy(np.ascontiguousarray(k_labels, dtype=np.int64))
    u_raw_t = torch.from_numpy(np.ascontiguousarray(u_raw, dtype=np.float32))

    is_ft = args.family == "FT"
    model_name = "BTNet SurvFace FT (max+ceil)" if is_ft else "BTNet Parent ms1mv3 (max+ceil)"
    model_uid = f"btnet_r50_{args.family.lower()}_maxceil_{ext_manifest['zip_sha256'][:8]}"
    run_id = args.out_dir.name

    eval_res = evaluate_full_a0(
        g_raw_ordered,
        g_labels_ordered,
        k_raw_t,
        k_labels_t,
        u_raw_t,
        num_classes=3000,
        model_uid=model_uid,
        model_name=model_name,
        is_ft=is_ft,
        chunk_size=4096,
    )

    branch_diag = _branch_diagnostics(eval_res, g_br, k_br, u_br, k_norm, u_norm, g_norm)
    source_meta = {
        "extraction_manifest_sha256": policy.sha_file(ext_manifest_path),
        "emb_dir": str(args.emb_dir),
        "roster_stats": roster_stats,
        "policy_mode": ext_manifest["authorization"]["policy_mode"],
        "real_face_authority_confirmed": ext_manifest["authorization"]["real_face_authority_confirmed"],
    }
    manifest = save_g3_run_artifacts(
        args.out_dir,
        eval_res,
        run_id=run_id,
        keep_raw_results=args.keep_raw_results,
        source_meta=source_meta,
    )
    policy.write_json_exclusive(args.out_dir / "summary/branch_diagnostics.json", branch_diag)

    gate_state = eval_res["gate"]["state"]
    if is_ft:
        stage_status = "PASS" if gate_state == "DISPLAY_MATCH" else "HOLD_GATE_FAIL"
    else:
        stage_status = "PASS"

    elapsed = round(time.monotonic() - t0, 3)
    receipt = {
        "schema": "btnet-campaign.g3-a0-eval.v1",
        "status": stage_status,
        "family": args.family,
        "run_id": run_id,
        "began_kst": began,
        "ended_kst": policy.kst_now(),
        "eval_elapsed_s": elapsed,
        "extract_elapsed_s": ext_manifest["elapsed_s"],
        "total_elapsed_s": round(ext_manifest["elapsed_s"] + elapsed, 3),
        "gate": eval_res["gate"],
        "auc_pct": eval_res["grid_result"]["auc_pct"],
        "operating_points_table": eval_res["comparison_table"]["rows"],
        "branch_diagnostics": branch_diag,
        "out_dir": str(args.out_dir),
        "run_manifest_sha256": policy.sha_file(args.out_dir / "run_manifest.json"),
        "summary_bundle_sha256": manifest["summary_bundle_sha256"],
        "extraction_manifest_sha256": source_meta["extraction_manifest_sha256"],
        "keep_raw_results": args.keep_raw_results,
        "command": f"py -3.11 -B -m research.btnet_campaign.stage2_3_eval --family {args.family} --emb-dir {args.emb_dir} --out-dir {args.out_dir} --receipt-name {args.receipt_name}",
    }
    r_sha = policy.write_json_exclusive(policy.CAMPAIGN_SUPPORT_DIR / args.receipt_name, receipt)

    print(eval_res["comparison_table"]["markdown"], flush=True)
    print(
        f"G3_EVAL_{args.family} status={stage_status} gate={gate_state} "
        f"auc={eval_res['grid_result']['auc_pct']:.4f}% eval_s={elapsed}s receipt_sha={r_sha}",
        flush=True,
    )
    if is_ft and gate_state != "DISPLAY_MATCH":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
