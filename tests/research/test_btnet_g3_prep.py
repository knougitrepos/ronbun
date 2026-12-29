"""Comprehensive CPU-only unit, official-parity, anti-leakage, and retention tests for G3 prep.

Uses ZERO real face images, ZERO real BTNet weights, and ZERO CUDA contexts.
"""

from __future__ import annotations

import io
import json
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import auc as sklearn_auc

from research.btnet_g3.artifacts import estimate_storage_plan, save_g3_run_artifacts
from research.btnet_g3.contract import (
    G2_STAGE2_FINAL_SHA256,
    OFFICIAL_BENCHMARK_FT_MAX_CEIL,
    evaluate_official_a0_gate,
    require_g3_production_authorization,
)
from research.btnet_g3.evaluator import (
    accumulate_gallery_templates,
    compute_official_a0_grid,
    evaluate_full_a0,
    score_and_rank_origin,
)
from research.btnet_g3.preprocess import (
    EvalRow,
    build_branch_batches,
    decode_and_preprocess_image,
    pack_batch_fp32,
    route_branch,
    validate_official_roster,
)
from research.btnet_survface.common import ContractError, sha
from research.btnet_survface.decisions import FrozenValues, Panel, fixed_B, fp_budget


def _make_rgb_bytes(w: int, h: int, fmt: str, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    arr[0, 0] = [255, 0, 128]
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("w,h,expected_r", [(7, 5, 7), (8, 12, 14), (20, 28, 28), (29, 45, 112)])
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_preprocess_matches_official_torchvision_bitwise(tmp_path: Path, w: int, h: int, expected_r: int, fmt: str):
    # PNG saved under .jpg extension simulates QMUL-SurvFace's 23.86% PNG-in-.jpg files.
    raw = _make_rgb_bytes(w, h, fmt, seed=100 + w * 13 + h)
    fpath = tmp_path / f"sample_{w}x{h}_{fmt}.jpg"
    fpath.write_bytes(raw)

    r_file, t_file = decode_and_preprocess_image(fpath, expected_size=(w, h), expected_branch=expected_r)
    r_mem, t_mem = decode_and_preprocess_image(raw, expected_size=(w, h), expected_branch=expected_r)
    assert r_file == r_mem == expected_r
    assert torch.equal(t_file, t_mem)

    # Exact official transform from eval_survface_1n_multi_reso.py
    trf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(torch.FloatTensor([0.5, 0.5, 0.5]), torch.FloatTensor([0.5, 0.5, 0.5])),
    ])
    with Image.open(fpath) as im:
        official = trf(im.resize((expected_r, expected_r)))

    assert torch.equal(t_file, official)
    packed = pack_batch_fp32([t_file, t_mem], expected_r)
    assert len(packed) == 2 * 3 * expected_r * expected_r * 4


def test_preprocess_rejects_non_rgb_size_and_branch_mismatch(tmp_path: Path):
    gray_buf = io.BytesIO()
    Image.new("L", (16, 16), 120).save(gray_buf, format="PNG")
    with pytest.raises(ContractError):
        decode_and_preprocess_image(gray_buf.getvalue())

    rgba_buf = io.BytesIO()
    Image.new("RGBA", (16, 16), (1, 2, 3, 255)).save(rgba_buf, format="PNG")
    with pytest.raises(ContractError):
        decode_and_preprocess_image(rgba_buf.getvalue())

    rgb = _make_rgb_bytes(14, 14, "PNG", seed=7)
    with pytest.raises(ContractError):
        decode_and_preprocess_image(rgb, expected_size=(15, 14))
    with pytest.raises(ContractError):
        decode_and_preprocess_image(rgb, expected_branch=28)


def test_branch_batches_match_official_source_slice_then_filter():
    # Official QUML_evalset + my_collate slices by batch_size first, then filters per branch.
    dims = [
        (30, 10), (7, 7), (14, 8), (28, 28), (15, 15), (5, 3), (100, 50),
        (14, 14), (8, 8), (29, 29), (1, 7), (28, 1),
    ]
    rows = [
        EvalRow(f"k{i}", "G", f"gallery/{i}.jpg", i, i % 3, width=w, height=h)
        for i, (w, h) in enumerate(dims)
    ]
    bs = 5
    plan = build_branch_batches(rows, batch_size=bs)

    # Independent verbatim simulation of official eval_survface_1n_multi_reso.py
    bounds = {112: (29, 1000), 28: (15, 28), 14: (8, 14), 7: (0, 7)}
    expected = []
    for r in (112, 28, 14, 7):
        lo, hi = bounds[r]
        for b_idx, start in enumerate(range(0, len(rows), bs)):
            kept = tuple(
                i for i in range(start, min(start + bs, len(rows)))
                if lo <= max(rows[i].width, rows[i].height) <= hi
            )
            if kept:
                expected.append((r, b_idx, kept))
    assert plan == expected
    assert route_branch(28, 28) == 28 and route_branch(29, 1) == 112


def test_evaluator_matches_official_script_verbatim_including_singleton_and_auc():
    gen = torch.Generator().manual_seed(20261225)
    num_classes = 35
    # Include singleton identities (1 image) and multi-image identities.
    g_labels_list = list(range(num_classes)) + [0, 1, 2, 2, 5, 10, 10, 10, 20, 34]
    g_labels = torch.tensor(g_labels_list, dtype=torch.int64)
    g_raw = torch.randn(len(g_labels), 512, generator=gen) * 3.5

    k_labels = torch.arange(80, dtype=torch.int64) % num_classes
    k_raw = torch.randn(80, 512, generator=gen) * 2.1
    u_raw = torch.randn(120, 512, generator=gen) * 1.9

    # Our implementation: chunked (chunk_size=17) and non-chunked (chunk_size=80)
    res_chunked = evaluate_full_a0(
        g_raw, g_labels, k_raw, k_labels, u_raw, num_classes,
        model_uid="synthetic_ft_v1", model_name="BTNet FT (synthetic)", is_ft=True, chunk_size=17,
    )
    res = evaluate_full_a0(
        g_raw, g_labels, k_raw, k_labels, u_raw, num_classes,
        model_uid="synthetic_ft_v1", model_name="BTNet FT (synthetic)", is_ft=True, chunk_size=120,
    )

    # Verbatim official eval_survface_1n_multi_reso.py calculation
    g_feat_off = torch.zeros(num_classes, 512)
    g_card_off = torch.zeros(num_classes, dtype=torch.int64)
    for i in range(g_labels.size(0)):
        g_feat_off[g_labels[i]] += g_raw[i]
        g_card_off[g_labels[i]] += 1
    g_feat_off = torch.div(g_feat_off.T, g_card_off).T
    g_feat_off = F.normalize(g_feat_off, dim=1)
    k_feat_off = F.normalize(k_raw, dim=1)
    u_feat_off = F.normalize(u_raw, dim=1)
    k_sim_off = torch.mm(k_feat_off, g_feat_off.T)
    u_sim_off = torch.mm(u_feat_off, g_feat_off.T)
    k_val_off, pred_off = torch.topk(k_sim_off, k=20, dim=1)
    u_val_off, _ = torch.max(u_sim_off, dim=1)
    corr_mask = pred_off.eq(k_labels.view(-1, 1))
    dir_mat = torch.zeros(1000, 3)
    for i, th in enumerate(torch.linspace(min(k_val_off.min(), u_val_off.min()), u_val_off.max(), 1000)):
        m = corr_mask & (k_val_off > th)
        dir_mat[i] = torch.FloatTensor([
            th,
            m.sum().item() / k_feat_off.size(0),
            (u_val_off > th).sum().item() / u_feat_off.size(0),
        ])
    auc_off = float(sklearn_auc(dir_mat[:, 2].numpy(), dir_mat[:, 1].numpy()))

    # Non-chunked matches official script bitwise exactly
    assert torch.equal(res["gallery_templates"].unit, g_feat_off)
    assert torch.equal(res["k_ranked"].top_ids, pred_off)
    assert torch.equal(res["k_ranked"].top_scores, k_val_off)
    assert torch.equal(res["u_max"], u_val_off)
    assert torch.equal(res["grid_result"]["grid"].tpir, dir_mat[:, 1])
    assert torch.equal(res["grid_result"]["grid"].fpir, dir_mat[:, 2])
    assert abs(res["grid_result"]["auc"] - auc_off) < 1e-7

    # Chunked BLAS matches non-chunked top_ids identically and scores within 1e-7
    assert torch.equal(res_chunked["k_ranked"].top_ids, pred_off)
    torch.testing.assert_close(res_chunked["k_ranked"].top_scores, k_val_off, atol=1e-7, rtol=0.0)
    torch.testing.assert_close(res_chunked["u_max"], u_val_off, atol=1e-7, rtol=0.0)
    assert abs(res_chunked["grid_result"]["auc"] - auc_off) < 1e-6

    for pct in (30, 20, 10, 5, 1):
        idx_off = int(torch.argmin(torch.abs(dir_mat[:, 2] - pct / 100.0)).item())
        cell = res["grid_result"]["operating_points"][pct]
        assert cell["index"] == idx_off
        assert abs(cell["actual_tpir"] - dir_mat[idx_off, 1].item()) < 1e-7
        assert abs(cell["actual_fpir"] - dir_mat[idx_off, 2].item()) < 1e-7
        assert cell["tp"] + cell["rank_fail"] + cell["threshold_fail"] == 80

    # Verify 5% is explicitly marked unpublished in benchmark reference and comparison table
    assert OFFICIAL_BENCHMARK_FT_MAX_CEIL["5"]["tpir_pct"] is None
    assert OFFICIAL_BENCHMARK_FT_MAX_CEIL["1"]["gate_role"] == "reproduction_target"
    row_5 = next(r for r in res["comparison_table"]["rows"] if r["target_fpir_pct"] == 5)
    assert row_5["official_ref_pct"] is None and "미공개" in row_5["official_source"]
    assert "| TPIR@20 @ FPIR 5% | 미공개 |" in res["comparison_table"]["markdown"]


def test_roster_anti_leakage_and_fail_closed_checks():
    g = [EvalRow(f"g{i}", "G", f"gallery/{i}.jpg", i, i, width=28, height=28) for i in range(25)]
    k = [EvalRow(f"k{i}", "K", f"mated_probe/{i}.jpg", i, i, width=28, height=28) for i in range(25)]
    u = [EvalRow(f"u{i}", "U", f"unmated_probe/{i}.jpg", i, -1, width=28, height=28) for i in range(10)]
    stats = validate_official_roster(g, k, u, expected_num_classes=25)
    assert stats["num_classes"] == 25 and stats["G_single_image_ids"] == 25

    for leaked_role in ("P", "Gd", "Kd", "fit", "safety", "quarantine"):
        bad_g = list(g)
        bad_g[0] = EvalRow("bad", leaked_role, "training_set/1/1.jpg", 0, 0, width=28, height=28)
        with pytest.raises(ContractError):
            validate_official_roster(bad_g, k, u)

    # Duplicate query_key
    bad_k = list(k)
    bad_k[1] = EvalRow("k0", "K", "mated_probe/1_dup.jpg", 1, 1, width=28, height=28)
    with pytest.raises(ContractError):
        validate_official_roster(g, bad_k, u)

    # Path traversal
    bad_u = list(u)
    bad_u[0] = EvalRow("u0", "U", "../secret.jpg", 0, -1, width=28, height=28)
    with pytest.raises(ContractError):
        validate_official_roster(g, k, bad_u)

    # Gallery / Known identity mismatch
    bad_k2 = list(k)
    bad_k2[0] = EvalRow("k0", "K", "mated_probe/0.jpg", 0, 99, width=28, height=28)
    with pytest.raises(ContractError):
        validate_official_roster(g, bad_k2, u)

    # U with non-(-1) gallery_index
    bad_u2 = list(u)
    bad_u2[0] = EvalRow("u0", "U", "unmated_probe/0.jpg", 0, 0, width=28, height=28)
    with pytest.raises(ContractError):
        validate_official_roster(g, k, bad_u2)

    # Non-finite / zero-norm embeddings rejected
    z = torch.zeros(2, 512)
    with pytest.raises(ContractError):
        accumulate_gallery_templates(z, torch.tensor([0, 1]), 2)
    bad_n = torch.ones(2, 512)
    bad_n[0, 0] = float("nan")
    with pytest.raises(ContractError):
        score_and_rank_origin(bad_n, F.normalize(torch.ones(25, 512), dim=1))

    # A0 test grid threshold cannot be passed as fixed_B FrozenValues
    panel = Panel(("K0", "K1"), ("U0", "U1"), (1, 1), (0.5, 0.4), (0.3, 0.2))
    with pytest.raises(ContractError):
        fixed_B(panel, 0.3, 20)  # type: ignore[arg-type]


def test_production_authorization_fail_closed(tmp_path: Path):
    auth = tmp_path / "authority.json"
    appr = tmp_path / "approval.json"
    with pytest.raises(ContractError):
        require_g3_production_authorization(appr, auth)

    auth.write_text(json.dumps({"real_face_authority_confirmed": False, "institutional_basis": ""}), encoding="utf-8")
    appr.write_text(json.dumps({"G3_approved": True, "token": "g3_test_token"}), encoding="utf-8")
    with pytest.raises(ContractError):
        require_g3_production_authorization(appr, auth)

    auth.write_text(json.dumps({"real_face_authority_confirmed": True, "institutional_basis": "SYNTHETIC_UNIT_TEST_ONLY"}), encoding="utf-8")
    appr.write_text(json.dumps({
        "G3_approved": True,
        "token": "g3_test_token",
        "stage2_final_sha256": G2_STAGE2_FINAL_SHA256,
        "authority_sha256": sha(auth),
    }), encoding="utf-8")
    out = require_g3_production_authorization(appr, auth, expected_token="g3_test_token")
    assert out["authorized"] is True

    # Token mismatch fails closed
    with pytest.raises(ContractError):
        require_g3_production_authorization(appr, auth, expected_token="wrong_token")


def test_a0_gate_distinguishes_5pct_new_and_reported_points():
    pts = {
        pct: {"n_k": 60423, "n_u": 121736, "fp": fp_budget(121736, pct), "tp": round(Fraction(val) * 60423 / 100)}
        for pct, val in [(30, "31.2"), (20, "26.9"), (10, "20.6"), (5, "12.3"), (1, "2.5")]
    }
    res = evaluate_official_a0_gate(pts, integrity_passed=True)
    assert res["state"] == "DISPLAY_MATCH"
    assert res["points"][5]["origin"] == "new"
    assert res["points"][1]["origin"] == "README"
    assert res["points"][10]["origin"] == "paper"


def test_retention_policy_and_chatgpt_summary_bundle(tmp_path: Path):
    gen = torch.Generator().manual_seed(77)
    eval_res = evaluate_full_a0(
        torch.randn(25, 512, generator=gen),
        torch.arange(25),
        torch.randn(30, 512, generator=gen),
        torch.arange(30) % 25,
        torch.randn(40, 512, generator=gen),
        25,
        model_uid="syn_parent",
        model_name="BTNet Parent (synthetic)",
        is_ft=False,
    )

    dir_keep = tmp_path / "run_keep"
    m_keep = save_g3_run_artifacts(dir_keep, eval_res, run_id="run_keep", keep_raw_results=True)
    assert m_keep["status"] == "completed" and (dir_keep / "raw").is_dir()
    assert (dir_keep / "summary_bundle.zip").is_file()
    assert (dir_keep / "COMPLETED").is_file()
    with zipfile.ZipFile(dir_keep / "summary_bundle.zip") as zf:
        assert {"HOW_TO_READ.md", "summary.json", "comparison_table.csv", "operating_points_diagnostics.json", "retention_manifest.json"} <= set(zf.namelist())

    # Refuses overwrite
    with pytest.raises(ContractError):
        save_g3_run_artifacts(dir_keep, eval_res, run_id="run_keep", keep_raw_results=True)

    dir_drop = tmp_path / "run_drop"
    m_drop = save_g3_run_artifacts(dir_drop, eval_res, run_id="run_drop", keep_raw_results=False)
    assert m_drop["status"] == "completed" and not (dir_drop / "raw").exists()
    assert (dir_drop / "summary_bundle.zip").is_file()
    idx = json.loads((dir_drop / "summary/bundle_index.json").read_text(encoding="utf-8"))
    assert idx["estimated_tokens_utf8_div3"] > 0

    est_keep = estimate_storage_plan(100 * 1024**3, 800 * 1024**3, num_models=2, keep_raw_results=True)
    est_drop = estimate_storage_plan(100 * 1024**3, 800 * 1024**3, num_models=2, keep_raw_results=False)
    assert est_keep["fits_f_with_headroom"] is True and est_keep["expected_bytes_total"] > est_drop["expected_bytes_total"]
