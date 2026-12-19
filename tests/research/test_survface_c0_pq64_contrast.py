"""CPU unit and synthetic end-to-end tests for SurvFace B3 PQ64 analysis and C0 E40 contrast."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.experiments import survface_c0_pq64_contrast as mod
from research.runtime.hashing import sha256_file as sha


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _make_export(folder: Path, **overrides) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    backbone = folder / "backbone.pt"
    backbone.write_bytes(b"synthetic-c0-backbone-weights")
    weights_sha = sha(backbone)
    meta = dict(
        status="completed",
        role="calibration_study",
        head=mod.C0_HEAD,
        arm=mod.C0_ARM,
        epoch=mod.C0_EPOCH,
        classes=4255,
        images=176205,
        feat_dim=1024,
        seed=8972,
        parent_sha256=mod.PARENT_SHA256,
        roles_sha256=mod.ROLES_SHA256,
        train_roster_sha256=mod.ROSTER_SHA256,
        config=list(mod.C0_CONFIG),
        weights_sha256=weights_sha,
        training_plan_sha256=mod.C0_TRAINING_PLAN_SHA256,
        training_checkpoint_sha256=mod.C0_TRAINING_CHECKPOINT_SHA256,
    )
    meta.update(overrides)
    export_json = folder / "export.json"
    _write_json(export_json, meta)
    (folder / "COMPLETED").write_text(sha(export_json), encoding="ascii")
    return folder


class _DummyPQCodec:
    """Minimal deterministic ADC codec for fast CPU synthetic end-to-end tests."""

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        return np.asarray(vectors, dtype=np.float32)

    def search_adc(self, query: np.ndarray, encoded_gallery: np.ndarray, top_k: int = 20):
        q = np.asarray(query, dtype=np.float32)
        g = np.asarray(encoded_gallery, dtype=np.float32)
        # Squared L2 distance matrix (N_q, N_g)
        dists = ((q[:, None, :] - g[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(dists, axis=1)[:, :top_k]
        vals = np.take_along_axis(dists, order, axis=1)
        return vals.astype(np.float32), order.astype(np.int64)


def _synthetic_population_and_embeddings(seed: int = 123):
    rng = np.random.default_rng(seed)
    dim = 16
    rows = []
    vecs = []
    fiqa = []
    idx = 0

    def add_samples(role: str, id_prefix: str, n_ids: int, per_id: int, fr_train: str, proto_bank: dict):
        nonlocal idx
        for i in range(n_ids):
            ident = "" if id_prefix == "unk" else f"{id_prefix}_{i:04d}"
            src_ident = f"{id_prefix}_{i:04d}"
            if src_ident not in proto_bank:
                v = rng.normal(size=dim).astype(np.float32)
                proto_bank[src_ident] = v / np.linalg.norm(v)
            base = proto_bank[src_ident]
            for j in range(per_id):
                q_val = float(rng.uniform(0.1, 0.95))
                noise_scale = 0.08 + (1.0 - q_val) * 0.45
                v = base + rng.normal(scale=noise_scale, size=dim).astype(np.float32)
                v = v / np.linalg.norm(v)
                rows.append(dict(
                    image_id=f"img_{idx:06d}",
                    identity_id=ident,
                    source_identity_id=src_ident,
                    role=role,
                    fr_train=fr_train,
                    image_path=f"dummy/{idx:06d}.jpg",
                ))
                vecs.append(v)
                fiqa.append(q_val)
                idx += 1

    bank: dict[str, np.ndarray] = {}
    # Ensure >= 20 gallery identities so Top-20 search is valid
    add_samples("pq_development", "pqdev", 25, 2, "1", bank)
    add_samples("calibration_gallery", "calg", 24, 2, "1", bank)
    add_samples("calibration_registered_probe", "calg", 24, 2, "1", bank)
    add_samples("calibration_fit", "cfit", 30, 3, "0", bank)
    add_samples("calibration_safety", "csafe", 25, 3, "0", bank)
    add_samples("test_gallery", "tst", 25, 2, "0", bank)
    add_samples("test_registered_probe", "tst", 25, 3, "0", bank)
    add_samples("test_unknown_probe", "unk", 120, 1, "0", bank)

    pop = pd.DataFrame(rows)
    x = np.stack(vecs).astype(np.float32)
    q = np.asarray(fiqa, dtype=np.float32)
    ledger = [dict(image_id=row["image_id"], sha256=hashlib.sha256(row["image_id"].encode()).hexdigest()) for row in rows]
    return pop, x, q, ledger


# ---------------------------------------------------------------------------
# 1. C0 export contract & lineage blocking tests
# ---------------------------------------------------------------------------

def test_check_c0_export_rejects_wrong_models_and_tampering(tmp_path: Path, monkeypatch):
    valid_dir = _make_export(tmp_path / "valid_c0")
    valid_export_sha = sha(valid_dir / "export.json")
    valid_weights_sha = sha(valid_dir / "backbone.pt")
    monkeypatch.setattr(mod, "C0_EXPORT_JSON_SHA256", valid_export_sha)
    monkeypatch.setattr(mod, "C0_WEIGHTS_SHA256", valid_weights_sha)

    info = mod.check_c0_export(valid_dir)
    assert info["arm"] == mod.C0_ARM
    assert info["classes"] == 4255
    assert info["epoch"] == 40

    # 3,487-ID development model blocked
    dev_3487 = _make_export(tmp_path / "dev_3487", classes=3487)
    with pytest.raises(ValueError, match="C0"):
        mod.check_c0_export(dev_3487)

    # 5,319-ID UCFace model blocked
    ucface_5319 = _make_export(tmp_path / "ucface_5319", classes=5319, role="ucface_comparison")
    with pytest.raises(ValueError, match="C0"):
        mod.check_c0_export(ucface_5319)

    # B3 arm blocked
    b3_dir = _make_export(tmp_path / "b3_arm", arm="B3_lowres_degradation_aug", epoch=10)
    with pytest.raises(ValueError, match="C0"):
        mod.check_c0_export(b3_dir)

    # Tampered backbone blocked even if export.json matches
    (valid_dir / "backbone.pt").write_bytes(b"corrupted-backbone")
    with pytest.raises(ValueError, match="Missing or changed artifact"):
        mod.check_c0_export(valid_dir)


@pytest.mark.skipif(
    not (mod.DEFAULT_C0_EXPORT.is_dir() and mod.DEFAULT_INPUTS.is_dir() and mod.DEFAULT_FACEX_ROOT.is_dir()),
    reason="Real F: artifacts not present in this environment",
)
def test_plan_c0_real_disk_preflight_is_read_only(tmp_path: Path):
    target_out = tmp_path / "stage3_fbcc_pq64_c0e40_never_created"
    preflight = mod.plan_c0(
        mod.DEFAULT_C0_EXPORT,
        mod.DEFAULT_FACEX_ROOT,
        mod.DEFAULT_DATA_ROOT,
        mod.DEFAULT_INPUTS,
        target_out,
    )
    assert not target_out.exists()
    assert preflight["model"]["arm"] == "C0_clean_v3_40ep"
    assert preflight["model"]["classes"] == 4255
    assert preflight["model"]["epoch"] == 40
    assert preflight["model"]["parent_sha256"] == mod.PARENT_SHA256
    assert preflight["protocol"]["primary_target_fpir"] == 0.01
    assert preflight["protocol"]["no_direction_removal"] is True
    assert preflight["protocol"]["no_origin_fallback"] is True
    assert preflight["execution_state"] == dict(
        embeddings_extracted=False,
        pq_fitted=False,
        official_test_executed=False,
    )


# ---------------------------------------------------------------------------
# 2. Separated table & residual-space Protocol A tie-boundary tests
# ---------------------------------------------------------------------------

def test_residual_space_protocol_a_matches_exact_tie_boundary():
    """Verify why Protocol A must evaluate (score - tau) >= offset instead of score >= tau + offset."""
    score = np.array([-0.50000000000000011, -0.49999999999999994], dtype=np.float64)
    tau = np.array([-0.36181536316871621, -0.36181536316871621], dtype=np.float64)
    res = score - tau
    offset = float(res[0])
    # In residual space, index 0 is guaranteed to satisfy res >= offset
    assert int((res >= offset).sum()) == 2
    assert np.all(res >= offset)


def test_build_separated_tables_and_tamper_detection(tmp_path: Path):
    pos, neg = 100, 200
    fixed = []
    matched = []
    for profile, space in mod.CONTRAST_PROFILES.items():
        rf = 30 if profile == "origin_1024" else 40
        top20 = pos - rf
        for target in mod.TARGETS:
            req_fp = int(neg * target)
            if profile == "origin_1024":
                matched.append(dict(
                    profile=profile,
                    score_space=space,
                    target=target,
                    calibration_arm="raw_full744",
                    stage="origin_cosine_roc",
                    mated_count=pos,
                    non_mated_count=neg,
                    true_positive_count=20,
                    false_positive_count=req_fp,
                    rank_failure_count=rf,
                    threshold_failure_count=top20 - 20,
                    threshold=0.75,
                ))
            else:
                for stage, tp in (("continuous_const", 10), ("continuous_fiqa", 15)):
                    # Introduce tie-adjusted FP (+1) at 1% to verify tie_adjusted flag
                    actual_fp = req_fp + (1 if target == 0.01 else 0)
                    matched.append(dict(
                        profile=profile,
                        score_space=space,
                        target=target,
                        calibration_arm="raw_full744",
                        stage=stage,
                        requested_fp=req_fp,
                        matched_fp=actual_fp,
                        registered=pos,
                        non_mated=neg,
                        tp=tp,
                        residual_offset=-0.01,
                    ))
            for stage, tp, fp in (("continuous_const", 10, req_fp), ("continuous_fiqa", 14, req_fp)):
                fixed.append(dict(
                    profile=profile,
                    score_space=space,
                    target=target,
                    calibration_arm="raw_full744",
                    stage=stage,
                    applicable=True,
                    registered=pos,
                    non_mated=neg,
                    rank_fail=rf,
                    tp=tp,
                    fp=fp,
                    threshold_min=-0.5 if profile != "origin_1024" else 0.7,
                    threshold_max=(-0.5 if stage == "continuous_const" else -0.3) if profile != "origin_1024" else (0.7 if stage == "continuous_const" else 0.8),
                    target_met=fp / neg <= target,
                    threshold_fail=top20 - tp,
                    tp_ci_low=0.05,
                    tp_ci_high=0.25,
                    delta_vs_const_low=0.0 if stage == "continuous_const" else 0.01,
                    delta_vs_const_high=0.0 if stage == "continuous_const" else 0.08,
                ))

    ctx = dict(
        run_id="synthetic_run",
        model_id="C0_clean_v3_40ep/adaface/e40/000000000000",
        arm=mod.C0_ARM,
        checkpoint_epoch=40,
        parent_sha256="a" * 64,
        training_checkpoint_sha256="b" * 64,
        backbone_sha256="c" * 64,
        input_manifest_sha256="d" * 64,
    )
    df_a, df_b, df_1 = mod.build_separated_tables(
        fixed, matched, context=ctx, expected_registered=pos, expected_unknown=neg
    )
    assert len(df_a) == 12
    assert len(df_b) == 16
    assert len(df_1) == 7
    assert bool(df_a[(df_a["profile"] == "pq_1024_m64_b8") & (df_a["target_fpir"] == 0.01)]["tie_adjusted"].all())
    assert (df_a["decomposition_framing"] == mod.DECOMPOSITION_FRAMING).all()
    assert (df_b["decomposition_framing"] == mod.DECOMPOSITION_FRAMING).all()
    assert (df_1["decomposition_framing"] == mod.DECOMPOSITION_FRAMING).all()
    assert ((df_1["tp"] + df_1["outside_top20_rank_fail"] + df_1["inside_top20_threshold_fail"]) == pos).all()

    # Write a minimal analysis bundle and verify tampering is caught
    out = tmp_path / "b3_analysis"
    out.mkdir()
    (out / "HOW_TO_READ.md").write_text("# guide\n", encoding="utf-8")
    mod._write_csv(out / "protocol_a_matched_fp.csv", df_a)
    mod._write_csv(out / "protocol_b_frozen.csv", df_b)
    mod._write_csv(out / "fpir_1pct_failure_decomposition.csv", df_1)
    _write_json(out / "analysis_summary.json", {"ok": True})
    files = {
        name: dict(sha256=sha(out / name), bytes=(out / name).stat().st_size, approximate_tokens=10)
        for name in (
            "HOW_TO_READ.md",
            "protocol_a_matched_fp.csv",
            "protocol_b_frozen.csv",
            "fpir_1pct_failure_decomposition.csv",
            "analysis_summary.json",
        )
    }
    _write_json(out / "bundle_manifest.json", dict(schema=mod.ANALYSIS_BUNDLE_SCHEMA, files=files))
    _write_json(
        out / "COMPLETED.json",
        dict(schema=mod.ANALYSIS_SCHEMA, bundle_manifest_sha256=sha(out / "bundle_manifest.json")),
    )
    assert mod.verify_b3_analysis_bundle(out, expected_registered=pos, expected_unknown=neg)["status"] == "verified"

    # Tamper 1 byte -> must fail
    (out / "protocol_a_matched_fp.csv").write_text(
        (out / "protocol_a_matched_fp.csv").read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="integrity check failed"):
        mod.verify_b3_analysis_bundle(out, expected_registered=pos, expected_unknown=neg)


# ---------------------------------------------------------------------------
# 3. Synthetic CPU end-to-end run-c0 -> verify-c0 (shared codec/queries, retention, B3 codec block)
# ---------------------------------------------------------------------------

def _setup_synthetic_c0_env(tmp_path: Path, monkeypatch, *, collide_b3_codec: bool = False):
    pop, x, q, ledger = _synthetic_population_and_embeddings()
    pos = int(pop.role.eq("test_registered_probe").sum())
    neg = int(pop.role.eq("test_unknown_probe").sum())

    # Fake FaceX-Zoo controls file
    facex_root = tmp_path / "FaceX-Zoo"
    controls_file = facex_root / "fine-tune/modules/survface_clean_v3_controls.py"
    controls_file.parent.mkdir(parents=True, exist_ok=True)
    controls_file.write_text("# synthetic controls\n", encoding="utf-8")
    monkeypatch.setattr(mod, "CONTROLS_CODE_SHA256", sha(controls_file))

    # Fake C0 export
    c0_export = _make_export(tmp_path / "c0_export")
    monkeypatch.setattr(mod, "C0_EXPORT_JSON_SHA256", sha(c0_export / "export.json"))
    monkeypatch.setattr(mod, "C0_WEIGHTS_SHA256", sha(c0_export / "backbone.pt"))

    # Fake input bundle
    in_dir = tmp_path / "survface_inputs"
    in_dir.mkdir(parents=True, exist_ok=True)
    _write_json(in_dir / "manifest.json", dict(schema="survface-b3-inputs-v1", status="completed", mode="migrate"))

    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "get_device_name", lambda idx=0: "Synthetic-CPU-Test-GPU")
    monkeypatch.setattr(mod.portable, "load_bundle", lambda folder, root: (dict(mode="migrate"), pop.copy(), ledger))
    monkeypatch.setattr(mod, "verify_role_separation", lambda p: None)

    def fake_prepare_pixels(dataset, geometry, pop_df, folder, led, scratch, report):
        cache_dir = Path(scratch) / "pixels/survface_resize_only"
        cache_dir.mkdir(parents=True, exist_ok=True)
        pixels_path = cache_dir / "pixels.npy"
        quality_path = cache_dir / "quality.npy"
        receipt_path = cache_dir / "receipt.json"
        np.save(pixels_path, np.zeros((len(pop_df), 4, 4, 3), dtype=np.uint8))
        np.save(quality_path, q)
        receipt = dict(images=len(pop_df), pixel_sha256=sha(pixels_path), quality_sha256=sha(quality_path))
        _write_json(receipt_path, receipt)
        return pixels_path, quality_path, receipt

    monkeypatch.setattr(mod.transfer, "prepare_pixels", fake_prepare_pixels)
    monkeypatch.setattr(mod.transfer, "load_new_backbone", lambda m: "dummy-backbone")
    monkeypatch.setattr(mod.transfer, "infer", lambda net, px: x.copy())

    spy = dict(fit_shapes=[], scored_calls=[])

    def fake_fit_codecs(train_vecs, settings, codec_dir, seed=8972, min_points=39):
        spy["fit_shapes"].append(tuple(train_vecs.shape))
        assert np.array_equal(train_vecs, x[pop.role.eq("pq_development").to_numpy()])
        codec_dir = Path(codec_dir)
        codec_dir.mkdir(parents=True, exist_ok=True)
        pq_file = codec_dir / "pq_1024_m64_b8.joblib"
        pq_file.write_bytes(b"synthetic-c0-pq64-codec-bytes")
        pq_sha = mod.B3_PQ64_CODEC_SHA256 if collide_b3_codec else sha(pq_file)
        return {
            "origin_1024": ("origin", None, dict(family="origin", profile="origin_1024")),
            "pq_1024_m64_b8": (
                "pq",
                _DummyPQCodec(),
                dict(
                    family="pq",
                    profile="pq_1024_m64_b8",
                    codec_filename=pq_file.name,
                    codec_file_bytes=pq_file.stat().st_size,
                    codec_sha256=pq_sha,
                    pq_fit_count=len(train_vecs),
                ),
            ),
        }

    orig_scored = mod.scored

    def spy_scored(pop_df, emb, qual, codec, kind):
        spy["scored_calls"].append(("origin_1024" if codec is None else "pq_1024_m64_b8", kind))
        return orig_scored(pop_df, emb, qual, codec, kind)

    monkeypatch.setattr(mod.transfer, "fit_codecs", fake_fit_codecs)
    monkeypatch.setattr(mod, "scored", spy_scored)

    return dict(
        facex_root=facex_root,
        c0_export=c0_export,
        in_dir=in_dir,
        data_root=tmp_path / "datasets",
        pos=pos,
        neg=neg,
        pq_dev_n=int(pop.role.eq("pq_development").sum()),
        spy=spy,
    )


@pytest.mark.parametrize("keep_raw,keep_pixels", [(False, False), (True, True)])
def test_run_c0_synthetic_cpu_end_to_end_and_retention(tmp_path: Path, monkeypatch, keep_raw: bool, keep_pixels: bool):
    env = _setup_synthetic_c0_env(tmp_path, monkeypatch)
    out_dir = tmp_path / f"stage3_fbcc_pq64_c0e40_r{int(keep_raw)}_p{int(keep_pixels)}"
    args = argparse.Namespace(
        c0_export=env["c0_export"],
        facex=env["facex_root"],
        data_root=env["data_root"],
        input_dir=env["in_dir"],
        c0_output=out_dir,
        keep_raw_results=keep_raw,
        keep_scores=False,
        keep_pixel_cache=keep_pixels,
    )
    result = mod.run_c0(args, expected_registered=env["pos"], expected_unknown=env["neg"])
    assert result == out_dir.resolve()

    # 1. PQ64 fitted strictly on pq_development embeddings only
    assert env["spy"]["fit_shapes"] == [(env["pq_dev_n"], 16)]

    # 2. scored() invoked ONCE per (profile, kind) -> Constant & FBCC share identical codec, gallery & queries
    assert env["spy"]["scored_calls"] == [
        ("origin_1024", "cal"),
        ("origin_1024", "test"),
        ("pq_1024_m64_b8", "cal"),
        ("pq_1024_m64_b8", "test"),
    ]

    # 3. Retention policy strictly enforced
    assert (out_dir / "safety_and_test_scores.csv.gz").is_file() is keep_raw
    assert (out_dir / "scratch/pixels/survface_resize_only/pixels.npy").is_file() is keep_pixels

    # 4. verify-c0 passes and 1% paired transitions are populated even when keep_raw=False
    verified = mod.verify_c0_bundle(out_dir, expected_registered=env["pos"], expected_unknown=env["neg"])
    assert verified["status"] == "verified"
    assert verified["primary_target_fpir"] == 0.01
    df_1 = pd.read_csv(out_dir / "summary/fpir_1pct_failure_decomposition.csv")
    pq_fbcc_b = df_1[
        (df_1["profile"] == "pq_1024_m64_b8")
        & (df_1["protocol"] == "B_frozen")
        & (df_1["method"] == "continuous_fiqa")
    ].iloc[0]
    assert not pd.isna(pq_fbcc_b["both_tp_with_const"])
    assert not pd.isna(pq_fbcc_b["fbcc_only_tp_vs_const"])
    assert not pd.isna(pq_fbcc_b["const_only_tp_vs_fbcc"])

    # 5. Tampering summary CSV breaks verify-c0
    tampered = out_dir / "summary/protocol_a_matched_fp.csv"
    tampered.write_text(tampered.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact mismatch"):
        mod.verify_c0_bundle(out_dir, expected_registered=env["pos"], expected_unknown=env["neg"])


def test_run_c0_blocks_b3_codec_reuse(tmp_path: Path, monkeypatch):
    env = _setup_synthetic_c0_env(tmp_path, monkeypatch, collide_b3_codec=True)
    args = argparse.Namespace(
        c0_export=env["c0_export"],
        facex=env["facex_root"],
        data_root=env["data_root"],
        input_dir=env["in_dir"],
        c0_output=tmp_path / "stage3_fbcc_pq64_c0e40_collide",
        keep_raw_results=False,
        keep_scores=False,
        keep_pixel_cache=False,
    )
    with pytest.raises(ValueError, match="matched B3 PQ64 codec"):
        mod.run_c0(args, expected_registered=env["pos"], expected_unknown=env["neg"])
