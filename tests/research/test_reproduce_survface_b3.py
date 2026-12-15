"""Tests for the reproduction boundary, summary bundle, retention, and duplicate sensitivity."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from research.experiments import reproduce_survface_b3 as r
from research.experiments import survface_b3_summary as summaries
from research.runtime.hashing import canonical_sha256
from research.experiments import survface_b3_duplicates as dup
from research.experiments import survface_b3_provenance as prov

_sibling = Path(__file__).resolve().parents[3] / "FaceX-Zoo"
FACEX_ROOT = Path(os.getenv("FACEX_ZOO_ROOT", _sibling if _sibling.is_dir() else "F:/FaceX-Zoo"))
FACEX_REF_PATH = FACEX_ROOT / "fine-tune/notebooks/reproduction/reference_recipe.json"


def _reference_recipe():
    return json.loads(FACEX_REF_PATH.read_text(encoding="utf-8"))


def fake_handoff(tmp, *, real_weights=False, with_provenance=True, historical=False):
    ref = _reference_recipe()

    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
        return hashlib.sha256(value).hexdigest()

    def doc(path, value):
        return put(path, json.dumps(value).encode("utf-8"))

    export = tmp / "export"
    training = tmp / "training"
    export.mkdir(parents=True)
    training.mkdir(parents=True)
    parent_run = tmp / "parent_run"
    parent = parent_run / "parent/epoch_24.pt"
    psha = put(parent, b"parent fixture")
    parent_plan = doc(parent.parent / "plan.json", dict(
        stage="parent", seed=8972, initial_weights="random", implementation=ref["implementation"],
        recipe=ref["parent"], monitor_inputs=ref["monitor_inputs"], keep_raw_results=False))
    parent_summary = doc(parent.parent / "summary.json", dict(
        checkpoint=parent.name, status="completed", epoch=24, sha256=psha, plan_sha256=parent_plan,
        keep_raw_results=False))
    (parent.parent / "COMPLETED").write_text(parent_summary, encoding="utf-8")
    execution_sources = {}
    if not historical:
        p_git = prov.capture_sources(Path(__file__).parent, [Path(__file__)], parent_run, "parent")
        p_runtime = dict(execution=dict(seed=8972, batch_size=128, settings=dict(phase="parent", resume=False, keep_raw_results=False)))
        p_start = dict(stage="parent", keep_raw_results=False, parent_sha256=None, scope="from_start",
                       git=p_git, runtime=p_runtime)
        p_start_sha = doc(parent_run / "source_snapshot/start.json", p_start)
        p_prov_sha = doc(parent_run / "parent_reproduction_provenance.json", dict(
            schema="clean-v3-parent-provenance-v1", stage="parent", run_id=parent_run.name,
            keep_raw_results=False, parent_checkpoint=parent.name, parent_checkpoint_sha256=psha,
            parent_plan_sha256=parent_plan, parent_summary_sha256=parent_summary,
            implementation_sha256=r.IMPLEMENTATION_SHA256,
            git=p_git, runtime=p_runtime, source_scope="from_start", start_receipt_sha256=p_start_sha,
        ))
        execution_sources["parent"] = dict(start_sha256=p_start_sha, scope="from_start", provenance_sha256=p_prov_sha)
    if real_weights:
        torch.save(r.transfer.FaceXMobileFaceNet(1024).state_dict(), export / "backbone.pt")
        wsha = r.sha(export / "backbone.pt")
    else:
        wsha = put(export / "backbone.pt", b"backbone fixture")
    csha = put(training / "epoch_10.pt", b"checkpoint fixture")
    plan = dict(
        parent_sha256=psha,
        cohort_sha256=r.ROSTER,
        recipe=ref["b3"],
        degradation=ref["degradation"],
        geometry="resize_only",
        warmup_source=None,
        arm=r.ARM,
        stage="calibration_study",
        head="adaface",
        roles_sha256=r.ROLES,
        seed=8972,
        implementation=ref["implementation"],
        study_code_sha256=r.B3_TRAINING_CODE_SHA256,
        keep_raw_results=False,
    )
    plan_id = r.canonical_digest(plan)
    plan_file_sha = doc(training / "plan.json", plan)
    latest = dict(file="epoch_10.pt", sha256=csha)
    progress = dict(plan_sha256=plan_id, latest=latest, checkpoints={"10": latest},
                    epochs=[dict(epoch=i) for i in range(1, 11)])
    prog_sha = doc(training / "progress.json", progress)
    (training / "COMPLETED").write_text(prog_sha, encoding="utf-8")
    export_meta = dict(
        status="completed", role="calibration_study", head="adaface", arm=r.ARM, epoch=10,
        classes=4255, images=176205, feat_dim=1024, seed=8972, roles_sha256=r.ROLES,
        train_roster_sha256=r.ROSTER, config=["resize_only", .0001, True],
        parent_sha256=psha, weights_sha256=wsha, training_checkpoint_sha256=csha,
        training_plan_sha256=plan_id,
    )
    seal = doc(export / "export.json", export_meta)
    (export / "COMPLETED").write_text(seal, encoding="utf-8")
    prov_file = None
    prov_sha = None
    if with_provenance:
        prov_file = "provenance.json"
        prov_sha = doc(tmp / prov_file, dict(
            schema="survface-b3-4255-provenance-v1",
            parent_sha256=psha, training_plan_sha256=plan_id, training_checkpoint_sha256=csha,
            keep_raw_results=False,
            export_code_sha256=r.EXPORT_CODE_SHA256,
            b3_training_code_sha256=r.B3_TRAINING_CODE_SHA256,
            weights_sha256=wsha,
        ))
    handoff = tmp / "handoff.json"
    doc(handoff, dict(
        **(dict(execution_sources=execution_sources, run_id=tmp.parent.name) if execution_sources else {}),
        schema="survface-b3-4255-handoff-v1",
        **export_meta,
        parent_checkpoint=parent.relative_to(tmp).as_posix(),
        parent_mode="historical" if historical else "new",
        training_keep_raw_results=False,
        parent_plan_sha256=parent_plan,
        parent_summary_sha256=parent_summary,
        export_manifest="export/export.json",
        backbone="export/backbone.pt",
        training_plan="training/plan.json",
        training_progress="training/progress.json",
        training_checkpoint="training/epoch_10.pt",
        export_manifest_sha256=seal,
        training_plan_file_sha256=plan_file_sha,
        training_progress_sha256=prog_sha,
        b3_training_code_sha256=r.B3_TRAINING_CODE_SHA256,
        export_code_sha256=r.EXPORT_CODE_SHA256,
        implementation_sha256=r.IMPLEMENTATION_SHA256,
        provenance_file=prov_file,
        provenance_file_sha256=prov_sha,
    ))
    return handoff


def _models():
    models = []
    for profile, space in summaries.PROFILES.items():
        for target in r.TARGETS:
            for method in ("global_safe", *r.METHODS):
                model = dict(score_space=space, method=method, target_fpir=target, fixture=profile)
                kind = "conditional" if method == "global_safe" else "continuous"
                models.append(dict(profile=profile, score_space=space, stage=method,
                                   target_fpir=target, model=model,
                                   model_uid=f"{kind}-threshold-{canonical_sha256(model)[:24]}"))
    return models


def _codecs(root):
    codecs = {}
    root.mkdir(exist_ok=True)
    for profile in summaries.PROFILES:
        if profile == "origin_1024":
            codecs[profile] = dict(profile=profile, family="origin")
        else:
            file = root / (profile + ".joblib")
            file.write_bytes(profile.encode())
            codecs[profile] = dict(profile=profile, family="pq", codec_sha256=r.sha(file),
                                   codec_filename=file.name, codec_file_bytes=file.stat().st_size)
    return codecs


def _bundle_args(out, ctx):
    git = {name: prov.capture_sources(Path(__file__).parent, [Path(__file__)], out, name)
           for name in ("ronbun", "facex_zoo")}
    provenance = dict(git=git, training_sources={}, runtime=prov.collect_runtime_environment(seed=8972))
    retention = dict(keep_raw_results=False, keep_scores=False, keep_pixel_cache=False)
    model = dict(run_id=ctx["run_id"], parent_sha256=ctx["parent_sha256"], arm=r.ARM, head="adaface",
                 training_sources={},
                 epoch=10, training_checkpoint_sha256=ctx["b3_checkpoint_sha256"],
                 weights_sha256=ctx["b3_backbone_sha256"], handoff_sha256=ctx["handoff_sha256"])
    plan = dict(schema="survface-b3-4255-fbcc-v1", model=model, seed=8972, targets=list(r.TARGETS),
                threshold_policy="empirical_safety", no_direction_removal=True, no_origin_fallback=True,
                retention_policy=retention, **retention, provenance=provenance, handoff_sha256=ctx["handoff_sha256"],
                inputs_sha256=ctx["input_manifest_sha256"])
    r.transfer.write_json(out / "plan.json", plan)
    return dict(retention_policy=retention, provenance=provenance, codecs=_codecs(out / "codecs"),
                threshold_models=_models())


def _synthetic_fixed_matched():
    fixed, matched = [], []
    pos = r.EXPECTED["test_registered_probe"]
    for idx, profile in enumerate(("origin_1024", "pq_1024_m32_b8", "pq_1024_m64_b8")):
        origin = profile.startswith("origin")
        rank_fail = pos - (200 - 10 * idx)
        top20 = pos - rank_fail
        for target in r.TARGETS:
            fields = dict(profile=profile, target=target, score_space="cosine" if origin else "negative_squared_l2_adc")
            for method in r.METHODS:
                tp = 12 if method == "continuous_fiqa" else 9
                fixed.append(dict(
                    **fields,
                    stage=method,
                    tp=tp,
                    fp=8,
                    rank_fail=rank_fail,
                    threshold_fail=top20 - tp,
                    tp_ci_low=(tp - 2) / pos,
                    tp_ci_high=(tp + 2) / pos,
                    delta_vs_const_low=0.0 if method == "continuous_const" else 1e-5,
                    delta_vs_const_high=0.0 if method == "continuous_const" else 5e-5,
                    threshold_min=0.5 if origin else -1.5,
                    threshold_max=(0.5 if origin else -1.5) if method == "continuous_const" else (0.7 if origin else -1.1),
                    threshold_model_uid=f"continuous-threshold-{profile}-{method}-{target}",
                ))
                if not origin:
                    matched.append(dict(
                        **fields,
                        stage=method,
                        tp=11,
                        matched_fp=10,
                        rank_fail=rank_fail,
                        threshold_fail=top20 - 11,
                        residual_offset=-0.02,
                        threshold_model_uid=f"continuous-threshold-{profile}-{method}-{target}",
                    ))
            if origin:
                matched.append(dict(
                    **fields,
                    stage="origin_cosine_roc",
                    true_positive_count=12,
                    false_positive_count=10,
                    rank_failure_count=rank_fail,
                    threshold_failure_count=top20 - 12,
                    threshold=0.75,
                ))
    fixed.extend([dict(row, stage="global_safe") for row in fixed if row["stage"] == "continuous_const"])
    model_map = {(x["profile"], x["target_fpir"], x["stage"]): x["model_uid"] for x in _models()}
    for row in fixed + matched:
        row["threshold_model_uid"] = model_map.get((row["profile"], row["target"], row["stage"]), "")
        if "residual_offset" in row:
            base = next(x for x in fixed if all(x[k] == row[k] for k in ("profile", "target", "stage")))
            for field in ("threshold_min", "threshold_max"):
                row[field] = base[field] + row["residual_offset"]
        if "threshold" in row:
            row["threshold_min"] = row["threshold_max"] = row["threshold"]
    return fixed, matched


# Regression #6, #7, #8: Sealed handoff & mutation / code-hash tampering blocked
def test_accepts_sealed_handoff_and_rejects_mutation(tmp_path):
    handoff = fake_handoff(tmp_path)
    loaded = r.read_handoff(handoff)
    assert loaded["classes"] == 4255
    assert loaded["export_code_sha256"] == r.EXPORT_CODE_SHA256

    # Mutate E10 checkpoint
    orig_e10 = (tmp_path / "training/epoch_10.pt").read_bytes()
    (tmp_path / "training/epoch_10.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Missing or changed artifact"):
        r.read_handoff(handoff)
    (tmp_path / "training/epoch_10.pt").write_bytes(orig_e10)

    # Mutate export_code_sha256 in handoff
    orig_handoff = handoff.read_bytes()
    mutated = json.loads(orig_handoff)
    mutated["export_code_sha256"] = "0" * 64
    handoff.write_text(json.dumps(mutated), encoding="utf-8")
    with pytest.raises(ValueError, match="export_code_sha256"):
        r.read_handoff(handoff)
    handoff.write_bytes(orig_handoff)

    # Mutate study_code_sha256 in training/plan.json (re-sealing hashes to simulate tampered training code)
    plan_path = tmp_path / "training/plan.json"
    bad_plan = json.loads(plan_path.read_bytes())
    bad_plan["study_code_sha256"] = "0" * 64
    plan_id = r.canonical_digest(bad_plan)
    plan_path.write_bytes(json.dumps(bad_plan).encode("utf-8"))
    plan_file_sha = r.sha(plan_path)
    prog = json.loads((tmp_path / "training/progress.json").read_bytes())
    prog["plan_sha256"] = plan_id
    (tmp_path / "training/progress.json").write_bytes(json.dumps(prog).encode("utf-8"))
    prog_sha = r.sha(tmp_path / "training/progress.json")
    (tmp_path / "training/COMPLETED").write_text(prog_sha, encoding="utf-8")
    exp = json.loads((tmp_path / "export/export.json").read_bytes())
    exp["training_plan_sha256"] = plan_id
    (tmp_path / "export/export.json").write_bytes(json.dumps(exp).encode("utf-8"))
    exp_sha = r.sha(tmp_path / "export/export.json")
    (tmp_path / "export/COMPLETED").write_text(exp_sha, encoding="utf-8")
    h = json.loads(orig_handoff)
    h.update(training_plan_sha256=plan_id, training_plan_file_sha256=plan_file_sha,
             training_progress_sha256=prog_sha, export_manifest_sha256=exp_sha)
    handoff.write_bytes(json.dumps(h).encode("utf-8"))
    with pytest.raises(ValueError, match="study_code_sha256"):
        r.read_handoff(handoff)


# Regression #15: 5,319-ID model blocked from entering FBCC
def test_never_admits_full_training_model_into_fbcc(tmp_path):
    handoff = fake_handoff(tmp_path)
    source = json.loads(handoff.read_bytes())
    source["classes"] = 5319
    handoff.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="4,255-ID"):
        r.read_handoff(handoff)


# Regression #17, #18, #19, #21: 44-row table, failure decomposition, B CI vs A omitted, summary bundle verification
def test_table_has_all_four_targets_and_reads_distinct_schemas(tmp_path):
    fixed, matched = _synthetic_fixed_matched()
    ctx = dict(
        run_id="sim_run",
        model_id=f"{r.ARM}/adaface/e10/cccccccccccc",
        checkpoint_epoch=10,
        parent_sha256="a" * 64,
        b3_checkpoint_sha256="b" * 64,
        b3_backbone_sha256="c" * 64,
        input_manifest_sha256="d" * 64,
        handoff_sha256="e" * 64,
    )
    result = r.collect_table(fixed, matched, context=ctx)
    assert len(result) == 44
    assert list(result.columns) == r.COMPARISON_COLUMNS
    assert set(result.target_fpir) == set(r.TARGETS)
    assert set(result[result.protocol == "B_frozen"].fp) == {8}
    assert set(result[result.protocol == "A_matched_fp_diagnostic"].fp) == {10}

    # Failure decomposition identities (#18)
    assert (result["rank_fail"] == result["registered"] - result["top20_count"]).all()
    assert (result["threshold_fail"] == result["top20_count"] - result["tp"]).all()
    assert (result["registered"] == result["tp"] + result["rank_fail"] + result["threshold_fail"]).all()

    # Protocol A/B CI & threshold policy separation (#19, #21)
    a_rows = result[result["protocol"] == "A_matched_fp_diagnostic"]
    b_rows = result[result["protocol"] == "B_frozen"]
    assert a_rows["tpir_ci_low"].isna().all() and a_rows["tpir_ci_high"].isna().all()
    assert (a_rows["tpir_ci_method"] == "not_computed").all()
    assert (a_rows["tpir_ci_omission_reason"] != "").all()
    assert b_rows["tpir_ci_low"].notna().all() and b_rows["tpir_ci_high"].notna().all()
    assert (b_rows["tpir_ci_method"] == r.PROTOCOL_B_CI_METHOD).all()
    assert set(a_rows["threshold_policy"]) != set(b_rows["threshold_policy"])

    # Summary bundle creation & automated verification
    bundle = r.write_summary_bundle(
        tmp_path,
        result,
        fixed=fixed,
        matched=matched,
        context=ctx,
        **_bundle_args(tmp_path, ctx),
    )
    for name in r.SUMMARY_RECOMMENDED_ORDER:
        assert (tmp_path / "summary" / name).is_file()
    assert (tmp_path / "comparison.csv").is_file()
    assert (tmp_path / "HOW_TO_READ.md").is_file()
    assert bundle["total_bytes"] > 0
    manifest = r.read(tmp_path / "bundle_manifest.json")
    assert manifest["file_count"] == 5
    assert manifest["total_bytes"] == bundle["total_bytes"]
    assert manifest["total_estimated_tokens"] == bundle["approximate_summary_tokens"]
    for relpath, info in manifest["files"].items():
        file = tmp_path / relpath
        assert info == dict(sha256=r.sha(file), bytes=file.stat().st_size, estimated_tokens=file.stat().st_size // 3)
    validation = r.verify_summary_bundle(tmp_path)
    assert all(validation["checks"].values())
    assert "validation_summary.json" not in validation["checked_summary_files"]
    assert "files" not in r.read(tmp_path / "summary/experiment_summary.json")["summary_bundle"]
    with pytest.raises(FileNotFoundError):
        r.verify_summary_bundle(tmp_path, require_completed=True)

    # Tampering summary/comparison.csv must fail verify_summary_bundle
    tampered = result.copy()
    tampered.loc[0, "tp"] = int(tampered.loc[0, "tp"]) + 1
    tampered.to_csv(tmp_path / "summary/comparison.csv", index=False)
    with pytest.raises((ValueError, AssertionError)):
        r.verify_summary_bundle(tmp_path, fixed, matched, context=ctx)

    # Budget mismatch in A rejected
    matched[-1]["matched_fp"] = 12
    with pytest.raises(ValueError, match="identical admissible budget"):
        r.collect_table(fixed, matched, context=ctx)


# Regression #4: CPU smoke on new handoff without historical export
def test_cpu_new_handoff_without_historical_export(tmp_path):
    original = tmp_path / "source"
    original.mkdir()
    fake_handoff(original, real_weights=True)
    path = original.rename(tmp_path / "moved") / "handoff.json"
    image = tmp_path / "sample.png"
    assert cv2.imwrite(str(image), np.full((24, 24, 3), 64, dtype=np.uint8))
    pop = pd.DataFrame({"role": ["pq_development"], "image_path": [str(image)]})
    args = SimpleNamespace(handoff=path, phase="smoke")
    r.smoke(args, pop, [{"sha256": r.sha(image)}])
    (path.parent / "training/COMPLETED").write_text("bad", encoding="utf-8")
    with pytest.raises(ValueError, match="progress.json"):
        r.read_handoff(path)


def test_requires_explicit_reference_smoke():
    with pytest.raises(ValueError, match="explicit"):
        r.smoke(SimpleNamespace(handoff=None, phase="smoke"), None, None)


def test_independent_inputs_migrate_and_move(tmp_path, monkeypatch):
    p = r.portable
    root = tmp_path / "data"
    role = root / "QMUL-SurvFace" / p.ROLE_FILE
    role.parent.mkdir(parents=True)
    role.write_text("image_id,image_path\nsample,training_set/a.png\n", encoding="utf-8")
    cache = tmp_path / "quality"
    cache.mkdir()
    (cache / "COMPLETED").touch()
    (cache / "image_hashes.jsonl").write_text(json.dumps(dict(image_id="sample", sha256="a" * 64)), encoding="utf-8")
    np.save(cache / "quality.npy", np.array([.125], dtype=np.float32))
    files = {name: r.sha(cache / name) for name in ("quality.npy", "image_hashes.jsonl")}
    (cache / "manifest.json").write_text(json.dumps(dict(status="completed", files=files)), encoding="utf-8")
    monkeypatch.setattr(p, "ROLES", r.sha(role))
    monkeypatch.setattr(p, "LEDGER", files["image_hashes.jsonl"])
    monkeypatch.setattr(p, "QUALITY", files["quality.npy"])
    out = tmp_path / "inputs"
    p.prepare_bundle(out, root, "migrate", cache=cache)
    moved = out.rename(tmp_path / "moved")
    cache.rename(tmp_path / "unused")
    meta, pop, _ = p.load_bundle(moved, tmp_path / "other")
    assert meta["mode"] == "migrate"
    assert pop.image_path.iloc[0] == str((tmp_path / "other").resolve() / "QMUL-SurvFace/training_set/a.png")
    (moved / "quality.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="quality.npy"):
        p.load_bundle(moved, root)


def test_generate_uses_rgb_and_pinned_ledger(tmp_path, monkeypatch):
    p = r.portable
    root = tmp_path / "QMUL-SurvFace"
    image = root / "training_set/a.png"
    image.parent.mkdir(parents=True)
    assert cv2.imwrite(str(image), np.full((16, 16, 3), [1, 2, 3], dtype=np.uint8))
    role = root / p.ROLE_FILE
    role.parent.mkdir(parents=True)
    role.write_text("image_id,image_path\nsample,training_set/a.png\n", encoding="utf-8")
    checkpoint = tmp_path / "fixture"
    checkpoint.write_bytes(b"test")
    line = json.dumps(dict(image_id="sample", sha256=r.sha(image))) + "\r\n"
    monkeypatch.setattr(p, "ROLES", r.sha(role))
    monkeypatch.setattr(p, "LEDGER", hashlib.sha256(line.encode()).hexdigest())
    monkeypatch.setattr(p, "CR_FIQA", r.sha(checkpoint))
    monkeypatch.setattr(p.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(p.torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(p, "load_cr_fiqa", lambda *args, **kwargs: (None, None))

    def fake_fiqa(model, pixels, **kwargs):
        assert pixels.shape == (1, 112, 112, 3)
        assert pixels[0, 0, 0].tolist() == [3, 2, 1]
        return np.array([.5], dtype=np.float32)

    monkeypatch.setattr(p, "infer_cr_fiqa_scores", fake_fiqa)
    out = tmp_path / "generated"
    p.prepare_bundle(out, tmp_path, "generate", checkpoint=checkpoint)
    assert p.load_bundle(out, tmp_path)[0]["mode"] == "generate"
    image.write_bytes(cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes())
    monkeypatch.setattr(p, "infer_cr_fiqa_scores", lambda *a, **kw: np.array([.1]))
    with pytest.raises(ValueError, match="image_hashes"):
        p.prepare_bundle(tmp_path / "wrong", tmp_path, "generate", checkpoint=checkpoint)
    assert not (tmp_path / "wrong").exists()


# Regression #13: Standalone verify-images detects missing & corrupted images
def test_verify_all_images_pass_missing_and_corrupted(tmp_path, monkeypatch):
    p = r.portable
    root = tmp_path / "QMUL-SurvFace"
    img1 = root / "training_set/a.png"
    img2 = root / "training_set/b.png"
    img1.parent.mkdir(parents=True)
    assert cv2.imwrite(str(img1), np.full((16, 16, 3), 10, dtype=np.uint8))
    assert cv2.imwrite(str(img2), np.full((16, 16, 3), 20, dtype=np.uint8))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "population.csv").write_text(
        "image_id,role,image_path\nid1,pq_development,training_set/a.png\nid2,test_unknown_probe,training_set/b.png\n",
        encoding="utf-8",
    )
    ledger_lines = [
        json.dumps(dict(image_id="id1", sha256=r.sha(img1))),
        json.dumps(dict(image_id="id2", sha256=r.sha(img2))),
    ]
    (bundle / "image_hashes.jsonl").write_text("\n".join(ledger_lines) + "\n", encoding="utf-8")
    np.save(bundle / "quality.npy", np.array([0.2, 0.4], dtype=np.float32))
    files = {n: r.sha(bundle / n) for n in p.FILES}
    (bundle / "manifest.json").write_text(json.dumps(dict(
        schema=p.SCHEMA, status="completed", mode="migrate", files=files, fiqa=p.FIQA,
    )), encoding="utf-8")
    (bundle / "COMPLETED").write_text(r.sha(bundle / "manifest.json"), encoding="utf-8")
    monkeypatch.setattr(p, "ROLES", files["population.csv"])
    monkeypatch.setattr(p, "LEDGER", files["image_hashes.jsonl"])
    monkeypatch.setattr(p, "QUALITY", files["quality.npy"])

    buf = io.StringIO()
    ok = p.verify_all_images(bundle, tmp_path, progress_every=1, stream=buf, check_decode=True)
    assert ok["status"] == "passed" and ok["full_verification_completed"] is True
    assert ok["verified_images"] == 2 and ok["error_count"] == 0
    assert "[verify-images] 2/2" in buf.getvalue()
    with pytest.raises(FileExistsError):
        p.verify_all_images(bundle, tmp_path, report_path=bundle / "manifest.json")
    with pytest.raises(ValueError, match="nonnegative"):
        p.verify_all_images(bundle, tmp_path, max_errors=-1)

    img1.unlink()
    img2.write_bytes(b"corrupted")
    bad = p.verify_all_images(bundle, tmp_path, progress_every=1, stream=io.StringIO())
    assert bad["status"] == "failed" and bad["full_verification_completed"] is False
    assert bad["error_count"] == 2
    assert bad["errors_by_reason"] == {"missing": 1, "hash_mismatch": 1}


# Regression #14: Retention policy separates keep_raw_results (scores) vs keep_pixel_cache
@pytest.mark.parametrize("keep_scores,keep_pixel_cache,cleanup_error", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, False), (True, False, True),
])
def test_retention_policy_separates_scores_and_pixel_cache(tmp_path, monkeypatch, keep_scores, keep_pixel_cache,
                                                           cleanup_error):
    handoff = fake_handoff(tmp_path / "hf")
    model = r.read_handoff(handoff)
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    for name in r.portable.FILES:
        (input_dir / name).write_bytes(name.encode())
    r.transfer.write_json(input_dir / "manifest.json", dict(
        status="completed", mode="migrate", files={n: r.sha(input_dir / n) for n in r.portable.FILES}))
    (input_dir / "COMPLETED").write_text(r.sha(input_dir / "manifest.json"))
    out = tmp_path / f"out_{int(keep_scores)}_{int(keep_pixel_cache)}"
    fixed_rows, matched_rows = _synthetic_fixed_matched()

    monkeypatch.setattr(r.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(r.torch.cuda, "get_device_name", lambda *a: "MockGPU")
    monkeypatch.setattr(r.shutil, "disk_usage", lambda p: SimpleNamespace(free=100 * 2**30))

    def fake_prepare(ds, policy, pop, folder, ledger, scratch, report):
        start_info = r.read(out / "plan.json")["provenance"]
        for label in ("ronbun", "facex_zoo"):
            prov.verify_sources(out, start_info["git"][label], label)
        pdir = scratch / "pixels/survface_resize_only"
        pdir.mkdir(parents=True, exist_ok=True)
        pixels = pdir / "pixels.npy"
        quality = pdir / "quality.npy"
        np.save(pixels, np.zeros((2, 112, 112, 3), dtype=np.uint8))
        np.save(quality, np.zeros(2, dtype=np.float32))
        (pdir / "receipt.json").write_text("{}", encoding="utf-8")
        return pixels, quality, {"mock": True}

    monkeypatch.setattr(r.transfer, "prepare_pixels", fake_prepare)
    monkeypatch.setattr(r.transfer, "load_new_backbone", lambda m: None)
    monkeypatch.setattr(r.transfer, "infer", lambda net, px: np.ones((2, 1024), dtype=np.float32))
    def fake_codecs(x, settings, root, **kwargs):
        return {p: (meta["family"], None if meta["family"] == "origin" else object(), meta)
                for p, meta in _codecs(root).items()}

    monkeypatch.setattr(r.transfer, "fit_codecs", fake_codecs)
    fake_test = pd.DataFrame({"is_mated": [True] * 60423 + [False] * 121736})
    monkeypatch.setattr(r, "scored", lambda pop, x, q, codec, kind: fake_test)
    monkeypatch.setattr(
        r,
        "evaluate_with_models",
        lambda cal, test, space, profile, origin_cal, *, include_details: (
            [row for row in fixed_rows if row["profile"] == profile],
            [row for row in matched_rows if row["profile"] == profile],
            [pd.DataFrame({"sample_id": ["s1"], "profile": [profile], "score": [0.5]})],
            [m for m in _models() if m["profile"] == profile],
        ),
    )

    pop = pd.DataFrame({"role": ["pq_development", "test_unknown_probe"]})
    args = SimpleNamespace(
        facex=FACEX_ROOT,
        handoff=handoff,
        output=out,
        keep_raw_results=keep_scores,
        keep_scores=keep_scores,
        keep_pixel_cache=keep_pixel_cache,
    )
    if cleanup_error:
        monkeypatch.setattr(r, "_cleanup_pixel_cache", lambda *args: [])
        with pytest.raises(OSError, match="cleanup"):
            r.execute(args, model, {"mode": "migrate"}, input_dir, pop, [])
        assert not (out / "COMPLETED.json").exists()
        assert (out / "bundle_manifest.json").is_file()
        assert (out / "scratch/pixels/survface_resize_only/pixels.npy").is_file()
        return
    r.execute(args, model, {"mode": "migrate"}, input_dir, pop, [])

    done = r.read(out / "COMPLETED.json")
    assert (out / "summary/comparison.csv").is_file()
    assert (out / "summary/validation_summary.json").is_file()
    assert (out / "safety_and_test_scores.csv.gz").is_file() is keep_scores
    assert (out / "scratch/pixels/survface_resize_only/pixels.npy").is_file() is keep_pixel_cache
    assert done["retention_policy"]["keep_raw_results"] is keep_scores
    assert done["retention_policy"]["keep_pixel_cache"] is keep_pixel_cache
    assert r.verify_result(out, handoff, input_dir)["status"] == "passed"
    (input_dir / "quality.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Missing or changed artifact"):
        r.verify_result(out, handoff, input_dir)
    (input_dir / "manifest.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="selected handoff"):
        r.verify_result(out, handoff, input_dir)


# Regression #16: Identity separation & pq_development subset enforcement
def test_inputs_rejects_identity_overlap_and_non_train_pq_dev(tmp_path, monkeypatch):
    facex = tmp_path / "FaceX-Zoo"
    (facex / "fine-tune/modules").mkdir(parents=True)
    (facex / "fine-tune/modules/survface_clean_v3_controls.py").write_text("# stub\n", encoding="utf-8")

    # Build a minimal valid-like population that violates fit/safety overlap
    rows = [
        dict(image_id="t1", role="calibration_gallery", fr_train="1", source_identity_id="id_train", identity_id="id_train"),
        dict(image_id="t2", role="calibration_registered_probe", fr_train="1", source_identity_id="id_train", identity_id="id_train"),
        dict(image_id="p1", role="pq_development", fr_train="1", source_identity_id="id_train", identity_id="id_train"),
        dict(image_id="f1", role="calibration_fit", fr_train="0", source_identity_id="id_shared", identity_id="id_shared"),
        dict(image_id="s1", role="calibration_safety", fr_train="0", source_identity_id="id_shared", identity_id="id_shared"),
        dict(image_id="g1", role="test_gallery", fr_train="0", source_identity_id="id_test", identity_id="id_test"),
        dict(image_id="r1", role="test_registered_probe", fr_train="0", source_identity_id="id_test", identity_id="id_test"),
        dict(image_id="u1", role="test_unknown_probe", fr_train="0", source_identity_id="id_unk", identity_id="id_unk"),
    ]
    bad_pop = pd.DataFrame(rows)
    monkeypatch.setattr(r.portable, "load_bundle", lambda folder, root: ({"mode": "migrate"}, bad_pop, []))
    with pytest.raises(ValueError, match="overlap"):
        r.inputs(facex, tmp_path, tmp_path)
    bad_pop.loc[bad_pop.role.eq("calibration_fit"), "source_identity_id"] = "fit"
    bad_pop.loc[bad_pop.role.eq("pq_development"), "fr_train"] = "0"
    with pytest.raises(ValueError, match="not train-only"):
        r.inputs(facex, tmp_path, tmp_path)


# Regression #20 & #21: Duplicate audit (multi-occurrence + anonymous) & 4-condition sensitivity (A vs B)
def _duplicate_example():
    # 10 registered + 100 unknown (including 2 train-overlap rows sharing 1 hash + 1 test-overlap row + 10 anonymous)
    pop_rows = []
    ledger = []
    # Train row whose hash matches 2 unknown rows (tests multi-occurrence hash handling!)
    pop_rows.append(dict(image_id="tr_0", role="calibration_gallery", fr_train="1", source_identity_id="T0", identity_id="T0"))
    ledger.append(dict(image_id="tr_0", sha256="h_train_dup"))
    for i in range(10):
        h = "h_reg_dup" if i == 0 else f"h_reg_{i}"
        pop_rows.append(dict(image_id=f"reg_{i}", role="test_registered_probe", fr_train="0", source_identity_id=f"R{i}", identity_id=f"R{i}"))
        ledger.append(dict(image_id=f"reg_{i}", sha256=h))
    for i in range(100):
        if i in (0, 1):
            h, sid = "h_train_dup", f"U{i}"
        elif i == 2:
            h, sid = "h_reg_dup", f"U{i}"
        elif i >= 90:
            h, sid = f"h_anon_{i}", ""
        else:
            h, sid = f"h_unk_{i}", f"U{i}"
        pop_rows.append(dict(image_id=f"unk_{i}", role="test_unknown_probe", fr_train="0", source_identity_id=sid, identity_id=sid))
        ledger.append(dict(image_id=f"unk_{i}", sha256=h))
    pop = pd.DataFrame(pop_rows)

    audit = dup.audit_population_duplicates(pop, ledger)
    assert audit["condition_exclusions"]["Exclude-Train-Overlap"] == {"unique_excluded_hashes": 1, "excluded_unknown_queries": 2}
    assert audit["condition_exclusions"]["Exclude-Test-Overlap"] == {"unique_excluded_hashes": 1, "excluded_unknown_queries": 1}
    assert audit["condition_exclusions"]["Exclude-All-Overlap"] == {"unique_excluded_hashes": 2, "excluded_unknown_queries": 3}
    assert audit["anonymous_unknown_probe_count"] == 10
    assert audit["macro_sha256_overlaps"]["fr_train__vs__test_unknown_probe"]["right_multi_occurrence_hashes"] == 1

    # Build synthetic scores for Origin, PQ32, PQ64
    scores_by_profile = {}
    for profile in ("origin_1024", "pq_1024_m32_b8", "pq_1024_m64_b8"):
        parts = []
        for target in r.TARGETS:
            for stage in r.METHODS:
                reg_scores = np.linspace(0.6, 0.95, 10)
                unk_scores = np.linspace(0.1, 0.99, 100)
                # Make overlapped unknown rows (indices 0, 1, 2) have high scores so excluding them reduces FP in B!
                unk_scores[0] = 0.995
                unk_scores[1] = 0.996
                unk_scores[2] = 0.997
                tau = np.full(110, 0.85 if stage == "continuous_const" else 0.84)
                parts.append(pd.DataFrame(dict(
                    sample_id=[f"reg_{i}" for i in range(10)] + [f"unk_{i}" for i in range(100)],
                    identity_id=[f"R{i}" for i in range(10)] + [f"U{i}" if i < 90 else "" for i in range(100)],
                    role=["test_registered_probe"] * 10 + ["test_unknown_probe"] * 100,
                    score=np.concatenate([reg_scores, unk_scores]),
                    is_mated=[True] * 10 + [False] * 100,
                    top_k_correct=[True] * 8 + [False] * 2 + [False] * 100,
                    true_identity_score=np.concatenate([reg_scores[:8], [np.nan, np.nan], [np.nan] * 100]),
                    profile=profile,
                    target=target,
                    stage=stage,
                    threshold=tau,
                )))
        scores_by_profile[profile] = pd.concat(parts, ignore_index=True)

    return scores_by_profile, pop, ledger


def test_duplicate_audit_and_sensitivity_separates_a_and_b():
    scores_by_profile, pop, ledger = _duplicate_example()
    table, audited = dup.compute_duplicate_sensitivity(scores_by_profile, pop, ledger)
    assert audited["verified_query_groups"] == 24 and audited["queries_per_group"] == 110
    assert len(table) == 4 * 44
    # In B_frozen, excluding high-scoring overlapped unknown rows reduces FP by exact count (2 / 1 / 3) while TP stays constant
    b_all = table[(table["condition"] == "Exclude-All-Overlap") & (table["protocol"] == "B_frozen")]
    assert (b_all["unknown"] == 97).all()
    assert (b_all["delta_tp_vs_official"] == 0).all()
    assert (b_all["delta_fp_vs_official"] == -3).all()
    assert not b_all["threshold_refitted_on_test"].any()
    # In A_matched_fp_diagnostic, budget is recomputed for unknown=97 (floor(0.10*97)=9 vs floor(0.10*100)=10)
    a_all_10 = table[(table["condition"] == "Exclude-All-Overlap") & (table["protocol"] == "A_matched_fp_diagnostic") & (table["target_fpir"] == 0.10)]
    assert (a_all_10["unknown"] == 97).all()
    assert (a_all_10["fp"] <= 9).all()
    assert a_all_10["diagnostic_budget_recomputed"].all()


def test_facex_training_plan_export_recover_and_ronbun_cpu(tmp_path, monkeypatch):
    """Use the producer's real plan, model initialization, export and recovery. No train step."""
    monkeypatch.syspath_prepend(str(FACEX_ROOT / "fine-tune"))
    from modules import reproduce_survface_b3 as producer

    ref = producer.verify_code_contract()
    assert producer.REFERENCE.resolve() == FACEX_REF_PATH.resolve()
    run = tmp_path / "new_b3"
    parent = run / "parent"
    parent.mkdir(parents=True)
    parent_start = producer._start_stage(run, "parent", ref, False, False)
    writer = producer.b3.write_json
    writer(parent / "plan.json", dict(stage="parent", recipe=producer.clean.recipe("parent"),
           initial_weights="random", parent_sha256=None, seed=8972,
           implementation=producer.clean.files_for_protocol(), monitor_inputs=ref["monitor_inputs"]))
    plan_sha = r.sha(parent / "plan.json")
    checkpoint = parent / "epoch_24_abcdef012345.pt"
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self, *a, **kw: self)
    weights = producer.clean.make_model("parent", ref["parent"]).backbone.state_dict()
    weights["bn.num_batches_tracked"].fill_(589104)
    weights["bn.weight"].fill_(0.75)
    torch.save(dict(epoch=24, completed=True, seed=8972, backbone_state_dict=weights,
                    extra_meta=dict(stage="pretrain", plan_sha256=plan_sha)), checkpoint)
    epochs = [dict(epoch=e, **({"zero_shot": {}} if e in (2, 5, 10, 18, 24) else {})) for e in range(1, 25)]
    writer(parent / "summary.json", dict(status="completed", epoch=24, checkpoint=checkpoint.name,
           sha256=r.sha(checkpoint), plan_sha256=plan_sha, parent_sha256=None, keep_raw_results=False, epochs=epochs))
    (parent / "COMPLETED").write_text(r.sha(parent / "summary.json"))
    writer(run / "parent_reproduction_provenance.json", producer._build_parent_provenance_payload(
        run, checkpoint, r.sha(checkpoint), r.read(parent / "summary.json"), ref, parent_start,
        finished=producer._finish_stage(run, "parent", parent_start)))
    _, parent_sha, state = producer.parent_artifact(run)
    monkeypatch.setattr(producer.b3, "PARENT_SHA", parent_sha)
    export = run / "survface_b3_4255"
    train = export / "training"
    b3_start = producer._start_stage(export, "b3", ref, False, False, parent_sha=parent_sha)
    assert b3_start["scope"] == "from_start"
    # Only the roster contents and hardware receipt are synthetic. The producer builds the plan.
    rows = [(None, i % 4255) for i in range(176205)]
    digest = producer.b3.digest
    class PlanWritten(Exception):
        pass
    def stop_before_training(*_):
        raise PlanWritten()
    with monkeypatch.context() as patch:
        patch.setattr(producer.b3, "use_cuda", lambda: {"device": "cpu_fixture"})
        patch.setattr(producer.b3, "digest", lambda data: r.ROSTER if data is rows else digest(data))
        patch.setattr(producer.b3, "set_seed", stop_before_training)
        with pytest.raises(PlanWritten):
            producer.b3.train_one(train, None, rows, "adaface", producer.ARM, producer.CONFIG,
                                  state, end=10, keep=False, stage="calibration_study")
    plan = r.read(train / "plan.json")
    recipe = plan["recipe"]
    assert type(recipe["scale"]) is float and type(ref["b3"]["scale"]) is int
    assert r.canonical_digest(recipe) != r.B3_RECIPE_SHA256
    assert r.canonical_digest(r.normalized_b3_recipe(recipe)) == r.B3_RECIPE_SHA256
    assert producer.normalized_b3_recipe(recipe) == r.normalized_b3_recipe(recipe)
    assert type(recipe["augmentation"]["rotation_degrees"]) is float
    model = producer.clean.make_model("finetune", recipe, state)
    assert torch.equal(model.backbone.bn.weight, weights["bn.weight"])
    model.backbone.bn.weight.detach().fill_(0.875)
    plan_id = digest(plan)
    torch.save(dict(epoch=10, plan_sha256=plan_id, model=model.state_dict()), train / "epoch_10.pt")
    latest = dict(file="epoch_10.pt", sha256=r.sha(train / "epoch_10.pt"))
    progress = dict(plan_sha256=plan_id, epochs=epochs[:10], checkpoints={"10": latest}, latest=latest)
    writer(train / "progress.json", progress)
    (train / "COMPLETED").write_text(r.sha(train / "progress.json"))
    producer.promotion.export_one(export / "export", train, progress, head="adaface", arm=producer.ARM,
                                  config=producer.CONFIG, epoch=10, kept_roster_hash=r.ROSTER)
    producer.reproduce(tmp_path, run, run, "recover")
    handoff = export / "handoff.json"
    producer.verify_handoff_contract(handoff)
    loaded = r.read_handoff(handoff)
    assert loaded["training_plan_sha256"] == r.canonical_digest(plan)
    assert loaded["parent_sha256"] == parent_sha
    assert loaded["training_sources"]["b3"]["source_snapshot_sha256"] == r.sha(export / "source_snapshot/b3.zip")
    assert loaded["training_checkpoint_sha256"] == latest["sha256"]
    assert loaded["weights_sha256"] == r.sha(export / "export/backbone.pt")
    loaded_model = r.transfer.load_new_backbone(loaded)
    assert torch.equal(loaded_model.bn.weight.detach().cpu(), model.backbone.bn.weight.detach())
    assert not (export / "provenance.json").exists()
    assert set(r.read(handoff)["execution_sources"]) == {"parent", "b3"}
    for source in (run / "source_snapshot/parent.zip", export / "source_snapshot/b3.zip"):
        raw = source.read_bytes()
        source.write_bytes(raw + b"altered")
        with pytest.raises(ValueError, match="snapshot"):
            r.read_handoff(handoff)
        source.write_bytes(raw)
    (parent / "COMPLETED").unlink()
    with pytest.raises(ValueError, match="Parent provenance"):
        r.read_handoff(handoff)


@pytest.mark.parametrize("key,bad", [("scale", True), ("weight_decay", False), ("scale", 64.1),
                                     ("l_a", "10"), ("lamda", float("inf"))])
def test_recipe_normalization_rejects_non_integer_values(key, bad):
    with pytest.raises(ValueError, match="integer-valued"):
        r.normalized_b3_recipe(dict(_reference_recipe()["b3"], **{key: bad}))


@pytest.mark.parametrize("key,bad", [("scale", 63.0), ("head_lr", 0.0001), ("epochs", 10.0),
                                     ("batch", 64.0), ("detach_margin_norm", 1)])
def test_recipe_normalization_preserves_other_type_and_value_differences(key, bad):
    recipe = dict(_reference_recipe()["b3"], **{key: bad})
    assert r.canonical_digest(r.normalized_b3_recipe(recipe)) != r.B3_RECIPE_SHA256


@pytest.mark.parametrize("field,value", [
    ("sample_id", "reg_1"), ("identity_id", "changed"), ("role", "test_unknown_probe"),
    ("is_mated", False), ("top_k_correct", False), ("true_identity_score", 0.58),
    ("score", 0.99), ("score", float("inf")), ("threshold", float("nan")), ("target", 0.019),
    ("stage", "other"), ("profile", "wrong"),
])
def test_duplicate_replay_rejects_misaligned_queries(field, value):
    scores, pop, ledger = _duplicate_example()
    scores["origin_1024"].loc[0, field] = value
    with pytest.raises(ValueError):
        dup.compute_duplicate_sensitivity(scores, pop, ledger)


def test_duplicate_replay_rejects_joint_permutation_and_bad_official_denominator():
    scores, pop, ledger = _duplicate_example()
    original, _ = dup.compute_duplicate_sensitivity(scores, pop, ledger)
    expected = original[original.condition.eq("Official")].copy()
    expected.loc[expected.index[0], "unknown"] += 1
    with pytest.raises(ValueError, match="expected official"):
        dup.compute_duplicate_sensitivity(scores, pop, ledger, expected_official=expected)
    df = scores["origin_1024"]
    # Every method and target agrees with the others, yet they all disagree with the roster.
    df.loc[df.sample_id.isin(["unk_0", "unk_1"]), "sample_id"] = df.sample_id.map({"unk_0": "unk_1", "unk_1": "unk_0"})
    with pytest.raises(ValueError, match="population"):
        dup.compute_duplicate_sensitivity(scores, pop, ledger)


@pytest.mark.parametrize("source,index,key,value", [
    ("fixed", 0, "tp_ci_low", None), ("fixed", 0, "tp_ci_high", float("inf")),
    ("fixed", 0, "delta_vs_const_high", float("nan")), ("fixed", 0, "tp", 0.75),
    ("fixed", 0, "stage", "continuous_fiqa"), ("fixed", 0, "registered", 99),
    ("fixed", 0, "target_met", False), ("fixed", 0, "top20_count", 300),
    ("fixed", 0, "score_space", "negative_squared_l2_adc"),
    ("fixed", 0, "profile", "pq_1024_m128_b8"), ("matched", 0, "stage", "continuous_const"),
    ("matched", -1, "stage", "continuous_const"), ("matched", -1, "residual_offset", None),
])
def test_invalid_operating_points_fail_closed(source, index, key, value):
    fixed, matched = _synthetic_fixed_matched()
    (fixed if source == "fixed" else matched)[index][key] = value
    with pytest.raises(ValueError):
        r.collect_table(fixed, matched)


def _context():
    return dict(run_id="0001", model_id=f"{r.ARM}/adaface/e10/cccccccccccc", checkpoint_epoch=10,
                parent_sha256="a" * 64, b3_checkpoint_sha256="b" * 64, b3_backbone_sha256="c" * 64,
                input_manifest_sha256="d" * 64, handoff_sha256="e" * 64)


def test_manifest_and_summary_tamper_rejected(tmp_path):
    ctx = _context()
    fixed, matched = _synthetic_fixed_matched()
    table = r.collect_table(fixed, matched, context=ctx)
    args = _bundle_args(tmp_path, ctx)
    r.write_summary_bundle(tmp_path, table, fixed=fixed, matched=matched, context=ctx, **args)
    for name, mutate in (
        ("summary/experiment_summary.json", lambda doc: doc.update(completed_tasks=11)),
        ("summary/experiment_summary.json", lambda doc: doc["denominators"].update(unknown=121735)),
        ("summary/provenance.json", lambda doc: doc["context"].update(run_id="different")),
        ("summary/provenance.json", lambda doc: doc["threshold_models"][0]["model"].update(target_fpir=0.9)),
        ("summary/provenance.json", lambda doc: doc["threshold_models"].pop()),
        ("summary/provenance.json", lambda doc: doc["retention_policy"].update(keep_scores=True)),
        ("summary/validation_summary.json", lambda doc: doc["checks"].update(protocol_b_ci_present=False)),
        ("plan.json", lambda doc: doc.update(no_origin_fallback=False)),
        ("bundle_manifest.json", lambda doc: doc.update(total_bytes=1)),
    ):
        path = tmp_path / name
        original = path.read_bytes()
        data = json.loads(original)
        mutate(data)
        r.transfer.write_json(path, data)
        with pytest.raises(ValueError):
            r.verify_summary_bundle(tmp_path)
        path.write_bytes(original)
    for name in ("fixed.csv", "matched_fp.csv", "comparison.csv", "HOW_TO_READ.md",
                 "source_snapshot/ronbun.zip", "codecs/pq_1024_m32_b8.joblib"):
        path = tmp_path / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n")
        with pytest.raises(ValueError):
            r.verify_summary_bundle(tmp_path)
        path.write_bytes(original)
    assert r.verify_summary_bundle(tmp_path)["status"] == "passed"


def test_real_threshold_models_roundtrip_without_inference(tmp_path, monkeypatch):
    # Exercise the real calibration and CI serializers on tiny synthetic CPU data.
    def scores(counts):
        roles = np.repeat(list(counts), list(counts.values()))
        n = len(roles)
        good = np.char.endswith(roles, "registered_probe")
        score = np.random.default_rng(42).uniform(0.1, 0.9, n)
        return pd.DataFrame(dict(role=roles, score=score, is_mated=good, top_k_correct=good,
                                 true_identity_score=np.where(good, score - 0.03, np.nan),
                                 sample_id=[str(i) for i in range(n)], identity_id=[f"id_{i//2}" for i in range(n)],
                                 fiqa_score=np.linspace(-2, 2, n)))
    cal = scores(dict(calibration_registered_probe=20, calibration_fit=200, calibration_safety=100))
    test = scores(dict(test_registered_probe=20, test_unknown_probe=100))
    monkeypatch.setitem(r.EXPECTED, "test_registered_probe", 20)
    monkeypatch.setitem(r.EXPECTED, "test_unknown_probe", 100)
    ctx = _context()
    fixed, matched, thresholds = [], [], []
    for profile, space in summaries.PROFILES.items():
        a, b, details, models = r.evaluate_with_models(cal, test, space, profile, cal, include_details=False)
        assert not details
        fixed.extend(a)
        matched.extend(b)
        thresholds.extend(models)
    assert len(thresholds) == 36
    args = _bundle_args(tmp_path, ctx)
    args["threshold_models"] = thresholds
    table = r.collect_table(fixed, matched, context=ctx)
    r.write_summary_bundle(tmp_path, table, fixed=fixed, matched=matched, context=ctx, **args)
    assert r.verify_summary_bundle(tmp_path)["rows_checked"] == 44


def test_notebook_image_check_skips_model_preparation_and_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("FACE_MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("RONBUN_RESULTS_ROOT", str(tmp_path))
    path = Path(__file__).resolve().parents[2] / "notebooks/reproduction/03_survface_b3_fbcc.ipynb"
    code = ["".join(c["source"]) for c in r.read(path)["cells"] if c["cell_type"] == "code"]
    calls = []
    namespace = {}
    exec(code[0], namespace)
    handoff = namespace["handoff"]
    handoff.parent.mkdir(parents=True)
    handoff.touch()
    namespace.update(VERIFY_ALL_IMAGES=True, cli=lambda phase, *args: calls.append(phase))
    for cell in code[1:]:
        exec(cell, namespace)
    assert calls == ["verify-images"]
    calls.clear()
    for option, value in (("RUN_FRESH", True), ("SMOKE_REFERENCE", True),
                          ("INPUT_MODE", "generate"), ("INPUT_MODE", "migrate")):
        with pytest.raises(ValueError):
            exec(code[1], dict(namespace, **{option: value}))
        assert not calls


def test_capture_includes_staged_and_untracked_sources_only(tmp_path, monkeypatch):
    repo = tmp_path / "example"
    repo.mkdir()
    files = [repo / item for item in ("staged.py", "new.py", "api_token.py", "raw.pt")]
    for path in files:
        path.write_bytes(path.name.encode())
    def git(path, *args):
        if args[0] == "status":
            return SimpleNamespace(returncode=0, stdout="M  staged.py\0?? new.py\0?? raw.pt\0?? api_token.py\0")
        if args[0] == "diff":
            assert "HEAD" in args and args[-1] == "staged.py"
            return SimpleNamespace(returncode=0, stdout="staged change")
        return SimpleNamespace(returncode=0, stdout="a" * 40)
    monkeypatch.setattr(prov, "_git", git)
    out = tmp_path / "result"
    info = prov.capture_sources(repo, files, out, "ronbun")
    assert set(info["dirty_code_files"]) == {"staged.py", "new.py"}
    assert set(info["tracked_file_sha256"]) == {"staged.py", "new.py"}
    assert "api_token" not in json.dumps(info)
    assert info["diff_bytes"] > 0
    prov.verify_sources(out, info, "ronbun")
    files[1].write_text("new content")
    with pytest.raises(ValueError, match="changed since start"):
        prov.verify_sources(out, info, "ronbun", live_repo=repo)


def _mirror_ronbun_repo(tmp_path):
    mirror = tmp_path / "ronbun_repo"
    real_root = Path(r.RONBUN_ROOT).resolve()
    for rel in r.RONBUN_TRACKED_RELPATHS:
        dst = mirror / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(real_root / rel, dst)
    return mirror


def test_03_finish_allows_saved_notebook_edit_but_blocks_code_drift(tmp_path, monkeypatch):
    mirror = _mirror_ronbun_repo(tmp_path)
    monkeypatch.setattr(r, "RONBUN_ROOT", mirror)
    handoff = fake_handoff(tmp_path / "hf")
    model = r.read_handoff(handoff)
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    for name in r.portable.FILES:
        (input_dir / name).write_bytes(name.encode())
    r.transfer.write_json(input_dir / "manifest.json", dict(
        status="completed", mode="migrate", files={n: r.sha(input_dir / n) for n in r.portable.FILES}))
    (input_dir / "COMPLETED").write_text(r.sha(input_dir / "manifest.json"))
    fixed_rows, matched_rows = _synthetic_fixed_matched()

    monkeypatch.setattr(r.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(r.torch.cuda, "get_device_name", lambda *a: "MockGPU")
    monkeypatch.setattr(r.shutil, "disk_usage", lambda p: SimpleNamespace(free=100 * 2**30))
    monkeypatch.setattr(r.transfer, "load_new_backbone", lambda m: None)
    monkeypatch.setattr(r.transfer, "infer", lambda net, px: np.ones((2, 1024), dtype=np.float32))
    monkeypatch.setattr(r.transfer, "fit_codecs", lambda x, settings, root, **kw: {
        p: (meta["family"], None if meta["family"] == "origin" else object(), meta)
        for p, meta in _codecs(root).items()
    })
    fake_test = pd.DataFrame({"is_mated": [True] * 60423 + [False] * 121736})
    monkeypatch.setattr(r, "scored", lambda pop, x, q, codec, kind: fake_test)
    monkeypatch.setattr(
        r, "evaluate_with_models",
        lambda cal, test, space, profile, origin_cal, *, include_details: (
            [row for row in fixed_rows if row["profile"] == profile],
            [row for row in matched_rows if row["profile"] == profile],
            [],
            [m for m in _models() if m["profile"] == profile],
        ),
    )

    nb03 = mirror / "notebooks/reproduction/03_survface_b3_fbcc.ipynb"
    orig_nb03_bytes = nb03.read_bytes()
    pop = pd.DataFrame({"role": ["pq_development", "test_unknown_probe"]})

    # 1) Editing & saving temp 03 notebook mid-run MUST succeed
    def prepare_with_nb_edit(ds, policy, pop_, folder, ledger, scratch, report):
        doc = json.loads(nb03.read_text(encoding="utf-8"))
        src = "".join(doc["cells"][1]["source"]).replace("RUN_FRESH = False", "RUN_FRESH = True")
        doc["cells"][1]["source"] = src.splitlines(keepends=True)
        nb03.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        pdir = scratch / "pixels/survface_resize_only"
        pdir.mkdir(parents=True, exist_ok=True)
        pixels, quality = pdir / "pixels.npy", pdir / "quality.npy"
        np.save(pixels, np.zeros((2, 112, 112, 3), dtype=np.uint8))
        np.save(quality, np.zeros(2, dtype=np.float32))
        (pdir / "receipt.json").write_text("{}", encoding="utf-8")
        return pixels, quality, {"mock": True}

    monkeypatch.setattr(r.transfer, "prepare_pixels", prepare_with_nb_edit)
    out_ok = tmp_path / "out_nb_edit_ok"
    args_ok = SimpleNamespace(facex=FACEX_ROOT, handoff=handoff, output=out_ok,
                              keep_raw_results=False, keep_scores=False, keep_pixel_cache=False)
    r.execute(args_ok, model, {"mode": "migrate"}, input_dir, pop, [])
    assert (out_ok / "COMPLETED.json").is_file()
    assert r.verify_result(out_ok, handoff, input_dir)["status"] == "passed"
    git_ronbun = r.read(out_ok / "summary/provenance.json")["git"]["ronbun"]
    assert "notebooks/reproduction/03_survface_b3_fbcc.ipynb" in git_ronbun["notebook_file_sha256"]
    assert "notebooks/reproduction/03_survface_b3_fbcc.ipynb" not in git_ronbun["execution_file_sha256"]
    with ZipFile(out_ok / "source_snapshot/ronbun.zip") as z:
        assert "RUN_FRESH = False" in z.read("notebooks/reproduction/03_survface_b3_fbcc.ipynb").decode("utf-8")

    # 2) Modifying an actual .py module mid-run MUST block before COMPLETED.json
    nb03.write_bytes(orig_nb03_bytes)
    py_target = mirror / "research/experiments/survface_b3_metrics.py"
    def prepare_with_py_edit(ds, policy, pop_, folder, ledger, scratch, report):
        py_target.write_bytes(py_target.read_bytes() + b"\n# mid-run drift\n")
        pdir = scratch / "pixels/survface_resize_only"
        pdir.mkdir(parents=True, exist_ok=True)
        pixels, quality = pdir / "pixels.npy", pdir / "quality.npy"
        np.save(pixels, np.zeros((2, 112, 112, 3), dtype=np.uint8))
        np.save(quality, np.zeros(2, dtype=np.float32))
        (pdir / "receipt.json").write_text("{}", encoding="utf-8")
        return pixels, quality, {"mock": True}

    monkeypatch.setattr(r.transfer, "prepare_pixels", prepare_with_py_edit)
    out_bad = tmp_path / "out_py_drift_blocked"
    args_bad = SimpleNamespace(facex=FACEX_ROOT, handoff=handoff, output=out_bad,
                               keep_raw_results=False, keep_scores=False, keep_pixel_cache=False)
    with pytest.raises(ValueError, match="changed since start: ronbun"):
        r.execute(args_bad, model, {"mode": "migrate"}, input_dir, pop, [])
    assert not (out_bad / "COMPLETED.json").exists()


def test_read_handoff_distinguishes_new_vs_historical_parent_provenance(tmp_path, monkeypatch):
    # 1) New Parent missing execution_sources["parent"] -> blocked
    hf_new = fake_handoff(tmp_path / "new_missing_src")
    data = r.read(hf_new)
    data.pop("execution_sources")
    hf_new.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="New Parent handoff requires"):
        r.read_handoff(hf_new)

    # 2) New Parent with provenance_sha256=None -> blocked
    hf_null_prov = fake_handoff(tmp_path / "new_null_prov")
    data2 = r.read(hf_null_prov)
    data2["execution_sources"]["parent"]["provenance_sha256"] = None
    hf_null_prov.write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(ValueError, match="parent_reproduction_provenance"):
        r.read_handoff(hf_null_prov)

    # 3) Mismatched parent_mode -> blocked
    hf_bad_mode = fake_handoff(tmp_path / "bad_mode")
    data3 = r.read(hf_bad_mode)
    data3["parent_mode"] = "historical"
    hf_bad_mode.write_text(json.dumps(data3), encoding="utf-8")
    with pytest.raises(ValueError, match="parent_mode"):
        r.read_handoff(hf_bad_mode)

    # 4) Explicit historical Parent without Parent source_snapshot/provenance -> passes
    hf_hist = fake_handoff(tmp_path / "hist_ok", historical=True)
    hist_psha = r.read(hf_hist)["parent_sha256"]
    monkeypatch.setattr(r, "PARENT", hist_psha)
    loaded = r.read_handoff(hf_hist)
    assert loaded["parent_sha256"] == hist_psha
    assert "parent" not in loaded["training_sources"]

    # 5) Historical Parent with corrupted sidecar -> blocked
    (tmp_path / "hist_ok/parent_run/source_snapshot").mkdir()
    (tmp_path / "hist_ok/parent_run/source_snapshot/parent.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="omitted"):
        r.read_handoff(hf_hist)
