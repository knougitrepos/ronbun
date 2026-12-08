"""Regressions for the paper-readiness scope, reporting and role audit."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from research.embeddings import manifests
from research.experiments import facex_calibration_study as study
from research.experiments import facex_comparison as comparison
from research.experiments import facex_inputs as inputs
from research.experiments import facex_inventory as inventory
from research.experiments import facex_workflow as flow
from research.runtime.hashing import canonical_sha256, sha256_file
from test_facex_workflow import surv_fixture


def protocol_fixture(root, *, exposure):
    roles = [
        ("dev", "1", "pq_development", 1, b"duplicate"),
        ("cg", "2", "calibration_gallery", 1, b"gallery"),
        ("fit", "3", "calibration_fit", int(exposure == "row"), b"fit"),
        ("safety", "4", "calibration_safety", 0, b"safety"),
        ("g", "5", "test_gallery", 0, b"test-gallery"),
        ("known", "5", "test_registered_probe", 0, b"duplicate"),
        ("unknown", "6", "test_unknown_probe", 0, b"duplicate"),
        ("unknown2", "6", "test_unknown_probe", 0, b"duplicate"),
    ]
    rows = []
    for image, identity, role, fr_train, payload in roles:
        (root / image).write_bytes(payload)
        split = "test" if role.startswith("test_") else "train"
        rows.append(dict(image_id=image, source_identity_id=identity, identity_id=f"survface:{split}:{identity}",
                         image_path=image, role=role, fr_train=fr_train))
    pd.DataFrame(rows).to_csv(root / "roles.csv", index=False)
    (root / "train.txt").write_text("\n".join(r["image_path"] for r in rows if r["fr_train"]), encoding="utf-8")
    protocol = dict(schema="facex-ronbun-roles-v1", name="survface", raw_root=str(root),
                    roles_path=str(root / "roles.csv"), roles_sha256=sha256_file(root / "roles.csv"),
                    train_list=str(root / "train.txt"), train_sha256=sha256_file(root / "train.txt"),
                    num_classes=sum(r["fr_train"] for r in rows), images=sum(r["fr_train"] for r in rows),
                    role_counts=pd.Series([r["role"] for r in rows]).value_counts().to_dict(),
                    training_identity_sha256="training-identities")
    if exposure == "flag":
        protocol["calibration_unseen_in_fr"] = False
    elif exposure == "row":
        # A reassuring flag cannot override the underlying role rows.
        protocol["calibration_unseen_in_fr"] = True
    flow.write_json(root / "protocol.json", protocol)
    flow.write_json(root / "handoff.json", dict(schema="facex-ronbun-handoff-v1", protocols={
        "survface": dict(path="protocol.json", sha256=sha256_file(root / "protocol.json"))}))
    return protocol


def config_fixture(tmp_path, monkeypatch, *, exposure, schema):
    protocol = protocol_fixture(tmp_path, exposure=exposure)
    checkpoint = tmp_path / "model.pt"
    metadata = dict(schema=schema, dataset="survface", protocol_record=protocol,
                    preprocessing={"alignment_policy": dict(method="resize_only", interpolation="bicubic",
                        input_size=[112, 112], color="BGR", geometry="full_crop_stretch", face_detection="none")})
    scope = {}
    if schema == "facex-clean-export-v1":
        protocol_scope = "paper_table1" if exposure else "calibration_study"
        metadata.update(protocol_scope=protocol_scope, origin_only=bool(exposure))
        scope.update(protocol_scope=protocol_scope)
    flow.write_json(tmp_path / "model_meta.json", metadata)
    spec = SimpleNamespace(model_uid="magface-fixture", embedding_dim=1024,
                           module_factory="research.embeddings.pytorch.facex_zoo:loader",
                           checkpoint=SimpleNamespace(path=checkpoint))
    monkeypatch.setattr(manifests, "read_model_spec", lambda _: spec)
    return dict(project_root=str(tmp_path), output_root=str(tmp_path / "output"),
                embedding_dim=1024, target_rates=[.2, .1, .05, .01], datasets=["survface"],
                handoff=str(tmp_path / "handoff.json"), quality=dict(source="raw_norm"),
                models={"magface": dict(spec=str(checkpoint), training_dataset="survface",
                    evaluation_datasets=["survface"])},
                compression={"survface": [{"family": "origin"}]}, model_scope=scope)


@pytest.mark.parametrize("schema", [None, "facex-clean-export-v1"])
@pytest.mark.parametrize("exposure", ["flag", "row"])
def test_bound_calibration_exposure_blocks_pca_pq_and_explicit_calibration(tmp_path, monkeypatch, exposure, schema):
    config = config_fixture(tmp_path, monkeypatch, exposure=exposure, schema=schema)
    yaml_path = tmp_path / "experiment.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    assert flow.inspect_workflow(yaml_path).iloc[0].status == "ready_for_inputs"
    for profile in ("pca", "pq"):
        config["compression"]["survface"].append({"family": profile})
        yaml_path.write_text(yaml.safe_dump(config))
        for entry in (flow.inspect_workflow, flow.prepare_inputs, flow.run_workflow):
            with pytest.raises(ValueError, match="FR-seen.*uncompressed Origin"):
                entry(yaml_path)
        config["compression"]["survface"].pop()
    config["model_scope"]["evaluation_phase"] = "compression_and_calibration"
    yaml_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="FR-seen.*Origin test ROC"):
        flow.run_workflow(yaml_path)
    assert not (tmp_path / "output").exists()


def test_inventory_checks_role_exposure_before_writing_registry(tmp_path, monkeypatch):
    config = config_fixture(tmp_path, monkeypatch, exposure="row", schema=None)
    config["compression"]["survface"].append({"family": "pq", "m": 32, "nbits": 8})
    yaml_path = tmp_path / "experiment.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    source = tmp_path / "inventory.json"
    source.write_text("{}")
    row = dict(run_id="magface", export=str(tmp_path / "model.pt"),
               training_dataset="survface", evaluation_datasets=["survface"])
    monkeypatch.setattr(inventory, "register_facex_export", lambda *a: pytest.fail("Exposure reached registry"))
    with pytest.raises(ValueError, match="FR-seen.*uncompressed Origin"):
        inventory._publish_config(source, [row], ["survface"], False, {"purpose": "local_protocol_baseline"},
                                  yaml_path, tmp_path / "registry", tmp_path / "published.yaml", False)
    assert not (tmp_path / "published.yaml").exists()


@pytest.mark.parametrize("exposure", ["flag", "row", None])
def test_actual_survface_evaluator_keeps_independent_calibration_and_uses_origin_only(exposure):
    population, vectors, quality = surv_fixture()
    population["fr_train"] = 0
    if exposure == "row":
        population.loc[population.loc[population.role.eq("calibration_fit")].index[0], "fr_train"] = 1
    record = {"calibration_unseen_in_fr": False} if exposure == "flag" else {}
    codecs = {"origin_32": ("origin", None, {})}
    config = {"target_rates": [.2, .1, .05, .01], "bootstrap_resamples": 100}
    metrics, paired, fitted = flow.evaluate_survface(population, vectors, None if exposure else quality,
                                                     codecs, config, protocol=record)
    if exposure:
        assert metrics.method.tolist() == ["origin_test_roc"] * 4
        assert paired.empty and fitted["models"] == []
        with pytest.raises(ValueError, match="uncompressed Origin"):
            flow.evaluate_survface(population, vectors, None, {**codecs, "pq": ("pq", None, {})},
                                   config, protocol=record)
    else:
        assert set(metrics.method) == {"global_safe", "continuous_const", "continuous_fiqa"}
        assert len(paired) == 12 and len(fitted["models"]) == 12


def published_fixture(tmp_path, config=None, stage="baseline", *, jobs=1, completed=1, metrics="tpir\n0.5\n"):
    contract = dict(config=config or {"study": {"stage": "baseline"}}, datasets=["survface"])
    prefix = "facex-fit-safety-" if stage == "calibration_size" else "facex-"
    uid = prefix + canonical_sha256(contract)[:24]
    root = tmp_path / uid
    root.mkdir()
    for file, body in {"metrics.csv": metrics, "paired.csv": "", "overview.csv": "condition\n1\n",
                       "chatgpt_summary.json": "{}", "HOW_TO_READ.md": "# Guide\n"}.items():
        (root / file).write_text(body, encoding="utf-8")
    manifest = dict(status="completed", run_uid=uid, contract=contract, study_stage=stage,
                    expected_jobs=jobs, completed_jobs=completed,
                    files={p.name: sha256_file(p) for p in root.iterdir()})
    flow.write_json(root / "run_manifest.json", manifest)
    (root / "COMPLETED").write_text("completed\n", encoding="ascii")
    return root


@pytest.mark.parametrize("exposure", ["flag", "row"])
def test_calibration_size_rejects_bound_exposure_before_creating_run(tmp_path, monkeypatch, exposure):
    config = config_fixture(tmp_path, monkeypatch, exposure=exposure, schema=None)
    config["study"] = dict(stage="baseline")
    yaml_path = tmp_path / "experiment.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    baseline = published_fixture(tmp_path, flow._config(yaml_path))
    with pytest.raises(ValueError, match="FR-seen.*calibration_size"):
        flow.run_workflow(yaml_path, study_stage="calibration_size", baseline_report=baseline)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("exposure", ["flag", "row"])
def test_calibration_size_low_level_diagnostic_rejects_seen_roles(exposure):
    population, vectors, quality = surv_fixture()
    population["fr_train"] = population.role.eq("calibration_safety").astype(int) if exposure == "row" else 0
    protocol = {"calibration_unseen_in_fr": False} if exposure == "flag" else {}
    with pytest.raises(ValueError, match="FR-seen.*calibration_size"):
        study.diagnostics(population, vectors, quality, {}, "survface", {}, protocol=protocol)


def test_legacy_exposed_origin_runs_through_input_and_reporting_without_quality(tmp_path, monkeypatch):
    config = config_fixture(tmp_path, monkeypatch, exposure="flag", schema=None)
    config["quality"] = {"source": "cr_fiqa", "checkpoint": str(tmp_path / "missing-quality.pt")}
    yaml_path = tmp_path / "experiment.yaml"
    yaml_path.write_text(yaml.safe_dump(config))

    def make_input(_project, population, spec, _dataset, _root, _quality, *, batch_size, quality_required):
        assert not quality_required
        source = tmp_path / "inputs"
        source.mkdir()
        vectors = np.zeros((len(population), 1024), dtype=np.float32)
        vectors[:, 0] = 1
        population.to_csv(source / "population.csv", index=False)
        np.save(source / "embeddings.npy", vectors)
        np.save(source / "raw_norm.npy", np.ones(len(population), dtype=np.float32))
        flow.write_json(source / "manifest.json", dict(
            status="completed", model_uid=spec.model_uid, population_hash=inputs.population_hash(population),
            quality={"source": "not_required"}, files={p.name: sha256_file(p) for p in source.iterdir()}))
        (source / "COMPLETED").write_text("completed")
        return source

    monkeypatch.setattr(flow, "materialize_inputs", make_input)
    flow.prepare_inputs(yaml_path)
    report = flow.run_workflow(yaml_path, keep_raw_results=False)
    result = flow.read_results(report["report_dir"])
    assert result["metrics"].method.tolist() == ["origin_test_roc"] * 4
    assert result["paired"].empty
    assert len(comparison.survface_origin_roc_table(result)) == 4


@pytest.mark.parametrize("stage", ["baseline", "calibration_size"])
@pytest.mark.parametrize("broken, error", [
    ("jobs", "expected_jobs"),
    ("no_jobs", "expected_jobs"),
    ("unlisted_metrics", "required files"),
    ("unlisted_guide", "required files"),
    ("absent_summary", "Published result changed"),
    ("changed_metrics", "Published result changed"),
    ("empty_metrics", "no metric rows"),
])
def test_reader_requires_completed_jobs_and_hash_bound_nonempty_results(tmp_path, stage, broken, error):
    root = published_fixture(tmp_path, stage=stage, jobs=36 if broken == "jobs" else 0 if broken == "no_jobs" else 1,
                             completed=0 if broken in ("jobs", "no_jobs") else 1,
                             metrics="tpir\n" if broken == "empty_metrics" else "tpir\n0.5\n")
    marker = root / "run_manifest.json"
    manifest = json.loads(marker.read_bytes())
    if broken.startswith("unlisted"):
        manifest["files"].pop("metrics.csv" if broken == "unlisted_metrics" else "HOW_TO_READ.md")
        flow.write_json(marker, manifest)
    if broken == "absent_summary":
        (root / "chatgpt_summary.json").unlink()
    if broken == "changed_metrics":
        (root / "metrics.csv").write_text("tpir\n0.9\n")
    with pytest.raises(ValueError, match=error):
        flow.read_results(root)


def test_calibration_size_reader_requires_manifested_summary_parts(tmp_path):
    root = published_fixture(tmp_path, stage="calibration_size")
    with pytest.raises(ValueError, match="required summary_parts"):
        flow.read_results(root)


def roc_metrics(heads, *, legacy):
    return pd.DataFrame([dict(dataset="survface", model_alias=head, model_uid=head, score_space="cosine",
        compression_profile="origin_1024", method=method, target_fpir=target,
        mated_count=100, non_mated_count=200, unknown_cosine_ge_095_count=3,
        tpir=.8 if legacy else .2, realized_fpir=.9 if legacy else target, target_met_on_test=False,
        **(dict(origin_test_roc_tpir_at_20=.2, origin_test_roc_fpir=target) if legacy else {}))
        for head in heads for target in (.2, .1, .05, .01)
        for method in (("global_safe", "continuous_fiqa") if legacy else ("origin_test_roc",))])


@pytest.mark.parametrize("heads", [["magface"], ["arcface", "cosface", "adaface", "magface"]])
@pytest.mark.parametrize("legacy", [False, True])
def test_tables_show_all_roc_operating_points_and_hide_legacy_exposed_fits(heads, legacy):
    cfg = {"handoff": "F:/data/protocols/paper_baseline_v1/handoff.json"} if legacy else {}
    result = dict(manifest={"contract": {"config": cfg}}, metrics=roc_metrics(heads, legacy=legacy))
    tables = comparison.control_tables(result)
    assert len(tables["SurvFace · Origin test ROC"]) == len(heads) * 4
    assert len(tables["UCFace Table I · Origin reference comparison"]) == len(heads) * 4
    assert tables["UCFace Table I · Origin reference comparison"].local_origin_pct.eq(20).all()
    assert "SurvFace · compression / calibration" not in tables
    assert len(comparison.survface_origin_roc_table(result)) == len(heads) * 4
    roc = comparison.survface_origin_roc_table(result, expected_model_uid="magface")
    assert roc.target_fpir.tolist() == [.2, .1, .05, .01]
    assert roc.origin_test_roc_tpir_at_20.eq(.2).all()


def test_dedicated_roc_wins_when_old_and_new_rows_coexist():
    legacy = roc_metrics(["magface", "cosface"], legacy=True)
    legacy.loc[legacy.model_uid.eq("magface"), "origin_test_roc_tpir_at_20"] = .3
    dedicated = roc_metrics(["magface"], legacy=False)
    mixed = pd.concat([legacy, dedicated])
    result = dict(manifest={}, metrics=mixed)
    roc = comparison.survface_origin_roc_table(result, expected_model_uid="magface")
    assert roc.origin_test_roc_tpir_at_20.eq(.2).all()
    assert len(comparison.control_tables(result)["SurvFace · Origin test ROC"]) == 8


def test_01_audits_cross_role_and_fr_overlap_without_rewriting_inputs(tmp_path, monkeypatch):
    config = config_fixture(tmp_path, monkeypatch, exposure=None, schema=None)
    yaml_path = tmp_path / "experiment.yaml"
    yaml_path.write_text(yaml.safe_dump(config))
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert "role_image_hash_audit" not in flow.inspect_workflow(yaml_path)
    row = flow.inspect_workflow(yaml_path, audit_image_hashes=True).iloc[0]
    audit = row.role_image_hash_audit
    assert (audit["images"], audit["duplicate_hashes"], audit["cross_role_hashes"]) == (8, 1, 1)
    boundaries = {(r["kind"], r["left"], r["right"]): (r["shared_sha256"], r["left_images"], r["right_images"])
                  for r in audit["boundaries"]}
    assert boundaries[("role", "test_registered_probe", "test_unknown_probe")] == (1, 1, 2)
    assert boundaries[("fr_train", "fr_train", "test_unknown_probe")] == (1, 1, 2)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


@pytest.mark.parametrize("uid", ["facex-ca0238b1a4614dfb21012afd", "facex-d4e520807eb04e6b5a376bfb"])
def test_real_completed_reports_remain_readable_read_only(uid):
    report = Path("F:/ronbun_results/facex_workflow/reports") / uid
    if not (report / "run_manifest.json").is_file():
        pytest.skip("Pinned historical report is not mounted")
    before = sha256_file(report / "run_manifest.json")
    result = flow.read_results(report)
    assert result["manifest"]["expected_jobs"] == result["manifest"]["completed_jobs"]
    assert not result["metrics"].empty
    if uid == "facex-d4e520807eb04e6b5a376bfb":
        tables = comparison.control_tables(result)
        assert len(tables["SurvFace · Origin test ROC"]) == 4
        assert "SurvFace · compression / calibration" not in tables
    else:
        tables = comparison.control_tables(result)
        surv = tables["SurvFace · compression / calibration"]
        assert not surv.empty and "tpir_const" not in surv and "tpir_continuous" in surv
        assert not result["paired"].loc[result["paired"].dataset.eq("survface"), "continuous_minus_global_tpir"].empty
        pair = tables["Pair verification (LFW/RFW) · compression / calibration"]
        assert set(pair.dataset) == {"lfw", "rfw"} and pair.folds_total_global_safe.eq(10).all()
    assert sha256_file(report / "run_manifest.json") == before
