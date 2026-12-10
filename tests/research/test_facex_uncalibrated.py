import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from research.experiments.facex_uncalibrated import (
    NO_DETAILS,
    PAIR_TITLE,
    SURVFACE_TITLE,
    notebook_uncalibrated_table,
    uncalibrated_baseline_tables,
)


METHODS = ("global_safe", "continuous_const", "continuous_fiqa")
TARGET = .5
ALIAS = "test_cosface"


def _save_json(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")


def _model(space, fit, final):
    return dict(method="global_safe", score_space=space, threshold_comparator=">=",
                global_fit_threshold=fit, global_safety_threshold=final, global_final_threshold=final)


def _manifest(root, metrics, *, keep_raw_results=True):
    manifest = dict(run_uid=root.name, status="completed", keep_raw_results=keep_raw_results,
                    contract={"config": {"fold_ids": [1, 2]}}, files={
                        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in root.rglob("*") if path.is_file() and path.name not in ("run_manifest.json", "COMPLETED")
                    })
    _save_json(root / "run_manifest.json", manifest)
    (root / "COMPLETED").write_text("completed\n", encoding="utf-8")
    return dict(report_dir=root, manifest=manifest, metrics=metrics)


@pytest.fixture
def saved_report(tmp_path):
    root = tmp_path / "reports" / "facex-test"
    rows = []
    details = root / "details" / f"{ALIAS}_survface"
    details.mkdir(parents=True)
    models = []
    for profile, space, top, genuine, fit, final in (
        ("origin_1024", "cosine", [.95, .97, .82, .65], .8, .8, .85),
        ("pca_256", "pca_cosine", [.90, .95, .87, .66], .76, .75, .75),
        ("pq_1024_m32_b8", "negative_squared_l2_adc", [-.2, -.1, -.3, -.7], -.35, -.4, -.4),
    ):
        models.append(dict(compression_profile=profile, target=TARGET, method="global_safe", model=_model(space, fit, final)))
        for method, threshold in zip(METHODS, (final, fit, fit), strict=True):
            accepted = np.array(top) >= threshold
            genuine_accepted = np.array([genuine, np.nan, np.nan, np.nan]) >= threshold
            pd.DataFrame(dict(sample_id=["r1", "r2", "u1", "u2"], is_mated=[True, True, False, False],
                              top_k_correct=[True, False, False, False], score=top,
                              true_identity_score=[genuine, np.nan, np.nan, np.nan], applied_threshold=threshold,
                              accepted=accepted, genuine_accepted=genuine_accepted)).to_csv(
                details / f"{profile}_{method}_{TARGET}.csv", index=False, float_format="%.17g")
            rows.append(dict(dataset="survface", model_alias=ALIAS, model_uid="test-model", compression_profile=profile,
                             score_space=space, method=method, target_fpir=TARGET,
                             true_positive_count=int(genuine_accepted[0]), false_positive_count=int(accepted[2:].sum()),
                             mated_count=2, non_mated_count=2))
    _save_json(root / f"{ALIAS}_survface_models.json", {"models": models})

    details = root / "details" / f"{ALIAS}_rfw"
    details.mkdir(parents=True)
    models = []
    for group, origin_fits in (("African", (.5, .8)), ("Asian", (.8, .8))):
        for fold, origin_fit in enumerate(origin_fits, 1):
            decisions = []
            for profile, space, fit, final in (("origin_1024", "cosine", origin_fit, origin_fit),
                                               ("pca_256", "pca_cosine", .65, .70)):
                models.append(dict(compression_profile=profile, score_space=space, target_fmr=TARGET, method="global_safe",
                                   group=group, fold=fold, model_json=json.dumps(_model(space, fit, final))))
                for method, threshold in zip(METHODS, (final, final, .76), strict=True):
                    key = dict(compression_profile=profile, score_space=space, method=method,
                               target_fmr=TARGET, group=group, fold=fold)
                    true_accepts, false_accepts = int(.75 >= threshold), int(.65 >= threshold)
                    rows.append(dict(**key, dataset="rfw", model_alias=ALIAS, model_uid="test-model",
                                     true_accepts=true_accepts, false_accepts=false_accepts, genuine_pairs=1, impostor_pairs=1))
                    for sample, same, score in (("a", True, .75), ("b", False, .65)):
                        decisions.append(dict(**key, pair_id=f"{group}-{fold}-{sample}", is_genuine=same, pair_score=score,
                                              applied_threshold=threshold, accepted=score >= threshold))
            pd.DataFrame(decisions).to_csv(details / f"{group}_fold_{fold:02d}_decisions.csv",
                                          index=False, float_format="%.17g")
    _save_json(root / f"{ALIAS}_rfw_models.json", {"models": models})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(root / "metrics.csv", index=False, float_format="%.17g")
    return _manifest(root, metrics)


def test_survface_uses_top20_and_genuine_score_and_marks_pq_diagnostics(saved_report):
    tables, notes = uncalibrated_baseline_tables(saved_report)
    rows = tables[SURVFACE_TITLE].set_index("compression_profile")
    origin, pca, pq = (rows.loc[name] for name in ("origin_1024", "pca_256", "pq_1024_m32_b8"))
    assert origin.true_accept_count_frozen_origin == origin.true_accept_count_fit_only == 1
    assert origin.false_accept_count_frozen_origin == origin.false_accept_count_fit_only == 1
    assert origin.tpir_fit_only == .5 and origin.fpir_fit_only == .5
    assert origin.true_accept_count_global_safe == 0
    assert origin.stage1_minus_stage0B_pp == -50 and bool(origin.target_met_fit_only)
    assert pca.tpir_frozen_origin == 0 and pca.tpir_fit_only == pca.tpir_global_safe == .5
    assert pq.frozen_applicability == "not_applicable" and bool(pq.pq_diagnostic_only)
    assert pd.isna(pq.tpir_frozen_origin) and pd.isna(pq.target_met_frozen_origin)
    assert pq.true_accept_count_pq_direct_diagnostic == pq.false_accept_count_pq_direct_diagnostic == 0
    assert pq.true_accept_count_pq_unit_sphere_diagnostic == pq.false_accept_count_pq_unit_sphere_diagnostic == 1
    view = notebook_uncalibrated_table(tables[SURVFACE_TITLE])
    assert view["0-B safety 미적용 단일 재보정 (fit_only)", "TPIR@20"].iloc[0] == "50.000% (1)"
    assert any("33조건" in note for note in notes)


def test_pair_frozen_and_fit_thresholds_are_bound_per_group_and_fold(saved_report):
    tables, _ = uncalibrated_baseline_tables(saved_report)
    rows = tables[PAIR_TITLE].set_index(["group", "compression_profile"])
    african = rows.loc[("African", "pca_256")]
    asian = rows.loc[("Asian", "pca_256")]
    assert african.tar_frozen_origin == african.fmr_frozen_origin == .5
    assert asian.tar_frozen_origin == asian.fmr_frozen_origin == 0
    assert african.positive_count == african.negative_count == 2 and african.folds_total == 2
    assert bool(african.target_met_frozen_origin) and african.folds_exceeding_target_frozen_origin == 1
    assert african.max_fold_fmr_frozen_origin == 1
    assert african.folds_exceeding_target_fit_only == 2 and african.max_fold_fmr_fit_only == 1
    assert african.tar_global_safe == 1 and african.fmr_global_safe == 0
    assert african.fiqa_minus_const_pp == -100


@pytest.mark.parametrize("failure", ["decision", "counts", "schema"])
def test_replay_refuses_inconsistent_saved_results(saved_report, failure):
    root = saved_report["report_dir"]
    metrics = saved_report["metrics"].copy()
    if failure == "counts":
        changed = metrics.dataset.eq("survface") & metrics.method.eq("continuous_fiqa")
        metrics.loc[changed, "false_positive_count"] = 0
        metrics.to_csv(root / "metrics.csv", index=False, float_format="%.17g")
        error = "replay counts disagree"
    else:
        path = root / "details" / f"{ALIAS}_survface" / f"origin_1024_continuous_const_{TARGET}.csv"
        data = pd.read_csv(path, float_precision="round_trip")
        if failure == "decision":
            data.loc[0, "genuine_accepted"] = False
            error = "decisions differ"
        else:
            data = data.drop(columns="top_k_correct")
            error = "top_k_correct"
        data.to_csv(path, index=False, float_format="%.17g")
    with pytest.raises(ValueError, match=error):
        uncalibrated_baseline_tables(_manifest(root, metrics))


def test_no_details_returns_note_and_does_not_publish(saved_report):
    saved_report["manifest"]["keep_raw_results"] = False
    tables, notes = uncalibrated_baseline_tables(saved_report, publish=True)
    assert not tables and notes == [NO_DETAILS]
    assert not (saved_report["report_dir"].parents[1] / "derived").exists()


def test_publication_is_verified_and_immutable(saved_report):
    source = saved_report["report_dir"]
    parents = source.parents[1]
    destination = parents / "derived/uncalibrated_baseline" / source.name
    original = (source / "run_manifest.json").read_bytes()
    uncalibrated_baseline_tables(saved_report, publish=True, keep_raw_results=True)
    assert {p.name for p in destination.iterdir()} == {"manifest.json", "COMPLETED", "HOW_TO_READ.md", "uncalibrated_baseline.csv"}
    manifest = json.loads((destination / "manifest.json").read_bytes())
    assert manifest["source_run_manifest_sha256"] == hashlib.sha256(original).hexdigest()
    assert manifest["keep_raw_results"] is True and manifest["raw_results_written"] is False
    assert len(manifest["read_input_files"]) == 16
    _, notes = uncalibrated_baseline_tables(saved_report, publish=True, keep_raw_results=True)
    assert any("재사용" in note for note in notes)
    file = destination / "uncalibrated_baseline.csv"
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="file hash differs"):
        uncalibrated_baseline_tables(saved_report, publish=True, keep_raw_results=True)
    assert file.read_bytes().endswith(b"\n\n")
    assert (source / "run_manifest.json").read_bytes() == original
