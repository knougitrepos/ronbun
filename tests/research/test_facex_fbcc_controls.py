import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from research.calibration.conditional import fit_conditional_threshold, fit_global_threshold
from research.calibration.continuous import FBCC_METHODS, fit_continuous_threshold
from research.evaluation.lfw_verification import thresholds
from research.experiments.facex_comparison import auxiliary_diagnostic_tables, control_tables, notebook_control_table
from research.experiments.facex_workflow import _write_details_csv, read_results, write_analysis_summary
from research.runtime.hashing import canonical_sha256, sha256_file


@pytest.fixture
def calibration():
    scores = np.r_[np.linspace(-.75, .25, 40), [.75] * 7, np.linspace(.35, .70, 33), .8].astype(np.float32)
    return pd.DataFrame(dict(sample_id=[f"item{i}" for i in range(len(scores))],
        identity_id=[f"id{i}" for i in range(len(scores))], score=scores,
        fiqa_score=np.linspace(0, 1, len(scores)), is_mated=np.arange(len(scores)) == 80,
        role=["fit"] * 40 + ["safety"] * 40 + ["fit"]))


@pytest.mark.parametrize("target", [.01, .10, .20])
def test_constant_control_matches_the_same_fit_with_quality_one(calibration, target):
    common = dict(target_fpir=target, score_space="cosine", partition_labels=calibration.role)
    constant = fit_continuous_threshold(calibration.drop(columns="fiqa_score"), method="continuous_const", **common)
    identical_quality = fit_continuous_threshold(calibration.assign(fiqa_score=1.), **common)
    assert constant.features == () and len(constant.coefficients) == 1
    assert constant.coefficients[0] == identical_quality.coefficients[0]
    assert (constant.score_center, constant.score_scale, constant.safety_offset) == (
        identical_quality.score_center, identical_quality.score_scale, identical_quality.safety_offset)
    assert constant.safety_offset > 0
    np.testing.assert_array_equal(constant.predict(calibration), identical_quality.predict(calibration.assign(fiqa_score=1.)))
    tau = constant.settings["final_threshold"]
    edge = pd.DataFrame(dict(score=[np.nextafter(tau, -np.inf), tau, np.nextafter(tau, np.inf)], fiqa_score=1.))
    assert (edge.score.to_numpy() >= constant.predict(edge)).tolist() == [False, True, True]
    np.testing.assert_array_equal(edge.score.to_numpy() >= constant.predict(edge),
                                  edge.score.to_numpy() >= identical_quality.predict(edge))
    assert constant.settings["safety_decision_sha256"] == identical_quality.settings["safety_decision_sha256"]


def test_safety_receipts_match_applied_non_mated_decisions_in_sample_order(calibration):
    common = dict(target_fpir=.1, score_space="cosine", partition_labels=calibration.role)
    fits = [fit_global_threshold(calibration, **common),
            fit_conditional_threshold(calibration, bin_count=5, minimum_group_non_mated=1, **common),
            *(fit_continuous_threshold(calibration, method=m, **common) for m in FBCC_METHODS[1:])]
    safe = calibration.loc[calibration.role.eq("safety") & ~calibration.is_mated].sort_values("sample_id")
    for model in fits:
        flags = safe.score.to_numpy(dtype=np.float64) >= thresholds(model, safe)
        payload = model.as_dict()
        audit = payload.get("settings", payload.get("calibration_partition"))
        assert audit["safety_non_mated_count"] == 40
        assert audit["safety_false_accepts"] == flags.sum()
        assert audit["safety_realized_fpir"] == flags.mean()
        assert audit["safety_target_met"] == (flags.mean() <= .1)
        assert audit["safety_decision_sha256"] == hashlib.sha256(bytes(flags.astype(np.uint8))).hexdigest()
    assert {m.as_dict().get("settings", m.as_dict().get("calibration_partition"))["assignment_sha256"]
            for m in fits} == {fits[0].calibration_partition["assignment_sha256"]}


def test_detail_csv_round_trip_replays_decisions_at_float32_and_float64_boundaries(tmp_path):
    score = np.array([.9, -.17, .1], dtype=np.float32)
    genuine = score[::-1]
    pair = np.nextafter(score.astype(np.float64), -np.inf)
    cutoff = np.array([np.nextafter(float(score[0]), np.inf), float(score[1]), float(score[2])])
    frame = pd.DataFrame(dict(score=score, true_identity_score=genuine, pair_score=pair, applied_threshold=cutoff))
    path = tmp_path / "scores.csv"
    _write_details_csv(frame, path)
    loaded = pd.read_csv(path, float_precision="round_trip")
    for column in ("score", "true_identity_score", "pair_score", "applied_threshold"):
        np.testing.assert_array_equal(frame[column].to_numpy(dtype=np.float64), loaded[column].to_numpy())
    for column in ("score", "true_identity_score", "pair_score"):
        np.testing.assert_array_equal(frame[column].to_numpy(dtype=np.float64) >= cutoff,
                                      loaded[column] >= loaded.applied_threshold)
    assert (loaded.score >= loaded.applied_threshold).tolist() == [False, True, True]


def test_main_tables_use_counts_and_show_method_effects_and_fold_excess(tmp_path):
    rows = []
    for profile, n_global in (("origin_1024", 30), ("pca_256", 24)):
        for method, gain, fp in zip(FBCC_METHODS, (0, 2, 5), (4, 5, 6), strict=True):
            rows.append(dict(dataset="survface", model_alias="model", model_uid="uid", compression_profile=profile,
                score_space="cosine", method=method, target_fpir=.05, mated_count=100, non_mated_count=100,
                true_positive_count=n_global+gain, false_positive_count=fp, tpir=(n_global+gain)/100,
                realized_fpir=fp/100, target_met_on_test=fp <= 5))
    for dataset, group in (("lfw", "all"), ("rfw", "African")):
        for method, gain in zip(FBCC_METHODS, (0, 1, 2), strict=True):
            for fold, npos, nneg, true, false in ((1, 10, 10, 2, 2), (2, 30, 90, 12, 1)):
                rows.append(dict(dataset=dataset, group=group, model_alias="model", model_uid="uid",
                    compression_profile="origin_1024", method=method, target_fmr=.05, fold=fold,
                    genuine_pairs=npos, impostor_pairs=nneg, true_accepts=true+gain, false_accepts=false,
                    realized_fmr=false/nneg, target_met_on_test=false/nneg <= .05))
    metrics = pd.DataFrame(rows)
    tables = control_tables(dict(manifest={}, metrics=metrics))
    surv = tables["SurvFace · compression / calibration"].set_index("compression_profile").loc["pca_256"]
    assert surv.compression_change_pp == pytest.approx(-6)
    assert surv.estimator_change_pp == pytest.approx(2)
    assert surv.quality_change_pp == pytest.approx(3)
    assert surv.true_positive_count_const == 26 and surv.mated_count == 100
    assert surv.false_positive_count_continuous == 6 and not surv.all_three_target_met
    pairs = tables["Pair verification (LFW/RFW) · compression / calibration"]
    assert set(pairs.dataset) == {"lfw", "rfw"}
    assert pairs.tar_continuous_const.eq(16/40).all() and pairs.fmr_global_safe.eq(.03).all()
    assert pairs.folds_exceeding_target_global_safe.eq(1).all() and pairs.folds_total_global_safe.eq(2).all()
    assert pairs.max_fold_fmr_global_safe.eq(.2).all()
    np.testing.assert_allclose(pairs.quality_change_pp, 5.)
    surv_title = "SurvFace · compression / calibration"
    view = notebook_control_table(surv_title, tables[surv_title]).iloc[-1]
    assert view["continuous_const", "TPIR (성공)"] == "26.000% (26)"
    assert view["continuous_fiqa", "목표"] == "초과"
    pair_view = notebook_control_table("Pair verification (LFW/RFW) · compression / calibration", pairs)
    assert pair_view["global_safe", "초과 fold"].eq("1/2").all()
    assert pair_view["global_safe", "합산 FMR"].eq("3.000%").all()
    write_analysis_summary(tmp_path, metrics)
    overview = pd.read_csv(tmp_path / "overview.csv", float_precision="round_trip")
    folds = overview.loc[overview.dataset.isin(["lfw", "rfw"])]
    assert folds.target_exceeded_rows.eq(1).all() and not folds.all_evaluation_rows_target_met.any()
    assert folds.realized_rate_min.eq(1/90).all() and folds.realized_rate_max.eq(.2).all()


def _ledger(tmp_path, dataset, records):
    folder = tmp_path / dataset
    folder.mkdir()
    rows = pd.DataFrame(records, columns=["image_id", "role", "content"])
    rows[["image_id", "role"]].to_csv(folder / "population.csv", index=False)
    with (folder / "image_hashes.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows.itertuples(index=False):
            stream.write(json.dumps(dict(image_id=row.image_id, sha256=hashlib.sha256(row.content.encode()).hexdigest())) + "\n")
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(dict(status="completed", model_uid="model-uid", dataset=dataset,
        files={p.name: sha256_file(p) for p in folder.iterdir()})), encoding="utf-8")
    (folder / "COMPLETED").touch()
    return dict(path=str(folder), manifest_sha256=sha256_file(manifest))


def test_diagnostics_replay_inversions_exact_common_fps_and_role_duplicates(tmp_path):
    unknown = [f"u{i}" for i in range(40)]
    registered = ["r0", "r1", "r2"]
    surv_ledger = _ledger(tmp_path, "survface", [
        ("train", "pq_development", "u0"), ("gallery", "test_gallery", "extra"),
        *((name, "test_unknown_probe", name) for name in unknown),
        ("r0", "test_registered_probe", "u1"), ("r1", "test_registered_probe", "same role"),
        ("r2", "test_registered_probe", "same role"),
    ])
    tiny_ledger = _ledger(tmp_path, "tinyface", [
        ("t0", "test_registered_probe", "distractor"), ("t1", "test_registered_probe", "within"),
        ("t2", "test_registered_probe", "within"), ("d", "test_gallery_distractor", "distractor"),
    ])
    contract = {"inputs": {"inputs": {"arc/survface": surv_ledger, "arc/tinyface": tiny_ledger}}}
    uid = "facex-" + canonical_sha256(contract)[:24]
    root = tmp_path / uid
    for ds in ("survface", "tinyface"):
        (root / "details" / f"arc_{ds}").mkdir(parents=True)
    condition = dict(model_alias="arc", model_uid="model-uid", compression_profile="origin_1024", score_space="cosine")
    metrics = []
    for target in (.01, .05, .10, .20):
        for method in FBCC_METHODS:
            tau = np.full(43, .85)
            if method == "continuous_fiqa" and target == .05:
                tau[:40] = .95
                tau[40:] = .79
            elif method == "continuous_fiqa":
                tau[40:] = .55
            frame = pd.DataFrame(dict(sample_id=unknown + registered, is_mated=[False]*40+[True]*3,
                top_k_correct=[False]*40+[True, True, False], applied_threshold=tau,
                score=np.r_[.9, .8, .8, np.linspace(.7, .2, 37), .95, .95, .95],
                true_identity_score=np.r_[[np.nan]*40, .78, .6, np.nan]))
            frame["accepted"] = frame.score >= tau
            frame["genuine_accepted"] = frame.true_identity_score >= tau
            _write_details_csv(frame, root / f"details/arc_survface/origin_1024_{method}_{target}.csv")
            metrics.append(dict(**condition, dataset="survface", method=method, target_fpir=target,
                true_positive_count=int(frame.genuine_accepted.sum()), false_positive_count=int(frame.accepted.iloc[:40].sum()),
                mated_count=3, non_mated_count=40))
    for distractors in (False, True):
        tiny = pd.DataFrame(dict(sample_id=["t0", "t1", "t2"], true_identity_rank=[1., 5., np.nan]))
        _write_details_csv(tiny, root / f"details/arc_tinyface/origin_1024_distractors_{int(distractors)}_probes.csv")
        metrics.extend(dict(**condition, dataset="tinyface", distractors=distractors, rank=k,
                            success_count=int(tiny.true_identity_rank.le(k).sum()), probe_count=3) for k in (1, 5, 10, 20))
    pd.DataFrame(metrics).to_csv(root / "metrics.csv", index=False)
    for name in ("paired.csv", "overview.csv", "chatgpt_summary.json", "HOW_TO_READ.md"):
        (root / name).touch()
    files = {p.relative_to(root).as_posix(): sha256_file(p) for p in root.rglob("*") if p.is_file()}
    (root / "run_manifest.json").write_text(json.dumps(dict(run_uid=uid, status="completed", contract=contract,
        files=files, keep_raw_results=True, expected_jobs=2, completed_jobs=2)), encoding="utf-8")
    (root / "COMPLETED").touch()
    result = read_results(root)
    tables, notes = auxiliary_diagnostic_tables(result)
    assert len(tables) == 3 and not notes
    inversions, iso, sensitivity = tables.values()
    first = inversions.query("strict_target_fpir == .01 and method == 'continuous_fiqa'").iloc[0]
    assert first.relaxed_target_fpir == .05
    assert first.unknown_strict_only_count == 1 and first.registered_strict_only_correct_count == 2
    assert len(inversions) == 9
    match = iso.query("target_fpir == .05").iloc[0]
    assert match.requested_false_positive_budget == 2 and match.matched_false_positive_count == 1
    assert match.realized_fpir == 1/40 and match.tpir_global_safe == 0 and match.tpir_continuous_fiqa == 1/3
    assert match.diagnostic_only and not match.deployment_threshold
    fpir = sensitivity.query("metric == 'FPIR' and method == 'global_safe'")
    assert fpir.official_queries.eq(40).all() and fpir.excluded_queries.eq(2).all()
    assert fpir.official_successes.eq(1).all() and fpir.retained_successes.eq(0).all()
    tpir = sensitivity.query("metric == 'TPIR@20'")
    assert tpir.official_queries.eq(3).all() and tpir.excluded_queries.eq(1).all()
    rank = sensitivity.query("dataset == 'tinyface' and metric == 'Rank-1'")
    assert rank.official_successes.eq(1).all() and rank.retained_successes.eq(0).all() and rank.retained_queries.eq(2).all()
    compact = {**result, "manifest": {**result["manifest"], "keep_raw_results": False}}
    assert not auxiliary_diagnostic_tables(compact)[0] and auxiliary_diagnostic_tables(compact)[1]
    assert sha256_file(root / "metrics.csv") == files["metrics.csv"]
    (tmp_path / "tinyface" / "image_hashes.jsonl").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="Diagnostic input changed"):
        auxiliary_diagnostic_tables(result)
