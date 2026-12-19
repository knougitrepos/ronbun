"""CPU-only, post-freeze audit of archived per-query values. No image or search API."""
from __future__ import annotations

import csv
import itertools

import numpy as np
import pandas as pd

from research.calibration.continuous import ContinuousThresholdModel
from research.experiments import survface_b3_reconstruct as rec
from research.experiments.survface_b3_reconstruct import require, read, save
from research.runtime.hashing import sha256_file as sha

CELLS = set(itertools.product(rec.PROFILES, rec.TARGETS, rec.METHODS))
SAFETY_N, MATED_N, UNKNOWN_N = 10929, 60423, 121736
CHUNK = SAFETY_N + MATED_N + UNKNOWN_N


def load_models(out):
    """Validate lineage and the entire grid before reading any archived test thresholds."""
    require(not (out / "FAILED.json").exists(), "failed run")
    require(rec.validate_seal(out, "FROZEN.json")["models"] == len(CELLS), "incomplete freeze")
    require(rec.validate_seal(out, "SCORED.json")["safety_passed"], "missing safety pass")
    body = read(out / "threshold_models.json")
    require(body["status"] == "reconstructed" and body["calibration_arm"] == rec.ARM
            and body["historical_plan_sha256"] == rec.PLAN_SHA and body["backbone_sha256"] == rec.WEIGHT_SHA
            and body["pq64_sha256"] == rec.CODEC_SHA and body["quality_sha256"] == rec.data.QUALITY
            and body["split_sha256"] == rec.data.ROLES, "model lineage mismatch")
    models = {}
    for entry in body["threshold_models"]:
        key = (entry["profile"], entry["target_fpir"], entry["method"])
        require(key in CELLS and key not in models, f"invalid model grid {key}")
        state = entry["model"].copy()
        for name in ("features", "centers", "scales", "quality_bounds", "quality_knots", "coefficients"):
            state[name] = tuple(state[name])
        model = ContinuousThresholdModel(**state)
        fiqa = key[2] == "continuous_fiqa"
        require(model.model_uid == entry["model_uid"] and model.score_space == rec.PROFILES[key[0]]
                and (model.target_fpir, model.method) == key[1:]
                and model.features == (("fiqa_score",) if fiqa else ())
                and len(model.coefficients) == (4 if fiqa else 1)
                and len(model.quality_knots) == (2 if fiqa else 0)
                and model.settings["fit_non_mated_count"] == 33754
                and model.settings["safety_non_mated_count"] == SAFETY_N
                and model.settings["safety_target_met"] and model.settings["optimizer_success"]
                and not model.settings["threshold_fit_on_test"], "invalid frozen model")
        models[key] = model
    require(set(models) == CELLS, "missing frozen model")
    return models


def compare_block(frame, predicted, expected):
    # Never use archived thresholds for prediction. Compare binary64 representations, including ties.
    tau = np.asarray(predicted, dtype=np.float64)
    ref = frame.threshold.to_numpy(np.float64)
    safe = frame.role.eq(rec.SAFE).to_numpy()
    mat = frame.role.eq("test_registered_probe").to_numpy()
    unknown = frame.role.eq("test_unknown_probe").to_numpy()
    require((safe | mat | unknown).all() and np.array_equal(frame.is_mated.to_numpy(), mat),
            "wrong probe labels")
    rank = frame.top_k_correct.to_numpy(bool)
    score = frame.score.to_numpy(np.float64)
    genuine = frame.true_identity_score.to_numpy(np.float64)
    require(np.isfinite(score).all() and not (rank & ~mat).any()
            and np.isfinite(genuine[rank]).all(), "corrupt scores")
    accepted = score >= tau
    success = mat & rank & (genuine >= tau)
    fp, tp = int((accepted & unknown).sum()), int(success.sum())
    row = dict(
        safety_n=int(safe.sum()), registered=int(mat.sum()), unknown=int(unknown.sum()),
        safety_threshold_diffs=rec.float_differences(tau[safe], ref[safe]),
        test_threshold_diffs=rec.float_differences(tau[~safe], ref[~safe]),
        max_abs_diff=float(np.abs(tau - ref).max()),
        safety_accept_diffs=int(np.count_nonzero((accepted != frame.accepted_top_score.to_numpy()) & safe)),
        test_accept_diffs=int(np.count_nonzero((accepted != frame.accepted_top_score.to_numpy()) & ~safe)),
        tp_decision_diffs=int(np.count_nonzero(success != frame.identification_success.to_numpy())),
        safety_fp=int((accepted & safe).sum()), fp=fp, fp_ref=int(expected["fp"]),
        tp=tp, tp_ref=int(expected["tp"]), realized_fpir=fp / int(unknown.sum()),
        tpir20=tp / int(mat.sum()))
    row["exact"] = bool(not any(v for k, v in row.items() if k.endswith("_diffs"))
                        and fp == row["fp_ref"] and tp == row["tp_ref"])
    return row


def replay(out):
    models = load_models(out)
    rec.data.check(rec.HISTORY, rec.SCORE_SHA)
    rec.data.check(rec.OLD / "fixed.csv", rec.FIXED_SHA)
    with (rec.OLD / "fixed.csv").open(encoding="utf-8-sig", newline="") as handle:
        fixed = {(r["profile"], float(r["target"]), r["stage"]): r
                 for r in csv.DictReader(handle) if r["stage"] in rec.METHODS}
    require(set(fixed) == CELLS, "wrong historical fixed table")
    order = None
    rows = []
    seen = set()
    cols = ["sample_id", "role", "score", "is_mated", "top_k_correct", "true_identity_score",
            "fiqa_score", "profile", "score_space", "target", "calibration_arm", "stage",
            "threshold", "accepted_top_score", "identification_success"]
    types = {field: "float64" for field in ["score", "true_identity_score", "fiqa_score", "target", "threshold"]}
    with pd.read_csv(rec.HISTORY, engine="c", chunksize=CHUNK, usecols=cols,
                     dtype=types, float_precision="round_trip") as batches:
        for block in batches:
            require(len(block) == CHUNK and all(block[k].nunique() == 1 for k in
                    ["profile", "target", "stage", "score_space", "calibration_arm"]), "wrong block size/order")
            key = (block.profile.iat[0], float(block.target.iat[0]), block.stage.iat[0])
            if key[2] == "global_safe":
                continue
            require(key in models and key not in seen and block.calibration_arm.iat[0] == rec.ARM
                    and block.score_space.iat[0] == rec.PROFILES[key[0]], "unrecognized comparison row")
            seen.add(key)
            ids = block.sample_id.to_numpy()
            if order is None:
                require(block.sample_id.is_unique and block.sample_id.notna().all(), "invalid saved keys")
                order = ids.copy()
            require(np.array_equal(order, ids) and block.role.iloc[:SAFETY_N].eq(rec.SAFE).all(),
                    "query order changed")
            # Keep the original single 193088-row prediction, including the safety prefix.
            prediction = models[key].predict(block[["fiqa_score"]])
            row = compare_block(block, prediction, fixed[key])
            require((row["safety_n"], row["registered"], row["unknown"]) == (SAFETY_N, MATED_N, UNKNOWN_N),
                    "historical coverage failed")
            row.update(profile=key[0], target_fpir=key[1], method=key[2],
                       model_uid=models[key].model_uid, met_on_test=row["realized_fpir"] <= key[1])
            row["exact"] &= row["safety_fp"] == models[key].settings["safety_false_accepts"]
            rows.append(row)
            rec.log(f"{key} exact={row['exact']} FP={row['fp']} TP={row['tp']}")
    require(seen == CELLS, "incomplete comparison")
    return rows


def compare(out):
    rows = replay(out)
    result = out / "summary"
    result.mkdir()
    table = result / "protocol_b_replay.csv"
    with table.open("x", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    require(all(r["exact"] for r in rows), "numeric mismatch; do not adjust coefficients or tolerances")
    # Only after exact comparison can a run be marked complete.
    plan = read(out / "plan.json")
    receipt = read(out / "SCORED.json")
    summary = dict(classification="reconstructed_exact_on_archived_queries",
                   scope="B only. Conditional on archived scores, gallery and query cohort.",
                   original_function_identity_proven=False, formal_fpir_guarantee=False,
                   historical_run=rec.OLD.name, historical_plan_sha256=rec.PLAN_SHA,
                   historical_scores_sha256=rec.SCORE_SHA, fixed_csv_sha256=rec.FIXED_SHA,
                   models_sha256=sha(out / "threshold_models.json"), calibration_settings=plan["settings"],
                   inference=receipt["counts"], gate=read(out / "safety_gate.json"),
                   comparisons=len(rows), exact=sum(x["exact"] for x in rows),
                   targets_met=sum(x["met_on_test"] for x in rows),
                   test_decisions_compared=(MATED_N + UNKNOWN_N) * len(rows),
                   safety_decisions_compared=SAFETY_N * len(rows),
                   note="No independent evaluation. Repeated rows are not independent observations.",
                   reading_order=["HOW_TO_READ.md", "summary/summary.json", "summary/protocol_b_replay.csv"])
    save(result / "summary.json", summary)
    names = ["HOW_TO_READ.md", "summary/summary.json", "summary/protocol_b_replay.csv"]
    sizes = {k: (out / k).stat().st_size for k in names}
    save(result / "bundle_manifest.json", dict(bytes=sizes, files=len(names),
         approximate_tokens_utf8_bytes_div_3=sum(sizes.values()) // 3))
    rec.file_seal(out, "COMPLETED.json", ["FROZEN.json", "summary/bundle_manifest.json", *names],
                  status="completed", exact=len(rows))


def verify(out):
    seal = rec.validate_seal(out, "COMPLETED.json")
    require(seal["status"] == "completed" and seal["exact"] == len(CELLS), "incomplete")
    plan = read(out / "plan.json")
    for label in ("ronbun", "facex_zoo"):
        rec.verify_sources(out, plan[label], label)
    with (out / "summary/protocol_b_replay.csv").open(encoding="utf-8", newline="") as fp:
        archived = list(csv.DictReader(fp))
    rows = replay(out)
    require(all(r["exact"] for r in rows)
            and [{k: str(v) for k, v in r.items()} for r in rows] == archived, "stored comparisons changed")
    rec.log(f"Verified sealed reconstruction and {len(rows)} exact comparisons")
