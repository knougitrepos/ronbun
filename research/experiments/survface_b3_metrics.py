"""Origin/PQ scoring and FBCC operating points from the B3 E10 reference runner."""

import faiss
import numpy as np
import pandas as pd

from research.calibration.conditional import fit_global_threshold
from research.calibration.continuous import fit_continuous_threshold
from research.evaluation.lfw_verification import thresholds
from research.experiments import facex_direction_calibration as c
from research.experiments.facex_direction_study import calibration_cut, cut, origin_point
from research.experiments.facex_workflow import _gallery

TARGETS = (.01, .05, .10, .20)
METHODS = ("continuous_const", "continuous_fiqa")


def scored(pop, x, q, codec, kind):
    gallery_role, roles = (("test_gallery", ("test_registered_probe", "test_unknown_probe"))
          if kind == "test" else ("calibration_gallery", ("calibration_fit", "calibration_safety", "calibration_registered_probe")))
    mask = pop.role.isin(roles)
    g, ids = _gallery(pop, x, gallery_role, templates=True)
    query = x[mask.to_numpy()]
    if codec is None:
        index = faiss.IndexFlatIP(query.shape[1])
        index.add(np.ascontiguousarray(g))
        vals, ind = index.search(np.ascontiguousarray(query), 20)
    else:
        vals, ind = codec.search_adc(query, codec.encode(g), top_k=20)
        vals = -vals
    if not np.isfinite(vals).all() or (ind < 0).any() or (ind >= len(ids)).any():
        raise ValueError("Invalid Top-20 search scores or indices")
    frame = pop.loc[mask, ["image_id", "identity_id", "role"]].reset_index(drop=True).rename(columns={"image_id": "sample_id"})
    qi = frame.identity_id.to_numpy()
    match = ids[ind] == qi[:, None]
    mated = np.isin(qi, ids) & (qi != "")
    found = match.any(1) & mated
    pos = match.argmax(1)
    registered = frame.role.isin(("calibration_registered_probe", "test_registered_probe")).to_numpy()
    if not np.array_equal(mated, registered):
        raise ValueError("Probe roles differ from gallery identity membership")
    frame = frame.assign(
        score=vals[:, 0].astype(float),
        is_mated=mated,
        top_k_correct=found,
        true_identity_rank=np.where(found, pos + 1, np.nan),
        true_identity_score=np.where(found, vals[np.arange(len(frame)), pos], np.nan).astype(float),
        winning_gallery_key=ids[ind[:, 0]],
        fiqa_score=q[mask.to_numpy()],
    )
    return frame


def evaluate_with_models(cal, test, space, profile, origin_cal, *, include_details=True):
    labels = np.where(cal.role.eq("calibration_safety"), "safety", "fit")
    origin_fit = ~origin_cal.role.eq("calibration_safety")
    safety = cal.loc[labels == "safety"].reset_index(drop=True)
    checks = pd.concat([safety, test], ignore_index=True)
    fixed, iso, details, threshold_models = [], [], [], []
    for target in TARGETS:
        frozen = calibration_cut(origin_cal, origin_fit, target, safety=False)
        kwargs = dict(target_fpir=target, score_space=space, partition_labels=labels)
        global_model = fit_global_threshold(cal, **kwargs)
        full = {
            "0-A": None if space == "negative_squared_l2_adc" else np.full(len(checks), frozen),
            "0-B": np.full(len(checks), global_model.global_fit_threshold),
            "global_safe": thresholds(global_model, checks),
        }
        model_uids = {"global_safe": global_model.model_uid}
        threshold_models.append(dict(
            profile=profile,
            score_space=space,
            target_fpir=target,
            stage="global_safe",
            model_uid=global_model.model_uid,
            model=global_model.as_dict(),
        ))
        for method in METHODS:
            model = fit_continuous_threshold(cal, method=method, **kwargs)
            full[method] = thresholds(model, checks)
            model_uids[method] = model.model_uid
            threshold_models.append(dict(
                profile=profile,
                score_space=space,
                target_fpir=target,
                stage=method,
                model_uid=model.model_uid,
                model=model.as_dict(),
            ))
        bound = {k: None if v is None else v[len(safety):] for k, v in full.items()}
        cond = dict(profile=profile, score_space=space, target=target, calibration_arm="raw_full744")
        op, _ = c.evaluate_stages(test, bound, cond)
        for row in op:
            top20 = int(row["registered"]) - int(row["rank_fail"])
            row["top20_count"] = top20
            row["top20_rate"] = top20 / int(row["registered"])
            row["threshold_model_uid"] = model_uids.get(row["stage"], "")
            row["ci_method"] = (
                "mated_identity_cluster_bootstrap_95pct_fixed_threshold"
                if row.get("applicable") else "not_applicable"
            )
        fixed.extend(op)
        if space == "cosine":
            cutoff = float(cut(test.score, test.is_mated, target))
            point = origin_point(test, cutoff)
            iso.append(dict(
                **cond,
                stage="origin_cosine_roc",
                threshold=cutoff,
                threshold_min=cutoff,
                threshold_max=cutoff,
                threshold_model_uid="",
                **point,
            ))
        else:
            mate = test.is_mated.to_numpy()
            rank = test.top_k_correct.to_numpy()[mate]
            top20_count = int(rank.sum())
            rank_fail = int((~rank).sum())
            residual = {k: (test.score.to_numpy()[~mate] - bound[k][~mate],
                            test.true_identity_score.to_numpy()[mate] - bound[k][mate]) for k in METHODS}
            for row in c.matched_fp(residual, rank, target):
                stage = row["stage"]
                effective = bound[stage] + float(row["residual_offset"])
                iso.append(dict(
                    **cond,
                    **row,
                    top20_count=top20_count,
                    rank_fail=rank_fail,
                    threshold_fail=top20_count - int(row["tp"]),
                    threshold_min=float(effective.min()),
                    threshold_max=float(effective.max()),
                    threshold_model_uid=model_uids[stage],
                ))
        if not include_details:
            continue
        for stage in ("global_safe", *METHODS):
            tau = full[stage]
            score = checks.score.to_numpy()
            genuine = checks.true_identity_score.to_numpy()
            details.append(checks.assign(
                **cond,
                stage=stage,
                threshold=tau,
                accepted_top_score=score >= tau,
                identification_success=checks.top_k_correct.to_numpy() & (genuine >= tau),
            ))
    return fixed, iso, details, threshold_models


def evaluate(cal, test, space, profile, origin_cal):
    fixed, iso, details, _ = evaluate_with_models(cal, test, space, profile, origin_cal)
    return fixed, iso, details

