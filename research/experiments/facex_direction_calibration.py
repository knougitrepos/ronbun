"""Compression and calibration stages for the isolated FaceX direction study."""

from collections import defaultdict
from time import perf_counter
from pathlib import Path

import numpy as np
import pandas as pd

from research.calibration.conditional import fit_global_threshold
from research.calibration.continuous import fit_continuous_threshold
from research.compression import PCACompressor, PQCompressor
from research.evaluation.cluster_bootstrap import cluster_rate_draws
from research.evaluation.lfw_verification import _frame, pair_scores, thresholds
from research.experiments.facex_direction_study import (
    HEADS, SEED, SOURCE, TARGETS, calibration_cut, cut, direction_for, input_path,
    origin_point, project, read_json, score_roles, split_ids,
)
from research.experiments.facex_inputs import read_inputs, write_json
from research.experiments.facex_workflow import fit_codecs, normalize
from research.experiments.origin_vs_pq_calibration import OriginPQSettings, _fit_continuous
from research.protocols.facex_handoff import load_pair_dataset, pair_partition
from research.runtime.hashing import canonical_sha256, sha256_file


ORIGIN = "origin_1024"
STAGES = ("0-A", "0-B", "global_safe", "continuous_const", "continuous_fiqa")
ARMS = ("raw_split372", "raw_full744", "top10_split372", "auto_gate_split372")


def stage_boundaries(cal, test, space, labels, target, frozen_origin, settings=None):
    kwargs = dict(target_fpir=target, score_space=space, partition_labels=labels)
    global_model = fit_global_threshold(cal, **kwargs)
    boundaries = {
        "0-A": None if space == "negative_squared_l2_adc" else np.full(len(test), frozen_origin),
        "0-B": np.full(len(test), global_model.global_fit_threshold),
        "global_safe": thresholds(global_model, test),
    }
    for method in STAGES[-2:]:
        model = (fit_continuous_threshold(cal, method=method, **kwargs) if settings is None
                 else _fit_continuous(cal, method, settings, partition_seed=SEED, **kwargs))
        boundaries[method] = thresholds(model, test)
    return boundaries


def evaluate_stages(test, boundaries, condition, *, bootstrap_seed=SEED, raw=None, scratch=None):
    mated = test.is_mated.to_numpy(dtype=bool)
    correct = test.top_k_correct.to_numpy(dtype=bool) if "top_k_correct" in test else mated
    scores = test.score.to_numpy(dtype=np.float64)
    genuine = (test.true_identity_score.to_numpy(dtype=np.float64)
               if "true_identity_score" in test else scores)
    npos, nneg = int(mated.sum()), int((~mated).sum())
    target = condition["target"]
    rank_fail = int((mated & ~correct).sum())
    rows, residuals, events = [], {}, []
    for stage, tau in boundaries.items():
        row = dict(**condition, stage=stage, applicable=tau is not None,
                   registered=npos, non_mated=nneg, reason="",
                   rank_fail=rank_fail)
        if tau is None:
            rows.append({**row, "reason": "not_applicable_pq_adc"})
            continue
        # Operational decisions use the original inequalities to preserve ties.
        pos = (correct & (genuine >= tau))[mated]
        neg = (scores >= tau)[~mated]
        tp, fp = int(pos.sum()), int(neg.sum())
        row.update(tp=tp, fp=fp, tp_rate=tp/npos, fp_rate=fp/nneg,
                   threshold_min=float(tau.min()), threshold_max=float(tau.max()),
                   target_met=fp/nneg <= target, threshold_fail=npos-rank_fail-tp)
        residuals[stage] = (scores[~mated]-tau[~mated], genuine[mated]-tau[mated])
        rows.append(row)
        events.append(pos)
        if raw is not None:
            raw.append(test.loc[:, ["sample_id", "identity_id", "is_mated", "score"]].assign(
                **condition, stage=stage, applied_threshold=tau, accepted=scores >= tau,
                genuine_score=genuine, identification_success=mated & correct & (genuine >= tau)))
    draws = cluster_rate_draws(test.loc[mated, "identity_id"], np.column_stack(events),
                               resamples=500, seed=bootstrap_seed)
    valid = [row for row in rows if row["applicable"]]
    ref = next(i for i, row in enumerate(valid) if row["stage"] == "continuous_const")
    for i, row in enumerate(valid):
        row["tp_ci_low"], row["tp_ci_high"] = np.quantile(draws[:, i], [.025, .975]).tolist()
        row["delta_vs_const_low"], row["delta_vs_const_high"] = np.quantile(
            draws[:, i]-draws[:, ref], [.025, .975]).tolist()
    iso = matched_fp(residuals, correct[mated], target)
    return rows, [dict(**condition, **r) for r in iso]


def matched_fp(residuals, rank_ok, target):
    """Apply fold-local or trial-local residual cuts at the largest common budget."""
    nneg = len(next(iter(residuals.values()))[0])
    budget = int(np.floor(target*nneg))
    common = np.arange(budget+1)
    for neg, _ in residuals.values():
        _, counts = np.unique(neg, return_counts=True)
        common = np.intersect1d(common, np.r_[0, np.cumsum(counts[::-1])], assume_unique=True)
    matched = int(common[-1])
    rows = []
    for stage, (neg, pos) in residuals.items():
        offset = cut(neg, np.zeros(nneg, dtype=bool), matched/nneg)
        if int((neg >= offset).sum()) != matched:
            raise ValueError("Matched FP count changed at a tie boundary")
        tp = int((rank_ok & (pos >= offset)).sum())
        rows.append(dict(stage=stage, requested_fp=budget, matched_fp=matched,
                         registered=len(rank_ok), non_mated=nneg, tp=tp, tp_rate=tp/len(rank_ok),
                         fp_rate=matched/nneg, residual_offset=offset, diagnostic_only=True))
    return rows


def verify_report_file(report, relative):
    path = SOURCE / relative
    if sha256_file(path) != report["files"][relative]:
        raise ValueError(f"Source report file hash mismatch: {relative}")
    return path


def original_codecs(report, alias):
    inventory = read_json(verify_report_file(report, f"{alias}_codec_inventory.json"))
    result = {}
    for profile, info in inventory.items():
        family = info["family"]
        codec = None
        if family != "origin":
            path = SOURCE / "codecs" / alias / info["codec_filename"]
            if sha256_file(path) != info["codec_sha256"]:
                raise ValueError(f"Source codec hash mismatch: {path}")
            codec = (PCACompressor if family == "pca" else PQCompressor).load(path)
        result[profile] = (family, codec, info)
    return {p: result[p] for p in (ORIGIN, *sorted(set(result)-{ORIGIN}))}


def matched_image_drops(folder, population):
    with (folder / "image_hashes.jsonl").open(encoding="utf-8") as stream:
        import json
        records = [json.loads(line) for line in stream]
    if [r["image_id"] for r in records] != population.image_id.to_list():
        raise ValueError("Misaligned population image hashes")
    hashes = pd.Series([record["sha256"] for record in records], index=population.index)
    test = population.role.str.startswith("test_")
    overlap = hashes.isin(set(hashes[test]))
    drops = population.role.eq("calibration_gallery") & overlap
    if int(drops.sum()) != 44 or (overlap & population.role.isin(["calibration_fit", "calibration_safety"])).any():
        raise ValueError("Source overlap audit differs from the pinned cohort")
    if set(population.loc[drops, "identity_id"]) - set(
            population.loc[~drops & population.role.eq("calibration_gallery"), "identity_id"]):
        raise ValueError("Duplicate sensitivity would remove a whole calibration identity")
    return drops.to_numpy()


def survface_frames(pop, vectors, quality, codec_family, codec, *, drop=None):
    if drop is not None:
        retained = ~np.asarray(drop, dtype=bool)
        pop, vectors, quality = pop.loc[retained].reset_index(drop=True), vectors[retained], quality[retained]
    calibration = pop.role.isin(["calibration_fit", "calibration_safety", "calibration_registered_probe"])
    test = pop.role.isin(["test_registered_probe", "test_unknown_probe"])
    cal, space = score_roles(pop, vectors, "calibration_gallery", calibration, family=codec_family, codec=codec)
    tst, _ = score_roles(pop, vectors, "test_gallery", test, family=codec_family, codec=codec)
    return cal.assign(fiqa_score=quality[calibration]), tst.assign(fiqa_score=quality[test]), space


def survface_labels(cal, pop, full):
    _, mask = split_ids(pop)
    identities = set(pop.loc[mask, "identity_id"])
    if not full:
        keep = ~cal.role.eq("calibration_fit") | cal.identity_id.isin(identities)
        cal = cal.loc[keep].reset_index(drop=True)
    labels = np.where(cal.role.eq("calibration_safety"), "safety", "fit")
    return cal, labels


def sensitivity(pop, original, quality, axis, drop, head):
    results = []
    for arm, direction, removed in [("raw_split372", None, None), ("raw_split372", None, drop),
                                    ("top10_split372", axis, None),
                                    ("top10_split372", direction_for(pop, original, drop=drop)[0], drop)]:
        current = original if direction is None else project(original, direction)
        cal, test, _ = survface_frames(pop, current, quality, "origin", None, drop=removed)
        cal, labels = survface_labels(cal, pop, False)
        for target in TARGETS:
            boundaries = {"roc": cut(test.score, test.is_mated, target),
                          "global_safe": calibration_cut(cal, labels == "fit", target)}
            for policy, boundary in boundaries.items():
                results.append(dict(head=head, arm=arm, policy=policy,
                                    excluded_gallery_images=0 if removed is None else int(removed.sum()),
                                    direction_cosine=None if direction is None else float(direction @ axis),
                                    target=target, threshold=boundary, **origin_point(test, boundary)))
    return results


def survface_rows(scores, pop, head, arm, transformed, raw=None):
    output, iso = [], []
    for profile, (calibration, test, space) in scores.items():
        cal, labels = survface_labels(calibration, pop, arm == "raw_full744")
        origin, _ = survface_labels(scores[ORIGIN][0], pop, arm == "raw_full744")
        for target in TARGETS:
            frozen = calibration_cut(origin, labels == "fit", target, safety=False)
            condition = dict(dataset="survface", group="all", fold=0, head=head, arm=arm,
                             transformed=transformed, profile=profile, score_space=space, target=target,
                             fit_non_mated=int(((labels == "fit") & ~cal.is_mated).sum()),
                             safety_non_mated=int(((labels == "safety") & ~cal.is_mated).sum()))
            boundaries = stage_boundaries(cal, test, space, labels, target, frozen)
            results, matched = evaluate_stages(test, boundaries, condition, raw=raw)
            output.extend(results)
            iso.extend(matched)
    return output, iso


def pair_rows(report, head, dataset, transformed, vectors, pop, quality, codecs, pairs, raw=None):
    q = pd.Series(quality, index=pop.image_id)
    rows, iso = [], []
    config = report["contract"]["config"]
    settings = OriginPQSettings(target_fpirs=TARGETS, resamples=config["bootstrap_resamples"])
    scored = {}
    for profile, (family, codec, _) in codecs.items():
        values = normalize(codec.transform(vectors)) if family == "pca" else vectors
        values = pair_scores(values, pairs, pop.image_id, codec=codec if family == "pq" else None)
        scored[profile] = pd.Series(values, index=pairs.pair_id)
    for group, data in pairs.groupby("group", sort=True):
        for fold in config["fold_ids"]:
            cal_pairs, test_pairs, _ = pair_partition(data, fold, seed=config["partition_seed"])
            origin_cal = _frame(cal_pairs, scored[ORIGIN], q)
            labels = origin_cal.calibration_role.to_numpy()
            frozen = {target: cut(origin_cal.score[labels == "fit"], origin_cal.is_mated[labels == "fit"], target)
                      for target in TARGETS}
            for profile, values in scored.items():
                family = codecs[profile][0]
                space = {"origin":"cosine", "pca":"pca_cosine", "pq":"negative_squared_l2_adc"}[family]
                cal, test = _frame(cal_pairs, values, q), _frame(test_pairs, values, q)
                for target in TARGETS:
                    condition = dict(dataset=dataset, group=group, fold=int(fold), head=head,
                                     transformed=transformed, profile=profile, score_space=space, target=target,
                                     fit_non_mated=int(((labels == "fit") & ~cal.is_mated).sum()),
                                     safety_non_mated=int(((labels == "safety") & ~cal.is_mated).sum()))
                    boundaries = stage_boundaries(cal, test, space, labels, target, frozen[target], settings=settings)
                    results, matched = evaluate_stages(test, boundaries, condition, raw=raw)
                    rows.extend(results)
                    iso.extend(matched)
    return rows, iso


def pair_rollup(folds):
    group_keys = ["dataset", "group", "head", "arm", "transformed", "profile", "score_space", "target", "stage", "applicable"]
    rows = []
    for keys, group in folds.groupby(group_keys, sort=False):
        row = dict(zip(group_keys, keys))
        row.update(folds=len(group), registered=int(group.registered.sum()), non_mated=int(group.non_mated.sum()))
        if row["applicable"]:
            row.update(tp=int(group.tp.sum()), fp=int(group.fp.sum()),
                       exceeded_folds=int((group.fp_rate > group.target).sum()),
                       max_fold_fmr=float(group.fp_rate.max()))
            row.update(fp_rate=row["fp"]/row["non_mated"], tp_rate=row["tp"]/row["registered"])
            row.update(target_met=row["fp_rate"] <= row["target"])
        rows.append(row)
    return pd.DataFrame(rows)


def part_a(report, scratch, *, keep_raw=False):
    contract = report["contract"]
    config = contract["config"]
    pair_data = {}
    for dataset in ("lfw", "rfw"):
        _, pairs = load_pair_dataset(config["project_root"], config["pairs"][dataset], dataset)
        digest = canonical_sha256(pairs.fillna("").astype(str).to_dict("records"))
        if digest != contract["inputs"]["identity"]["pair_protocols"][dataset]:
            raise ValueError(f"{dataset} pair contract changed")
        pair_data[dataset] = pairs
    results = defaultdict(list)
    for head in HEADS:
        receipt_path = scratch / f"partA_{head}.json"
        if receipt_path.is_file():
            receipt = read_json(receipt_path)
            if receipt["keep_raw_results"] != keep_raw:
                raise ValueError("Interrupted Part A retention setting changed")
            for name, rows in receipt["results"].items():
                results[name].extend(rows)
            continue
        timer = perf_counter()
        print(f"Part A {head}: pinned inputs and projection", flush=True)
        alias = f"survface_{head}_resize_only_s8972"
        folder, uid = input_path(report, head, "survface")
        _, pop, raw_vectors, _, quality = read_inputs(folder, expected_uid=uid)
        axis, evidence = direction_for(pop, raw_vectors)
        results_for_head = defaultdict(list)
        results_for_head["direction"].append(dict(head=head, **evidence,
                                                  direction_sha256=canonical_sha256(axis.tolist())))
        projection_start = perf_counter()
        transformed_vectors = project(raw_vectors, axis)
        duration = perf_counter()-projection_start
        timings = {"projection_seconds": duration, "projection_vectors": len(raw_vectors),
                   "projection_vectors_per_second": len(raw_vectors)/duration,
                   "direction_payload_bytes": int(axis.nbytes), "fiqa_inference_reused": True}
        drops = matched_image_drops(folder, pop)
        for transformed, vectors in ((False, raw_vectors), (True, transformed_vectors)):
            arms = [arm for arm in ARMS if (arm == "top10_split372" or
                    (arm == "auto_gate_split372" and evidence["gate_applies"])) == transformed]
            start = perf_counter()
            if transformed:
                dev = pop.role.eq("pq_development")
                codecs = fit_codecs(vectors[dev], config["compression"]["survface"],
                                    scratch / "codecs" / head, seed=config["codec_seed"],
                                    min_points=config["pq_min_points_per_centroid"])
            else:
                codecs = original_codecs(report, alias)
            codec_seconds = perf_counter()-start
            results_for_head["resources"].extend(
                {**info, **timings, "head": head, "transformed": transformed, "profile": p,
                 "codec_stage_seconds": codec_seconds}
                for p, (_, _, info) in codecs.items())
            print(f"Part A {head}: SurvFace {arms}", flush=True)
            start = perf_counter()
            frames = {p: survface_frames(pop, vectors, quality, f, c)
                      for p, (f, c, _) in codecs.items()}
            for p in codecs:
                results_for_head["timing"].append(dict(head=head, profile=p, transformed=transformed,
                                                      dataset="survface", stage="all_profiles_scoring",
                                                      seconds=perf_counter()-start))
            for arm in arms:
                detail = [] if keep_raw else None
                rows, iso = survface_rows(frames, pop, head, arm, transformed, raw=detail)
                results_for_head["survface"].extend(rows)
                results_for_head["iso"].extend(iso)
                if detail:
                    raw_root = scratch / "raw"
                    raw_root.mkdir(exist_ok=True)
                    pd.concat(detail, ignore_index=True).to_csv(raw_root / f"{head}_survface_{arm}.csv", index=False)
            del frames
            for dataset, pairs in pair_data.items():
                print(f"Part A {head}: {dataset} {arms}", flush=True)
                pair_folder, uid = input_path(report, head, dataset)
                _, pair_pop, pair_vectors, _, pair_quality = read_inputs(pair_folder, expected_uid=uid)
                pair_vectors = project(pair_vectors, axis) if transformed else pair_vectors
                detail = [] if keep_raw else None
                rows, iso = pair_rows(report, head, dataset, transformed, pair_vectors, pair_pop,
                                      pair_quality, codecs, pairs, raw=detail)
                for arm in arms:
                    results_for_head["pair"].extend(dict(**row, arm=arm) for row in rows)
                    results_for_head["iso"].extend(dict(**row, arm=arm) for row in iso)
                if detail:
                    raw_root = scratch / "raw"
                    raw_root.mkdir(exist_ok=True)
                    pd.concat(detail, ignore_index=True).to_csv(
                        raw_root / f"{head}_{dataset}_{'projected' if transformed else 'raw'}.csv", index=False)
            del codecs
        results_for_head["duplicate"].extend(sensitivity(pop, raw_vectors, quality, axis, drops, head))
        print(f"Part A {head}: completed in {perf_counter()-timer:.1f}s", flush=True)
        write_json(receipt_path, dict(results=dict(results_for_head), keep_raw_results=keep_raw))
        for name, rows in results_for_head.items():
            results[name].extend(rows)
    return {name: pd.DataFrame(rows) for name, rows in results.items()}
