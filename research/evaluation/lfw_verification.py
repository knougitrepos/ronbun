"""Pairwise FMR/TAR evaluation; no gallery maximum, rank, FPIR or TPIR metrics."""

import json

import numpy as np
import pandas as pd

from research.calibration.conditional import assign_quality_groups
from research.calibration.continuous import CONTINUOUS_METHODS
from research.evaluation.metrics import wilson_score_interval
from research.experiments.origin_vs_pq_calibration import METHODS, _fit_models


def pair_scores(vectors, pairs, image_ids, *, codec=None, batch_size=128):
    """Left is the original query; right is the stored reference (8-bit PQ for ADC)."""
    lookup = pd.Index(image_ids)
    left = lookup.get_indexer(pairs.left_image_id)
    right = lookup.get_indexer(pairs.right_image_id)
    if min(left.min(), right.min()) < 0 or batch_size < 1:
        raise ValueError("missing pair embeddings or invalid batch size")
    if codec is None:
        return np.einsum("ij,ij->i", vectors[left], vectors[right]).astype(float)
    if codec.nbits != 8:
        # Packed low-bit codes: distance to the stored centroid reconstruction
        # is mathematically the same asymmetric squared-L2 score. Queries stay
        # in full precision; no query quantization or cosine reuse is involved.
        result = []
        for start in range(0, len(pairs), batch_size):
            a = np.asarray(vectors[left[start:start + batch_size]], dtype=np.float32)
            b = codec.decode(codec.encode(vectors[right[start:start + batch_size]]))
            result.extend(-np.square(a.astype(np.float64) - b).sum(axis=1))
        return np.asarray(result)
    import faiss

    result = []
    for start in range(0, len(pairs), batch_size):
        a = np.ascontiguousarray(vectors[left[start:start + batch_size]], dtype=np.float32)
        codes = codec.encode(vectors[right[start:start + batch_size]])
        tables = np.empty((len(a), codec.m, 256), dtype=np.float32)
        codec.index.pq.compute_distance_tables(len(a), faiss.swig_ptr(a), faiss.swig_ptr(tables))
        distances = np.take_along_axis(tables, codes[..., None].astype(np.int64), axis=2)
        result.extend(-distances[..., 0].sum(axis=1, dtype=np.float64))
    return np.asarray(result)


def empirical_fmr_threshold(scores, target):
    """Largest acceptance set obeying the empirical FMR ceiling; ties stay intact."""
    scores = np.asarray(scores, dtype=float)
    if not len(scores) or not np.isfinite(scores).all() or not 0 <= target < 1:
        raise ValueError("finite impostor scores and FMR inside [0,1) required")
    unique, counts = np.unique(scores, return_counts=True)
    descending, cumulative = unique[::-1], np.cumsum(counts[::-1])
    feasible = np.flatnonzero(cumulative / len(scores) <= target)
    first_rejected = 0 if not len(feasible) else int(feasible[-1]) + 1
    # Moving just above the next rejected impostor also admits genuine scores in
    # the gap, giving the best achievable TAR under this FMR ceiling.
    return float(np.nextafter(descending[first_rejected], np.inf))


def accuracy_threshold(scores, genuine):
    """Maximize calibration accuracy, breaking ties toward a stricter threshold."""
    scores, genuine = np.asarray(scores), np.asarray(genuine, dtype=bool)
    if not len(scores) or not genuine.any() or genuine.all() or not np.isfinite(scores).all():
        raise ValueError("accuracy fitting requires finite genuine and impostor pairs")
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], genuine[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    correct = int((~y).sum()) + np.cumsum(np.where(y, 1, -1))[ends]
    options = np.r_[int((~y).sum()), correct]
    thresholds = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    return float(thresholds[np.argmax(options)])


def thresholds(model, frame):
    if model.method in CONTINUOUS_METHODS:
        return model.predict(frame)
    if model.quality_column is None:
        return np.full(len(frame), model.global_final_threshold)
    groups = assign_quality_groups(frame.fiqa_score, cutpoints=model.quality_cutpoints,
                                   labels=model.group_labels)
    return np.asarray([model.thresholds[g] for g in groups])


def _pair_model_payload(model):
    # Shared quantile engine historically uses FPIR names. Stored pair models use
    # the actual pairwise estimand, without modifying the 1:N engine or artifacts.
    def rename(value):
        if isinstance(value, dict):
            renamed = {k.replace("fpir", "fmr").replace("non_mated", "impostor"): rename(v)
                       for k, v in value.items()}
            if "safety_decision_sha256" in value:
                renamed["safety_non_mated_count"] = value["safety_non_mated_count"]
            return renamed
        if isinstance(value, (list, tuple)):
            return [rename(v) for v in value]
        return value
    return json.dumps(rename(model.as_dict()), sort_keys=True, allow_nan=False)


def _frame(pairs, scores, quality):
    frame = pairs.copy()
    frame["sample_id"] = frame.pair_id
    frame["identity_id"] = frame.left_identity
    frame["is_mated"] = frame.is_genuine
    frame["score"] = scores.loc[frame.pair_id].to_numpy()
    frame["fiqa_score"] = quality.loc[frame.left_image_id].to_numpy()
    return frame


def evaluate_fold(scored, quality, calibration, test, *, seed, settings, keep_decisions=False, origin_profile="origin"):
    """Fit all methods on the same calibration pairs, then freeze before test."""
    labels = test.is_genuine.to_numpy(dtype=bool)
    npos, nneg = int(labels.sum()), int((~labels).sum())
    if not npos or not nneg:
        raise ValueError("both pair classes required")
    identities, cluster = np.unique(test.loc[test.is_genuine, "left_identity"], return_inverse=True)
    sizes = np.bincount(cluster, minlength=len(identities))
    rng = np.random.default_rng(settings.bootstrap_seed)
    weights = rng.multinomial(len(identities), np.full(len(identities), 1 / len(identities)),
                              size=settings.resamples)
    denominator = weights @ sizes
    tables = {k: [] for k in ("operating", "diagnostic", "accuracy_cv", "paired", "models", "decisions")}
    bootstrap, operational = {}, {}
    for profile, scores in scored.groupby("compression_profile", sort=False):
        space = scores.score_space.iloc[0]
        series = scores.set_index("pair_id").pair_score
        cal = _frame(calibration, series, quality)
        tst = _frame(test, series, quality)
        scores64 = tst.score.to_numpy(dtype=np.float64)
        # Standard pair-fold accuracy baseline uses all remaining nine folds.
        other = scores.loc[~scores.pair_id.isin(test.pair_id)]
        acc_tau = accuracy_threshold(other.pair_score, other.is_genuine)
        acc_correct = int(((scores64 >= acc_tau) == labels).sum())
        tables["accuracy_cv"].append(dict(compression_profile=profile, score_space=space,
            threshold=acc_tau, calibration_pairs=len(other), test_pairs=len(test),
            correct_count=acc_correct, accuracy=acc_correct / len(test),
            threshold_policy="nine_fold_accuracy_max_global", threshold_fit_on_test=False))
        for target in settings.target_fpirs:
            models = _fit_models(cal, space, seed, target, settings, partition_labels=cal.get("calibration_role"))
            for method, model in models.items():
                key = (profile, method, target)
                base = dict(compression_profile=profile, score_space=space, method=method, target_fmr=target)
                tau = thresholds(model, tst)
                accepted = scores64 >= tau
                tp, fp = int(accepted[labels].sum()), int(accepted[~labels].sum())
                cluster_success = np.bincount(cluster, weights=accepted[labels], minlength=len(identities))
                boot = (weights @ cluster_success) / denominator
                bootstrap[key] = boot
                fmr, tar = fp / nneg, tp / npos
                low, high = wilson_score_interval(fp, nneg)
                tar_low, tar_high = np.quantile(boot, [.025, .975])
                operational[key] = (fmr, tar)
                tables["operating"].append(dict(**base, test_pairs=len(test), genuine_pairs=npos,
                    impostor_pairs=nneg, true_accepts=tp, false_accepts=fp, false_rejects=npos-tp,
                    true_rejects=nneg-fp, realized_fmr=fmr, tar=tar, fnmr=1-tar,
                    operating_accuracy=(tp+nneg-fp)/len(test), target_met_on_test=fmr <= target,
                    fmr_wilson95_nominal_low=low, fmr_wilson95_nominal_high=high,
                    tar_identity_bootstrap95_low=float(tar_low), tar_identity_bootstrap95_high=float(tar_high),
                    ci_degenerate_zero_success=tp == 0,
                    threshold_min=float(tau.min()), threshold_max=float(tau.max()),
                    threshold_fit_on_test=False, formal_fmr_guarantee=False))
                residual = scores64 - tau
                for coordinate in settings.diagnostic_fpir_grid:
                    if not 0 < coordinate < 1:
                        continue
                    cutoff = empirical_fmr_threshold(residual[~labels], coordinate)
                    diagnostic = residual >= cutoff
                    tables["diagnostic"].append(dict(compression_profile=profile, method=method,
                        fitted_target_fmr=target, requested_fmr=coordinate,
                        achieved_fmr=float(diagnostic[~labels].mean()), tar=float(diagnostic[labels].mean()),
                        false_accepts=int(diagnostic[~labels].sum()), true_accepts=int(diagnostic[labels].sum()),
                        impostor_pairs=nneg, genuine_pairs=npos, residual_cutoff=cutoff,
                        diagnostic_only=True, deployment_threshold=False, interpolated=False))
                tables["models"].append(dict(**base, model_json=_pair_model_payload(model)))
                for j, pair_id in enumerate(test.pair_id if keep_decisions else []):
                    tables["decisions"].append(dict(**base, pair_id=pair_id, is_genuine=bool(labels[j]),
                        pair_score=float(tst.score.iloc[j]), applied_threshold=float(tau[j]), accepted=bool(accepted[j])))
    profiles = list(scored.compression_profile.unique())
    for target in settings.target_fpirs:
        for profile in profiles:
            pairs = [("method_minus_global", profile, "global_safe", method) for method in METHODS[1:]]
            pairs.append(("method_minus_const", profile, "continuous_const", "continuous_fiqa"))
            if profile != origin_profile:
                pairs.extend(("compressed_minus_origin", origin_profile, method, method) for method in METHODS)
            for comparison, ref_profile, ref_method, method in pairs:
                reference, candidate = (ref_profile, ref_method, target), (profile, method, target)
                ref_fmr, ref_tar = operational[reference]
                fmr, tar = operational[candidate]
                low, high = np.quantile(bootstrap[candidate] - bootstrap[reference], [.025, .975])
                tables["paired"].append(dict(compression_profile=profile, method=method, target_fmr=target,
                    comparison=comparison, reference_method=ref_method, reference_profile=ref_profile,
                    tar_difference=tar-ref_tar, reference_fmr=ref_fmr, candidate_fmr=fmr,
                    fmr_difference=fmr-ref_fmr, both_target_met=max(ref_fmr, fmr) <= target,
                    paired_identity_bootstrap95_low=float(low), paired_identity_bootstrap95_high=float(high)))
    return {name: pd.DataFrame(rows) for name, rows in tables.items()}
