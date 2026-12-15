"""SurvFace B3 operating-point definitions and aggregate validation."""
import math

import pandas as pd

from .survface_b3_metrics import METHODS, TARGETS

PROFILES = {
    "origin_1024": "cosine",
    "pq_1024_m32_b8": "negative_squared_l2_adc",
    "pq_1024_m64_b8": "negative_squared_l2_adc",
}
EXPECTED = dict(calibration_fit=33754, calibration_safety=10929, calibration_gallery=61433,
                calibration_registered_probe=62545, pq_development=52227, test_gallery=60294,
                test_registered_probe=60423, test_unknown_probe=121736)
PROTOCOL_A_CI_OMISSION_REASON = (
    "protocol_A_selects_cutoff_on_test_unknown_probes_in_sample_diagnostic_only_not_shared_with_B"
)
PROTOCOL_B_CI_METHOD = "mated_identity_cluster_bootstrap_95pct_fixed_threshold"
COMPARISON_COLUMNS = [
    "run_id",
    "model_id",
    "checkpoint_epoch",
    "parent_sha256",
    "b3_checkpoint_sha256",
    "b3_backbone_sha256",
    "input_manifest_sha256",
    "profile",
    "method",
    "protocol",
    "score_space",
    "target_fpir",
    "actual_fpir",
    "target_met",
    "registered",
    "unknown",
    "top20_count",
    "top20_rate",
    "tp",
    "fp",
    "tpir_at_20",
    "rank_fail",
    "threshold_fail",
    "tpir_ci_low",
    "tpir_ci_high",
    "tpir_ci_method",
    "tpir_ci_omission_reason",
    "delta_vs_const_ci_low",
    "delta_vs_const_ci_high",
    "threshold_policy",
    "threshold_min",
    "threshold_max",
    "threshold_reference",
]


def _opt_float(row: dict, *keys: str) -> float:
    for key in keys:
        val = row.get(key)
        if val is None or val == "":
            continue
        num = float(val)
        if math.isfinite(num):
            return num
    return float("nan")


def _opt_int(row: dict, *keys: str) -> int | None:
    for key in keys:
        val = row.get(key)
        if val is None or val == "":
            continue
        if isinstance(val, float) and math.isnan(val):
            continue
        number = float(val)
        if isinstance(val, bool) or not number.is_integer():
            raise ValueError(f"Invalid integral count for {key}: {val}")
        return int(number)
    return None


def _req_int(row: dict, *keys: str) -> int:
    value = _opt_int(row, *keys)
    if value is None:
        raise ValueError(f"Missing count: {keys}")
    return value


def _validate_grid(records, *, diagnostic):
    seen = set()
    for row in records:
        profile, stage, target = row["profile"], row["stage"], float(row["target"])
        if profile not in PROFILES or target not in TARGETS or row["score_space"] != PROFILES[profile]:
            raise ValueError("Unexpected profile, target or score space")
        if row.get("calibration_arm", "raw_full744") != "raw_full744":
            raise ValueError("Unexpected calibration arm")
        allowed = (("origin_cosine_roc",) if profile == "origin_1024" else METHODS) if diagnostic else (
            "0-A", "0-B", "global_safe", *METHODS)
        key = profile, target, stage
        if stage not in allowed or key in seen:
            raise ValueError(f"Unexpected or duplicate operating point: {key}")
        seen.add(key)
    required = {(p, t, m) for p in PROFILES for t in TARGETS
                for m in (("origin_cosine_roc",) if diagnostic and p == "origin_1024" else METHODS)}
    if not required <= seen:
        raise ValueError(f"Missing operating points: {sorted(required - seen)}")


def _check_counts(row, pos, neg, top20, tp, fp, target):
    for field, expected in (("registered", pos), ("mated_count", pos), ("unknown", neg),
                            ("non_mated_count", neg), ("non_mated", neg), ("top20_count", top20),
                            ("tp", tp), ("true_positive_count", tp), ("fp", fp),
                            ("false_positive_count", fp), ("requested_fp", int(neg * target))):
        value = _opt_int(row, field)
        if value is not None and value != expected:
            raise ValueError(f"Source {field} disagrees with official counts")
    for field, expected in (("top20_rate", top20 / pos), ("tp_rate", tp / pos), ("tpir", tp / pos),
                            ("fp_rate", fp / neg), ("realized_fpir", fp / neg), ("actual_fpir", fp / neg)):
        value = row.get(field)
        if value is not None and value != "" and not math.isclose(float(value), expected, abs_tol=1e-15, rel_tol=0):
            raise ValueError(f"Source {field} disagrees with unrounded counts")
    for field, expected in (("applicable", True), ("target_met", fp / neg <= target), ("diagnostic_only", True)):
        value = row.get(field)
        if value is not None and value != "" and str(value).lower() != str(expected).lower():
            raise ValueError(f"Source {field} disagrees with protocol")


def collect_table(fixed, matched, *, context=None):
    _validate_grid(fixed, diagnostic=False)
    _validate_grid(matched, diagnostic=True)
    pos, neg = EXPECTED["test_registered_probe"], EXPECTED["test_unknown_probe"]
    ctx = dict(context or {})
    run_id = str(ctx.get("run_id", ""))
    model_id = str(ctx.get("model_id", ""))
    checkpoint_epoch = int(ctx.get("checkpoint_epoch", 10))
    parent_sha256 = str(ctx.get("parent_sha256", ""))
    b3_checkpoint_sha256 = str(ctx.get("b3_checkpoint_sha256", ""))
    b3_backbone_sha256 = str(ctx.get("b3_backbone_sha256", ""))
    input_manifest_sha256 = str(ctx.get("input_manifest_sha256", ""))

    rows = []
    for profile in sorted({r["profile"] for r in fixed}):
        origin = profile == "origin_1024"
        profile_fixed = [r for r in fixed if r["profile"] == profile and r["stage"] in METHODS]
        rank_fails = {_req_int(r, "rank_fail") for r in profile_fixed}
        if len(rank_fails) != 1:
            raise ValueError(f"Inconsistent rank_fail across rows for profile {profile}")
        profile_rank_fail = rank_fails.pop()
        if not (0 <= profile_rank_fail <= pos):
            raise ValueError(f"Invalid rank_fail for profile {profile}: {profile_rank_fail}")
        profile_top20 = pos - profile_rank_fail

        for target in sorted(TARGETS, reverse=True):
            aa = [r for r in matched if r["profile"] == profile and math.isclose(float(r["target"]), target, abs_tol=1e-12)]
            bb = [r for r in fixed if r["profile"] == profile and math.isclose(float(r["target"]), target, abs_tol=1e-12) and r["stage"] in METHODS]
            if len(aa) != (1 if origin else 2) or len(bb) != 2:
                raise ValueError("Missing rows for an operating point")
            fixed_by_stage = {r["stage"]: r for r in bb}
            counts = []
            for policy, group in (("A_matched_fp_diagnostic", aa), ("B_frozen", bb)):
                for r in group:
                    stage = str(r["stage"])
                    if policy == "B_frozen":
                        tp = _req_int(r, "tp", "true_positive_count")
                        fp = _req_int(r, "fp", "false_positive_count")
                        row_rank_fail = _req_int(r, "rank_fail")
                        row_threshold_fail = _opt_int(r, "threshold_fail")
                        if row_rank_fail != profile_rank_fail:
                            raise ValueError("B row rank_fail disagrees with profile rank_fail")
                        tpir_ci_low = _opt_float(r, "tp_ci_low", "tpir_ci_low")
                        tpir_ci_high = _opt_float(r, "tp_ci_high", "tpir_ci_high")
                        delta_low = _opt_float(r, "delta_vs_const_low", "delta_vs_const_ci_low")
                        delta_high = _opt_float(r, "delta_vs_const_high", "delta_vs_const_ci_high")
                        if not (0 <= tpir_ci_low <= tpir_ci_high <= 1 and -1 <= delta_low <= delta_high <= 1):
                            raise ValueError("Missing or invalid B cluster bootstrap CI bounds")
                        if stage == "continuous_const" and (delta_low != 0 or delta_high != 0):
                            raise ValueError("Constant reference must have zero paired delta")
                        tpir_ci_method = str(r.get("ci_method", PROTOCOL_B_CI_METHOD))
                        if tpir_ci_method != PROTOCOL_B_CI_METHOD:
                            raise ValueError("Invalid protocol B CI method")
                        tpir_ci_omission_reason = ""
                        t_min = _opt_float(r, "threshold_min")
                        t_max = _opt_float(r, "threshold_max")
                        if not (math.isfinite(t_min) and math.isfinite(t_max) and t_min <= t_max):
                            raise ValueError("Invalid protocol B thresholds")
                        if stage == "continuous_const" and t_min != t_max:
                            raise ValueError("Constant threshold varies by probe")
                        threshold_policy = f"calibration_fit_744_plus_empirical_safety_320_frozen_{stage}_no_formal_conformal"
                        model_uid = str(r.get("threshold_model_uid") or "")
                        if model_uid:
                            threshold_reference = f"model_uid={model_uid}"
                        elif math.isfinite(t_min) and math.isfinite(t_max):
                            threshold_reference = (
                                f"constant_tau={t_min:.17g}" if math.isclose(t_min, t_max, abs_tol=1e-15)
                                else f"fiqa_conditional_tau_range=[{t_min:.17g},{t_max:.17g}]"
                            )
                        else:
                            threshold_reference = "frozen_calibration_threshold"
                    else:
                        tp = _req_int(r, "tp", "true_positive_count")
                        fp = _req_int(r, "fp", "false_positive_count") if origin else _req_int(r, "matched_fp")
                        counts.append(fp)
                        row_rank_fail = _opt_int(r, "rank_failure_count", "rank_fail")
                        if row_rank_fail is not None and row_rank_fail != profile_rank_fail:
                            raise ValueError("A row rank_fail disagrees with profile rank_fail")
                        row_threshold_fail = _opt_int(r, "threshold_failure_count", "threshold_fail")
                        tpir_ci_low = float("nan")
                        tpir_ci_high = float("nan")
                        delta_low = float("nan")
                        delta_high = float("nan")
                        tpir_ci_method = "not_computed"
                        tpir_ci_omission_reason = PROTOCOL_A_CI_OMISSION_REASON
                        if origin:
                            threshold_policy = "in_sample_test_roc_same_fp_diagnostic"
                            t_min = _opt_float(r, "threshold_min", "threshold")
                            t_max = _opt_float(r, "threshold_max", "threshold")
                            threshold_reference = (
                                f"in_sample_test_roc_cutoff={t_min:.17g}"
                                if math.isfinite(t_min)
                                else "in_sample_test_roc_cutoff(not_recorded_in_historical_matched_fp_csv)"
                            )
                        else:
                            threshold_policy = "in_sample_test_matched_fp_residual_diagnostic"
                            offset = _opt_float(r, "residual_offset")
                            t_min = _opt_float(r, "threshold_min")
                            t_max = _opt_float(r, "threshold_max")
                            if not math.isfinite(offset):
                                raise ValueError("Missing or invalid PQ matched FP residual offset")
                            if not math.isfinite(t_min) and stage in fixed_by_stage:
                                base_min = _opt_float(fixed_by_stage[stage], "threshold_min")
                                base_max = _opt_float(fixed_by_stage[stage], "threshold_max")
                                if math.isfinite(base_min) and math.isfinite(base_max):
                                    t_min = base_min + offset
                                    t_max = base_max + offset
                            model_uid = str(r.get("threshold_model_uid") or "")
                            if model_uid and math.isfinite(offset):
                                threshold_reference = f"model_uid={model_uid};residual_offset={offset:.17g}"
                            elif math.isfinite(offset):
                                threshold_reference = f"frozen_model_plus_residual_offset={offset:.17g}"
                            else:
                                threshold_reference = "matched_fp_residual_diagnostic"

                    _check_counts(r, pos, neg, profile_top20, tp, fp, target)
                    if not (0 <= tp <= profile_top20 <= pos and 0 <= fp <= neg):
                        raise ValueError("Invalid true/false acceptance or top20 count")
                    rank_fail = pos - profile_top20
                    threshold_fail = profile_top20 - tp
                    if row_threshold_fail is not None and row_threshold_fail != threshold_fail:
                        raise ValueError("threshold_fail disagrees with top20_count - tp")
                    if tp + rank_fail + threshold_fail != pos:
                        raise ValueError("Failure decomposition identity violated")

                    rows.append(dict(
                        run_id=run_id,
                        model_id=model_id,
                        checkpoint_epoch=checkpoint_epoch,
                        parent_sha256=parent_sha256,
                        b3_checkpoint_sha256=b3_checkpoint_sha256,
                        b3_backbone_sha256=b3_backbone_sha256,
                        input_manifest_sha256=input_manifest_sha256,
                        profile=profile,
                        method=stage,
                        protocol=policy,
                        score_space=str(r["score_space"]),
                        target_fpir=float(target),
                        actual_fpir=fp / neg,
                        target_met=bool((fp / neg) <= target),
                        registered=pos,
                        unknown=neg,
                        top20_count=profile_top20,
                        top20_rate=profile_top20 / pos,
                        tp=tp,
                        fp=fp,
                        tpir_at_20=tp / pos,
                        rank_fail=rank_fail,
                        threshold_fail=threshold_fail,
                        tpir_ci_low=tpir_ci_low,
                        tpir_ci_high=tpir_ci_high,
                        tpir_ci_method=tpir_ci_method,
                        tpir_ci_omission_reason=tpir_ci_omission_reason,
                        delta_vs_const_ci_low=delta_low,
                        delta_vs_const_ci_high=delta_high,
                        threshold_policy=threshold_policy,
                        threshold_min=t_min,
                        threshold_max=t_max,
                        threshold_reference=threshold_reference,
                    ))
            if len(set(counts)) != 1 or counts[0] > int(target * neg):
                raise ValueError("Same-FP diagnostic is not at an identical admissible budget")
    if len(rows) != 44:
        raise ValueError("Expected 44 comparison rows over Origin, PQ32, PQ64 and both policies")
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
