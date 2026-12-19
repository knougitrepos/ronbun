"""Four-way equal-FP comparison of FBCC gains in uncompressed Origin vs PQ64 on saved B3 E10 scores.

Reads existing saved scores in read-only mode, writes a separate derived bundle,
and audits preserved C0 E40 artifacts without modifying any existing results or B3 reproduction code.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from research.evaluation.cluster_bootstrap import cluster_rate_draws
from research.experiments import facex_clean_v3_transfer as transfer
from research.experiments import survface_b3_inputs as portable
from research.experiments.facex_direction_study import cut
from research.experiments.reproduce_survface_b3 import verify_role_separation
from research.experiments.survface_b3_metrics import METHODS, TARGETS
from research.experiments.survface_b3_provenance import kst_now_iso
from research.experiments.survface_b3_table import EXPECTED
from research.experiments.survface_c0_pq64_contrast import (
    B3_PQ64_CODEC_SHA256,
    B3_PQ64_FIXED_SHA256,
    B3_PQ64_MATCHED_SHA256,
    B3_PQ64_PLAN_SHA256,
    B3_PQ64_RECOVERY_CSV_SHA256,
    B3_PQ64_RECOVERY_JSON_SHA256,
    B3_PQ64_SCORES_SHA256,
    CALIBRATION_ARM,
    CONTRAST_PROFILES,
    DECOMPOSITION_FRAMING,
    PRIMARY_TARGET_FPIR,
    TARGETS_DESC,
)
from research.runtime.hashing import sha256_file as sha
from research.runtime.storage import artifact_lock

SCHEMA = "survface-b3-origin-vs-pq64-fbcc-gain-v1"
BUNDLE_SCHEMA = "survface-b3-origin-vs-pq64-fbcc-gain-bundle-v1"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 8972
CI_CONDITIONING_NOTE = (
    "conditioned_on_fixed_common_test_fp_budget_and_frozen_calibration_models_diagnostic_only"
)
PROTOCOL_B_WARNING = (
    "actual_fpir_differs_across_conditions_do_not_interpret_as_equal_fp_gain"
)

RESULTS_ROOT = Path(os.getenv("RONBUN_RESULTS_ROOT", "F:/ronbun_results/facex_workflow"))
DEFAULT_B3_PQ64_DIR = RESULTS_ROOT / "derived/stage3_fbcc_pq64_b3e10_v1"
DEFAULT_C0_DIR = RESULTS_ROOT / "derived/stage3_fbcc_pq64_c0e40_v1"
DEFAULT_INPUT_DIR = RESULTS_ROOT / "reproduction/survface_v1"
DEFAULT_DATA_ROOT = Path(os.getenv("FACE_DATASET_ROOT", "F:/face_datasets"))
DEFAULT_OUT_DIR = RESULTS_ROOT / "derived/survface_b3_origin_vs_pq64_fbcc_gain_20261219_v2"
GUIDE_PATH = Path(__file__).resolve().with_name("survface_origin_pq64_gain_GUIDE.md")
SCORES_FILE = "safety_and_test_scores.csv.gz"
CONDITIONS_FILE = "matched_fp_four_way_conditions.csv"
GAIN_FILE = "matched_fp_gain_comparison.csv"

FOUR_CONDITIONS = (
    ("origin_1024", "continuous_const"),
    ("origin_1024", "continuous_fiqa"),
    ("pq_1024_m64_b8", "continuous_const"),
    ("pq_1024_m64_b8", "continuous_fiqa"),
)

UPLOAD_ORDER = [
    "HOW_TO_READ.md",
    "analysis_summary.json",
    GAIN_FILE,
    CONDITIONS_FILE,
    "protocol_b_frozen_separate.csv",
    "c0_preservation_audit.json",
    "bundle_manifest.json",
]


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        return list(reader)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8"))


def _read_float_csv(path: Path, **kwargs) -> pd.DataFrame:
    # The cutoff is one float64 step above a rejected residual. A default
    # decimal conversion of either the scores or the offset can lose that step.
    return pd.read_csv(path, engine="c", float_precision="round_trip", **kwargs)


def _read_test_residuals(path: Path, roster: pd.DataFrame | None = None) -> dict:
    """Parse genuine scores as float64 directly, including columns with empty rank misses."""
    dtypes = {
        "sample_id": str, "identity_id": str, "role": str, "profile": str, "stage": str,
        "is_mated": bool, "top_k_correct": bool,
        "score": np.float64, "threshold": np.float64, "true_identity_score": np.float64,
        "target": np.float64,
    }
    df = _read_float_csv(
        path, usecols=list(dtypes), dtype=dtypes, keep_default_na=False,
        na_values={"true_identity_score": [""]},
    )
    test = df.role.isin(["test_registered_probe", "test_unknown_probe"]) & df.stage.isin(METHODS)
    df = df.loc[test]
    groups = df.groupby(["target", "profile", "stage"], sort=False)
    expected = {(t, *key) for t in TARGETS_DESC for key in FOUR_CONDITIONS}
    if set(groups.indices) != expected:
        raise ValueError("Unexpected target, profile or method in saved test scores")

    result = {t: {} for t in TARGETS_DESC}
    for (target, profile, method), sub in groups:
        if roster is None:
            roster = sub[["sample_id", "identity_id", "role"]].rename(columns={"sample_id": "image_id"})
        if (not sub.sample_id.is_unique or not np.array_equal(sub.sample_id, roster.image_id)
                or not np.array_equal(sub.identity_id, roster.identity_id)
                or not np.array_equal(sub.role, roster.role)):
            raise ValueError(f"Saved test probe alignment mismatch for {(profile, target, method)}")
        mated = sub.is_mated.to_numpy()
        top = sub.top_k_correct.to_numpy()
        score = sub.score.to_numpy()
        genuine = sub.true_identity_score.to_numpy()
        tau = sub.threshold.to_numpy()
        if (not np.array_equal(mated, sub.role.eq("test_registered_probe"))
                or (top & ~mated).any() or not np.isfinite(genuine[top]).all()
                or not np.isnan(genuine[~top]).all()
                or not np.isfinite(score).all() or not np.isfinite(tau).all()):
            raise ValueError(f"Invalid score, threshold or Top-20 flag for {(profile, target, method)}")
        # Do not rewrite (score - threshold) >= offset as score >= threshold + offset.
        result[target][profile, method] = dict(
            unknown_residuals=score[~mated] - tau[~mated],
            mated_residuals=genuine[mated] - tau[mated],
            top_k_correct=top[mated],
            mated_identities=sub.identity_id.to_numpy(dtype=str)[mated],
            threshold_min=float(tau.min()),
            threshold_max=float(tau.max()),
        )
    return result


def _json_safe_records(frame: pd.DataFrame) -> list[dict]:
    out = []
    for row in frame.to_dict("records"):
        clean = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                clean[k] = None
            elif isinstance(v, np.generic):
                clean[k] = v.item()
            else:
                clean[k] = v
        out.append(clean)
    return out


def _common_fp_budget(condition_arrays: dict, target_fpir: float) -> tuple[int, int]:
    """Largest jointly achievable budget without splitting any residual tie."""
    n_unknown = len(condition_arrays[FOUR_CONDITIONS[0]]["unknown_residuals"])
    requested_fp = int(np.floor(target_fpir * n_unknown))
    common = np.arange(requested_fp + 1)
    for key in FOUR_CONDITIONS:
        u_res = np.asarray(condition_arrays[key]["unknown_residuals"], dtype=np.float64)
        _, counts = np.unique(u_res, return_counts=True)
        achievable = np.r_[0, np.cumsum(counts[::-1])]
        common = np.intersect1d(common, achievable, assume_unique=True)
    return requested_fp, int(common[-1])


def compute_four_way_matched_fp(
    condition_arrays: dict[tuple[str, str], dict],
    *,
    target_fpir: float,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[dict], dict]:
    """Match actual FP counts across all four conditions without splitting tie groups.

    Each entry in ``condition_arrays`` must map ``(profile, method)`` to a dict with:
    ``unknown_residuals``, ``mated_residuals``, ``top_k_correct``, ``mated_identities``,
    ``threshold_min``, ``threshold_max`` (frozen calibration threshold bounds).
    """
    if set(condition_arrays) != set(FOUR_CONDITIONS):
        raise ValueError(f"Expected exact four conditions {FOUR_CONDITIONS}, got {sorted(condition_arrays)}")

    ref = condition_arrays[("origin_1024", "continuous_const")]
    n_unknown = len(ref["unknown_residuals"])
    n_registered = len(ref["mated_residuals"])
    ids = np.asarray(ref["mated_identities"], dtype=str)
    for key, arr in condition_arrays.items():
        if len(arr["unknown_residuals"]) != n_unknown or len(arr["mated_residuals"]) != n_registered:
            raise ValueError(f"Denominator mismatch for {key}")
        if not np.array_equal(ids, np.asarray(arr["mated_identities"], dtype=str)):
            raise ValueError(f"Mated identity order mismatch for {key}")

    requested_fp, common_matched_fp = _common_fp_budget(condition_arrays, target_fpir)

    events: dict[tuple[str, str], np.ndarray] = {}
    offsets: dict[tuple[str, str], float] = {}
    top20_counts: dict[tuple[str, str], int] = {}
    for key in FOUR_CONDITIONS:
        arr = condition_arrays[key]
        u_res = np.asarray(arr["unknown_residuals"], dtype=np.float64)
        m_res = np.asarray(arr["mated_residuals"], dtype=np.float64)
        top_k = np.asarray(arr["top_k_correct"], dtype=bool)
        if common_matched_fp == 0:
            off = float(np.nextafter(float(np.max(u_res)), np.inf))
        else:
            off = float(cut(u_res, np.zeros(n_unknown, dtype=bool), common_matched_fp / n_unknown))
        actual_fp = int((u_res >= off).sum())
        if actual_fp != common_matched_fp:
            raise ValueError(f"Non-splitting tie boundary failed for {key}: got {actual_fp} != {common_matched_fp}")
        events[key] = (top_k & (m_res >= off)).astype(np.int64)
        offsets[key] = off
        top20_counts[key] = int(top_k.sum())

    event_matrix = np.column_stack([events[k] for k in FOUR_CONDITIONS])
    draws = cluster_rate_draws(ids, event_matrix, resamples=resamples, seed=seed)
    cond_ci = {
        FOUR_CONDITIONS[i]: tuple(float(x) for x in np.quantile(draws[:, i], [0.025, 0.975]))
        for i in range(4)
    }

    d_origin = (draws[:, 1] - draws[:, 0]) * 100.0
    d_pq64 = (draws[:, 3] - draws[:, 2]) * 100.0
    d_did = d_pq64 - d_origin

    cond_rows: list[dict] = []
    for key in FOUR_CONDITIONS:
        profile, method = key
        arr = condition_arrays[key]
        tp = int(events[key].sum())
        top20 = top20_counts[key]
        rf = n_registered - top20
        tf = top20 - tp
        if tp + rf + tf != n_registered:
            raise ValueError("Failure decomposition identity violated")
        off = offsets[key]
        ci_lo, ci_hi = cond_ci[key]
        cond_rows.append(dict(
            target_fpir=float(target_fpir),
            is_primary_target=bool(math.isclose(target_fpir, PRIMARY_TARGET_FPIR, abs_tol=1e-12)),
            requested_fp=requested_fp,
            common_matched_fp=common_matched_fp,
            actual_fpir=common_matched_fp / n_unknown,
            tie_adjusted=bool(common_matched_fp != requested_fp),
            profile=profile,
            score_space=CONTRAST_PROFILES[profile],
            method=method,
            registered=n_registered,
            unknown=n_unknown,
            top20_count=top20,
            top20_rate=top20 / n_registered,
            tp=tp,
            tpir_at_20=tp / n_registered,
            outside_top20_rank_fail=rf,
            inside_top20_threshold_fail=tf,
            conditional_tpir_ci95_low=ci_lo,
            conditional_tpir_ci95_high=ci_hi,
            residual_offset=off,
            effective_threshold_min=float(arr["threshold_min"]) + off,
            effective_threshold_max=float(arr["threshold_max"]) + off,
            ci_conditioning_note=CI_CONDITIONING_NOTE,
            decomposition_framing=DECOMPOSITION_FRAMING,
        ))

    oc = events[("origin_1024", "continuous_const")].astype(bool)
    of = events[("origin_1024", "continuous_fiqa")].astype(bool)
    pc = events[("pq_1024_m64_b8", "continuous_const")].astype(bool)
    pf = events[("pq_1024_m64_b8", "continuous_fiqa")].astype(bool)

    oc_tp, of_tp, pc_tp, pf_tp = int(oc.sum()), int(of.sum()), int(pc.sum()), int(pf.sum())
    orig_gain_tp = of_tp - oc_tp
    pq_gain_tp = pf_tp - pc_tp
    did_tp = pq_gain_tp - orig_gain_tp
    og_lo, og_hi = (float(x) for x in np.quantile(d_origin, [0.025, 0.975]))
    pg_lo, pg_hi = (float(x) for x in np.quantile(d_pq64, [0.025, 0.975]))
    dd_lo, dd_hi = (float(x) for x in np.quantile(d_did, [0.025, 0.975]))

    gain_row = dict(
        target_fpir=float(target_fpir),
        is_primary_target=bool(math.isclose(target_fpir, PRIMARY_TARGET_FPIR, abs_tol=1e-12)),
        requested_fp=requested_fp,
        common_matched_fp=common_matched_fp,
        actual_fpir=common_matched_fp / n_unknown,
        tie_adjusted=bool(common_matched_fp != requested_fp),
        registered=n_registered,
        unknown=n_unknown,
        origin_const_tp=oc_tp,
        origin_const_tpir=oc_tp / n_registered,
        origin_fbcc_tp=of_tp,
        origin_fbcc_tpir=of_tp / n_registered,
        origin_gain_tp=orig_gain_tp,
        origin_gain_pp=orig_gain_tp / n_registered * 100.0,
        origin_gain_pp_ci95_low=og_lo,
        origin_gain_pp_ci95_high=og_hi,
        origin_both_tp=int((oc & of).sum()),
        origin_fbcc_only_tp=int((of & (~oc)).sum()),
        origin_const_only_tp=int((oc & (~of)).sum()),
        pq64_const_tp=pc_tp,
        pq64_const_tpir=pc_tp / n_registered,
        pq64_fbcc_tp=pf_tp,
        pq64_fbcc_tpir=pf_tp / n_registered,
        pq64_gain_tp=pq_gain_tp,
        pq64_gain_pp=pq_gain_tp / n_registered * 100.0,
        pq64_gain_pp_ci95_low=pg_lo,
        pq64_gain_pp_ci95_high=pg_hi,
        pq64_both_tp=int((pc & pf).sum()),
        pq64_fbcc_only_tp=int((pf & (~pc)).sum()),
        pq64_const_only_tp=int((pc & (~pf)).sum()),
        pq64_minus_origin_gain_tp=did_tp,
        pq64_minus_origin_gain_pp=did_tp / n_registered * 100.0,
        pq64_minus_origin_gain_pp_ci95_low=dd_lo,
        pq64_minus_origin_gain_pp_ci95_high=dd_hi,
        pq64_fbcc_minus_origin_const_tp=pf_tp - oc_tp,
        pq64_fbcc_minus_origin_const_pp=(pf_tp - oc_tp) / n_registered * 100.0,
        pq64_fbcc_minus_origin_fbcc_tp=pf_tp - of_tp,
        pq64_fbcc_minus_origin_fbcc_pp=(pf_tp - of_tp) / n_registered * 100.0,
        bootstrap_resamples=int(resamples),
        bootstrap_seed=int(seed),
        bootstrap_cluster_count=int(len(np.unique(ids))),
        ci_conditioning_note=CI_CONDITIONING_NOTE,
    )
    return cond_rows, gain_row


def audit_c0_preservation(c0_dir: Path) -> dict:
    """Read-only audit of preserved C0 E40 artifacts for 4-way equal-FP feasibility."""
    folder = Path(c0_dir).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"C0 output directory not found: {folder}")
    completed = _read_json(folder / "COMPLETED.json")
    plan = _read_json(folder / "plan.json")
    raw_scores_path = folder / "safety_and_test_scores.csv.gz"
    has_raw_scores = raw_scores_path.is_file()
    keep_raw = bool(plan.get("retention_policy", {}).get("keep_raw_results", False))
    preserved_files = {
        rel: dict(sha256=sha(folder / rel), bytes=(folder / rel).stat().st_size)
        for rel in (
            "COMPLETED.json",
            "plan.json",
            "fixed.csv",
            "matched_fp.csv",
            "protocol_a_matched_fp.csv",
            "protocol_b_frozen.csv",
            "fpir_1pct_failure_decomposition.csv",
            "codecs/pq_1024_m64_b8.joblib",
            "summary/provenance.json",
        )
        if (folder / rel).is_file()
    }
    return dict(
        c0_dir=str(folder),
        c0_completed_status=completed.get("status"),
        keep_raw_results=keep_raw,
        safety_and_test_scores_present=has_raw_scores,
        four_way_equal_fp_possible_from_preserved_files=bool(has_raw_scores),
        preserved_files=preserved_files,
        available_in_c0_bundle=[
            "origin_1024 ROC 1-line (TP=9 at FP=1,217)",
            "pq_1024_m64_b8 Constant vs FBCC matched-FP (TP=22 -> 60 [+38] at FP=1,217)",
            "Protocol B frozen-threshold aggregates (Origin FP=1,822/1,842 exceeded; PQ64 FP=1,128/1,126 met)",
            "24 frozen threshold model JSONs (summary/provenance.json) and C0 PQ64 codec",
        ],
        missing_for_four_way_equal_fp=(
            []
            if has_raw_scores
            else [
                "Per-probe C0 origin_1024 test scores (score, true_identity_score, top_k_correct for 182,159 probes) to compute Origin FBCC residual at FP=1,217",
                "Per-probe C0 pq_1024_m64_b8 test residuals to verify 4-way non-splitting tie intersection",
                "Per-probe mated identity indicator arrays to compute 3,000-identity paired difference-in-gains CI",
            ]
        ),
        aggregate_estimation_prohibited=True,
        rerun_required_for_core_claim=False,
        rerun_decision_rationale=(
            "B3 E10 at the primary 1% operating point already shows a negative additive gain difference "
            "(PQ64 +73 vs Origin +96, diff -23 [-0.0381%p], 95% CI [-0.1162, +0.0311]%p). "
            "Therefore the paper should not claim that FBCC yields a larger additive (%p) gain in PQ64 than in Origin; "
            "re-running C0 (~19 min GPU with --keep-raw-results) is unnecessary for that refuted claim and is optional "
            "only if a symmetric 2-model x 2-profile equal-FP appendix table is explicitly desired."
        ),
    )


def _build_protocol_b_separate(fixed_rows: list[dict], context: dict) -> pd.DataFrame:
    rows = []
    for profile in ("origin_1024", "pq_1024_m64_b8"):
        for target in TARGETS_DESC:
            group = {
                str(r["stage"]): r
                for r in fixed_rows
                if r["profile"] == profile
                and math.isclose(float(r["target"]), target, abs_tol=1e-12)
                and r["stage"] in METHODS
            }
            const_tp = int(group["continuous_const"]["tp"])
            const_fpir = float(group["continuous_const"]["fp_rate"])
            for method in METHODS:
                r = group[method]
                tp = int(r["tp"])
                fp = int(r["fp"])
                fpir = float(r["fp_rate"])
                rows.append(dict(
                    run_id=context["run_id"],
                    model_id=context["model_id"],
                    calibration_arm=CALIBRATION_ARM,
                    target_fpir=target,
                    is_primary_target=bool(math.isclose(target, PRIMARY_TARGET_FPIR, abs_tol=1e-12)),
                    profile=profile,
                    score_space=CONTRAST_PROFILES[profile],
                    method=method,
                    fp=fp,
                    actual_fpir=fpir,
                    target_met=bool(fp / int(r["non_mated"]) <= target),
                    within_profile_fpir_diff_pp=(fpir - const_fpir) * 100.0,
                    registered=int(r["registered"]),
                    unknown=int(r["non_mated"]),
                    tp=tp,
                    tpir_at_20=tp / int(r["registered"]),
                    within_profile_delta_tp_unmatched_fpir=tp - const_tp,
                    tpir_ci_low=float(r["tp_ci_low"]),
                    tpir_ci_high=float(r["tp_ci_high"]),
                    delta_vs_const_ci_low=float(r["delta_vs_const_low"]),
                    delta_vs_const_ci_high=float(r["delta_vs_const_high"]),
                    warning_note=PROTOCOL_B_WARNING,
                ))
    return pd.DataFrame(rows)


def _verify_b3_sources(b3_dir: Path) -> dict:
    pinned = {
        "plan.json": B3_PQ64_PLAN_SHA256,
        "fixed.csv": B3_PQ64_FIXED_SHA256,
        "matched_fp.csv": B3_PQ64_MATCHED_SHA256,
        SCORES_FILE: B3_PQ64_SCORES_SHA256,
        "codecs/pq_1024_m64_b8.joblib": B3_PQ64_CODEC_SHA256,
        "report_recovery_v1/REPORT_RECOVERED.json": B3_PQ64_RECOVERY_JSON_SHA256,
        "report_recovery_v1/comparison.csv": B3_PQ64_RECOVERY_CSV_SHA256,
    }
    digests = {}
    for rel, expected in pinned.items():
        p = b3_dir / rel
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f"Pinned B3 PQ64 artifact missing or changed: {rel}")
        digests[rel] = expected
    return digests


def replay_saved_counts(scores_path: Path, out_dir: Path) -> dict:
    """Reopen the source and both A tables. Apply the published offsets without refitting."""
    conditions = _read_float_csv(out_dir / CONDITIONS_FILE, dtype={"residual_offset": np.float64})
    gains = _read_float_csv(out_dir / GAIN_FILE).set_index("target_fpir")
    rows = conditions.set_index(["target_fpir", "profile", "method"])
    expected = {(t, *key) for t in TARGETS_DESC for key in FOUR_CONDITIONS}
    if (not rows.index.is_unique or not gains.index.is_unique
            or set(rows.index) != expected or set(gains.index) != set(TARGETS_DESC)):
        raise ValueError("Incomplete or duplicate four-way A tables")

    arrays = _read_test_residuals(scores_path)
    checks = []
    for target in TARGETS_DESC:
        requested, common = _common_fp_budget(arrays[target], target)
        gain = gains.loc[target]
        if gain.requested_fp != requested or gain.common_matched_fp != common:
            raise ValueError(f"Invalid common FP budget at {target}")
        for key, tp_col in zip(FOUR_CONDITIONS, (
            "origin_const_tp", "origin_fbcc_tp", "pq64_const_tp", "pq64_fbcc_tp",
        ), strict=True):
            row = rows.loc[(target, *key)]
            arr = arrays[target][key]
            off = float(row.residual_offset)
            neg = arr["unknown_residuals"]
            pos = arr["mated_residuals"]
            fp = int(np.count_nonzero(neg >= off))
            tp = int(np.count_nonzero(arr["top_k_correct"] & (pos >= off)))
            if (len(neg) != row.unknown or len(pos) != row.registered
                    or row.requested_fp != requested or row.tie_adjusted != (requested != common)
                    or fp != common or fp != row.common_matched_fp or tp != row.tp or tp != gain[tp_col]):
                raise ValueError(f"A replay mismatch for {(target, *key)}: FP={fp}, TP={tp}")
            # A shifted boundary can yield the same counts. Require the exact first
            # representable float above the largest rejected residual as well.
            if not math.isfinite(off) or off != math.nextafter(float(neg[neg < off].max()), math.inf):
                raise ValueError(f"Noncanonical residual offset for {(target, *key)}")
            checks.append(dict(target_fpir=target, profile=key[0], method=key[1],
                               offset_hex=off.hex(), fp=fp, tp=tp))
    return dict(verified_conditions=len(checks), checks=checks)


def verify_bundle(
    out_dir: Path,
    *,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> dict:
    """Verify integrity and identities of a sealed Origin-vs-PQ64 gain analysis bundle."""
    out = Path(out_dir).resolve()
    completed = _read_json(out / "COMPLETED.json")
    manifest = _read_json(out / "bundle_manifest.json")
    if completed.get("schema") != SCHEMA or manifest.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("Unexpected Origin-vs-PQ64 bundle schema")
    if completed.get("bundle_manifest_sha256") != sha(out / "bundle_manifest.json"):
        raise ValueError("COMPLETED.json bundle_manifest_sha256 mismatch")

    expected_files = {
        "HOW_TO_READ.md",
        GAIN_FILE,
        CONDITIONS_FILE,
        "protocol_b_frozen_separate.csv",
        "c0_preservation_audit.json",
        "analysis_summary.json",
    }
    if set(manifest.get("files", {})) != expected_files:
        raise ValueError(f"Unexpected bundle_manifest files: {sorted(manifest.get('files', {}))}")
    for name, info in manifest["files"].items():
        p = out / name
        if not p.is_file() or p.stat().st_size != info["bytes"] or sha(p) != info["sha256"]:
            raise ValueError(f"Bundle integrity check failed on {name}")

    df_gain = _read_float_csv(out / GAIN_FILE)
    df_cond = _read_float_csv(out / CONDITIONS_FILE)
    df_b = _read_float_csv(out / "protocol_b_frozen_separate.csv")
    if len(df_gain) != len(TARGETS) or len(df_cond) != 4 * len(TARGETS) or len(df_b) != 4 * len(TARGETS):
        raise ValueError(f"Unexpected row counts: gain={len(df_gain)}, cond={len(df_cond)}, b={len(df_b)}")
    if not (df_gain["registered"] == expected_registered).all() or not (df_gain["unknown"] == expected_unknown).all():
        raise ValueError("Unexpected denominators in gain table")
    if not (
        (df_gain["pq64_gain_tp"] - df_gain["origin_gain_tp"]) == df_gain["pq64_minus_origin_gain_tp"]
    ).all():
        raise ValueError("Gain difference identity violated")
    if not (
        (df_cond["tp"] + df_cond["outside_top20_rank_fail"] + df_cond["inside_top20_threshold_fail"])
        == df_cond["registered"]
    ).all():
        raise ValueError("Condition failure decomposition identity violated")
    if not (df_b["warning_note"] == PROTOCOL_B_WARNING).all():
        raise ValueError("Missing Protocol B unequal-FP warning")
    return dict(
        status="verified",
        bundle=str(out),
        rows=dict(gain=len(df_gain), conditions=len(df_cond), protocol_b=len(df_b)),
    )


def run_analysis(
    b3_dir: Path,
    c0_dir: Path,
    input_dir: Path,
    data_root: Path,
    out_dir: Path,
) -> Path:
    """Run read-only B3 4-way Origin-vs-PQ64 equal-FP analysis and C0 preservation audit."""
    b3 = Path(b3_dir).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")

    source_digests = _verify_b3_sources(b3)
    meta, pop, _ = portable.load_bundle(Path(input_dir).resolve(), Path(data_root).resolve())
    verify_role_separation(pop)

    plan = _read_json(b3 / "plan.json")
    model = plan["model"]
    fixed_rows = _read_csv_rows(b3 / "fixed.csv")
    matched_rows = _read_csv_rows(b3 / "matched_fp.csv")
    matched_lookup = {
        (str(r["profile"]), round(float(r["target"]), 6), str(r["stage"])): r
        for r in matched_rows
    }

    test_pop = pop[pop.role.isin(["test_registered_probe", "test_unknown_probe"])].reset_index(drop=True)
    residuals = _read_test_residuals(b3 / SCORES_FILE, test_pop)

    context = dict(
        run_id=b3.name,
        model_id=f"{model['arm']}/{model['head']}/e{model['epoch']}/{model['weights_sha256'][:12]}",
        arm=model["arm"],
        checkpoint_epoch=int(model["epoch"]),
        input_manifest_sha256=sha(Path(input_dir).resolve() / "manifest.json"),
    )

    all_cond_rows: list[dict] = []
    all_gain_rows: list[dict] = []

    for target in TARGETS_DESC:
        t_key = round(target, 6)
        cond_rows, gain_row = compute_four_way_matched_fp(residuals[target], target_fpir=target)
        # Cross-verify Origin Constant against historical origin_cosine_roc and PQ64 against matched_fp.csv
        ref_orig_roc = matched_lookup[("origin_1024", t_key, "origin_cosine_roc")]
        if (
            gain_row["common_matched_fp"] == int(ref_orig_roc["false_positive_count"])
            and gain_row["origin_const_tp"] != int(ref_orig_roc["true_positive_count"])
        ):
            raise ValueError(f"Origin Constant disagrees with origin_cosine_roc @ {target}")
        for method, tp_val in (
            ("continuous_const", gain_row["pq64_const_tp"]),
            ("continuous_fiqa", gain_row["pq64_fbcc_tp"]),
        ):
            ref_pq = matched_lookup[("pq_1024_m64_b8", t_key, method)]
            if gain_row["common_matched_fp"] == int(ref_pq["matched_fp"]) and tp_val != int(ref_pq["tp"]):
                raise ValueError(f"PQ64 {method} disagrees with matched_fp.csv @ {target}")

        for row in cond_rows:
            row_out = dict(
                run_id=context["run_id"],
                model_id=context["model_id"],
                arm=context["arm"],
                checkpoint_epoch=context["checkpoint_epoch"],
                calibration_arm=CALIBRATION_ARM,
                **row,
                matches_origin_cosine_roc=(
                    row["tp"] == int(ref_orig_roc["true_positive_count"])
                    if (row["profile"], row["method"]) == ("origin_1024", "continuous_const")
                    else ""
                ),
                matches_two_way_pq64_matched_fp=(
                    row["tp"] == int(matched_lookup[(row["profile"], t_key, row["method"])]["tp"])
                    if row["profile"] == "pq_1024_m64_b8"
                    else ""
                ),
            )
            all_cond_rows.append(row_out)

        all_gain_rows.append(dict(
            run_id=context["run_id"],
            model_id=context["model_id"],
            calibration_arm=CALIBRATION_ARM,
            **gain_row,
        ))

    del residuals
    df_cond = pd.DataFrame(all_cond_rows)
    df_gain = pd.DataFrame(all_gain_rows)
    df_b = _build_protocol_b_separate(fixed_rows, context)
    c0_audit = audit_c0_preservation(c0_dir)

    out.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(out):
        out.mkdir(exist_ok=False)
        _write_csv(out / GAIN_FILE, df_gain)
        _write_csv(out / CONDITIONS_FILE, df_cond)
        replay = replay_saved_counts(b3 / SCORES_FILE, out)
        if sha(b3 / SCORES_FILE) != source_digests[SCORES_FILE]:
            raise ValueError("B3 scores changed during replay")
        guide = GUIDE_PATH.read_text(encoding="utf-8").replace(
            "survface_b3_origin_vs_pq64_fbcc_gain_20261219_v1", out.name
        )
        guide += """

## 6. 동일 오탐 진단 A의 재검산

점수와 결과 CSV 모두 pandas C 엔진의 `float_precision="round_trip"`으로 읽는다.
미등록은 `(score - threshold) >= residual_offset`, 등록은 Top-20에 정답이 있고
`(true_identity_score - threshold) >= residual_offset`일 때 각각 FP와 TP로 센다.
모든 연산은 float64로 수행한다. `effective_threshold_min/max`는 설명용이다.
임계값에 offset을 먼저 더하면 반올림으로 판정이 달라질 수 있다.
`analysis_summary.json`의 `protocol_a_replay`에 저장 후 검산한 정수 건수와 offset의 16진 표현이 있다.
별도 보존된 원본 점수 파일이 있어야 다시 검산할 수 있다. 이 번들은 원본을 복제하거나 삭제하지 않는다.

```powershell
py -3.11 -m research.experiments.survface_origin_pq64_gain replay --output "<이 폴더>" --b3-dir "<원본 B3 PQ64 폴더>"
```
"""
        (out / "HOW_TO_READ.md").write_text(guide, encoding="utf-8", newline="\n")
        _write_csv(out / "protocol_b_frozen_separate.csv", df_b)
        transfer.write_json(out / "c0_preservation_audit.json", c0_audit)

        primary_row = _json_safe_records(df_gain[df_gain["is_primary_target"]])[0]
        transfer.write_json(
            out / "analysis_summary.json",
            dict(
                schema=SCHEMA,
                generated_at_kst=kst_now_iso(),
                source_b3_dir=str(b3),
                source_b3_digests=source_digests,
                analysis_code_sha256=sha(Path(__file__)),
                runtime=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__),
                csv_precision=dict(engine="c", float_precision="round_trip", dtype="float64", output="%.17g"),
                protocol_a_replay=replay,
                input_manifest_sha256=context["input_manifest_sha256"],
                input_mode=meta["mode"],
                model=dict(
                    arm=model["arm"],
                    head=model["head"],
                    epoch=int(model["epoch"]),
                    classes=int(model["classes"]),
                    images=int(model["images"]),
                    parent_sha256=model["parent_sha256"],
                    training_checkpoint_sha256=model["training_checkpoint_sha256"],
                    backbone_sha256=model["weights_sha256"],
                ),
                calibration_arm=CALIBRATION_ARM,
                primary_target_fpir=PRIMARY_TARGET_FPIR,
                primary_1pct_conclusion=primary_row,
                all_targets_gain_summary=_json_safe_records(df_gain),
                c0_four_way_possible_from_preserved_files=c0_audit["four_way_equal_fp_possible_from_preserved_files"],
                c0_rerun_required_for_core_claim=c0_audit["rerun_required_for_core_claim"],
                ci_conditioning_note=CI_CONDITIONING_NOTE,
                protocol_b_warning=PROTOCOL_B_WARNING,
            ),
        )

        files_meta = {}
        total_bytes = 0
        for name in (
            "HOW_TO_READ.md",
            GAIN_FILE,
            CONDITIONS_FILE,
            "protocol_b_frozen_separate.csv",
            "c0_preservation_audit.json",
            "analysis_summary.json",
        ):
            p = out / name
            size = p.stat().st_size
            total_bytes += size
            files_meta[name] = dict(sha256=sha(p), bytes=size, approximate_tokens=size // 3)
        transfer.write_json(
            out / "bundle_manifest.json",
            dict(
                schema=BUNDLE_SCHEMA,
                generated_at_kst=kst_now_iso(),
                token_estimate="UTF-8 bytes // 3 per file",
                total_bytes=total_bytes,
                approximate_total_tokens=total_bytes // 3,
                recommended_upload_order=UPLOAD_ORDER,
                files=files_meta,
            ),
        )
        transfer.write_json(
            out / "COMPLETED.json",
            dict(
                schema=SCHEMA,
                status="completed",
                completed_at_kst=kst_now_iso(),
                bundle_manifest_sha256=sha(out / "bundle_manifest.json"),
                rows=dict(gain=len(df_gain), conditions=len(df_cond), protocol_b=len(df_b)),
                source_dirs_unmodified=True,
            ),
        )
        verify_bundle(out)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Four-way equal-FP Origin vs PQ64 FBCC gain comparison on saved B3 E10 scores."
    )
    parser.add_argument("phase", choices=("run", "verify", "replay"))
    parser.add_argument("--b3-dir", type=Path, default=DEFAULT_B3_PQ64_DIR)
    parser.add_argument("--c0-dir", type=Path, default=DEFAULT_C0_DIR)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    if args.phase == "run":
        out = run_analysis(args.b3_dir, args.c0_dir, args.input_dir, args.data_root, args.output)
        print(json.dumps(verify_bundle(out), ensure_ascii=False, indent=2))
    else:
        result = verify_bundle(args.output)
        if args.phase == "replay":
            scores = args.b3_dir / SCORES_FILE
            if sha(scores) != B3_PQ64_SCORES_SHA256:
                raise ValueError("Unexpected B3 PQ64 score file")
            replay = replay_saved_counts(scores, args.output)
            if replay != _read_json(args.output / "analysis_summary.json").get("protocol_a_replay"):
                raise ValueError("Saved Protocol A replay evidence differs")
            result["protocol_a_replay"] = replay
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
