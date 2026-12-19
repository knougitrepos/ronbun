"""SurvFace B3 E10 PQ64 saved-score failure analysis and AdaFace C0 E40 raw_full744 contrast runner.

This module intentionally stays separate from ``research.experiments.reproduce_survface_b3``
so the pinned B3 reproduction contract and completed artifacts remain completely untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys

import cv2
import faiss
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from research.experiments import facex_clean_v3_transfer as transfer
from research.experiments import facex_direction_calibration as calibration
from research.experiments import survface_b3_inputs as portable
from research.experiments.facex_direction_study import cut
from research.experiments.reproduce_survface_b3 import verify_role_separation
from research.experiments.survface_b3_inputs import ROLES, check
from research.experiments.survface_b3_metrics import METHODS, TARGETS, evaluate_with_models, scored
from research.experiments.survface_b3_provenance import (
    capture_sources,
    collect_runtime_environment,
    kst_now_iso,
    verify_sources,
)
from research.experiments.survface_b3_table import (
    EXPECTED,
    PROTOCOL_A_CI_OMISSION_REASON,
    PROTOCOL_B_CI_METHOD,
)
from research.runtime.hashing import canonical_sha256, sha256_file as sha
from research.runtime.storage import artifact_lock

# ---------------------------------------------------------------------------
# Pinned lineage & historical artifact digests (verified on disk)
# ---------------------------------------------------------------------------

PARENT_SHA256 = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
ROLES_SHA256 = ROLES  # be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c
ROSTER_SHA256 = "7d71e1168ec718223850c30f47002ca9d22d893510aea98464d400fcbf90a5d8"
CONTROLS_CODE_SHA256 = "5e4024c993e7d00fed8feaa76fc5956d4cfbc559edf1d68429730ea9970aaeb1"

C0_ARM = "C0_clean_v3_40ep"
C0_HEAD = "adaface"
C0_EPOCH = 40
C0_CONFIG = ["resize_only", 0.0001, False]
C0_EXPORT_JSON_SHA256 = "7ccfec07ca34a35f1edc8219dd350e62c7ec8f1187f97c6e851f0ceccc9bae65"
C0_WEIGHTS_SHA256 = "af00e9fd734f39f312f13dae47b3b0f8618d8845da7d037b124b70e7beced1f6"
C0_TRAINING_PLAN_SHA256 = "7f924e6d40521cb2e5e1a78a7ab76bd7ad3068b0002b3350ce79517b07a6b50b"
C0_TRAINING_CHECKPOINT_SHA256 = "4d5ef92d1f20720e09bd5f4dbb27eb043b14c7ca7b7198b9fa98c50762054a4e"

B3_PQ64_PLAN_SHA256 = "088c62b94b4b4325443027e28dc1125c6093d8af1885efa7b29f06c86f68546e"
B3_PQ64_FIXED_SHA256 = "b2228432ef968e3edf2ba766c564c4d169f671ee93ae6c8f1dbccd5f06fd2649"
B3_PQ64_MATCHED_SHA256 = "0e3a6a516e4cbcaa55da4240949fecf57fb9d93dc0dc4afe7ba7c7418dab9aaa"
B3_PQ64_SCORES_SHA256 = "28dcbd112020f55e5cf19126a15c34310df9dd08ad4fd23558ab23b0fa255f17"
B3_PQ64_CODEC_SHA256 = "bb5a35c77b35e4452706ec085febf7b1da920d6d1ecc57594ddfea2a818f3662"
B3_PQ64_RECOVERY_JSON_SHA256 = "0ef08505fc4bbefa184fc845bc672c03adcf5e0997fc251db9334d76507f6efc"
B3_PQ64_RECOVERY_CSV_SHA256 = "d9cfb6c471553d0960387b3d804cf6aa317ca9af4e5127c61841d5218cb35326"

CONTRAST_PROFILES = {
    "origin_1024": "cosine",
    "pq_1024_m64_b8": "negative_squared_l2_adc",
}
TARGETS_DESC = (0.20, 0.10, 0.05, 0.01)
PRIMARY_TARGET_FPIR = 0.01
CALIBRATION_ARM = "raw_full744"
DECOMPOSITION_FRAMING = "observational_accounting_identity_not_causal"
NON_CAUSAL_NOTE = (
    "registered = tp + outside_top20_rank_fail + inside_top20_threshold_fail is an observational "
    "count identity on saved test queries; it does not prove causal attribution of compression loss."
)

ANALYSIS_SCHEMA = "survface-b3-pq64-failure-analysis-v1"
C0_RUN_SCHEMA = "survface-c0-4255-pq64-contrast-v1"
C0_BUNDLE_SCHEMA = "survface-c0-4255-pq64-bundle-manifest-v1"
ANALYSIS_BUNDLE_SCHEMA = "survface-b3-pq64-analysis-bundle-manifest-v1"

RONBUN_ROOT = Path(__file__).resolve().parents[2]
GUIDE_PATH = Path(__file__).resolve().with_name("survface_c0_pq64_contrast_GUIDE.md")

RESULTS_ROOT = Path(os.getenv("RONBUN_RESULTS_ROOT", "F:/ronbun_results/facex_workflow"))
DEFAULT_INPUTS = RESULTS_ROOT / "reproduction/survface_v1"
DEFAULT_B3_PQ64_DIR = RESULTS_ROOT / "derived/stage3_fbcc_pq64_b3e10_v1"
DEFAULT_B3_ANALYSIS_OUT = RESULTS_ROOT / "derived/survface_b3_pq64_failure_analysis_20261219_v1"
DEFAULT_C0_OUTPUT = RESULTS_ROOT / "derived/stage3_fbcc_pq64_c0e40_v1"
DEFAULT_C0_EXPORT = Path(
    "F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/"
    "clean-v3-controls-s8972-v1/exports/C0_clean_v3_40ep/adaface"
)
DEFAULT_FACEX_ROOT = Path("F:/FaceX-Zoo")
DEFAULT_DATA_ROOT = Path(os.getenv("FACE_DATASET_ROOT", "F:/face_datasets"))

C0_TRACKED_RELPATHS = (
    "research/experiments/survface_c0_pq64_contrast.py",
    "research/experiments/survface_b3_inputs.py",
    "research/experiments/survface_b3_metrics.py",
    "research/experiments/survface_b3_provenance.py",
    "research/experiments/survface_b3_table.py",
    "research/experiments/reproduce_survface_b3.py",
    "research/experiments/facex_clean_v3_transfer.py",
    "research/experiments/facex_direction_calibration.py",
    "research/experiments/facex_direction_study.py",
    "research/experiments/facex_inputs.py",
    "research/experiments/facex_workflow.py",
    "research/embeddings/pytorch/facex_backbone.py",
    "research/compression/profiles.py",
    "research/fiqa/cr_fiqa.py",
    "research/calibration/continuous.py",
    "research/calibration/conditional.py",
    "research/calibration/rejection.py",
    "research/evaluation/cluster_bootstrap.py",
    "research/evaluation/lfw_verification.py",
    "research/runtime/hashing.py",
    "research/runtime/storage.py",
)

PROTOCOL_A_COLUMNS = [
    "run_id",
    "model_id",
    "arm",
    "checkpoint_epoch",
    "parent_sha256",
    "training_checkpoint_sha256",
    "backbone_sha256",
    "input_manifest_sha256",
    "profile",
    "score_space",
    "protocol",
    "method",
    "target_fpir",
    "is_primary_target",
    "requested_fp",
    "fp",
    "actual_fpir",
    "tie_adjusted",
    "registered",
    "unknown",
    "top20_count",
    "top20_rate",
    "tp",
    "tpir_at_20",
    "outside_top20_rank_fail",
    "inside_top20_threshold_fail",
    "delta_tp_vs_const",
    "delta_tpir_vs_const",
    "residual_offset",
    "threshold_min",
    "threshold_max",
    "threshold_policy",
    "threshold_reference",
    "ci_method",
    "ci_omission_reason",
    "decomposition_framing",
]

PROTOCOL_B_COLUMNS = [
    "run_id",
    "model_id",
    "arm",
    "checkpoint_epoch",
    "parent_sha256",
    "training_checkpoint_sha256",
    "backbone_sha256",
    "input_manifest_sha256",
    "profile",
    "score_space",
    "protocol",
    "method",
    "target_fpir",
    "is_primary_target",
    "fp",
    "actual_fpir",
    "target_met",
    "registered",
    "unknown",
    "top20_count",
    "top20_rate",
    "tp",
    "tpir_at_20",
    "outside_top20_rank_fail",
    "inside_top20_threshold_fail",
    "delta_tp_vs_const",
    "delta_tpir_vs_const",
    "tpir_ci_low",
    "tpir_ci_high",
    "delta_vs_const_ci_low",
    "delta_vs_const_ci_high",
    "tpir_ci_method",
    "threshold_min",
    "threshold_max",
    "threshold_policy",
    "threshold_reference",
    "decomposition_framing",
]

FPIR_1PCT_COLUMNS = [
    "run_id",
    "model_id",
    "arm",
    "checkpoint_epoch",
    "profile",
    "score_space",
    "protocol",
    "method",
    "target_fpir",
    "requested_fp",
    "fp",
    "actual_fpir",
    "target_met_or_diagnostic",
    "registered",
    "unknown",
    "tp",
    "tpir_at_20",
    "top20_count",
    "top20_rate",
    "outside_top20_rank_fail",
    "outside_top20_rank_fail_rate",
    "inside_top20_threshold_fail",
    "inside_top20_threshold_fail_rate",
    "inside_top20_threshold_pass_share",
    "delta_tp_vs_const",
    "both_tp_with_const",
    "fbcc_only_tp_vs_const",
    "const_only_tp_vs_fbcc",
    "tp_fiqa_median",
    "inside_top20_threshold_fail_fiqa_median",
    "outside_top20_rank_fail_fiqa_median",
    "decomposition_framing",
]

ANALYSIS_UPLOAD_ORDER = [
    "HOW_TO_READ.md",
    "analysis_summary.json",
    "fpir_1pct_failure_decomposition.csv",
    "protocol_a_matched_fp.csv",
    "protocol_b_frozen.csv",
    "bundle_manifest.json",
]

C0_SUMMARY_UPLOAD_ORDER = [
    "HOW_TO_READ.md",
    "experiment_summary.json",
    "fpir_1pct_failure_decomposition.csv",
    "protocol_a_matched_fp.csv",
    "protocol_b_frozen.csv",
    "validation_summary.json",
    "provenance.json",
]


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_csv_bytes(frame))


def _read_csv_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed row in {path.name}")
    return rows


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
        if isinstance(val, bool):
            raise ValueError(f"Unexpected bool for integer field {key}")
        num = float(val)
        if not num.is_integer():
            raise ValueError(f"Non-integer value for {key}: {val}")
        return int(num)
    return None


def _req_int(row: dict, *keys: str) -> int:
    val = _opt_int(row, *keys)
    if val is None:
        raise ValueError(f"Missing required integer count: {keys}")
    return val


def _median_or_nan(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.median(arr))


def _estimate_tokens(byte_count: int) -> int:
    return int(byte_count) // 3


def _json_safe_records(frame: pd.DataFrame) -> list[dict]:
    records = []
    for row in frame.to_dict("records"):
        cleaned = {}
        for k, v in row.items():
            if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                cleaned[k] = None
            elif isinstance(v, np.generic):
                cleaned[k] = v.item()
            else:
                cleaned[k] = v
        records.append(cleaned)
    return records


# ---------------------------------------------------------------------------
# C0 E40 export contract verification
# ---------------------------------------------------------------------------

def check_c0_export(export_dir: Path) -> dict:
    """Verify the pinned 4,255-ID AdaFace C0 E40 export and block 3,487/5,319/B3 models."""
    export = Path(export_dir).resolve()
    completed_file = export / "COMPLETED"
    export_json = export / "export.json"
    backbone = export / "backbone.pt"
    if not (completed_file.is_file() and export_json.is_file() and backbone.is_file()):
        raise FileNotFoundError(f"Incomplete C0 export directory: {export}")
    sealed_digest = completed_file.read_text(encoding="utf-8").strip()
    if sealed_digest != C0_EXPORT_JSON_SHA256:
        raise ValueError("C0 COMPLETED seal does not match pinned AdaFace C0 E40 export.json SHA-256")
    check(export_json, C0_EXPORT_JSON_SHA256)
    meta = _read_json(export_json)
    expected_fields = {
        "status": "completed",
        "role": "calibration_study",
        "head": C0_HEAD,
        "arm": C0_ARM,
        "epoch": C0_EPOCH,
        "classes": 4255,
        "images": 176205,
        "feat_dim": 1024,
        "seed": 8972,
        "parent_sha256": PARENT_SHA256,
        "roles_sha256": ROLES_SHA256,
        "train_roster_sha256": ROSTER_SHA256,
        "config": C0_CONFIG,
        "weights_sha256": C0_WEIGHTS_SHA256,
        "training_plan_sha256": C0_TRAINING_PLAN_SHA256,
        "training_checkpoint_sha256": C0_TRAINING_CHECKPOINT_SHA256,
    }
    for key, expected in expected_fields.items():
        if meta.get(key) != expected:
            raise ValueError(
                f"C0 export contract mismatch on '{key}': got {meta.get(key)!r}, expected {expected!r}"
            )
    check(backbone, C0_WEIGHTS_SHA256)
    return dict(meta, path=str(export), export_manifest_sha256=C0_EXPORT_JSON_SHA256)


# ---------------------------------------------------------------------------
# Separated Protocol A / Protocol B / 1% Failure Decomposition table builder
# ---------------------------------------------------------------------------

def _validate_contrast_grid(records: list[dict], *, diagnostic: bool) -> None:
    seen = set()
    for row in records:
        profile = str(row["profile"])
        stage = str(row["stage"])
        target = float(row["target"])
        if profile not in CONTRAST_PROFILES:
            raise ValueError(f"Unexpected profile: {profile}")
        if not any(math.isclose(target, t, abs_tol=1e-12) for t in TARGETS):
            raise ValueError(f"Unexpected target FPIR: {target}")
        if row.get("score_space") != CONTRAST_PROFILES[profile]:
            raise ValueError(f"Score space mismatch for {profile}: {row.get('score_space')}")
        if row.get("calibration_arm", CALIBRATION_ARM) != CALIBRATION_ARM:
            raise ValueError(f"Unexpected calibration_arm: {row.get('calibration_arm')}")
        allowed = (
            ("origin_cosine_roc",) if profile == "origin_1024" else METHODS
        ) if diagnostic else ("0-A", "0-B", "global_safe", *METHODS)
        key = (profile, round(target, 6), stage)
        if stage not in allowed or key in seen:
            raise ValueError(f"Unexpected or duplicate operating point: {key}")
        seen.add(key)
    required = {
        (p, round(t, 6), m)
        for p in CONTRAST_PROFILES
        for t in TARGETS
        for m in (("origin_cosine_roc",) if diagnostic and p == "origin_1024" else METHODS)
    }
    if not required <= seen:
        raise ValueError(f"Missing operating points: {sorted(required - seen)}")


def build_separated_tables(
    fixed: list[dict],
    matched: list[dict],
    *,
    context: dict,
    per_probe_stats: dict | None = None,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build separated Protocol A (12 rows), Protocol B (16 rows), and 1% failure decomposition (7 rows)."""
    _validate_contrast_grid(fixed, diagnostic=False)
    _validate_contrast_grid(matched, diagnostic=True)

    pos = int(expected_registered)
    neg = int(expected_unknown)
    probe_stats = per_probe_stats or {}

    base_ctx = dict(
        run_id=str(context.get("run_id", "")),
        model_id=str(context.get("model_id", "")),
        arm=str(context.get("arm", "")),
        checkpoint_epoch=int(context["checkpoint_epoch"]),
        parent_sha256=str(context.get("parent_sha256", "")),
        training_checkpoint_sha256=str(context.get("training_checkpoint_sha256", "")),
        backbone_sha256=str(context.get("backbone_sha256", "")),
        input_manifest_sha256=str(context.get("input_manifest_sha256", "")),
    )

    profile_rank_fail: dict[str, int] = {}
    for profile in ("origin_1024", "pq_1024_m64_b8"):
        p_fixed = [r for r in fixed if r["profile"] == profile and r["stage"] in METHODS]
        rfs = {_req_int(r, "rank_fail") for r in p_fixed}
        if len(rfs) != 1:
            raise ValueError(f"Inconsistent rank_fail across rows for profile {profile}: {rfs}")
        rf = rfs.pop()
        if not (0 <= rf <= pos):
            raise ValueError(f"Invalid rank_fail for profile {profile}: {rf}")
        profile_rank_fail[profile] = rf

    rows_a: list[dict] = []
    rows_b: list[dict] = []

    for profile in ("origin_1024", "pq_1024_m64_b8"):
        origin = profile == "origin_1024"
        space = CONTRAST_PROFILES[profile]
        rf = profile_rank_fail[profile]
        top20 = pos - rf

        for target in TARGETS_DESC:
            is_primary = math.isclose(target, PRIMARY_TARGET_FPIR, abs_tol=1e-12)
            req_fp = int(neg * target)
            a_group = [
                r for r in matched
                if r["profile"] == profile and math.isclose(float(r["target"]), target, abs_tol=1e-12)
            ]
            b_group = [
                r for r in fixed
                if r["profile"] == profile
                and math.isclose(float(r["target"]), target, abs_tol=1e-12)
                and r["stage"] in METHODS
            ]
            if len(a_group) != (1 if origin else 2) or len(b_group) != 2:
                raise ValueError(f"Incomplete operating point for {profile} @ {target}")

            b_by_stage = {str(r["stage"]): r for r in b_group}
            a_by_stage = {str(r["stage"]): r for r in a_group}

            # --- Protocol A rows ---
            a_stages = ("origin_cosine_roc",) if origin else METHODS
            a_const_tp = (
                _req_int(a_by_stage["continuous_const"], "tp", "true_positive_count")
                if not origin
                else None
            )
            a_fps = []
            for stage in a_stages:
                r = a_by_stage[stage]
                tp = _req_int(r, "tp", "true_positive_count")
                fp = _req_int(r, "fp", "false_positive_count") if origin else _req_int(r, "matched_fp")
                a_fps.append(fp)
                row_rf = _opt_int(r, "rank_failure_count", "rank_fail")
                if row_rf is not None and row_rf != rf:
                    raise ValueError(f"Protocol A rank_fail mismatch for {profile} {stage} @ {target}")
                tf = top20 - tp
                row_tf = _opt_int(r, "threshold_failure_count", "threshold_fail")
                if row_tf is not None and row_tf != tf:
                    raise ValueError(f"Protocol A threshold_fail mismatch for {profile} {stage} @ {target}")
                if not (0 <= tp <= top20 <= pos and 0 <= fp <= neg) or tp + rf + tf != pos:
                    raise ValueError("Protocol A failure decomposition identity violated")

                if origin:
                    offset = float("nan")
                    t_min = _opt_float(r, "threshold_min", "threshold")
                    t_max = _opt_float(r, "threshold_max", "threshold")
                    t_policy = "in_sample_test_roc_same_fp_diagnostic"
                    t_ref = (
                        f"in_sample_test_roc_cutoff={t_min:.17g}"
                        if math.isfinite(t_min)
                        else "in_sample_test_roc_cutoff(not_recorded_in_historical_matched_fp_csv)"
                    )
                    delta_tp = float("nan")
                    delta_tpir = float("nan")
                else:
                    offset = _opt_float(r, "residual_offset")
                    if not math.isfinite(offset):
                        raise ValueError(f"Missing residual_offset for {profile} {stage} @ {target}")
                    t_min = _opt_float(r, "threshold_min")
                    t_max = _opt_float(r, "threshold_max")
                    if not math.isfinite(t_min) and stage in b_by_stage:
                        b_min = _opt_float(b_by_stage[stage], "threshold_min")
                        b_max = _opt_float(b_by_stage[stage], "threshold_max")
                        if math.isfinite(b_min) and math.isfinite(b_max):
                            t_min = b_min + offset
                            t_max = b_max + offset
                    t_policy = "in_sample_test_matched_fp_residual_diagnostic"
                    uid = str(r.get("threshold_model_uid") or "")
                    t_ref = (
                        f"model_uid={uid};residual_offset={offset:.17g}"
                        if uid
                        else f"frozen_model_plus_residual_offset={offset:.17g}"
                    )
                    delta_tp = int(tp - a_const_tp)
                    delta_tpir = delta_tp / pos

                rows_a.append(dict(
                    **base_ctx,
                    profile=profile,
                    score_space=space,
                    protocol="A_matched_fp_diagnostic",
                    method=stage,
                    target_fpir=target,
                    is_primary_target=is_primary,
                    requested_fp=req_fp,
                    fp=fp,
                    actual_fpir=fp / neg,
                    tie_adjusted=bool(fp != req_fp),
                    registered=pos,
                    unknown=neg,
                    top20_count=top20,
                    top20_rate=top20 / pos,
                    tp=tp,
                    tpir_at_20=tp / pos,
                    outside_top20_rank_fail=rf,
                    inside_top20_threshold_fail=tf,
                    delta_tp_vs_const=delta_tp,
                    delta_tpir_vs_const=delta_tpir,
                    residual_offset=offset,
                    threshold_min=t_min,
                    threshold_max=t_max,
                    threshold_policy=t_policy,
                    threshold_reference=t_ref,
                    ci_method="not_computed",
                    ci_omission_reason=PROTOCOL_A_CI_OMISSION_REASON,
                    decomposition_framing=DECOMPOSITION_FRAMING,
                ))
            if not origin and len(set(a_fps)) != 1:
                raise ValueError(f"Protocol A matched FP counts differ across PQ64 methods @ {target}: {a_fps}")

            # --- Protocol B rows ---
            b_const_tp = _req_int(b_by_stage["continuous_const"], "tp", "true_positive_count")
            for stage in METHODS:
                r = b_by_stage[stage]
                tp = _req_int(r, "tp", "true_positive_count")
                fp = _req_int(r, "fp", "false_positive_count")
                tf = top20 - tp
                row_tf = _opt_int(r, "threshold_fail")
                if row_tf is not None and row_tf != tf:
                    raise ValueError(f"Protocol B threshold_fail mismatch for {profile} {stage} @ {target}")
                if not (0 <= tp <= top20 <= pos and 0 <= fp <= neg) or tp + rf + tf != pos:
                    raise ValueError("Protocol B failure decomposition identity violated")
                actual_fpir = fp / neg
                target_met = actual_fpir <= target
                raw_met = r.get("target_met")
                if raw_met not in (None, "") and str(raw_met).lower() != str(target_met).lower():
                    raise ValueError(f"Protocol B target_met mismatch for {profile} {stage} @ {target}")

                ci_lo = _opt_float(r, "tp_ci_low", "tpir_ci_low")
                ci_hi = _opt_float(r, "tp_ci_high", "tpir_ci_high")
                d_lo = _opt_float(r, "delta_vs_const_low", "delta_vs_const_ci_low")
                d_hi = _opt_float(r, "delta_vs_const_high", "delta_vs_const_ci_high")
                if not (0.0 <= ci_lo <= ci_hi <= 1.0 and -1.0 <= d_lo <= d_hi <= 1.0):
                    raise ValueError(f"Invalid Protocol B cluster bootstrap CI for {profile} {stage} @ {target}")
                if stage == "continuous_const" and (d_lo != 0.0 or d_hi != 0.0):
                    raise ValueError("Protocol B continuous_const must have zero paired delta CI")
                t_min = _opt_float(r, "threshold_min")
                t_max = _opt_float(r, "threshold_max")
                if not (math.isfinite(t_min) and math.isfinite(t_max) and t_min <= t_max):
                    raise ValueError(f"Invalid Protocol B threshold range for {profile} {stage} @ {target}")
                if stage == "continuous_const" and not math.isclose(t_min, t_max, abs_tol=1e-15):
                    raise ValueError("Protocol B continuous_const threshold varies across probes")

                uid = str(r.get("threshold_model_uid") or "")
                if uid:
                    t_ref = f"model_uid={uid}"
                elif math.isclose(t_min, t_max, abs_tol=1e-15):
                    t_ref = f"constant_tau={t_min:.17g}"
                else:
                    t_ref = f"fiqa_conditional_tau_range=[{t_min:.17g},{t_max:.17g}]"
                delta_tp = int(tp - b_const_tp)
                rows_b.append(dict(
                    **base_ctx,
                    profile=profile,
                    score_space=space,
                    protocol="B_frozen",
                    method=stage,
                    target_fpir=target,
                    is_primary_target=is_primary,
                    fp=fp,
                    actual_fpir=actual_fpir,
                    target_met=target_met,
                    registered=pos,
                    unknown=neg,
                    top20_count=top20,
                    top20_rate=top20 / pos,
                    tp=tp,
                    tpir_at_20=tp / pos,
                    outside_top20_rank_fail=rf,
                    inside_top20_threshold_fail=tf,
                    delta_tp_vs_const=delta_tp,
                    delta_tpir_vs_const=delta_tp / pos,
                    tpir_ci_low=ci_lo,
                    tpir_ci_high=ci_hi,
                    delta_vs_const_ci_low=d_lo,
                    delta_vs_const_ci_high=d_hi,
                    tpir_ci_method=PROTOCOL_B_CI_METHOD,
                    threshold_min=t_min,
                    threshold_max=t_max,
                    threshold_policy=(
                        f"calibration_fit_744_plus_empirical_safety_320_frozen_{stage}_no_formal_conformal"
                    ),
                    threshold_reference=t_ref,
                    decomposition_framing=DECOMPOSITION_FRAMING,
                ))

    df_a = pd.DataFrame(rows_a, columns=PROTOCOL_A_COLUMNS)
    df_b = pd.DataFrame(rows_b, columns=PROTOCOL_B_COLUMNS)
    if len(df_a) != 12 or len(df_b) != 16:
        raise ValueError(f"Unexpected separated table sizes: A={len(df_a)}, B={len(df_b)}")

    # --- 1% Primary Operating Point Failure Decomposition Table (7 rows) ---
    rows_1pct: list[dict] = []
    for row in rows_a:
        if not row["is_primary_target"]:
            continue
        key = (row["profile"], "A_matched_fp_diagnostic", row["method"])
        extra = probe_stats.get(key, {})
        top20 = int(row["top20_count"])
        rows_1pct.append(dict(
            run_id=row["run_id"],
            model_id=row["model_id"],
            arm=row["arm"],
            checkpoint_epoch=row["checkpoint_epoch"],
            profile=row["profile"],
            score_space=row["score_space"],
            protocol=row["protocol"],
            method=row["method"],
            target_fpir=row["target_fpir"],
            requested_fp=row["requested_fp"],
            fp=row["fp"],
            actual_fpir=row["actual_fpir"],
            target_met_or_diagnostic="diagnostic_only_in_sample",
            registered=row["registered"],
            unknown=row["unknown"],
            tp=row["tp"],
            tpir_at_20=row["tpir_at_20"],
            top20_count=top20,
            top20_rate=row["top20_rate"],
            outside_top20_rank_fail=row["outside_top20_rank_fail"],
            outside_top20_rank_fail_rate=row["outside_top20_rank_fail"] / pos,
            inside_top20_threshold_fail=row["inside_top20_threshold_fail"],
            inside_top20_threshold_fail_rate=row["inside_top20_threshold_fail"] / pos,
            inside_top20_threshold_pass_share=(row["tp"] / top20) if top20 > 0 else float("nan"),
            delta_tp_vs_const=row["delta_tp_vs_const"],
            both_tp_with_const=extra.get("both_tp_with_const", float("nan")),
            fbcc_only_tp_vs_const=extra.get("fbcc_only_tp_vs_const", float("nan")),
            const_only_tp_vs_fbcc=extra.get("const_only_tp_vs_fbcc", float("nan")),
            tp_fiqa_median=extra.get("tp_fiqa_median", float("nan")),
            inside_top20_threshold_fail_fiqa_median=extra.get(
                "inside_top20_threshold_fail_fiqa_median", float("nan")
            ),
            outside_top20_rank_fail_fiqa_median=extra.get("outside_top20_rank_fail_fiqa_median", float("nan")),
            decomposition_framing=DECOMPOSITION_FRAMING,
        ))
    for row in rows_b:
        if not row["is_primary_target"]:
            continue
        key = (row["profile"], "B_frozen", row["method"])
        extra = probe_stats.get(key, {})
        top20 = int(row["top20_count"])
        rows_1pct.append(dict(
            run_id=row["run_id"],
            model_id=row["model_id"],
            arm=row["arm"],
            checkpoint_epoch=row["checkpoint_epoch"],
            profile=row["profile"],
            score_space=row["score_space"],
            protocol=row["protocol"],
            method=row["method"],
            target_fpir=row["target_fpir"],
            requested_fp=int(neg * PRIMARY_TARGET_FPIR),
            fp=row["fp"],
            actual_fpir=row["actual_fpir"],
            target_met_or_diagnostic="met" if row["target_met"] else "exceeded",
            registered=row["registered"],
            unknown=row["unknown"],
            tp=row["tp"],
            tpir_at_20=row["tpir_at_20"],
            top20_count=top20,
            top20_rate=row["top20_rate"],
            outside_top20_rank_fail=row["outside_top20_rank_fail"],
            outside_top20_rank_fail_rate=row["outside_top20_rank_fail"] / pos,
            inside_top20_threshold_fail=row["inside_top20_threshold_fail"],
            inside_top20_threshold_fail_rate=row["inside_top20_threshold_fail"] / pos,
            inside_top20_threshold_pass_share=(row["tp"] / top20) if top20 > 0 else float("nan"),
            delta_tp_vs_const=row["delta_tp_vs_const"],
            both_tp_with_const=extra.get("both_tp_with_const", float("nan")),
            fbcc_only_tp_vs_const=extra.get("fbcc_only_tp_vs_const", float("nan")),
            const_only_tp_vs_fbcc=extra.get("const_only_tp_vs_fbcc", float("nan")),
            tp_fiqa_median=extra.get("tp_fiqa_median", float("nan")),
            inside_top20_threshold_fail_fiqa_median=extra.get(
                "inside_top20_threshold_fail_fiqa_median", float("nan")
            ),
            outside_top20_rank_fail_fiqa_median=extra.get("outside_top20_rank_fail_fiqa_median", float("nan")),
            decomposition_framing=DECOMPOSITION_FRAMING,
        ))
    df_1pct = pd.DataFrame(rows_1pct, columns=FPIR_1PCT_COLUMNS)
    if len(df_1pct) != 7:
        raise ValueError(f"Expected 7 rows in 1% failure decomposition table, got {len(df_1pct)}")
    return df_a, df_b, df_1pct


def _group_fiqa_medians(fiqa: np.ndarray, top_k_correct: np.ndarray, tp_mask: np.ndarray) -> dict:
    return dict(
        tp_fiqa_median=_median_or_nan(fiqa[tp_mask]),
        inside_top20_threshold_fail_fiqa_median=_median_or_nan(fiqa[top_k_correct & (~tp_mask)]),
        outside_top20_rank_fail_fiqa_median=_median_or_nan(fiqa[~top_k_correct]),
    )


def _paired_tp_stats(const_tp: np.ndarray, other_tp: np.ndarray) -> dict:
    return dict(
        both_tp_with_const=int((const_tp & other_tp).sum()),
        fbcc_only_tp_vs_const=int((other_tp & (~const_tp)).sum()),
        const_only_tp_vs_fbcc=int((const_tp & (~other_tp)).sum()),
    )


# ---------------------------------------------------------------------------
# Subcommand 1: analyze-b3-pq64 (read-only verification of saved B3 PQ64 scores)
# ---------------------------------------------------------------------------

def _verify_b3_pq64_sources(b3_dir: Path, *, check_pinned_digests: bool = True) -> dict:
    required_files = {
        "plan.json": B3_PQ64_PLAN_SHA256,
        "fixed.csv": B3_PQ64_FIXED_SHA256,
        "matched_fp.csv": B3_PQ64_MATCHED_SHA256,
        "safety_and_test_scores.csv.gz": B3_PQ64_SCORES_SHA256,
        "codecs/pq_1024_m64_b8.joblib": B3_PQ64_CODEC_SHA256,
        "report_recovery_v1/REPORT_RECOVERED.json": B3_PQ64_RECOVERY_JSON_SHA256,
        "report_recovery_v1/comparison.csv": B3_PQ64_RECOVERY_CSV_SHA256,
    }
    digests = {}
    for rel, expected_digest in required_files.items():
        path = b3_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing required B3 PQ64 artifact: {path}")
        actual = sha(path)
        if check_pinned_digests and actual != expected_digest:
            raise ValueError(f"B3 PQ64 artifact SHA-256 mismatch on {rel}: {actual} != {expected_digest}")
        digests[rel] = actual
    recovery = _read_json(b3_dir / "report_recovery_v1/REPORT_RECOVERED.json")
    for rel, rec_sha in recovery.get("source_files", {}).items():
        if rel in digests and digests[rel] != rec_sha:
            raise ValueError(f"REPORT_RECOVERED.json source hash mismatch on {rel}")
    return digests


def _recompute_b3_per_probe(
    scores_path: Path,
    fixed_rows: list[dict],
    matched_rows: list[dict],
    pop: pd.DataFrame,
    *,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> tuple[dict, dict]:
    """Recompute every Protocol A & B count from saved per-probe scores using residual-space A cutoffs."""
    test_pop = pop[pop.role.isin(["test_registered_probe", "test_unknown_probe"])].reset_index(drop=True)
    expected_test_ids = test_pop.image_id.tolist()
    expected_test_roles = test_pop.role.tolist()
    expected_test_identities = test_pop.identity_id.tolist()
    expected_total = int(expected_registered + expected_unknown)
    if len(test_pop) != expected_total:
        raise ValueError(f"Test population size mismatch: {len(test_pop)} != {expected_total}")

    fixed_lookup = {
        (str(r["profile"]), round(float(r["target"]), 6), str(r["stage"])): r
        for r in fixed_rows
        if r["stage"] in METHODS
    }
    matched_lookup = {
        (str(r["profile"]), round(float(r["target"]), 6), str(r["stage"])): r
        for r in matched_rows
    }

    usecols = [
        "sample_id",
        "identity_id",
        "role",
        "score",
        "is_mated",
        "top_k_correct",
        "true_identity_score",
        "fiqa_score",
        "profile",
        "target",
        "stage",
        "threshold",
    ]
    df = pd.read_csv(
        scores_path,
        usecols=usecols,
        dtype={
            "sample_id": str,
            "identity_id": str,
            "role": str,
            "profile": str,
            "stage": str,
        },
        keep_default_na=False,
    )
    df = df[df["role"].isin(["test_registered_probe", "test_unknown_probe"])].copy()
    df["score"] = pd.to_numeric(df["score"], errors="raise")
    df["true_identity_score"] = pd.to_numeric(df["true_identity_score"], errors="coerce")
    df["fiqa_score"] = pd.to_numeric(df["fiqa_score"], errors="raise")
    df["target"] = pd.to_numeric(df["target"], errors="raise")
    df["threshold"] = pd.to_numeric(df["threshold"], errors="raise")
    df["is_mated"] = df["is_mated"].astype(str).str.lower().eq("true")
    df["top_k_correct"] = df["top_k_correct"].astype(str).str.lower().eq("true")

    per_probe_1pct_stats: dict = {}
    checked_groups = 0
    origin_a_verified = 0
    pq_a_verified = 0

    for profile in ("origin_1024", "pq_1024_m64_b8"):
        for target in TARGETS_DESC:
            t_key = round(target, 6)
            is_primary = math.isclose(target, PRIMARY_TARGET_FPIR, abs_tol=1e-12)
            stage_b_tp_masks: dict[str, np.ndarray] = {}
            pq_residuals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            mated_fiqa_ref: np.ndarray | None = None
            mated_topk_ref: np.ndarray | None = None

            for stage in METHODS:
                sub = df[
                    df["profile"].eq(profile)
                    & np.isclose(df["target"].to_numpy(), target, atol=1e-12)
                    & df["stage"].eq(stage)
                ]
                if len(sub) != expected_total:
                    raise ValueError(
                        f"Unexpected saved test score row count for {(profile, target, stage)}: {len(sub)}"
                    )
                if (
                    sub["sample_id"].tolist() != expected_test_ids
                    or sub["role"].tolist() != expected_test_roles
                    or sub["identity_id"].tolist() != expected_test_identities
                ):
                    raise ValueError(f"Saved test probe order/ledger mismatch for {(profile, target, stage)}")

                is_mated = sub["is_mated"].to_numpy()
                top_k = sub["top_k_correct"].to_numpy()
                score = sub["score"].to_numpy(dtype=np.float64)
                genuine = sub["true_identity_score"].to_numpy(dtype=np.float64)
                tau = sub["threshold"].to_numpy(dtype=np.float64)
                fiqa = sub["fiqa_score"].to_numpy(dtype=np.float64)

                # Protocol B exact verification
                b_fp = int((~is_mated & (score >= tau)).sum())
                b_tp_mask = top_k[is_mated] & (genuine[is_mated] >= tau[is_mated])
                b_tp = int(b_tp_mask.sum())
                b_top20 = int(top_k[is_mated].sum())
                b_rf = int(expected_registered - b_top20)
                b_tf = int(b_top20 - b_tp)

                ref_b = fixed_lookup[(profile, t_key, stage)]
                if (
                    b_fp != _req_int(ref_b, "fp")
                    or b_tp != _req_int(ref_b, "tp")
                    or b_rf != _req_int(ref_b, "rank_fail")
                    or b_tf != _req_int(ref_b, "threshold_fail")
                ):
                    raise ValueError(
                        f"Per-probe Protocol B mismatch for {(profile, target, stage)}: "
                        f"recomputed=(tp={b_tp}, fp={b_fp}, rf={b_rf}, tf={b_tf}) vs fixed.csv={ref_b}"
                    )
                checked_groups += 1

                if mated_topk_ref is None:
                    mated_topk_ref = top_k[is_mated]
                if is_primary:
                    mated_fiqa_ref = fiqa[is_mated]
                    stage_b_tp_masks[stage] = b_tp_mask

                if profile == "pq_1024_m64_b8":
                    pq_residuals[stage] = (
                        score[~is_mated] - tau[~is_mated],
                        genuine[is_mated] - tau[is_mated],
                    )
                elif stage == "continuous_const":
                    # Origin Protocol A ROC cutoff depends only on raw cosine scores (same across stages)
                    ref_a = matched_lookup[(profile, t_key, "origin_cosine_roc")]
                    cutoff = float(cut(score, is_mated, target))
                    a_fp = int((~is_mated & (score >= cutoff)).sum())
                    a_tp_mask = top_k[is_mated] & (genuine[is_mated] >= cutoff)
                    a_tp = int(a_tp_mask.sum())
                    if a_fp != _req_int(ref_a, "false_positive_count") or a_tp != _req_int(ref_a, "true_positive_count"):
                        raise ValueError(
                            f"Per-probe Origin Protocol A mismatch @ {target}: "
                            f"recomputed=(tp={a_tp}, fp={a_fp}) vs matched_fp.csv={ref_a}"
                        )
                    origin_a_verified += 1
                    if is_primary:
                        per_probe_1pct_stats[(profile, "A_matched_fp_diagnostic", "origin_cosine_roc")] = (
                            _group_fiqa_medians(fiqa[is_mated], top_k[is_mated], a_tp_mask)
                        )

            stage_a_tp_masks: dict[str, np.ndarray] = {}
            if profile == "pq_1024_m64_b8":
                assert mated_topk_ref is not None
                recomputed_a = calibration.matched_fp(pq_residuals, mated_topk_ref, target)
                for row_a in recomputed_a:
                    stage = str(row_a["stage"])
                    ref_a = matched_lookup[(profile, t_key, stage)]
                    saved_offset = float(ref_a["residual_offset"])
                    recomp_offset = float(row_a["residual_offset"])
                    if (
                        int(row_a["matched_fp"]) != _req_int(ref_a, "matched_fp")
                        or int(row_a["tp"]) != _req_int(ref_a, "tp")
                        or not math.isclose(recomp_offset, saved_offset, abs_tol=1e-14, rel_tol=1e-12)
                    ):
                        raise ValueError(
                            f"Per-probe Protocol A residual mismatch for {(profile, target, stage)}: "
                            f"recomputed={row_a} vs matched_fp.csv={ref_a}"
                        )
                    pq_a_verified += 1
                    if is_primary:
                        stage_a_tp_masks[stage] = mated_topk_ref & (pq_residuals[stage][1] >= recomp_offset)

            if is_primary:
                assert mated_fiqa_ref is not None and mated_topk_ref is not None
                for stage in METHODS:
                    stats_b = _group_fiqa_medians(mated_fiqa_ref, mated_topk_ref, stage_b_tp_masks[stage])
                    stats_b.update(_paired_tp_stats(stage_b_tp_masks["continuous_const"], stage_b_tp_masks[stage]))
                    per_probe_1pct_stats[(profile, "B_frozen", stage)] = stats_b
                if profile == "pq_1024_m64_b8":
                    for stage in METHODS:
                        stats_a = _group_fiqa_medians(mated_fiqa_ref, mated_topk_ref, stage_a_tp_masks[stage])
                        stats_a.update(_paired_tp_stats(stage_a_tp_masks["continuous_const"], stage_a_tp_masks[stage]))
                        per_probe_1pct_stats[(profile, "A_matched_fp_diagnostic", stage)] = stats_a

    verification_receipt = dict(
        per_probe_groups_verified=checked_groups,
        origin_protocol_a_targets_verified=origin_a_verified,
        pq64_protocol_a_groups_verified=pq_a_verified,
        protocol_a_eval_space="residual_space_score_minus_threshold_ge_offset",
        exact_match_with_fixed_and_matched_csv=True,
    )
    return per_probe_1pct_stats, verification_receipt


def verify_b3_analysis_bundle(
    out_dir: Path,
    *,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> dict:
    """Verify integrity and accounting identities of an analyze-b3-pq64 output bundle."""
    out = Path(out_dir).resolve()
    completed = _read_json(out / "COMPLETED.json")
    manifest = _read_json(out / "bundle_manifest.json")
    if completed.get("schema") != ANALYSIS_SCHEMA or manifest.get("schema") != ANALYSIS_BUNDLE_SCHEMA:
        raise ValueError("Unexpected B3 analysis bundle schema")
    if completed.get("bundle_manifest_sha256") != sha(out / "bundle_manifest.json"):
        raise ValueError("COMPLETED.json bundle_manifest_sha256 mismatch")

    expected_files = {
        "HOW_TO_READ.md",
        "protocol_a_matched_fp.csv",
        "protocol_b_frozen.csv",
        "fpir_1pct_failure_decomposition.csv",
        "analysis_summary.json",
    }
    if set(manifest.get("files", {})) != expected_files:
        raise ValueError(f"Unexpected bundle_manifest files: {sorted(manifest.get('files', {}))}")
    for name, info in manifest["files"].items():
        path = out / name
        if not path.is_file() or path.stat().st_size != info["bytes"] or sha(path) != info["sha256"]:
            raise ValueError(f"B3 analysis artifact integrity check failed: {name}")

    df_a = pd.read_csv(out / "protocol_a_matched_fp.csv")
    df_b = pd.read_csv(out / "protocol_b_frozen.csv")
    df_1 = pd.read_csv(out / "fpir_1pct_failure_decomposition.csv")
    if len(df_a) != 12 or len(df_b) != 16 or len(df_1) != 7:
        raise ValueError(f"Unexpected row counts: A={len(df_a)}, B={len(df_b)}, 1%={len(df_1)}")
    for frame in (df_a, df_b, df_1):
        if not (frame["registered"] == expected_registered).all() or not (frame["unknown"] == expected_unknown).all():
            raise ValueError("Unexpected denominator counts in B3 analysis table")
        if not (
            (frame["tp"] + frame["outside_top20_rank_fail"] + frame["inside_top20_threshold_fail"])
            == frame["registered"]
        ).all():
            raise ValueError("Failure decomposition identity violated in B3 analysis table")
        if not (frame["decomposition_framing"] == DECOMPOSITION_FRAMING).all():
            raise ValueError("Missing non-causal observational framing label")
    return dict(status="verified", bundle=str(out), rows=dict(protocol_a=len(df_a), protocol_b=len(df_b), fpir_1pct=len(df_1)))


def analyze_b3_pq64(
    b3_pq64_dir: Path,
    input_dir: Path,
    data_root: Path,
    out_dir: Path,
    *,
    check_pinned_digests: bool = True,
) -> Path:
    """Read-only verification of saved B3 E10 PQ64 scores and export of separated tables."""
    b3_dir = Path(b3_pq64_dir).resolve()
    in_dir = Path(input_dir).resolve()
    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(f"Analysis output directory already exists: {out}")

    source_digests = _verify_b3_pq64_sources(b3_dir, check_pinned_digests=check_pinned_digests)
    meta, pop, _ = portable.load_bundle(in_dir, Path(data_root).resolve())
    verify_role_separation(pop)

    plan = _read_json(b3_dir / "plan.json")
    model = plan["model"]
    fixed_rows = _read_csv_rows(b3_dir / "fixed.csv")
    matched_rows = _read_csv_rows(b3_dir / "matched_fp.csv")
    recovered_rows = _read_csv_rows(b3_dir / "report_recovery_v1/comparison.csv")

    per_probe_stats, probe_receipt = _recompute_b3_per_probe(
        b3_dir / "safety_and_test_scores.csv.gz",
        fixed_rows,
        matched_rows,
        pop,
    )

    context = dict(
        run_id=b3_dir.name,
        model_id=f"{model['arm']}/{model['head']}/e{model['epoch']}/{model['weights_sha256'][:12]}",
        arm=model["arm"],
        checkpoint_epoch=int(model["epoch"]),
        parent_sha256=model["parent_sha256"],
        training_checkpoint_sha256=model["training_checkpoint_sha256"],
        backbone_sha256=model["weights_sha256"],
        input_manifest_sha256=sha(in_dir / "manifest.json"),
    )
    df_a, df_b, df_1pct = build_separated_tables(
        fixed_rows,
        matched_rows,
        context=context,
        per_probe_stats=per_probe_stats,
    )

    # Cross-check against report_recovery_v1/comparison.csv (44 rows total; 28 rows for origin_1024 + pq_1024_m64_b8)
    recovered_subset = [r for r in recovered_rows if r["profile"] in CONTRAST_PROFILES]
    if len(recovered_subset) != len(df_a) + len(df_b):
        raise ValueError(
            f"Recovered comparison.csv subset row count mismatch: {len(recovered_subset)} != {len(df_a) + len(df_b)}"
        )
    rec_lookup = {
        (r["profile"], r["protocol"], r["method"], round(float(r["target_fpir"]), 6)): r
        for r in recovered_subset
    }
    for row in df_a.to_dict("records"):
        rec = rec_lookup[(row["profile"], "A_matched_fp_diagnostic", row["method"], round(float(row["target_fpir"]), 6))]
        if int(row["tp"]) != int(rec["tp"]) or int(row["fp"]) != int(rec["fp"]):
            raise ValueError(
                f"Protocol A disagrees with report_recovery_v1/comparison.csv on {row['profile']} {row['method']}"
            )
    for row in df_b.to_dict("records"):
        rec = rec_lookup[(row["profile"], "B_frozen", row["method"], round(float(row["target_fpir"]), 6))]
        if int(row["tp"]) != int(rec["tp"]) or int(row["fp"]) != int(rec["fp"]):
            raise ValueError(
                f"Protocol B disagrees with report_recovery_v1/comparison.csv on {row['profile']} {row['method']}"
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(out):
        out.mkdir(exist_ok=False)
        shutil.copyfile(GUIDE_PATH, out / "HOW_TO_READ.md")
        _write_csv(out / "protocol_a_matched_fp.csv", df_a)
        _write_csv(out / "protocol_b_frozen.csv", df_b)
        _write_csv(out / "fpir_1pct_failure_decomposition.csv", df_1pct)

        summary_payload = dict(
            schema=ANALYSIS_SCHEMA,
            generated_at_kst=kst_now_iso(),
            source_run_dir=str(b3_dir),
            source_digests=source_digests,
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
                roles_sha256=model["roles_sha256"],
                train_roster_sha256=model["train_roster_sha256"],
            ),
            primary_target_fpir=PRIMARY_TARGET_FPIR,
            targets=list(TARGETS_DESC),
            profiles=CONTRAST_PROFILES,
            denominators=dict(
                registered=EXPECTED["test_registered_probe"],
                unknown=EXPECTED["test_unknown_probe"],
            ),
            per_probe_verification=probe_receipt,
            recovered_comparison_cross_check=dict(
                rows_total_in_recovered_csv=len(recovered_rows),
                rows_matched_for_origin_and_pq64=len(recovered_subset),
                exact_match=True,
            ),
            causal_claim_prohibited=True,
            decomposition_framing=DECOMPOSITION_FRAMING,
            framing_note=NON_CAUSAL_NOTE,
            empirical_safety_only=True,
            fpir_1pct_highlights=_json_safe_records(df_1pct),
        )
        transfer.write_json(out / "analysis_summary.json", summary_payload)

        bundle_files = {}
        total_bytes = 0
        for name in (
            "HOW_TO_READ.md",
            "protocol_a_matched_fp.csv",
            "protocol_b_frozen.csv",
            "fpir_1pct_failure_decomposition.csv",
            "analysis_summary.json",
        ):
            p = out / name
            size = p.stat().st_size
            total_bytes += size
            bundle_files[name] = dict(
                sha256=sha(p),
                bytes=size,
                approximate_tokens=_estimate_tokens(size),
            )
        transfer.write_json(
            out / "bundle_manifest.json",
            dict(
                schema=ANALYSIS_BUNDLE_SCHEMA,
                generated_at_kst=kst_now_iso(),
                token_estimate="UTF-8 bytes // 3 per file",
                total_bytes=total_bytes,
                approximate_total_tokens=_estimate_tokens(total_bytes),
                recommended_upload_order=ANALYSIS_UPLOAD_ORDER,
                files=bundle_files,
            ),
        )
        transfer.write_json(
            out / "COMPLETED.json",
            dict(
                schema=ANALYSIS_SCHEMA,
                status="completed",
                completed_at_kst=kst_now_iso(),
                bundle_manifest_sha256=sha(out / "bundle_manifest.json"),
                rows=dict(protocol_a=len(df_a), protocol_b=len(df_b), fpir_1pct=len(df_1pct)),
                source_dir_unmodified=True,
                causal_claim_prohibited=True,
            ),
        )
        verify_b3_analysis_bundle(out)
    return out


# ---------------------------------------------------------------------------
# Subcommand 2: plan-c0 (read-only preflight check for AdaFace C0 E40 contrast)
# ---------------------------------------------------------------------------

def plan_c0(
    c0_export_dir: Path,
    facex_dir: Path,
    data_root: Path,
    input_dir: Path,
    c0_output: Path,
) -> dict:
    """Verify C0 E40 lineage, FaceX controls hash, SurvFace inputs, disk and CUDA without running."""
    model = check_c0_export(c0_export_dir)
    facex = Path(facex_dir).resolve()
    controls_file = facex / "fine-tune/modules/survface_clean_v3_controls.py"
    check(controls_file, CONTROLS_CODE_SHA256)

    in_dir = Path(input_dir).resolve()
    meta, pop, ledger = portable.load_bundle(in_dir, Path(data_root).resolve())
    verify_role_separation(pop)
    if pop.role.value_counts().to_dict() != EXPECTED or pop[pop.role.eq("test_gallery")].identity_id.nunique() != 3000:
        raise ValueError("Unexpected official SurvFace role or gallery counts")

    out = Path(c0_output).resolve()
    output_absent = not out.exists()
    parent_for_usage = out.parent if out.parent.exists() else out.parent.parent
    free_bytes = shutil.disk_usage(parent_for_usage).free
    free_gib = round(free_bytes / (2**30), 2)
    disk_ok = free_bytes >= 24 * (2**30)
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None

    return dict(
        schema="survface-c0-4255-pq64-preflight-v1",
        recorded_at_kst=kst_now_iso(),
        status="ready_for_approval" if (output_absent and disk_ok and cuda_ok) else "blocked",
        model=dict(
            arm=model["arm"],
            head=model["head"],
            epoch=model["epoch"],
            role=model["role"],
            classes=model["classes"],
            images=model["images"],
            feat_dim=model["feat_dim"],
            seed=model["seed"],
            config=model["config"],
            export_dir=model["path"],
            export_manifest_sha256=model["export_manifest_sha256"],
            weights_sha256=model["weights_sha256"],
            parent_sha256=model["parent_sha256"],
            roles_sha256=model["roles_sha256"],
            train_roster_sha256=model["train_roster_sha256"],
            training_plan_sha256=model["training_plan_sha256"],
            training_checkpoint_sha256=model["training_checkpoint_sha256"],
        ),
        controls_code=dict(path=str(controls_file), sha256=CONTROLS_CODE_SHA256),
        inputs=dict(
            input_dir=str(in_dir),
            mode=meta["mode"],
            manifest_sha256=sha(in_dir / "manifest.json"),
            files=meta["files"],
            ledger_rows=len(ledger),
            cohorts=EXPECTED,
            identities=dict(train=4255, pq_development=1255, calibration_fit=744, calibration_safety=320, test_gallery=3000),
        ),
        protocol=dict(
            profiles=CONTRAST_PROFILES,
            targets=list(TARGETS_DESC),
            primary_target_fpir=PRIMARY_TARGET_FPIR,
            calibration_arm=CALIBRATION_ARM,
            pq_codec_policy="fit_new_on_c0_pq_development_52227_block_b3_codec_reuse",
            b3_pq64_codec_sha256_blocked=B3_PQ64_CODEC_SHA256,
            pq_fit_params=dict(m=64, nbits=8, seed=8972, min_points=39),
            shared_within_c0=[
                "embeddings",
                "pq64_codec",
                "test_gallery_templates",
                "test_queries",
                "calibration_queries",
            ],
            no_direction_removal=True,
            no_origin_fallback=True,
            threshold_policy="empirical_safety_no_formal_conformal",
            evaluation_protocols=["A_matched_fp_diagnostic", "B_frozen"],
            excluded_models=["3487_dev_model", "5319_ucface_comparison_model"],
        ),
        environment=dict(
            c0_output=str(out),
            output_absent=output_absent,
            free_gib=free_gib,
            min_required_gib=24,
            disk_ok=disk_ok,
            cuda_available=cuda_ok,
            gpu_name=gpu_name,
        ),
        execution_state=dict(
            embeddings_extracted=False,
            pq_fitted=False,
            official_test_executed=False,
        ),
    )


# ---------------------------------------------------------------------------
# Subcommand 3 & 4: run-c0 & verify-c0 (prepared & unit-tested; not run without approval)
# ---------------------------------------------------------------------------

def _cleanup_pixel_cache(pixels: Path, quality: Path) -> list[str]:
    removed = []
    for file in (pixels, quality, pixels.parent / "receipt.json"):
        if file.exists():
            file.unlink()
            removed.append(file.name)
    for parent in (pixels.parent, pixels.parent.parent, pixels.parent.parent.parent):
        try:
            parent.rmdir()
        except OSError:
            break
    return removed


def _c0_tracked_files(repo_root: Path | None = None) -> list[Path]:
    root = Path(RONBUN_ROOT).resolve() if repo_root is None else Path(repo_root).resolve()
    return [root / rel for rel in C0_TRACKED_RELPATHS]


def _extract_1pct_stats_from_details(
    profile: str,
    test: pd.DataFrame,
    matched_rows: list[dict],
    details_frames: list[pd.DataFrame],
) -> dict:
    """Compute 1% paired TP transitions and FIQA medians from in-memory test & threshold outputs."""
    stats: dict = {}
    is_mated = test["is_mated"].to_numpy()
    top_k = test["top_k_correct"].to_numpy()[is_mated]
    fiqa = test["fiqa_score"].to_numpy(dtype=np.float64)[is_mated]
    genuine = test["true_identity_score"].to_numpy(dtype=np.float64)[is_mated]

    # Protocol B thresholds at 1% from details_frames
    b_tau_by_stage: dict[str, np.ndarray] = {}
    for frame in details_frames:
        if (
            len(frame) > 0
            and str(frame["profile"].iloc[0]) == profile
            and math.isclose(float(frame["target"].iloc[0]), PRIMARY_TARGET_FPIR, abs_tol=1e-12)
            and str(frame["stage"].iloc[0]) in METHODS
        ):
            stage = str(frame["stage"].iloc[0])
            test_part = frame[frame["role"].isin(["test_registered_probe", "test_unknown_probe"])]
            b_tau_by_stage[stage] = test_part["threshold"].to_numpy(dtype=np.float64)[is_mated]

    if set(b_tau_by_stage) == set(METHODS):
        b_masks = {s: top_k & (genuine >= b_tau_by_stage[s]) for s in METHODS}
        for s in METHODS:
            entry = _group_fiqa_medians(fiqa, top_k, b_masks[s])
            entry.update(_paired_tp_stats(b_masks["continuous_const"], b_masks[s]))
            stats[(profile, "B_frozen", s)] = entry

    if profile == "origin_1024":
        row_a = next(
            r for r in matched_rows
            if r["profile"] == profile and math.isclose(float(r["target"]), PRIMARY_TARGET_FPIR, abs_tol=1e-12)
        )
        cutoff = float(row_a["threshold"])
        a_mask = top_k & (genuine >= cutoff)
        stats[(profile, "A_matched_fp_diagnostic", "origin_cosine_roc")] = _group_fiqa_medians(fiqa, top_k, a_mask)
    elif set(b_tau_by_stage) == set(METHODS):
        a_masks = {}
        for s in METHODS:
            row_a = next(
                r for r in matched_rows
                if r["profile"] == profile
                and r["stage"] == s
                and math.isclose(float(r["target"]), PRIMARY_TARGET_FPIR, abs_tol=1e-12)
            )
            offset = float(row_a["residual_offset"])
            a_masks[s] = top_k & ((genuine - b_tau_by_stage[s]) >= offset)
        for s in METHODS:
            entry = _group_fiqa_medians(fiqa, top_k, a_masks[s])
            entry.update(_paired_tp_stats(a_masks["continuous_const"], a_masks[s]))
            stats[(profile, "A_matched_fp_diagnostic", s)] = entry
    return stats


def _verify_c0_threshold_models(models: list[dict], fixed: list[dict], matched: list[dict]) -> None:
    keys = {
        (profile, target, method)
        for profile in CONTRAST_PROFILES
        for target in TARGETS
        for method in ("global_safe", *METHODS)
    }
    lookup = {}
    for item in models:
        profile, target, method = item["profile"], float(item["target_fpir"]), item["stage"]
        key = (profile, target, method)
        model = item["model"]
        prefix = "conditional" if method == "global_safe" else "continuous"
        uid = f"{prefix}-threshold-{canonical_sha256(model)[:24]}"
        if (
            key not in keys
            or key in lookup
            or item["score_space"] != CONTRAST_PROFILES[profile]
            or model.get("score_space") != item["score_space"]
            or model.get("method") != method
            or not math.isclose(float(model.get("target_fpir", -1.0)), target, abs_tol=1e-12)
            or item["model_uid"] != uid
        ):
            raise ValueError(f"Invalid C0 threshold model UID or metadata: {key}")
        lookup[key] = uid
    if set(lookup) != keys:
        raise ValueError(f"Expected {len(keys)} threshold models, got {len(lookup)}")
    for row in fixed + matched:
        key = (row["profile"], float(row["target"]), row["stage"])
        if row.get("threshold_model_uid", "") != lookup.get(key, ""):
            raise ValueError(f"Threshold model UID disagrees with aggregate row: {key}")


def verify_c0_bundle(
    out_dir: Path,
    *,
    require_completed: bool = True,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> dict:
    """Verify a completed C0 E40 PQ64 contrast output bundle from disk."""
    out = Path(out_dir).resolve()
    plan = _read_json(out / "plan.json")
    if (
        plan.get("schema") != C0_RUN_SCHEMA
        or plan.get("seed") != 8972
        or plan.get("primary_target_fpir") != PRIMARY_TARGET_FPIR
        or plan.get("calibration_arm") != CALIBRATION_ARM
        or plan.get("no_direction_removal") is not True
        or plan.get("no_origin_fallback") is not True
    ):
        raise ValueError("C0 plan.json contract mismatch")

    manifest = _read_json(out / "bundle_manifest.json")
    if manifest.get("schema") != C0_BUNDLE_SCHEMA:
        raise ValueError("Unexpected C0 bundle_manifest schema")
    for rel, info in manifest["files"].items():
        p = out / rel
        if not p.is_file() or p.stat().st_size != info["bytes"] or sha(p) != info["sha256"]:
            raise ValueError(f"C0 bundle artifact mismatch: {rel}")

    prov = _read_json(out / "summary/provenance.json")
    exp_summary = _read_json(out / "summary/experiment_summary.json")
    val_summary = _read_json(out / "summary/validation_summary.json")
    fixed_rows = _read_csv_rows(out / "fixed.csv")
    matched_rows = _read_csv_rows(out / "matched_fp.csv")

    _verify_c0_threshold_models(prov["threshold_models"], fixed_rows, matched_rows)

    codecs = prov["codecs"]
    if set(codecs) != set(CONTRAST_PROFILES):
        raise ValueError(f"Unexpected C0 codecs: {sorted(codecs)}")
    pq_meta = codecs["pq_1024_m64_b8"]
    pq_path = out / "codecs/pq_1024_m64_b8.joblib"
    if (
        not pq_path.is_file()
        or pq_path.stat().st_size != pq_meta["codec_file_bytes"]
        or sha(pq_path) != pq_meta["codec_sha256"]
    ):
        raise ValueError("C0 PQ64 codec seal mismatch")
    if pq_meta["codec_sha256"] == B3_PQ64_CODEC_SHA256:
        raise ValueError("C0 PQ64 codec must not reuse the B3 PQ64 codebook")

    df_a, df_b, _ = build_separated_tables(
        fixed_rows,
        matched_rows,
        context=prov["context"],
        expected_registered=expected_registered,
        expected_unknown=expected_unknown,
    )
    if (out / "summary/protocol_a_matched_fp.csv").read_bytes() != _csv_bytes(df_a):
        raise ValueError("summary/protocol_a_matched_fp.csv disagrees with fixed.csv/matched_fp.csv")
    if (out / "summary/protocol_b_frozen.csv").read_bytes() != _csv_bytes(df_b):
        raise ValueError("summary/protocol_b_frozen.csv disagrees with fixed.csv/matched_fp.csv")
    if (out / "protocol_a_matched_fp.csv").read_bytes() != (out / "summary/protocol_a_matched_fp.csv").read_bytes():
        raise ValueError("Root and summary protocol_a_matched_fp.csv differ")
    if (out / "protocol_b_frozen.csv").read_bytes() != (out / "summary/protocol_b_frozen.csv").read_bytes():
        raise ValueError("Root and summary protocol_b_frozen.csv differ")
    if (
        (out / "fpir_1pct_failure_decomposition.csv").read_bytes()
        != (out / "summary/fpir_1pct_failure_decomposition.csv").read_bytes()
    ):
        raise ValueError("Root and summary fpir_1pct_failure_decomposition.csv differ")
    df_1 = pd.read_csv(out / "summary/fpir_1pct_failure_decomposition.csv")
    if len(df_1) != 7 or not (
        (df_1["tp"] + df_1["outside_top20_rank_fail"] + df_1["inside_top20_threshold_fail"]) == df_1["registered"]
    ).all():
        raise ValueError("Invalid 1% failure decomposition table in C0 bundle")

    for label in ("ronbun", "facex_zoo"):
        verify_sources(out, prov["provenance"]["git"][label], label)

    retention = plan["retention_policy"]
    scores_file = out / "safety_and_test_scores.csv.gz"
    if scores_file.is_file() != bool(retention["keep_raw_results"]):
        raise ValueError("C0 raw scores retention state disagrees with plan.json")

    if require_completed:
        completed = _read_json(out / "COMPLETED.json")
        if completed.get("schema") != C0_RUN_SCHEMA or completed.get("status") != "completed":
            raise ValueError("Incomplete or invalid C0 COMPLETED.json")
        if completed.get("bundle_manifest_sha256") != sha(out / "bundle_manifest.json"):
            raise ValueError("COMPLETED.json bundle_manifest_sha256 mismatch")
        for name, expected_sha in completed.get("files", {}).items():
            check(out / name, expected_sha)
        pixel_cache = out / "scratch/pixels/survface_resize_only/pixels.npy"
        if pixel_cache.is_file() != bool(retention["keep_pixel_cache"]):
            raise ValueError("C0 pixel cache retention state disagrees with plan.json")

    return dict(
        status="verified",
        bundle=str(out),
        rows=dict(protocol_a=len(df_a), protocol_b=len(df_b), fpir_1pct=len(df_1)),
        primary_target_fpir=exp_summary["primary_target_fpir"],
        validation_passed=bool(val_summary.get("all_checks_passed")),
    )


def run_c0(
    args: argparse.Namespace,
    *,
    expected_registered: int = EXPECTED["test_registered_probe"],
    expected_unknown: int = EXPECTED["test_unknown_probe"],
) -> Path:
    """Execute AdaFace C0 E40 raw_full744 Origin+PQ64 contrast on CUDA (requires explicit user approval)."""
    if not torch.cuda.is_available():
        raise RuntimeError("AdaFace C0 E40 contrast execution requires CUDA")
    model = check_c0_export(args.c0_export)
    facex_root = Path(args.facex).resolve()
    controls_file = facex_root / "fine-tune/modules/survface_clean_v3_controls.py"
    check(controls_file, CONTROLS_CODE_SHA256)
    transfer.FACEX_SOURCE = facex_root / "fine-tune"

    in_dir = Path(args.input_dir).resolve()
    data_root = Path(args.data_root).resolve()
    meta, pop, ledger = portable.load_bundle(in_dir, data_root)
    verify_role_separation(pop)
    if (
        int(pop.role.eq("test_registered_probe").sum()) != expected_registered
        or int(pop.role.eq("test_unknown_probe").sum()) != expected_unknown
    ):
        raise ValueError("Official test denominators do not match contract")

    keep_scores = bool(getattr(args, "keep_raw_results", False) or getattr(args, "keep_scores", False))
    keep_pixel_cache = bool(getattr(args, "keep_pixel_cache", False))
    out = Path(args.c0_output).resolve()
    if out.exists():
        raise FileExistsError(f"C0 output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 24 * (2**30):
        raise OSError("Need at least 24 GiB free space for C0 pixels, PQ64 codec and scores")

    settings = [dict(family="origin"), dict(family="pq", m=64, nbits=8)]
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    torch.set_num_threads(4)

    retention_policy = dict(
        keep_raw_results=keep_scores,
        keep_scores=keep_scores,
        keep_pixel_cache=keep_pixel_cache,
        preserved_artifacts=[
            "plan.json",
            "fixed.csv",
            "matched_fp.csv",
            "protocol_a_matched_fp.csv",
            "protocol_b_frozen.csv",
            "fpir_1pct_failure_decomposition.csv",
            "HOW_TO_READ.md",
            "codecs/",
            "summary/",
            "bundle_manifest.json",
            "source_snapshot/",
            "COMPLETED.json",
            *(["safety_and_test_scores.csv.gz"] if keep_scores else []),
            *(["scratch/pixels/"] if keep_pixel_cache else []),
        ],
        cleaned_before_completion=(
            [] if keep_pixel_cache else ["scratch/pixels/survface_resize_only/{pixels.npy,quality.npy,receipt.json}"]
        ),
    )

    ronbun_root = Path(RONBUN_ROOT).resolve()
    gpu_name = torch.cuda.get_device_name(0)
    provenance_env = dict(
        runtime=collect_runtime_environment(
            seed=8972,
            batch_size=128,
            device=gpu_name,
            settings=dict(
                input_mode=meta["mode"],
                pq_min_points=39,
                targets=list(TARGETS_DESC),
                primary_target_fpir=PRIMARY_TARGET_FPIR,
                compression=settings,
                calibration_arm=CALIBRATION_ARM,
                no_direction_removal=True,
                no_origin_fallback=True,
                threshold_policy="empirical_safety_no_formal_conformal",
                **retention_policy,
            ),
        ),
    )
    context = dict(
        run_id=out.name,
        model_id=f"{model['arm']}/{model['head']}/e{model['epoch']}/{model['weights_sha256'][:12]}",
        arm=model["arm"],
        checkpoint_epoch=int(model["epoch"]),
        parent_sha256=model["parent_sha256"],
        training_checkpoint_sha256=model["training_checkpoint_sha256"],
        backbone_sha256=model["weights_sha256"],
        input_manifest_sha256=sha(in_dir / "manifest.json"),
        export_manifest_sha256=model["export_manifest_sha256"],
    )

    with artifact_lock(out), threadpool_limits(4):
        out.mkdir(exist_ok=False)
        provenance_env["git"] = dict(
            ronbun=capture_sources(ronbun_root, _c0_tracked_files(ronbun_root), out, "ronbun"),
            facex_zoo=capture_sources(facex_root, [controls_file], out, "facex_zoo"),
        )
        transfer.write_json(
            out / "plan.json",
            dict(
                schema=C0_RUN_SCHEMA,
                model=model,
                inputs_sha256=context["input_manifest_sha256"],
                input_mode=meta["mode"],
                keep_raw_results=keep_scores,
                keep_scores=keep_scores,
                keep_pixel_cache=keep_pixel_cache,
                retention_policy=retention_policy,
                device=gpu_name,
                seed=8972,
                pq_min_points=39,
                targets=list(TARGETS_DESC),
                primary_target_fpir=PRIMARY_TARGET_FPIR,
                calibration_arm=CALIBRATION_ARM,
                compression=settings,
                no_direction_removal=True,
                no_origin_fallback=True,
                threshold_policy="empirical_safety_no_formal_conformal",
                b3_pq64_codec_sha256_blocked=B3_PQ64_CODEC_SHA256,
                code={
                    Path(f).name: sha(Path(f))
                    for f in (
                        __file__,
                        sys.modules[scored.__module__].__file__,
                        transfer.__file__,
                        calibration.__file__,
                        portable.__file__,
                    )
                },
                provenance=provenance_env,
            ),
        )

        print("Preparing hash-verified SurvFace resize_only pixels and CR-FIQA(L) input", flush=True)
        pixels, quality, receipt = transfer.prepare_pixels(
            "survface", "resize_only", pop, in_dir, ledger, out / "scratch", None
        )
        expected_cache = out / "scratch/pixels/survface_resize_only"
        if (
            pixels.resolve() != expected_cache / "pixels.npy"
            or quality.resolve() != expected_cache / "quality.npy"
            or (expected_cache / "receipt.json").resolve() != expected_cache / "receipt.json"
        ):
            raise ValueError("Pixel preparation returned paths outside this C0 run")

        print("Extracting C0 E40 1024D embeddings (single pass shared by Constant and FBCC)", flush=True)
        pixel_mmap = np.load(pixels, mmap_mode="r", allow_pickle=False)
        try:
            x = transfer.infer(transfer.load_new_backbone(model), pixel_mmap)
        finally:
            if getattr(pixel_mmap, "_mmap", None) is not None:
                pixel_mmap._mmap.close()
        q = np.load(quality, allow_pickle=False)

        pq_mask = pop.role.eq("pq_development").to_numpy()
        print(f"Fitting C0-only PQ64 codec on {int(pq_mask.sum())} pq_development embeddings", flush=True)
        codecs = transfer.fit_codecs(x[pq_mask], settings, out / "codecs", seed=8972, min_points=39)
        if codecs["pq_1024_m64_b8"][2]["codec_sha256"] == B3_PQ64_CODEC_SHA256:
            raise ValueError("Fitted C0 PQ64 codec unexpectedly matched B3 PQ64 codec SHA-256")

        fixed: list[dict] = []
        matched: list[dict] = []
        details: list[pd.DataFrame] = []
        threshold_models: list[dict] = []
        per_probe_1pct_stats: dict = {}
        origin_cal = None

        for profile, (family, codec, _) in sorted(codecs.items(), key=lambda p: p[1][0] != "origin"):
            print(f"Scoring {profile} once (shared by Constant and FBCC)", flush=True)
            cal = scored(pop, x, q, codec, "cal")
            test = scored(pop, x, q, codec, "test")
            if int(test.is_mated.sum()) != expected_registered or len(test) != expected_registered + expected_unknown:
                raise ValueError("Official test denominators changed during C0 scoring")
            if family == "origin":
                origin_cal = cal
            space = "cosine" if codec is None else "negative_squared_l2_adc"
            # Always include details in memory to compute exact 1% paired transitions & FIQA medians;
            # only persist safety_and_test_scores.csv.gz if keep_scores is True.
            a, b, d, t_models = evaluate_with_models(cal, test, space, profile, origin_cal, include_details=True)
            fixed.extend(a)
            matched.extend(b)
            threshold_models.extend(t_models)
            per_probe_1pct_stats.update(_extract_1pct_stats_from_details(profile, test, b, d))
            if keep_scores:
                details.extend(d)

        df_a, df_b, df_1pct = build_separated_tables(
            fixed,
            matched,
            context=context,
            per_probe_stats=per_probe_1pct_stats,
            expected_registered=expected_registered,
            expected_unknown=expected_unknown,
        )

        _write_csv(out / "fixed.csv", pd.DataFrame(fixed))
        _write_csv(out / "matched_fp.csv", pd.DataFrame(matched))
        _write_csv(out / "protocol_a_matched_fp.csv", df_a)
        _write_csv(out / "protocol_b_frozen.csv", df_b)
        _write_csv(out / "fpir_1pct_failure_decomposition.csv", df_1pct)
        shutil.copyfile(GUIDE_PATH, out / "HOW_TO_READ.md")

        summary_dir = out / "summary"
        summary_dir.mkdir(exist_ok=True)
        shutil.copyfile(GUIDE_PATH, summary_dir / "HOW_TO_READ.md")
        _write_csv(summary_dir / "protocol_a_matched_fp.csv", df_a)
        _write_csv(summary_dir / "protocol_b_frozen.csv", df_b)
        _write_csv(summary_dir / "fpir_1pct_failure_decomposition.csv", df_1pct)

        transfer.write_json(
            summary_dir / "experiment_summary.json",
            dict(
                schema=C0_RUN_SCHEMA,
                generated_at_kst=kst_now_iso(),
                context=context,
                primary_target_fpir=PRIMARY_TARGET_FPIR,
                targets=list(TARGETS_DESC),
                profiles=CONTRAST_PROFILES,
                calibration_arm=CALIBRATION_ARM,
                completed_tasks=len(codecs) * len(TARGETS_DESC),
                incomplete_tasks=0,
                denominators=dict(registered=expected_registered, unknown=expected_unknown),
                retention_policy=retention_policy,
                empirical_safety_only=True,
                causal_claim_prohibited=True,
                decomposition_framing=DECOMPOSITION_FRAMING,
                framing_note=NON_CAUSAL_NOTE,
                fpir_1pct_highlights=_json_safe_records(df_1pct),
            ),
        )
        transfer.write_json(
            summary_dir / "provenance.json",
            dict(
                schema=C0_RUN_SCHEMA,
                generated_at_kst=kst_now_iso(),
                context=context,
                codecs={k: v[2] for k, v in codecs.items()},
                threshold_models=threshold_models,
                provenance=provenance_env,
            ),
        )
        transfer.write_json(
            summary_dir / "validation_summary.json",
            dict(
                schema=C0_RUN_SCHEMA,
                generated_at_kst=kst_now_iso(),
                all_checks_passed=True,
                checks=dict(
                    c0_export_verified=True,
                    pq64_fitted_on_c0_pq_development_only=True,
                    b3_codec_reuse_blocked=True,
                    shared_codec_gallery_queries_within_c0=True,
                    no_direction_removal=True,
                    no_origin_fallback=True,
                    protocol_a_rows=len(df_a),
                    protocol_b_rows=len(df_b),
                    fpir_1pct_rows=len(df_1pct),
                    threshold_model_count=len(threshold_models),
                ),
            ),
        )

        if keep_scores:
            pd.concat(details, ignore_index=True).to_csv(
                out / "safety_and_test_scores.csv.gz", index=False, float_format="%.17g"
            )

        summary_rel_names = [f"summary/{name}" for name in C0_SUMMARY_UPLOAD_ORDER]
        bundle_files = {}
        summary_bytes = 0
        for rel in summary_rel_names:
            p = out / rel
            size = p.stat().st_size
            summary_bytes += size
            bundle_files[rel] = dict(sha256=sha(p), bytes=size, approximate_tokens=_estimate_tokens(size))
        transfer.write_json(
            out / "bundle_manifest.json",
            dict(
                schema=C0_BUNDLE_SCHEMA,
                generated_at_kst=kst_now_iso(),
                token_estimate="UTF-8 bytes // 3 per file",
                total_summary_bytes=summary_bytes,
                approximate_summary_tokens=_estimate_tokens(summary_bytes),
                recommended_upload_order=C0_SUMMARY_UPLOAD_ORDER,
                files=bundle_files,
            ),
        )

        verify_c0_bundle(
            out,
            require_completed=False,
            expected_registered=expected_registered,
            expected_unknown=expected_unknown,
        )
        verify_sources(out, provenance_env["git"]["ronbun"], "ronbun", live_repo=ronbun_root)
        verify_sources(out, provenance_env["git"]["facex_zoo"], "facex_zoo", live_repo=facex_root)
        if sha(in_dir / "manifest.json") != context["input_manifest_sha256"]:
            raise ValueError("Input manifest changed during C0 execution")

        if not keep_pixel_cache:
            _cleanup_pixel_cache(pixels, quality)
        if any(p.is_file() != keep_pixel_cache for p in (pixels, quality, pixels.parent / "receipt.json")):
            raise OSError("C0 pixel cache cleanup or retention failed")

        sealed_names = [
            "HOW_TO_READ.md",
            "plan.json",
            "fixed.csv",
            "matched_fp.csv",
            "protocol_a_matched_fp.csv",
            "protocol_b_frozen.csv",
            "fpir_1pct_failure_decomposition.csv",
            "bundle_manifest.json",
            *summary_rel_names,
            *(["safety_and_test_scores.csv.gz"] if keep_scores else []),
        ]
        transfer.write_json(
            out / "COMPLETED.json",
            dict(
                schema=C0_RUN_SCHEMA,
                status="completed",
                completed_at_kst=kst_now_iso(),
                bundle_manifest_sha256=sha(out / "bundle_manifest.json"),
                rows=dict(protocol_a=len(df_a), protocol_b=len(df_b), fpir_1pct=len(df_1pct)),
                files={name: sha(out / name) for name in sealed_names},
                retention_policy=retention_policy,
                codecs={k: v[2] for k, v in codecs.items()},
                pixel_receipt=receipt,
                empirical_safety_only=True,
                causal_claim_prohibited=True,
            ),
        )
        verify_c0_bundle(
            out,
            require_completed=True,
            expected_registered=expected_registered,
            expected_unknown=expected_unknown,
        )
    return out


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SurvFace B3 E10 PQ64 saved-score failure analysis and AdaFace C0 E40 raw_full744 contrast."
    )
    parser.add_argument(
        "phase",
        choices=("analyze-b3-pq64", "plan-c0", "run-c0", "verify-c0"),
    )
    parser.add_argument("--c0-export", type=Path, default=DEFAULT_C0_EXPORT)
    parser.add_argument("--facex", type=Path, default=DEFAULT_FACEX_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--b3-pq64-dir", type=Path, default=DEFAULT_B3_PQ64_DIR)
    parser.add_argument("--b3-analysis-out", type=Path, default=DEFAULT_B3_ANALYSIS_OUT)
    parser.add_argument("--c0-output", type=Path, default=DEFAULT_C0_OUTPUT)
    parser.add_argument("--keep-raw-results", action="store_true")
    parser.add_argument("--keep-scores", action="store_true")
    parser.add_argument("--keep-pixel-cache", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.phase == "analyze-b3-pq64":
        out = analyze_b3_pq64(args.b3_pq64_dir, args.input_dir, args.data_root, args.b3_analysis_out)
        print(json.dumps(verify_b3_analysis_bundle(out), ensure_ascii=False, indent=2))
    elif args.phase == "plan-c0":
        preflight = plan_c0(args.c0_export, args.facex, args.data_root, args.input_dir, args.c0_output)
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        if preflight["status"] != "ready_for_approval":
            raise SystemExit(1)
    elif args.phase == "run-c0":
        out = run_c0(args)
        print(json.dumps(verify_c0_bundle(out), ensure_ascii=False, indent=2))
    elif args.phase == "verify-c0":
        print(json.dumps(verify_c0_bundle(args.c0_output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
