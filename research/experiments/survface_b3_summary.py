"""Build and verify the five-file B3 summary without self-referencing digests."""
import csv
import json
from pathlib import Path
import re
import shutil

import pandas as pd

from research.runtime.hashing import canonical_sha256, sha256_file as sha
from .facex_inputs import write_json
from .survface_b3_metrics import METHODS, TARGETS
from .survface_b3_provenance import kst_now_iso, verify_sources
from .survface_b3_table import (
    COMPARISON_COLUMNS, EXPECTED, PROFILES, PROTOCOL_A_CI_OMISSION_REASON,
    PROTOCOL_B_CI_METHOD, collect_table,
)

SUMMARY_RECOMMENDED_ORDER = [
    "HOW_TO_READ.md",
    "experiment_summary.json",
    "comparison.csv",
    "validation_summary.json",
    "provenance.json",
]
def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _csv_bytes(frame):
    return frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")


def _source_rows(path, memory=None):
    if memory is not None and path.read_bytes() != _csv_bytes(pd.DataFrame(memory)):
        raise ValueError(f"Source aggregate differs from in-memory rows: {path.name}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed row in {path.name}")
    return rows


def _verify_models(models, fixed, matched):
    keys = {(profile, target, method) for profile in PROFILES for target in TARGETS
            for method in ("global_safe", *METHODS)}
    lookup = {}
    for item in models:
        profile, target, method = item["profile"], item["target_fpir"], item["stage"]
        key = profile, target, method
        model = item["model"]
        prefix = "conditional" if method == "global_safe" else "continuous"
        uid = f"{prefix}-threshold-{canonical_sha256(model)[:24]}"
        if (key not in keys or key in lookup or item["score_space"] != PROFILES[profile]
                or model.get("score_space") != item["score_space"] or model.get("method") != method
                or model.get("target_fpir") != target or item["model_uid"] != uid):
            raise ValueError(f"Invalid threshold model UID or metadata: {key}")
        lookup[key] = uid
    fixed_keys = {(row["profile"], float(row["target"]), row["stage"]) for row in fixed}
    if set(lookup) != keys or not keys <= fixed_keys:
        raise ValueError("Expected 36 threshold model bindings")
    for row in fixed + matched:
        key = row["profile"], float(row["target"]), row["stage"]
        if row.get("threshold_model_uid", "") != lookup.get(key, ""):
            raise ValueError(f"Threshold model UID disagrees with aggregate: {key}")
    for row in matched:
        if not row.get("threshold_min") or not row.get("threshold_max"):
            raise ValueError("Fresh protocol A requires recorded thresholds")
        lo, hi = float(row["threshold_min"]), float(row["threshold_max"])
        if not (-float("inf") < lo <= hi < float("inf")):
            raise ValueError("Invalid protocol A threshold range")
        if row["stage"] == "origin_cosine_roc":
            if lo != hi or lo != float(row["threshold"]):
                raise ValueError("Invalid Origin diagnostic cutoff")
        else:
            source = next(x for x in fixed if x["stage"] == row["stage"]
                          and x["profile"] == row["profile"] and float(x["target"]) == float(row["target"]))
            offset = float(row["residual_offset"])
            if (lo != float(source["threshold_min"]) + offset or hi != float(source["threshold_max"]) + offset):
                raise ValueError("PQ diagnostic offset does not match its frozen model")


def _verify_codecs(out, codecs):
    if set(codecs) != set(PROFILES):
        raise ValueError("Unexpected codec profiles")
    for profile, item in codecs.items():
        origin = profile == "origin_1024"
        if item.get("family") != ("origin" if origin else "pq") or item.get("profile") != profile:
            raise ValueError("Codec metadata differs from comparison profile")
        if not origin:
            path = out / "codecs" / (profile + ".joblib")
            if (path.name != item.get("codec_filename") or path.stat().st_size != item.get("codec_file_bytes")
                    or sha(path) != item.get("codec_sha256")):
                raise ValueError(f"Codec seal mismatch: {profile}")


def _verify_lineage(out, plan, provenance, context):
    ctx = provenance["context"]
    if (context is not None and context != ctx) or not ctx.get("run_id") or not ctx.get("model_id"):
        raise ValueError("Summary context does not match execution")
    for key in ("parent_sha256", "b3_checkpoint_sha256", "b3_backbone_sha256",
                "input_manifest_sha256", "handoff_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", str(ctx.get(key, ""))):
            raise ValueError(f"Missing or invalid lineage hash: {key}")
    model = plan["model"]
    if (plan["schema"] != "survface-b3-4255-fbcc-v1" or plan["seed"] != 8972
            or plan["targets"] != list(TARGETS) or plan["threshold_policy"] != "empirical_safety"
            or plan.get("no_origin_fallback") is not True or plan.get("no_direction_removal") is not True
            or ctx["run_id"] != model["run_id"] or ctx["checkpoint_epoch"] != 10 or model["epoch"] != 10
            or ctx["model_id"] != f"{model['arm']}/{model['head']}/e10/{model['weights_sha256'][:12]}"
            or ctx["parent_sha256"] != model["parent_sha256"]
            or ctx["b3_checkpoint_sha256"] != model["training_checkpoint_sha256"]
            or ctx["b3_backbone_sha256"] != model["weights_sha256"]
            or ctx["input_manifest_sha256"] != plan["inputs_sha256"]
            or ctx["handoff_sha256"] != plan["handoff_sha256"]
            or ctx["handoff_sha256"] != model["handoff_sha256"]):
        raise ValueError("Summary lineage or evaluation policy differs from plan")
    policy = provenance["retention_policy"]
    if (policy != plan["retention_policy"] or policy["keep_scores"] != policy["keep_raw_results"]
            or any(type(policy[k]) is not bool or policy[k] != plan[k]
                   for k in ("keep_raw_results", "keep_scores", "keep_pixel_cache"))):
        raise ValueError("Retention policy differs from plan")
    if (provenance["schema"] != "survface-b3-4255-provenance-v1"
            or not provenance.get("recorded_at_kst")
            or set(provenance["git"]) != {"ronbun", "facex_zoo"}
            or provenance["runtime"]["execution"]["seed"] != 8972
            or provenance["training_sources"] != model["training_sources"]
            or any(provenance[k] != plan["provenance"][k] for k in ("git", "runtime", "training_sources"))):
        raise ValueError("Missing or inconsistent execution provenance")
    for label, info in provenance["git"].items():
        if not info.get("snapshot") or not info.get("recorded_at_kst"):
            raise ValueError("Missing source snapshot receipt")
        verify_sources(out, info, label)
    _verify_codecs(out, provenance["codecs"])


def _experiment_summary(table, context, retention_policy, recorded_at_kst):
    completed_tasks, incomplete_tasks = 12, 0
    profile_retrieval = {}
    for prof, grp in table.groupby("profile", sort=True):
        first = grp.iloc[0]
        profile_retrieval[str(prof)] = dict(
            score_space=str(first["score_space"]),
            registered=int(first["registered"]),
            top20_count=int(first["top20_count"]),
            top20_rate=float(first["top20_rate"]),
            rank_fail=int(first["rank_fail"]),
        )
    b_rows = table[table["protocol"] == "B_frozen"]
    a_rows = table[table["protocol"] == "A_matched_fp_diagnostic"]
    summary_payload = dict(
        schema="survface-b3-4255-fbcc-summary-v1",
        recorded_at_kst=recorded_at_kst,
        status="completed" if incomplete_tasks == 0 else "partial",
        status_scope="aggregate_tasks_only",
        run_completion_marker="../COMPLETED.json",
        run_id=context.get("run_id", ""),
        model_id=context.get("model_id", ""),
        checkpoint_epoch=int(context.get("checkpoint_epoch", 10)),
        completed_tasks=int(completed_tasks),
        incomplete_tasks=int(incomplete_tasks),
        total_tasks=int(completed_tasks + incomplete_tasks),
        comparison_rows=int(len(table)),
        experiment_conditions=dict(
            profiles=sorted(table["profile"].unique().tolist()),
            methods=list(METHODS),
            protocols=["A_matched_fp_diagnostic", "B_frozen"],
            target_fpirs=list(reversed(TARGETS)),
            rank_k=20,
            no_direction_removal=True,
            no_origin_fallback=True,
            empirical_only=True,
            formal_split_conformal_guarantee=False,
        ),
        denominators=dict(
            registered=EXPECTED["test_registered_probe"],
            unknown=EXPECTED["test_unknown_probe"],
            test_gallery_images=EXPECTED["test_gallery"],
            test_gallery_identities=3000,
            pq_development_images=EXPECTED["pq_development"],
            pq_development_identities=1255,
            calibration_fit_images=EXPECTED["calibration_fit"],
            calibration_fit_identities=744,
            calibration_safety_images=EXPECTED["calibration_safety"],
            calibration_safety_identities=320,
        ),
        lineage_hashes=dict(
            parent_sha256=context.get("parent_sha256", ""),
            b3_checkpoint_sha256=context.get("b3_checkpoint_sha256", ""),
            b3_backbone_sha256=context.get("b3_backbone_sha256", ""),
            input_manifest_sha256=context.get("input_manifest_sha256", ""),
            handoff_sha256=context.get("handoff_sha256", ""),
        ),
        retention_policy=retention_policy,
        retrieval_by_profile=profile_retrieval,
        protocol_b_target_met_count=int(b_rows["target_met"].sum()),
        protocol_b_total_rows=int(len(b_rows)),
        protocol_a_total_rows=int(len(a_rows)),
        uncertainty_policy=dict(
            protocol_b_method=PROTOCOL_B_CI_METHOD,
            protocol_b_resamples=500,
            protocol_b_seed=8972,
            protocol_b_unit="mated_identity_cluster_3000",
            protocol_b_conditional_on="fixed_gallery_and_calibration_frozen_threshold",
            protocol_b_threshold_uncertainty_included=False,
            protocol_a_method="not_computed",
            protocol_a_omission_reason=PROTOCOL_A_CI_OMISSION_REASON,
            fpir_cluster_ci_omission_reason="28476_anonymous_unknown_probes_lack_identity_ids",
        ),
        analysis_limitations=[
            "Empirical fit+safety calibration does not provide a formal split-conformal or finite-sample FPIR guarantee under test distribution shift.",
            "Single training seed (8972); repeated evaluations on the same test cohort are not independent samples.",
            "Official SurvFace test_unknown_probe contains known byte-exact SHA-256 duplicates with fr_train (87) and test_registered_probe (126); inspect supplementary duplicate sensitivity analysis separately.",
            "When keep_raw_results=False, per-probe safety_and_test_scores.csv.gz is omitted and alternative threshold or duplicate-exclusion recomputation requires re-running evaluation.",
        ],
    )
    summary_payload["summary_bundle"] = dict(
        manifest="../bundle_manifest.json", recommended_upload_order=SUMMARY_RECOMMENDED_ORDER,
        file_count=len(SUMMARY_RECOMMENDED_ORDER), token_estimate_basis="UTF-8 bytes // 3 per file")
    return summary_payload


def _validate_contents(out, fixed=None, matched=None, *, context=None):
    folder = out / "summary"
    source = _source_rows(out / "fixed.csv", fixed)
    diagnostic = _source_rows(out / "matched_fp.csv", matched)
    provenance = _read(folder / "provenance.json")
    _verify_lineage(out, _read(out / "plan.json"), provenance, context)
    expected = collect_table(source, diagnostic, context=provenance["context"])
    _verify_models(provenance["threshold_models"], source, diagnostic)
    if (list(expected.columns) != COMPARISON_COLUMNS or len(expected) != 44 or
            any((path / "comparison.csv").read_bytes() != _csv_bytes(expected) for path in (folder, out))):
        raise ValueError("Summary comparison.csv differs from disk aggregates")
    if not (folder / "HOW_TO_READ.md").stat().st_size or sha(folder / "HOW_TO_READ.md") != sha(out / "HOW_TO_READ.md"):
        raise ValueError("Missing or inconsistent interpretation guide")
    a, b = (expected[expected.protocol == key] for key in ("A_matched_fp_diagnostic", "B_frozen"))
    bounds = ["tpir_ci_low", "tpir_ci_high", "delta_vs_const_ci_low", "delta_vs_const_ci_high"]
    if (len(a) != 20 or len(b) != 24 or a[bounds].notna().any().any() or b[bounds].isna().any().any()
            or not a.tpir_ci_omission_reason.eq(PROTOCOL_A_CI_OMISSION_REASON).all()
            or not b.tpir_ci_method.eq(PROTOCOL_B_CI_METHOD).all()):
        raise ValueError("Invalid protocol A/B confidence intervals")
    if (not (expected.tp + expected.rank_fail + expected.threshold_fail).eq(expected.registered).all()
            or not (expected.fp / expected.unknown <= expected.target_fpir).eq(expected.target_met).all()):
        raise ValueError("Invalid failure decomposition or target flag")
    summary = _read(folder / "experiment_summary.json")
    reconstructed = _experiment_summary(expected, provenance["context"], provenance["retention_policy"],
                                        provenance["recorded_at_kst"])
    if canonical_sha256(summary) != canonical_sha256(reconstructed):
        raise ValueError("Experiment summary differs from source counts, policies or provenance")
    return dict(
        schema="survface-b3-4255-validation-summary-v2", status="passed", rows_checked=44,
        protocol_a_rows=len(a), protocol_b_rows=len(b),
        checks=dict(row_count_44=True, matches_source_fixed_and_matched=True, rank_fail_identity=True,
                    threshold_fail_identity=True, registered_sum_identity=True, unrounded_target_met=True,
                    protocol_a_ci_unshared_and_omitted=True, protocol_b_ci_present=True,
                    threshold_model_bindings=True, lineage_and_retention=True, codec_seals=True),
        checked_source_files={n: sha(out / n) for n in ("plan.json", "fixed.csv", "matched_fp.csv")},
        checked_summary_files={n: sha(folder / n) for n in SUMMARY_RECOMMENDED_ORDER if n != "validation_summary.json"},
    )


def _inventory(out):
    files = {}
    for name in SUMMARY_RECOMMENDED_ORDER:
        path = out / "summary" / name
        size = path.stat().st_size
        files[f"summary/{name}"] = dict(bytes=size, estimated_tokens=size // 3, sha256=sha(path))
    return dict(schema="survface-b3-bundle-manifest-v1", files=files, file_count=len(files),
                recommended_upload_order=list(files), token_estimate_basis="UTF-8 bytes // 3 per file",
                total_bytes=sum(item["bytes"] for item in files.values()),
                total_estimated_tokens=sum(item["estimated_tokens"] for item in files.values()))


def verify_summary_bundle(out, fixed=None, matched=None, *, context=None, require_completed=False):
    """Rebuild from disk. No model loading, inference, calibration or training."""
    out = Path(out)
    expected = _validate_contents(out, fixed, matched, context=context)
    saved = _read(out / "summary/validation_summary.json")
    if not saved.get("verified_at_kst") or saved != dict(expected, verified_at_kst=saved["verified_at_kst"]):
        raise ValueError("Validation receipt differs from recomputed summary checks")
    manifest = _inventory(out)
    if _read(out / "bundle_manifest.json") != manifest:
        raise ValueError("Final summary manifest hash, size or token count mismatch")
    if require_completed or (out / "COMPLETED.json").exists():
        done = _read(out / "COMPLETED.json")
        provenance = _read(out / "summary/provenance.json")
        policy = provenance["retention_policy"]
        names = set(expected["checked_source_files"]) | set(manifest["files"]) | {
            "HOW_TO_READ.md", "comparison.csv", "bundle_manifest.json"}
        if policy["keep_scores"]:
            names.add("safety_and_test_scores.csv.gz")
        if ((out / "safety_and_test_scores.csv.gz").exists() != policy["keep_scores"]
                or done["files"] != {n: sha(out / n) for n in names}
                or done["rows"] != 44 or done["empirical_only"] is not True
                or done["retention_policy"] != policy or done["codecs"] != provenance["codecs"]
                or done["summary_bytes"] != {k: v["bytes"] for k, v in manifest["files"].items()}
                or done["approximate_summary_tokens"] != manifest["total_estimated_tokens"]
                or done["recommended_upload_order"] != manifest["recommended_upload_order"]):
            raise ValueError("Completion receipt differs from final artifacts")
        cache = out / "scratch/pixels/survface_resize_only"
        for name in ("pixels.npy", "quality.npy", "receipt.json"):
            if (cache / name).is_file() != policy["keep_pixel_cache"]:
                raise ValueError("Pixel cache does not match retention policy")
    return saved


def write_summary_bundle(out: Path, table, *, fixed, matched, context, retention_policy, provenance,
                         codecs, threshold_models, completed_tasks=12, incomplete_tasks=0):
    """Issue only a complete summary. The external manifest is written last."""
    out = Path(out)
    if completed_tasks != 12 or incomplete_tasks != 0:
        raise ValueError("A complete bundle requires all 12 profile/target tasks")
    if (out / "COMPLETED.json").exists() or (out / "bundle_manifest.json").exists():
        raise FileExistsError("Refusing to replace an existing run")
    folder = out / "summary"
    folder.mkdir(exist_ok=False)
    for name, rows in (("fixed.csv", fixed), ("matched_fp.csv", matched)):
        path = out / name
        if not path.exists():
            path.write_bytes(_csv_bytes(pd.DataFrame(rows)))
    guide = Path(__file__).resolve().parents[2] / "notebooks/reproduction/README.md"
    shutil.copyfile(guide, folder / "HOW_TO_READ.md")
    (folder / "comparison.csv").write_bytes(_csv_bytes(table))
    for name in ("comparison.csv", "HOW_TO_READ.md"):
        shutil.copyfile(folder / name, out / name)
    recorded = kst_now_iso()
    write_json(folder / "provenance.json", dict(
        schema="survface-b3-4255-provenance-v1", recorded_at_kst=recorded, context=context,
        retention_policy=retention_policy, codecs=codecs, threshold_models=threshold_models, **provenance))
    write_json(folder / "experiment_summary.json", _experiment_summary(table, context, retention_policy, recorded))
    checks = _validate_contents(out, fixed, matched, context=context)
    write_json(folder / "validation_summary.json", dict(checks, verified_at_kst=kst_now_iso()))
    manifest = _inventory(out)
    write_json(out / "bundle_manifest.json", manifest)
    verify_summary_bundle(out, fixed, matched, context=context)
    return dict(summary_dir=str(folder),
                files={key: item["sha256"] for key, item in manifest["files"].items()},
                bytes_by_file={key: item["bytes"] for key, item in manifest["files"].items()},
                total_bytes=manifest["total_bytes"], approximate_summary_tokens=manifest["total_estimated_tokens"],
                recommended_upload_order=manifest["recommended_upload_order"])
