"""Duplicate SHA-256 audit and supplementary sensitivity analysis for SurvFace B3 FBCC.

This module is strictly supplementary and read-only on official artifacts. It never
modifies official splits, retrains FR weights, or refits calibration thresholds on test.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.experiments import facex_direction_calibration as c
from research.experiments import survface_b3_inputs as portable
from research.experiments.facex_direction_study import cut, origin_point
from research.experiments.facex_inputs import write_json
from research.experiments.survface_b3_metrics import METHODS, TARGETS
from research.experiments.survface_b3_table import PROFILES
from research.experiments.survface_b3_provenance import kst_now_iso
from research.runtime.hashing import sha256_file as sha
from research.runtime.storage import artifact_lock

CONDITIONS = (
    "Official",
    "Exclude-Train-Overlap",
    "Exclude-Test-Overlap",
    "Exclude-All-Overlap",
)


def audit_population_duplicates(pop: pd.DataFrame, ledger: list[dict]) -> dict:
    """Audit per-role counts, identity disjointness, and exact SHA-256 overlaps."""
    if pop.image_id.isna().any() or pop.image_id.eq("").any() or not pop.image_id.is_unique:
        raise ValueError("Population image IDs must be unique and nonempty")
    if [str(item["image_id"]) for item in ledger] != pop["image_id"].astype(str).tolist():
        raise ValueError("Image hash ledger order differs from population.csv")
    frame = pop.copy()
    frame["sha256"] = [str(item["sha256"]) for item in ledger]

    role_stats: dict[str, dict] = {}
    within_role_duplicates: dict[str, list[dict]] = {}
    for role, grp in frame.groupby("role", sort=True):
        vc = grp["sha256"].value_counts()
        dup_vc = vc[vc > 1]
        named_mask = grp["source_identity_id"].astype(str).ne("")
        role_stats[str(role)] = dict(
            rows=int(len(grp)),
            unique_sha256=int(len(vc)),
            within_role_duplicate_hashes=int(len(dup_vc)),
            within_role_extra_rows=int((dup_vc - 1).sum()) if len(dup_vc) else 0,
            named_identities=int(grp.loc[named_mask, "source_identity_id"].nunique()),
            anonymous_rows=int((~named_mask).sum()),
            fr_train_rows=int(grp["fr_train"].astype(str).eq("1").sum()),
        )
        if len(dup_vc):
            within_role_duplicates[str(role)] = [
                dict(
                    sha256=str(h),
                    occurrences=int(cnt),
                    image_ids=grp.loc[grp["sha256"] == h, "image_id"].astype(str).tolist(),
                    source_identity_ids=grp.loc[grp["sha256"] == h, "source_identity_id"].astype(str).tolist(),
                )
                for h, cnt in dup_vc.items()
            ]

    # Identity intersections across major named groups
    named_groups = {
        "fr_train": set(frame.loc[frame["fr_train"].astype(str).eq("1"), "source_identity_id"]) - {""},
        "calibration_fit": set(frame.loc[frame["role"].eq("calibration_fit"), "source_identity_id"]) - {""},
        "calibration_safety": set(frame.loc[frame["role"].eq("calibration_safety"), "source_identity_id"]) - {""},
        "test_gallery": set(frame.loc[frame["role"].eq("test_gallery"), "source_identity_id"]) - {""},
        "test_registered_probe": set(frame.loc[frame["role"].eq("test_registered_probe"), "source_identity_id"]) - {""},
        "test_unknown_probe_named": set(frame.loc[frame["role"].eq("test_unknown_probe"), "source_identity_id"]) - {""},
    }
    group_names = list(named_groups.keys())
    identity_overlaps = {}
    for i, left in enumerate(group_names):
        for right in group_names[i + 1:]:
            inter = named_groups[left] & named_groups[right]
            identity_overlaps[f"{left}__vs__{right}"] = int(len(inter))

    def overlap_stats(left_mask: pd.Series, right_mask: pd.Series) -> dict:
        left_df = frame.loc[left_mask]
        right_df = frame.loc[right_mask]
        shared = set(left_df["sha256"]) & set(right_df["sha256"])
        if not shared:
            return dict(
                unique_shared_hashes=0,
                left_affected_rows=0,
                right_affected_rows=0,
                left_multi_occurrence_hashes=0,
                right_multi_occurrence_hashes=0,
                right_named_affected_rows=0,
                right_anonymous_affected_rows=0,
            )
        l_sub = left_df.loc[left_df["sha256"].isin(shared)]
        r_sub = right_df.loc[right_df["sha256"].isin(shared)]
        l_vc = l_sub["sha256"].value_counts()
        r_vc = r_sub["sha256"].value_counts()
        r_anon = r_sub["source_identity_id"].astype(str).eq("")
        return dict(
            unique_shared_hashes=int(len(shared)),
            left_affected_rows=int(len(l_sub)),
            right_affected_rows=int(len(r_sub)),
            left_multi_occurrence_hashes=int((l_vc > 1).sum()),
            right_multi_occurrence_hashes=int((r_vc > 1).sum()),
            right_named_affected_rows=int((~r_anon).sum()),
            right_anonymous_affected_rows=int(r_anon.sum()),
        )

    roles = sorted(frame["role"].unique().tolist())
    pairwise_role_sha256 = {}
    for i, r1 in enumerate(roles):
        for r2 in roles[i + 1:]:
            stat = overlap_stats(frame["role"].eq(r1), frame["role"].eq(r2))
            if stat["unique_shared_hashes"] > 0:
                pairwise_role_sha256[f"{r1}__vs__{r2}"] = stat

    fr_train_mask = frame["fr_train"].astype(str).eq("1")
    fit_mask = frame["role"].eq("calibration_fit")
    safety_mask = frame["role"].eq("calibration_safety")
    test_all_mask = frame["role"].str.startswith("test_")
    test_gal_mask = frame["role"].eq("test_gallery")
    test_reg_mask = frame["role"].eq("test_registered_probe")
    test_unk_mask = frame["role"].eq("test_unknown_probe")

    macro_sha256_overlaps = {
        "fr_train__vs__test_unknown_probe": overlap_stats(fr_train_mask, test_unk_mask),
        "test_registered_probe__vs__test_unknown_probe": overlap_stats(test_reg_mask, test_unk_mask),
        "test_gallery__vs__test_unknown_probe": overlap_stats(test_gal_mask, test_unk_mask),
        "calibration_fit__vs__official_test": overlap_stats(fit_mask, test_all_mask),
        "calibration_safety__vs__official_test": overlap_stats(safety_mask, test_all_mask),
        "fr_train_or_test_registered__vs__test_unknown_probe": overlap_stats(fr_train_mask | test_reg_mask, test_unk_mask),
    }

    unk_df = frame.loc[test_unk_mask]
    train_hashes = set(frame.loc[fr_train_mask, "sha256"])
    reg_hashes = set(frame.loc[test_reg_mask, "sha256"])
    all_hashes = train_hashes | reg_hashes

    excluded_sets = {
        "Official": {
            "unique_excluded_hashes": 0,
            "excluded_unknown_sample_ids": [],
        },
        "Exclude-Train-Overlap": {
            "unique_excluded_hashes": int(len(train_hashes & set(unk_df["sha256"]))),
            "excluded_unknown_sample_ids": unk_df.loc[unk_df["sha256"].isin(train_hashes), "image_id"].astype(str).tolist(),
        },
        "Exclude-Test-Overlap": {
            "unique_excluded_hashes": int(len(reg_hashes & set(unk_df["sha256"]))),
            "excluded_unknown_sample_ids": unk_df.loc[unk_df["sha256"].isin(reg_hashes), "image_id"].astype(str).tolist(),
        },
        "Exclude-All-Overlap": {
            "unique_excluded_hashes": int(len(all_hashes & set(unk_df["sha256"]))),
            "excluded_unknown_sample_ids": unk_df.loc[unk_df["sha256"].isin(all_hashes), "image_id"].astype(str).tolist(),
        },
    }

    return dict(
        schema="survface-b3-duplicate-audit-v1",
        recorded_at_kst=kst_now_iso(),
        total_rows=int(len(frame)),
        total_unique_sha256=int(frame["sha256"].nunique()),
        role_stats=role_stats,
        within_role_duplicates=within_role_duplicates,
        identity_overlaps=identity_overlaps,
        pairwise_role_sha256=pairwise_role_sha256,
        macro_sha256_overlaps=macro_sha256_overlaps,
        anonymous_unknown_probe_count=int(unk_df["source_identity_id"].astype(str).eq("").sum()),
        anonymous_unknown_limitation=(
            "Anonymous test_unknown_probe rows lack source_identity_id; only byte-exact SHA-256 duplicates "
            "can be detected for them, not same-identity or near-duplicate visual matches."
        ),
        condition_exclusions={
            name: dict(
                unique_excluded_hashes=info["unique_excluded_hashes"],
                excluded_unknown_queries=len(info["excluded_unknown_sample_ids"]),
            )
            for name, info in excluded_sets.items()
        },
        _excluded_sample_ids={name: set(info["excluded_unknown_sample_ids"]) for name, info in excluded_sets.items()},
    )


def _verified_scores(scores, pop):
    """Bind each saved test query to exactly one population row before exclusions."""
    if set(scores) != set(PROFILES):
        raise ValueError("Expected exactly Origin, PQ32 and PQ64 saved scores")
    roles = ("test_registered_probe", "test_unknown_probe")
    roster = pop.loc[pop.role.isin(roles), ["image_id", "identity_id", "role"]].reset_index(drop=True)
    mated = roster.role.eq(roles[0]).to_numpy()
    if not mated.any() or mated.all():
        raise ValueError("Both registered and unknown queries are required")
    expected_keys = {(target, stage) for target in TARGETS for stage in METHODS}
    groups = {}
    for profile, frame in scores.items():
        if (not frame.profile.eq(profile).all() or not frame.role.isin(roles).all()
                or not frame.target.isin(TARGETS).all() or not frame.stage.isin(METHODS).all()
                or ("score_space" in frame and not frame.score_space.eq(PROFILES[profile]).all())):
            raise ValueError(f"Unexpected score profile, space, role, target or method: {profile}")
        indices = frame.groupby(["target", "stage"], sort=False).indices
        if set(indices) != expected_keys or any(len(i) != len(roster) for i in indices.values()):
            raise ValueError(f"Missing or repeated saved test queries for {profile}")
        groups[profile] = indices
        base = None
        for key, index in indices.items():
            part = frame.iloc[index].reset_index(drop=True)
            if (part.sample_id.isna().any() or not part.sample_id.is_unique
                    or not np.array_equal(part.sample_id, roster.image_id)
                    or not np.array_equal(part.identity_id, roster.identity_id)
                    or not np.array_equal(part.role, roster.role)):
                raise ValueError(f"Query ID, identity, role or order differs from population: {profile}, {key}")
            if (part.is_mated.dtype != bool or part.top_k_correct.dtype != bool
                    or not np.array_equal(part.is_mated, mated)):
                raise ValueError(f"Invalid mated or Top-20 flag: {profile}, {key}")
            top = part.top_k_correct.to_numpy()
            genuine = part.true_identity_score.to_numpy(dtype=float)
            score = part.score.to_numpy(dtype=float)
            tau = part.threshold.to_numpy(dtype=float)
            if ((top & ~mated).any() or not np.isfinite(genuine[top]).all()
                    or not np.isnan(genuine[~top]).all() or (genuine[top] > score[top]).any()
                    or not np.isfinite(score).all() or not np.isfinite(tau).all()
                    or (key[1] == "continuous_const" and not (tau == tau[0]).all())):
                raise ValueError(f"Invalid genuine, search or threshold values: {profile}, {key}")
            if "true_identity_rank" in part:
                rank = part.true_identity_rank.to_numpy(dtype=float)
                if (not np.isnan(rank[~top]).all() or not np.isin(rank[top], np.arange(1, 21)).all()):
                    raise ValueError(f"Invalid Top-20 rank: {profile}, {key}")
            for field, event in (("accepted_top_score", score >= tau),
                                 ("identification_success", top & (genuine >= tau))):
                if field in part and (part[field].dtype != bool or not np.array_equal(part[field], event)):
                    raise ValueError(f"Saved {field} disagrees with scores: {profile}, {key}")
            fields = ["top_k_correct", "score", "true_identity_score"]
            fields.extend(k for k in ("true_identity_rank", "winning_gallery_key", "fiqa_score") if k in part)
            if base is None:
                base = part[fields]
            elif not base.equals(part[fields]):
                raise ValueError(f"Retrieval fields differ across methods or targets: {profile}, {key}")
    return roster, groups


def compute_duplicate_sensitivity(
    scores_by_profile: dict[str, pd.DataFrame],
    pop: pd.DataFrame,
    ledger: list[dict],
    *,
    expected_official: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Evaluate Official and 3 duplicate-exclusion conditions over saved test scores.

    Protocol A recomputes the admissible FP budget and matched-FP / ROC cutoffs under
    the updated unknown denominator. Protocol B strictly keeps calibration-frozen
    thresholds unchanged and only re-tallies test outcomes.
    """
    audit = audit_population_duplicates(pop, ledger)
    excluded_map: dict[str, set[str]] = audit["_excluded_sample_ids"]
    roster, groups = _verified_scores(scores_by_profile, pop)
    unknown_ids = set(roster.loc[roster.role.eq("test_unknown_probe"), "image_id"])
    n_registered = len(roster) - len(unknown_ids)

    rows: list[dict] = []
    for condition in CONDITIONS:
        excluded_ids = excluded_map[condition]
        excl_meta = audit["condition_exclusions"][condition]
        keep = ~roster.image_id.isin(excluded_ids).to_numpy()
        if (not excluded_ids <= unknown_ids or int((~keep).sum()) != excl_meta["excluded_unknown_queries"]
                or len(unknown_ids) <= len(excluded_ids)):
            raise ValueError("Duplicate exclusions must remove exactly the named unknown queries")
        for profile, score_space in PROFILES.items():
            df = scores_by_profile[profile]
            origin = profile == "origin_1024"
            for target in sorted(TARGETS, reverse=True):
                by_stage = {stage: df.iloc[groups[profile][target, stage][keep]].reset_index(drop=True)
                            for stage in METHODS}
                base = by_stage[METHODS[0]]
                mated = base["is_mated"].astype(bool).to_numpy()
                rank_ok_all = base["top_k_correct"].astype(bool).to_numpy()
                registered = int(mated.sum())
                unknown = int((~mated).sum())
                if registered != n_registered or unknown != len(unknown_ids) - len(excluded_ids):
                    raise ValueError("Incorrect registered or unknown denominator after exclusion")
                top20_count = int((mated & rank_ok_all).sum())
                rank_fail = registered - top20_count

                # Protocol A: same-FP diagnostic under updated unknown denominator
                if origin:
                    cutoff = float(cut(base["score"].astype(float), mated, target))
                    point = origin_point(base, cutoff)
                    tp = int(point["true_positive_count"])
                    fp = int(point["false_positive_count"])
                    threshold_fail = top20_count - tp
                    if tp + rank_fail + threshold_fail != registered:
                        raise ValueError("Origin A failure decomposition mismatch")
                    if fp > math.floor(target * unknown):
                        raise ValueError("Origin A exceeded admissible FP budget")
                    rows.append(dict(
                        condition=condition,
                        excluded_unique_hashes=excl_meta["unique_excluded_hashes"],
                        excluded_unknown_queries=excl_meta["excluded_unknown_queries"],
                        profile=profile,
                        protocol="A_matched_fp_diagnostic",
                        method="origin_cosine_roc",
                        score_space=score_space,
                        target_fpir=float(target),
                        registered=registered,
                        unknown=unknown,
                        top20_count=top20_count,
                        top20_rate=top20_count / registered,
                        tp=tp,
                        fp=fp,
                        tpir_at_20=tp / registered,
                        actual_fpir=fp / unknown,
                        target_met=bool((fp / unknown) <= target),
                        rank_fail=rank_fail,
                        threshold_fail=threshold_fail,
                        threshold_refitted_on_test=False,
                        diagnostic_budget_recomputed=True,
                    ))
                else:
                    residual = {}
                    for stage in METHODS:
                        sub = by_stage[stage]
                        s_arr = sub["score"].to_numpy(dtype=np.float64)
                        g_arr = sub["true_identity_score"].to_numpy(dtype=np.float64)
                        tau = sub["threshold"].to_numpy(dtype=np.float64)
                        residual[stage] = (s_arr[~mated] - tau[~mated], g_arr[mated] - tau[mated])
                    matched_rows = c.matched_fp(residual, rank_ok_all[mated], target)
                    if len({r["matched_fp"] for r in matched_rows}) != 1:
                        raise ValueError("PQ matched_fp counts disagreed across methods")
                    for mrow in matched_rows:
                        tp = int(mrow["tp"])
                        fp = int(mrow["matched_fp"])
                        threshold_fail = top20_count - tp
                        if tp + rank_fail + threshold_fail != registered:
                            raise ValueError("PQ A failure decomposition mismatch")
                        rows.append(dict(
                            condition=condition,
                            excluded_unique_hashes=excl_meta["unique_excluded_hashes"],
                            excluded_unknown_queries=excl_meta["excluded_unknown_queries"],
                            profile=profile,
                            protocol="A_matched_fp_diagnostic",
                            method=str(mrow["stage"]),
                            score_space=score_space,
                            target_fpir=float(target),
                            registered=registered,
                            unknown=unknown,
                            top20_count=top20_count,
                            top20_rate=top20_count / registered,
                            tp=tp,
                            fp=fp,
                            tpir_at_20=tp / registered,
                            actual_fpir=fp / unknown,
                            target_met=bool((fp / unknown) <= target),
                            rank_fail=rank_fail,
                            threshold_fail=threshold_fail,
                            threshold_refitted_on_test=False,
                            diagnostic_budget_recomputed=True,
                        ))

                # Protocol B: strictly frozen calibration thresholds, re-tallied only
                for stage in METHODS:
                    sub = by_stage[stage]
                    s_arr = sub["score"].to_numpy(dtype=np.float64)
                    g_arr = sub["true_identity_score"].to_numpy(dtype=np.float64)
                    tau = sub["threshold"].to_numpy(dtype=np.float64)
                    tp = int((mated & rank_ok_all & (g_arr >= tau)).sum())
                    fp = int(((~mated) & (s_arr >= tau)).sum())
                    threshold_fail = top20_count - tp
                    if tp + rank_fail + threshold_fail != registered:
                        raise ValueError("B failure decomposition mismatch")
                    rows.append(dict(
                        condition=condition,
                        excluded_unique_hashes=excl_meta["unique_excluded_hashes"],
                        excluded_unknown_queries=excl_meta["excluded_unknown_queries"],
                        profile=profile,
                        protocol="B_frozen",
                        method=stage,
                        score_space=score_space,
                        target_fpir=float(target),
                        registered=registered,
                        unknown=unknown,
                        top20_count=top20_count,
                        top20_rate=top20_count / registered,
                        tp=tp,
                        fp=fp,
                        tpir_at_20=tp / registered,
                        actual_fpir=fp / unknown,
                        target_met=bool((fp / unknown) <= target),
                        rank_fail=rank_fail,
                        threshold_fail=threshold_fail,
                        threshold_refitted_on_test=False,
                        diagnostic_budget_recomputed=False,
                    ))

    table = pd.DataFrame(rows)
    key_cols = ["profile", "protocol", "method", "target_fpir"]
    official = table.loc[table["condition"].eq("Official"), key_cols + ["tp", "fp", "tpir_at_20", "actual_fpir", "target_met"]].rename(
        columns={
            "tp": "official_tp",
            "fp": "official_fp",
            "tpir_at_20": "official_tpir_at_20",
            "actual_fpir": "official_actual_fpir",
            "target_met": "official_target_met",
        }
    )
    table = table.merge(official, on=key_cols, how="left", validate="many_to_one")
    table["delta_tp_vs_official"] = table["tp"] - table["official_tp"]
    table["delta_fp_vs_official"] = table["fp"] - table["official_fp"]
    table["delta_tpir_pp_vs_official"] = 100.0 * (table["tpir_at_20"] - table["official_tpir_at_20"])
    table["delta_fpir_pp_vs_official"] = 100.0 * (table["actual_fpir"] - table["official_actual_fpir"])
    table["target_met_changed"] = table["target_met"] != table["official_target_met"]

    if len(table) != 176 or table.duplicated(["condition", *key_cols]).any():
        raise ValueError("Expected 44 distinct rows per condition")
    frozen = table[table.protocol.eq("B_frozen")]
    if (frozen.delta_tp_vs_official.ne(0).any() or (frozen.delta_fp_vs_official > 0).any()
            or (-frozen.delta_fp_vs_official > frozen.excluded_unknown_queries).any()):
        raise ValueError("Frozen thresholds changed registered results or added false positives")
    if expected_official is not None:
        columns = key_cols + ["tp", "fp", "registered", "unknown", "top20_count", "top20_rate",
                              "tpir_at_20", "actual_fpir", "target_met", "score_space"]
        columns += [k for k in ("rank_fail", "threshold_fail") if k in expected_official]
        off_cur = table.loc[table.condition.eq("Official"), columns].sort_values(key_cols).reset_index(drop=True)
        off_exp = expected_official[columns].sort_values(key_cols).reset_index(drop=True)
        if not off_cur.equals(off_exp):
            raise ValueError("Recomputed Official rows disagree with expected official comparison table")

    public_audit = {k: v for k, v in audit.items() if not k.startswith("_")}
    public_audit["verified_query_groups"] = sum(len(index) for index in groups.values())
    public_audit["queries_per_group"] = len(roster)
    return table, public_audit


def _load_stage3_test_scores(run_dir: Path, profiles: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    cols = ["sample_id", "identity_id", "role", "score", "is_mated", "top_k_correct",
            "true_identity_score", "true_identity_rank", "winning_gallery_key", "fiqa_score",
            "profile", "score_space", "target", "stage", "threshold", "accepted_top_score", "identification_success"]
    df = pd.read_csv(
        run_dir / "safety_and_test_scores.csv.gz",
        usecols=cols,
        dtype={"sample_id": str, "identity_id": str, "role": str, "profile": str, "stage": str},
        float_precision="round_trip", keep_default_na=False,
        na_values={"true_identity_score": [""], "true_identity_rank": [""]},
    )
    df = df.loc[df["role"].isin(("test_registered_probe", "test_unknown_probe")) & df["stage"].isin(METHODS)].copy()
    result = {}
    for prof in profiles:
        sub = df.loc[df["profile"].eq(prof)].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Profile {prof} not found in {run_dir}")
        result[prof] = sub
    return result


def run_historical_sensitivity(
    input_dir: Path,
    pq32_dir: Path,
    pq64_dir: Path,
    output_dir: Path,
    *,
    data_root: Path | None = None,
) -> Path:
    """Read-only sensitivity analysis on stored PQ32 and PQ64 stage-3 score ledgers."""
    input_dir = Path(input_dir).resolve()
    pq32_dir = Path(pq32_dir).resolve()
    pq64_dir = Path(pq64_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing derived analysis directory: {output_dir}")

    # Verify input bundle and historical run seals (read-only)
    root = Path(data_root).resolve() if data_root is not None else Path("F:/face_datasets")
    _, pop, ledger = portable.load_bundle(input_dir, root)

    pq32_done = json.loads((pq32_dir / "COMPLETED.json").read_text(encoding="utf-8"))
    for name in ("fixed.csv", "matched_fp.csv", "safety_and_test_scores.csv.gz", "plan.json"):
        portable.check(pq32_dir / name, pq32_done["files"][name])

    pq64_rec = json.loads((pq64_dir / "report_recovery_v1/REPORT_RECOVERED.json").read_text(encoding="utf-8"))
    if pq64_rec.get("stage") != "comparison_only" or pq64_rec.get("row_count") != 44:
        raise ValueError("Expected PQ64 comparison-only recovery receipt")
    for name in ("fixed.csv", "matched_fp.csv", "safety_and_test_scores.csv.gz", "plan.json", "FAILED.json", "run_stage3.py"):
        portable.check(pq64_dir / name, pq64_rec["input_sha256"][name])
    portable.check(pq64_dir / "report_recovery_v1/comparison.csv", pq64_rec["files"]["comparison.csv"])
    expected_official = pd.read_csv(pq64_dir / "report_recovery_v1/comparison.csv", float_precision="round_trip")

    p32, p64 = (json.loads((root / "plan.json").read_bytes()) for root in (pq32_dir, pq64_dir))
    if (p64["audit"]["source_completion_sha"] != sha(pq32_dir / "COMPLETED.json")
            or p64["audit"]["source_files"] != pq32_done["files"]
            or any(p64[k] != p32[k] for k in ("model", "targets", "input_manifest_sha", "threshold_policy"))
            or p32["model"]["classes"] != 4255 or p32["model"]["epoch"] != 10
            or p32["model"]["roles_sha256"] != portable.ROLES or p32["targets"] != list(TARGETS)):
        raise ValueError("Historical PQ32/PQ64 source or model lineage mismatch")
    s32 = _load_stage3_test_scores(pq32_dir, ("origin_1024", "pq_1024_m32_b8"))
    s64 = _load_stage3_test_scores(pq64_dir, ("origin_1024", "pq_1024_m64_b8"))
    # Verify exact Origin score parity between PQ32 and PQ64 runs
    pd.testing.assert_frame_equal(s32["origin_1024"], s64["origin_1024"], check_exact=True)

    scores_by_profile = {
        "origin_1024": s32["origin_1024"],
        "pq_1024_m32_b8": s32["pq_1024_m32_b8"],
        "pq_1024_m64_b8": s64["pq_1024_m64_b8"],
    }
    table, audit = compute_duplicate_sensitivity(scores_by_profile, pop, ledger, expected_official=expected_official)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(output_dir):
        output_dir.mkdir(exist_ok=False)
        csv_path = output_dir / "duplicate_sensitivity.csv"
        table.to_csv(csv_path, index=False, float_format="%.17g")
        write_json(output_dir / "duplicate_audit.json", audit)

        non_official = table.loc[table["condition"].ne("Official")]
        b_non_official = non_official.loc[non_official["protocol"].eq("B_frozen")]
        a_non_official = non_official.loc[non_official["protocol"].eq("A_matched_fp_diagnostic")]

        summary = dict(
            schema="survface-b3-duplicate-sensitivity-summary-v1",
            recorded_at_kst=kst_now_iso(),
            supplementary_only=True,
            replaces_official_protocol=False,
            rows=int(len(table)),
            conditions=list(CONDITIONS),
            official_44_row_parity_verified=True,
            condition_exclusions=audit["condition_exclusions"],
            max_abs_delta_tpir_pp_protocol_a=float(a_non_official["delta_tpir_pp_vs_official"].abs().max()),
            max_abs_delta_fpir_pp_protocol_a=float(a_non_official["delta_fpir_pp_vs_official"].abs().max()),
            max_abs_delta_tpir_pp_protocol_b=float(b_non_official["delta_tpir_pp_vs_official"].abs().max()),
            max_abs_delta_fpir_pp_protocol_b=float(b_non_official["delta_fpir_pp_vs_official"].abs().max()),
            max_abs_delta_fp_protocol_b=int(b_non_official["delta_fp_vs_official"].abs().max()),
            target_met_changed_rows=int(non_official["target_met_changed"].sum()),
            target_met_changed_details=non_official.loc[
                non_official["target_met_changed"],
                ["condition", "profile", "protocol", "method", "target_fpir", "official_actual_fpir", "actual_fpir"],
            ].to_dict(orient="records"),
            sources=dict(
                input_dir=str(input_dir),
                input_manifest_sha256=sha(input_dir / "manifest.json"),
                pq32_dir=str(pq32_dir),
                pq32_scores_sha256=pq32_done["files"]["safety_and_test_scores.csv.gz"],
                pq64_dir=str(pq64_dir),
                pq64_scores_sha256=pq64_rec["input_sha256"]["safety_and_test_scores.csv.gz"],
                official_comparison_sha256=pq64_rec["files"]["comparison.csv"],
            ),
            limitations=[
                "Supplementary sensitivity analysis only; does not replace the official QMUL-SurvFace evaluation protocol.",
                "Isolates test-side duplicate unknown query exclusion without retraining the 4,255-ID FR backbone or recomputing calibration_gallery templates.",
                "Protocol B keeps calibration-frozen thresholds strictly unchanged; no threshold refitting is performed on test.",
                "28,476 anonymous test_unknown_probe queries lack source_identity_id; only byte-exact SHA-256 duplicates can be detected for them.",
            ],
        )
        write_json(output_dir / "duplicate_sensitivity_summary.json", summary)

        guide = (
            "# SurvFace B3 동일 이미지 중복 민감도 분석 (보충 분석)\n\n"
            "이 디렉터리는 공식 QMUL-SurvFace 평가 프로토콜을 대체하지 않는 **보충 민감도 분석** 결과입니다.\n\n"
            "## 분석 조건\n"
            "- `Official`: 공식 시험 전체 (등록 60,423건, 미등록 121,736건)\n"
            "- `Exclude-Train-Overlap`: `fr_train==1` 이미지와 SHA-256이 일치하는 미등록 시험 질의 제외\n"
            "- `Exclude-Test-Overlap`: `test_registered_probe` 이미지와 SHA-256이 일치하는 미등록 시험 질의 제외\n"
            "- `Exclude-All-Overlap`: 위 두 조건의 합집합에 해당하는 미등록 시험 질의 제외\n\n"
            "## A/B 정책\n"
            "- `A_matched_fp_diagnostic`: 제외 후 변경된 미등록 분모에서 `floor(target * unknown)` 예산과 동점 보존 규칙으로 재산출.\n"
            "- `B_frozen`: 기존 744 fit + 320 safety 보정 임계값을 **재적합 없이 그대로 고정**하고 시험 오탐/실제 FPIR만 재집계.\n\n"
            "## 파일 구성 및 권장 읽기 순서\n"
            "1. `HOW_TO_READ.md`\n"
            "2. `duplicate_sensitivity_summary.json`\n"
            "3. `duplicate_audit.json`\n"
            "4. `duplicate_sensitivity.csv` (4조건 × 44행 = 176행)\n"
            "5. `COMPLETED.json`\n\n"
            "## 해석 한계\n"
            "- 저장된 테스트 점수를 기반으로 테스트 측 중복 미등록 질의 제외 효과만 분리 검증했습니다. "
            "4,255명 FR 모델 재학습이나 `calibration_gallery` 재계산은 포함하지 않습니다.\n"
            "- 익명 미등록 질의 28,476건은 `source_identity_id`가 없어 바이트 완전 일치(SHA-256)만 검출 가능합니다.\n"
        )
        (output_dir / "HOW_TO_READ.md").write_text(guide, encoding="utf-8")

        files = ["HOW_TO_READ.md", "duplicate_sensitivity_summary.json", "duplicate_audit.json", "duplicate_sensitivity.csv"]
        file_hashes = {n: sha(output_dir / n) for n in files}
        file_bytes = {n: (output_dir / n).stat().st_size for n in files}
        write_json(output_dir / "COMPLETED.json", dict(
            status="completed",
            recorded_at_kst=kst_now_iso(),
            rows=int(len(table)),
            files=file_hashes,
            bytes_by_file=file_bytes,
            approximate_tokens=sum(file_bytes.values()) // 3,
            token_estimate="UTF-8 bytes // 3",
        ))
    return output_dir
