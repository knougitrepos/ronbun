"""Within-run contrasts for the control study. Rates are fractions; deltas are percentage points."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

# UCFace (IEEE TIFS 2024, Table I / Supplement Table XIII) MobileFaceNet 1024D VGGFace2 baseline (5-run mean, %).
UCFACE_TABLE_I_REFERENCE = {
    "cosface": {
        "tinyface": {False: 73.16, True: 67.05},
        "scface": {"1": 83.30, "2": 97.30, "3": 96.90, "all": 92.50},
        "survface": {0.20: 28.51, 0.10: 23.53, 0.05: 19.33, 0.01: 13.15},
    },
    "arcface": {
        "tinyface": {False: 73.39, True: 67.36},
        "scface": {"1": 83.60, "2": 97.15, "3": 96.80, "all": 92.52},
        "survface": {0.20: 26.73, 0.10: 21.80, 0.05: 18.84, 0.01: 12.21},
    },
    "magface": {
        "tinyface": {False: 73.33, True: 67.52},
        "scface": {"1": 86.55, "2": 97.35, "3": 97.50, "all": 93.80},
        "survface": {0.20: 29.85, 0.10: 24.80, 0.05: 19.01, 0.01: 13.87},
    },
    "adaface": {
        "tinyface": {False: 73.16, True: 67.32},
        "scface": {"1": 85.80, "2": 97.35, "3": 97.50, "all": 93.55},
        "survface": {0.20: 29.10, 0.10: 24.15, 0.05: 19.44, 0.01: 13.42},
    },
}


def _loss_from_alias(alias: str, uid: str = "") -> str:
    for h in ("arcface", "cosface", "magface", "adaface"):
        if h in str(alias).lower() or str(uid).lower().startswith(h):
            return h
    return ""


def verify_alignment_ranks(input_index):
    """Check native-cohort Rank-1 for the two released single-seed checkpoints."""
    from threadpoolctl import threadpool_limits
    from research.experiments.facex_inputs import read_inputs
    from research.experiments.facex_workflow import evaluate_rank
    from research.runtime.hashing import sha256_file

    expected = {"arcface-17aec48d7fb653e5ee0b": ("scface", {False: (1020, 1200)}),
                "arcface-d9e71f85b07b1e7540f4": ("tinyface", {False: (2297, 3728), True: (2071, 3728)})}
    index = json.loads(Path(input_index).read_text(encoding="utf-8"))
    verified = {}
    for job, entry in index["inputs"].items():
        alias, dataset = job.split("/")
        uid = index["identity"]["models"][alias]
        if uid not in expected:
            continue
        native, counts = expected[uid]
        if dataset != native:
            raise ValueError(f"Alignment control {alias} cannot be evaluated on {dataset}")
        folder = Path(entry["path"])
        manifest = folder / "manifest.json"
        if sha256_file(manifest) != entry["manifest_sha256"]:
            raise ValueError("Alignment control input no longer matches the index")
        _, population, vectors, _, _ = read_inputs(folder, expected_uid=uid,
            expected_population_hash=index["identity"]["populations"][dataset])
        with threadpool_limits(limits=2):
            scores, _, _ = evaluate_rank(population, vectors, {"origin_1024": ("origin", None, {"payload_bytes": 4096})}, dataset)
        rows = scores.loc[scores["rank"].eq(1) & scores.distance.eq("all")]
        actual = {r.distractors: (r.success_count, r.probe_count) for r in rows.itertuples()}
        if actual != counts:
            raise ValueError(f"{dataset} control differs from the original diagnostic: {actual} vs {counts}")
        verified[alias] = actual
    return verified


def write_survface_config(baseline_yaml, control_export, registry, output):
    """Register a completed control and select the matching baseline under identical evaluation settings."""
    from research.embeddings.facex_zoo import _read_validated_export, register_facex_export
    from research.embeddings.manifests import read_model_spec
    from research.experiments.facex_workflow import _config
    from research.runtime.storage import artifact_lock

    cfg = _config(baseline_yaml)
    alias = "survface_arcface_s8972"
    baseline = cfg["models"][alias]
    spec = read_model_spec(Path(cfg["project_root"]) / baseline["spec"])
    _, reference, _ = _read_validated_export(spec.checkpoint.path)
    _, control, _ = _read_validated_export(control_export)
    if (control["head"] != "arcface" or control["dataset"] != "survface" or control["seed"] != 8972
            or any(control[k] != reference[k] for k in ("head", "dataset", "seed", "parent_hash", "epochs",
                                                         "preprocessing", "protocol_record"))
            or reference["source_config"]["head"]["margin_am"] != 0):
        raise ValueError("Control model or reference lineage differs")
    trained = control["source_config"]["head"]
    expected_margin = 1 - math.cos(0.6)
    if (trained["margin_arc"] != 0.6 or trained["margin_am"] != round(expected_margin, 4)
            or control["execution_settings"]["heads"]["arcface"]["margin_am"] != expected_margin):
        raise ValueError("Control has a different ArcFace margin")
    # Check the canonical scientific configuration independently of the output paths.
    def invariant(meta):
        cfg = meta["source_config"].copy()
        cfg.pop("config_hash", None)
        cfg["head"] = {k: v for k, v in cfg["head"].items() if k != "margin_am"}
        return cfg
    if invariant(control) != invariant(reference):
        raise ValueError("Additional model or training settings differ between controls")
    if control["execution_settings"]["augmentation"] != reference["execution_settings"]["augmentation"]:
        raise ValueError("Training augmentation differs between controls")
    path = register_facex_export(control_export, registry)
    cfg["datasets"] = ["survface"]
    cfg["models"] = {alias: {**baseline, "evaluation_datasets": ["survface"]},
                     "survface_arcface_margin_s8972": dict(training_dataset="survface", evaluation_datasets=["survface"],
                                                           spec=str(path))}
    content = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(output):
        if output.exists():
            if output.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Different config already exists: {output}")
            return output
        with TemporaryDirectory(dir=output.parent) as staging:
            pending = Path(staging) / output.name
            pending.write_text(content, encoding="utf-8")
            pending.replace(output)
    return output


_ROC_RATES = ("origin_test_roc_tpir_at_20", "origin_test_roc_fpir")
_ROC_KEYS = ["model_uid", "model_alias", "target_fpir", "mated_count", "non_mated_count"]
_ROC_TAIL = "unknown_cosine_ge_095_count"


def _survface_origin_rows(metrics):
    required = {"dataset", "compression_profile", "method", *_ROC_KEYS} - {"model_alias"}
    columns = [*_ROC_KEYS, *_ROC_RATES, _ROC_TAIL]
    if not required <= set(metrics):
        return pd.DataFrame(columns=columns)
    origin = metrics.loc[
        metrics.dataset.eq("survface") & metrics.compression_profile.eq("origin_1024")
    ].reset_index(drop=True)
    dedicated = origin.loc[origin.method.eq("origin_test_roc")].reindex(columns=columns).copy()
    for diagnostic, metric in zip(_ROC_RATES, ("tpir", "realized_fpir")):
        if metric in origin:
            dedicated[diagnostic] = dedicated[diagnostic].fillna(origin.loc[dedicated.index, metric])
    legacy = origin.loc[origin.method.eq("global_safe")].reindex(columns=columns).dropna(subset=list(_ROC_RATES))
    keys = ["model_uid", "target_fpir"]
    if dedicated.empty:
        rows = legacy
    elif legacy.empty:
        rows = dedicated
    else:
        legacy = legacy.loc[~pd.MultiIndex.from_frame(legacy[keys]).isin(pd.MultiIndex.from_frame(dedicated[keys]))]
        rows = pd.concat([dedicated, legacy], ignore_index=True) if not legacy.empty else dedicated
    if (rows.duplicated(keys).any()
            or not rows[_ROC_RATES[0]].between(0, 1).all()
            or not rows[_ROC_RATES[1]].between(0, rows.target_fpir).all()):
        raise ValueError("SurvFace Origin test ROC has duplicate operating points or violates its target FPIR or valid rate bounds")
    return rows.sort_values(["model_uid", "target_fpir"], ascending=[True, False]).reset_index(drop=True)


def legacy_fr_seen_calibration(result):
    """Identify saved SurvFace fits whose calibration cohort was used for FR training."""
    from research.calibration.continuous import FBCC_METHODS

    metrics = result["metrics"]
    manifest = result["manifest"]
    if (not isinstance(metrics, pd.DataFrame) or not {"dataset", "method"} <= set(metrics)
            or not (metrics.dataset.eq("survface") & metrics.method.isin(FBCC_METHODS)).any()):
        return False
    contract = manifest.get("contract", {})
    config = contract.get("config", {})
    scope = config.get("model_scope", {})
    handoff = config.get("handoff", "")
    local_training = scope.get("populations", {}).get("survface", {}).get("local_training")
    if (scope.get("calibration_unseen_in_fr") is False or scope.get("protocol_scope") == "paper_table1"
            or scope.get("purpose") == "paper_baseline"
            or "paper_baseline_v1" in str(handoff).replace("\\", "/").split("/")
            or local_training == [5319, 220888]):
        return True
    pinned = contract.get("inputs", {}).get("identity", {}).get("handoff")
    if handoff and pinned and Path(handoff).is_file():
        from research.protocols.facex_handoff import calibration_is_fr_seen, load_handoff
        from research.runtime.hashing import sha256_file
        if sha256_file(handoff) == pinned:
            return calibration_is_fr_seen(*load_handoff(handoff).get("survface", (None, None)))
    return False


def _survface_control_table(surv):
    keys = _ROC_KEYS + ["compression_profile", "score_space"]
    rates = ["tpir", "realized_fpir", "target_met_on_test"]
    counts = ["true_positive_count", "false_positive_count"]
    use_const = surv.method.eq("continuous_const").any()
    values = [*rates, *counts] if use_const else rates
    methods = [("global_safe", "global"), ("continuous_fiqa", "continuous")]
    if use_const:
        methods.insert(1, ("continuous_const", "const"))
    g = surv.loc[surv.method.eq("global_safe")]
    origin = g.loc[g.compression_profile.eq("origin_1024"), _ROC_KEYS + ["tpir"]]
    table = origin.rename(columns={"tpir": "origin_global_tpir"})
    for method, suffix in methods:
        part = surv.loc[surv.method.eq(method), keys + values].rename(columns={c: f"{c}_{suffix}" for c in values})
        table = (part.merge(table, on=_ROC_KEYS, validate="many_to_one") if method == "global_safe"
                 else table.merge(part, on=keys, how="left", validate="one_to_one"))
    table["compression_change_pp"] = 100 * (table.tpir_global - table.origin_global_tpir)
    table["calibration_change_pp"] = 100 * (table.tpir_continuous - table.tpir_global)
    table["both_target_met"] = table.target_met_on_test_global.eq(True) & table.target_met_on_test_continuous.eq(True)
    if use_const:
        table["estimator_change_pp"] = 100 * (table.tpir_const - table.tpir_global)
        table["quality_change_pp"] = 100 * (table.tpir_continuous - table.tpir_const)
        table["all_three_target_met"] = table.both_target_met & table.target_met_on_test_const.eq(True)
        return table[keys + ["origin_global_tpir", *[f"{c}_{suffix}" for _, suffix in methods for c in values],
                             "compression_change_pp", "estimator_change_pp", "quality_change_pp", "calibration_change_pp",
                             "both_target_met", "all_three_target_met"]]
    return table[keys + ["origin_global_tpir", "tpir_global", "compression_change_pp", "tpir_continuous",
                        "calibration_change_pp", "realized_fpir_global", "realized_fpir_continuous", "both_target_met"]]


def _pair_control_table(pair):
    from research.calibration.continuous import FBCC_METHODS
    from research.experiments.facex_workflow import analysis_overview

    keys = ["dataset", "group", "model_alias", "model_uid", "compression_profile", "target_fmr"]
    pooled = analysis_overview(pair.loc[pair.method.isin(FBCC_METHODS)])
    values = {"pooled_tar": "tar", "pooled_fmr": "fmr", "target_exceeded_rows": "folds_exceeding_target",
              "realized_rate_max": "max_fold_fmr", "evaluation_rows": "folds_total"}
    table = pooled[keys].drop_duplicates()
    for method in FBCC_METHODS:
        part = pooled.loc[pooled.method.eq(method)]
        if not part.empty:
            part = part[keys + list(values)].rename(columns={c: f"{label}_{method}" for c, label in values.items()})
            table = table.merge(part, on=keys, how="left", validate="one_to_one")
    if {"tar_continuous_const", "tar_continuous_fiqa"} <= set(table):
        table["quality_change_pp"] = 100 * (table.tar_continuous_fiqa - table.tar_continuous_const)
    return table


def control_tables(result):
    metrics = result["metrics"]
    if result["manifest"].get("study_stage") == "calibration_size":
        return {}
    tables = {}
    rank = metrics.loc[metrics.dataset.isin(["scface", "tinyface"])].copy()
    if not rank.empty:
        rank = rank.loc[rank["rank"].eq(1) & rank.distance.eq("all")]
        keys = ["dataset", "model_uid", "distractors", "probe_count"]
        origin = rank.loc[rank.compression_profile.eq("origin_1024"), keys + ["recognition_rate"]]
        rank = rank.merge(origin.rename(columns={"recognition_rate": "origin_rank1"}), on=keys, validate="many_to_one")
        rank["rank1_change_pp"] = 100 * (rank.recognition_rate - rank.origin_rank1)
        tables["Rank-1 · Origin / compression"] = rank[["dataset", "model_alias", "compression_profile", "distractors",
                                                         "success_count", "probe_count", "origin_rank1", "recognition_rate", "rank1_change_pp"]]
    surv = metrics.loc[metrics.dataset.eq("survface")]
    orig_surv = _survface_origin_rows(metrics)
    if not orig_surv.empty:
        tables["SurvFace · Origin test ROC"] = orig_surv
    if not surv.empty and not legacy_fr_seen_calibration(result) and surv.method.eq("global_safe").any():
        tables["SurvFace · compression / calibration"] = _survface_control_table(surv)
    pair = metrics.loc[metrics.dataset.isin(["lfw", "rfw"])]
    if not pair.empty:
        tables["Pair verification (LFW/RFW) · compression / calibration"] = _pair_control_table(pair)

    ref_rows = []
    scope_pops = (result.get("manifest", {}).get("contract", {}).get("config", {})
                  .get("model_scope", {}).get("populations", {}))
    if not rank.empty:
        orig_rank = metrics.loc[metrics.dataset.isin(["scface", "tinyface"])
                                & metrics.compression_profile.eq("origin_1024")
                                & metrics["rank"].eq(1)].copy()
        for r in orig_rank.itertuples():
            loss = _loss_from_alias(getattr(r, "model_alias", ""), getattr(r, "model_uid", ""))
            if loss not in UCFACE_TABLE_I_REFERENCE:
                continue
            ds = r.dataset
            cond = str(r.distance) if ds == "scface" else bool(r.distractors)
            paper_val = UCFACE_TABLE_I_REFERENCE[loss][ds].get(cond)
            if paper_val is None:
                continue
            local_pct = 100.0 * float(r.recognition_rate)
            pop_info = scope_pops.get(ds, {}).get("local_training")
            ref_rows.append(dict(
                dataset=ds,
                condition=f"d={cond}" if ds == "scface" else ("w/ distractor" if cond else "w/o distractor"),
                loss=loss,
                model_alias=r.model_alias,
                local_train_ids=pop_info[0] if pop_info else None,
                local_origin_pct=round(local_pct, 2),
                ucface_table1_pct=paper_val,
                local_minus_paper_pp=round(local_pct - paper_val, 2),
            ))
    if not orig_surv.empty:
        for r in orig_surv.itertuples():
            loss = _loss_from_alias(getattr(r, "model_alias", ""), getattr(r, "model_uid", ""))
            if loss not in UCFACE_TABLE_I_REFERENCE:
                continue
            fpir = round(float(r.target_fpir), 2)
            paper_val = UCFACE_TABLE_I_REFERENCE[loss]["survface"].get(fpir)
            if paper_val is None:
                continue
            local_pct = 100.0 * float(r.origin_test_roc_tpir_at_20)
            pop_info = scope_pops.get("survface", {}).get("local_training")
            ref_rows.append(dict(
                dataset="survface",
                condition=f"FPIR={fpir:.2f} (test ROC TPIR@20)",
                loss=loss,
                model_alias=r.model_alias,
                local_train_ids=pop_info[0] if pop_info else None,
                local_origin_pct=round(local_pct, 2),
                ucface_table1_pct=paper_val,
                local_minus_paper_pp=round(local_pct - paper_val, 2),
            ))
    if ref_rows:
        tables["UCFace Table I · Origin reference comparison"] = pd.DataFrame(ref_rows)
    return tables


def notebook_control_table(title, table):
    """Group operating rates by method for the notebook's comparison views."""
    survface = title == "SurvFace · compression / calibration" and "tpir_const" in table
    pair = title == "Pair verification (LFW/RFW) · compression / calibration"
    if not (survface or pair):
        return table
    identity = {("조건", "모델"): table.model_alias, ("조건", "압축"): table.compression_profile}

    def rate(values):
        return values.map(lambda value: f"{value:.3%}" if pd.notna(value) else "—")

    if survface:
        view = {**identity, ("조건", "목표 FPIR"): rate(table.target_fpir),
                ("분모", "등록"): table.mated_count.astype(int), ("분모", "미등록"): table.non_mated_count.astype(int),
                ("Origin", "Global TPIR"): rate(table.origin_global_tpir)}
        for method, suffix in (("global_safe", "global"), ("continuous_const", "const"), ("continuous_fiqa", "continuous")):
            for label, metric, count in (("TPIR (성공)", "tpir", "true_positive_count"),
                                         ("FPIR (오수락)", "realized_fpir", "false_positive_count")):
                view[method, label] = [f"{r:.3%} ({int(n):,})" if pd.notna(r) and pd.notna(n) else "—"
                                       for r, n in zip(table[f"{metric}_{suffix}"], table[f"{count}_{suffix}"], strict=True)]
            view[method, "목표"] = table[f"target_met_on_test_{suffix}"].map({True: "충족", False: "초과"}).fillna("—")
        for label, column in (("압축", "compression_change_pp"), ("추정기", "estimator_change_pp"),
                              ("화질", "quality_change_pp")):
            view["TPIR 차이 (%p)", label] = table[column].round(3)
        return pd.DataFrame(view)

    from research.calibration.continuous import FBCC_METHODS

    view = {("조건", "데이터셋"): table.dataset, ("조건", "그룹"): table.group, **identity,
            ("조건", "목표 FMR"): rate(table.target_fmr)}
    for method in FBCC_METHODS:
        if f"tar_{method}" in table:
            view[method, "합산 TAR"] = rate(table[f"tar_{method}"])
            view[method, "합산 FMR"] = rate(table[f"fmr_{method}"])
            exceeded, totals = table[f"folds_exceeding_target_{method}"], table[f"folds_total_{method}"]
            view[method, "초과 fold"] = [f"{int(n)}/{int(total)}" if pd.notna(n) and pd.notna(total) else "—"
                                         for n, total in zip(exceeded, totals, strict=True)]
            view[method, "최대 fold FMR"] = rate(table[f"max_fold_fmr_{method}"])
    if "quality_change_pp" in table:
        view["TAR 차이 (%p)", "화질"] = table.quality_change_pp.round(3)
    return pd.DataFrame(view)


_SURV_DIAGNOSTIC_TARGET_PAIRS = ((.01, .05), (.05, .10), (.10, .20))
_SURV_DETAIL_COLUMNS = ["sample_id", "is_mated", "top_k_correct", "score", "true_identity_score",
                        "applied_threshold", "accepted", "genuine_accepted"]


def _read_detail(result, alias, dataset, filename, columns):
    relative = f"details/{alias}_{dataset}/{filename}"
    if relative not in result["manifest"]["files"]:
        return None
    frame = pd.read_csv(Path(result["report_dir"]) / relative, usecols=columns,
                        dtype={"sample_id": str}, float_precision="round_trip")
    if frame.sample_id.isna().any() or not frame.sample_id.is_unique:
        raise ValueError(f"Saved details require non-null, unique sample IDs: {relative}")
    return frame.set_index("sample_id")


def _duplicate_probe_ids(result, alias, dataset, uid):
    """Use the pinned input ledger and roles, without opening embeddings or images."""
    from research.runtime.hashing import sha256_file

    entry = result["manifest"]["contract"].get("inputs", {}).get("inputs", {}).get(f"{alias}/{dataset}")
    if not entry:
        return None
    path = Path(entry["path"])
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _pinned_json(manifest_path, entry["manifest_sha256"], "diagnostic input manifest")
    if (manifest["status"] != "completed" or not (path / "COMPLETED").is_file()
            or manifest.get("model_uid") != uid or manifest.get("dataset") != dataset):
        raise ValueError(f"Diagnostic input lineage differs for {alias}/{dataset}")
    files = manifest["files"]
    sources = ("population.csv", "image_hashes.jsonl")
    if not all(name in files and (path / name).is_file() for name in sources):
        return None
    for name in sources:
        if sha256_file(path / name) != files[name]:
            raise ValueError(f"Diagnostic input changed for {alias}/{dataset}: {name}")
    roles = pd.read_csv(path / "population.csv", usecols=["image_id", "role"], dtype=str, keep_default_na=False)
    ledger = pd.read_json(path / "image_hashes.jsonl", lines=True, dtype={"image_id": str, "sha256": str})
    images = roles.merge(ledger[["image_id", "sha256"]], on="image_id", validate="one_to_one")
    if (len(images) != len(roles) or len(images) != len(ledger)
            or not images.sha256.str.fullmatch(r"[0-9a-f]{64}", na=False).all()):
        raise ValueError(f"Image hash ledger coverage differs for {alias}/{dataset}")
    probes = images.loc[images.role.isin(("test_registered_probe", "test_unknown_probe")), "image_id"]
    repeated = images.loc[images.sha256.duplicated(keep=False)]
    role_counts = repeated.groupby("sha256").role.nunique()
    shared = set(role_counts.loc[role_counts.gt(1)].index)
    return set(probes), set(images.loc[images.sha256.isin(shared), "image_id"]).intersection(probes)


def _without_duplicates(frame, evidence, condition, counters):
    expected, duplicates = evidence
    if set(frame.index) != expected:
        raise ValueError("Saved details and pinned official query cohort differ")
    removed = frame.index.isin(duplicates)
    for metric, eligible, success, official_count, official_total in counters:
        total, count = int(eligible.sum()), int((eligible & success).sum())
        if (count, total) != (official_count, official_total):
            raise ValueError(f"Saved detail decisions disagree with the official {metric} counts")
        keep = eligible & ~removed
        retained, successes = int(keep.sum()), int((keep & success).sum())
        yield dict(**condition, metric=metric, official_successes=count, official_queries=total,
                   official_rate=count / total, excluded_queries=total - retained,
                   retained_successes=successes, retained_queries=retained,
                   retained_rate=successes / retained if retained else np.nan, diagnostic_only=True)


def _iso_fp_row(frames, condition):
    """Highest common feasible test false-accept count, keeping tied scores together."""
    from decimal import Decimal
    from research.calibration.rejection import choose_non_mated_fpir_threshold

    anchor = frames["global_safe"]
    mated = anchor.is_mated.to_numpy(dtype=bool)
    top_k = anchor.top_k_correct.to_numpy(dtype=bool)
    nneg, npos = int((~mated).sum()), int(mated.sum())
    budget = int(Decimal(str(condition["target_fpir"])) * nneg)
    common_counts = np.arange(budget + 1)
    residuals = {}
    for method, frame in frames.items():
        _check_survface_cohort(anchor, frame)
        tau = frame.applied_threshold.to_numpy()
        non_mated = frame.score.to_numpy()[~mated] - tau[~mated]
        genuine = frame.true_identity_score.to_numpy()[mated] - tau[mated]
        _, ties = np.unique(non_mated, return_counts=True)
        common_counts = np.intersect1d(common_counts, np.r_[0, np.cumsum(ties[::-1])], assume_unique=True)
        residuals[method] = (non_mated, genuine)
    matched = int(common_counts[-1])
    row = dict(**condition, requested_false_positive_budget=budget, matched_false_positive_count=matched,
               non_mated_count=nneg, mated_count=npos, realized_fpir=matched / nneg,
               diagnostic_only=True, deployment_threshold=False)
    for method, (non_mated, genuine) in residuals.items():
        cutoff = choose_non_mated_fpir_threshold(non_mated, np.zeros(nneg, dtype=bool), matched / nneg)
        if int((non_mated >= cutoff).sum()) != matched:
            raise ValueError("Iso-FP did not reproduce the common false-accept count")
        count = int((top_k[mated] & (genuine >= cutoff)).sum())
        row.update({f"true_positive_count_{method}": count, f"tpir_{method}": count / npos})
    row["quality_change_pp"] = 100 * (row["tpir_continuous_fiqa"] - row["tpir_continuous_const"])
    return row


def _check_survface_cohort(left, right):
    if any(not left[col].equals(right[col]) for col in ("is_mated", "top_k_correct", "score", "true_identity_score")):
        raise ValueError("SurvFace diagnostics require the same queries, ranks and scores within a profile")


def _survface_detail_diagnostics(result, surv, inversion, iso_fp, sensitivity, missing):
    from research.calibration.continuous import FBCC_METHODS

    for (alias, uid), model in surv.groupby(["model_alias", "model_uid"], sort=False):
        evidence = _duplicate_probe_ids(result, alias, "survface", uid)
        if evidence is None:
            missing.add(f"survface/{alias}")
        for (profile, space), part in model.groupby(["compression_profile", "score_space"], sort=False):
            previous, previous_target = {}, None
            condition = dict(dataset="survface", model_alias=alias, model_uid=uid, compression_profile=profile,
                             score_space=space)
            for target, group in part.groupby("target_fpir", sort=True):
                frames = {}
                for row in group.itertuples():
                    frame = _read_detail(result, alias, "survface", f"{profile}_{row.method}_{target}.csv", _SURV_DETAIL_COLUMNS)
                    if frame is None:
                        continue
                    mated = frame.is_mated
                    success = frame.top_k_correct & frame.genuine_accepted
                    if evidence is not None:
                        counters = [("TPIR@20", mated, success, row.true_positive_count, row.mated_count),
                                    ("FPIR", ~mated, frame.accepted, row.false_positive_count, row.non_mated_count)]
                        sensitivity.extend(_without_duplicates(frame, evidence,
                            dict(**condition, method=row.method, target_fpir=target), counters))
                    if row.method in FBCC_METHODS:
                        frames[row.method] = frame
                    if (previous_target, target) in _SURV_DIAGNOSTIC_TARGET_PAIRS and row.method in previous:
                        strict = previous[row.method]
                        _check_survface_cohort(strict, frame)
                        inversion.append(dict(**condition, method=row.method, strict_target_fpir=previous_target,
                            relaxed_target_fpir=target,
                            unknown_strict_only_count=int((~mated & strict.accepted & ~frame.accepted).sum()),
                            registered_strict_only_correct_count=int((mated & strict.top_k_correct
                                                                      & strict.genuine_accepted & ~success).sum()),
                            non_mated_count=int((~mated).sum()), mated_count=int(mated.sum()),
                            comparison_basis="independently fitted target operating points"))
                if set(frames) == set(FBCC_METHODS):
                    iso_fp.append(_iso_fp_row(frames, dict(**condition, target_fpir=target)))
                previous, previous_target = frames, target


def _tinyface_detail_sensitivity(result, tiny, sensitivity, missing):
    for (alias, uid), model in tiny.groupby(["model_alias", "model_uid"], sort=False):
        evidence = _duplicate_probe_ids(result, alias, "tinyface", uid)
        if evidence is None:
            missing.add(f"tinyface/{alias}")
            continue
        for (profile, space, distractors), group in model.groupby(["compression_profile", "score_space", "distractors"], sort=False):
            frame = _read_detail(result, alias, "tinyface", f"{profile}_distractors_{int(distractors)}_probes.csv",
                                 ["sample_id", "true_identity_rank"])
            if frame is None:
                continue
            condition = dict(dataset="tinyface", model_alias=alias, model_uid=uid, compression_profile=profile,
                             score_space=space, distractors=bool(distractors))
            eligible = np.ones(len(frame), dtype=bool)
            counters = [(f"Rank-{int(row.rank)}", eligible, frame.true_identity_rank.le(row.rank),
                         row.success_count, row.probe_count) for row in group.itertuples()]
            sensitivity.extend(_without_duplicates(frame, evidence, condition, counters))


def auxiliary_diagnostic_tables(result):
    """Read-only tables for a completed report already validated by read_results."""
    manifest, metrics = result["manifest"], result["metrics"]
    if (manifest.get("keep_raw_results") is False
            or not any(name.startswith("details/") for name in manifest.get("files", {}))):
        return {}, ["이 보고서에는 검증된 상세 CSV가 없어 사후 진단표를 생략합니다."]
    if not metrics.dataset.isin(["survface", "tinyface"]).any():
        return {}, ["사후 진단표에는 SurvFace 또는 TinyFace 평가가 필요합니다."]
    surv = metrics.loc[metrics.dataset.eq("survface")]
    if legacy_fr_seen_calibration(result):
        surv = surv.loc[surv.method.eq("origin_test_roc")]
    tiny = metrics.loc[metrics.dataset.eq("tinyface")]
    inversion, iso_fp, sensitivity, missing = [], [], [], set()
    _survface_detail_diagnostics(result, surv, inversion, iso_fp, sensitivity, missing)
    _tinyface_detail_sensitivity(result, tiny, sensitivity, missing)
    tables = {title: pd.DataFrame(rows) for title, rows in (
        ("(5-A) SurvFace · 목표별 독립 적합 운영점의 판정 역전", inversion),
        ("SurvFace · 사후 동등 오탐(Iso-FP) TPIR@20", iso_fp),
        ("SurvFace / TinyFace · 역할 간 동일 바이트 중복 제외 민감도", sensitivity),
    ) if rows}
    notes = []
    if not surv.empty and not iso_fp:
        notes.append("동등 오탐 비교에는 같은 목표의 세 보정법 상세 CSV가 모두 필요합니다.")
    if missing:
        notes.append("입력 해시 원장을 읽을 수 없어 중복 제외 표를 생략한 조건 · " + ", ".join(sorted(missing)))
    if not tables and not notes:
        notes.append("이 보고서의 상세 CSV와 사후 진단 대상 조건이 일치하는 행이 없습니다.")
    return tables, notes


def survface_origin_roc_table(result, *, expected_model_uid=None):
    """Extract all four Table I FPIR points per model, or for a pinned model."""
    metrics = result["metrics"]
    if expected_model_uid is not None:
        metrics = metrics.loc[metrics["model_uid"].eq(expected_model_uid)]
    rows = _survface_origin_rows(metrics)
    points = {0.01, 0.05, 0.10, 0.20}
    if rows.empty or any(set(group.target_fpir) != points for _, group in rows.groupby("model_uid")):
        raise ValueError("Expected all four FPIR operating points (0.20, 0.10, 0.05, 0.01) per SurvFace Origin model")
    cols = [
        "target_fpir",
        "model_uid",
        "mated_count",
        "non_mated_count",
        "origin_test_roc_tpir_at_20",
        "origin_test_roc_fpir",
        "unknown_cosine_ge_095_count",
    ]
    if rows[["model_uid", "mated_count", "non_mated_count"]].isna().any().any():
        raise ValueError("Missing SurvFace Origin test ROC columns or values")
    return rows[cols]


def _pinned_json(path, digest, label):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Pinned {label} SHA-256 mismatch: {path}")
    document = json.loads(content)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object for {label}: {path}")
    return document


def _load_report_export_meta(manifest, alias, expected_uid):
    from research.embeddings.facex_zoo import _read_validated_export, _spec_from_metadata
    from research.embeddings.manifests import read_model_spec
    from research.experiments.facex_inventory import completed_inventory_rows

    cfg = manifest["contract"]["config"]
    inv = cfg.get("model_inventory")
    if not isinstance(inv, dict) or not inv.get("path") or not inv.get("sha256"):
        raise ValueError(f"Report lacks a pinned model inventory for {alias}")
    inventory = _pinned_json(inv["path"], inv["sha256"], "model inventory")
    rows = completed_inventory_rows(inventory)
    selection = inventory["selection"]
    planned = dict(run_id=alias, dataset="survface", head="magface", recipe="full_fr_resize_only", seed=8972)
    scope = selection.get("reproduction_scope")
    report_scope = cfg.get("model_scope", {})
    if (inventory["schema"] != "facex-model-inventory-v2" or selection.get("schema") != "facex-selection-v2"
            or selection.get("rows") != [planned] or selection.get("purpose") != "diagnostic_control"
            or report_scope.get("evaluation_phase") != "origin_reference"
            or scope != {k: v for k, v in report_scope.items() if k != "evaluation_phase"}):
        raise ValueError(f"Inventory selection or scope differs from the Origin report for {alias}")
    row = rows[0]
    models = cfg.get("models", {})
    if not isinstance(models, dict) or set(models) != {alias}:
        raise ValueError(f"Report models differ from the single inventory entry for {alias}")
    entry = models[alias]
    if not isinstance(entry, dict) or not entry.get("spec"):
        raise ValueError(f"Report manifest lacks model spec for {alias}")
    if (entry.get("training_dataset") != row.get("training_dataset") or row.get("training_dataset") != "survface"
            or entry.get("evaluation_datasets") != row.get("evaluation_datasets") or row.get("evaluation_datasets") != ["survface"]):
        raise ValueError(f"Inventory training or evaluation dataset differs for {alias}")
    spec = read_model_spec(Path(cfg["project_root"]) / entry["spec"])
    if spec.model_uid != expected_uid or spec.embedding_dim != 1024:
        raise ValueError(f"Model spec UID or dimension differs from the evaluated 1024D model for {alias}")
    if (not row.get("export") or Path(row["export"]).resolve() != Path(spec.checkpoint.path).resolve()
            or row.get("sha256") != spec.checkpoint.sha256):
        raise ValueError(f"Inventory export path or SHA-256 differs from the evaluated model spec for {alias}")
    path, meta, _ = _read_validated_export(spec.checkpoint.path)
    if (_spec_from_metadata(path, meta, "rgb").model_uid != expected_uid
            or any(meta.get(k) != v for k, v in planned.items())
            or not row.get("source_checkpoint") or not meta.get("source_checkpoint")
            or Path(row["source_checkpoint"]).resolve() != Path(meta["source_checkpoint"]).resolve()
            or row.get("source_sha256") != meta["source_sha256"]):
        raise ValueError(f"Inventory model or source checkpoint differs from the verified export for {alias}")
    return spec, meta


def _survface_input_snapshot(manifest, alias, model_uid, export_meta):
    from research.experiments.facex_inputs import input_transform_from_metadata
    from research.runtime.hashing import sha256_file

    inputs = manifest["contract"]["inputs"]
    entry = inputs.get("inputs", {}).get(f"{alias}/survface")
    if not isinstance(entry, dict) or not entry.get("path") or not entry.get("manifest_sha256"):
        raise ValueError(f"Report lacks a pinned SurvFace input manifest for {model_uid}")
    folder = Path(entry["path"])
    snapshot = _pinned_json(folder / "manifest.json", entry["manifest_sha256"], "SurvFace input manifest")
    if snapshot.get("status") != "completed" or not (folder / "COMPLETED").is_file():
        raise ValueError(f"Incomplete SurvFace input for {model_uid}")
    if (snapshot.get("model_uid") != model_uid or snapshot.get("dataset") != "survface"
            or snapshot.get("embedding_dim") != 1024
            or snapshot.get("population_hash") != inputs["identity"]["populations"]["survface"]):
        raise ValueError(f"SurvFace input model, dataset, dimension or population differs for {model_uid}")
    transform = input_transform_from_metadata(export_meta)
    if snapshot.get("transform") != transform:
        raise ValueError(f"SurvFace input transform differs from its export for {model_uid}")
    ledger = "image_hashes.jsonl"
    digest = snapshot.get("files", {}).get(ledger)
    if not digest or sha256_file(folder / ledger) != digest:
        raise ValueError(f"SurvFace image ledger differs from its input manifest for {model_uid}")
    return digest, transform


_WD_ZERO_SCHEMA = "facex-finetune-weight-decay-control-v1"
_OUTPUT_BN_SCHEMA = "facex-finetune-output-bn-control-v1"
_WD_ZERO_FREEZE_BIAS_SCHEMA = "facex-finetune-wd-zero-freeze-bias-control-v1"
_DETACH_MARGIN_SCHEMA = "facex-finetune-detach-margin-control-v1"


def _read_export_weights(spec):
    from research.embeddings.facex_zoo import _read_validated_export

    _, _, state_dict = _read_validated_export(spec.checkpoint.path)
    return state_dict


def _valid_finetune_control_spec(ft_control, ctrl_binding, expected_schema):
    if (
        not isinstance(ft_control, dict)
        or ft_control.get("schema") != expected_schema
        or ft_control.get("purpose") != "diagnostic_control"
        or ft_control.get("parent_sha256") != ctrl_binding.get("sha256")
    ):
        return False
    if expected_schema == _WD_ZERO_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.weight_decay"
            and ft_control.get("reference_value") == 0.0001
            and ft_control.get("control_value") == 0.0
        )
    if expected_schema == _OUTPUT_BN_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.output_bn_freeze_bias+output_bn_weight_decay"
            and ft_control.get("reference_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "output_bn_weight_decay": None}
            and ft_control.get("control_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": True, "output_bn_weight_decay": 0.0}
        )
    if expected_schema == _WD_ZERO_FREEZE_BIAS_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.weight_decay+output_bn_freeze_bias"
            and ft_control.get("reference_value") == {"weight_decay": 0.0001, "output_bn_freeze_bias": False}
            and ft_control.get("control_value") == {"weight_decay": 0.0, "output_bn_freeze_bias": True}
        )
    if expected_schema == _DETACH_MARGIN_SCHEMA:
        return (
            ft_control.get("changed_parameter")
            == "training.weight_decay+output_bn_freeze_bias+heads.magface.detach_margin_norm"
            and ft_control.get("reference_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "detach_margin_norm": False}
            and ft_control.get("control_value")
            == {"weight_decay": 0.0, "output_bn_freeze_bias": True, "detach_margin_norm": True}
        )
    return False


def _validate_survface_control_pair(
    reference_result,
    control_result,
    *,
    expected_schema,
    schema_label,
    verify_exports=True,
):
    if verify_exports is not True:
        raise ValueError("The fine-tune WD comparison requires verified model and input artifacts")
    alias = "survface_magface_full_fr_resize_only_s8972"
    ref_manifest = reference_result.get("manifest", {})
    ctrl_manifest = control_result.get("manifest", {})
    if ref_manifest.get("status") != "completed" or ctrl_manifest.get("status") != "completed":
        raise ValueError("Both reference and control reports must be completed")
    if ref_manifest.get("run_uid") == ctrl_manifest.get("run_uid"):
        raise ValueError("Control report must differ from reference report")

    ref_cfg = ref_manifest.get("contract", {}).get("config", {})
    ctrl_cfg = ctrl_manifest.get("contract", {}).get("config", {})
    ref_scope = ref_cfg.get("model_scope", {})
    ctrl_scope = ctrl_cfg.get("model_scope", {})
    ref_inputs = ref_manifest.get("contract", {}).get("inputs", {}).get("identity", {})
    ctrl_inputs = ctrl_manifest.get("contract", {}).get("inputs", {}).get("identity", {})

    ctrl_binding = ctrl_scope.get("parent_binding")
    ft_control = ctrl_scope.get("finetune_control")
    if (
        ctrl_scope.get("purpose") != "diagnostic_control"
        or ctrl_scope.get("evaluation_phase") != "origin_reference"
        or ctrl_scope.get("calibration_unseen_in_fr") is not False
        or ctrl_scope.get("populations", {}).get("survface", {}).get("local_training") != [5319, 220888]
        or not isinstance(ctrl_binding, dict)
        or len(str(ctrl_binding.get("sha256", ""))) != 64
        or not _valid_finetune_control_spec(ft_control, ctrl_binding, expected_schema)
    ):
        raise ValueError(f"Control report does not match verified {schema_label} provenance")

    ctrl_models = ctrl_inputs.get("models", {})
    if list(ctrl_models) != [alias] or ctrl_inputs.get("datasets") != ["survface"]:
        raise ValueError("Control report must evaluate only the single SurvFace full-FR MagFace model")
    ctrl_uid = ctrl_models[alias]

    ref_uid_expected = ft_control.get("reference_model_uid")
    ref_sha_expected = ft_control.get("reference_sha256")
    if not isinstance(ref_uid_expected, str) or not ref_uid_expected.strip() or len(str(ref_sha_expected or "")) != 64:
        raise ValueError("Control finetune_control provenance lacks pinned reference model UID or checkpoint SHA-256")
    if (
        ref_scope.get("purpose") != "diagnostic_control"
        or ref_scope.get("finetune_control") is not None
        or ref_scope.get("parent_binding") != ctrl_binding
        or ref_scope.get("calibration_unseen_in_fr") is not False
        or ref_scope.get("populations", {}).get("survface", {}).get("local_training") != [5319, 220888]
    ):
        raise ValueError("Reference report does not match the pinned WD=0 Parent ft_wd=0.0001 baseline")
    if (ref_inputs.get("models") != {alias: ref_uid_expected} or ref_uid_expected == ctrl_uid
            or ref_inputs.get("datasets") != ["survface"]):
        raise ValueError("Reference report must select the pinned reference_model_uid alone on SurvFace")
    ref_report_decl = ft_control.get("reference_report")
    if ref_report_decl and Path(ref_report_decl).name != ref_manifest.get("run_uid"):
        raise ValueError("Reference report run_uid differs from finetune_control.reference_report")

    if (
        not ref_inputs.get("handoff")
        or ref_inputs.get("handoff") != ctrl_inputs.get("handoff")
        or not ref_inputs.get("populations", {}).get("survface")
        or ref_inputs.get("populations", {}).get("survface") != ctrl_inputs.get("populations", {}).get("survface")
    ):
        raise ValueError("Reference and control reports differ in handoff or SurvFace test population hash")

    ctrl_spec, ctrl_meta = _load_report_export_meta(ctrl_manifest, alias, ctrl_uid)
    _, ref_meta = _load_report_export_meta(ref_manifest, alias, ref_uid_expected)
    expected_ctrl_wd = (
        0.0
        if expected_schema in (_WD_ZERO_SCHEMA, _WD_ZERO_FREEZE_BIAS_SCHEMA, _DETACH_MARGIN_SCHEMA)
        else 0.0001
    )
    for meta, expected_wd, expected_control in ((ctrl_meta, expected_ctrl_wd, ft_control), (ref_meta, 0.0001, None)):
        source = meta["source_config"]
        campaign = meta["execution_settings"]["campaign"]
        if (meta.get("epochs") != 40 or meta.get("parent_hash") != ctrl_binding["sha256"]
                or source.get("parent_hash") != ctrl_binding["sha256"]
                or source.get("training", {}).get("weight_decay") != expected_wd
                or campaign.get("parent_binding") != ctrl_binding or campaign.get("finetune_control") != expected_control):
            raise ValueError(f"Export fails WD=0 Parent / fine-tune weight_decay={expected_wd} verification")
    ctrl_src_tr = ctrl_meta["source_config"].get("training", {})
    ctrl_exec_tr = ctrl_meta["execution_settings"].get("training")
    ref_src_tr = ref_meta["source_config"].get("training", {})
    ctrl_src_head = ctrl_meta["source_config"].get("head", {})
    ref_src_head = ref_meta["source_config"].get("head", {})
    ctrl_exec_heads = ctrl_meta["execution_settings"].get("heads")
    ctrl_exec_mag = ctrl_exec_heads.get("magface") if isinstance(ctrl_exec_heads, dict) else None
    has_ctrl_detach = (
        ctrl_src_head.get("detach_margin_norm") is True
        or (isinstance(ctrl_exec_mag, dict) and ctrl_exec_mag.get("detach_margin_norm") is True)
    )
    if expected_schema != _DETACH_MARGIN_SCHEMA and has_ctrl_detach:
        raise ValueError("Non-detach-margin control export must not enable heads.magface.detach_margin_norm")
    if ref_src_head.get("detach_margin_norm") is True:
        raise ValueError("Reference baseline export must not enable heads.magface.detach_margin_norm")
    if expected_schema == _OUTPUT_BN_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") != 0.0
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails output BN control source_config regularization verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0001)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is None
            or float(ctrl_exec_tr.get("output_bn_weight_decay")) != 0.0
        ):
            raise ValueError("Export fails output BN control execution_settings regularization verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("Output BN control export weights must retain bn.bias frozen at exact zero")
    elif expected_schema == _WD_ZERO_FREEZE_BIAS_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") is not None
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails WD=0 + freeze-bias control source_config regularization verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails WD=0 + freeze-bias control execution_settings regularization verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("WD=0 + freeze-bias control export weights must retain bn.bias frozen at exact zero")
    elif expected_schema == _DETACH_MARGIN_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") is not None
            or ctrl_src_head.get("detach_margin_norm") is not True
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails detach-margin control source_config verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails detach-margin control execution_settings regularization verification")
        if isinstance(ctrl_exec_heads, dict) and (
            not isinstance(ctrl_exec_mag, dict) or ctrl_exec_mag.get("detach_margin_norm") is not True
        ):
            raise ValueError("Export fails detach-margin control execution_settings detach_margin_norm verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("Detach-margin control export weights must retain bn.bias frozen at exact zero")
    elif (
        ctrl_src_tr.get("output_bn_freeze_bias") is True
        or ctrl_src_tr.get("output_bn_weight_decay") is not None
        or (
            isinstance(ctrl_exec_tr, dict)
            and (ctrl_exec_tr.get("output_bn_freeze_bias") is True or ctrl_exec_tr.get("output_bn_weight_decay") is not None)
        )
    ):
        raise ValueError("WD=0 control export must not carry output BN freeze/split parameters")

    if ref_meta["source_sha256"] != ref_sha_expected or ctrl_meta["source_sha256"] == ref_sha_expected:
        raise ValueError("Evaluated exports do not match the pinned reference checkpoint and a distinct control")

    ref_ledger, ref_transform = _survface_input_snapshot(ref_manifest, alias, ref_uid_expected, ref_meta)
    ctrl_ledger, ctrl_transform = _survface_input_snapshot(ctrl_manifest, alias, ctrl_uid, ctrl_meta)
    if ref_ledger != ctrl_ledger:
        raise ValueError("Reference and control SurvFace image ledgers differ")
    if ref_transform != ctrl_transform:
        raise ValueError("Reference and control SurvFace input transforms differ")

    ref_roc = survface_origin_roc_table(reference_result, expected_model_uid=ref_uid_expected)
    ctrl_roc = survface_origin_roc_table(control_result, expected_model_uid=ctrl_uid)
    for key in ("mated_count", "non_mated_count"):
        ref_vals = ref_roc.sort_values("target_fpir")[key].to_numpy()
        ctrl_vals = ctrl_roc.sort_values("target_fpir")[key].to_numpy()
        if (ref_vals != ctrl_vals).any():
            raise ValueError("Reference and control test cohort counts differ")
    return dict(
        ref_uid=ref_uid_expected,
        ctrl_uid=ctrl_uid,
        ctrl_source_sha256=ctrl_meta["source_sha256"],
        ledger=ref_ledger,
        transform=ref_transform,
        handoff=ctrl_inputs["handoff"],
        population=ctrl_inputs["populations"]["survface"],
        ref_roc=ref_roc,
        ctrl_roc=ctrl_roc,
    )


def compare_finetune_wd_zero_reports(reference_result, control_result, *, verify_exports=True):
    """Compare verified WD=0 Parent fine-tune weight_decay 0.0001 (reference) vs 0.0 (control) Origin test ROC."""
    verified = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=_WD_ZERO_SCHEMA,
        schema_label="finetune_wd_zero_control",
        verify_exports=verify_exports,
    )
    paired_roc = verified["ref_roc"].merge(
        verified["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", "_ctrl_wd0"),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ctrl_wd0"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def _merge_extra_control_roc(
    paired_roc,
    base_validated,
    control_result,
    reference_result,
    extra_result,
    *,
    expected_schema,
    schema_label,
    prefix,
    distinct_label,
    verify_exports=True,
):
    extra = _validate_survface_control_pair(
        reference_result,
        extra_result,
        expected_schema=expected_schema,
        schema_label=schema_label,
        verify_exports=verify_exports,
    )
    if (
        extra_result.get("manifest", {}).get("run_uid") == control_result.get("manifest", {}).get("run_uid")
        or extra["ctrl_uid"] == base_validated["ctrl_uid"]
        or extra["ctrl_source_sha256"] == base_validated["ctrl_source_sha256"]
    ):
        raise ValueError(f"{distinct_label} report must represent a distinct model from primary control")
    if extra["ledger"] != base_validated["ledger"] or extra["transform"] != base_validated["transform"]:
        raise ValueError(f"{distinct_label} and primary control reports differ in SurvFace image ledger or input transform")
    extra_roc = extra["ctrl_roc"].rename(columns={
        "model_uid": f"model_uid_{prefix}",
        "mated_count": f"mated_count_{prefix}",
        "non_mated_count": f"non_mated_count_{prefix}",
        "origin_test_roc_tpir_at_20": f"origin_test_roc_tpir_at_20_{prefix}",
        "origin_test_roc_fpir": f"origin_test_roc_fpir_{prefix}",
        "unknown_cosine_ge_095_count": f"unknown_cosine_ge_095_count_{prefix}",
    })
    merged = paired_roc.merge(extra_roc, on="target_fpir", validate="one_to_one")
    merged[f"{prefix}_tpir_pct"] = merged[f"origin_test_roc_tpir_at_20_{prefix}"] * 100.0
    merged[f"ctrl_minus_{prefix}_pp"] = merged["ctrl_tpir_pct"] - merged[f"{prefix}_tpir_pct"]
    return merged


def compare_finetune_output_bn_reports(reference_result, control_result, *, wd_zero_result=None, verify_exports=True):
    """Compare verified WD=0 Parent fine-tune baseline (0.0001) vs frozen-zero output BN bias & bn.weight WD=0 Origin test ROC."""
    obn = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=_OUTPUT_BN_SCHEMA,
        schema_label="finetune_output_bn_control",
        verify_exports=verify_exports,
    )
    paired_roc = obn["ref_roc"].merge(
        obn["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", "_ctrl_output_bn"),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ctrl_output_bn"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    if wd_zero_result is not None:
        try:
            paired_roc = _merge_extra_control_roc(
                paired_roc,
                obn,
                control_result,
                reference_result,
                wd_zero_result,
                expected_schema=_WD_ZERO_SCHEMA,
                schema_label="finetune_wd_zero_control",
                prefix="wd0",
                distinct_label="WD=0 control",
                verify_exports=verify_exports,
            )
        except ValueError as exc:
            msg = str(exc)
            if "WD=0 control" in msg and "primary control" in msg:
                raise ValueError("WD=0 control report must represent a distinct model from output BN control") from exc
            if "image ledger or input transform" in msg:
                raise ValueError("WD=0 and output BN reports differ in SurvFace image ledger or input transform") from exc
            raise
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def _compare_four_way_finetune_reports(
    reference_result,
    control_result,
    *,
    expected_schema,
    schema_label,
    ctrl_suffix,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    validated = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=expected_schema,
        schema_label=schema_label,
        verify_exports=verify_exports,
    )
    paired_roc = validated["ref_roc"].merge(
        validated["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", ctrl_suffix),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc[f"origin_test_roc_tpir_at_20{ctrl_suffix}"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    if wd_zero_result is not None:
        paired_roc = _merge_extra_control_roc(
            paired_roc,
            validated,
            control_result,
            reference_result,
            wd_zero_result,
            expected_schema=_WD_ZERO_SCHEMA,
            schema_label="finetune_wd_zero_control",
            prefix="wd0",
            distinct_label="WD=0 control",
            verify_exports=verify_exports,
        )
    if output_bn_result is not None:
        paired_roc = _merge_extra_control_roc(
            paired_roc,
            validated,
            control_result,
            reference_result,
            output_bn_result,
            expected_schema=_OUTPUT_BN_SCHEMA,
            schema_label="finetune_output_bn_control",
            prefix="output_bn",
            distinct_label="Output BN control",
            verify_exports=verify_exports,
        )
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def compare_finetune_wd_zero_freeze_bias_reports(
    reference_result,
    control_result,
    *,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    """Compare verified WD=0 Parent fine-tune WD=0 + frozen-zero output BN bias vs reference, Stage 1, Stage 2, and UCFace Table I."""
    return _compare_four_way_finetune_reports(
        reference_result,
        control_result,
        expected_schema=_WD_ZERO_FREEZE_BIAS_SCHEMA,
        schema_label="finetune_wd_zero_freeze_bias_control",
        ctrl_suffix="_ctrl_wd0_freeze_bias",
        wd_zero_result=wd_zero_result,
        output_bn_result=output_bn_result,
        verify_exports=verify_exports,
    )


def compare_finetune_detach_margin_reports(
    reference_result,
    control_result,
    *,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    """Compare verified WD=0 Parent fine-tune Stage 3 + detach_margin_norm vs reference, Stage 1, Stage 2, and UCFace Table I."""
    return _compare_four_way_finetune_reports(
        reference_result,
        control_result,
        expected_schema=_DETACH_MARGIN_SCHEMA,
        schema_label="finetune_detach_margin_control",
        ctrl_suffix="_ctrl_detach_margin",
        wd_zero_result=wd_zero_result,
        output_bn_result=output_bn_result,
        verify_exports=verify_exports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=write_survface_config.__doc__)
    parser.add_argument("control_export", type=Path)
    parser.add_argument("--baseline-yaml", default="configs/experiments/facex_workflow.yaml")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(write_survface_config(args.baseline_yaml, args.control_export, args.registry, args.output))

