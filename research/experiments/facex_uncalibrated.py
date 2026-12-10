"""Replay the baseline and saved operating points of a completed FaceX report."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import hashlib
import json
import logging
import subprocess

import numpy as np
import pandas as pd

from research.calibration.continuous import FBCC_METHODS
from research.evaluation.search_conditions import search_condition
from research.experiments.facex_comparison import legacy_fr_seen_calibration
from research.runtime.hashing import sha256_file
from research.runtime.storage import artifact_lock


LOGGER = logging.getLogger(__name__)
SURVFACE_TITLE = "SurvFace · 무보정 → Global-safe → const → FBCC"
PAIR_TITLE = "LFW/RFW · 무보정 → Global-safe → const → FBCC"
NO_DETAILS = "상세 결과가 없어 0단계를 계산할 수 없음."
BASELINE_STAGES = ("frozen_origin", "fit_only")
STAGES = (*BASELINE_STAGES, *FBCC_METHODS)
PQ_DIAGNOSTICS = ("pq_direct_diagnostic", "pq_unit_sphere_diagnostic")
COUNT_NAMES = ("true_accept", "false_accept", "positive", "negative")
DATASETS = ("survface", "lfw", "rfw")
ORIGIN = "origin_1024"
SURV_COLUMNS = (
    "sample_id", "is_mated", "top_k_correct", "score", "true_identity_score",
    "applied_threshold", "accepted", "genuine_accepted",
)
PAIR_COLUMNS = (
    "compression_profile", "score_space", "method", "target_fmr", "pair_id",
    "is_genuine", "pair_score", "applied_threshold", "accepted", "group", "fold",
)
PUBLISHED_FILES = ("uncalibrated_baseline.csv", "HOW_TO_READ.md")


class _ReportInputs:
    def __init__(self, result):
        self.root = Path(result["report_dir"]).resolve()
        self.files = result["manifest"]["files"]
        self.read_hashes = {}

    def read(self, name):
        relative = PurePosixPath(name)
        path = (self.root / relative).resolve()
        if (relative.is_absolute() or not path.is_relative_to(self.root)
                or name not in self.files or not path.is_file()):
            raise ValueError(f"Missing manifest-listed FaceX input: {name}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != self.files[name]:
            raise ValueError(f"FaceX input hash mismatch: {name}")
        self.read_hashes[name] = digest
        return data

    def csv(self, name, **kwargs):
        try:
            return pd.read_csv(BytesIO(self.read(name)), float_precision="round_trip", **kwargs)
        except ValueError as error:
            raise ValueError(f"FaceX CSV {name}: {error}") from error


@dataclass(frozen=True)
class _Job:
    dataset: str
    alias: str
    conditions: dict
    details: dict

    @property
    def name(self):
        return f"{self.alias}_{self.dataset}"


def _plan_jobs(metrics, manifest):
    records = metrics.loc[metrics.dataset.isin(DATASETS) & metrics.method.isin(FBCC_METHODS)]
    jobs, notes = [], []
    for (dataset, alias), rows in records.groupby(["dataset", "model_alias"], sort=True):
        if set(rows.method) != set(FBCC_METHODS):
            notes.append(f"{dataset} · {alias}: Global-safe·const·FBCC가 모두 저장된 조건이 없어 생략했습니다.")
            continue
        if not isinstance(alias, str) or not alias or any(c in alias for c in "/\\:"):
            raise ValueError(f"Invalid FaceX model alias: {alias!r}")
        surv = dataset == "survface"
        target_column = "target_fpir" if surv else "target_fmr"
        count_cols = _metric_counts(surv)
        required = {"model_uid", "score_space", "compression_profile", target_column, *count_cols}
        if not surv:
            required.update(("group", "fold"))
        missing = required - set(rows)
        if missing or rows[list(required)].isna().any().any():
            raise ValueError(f"Invalid FaceX metrics schema for {dataset}/{alias}: missing={sorted(missing)}")
        rows = rows.assign(target=rows[target_column])
        if surv:
            rows = rows.assign(group="all", fold=0)
        configured_folds = manifest.get("contract", {}).get("config", {}).get("fold_ids")
        conditions, details = {}, {}
        prefix = f"details/{alias}_{dataset}"
        condition_columns = ["group", "fold", "compression_profile", "target"]
        if rows.model_uid.nunique(dropna=False) != 1:
            raise ValueError(f"Mixed model UID in {dataset}/{alias}")
        for key, part in rows.groupby(condition_columns, sort=True):
            group, fold, profile, target = key
            if (not isinstance(group, str) or not group or any(c in group for c in "/\\:")
                    or int(fold) != fold or (not surv and fold < 1) or not 0 < target < 1):
                raise ValueError(f"Invalid FaceX condition {dataset}/{alias}: {key}")
            if len(part) != len(FBCC_METHODS) or set(part.method) != set(FBCC_METHODS) or part.score_space.nunique() != 1:
                raise ValueError(f"Incomplete or duplicate FaceX method rows in {dataset}/{alias}: {key}")
            conditions[key] = {row.method: row for row in part.itertuples(index=False)}
            if surv:
                details[key] = {method: f"{prefix}/{profile}_{method}_{float(target)}.csv" for method in FBCC_METHODS}
            else:
                details[group, fold] = {"decisions": f"{prefix}/{group}_fold_{int(fold):02d}_decisions.csv"}
        if not surv:
            fold_sets = rows.groupby(["group", "compression_profile", "target"]).fold.agg(set)
            wanted = set(configured_folds) if configured_folds else fold_sets.iloc[0]
            if any(folds != wanted for folds in fold_sets):
                raise ValueError(f"FaceX pair fold coverage differs in {dataset}/{alias}")
        jobs.append(_Job(dataset, alias, conditions, details))
    return jobs, notes


def _load_global_models(reader, job):
    name = f"{job.name}_models.json"
    fits = {}
    try:
        models = json.loads(reader.read(name))["models"]
        for row in models:
            if row["method"] != "global_safe":
                continue
            profile = row["compression_profile"]
            if job.dataset == "survface":
                key = ("all", 0, profile, row["target"])
                model = row["model"]
            else:
                key = (row["group"], row["fold"], profile, row["target_fmr"])
                model = json.loads(row["model_json"])
                if row["score_space"] != model["score_space"]:
                    raise ValueError(f"Pair model score space differs: {key}")
            space = job.conditions[key]["global_safe"].score_space
            fit, final = (model[field] for field in ("global_fit_threshold", "global_final_threshold"))
            if (key in fits or model["score_space"] != space or model["method"] != "global_safe"
                    or model["threshold_comparator"] != ">="
                    or not all(type(value) in (int, float) and np.isfinite(value) for value in (fit, final))
                    or final < fit):
                raise ValueError(f"Invalid Global-safe threshold or score space: {key}")
            fits[key] = (float(fit), float(final))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"FaceX model schema {name}: {error}") from error
    if set(fits) != set(job.conditions):
        raise ValueError(f"FaceX model coverage differs from metrics: {name}")
    return fits


def _frozen_applicable(profile, space):
    if profile == ORIGIN and space == "cosine":
        return True
    if profile.startswith("pca_") and space == "pca_cosine":
        return search_condition("pca_direct_cosine").frozen_origin_threshold_applicable
    if profile.startswith("pq_") and space == "negative_squared_l2_adc":
        return search_condition("pq_adc_exhaustive").frozen_origin_threshold_applicable
    raise ValueError(f"Unsupported FaceX profile/score space: {profile!r}/{space!r}")


def _indexed(frame, surv, condition):
    id_col = "sample_id" if surv else "pair_id"
    if frame[id_col].isna().any() or not frame[id_col].is_unique:
        raise ValueError(f"FaceX details need unique, non-null {id_col}: {condition}")
    return frame.set_index(id_col)


def _align(frame, anchor, columns, condition):
    if not frame.index.equals(anchor.index):
        if len(frame) != len(anchor) or (frame.index.get_indexer(anchor.index) < 0).any():
            raise ValueError(f"FaceX detail cohort differs: {condition}")
        frame = frame.reindex(anchor.index)
    if not frame[list(columns)].equals(anchor[list(columns)]):
        raise ValueError(f"FaceX detail labels, rank or score differ: {condition}")
    return frame


def _bool_column(frame, name, condition):
    values = frame[name]
    if not pd.api.types.is_bool_dtype(values) or values.isna().any():
        raise ValueError(f"FaceX detail column {name} must contain Boolean values: {condition}")
    return values.to_numpy(dtype=bool)


@dataclass(frozen=True)
class _Scores:
    positive: np.ndarray
    correct_rank: np.ndarray
    top_score: np.ndarray
    genuine_score: np.ndarray

    @classmethod
    def read(cls, frame, surv, condition):
        positive = _bool_column(frame, "is_mated" if surv else "is_genuine", condition)
        rank = _bool_column(frame, "top_k_correct", condition) if surv else positive
        score = frame["score" if surv else "pair_score"].to_numpy(dtype=np.float64)
        genuine = frame.true_identity_score.to_numpy(dtype=np.float64) if surv else score
        if (not positive.any() or positive.all() or (rank & ~positive).any()
                or not np.isfinite(score).all() or not np.isfinite(genuine[rank]).all()):
            raise ValueError(f"Invalid FaceX score/test cohort: {condition}")
        return cls(positive, rank, score, genuine)

    def counts(self, accepted, genuine_accepted):
        return (int(np.count_nonzero(self.positive & self.correct_rank & genuine_accepted)),
                int(np.count_nonzero(~self.positive & accepted)),
                int(np.count_nonzero(self.positive)), int(np.count_nonzero(~self.positive)))

    def at(self, threshold):
        return self.counts(self.top_score >= threshold, self.genuine_score >= threshold)


def _metric_counts(surv):
    return (("true_positive_count", "false_positive_count", "mated_count", "non_mated_count") if surv
            else ("true_accepts", "false_accepts", "genuine_pairs", "impostor_pairs"))


def _verify_saved_counts(scores, frame, metric, surv, final, condition):
    threshold = frame.applied_threshold.to_numpy(dtype=np.float64)
    accepted = _bool_column(frame, "accepted", condition)
    genuine = _bool_column(frame, "genuine_accepted", condition) if surv else accepted
    if not np.isfinite(threshold).all() or (final is not None and not np.all(threshold == final)):
        raise ValueError(f"Invalid or mismatched saved threshold: {condition}")
    if (not np.array_equal(accepted, scores.top_score >= threshold)
            or not np.array_equal(genuine, scores.genuine_score >= threshold)):
        raise ValueError(f"Saved FaceX decisions differ from threshold replay: {condition}")
    counts = scores.counts(accepted, genuine)
    expected = tuple(getattr(metric, name) for name in _metric_counts(surv))
    if counts != expected:
        raise ValueError(f"FaceX replay counts disagree with metrics.csv: {condition}: {counts} != {expected}")
    return counts


def _replay_condition(job, key, frames, fits, cohorts, checks):
    group, fold, profile, target = key
    context = f"{job.name}/{group}/fold={int(fold)}/{profile}/{target:.17g}"
    metrics = job.conditions[key]
    global_metric = metrics["global_safe"]
    space = global_metric.score_space
    surv = job.dataset == "survface"
    frozen = _frozen_applicable(profile, space)
    origin_key = (group, fold, ORIGIN, target)
    if origin_key not in fits or job.conditions[origin_key]["global_safe"].score_space != "cosine":
        raise ValueError(f"Missing Origin cosine fit baseline for {context}")
    fit, final = fits[key]
    origin_fit = fits[origin_key][0]
    anchor = frames["global_safe"]
    label_col = "is_mated" if surv else "is_genuine"
    compare_cols = ((label_col, "top_k_correct", "score", "true_identity_score") if surv else (label_col, "pair_score"))
    cohort = cohorts.setdefault((group, fold), anchor[[label_col]])
    anchor = _align(anchor, cohort, (label_col,), context)
    scores = _Scores.read(anchor, surv, context)
    by_stage = {"fit_only": scores.at(fit), "frozen_origin": scores.at(origin_fit) if frozen else None}
    for method in FBCC_METHODS:
        label = f"{context}/{method}"
        frame = anchor if method == "global_safe" else _align(frames[method], anchor, compare_cols, label)
        by_stage[method] = _verify_saved_counts(scores, frame, metrics[method], surv,
                                                final if method == "global_safe" else None, label)
        checks["replayed_saved_conditions"] += 1
    if profile == ORIGIN:
        if by_stage["frozen_origin"] != by_stage["fit_only"]:
            raise ValueError(f"Origin frozen_origin must equal fit_only: {context}")
        checks["origin_equivalence_conditions"] += 1
    if fit == final:
        if by_stage["fit_only"] != by_stage["global_safe"]:
            raise ValueError(f"Fit-only must equal Global-safe when their thresholds match: {context}")
        checks["fit_equals_final_conditions"] += 1
    if not frozen:
        by_stage[PQ_DIAGNOSTICS[0]] = scores.at(origin_fit)
        by_stage[PQ_DIAGNOSTICS[1]] = scores.at(2 * origin_fit - 2)
    return dict(dataset=job.dataset, group=group, fold=int(fold), model_alias=job.alias,
                model_uid=global_metric.model_uid, compression_profile=profile, score_space=space,
                target=target, frozen_applicability="applicable" if frozen else "not_applicable",
                stages=by_stage)


def _replay_job(reader, job, checks):
    fits = _load_global_models(reader, job)
    if job.dataset == "survface":
        cohorts = {}
        for key, paths in job.details.items():
            frames = {method: _indexed(reader.csv(name, usecols=SURV_COLUMNS, dtype={"sample_id": str}), True, name)
                      for method, name in paths.items()}
            yield _replay_condition(job, key, frames, fits, cohorts, checks)
    else:
        pair_keys = ["compression_profile", "target_fmr", "method"]
        for (group, fold), paths in job.details.items():
            name = paths["decisions"]
            data = reader.csv(name, usecols=PAIR_COLUMNS, dtype={"pair_id": str})
            if (not data.group.eq(group).all() or not data.fold.eq(fold).all()
                    or data[pair_keys + ["group", "fold", "score_space"]].isna().any().any()):
                raise ValueError(f"Pair details disagree with group/fold/schema: {name}")
            selected = data.loc[data.method.isin(FBCC_METHODS)]
            buckets = {}
            for (profile, target, method), frame in selected.groupby(pair_keys, sort=False):
                key = (group, fold, profile, target)
                expected = job.conditions.get(key, {}).get(method)
                if expected is None or not frame.score_space.eq(expected.score_space).all():
                    raise ValueError(f"Unexpected pair score space or condition: {name}/{profile}/{target}/{method}")
                buckets.setdefault(key, {})[method] = _indexed(frame, False, name)
            keys = {key for key in job.conditions if key[:2] == (group, fold)}
            if keys != buckets.keys() or any(set(frames) != set(FBCC_METHODS) for frames in buckets.values()):
                raise ValueError(f"Pair details lack declared operating conditions: {name}")
            cohorts = {}
            for key in sorted(keys):
                yield _replay_condition(job, key, buckets[key], fits, cohorts, checks)


def _summarize(records):
    fields = ("dataset", "group", "model_alias", "model_uid", "compression_profile", "score_space",
              "target", "frozen_applicability")
    conditions = {}
    for record in records:
        key = tuple(record[field] for field in fields)
        conditions.setdefault(key, []).append(record)
    rows = []
    for key, folds in conditions.items():
        row = dict(zip(fields, key, strict=True))
        surv = row["dataset"] == "survface"
        hit, error = ("tpir", "fpir") if surv else ("tar", "fmr")
        target = row["target"]
        row[f"target_{error}"] = target
        row["search_mode"] = {"cosine": "origin_cosine", "pca_cosine": "pca_direct_cosine",
                              "negative_squared_l2_adc": "pq_adc_exhaustive"}[row["score_space"]]
        row["threshold_fit_on_test"] = False
        row["pq_diagnostic_only"] = row["frozen_applicability"] == "not_applicable"
        row["folds_total"] = None if surv else len(folds)
        for stage in (*STAGES, *PQ_DIAGNOSTICS):
            per_fold = [fold["stages"].get(stage) for fold in folds]
            if all(counts is None for counts in per_fold):
                for name in (*COUNT_NAMES, hit, error):
                    row[f"{name}_{stage}" if name in (hit, error) else f"{name}_count_{stage}"] = None
                if stage in STAGES:
                    row[f"target_met_{stage}"] = None
                    if not surv:
                        row[f"folds_exceeding_target_{stage}"] = row[f"max_fold_fmr_{stage}"] = None
                continue
            if any(counts is None for counts in per_fold):
                raise ValueError(f"Inconsistent frozen applicability or incomplete stage: {key}/{stage}")
            ta, fa, positives, negatives = map(sum, zip(*per_fold, strict=True))
            row.update({f"{name}_count_{stage}": n for name, n in zip(COUNT_NAMES, (ta, fa, positives, negatives), strict=True)})
            row[f"{hit}_{stage}"], row[f"{error}_{stage}"] = ta / positives, fa / negatives
            if stage in STAGES:
                row[f"target_met_{stage}"] = fa / negatives <= target
                if not surv:
                    realized = [n_bad / n_neg for _, n_bad, _, n_neg in per_fold]
                    row[f"folds_exceeding_target_{stage}"] = sum(rate > target for rate in realized)
                    row[f"max_fold_fmr_{stage}"] = max(realized)
        row["positive_count"] = row["positive_count_fit_only"]
        row["negative_count"] = row["negative_count_fit_only"]
        for column, left, right in (
            ("stage1_minus_stage0B_pp", "global_safe", "fit_only"),
            ("const_minus_global_pp", "continuous_const", "global_safe"),
            ("fiqa_minus_const_pp", "continuous_fiqa", "continuous_const"),
            ("fiqa_minus_stage0B_pp", "continuous_fiqa", "fit_only"),
        ):
            row[column] = 100 * (row[f"{hit}_{left}"] - row[f"{hit}_{right}"])
        rows.append(row)
    frame = pd.DataFrame(rows)
    integer_columns = [column for column in frame if "_count" in column or column.startswith("folds_")]
    frame[integer_columns] = frame[integer_columns].astype("Int64")
    tables = {}
    for title, datasets, other_metric in ((SURVFACE_TITLE, ("survface",), ("tar", "fmr")),
                                          (PAIR_TITLE, ("lfw", "rfw"), ("tpir", "fpir"))):
        prefixes = tuple(f"{metric}_" for metric in other_metric)
        extra = [column for column in frame if column.startswith(prefixes)]
        extra.extend(f"target_{metric}" for metric in other_metric if f"target_{metric}" in frame)
        subset = frame.loc[frame.dataset.isin(datasets)].drop(columns=extra)
        if not subset.empty:
            tables[title] = subset.reset_index(drop=True)
    return tables


def uncalibrated_baseline_tables(result, *, publish=False, keep_raw_results=False, derived_root=None):
    """Return comparison tables and display notes for a result from read_results.

    With publish=True, write a verified aggregate bundle under derived_root (or
    the source workflow's derived/uncalibrated_baseline), keyed by source run UID.
    keep_raw_results records the requested retention option. This analysis emits
    aggregates only and relies on the source report for per-query/pair details.
    """
    if type(keep_raw_results) is not bool:
        raise TypeError("keep_raw_results must be a bool")
    manifest = result["manifest"]
    if not isinstance(manifest, dict) or manifest.get("study_stage") == "calibration_size":
        return {}, []
    if (manifest.get("keep_raw_results") is False
            or not any(name.startswith("details/") for name in manifest.get("files", {}))):
        LOGGER.info("FaceX 0-stage comparison skipped: no manifest-listed details")
        return {}, [NO_DETAILS]
    reader = _ReportInputs(result)
    metrics = reader.csv("metrics.csv", low_memory=False)
    required = {"dataset", "model_alias", "method"}
    if not required <= set(metrics):
        raise ValueError(f"FaceX metrics schema missing {sorted(required - set(metrics))}")
    notes = []
    if legacy_fr_seen_calibration({**result, "metrics": metrics}):
        metrics = metrics.loc[~metrics.dataset.eq("survface")]
        notes.append("구형 SurvFace 보정 결과는 보정 인물이 FR 학습에 포함되어 0단계 비교에서 제외했습니다.")
    jobs, skipped = _plan_jobs(metrics, manifest)
    notes.extend(skipped)
    expected_details = {name for job in jobs for paths in job.details.values() for name in paths.values()}
    missing = expected_details - reader.files.keys()
    if missing:
        LOGGER.warning("FaceX 0-stage comparison skipped: %d details absent; first: %s", len(missing), sorted(missing)[0])
        return {}, [*notes, NO_DETAILS, f"완료 manifest에 필요한 상세 CSV {len(missing):,}개가 없습니다."]
    if not jobs:
        LOGGER.info("FaceX 0-stage comparison skipped: %s", notes or "no supported cohorts")
        return {}, notes

    checks = dict(replayed_saved_conditions=0, origin_equivalence_conditions=0, fit_equals_final_conditions=0)
    records = []
    for job in jobs:
        LOGGER.info("Replaying FaceX saved decisions: %s", job.name)
        records.extend(_replay_job(reader, job, checks))
    tables = _summarize(records)
    verified_details = sum(name.startswith("details/") for name in reader.read_hashes)
    LOGGER.info("FaceX 0-stage replay: %d detail CSVs, %s. Skipped: %s", verified_details, checks, notes or "none")
    notes.append(f"상세 CSV {verified_details:,}개에서 저장 판정 {checks['replayed_saved_conditions']:,}조건을 검산했습니다.")
    if publish:
        path, reused = _publish(result, tables, reader.read_hashes, checks, keep_raw_results, derived_root)
        action = "재사용" if reused else "저장"
        notes.append(f"0단계 비교 요약 {action} · {path}")
    return tables, notes


def notebook_uncalibrated_table(table):
    """Format rates and counts without changing the stored comparison values."""
    surv = table.dataset.eq("survface").all()
    hit, error = ("tpir", "fpir") if surv else ("tar", "fmr")
    hit_label, error_label = ("TPIR@20", "FPIR") if surv else ("TAR", "FMR")
    view = {("조건", "데이터셋"): table.dataset, ("조건", "그룹"): table.group,
            ("조건", "모델"): table.model_alias, ("조건", "압축"): table.compression_profile,
            ("조건", f"목표 {error_label}"): table.target.map(lambda rate: f"{rate:.3%}"),
            ("분모", "등록" if surv else "같은 사람"): table.positive_count,
            ("분모", "미등록" if surv else "다른 사람"): table.negative_count}

    def rate_and_count(stage, metric, count):
        return [f"{rate:.3%} ({int(n):,})" if pd.notna(rate) and pd.notna(n) else "—"
                for rate, n in zip(table[f"{metric}_{stage}"], table[f"{count}_count_{stage}"], strict=True)]

    names = ("0-A 무재보정 (frozen_origin)", "0-B safety 미적용 단일 재보정 (fit_only)",
             "1 Global-safe", "const", "2 FBCC")
    for stage, name in zip(STAGES, names, strict=True):
        view[name, hit_label] = rate_and_count(stage, hit, "true_accept")
        view[name, error_label] = rate_and_count(stage, error, "false_accept")
        status = table[f"target_met_{stage}"].map({True: "충족", False: "초과"}).fillna("—")
        if stage == "frozen_origin":
            status = status.mask(table.frozen_applicability.eq("not_applicable"), "not_applicable")
        view[name, "목표"] = status
        if not surv:
            view[name, "초과 fold · 최대 FMR"] = [
                f"{int(n)}/{int(total)} · {rate:.3%}" if pd.notna(n) else "—"
                for n, total, rate in zip(table[f"folds_exceeding_target_{stage}"], table.folds_total,
                                          table[f"max_fold_fmr_{stage}"], strict=True)
            ]
    for stage, name in zip(PQ_DIAGNOSTICS, ("cosine 그대로", "단위구면 가정 환산"), strict=True):
        view["PQ 진단 전용", f"{name} {hit_label}"] = rate_and_count(stage, hit, "true_accept")
        view["PQ 진단 전용", f"{name} {error_label}"] = rate_and_count(stage, error, "false_accept")
    for label, column in (("Global-safe − 0-B", "stage1_minus_stage0B_pp"), ("const − Global-safe", "const_minus_global_pp"),
                          ("FBCC − const", "fiqa_minus_const_pp"), ("FBCC − 0-B", "fiqa_minus_stage0B_pp")):
        view[f"{hit_label} 차이 (%p)", label] = table[column].round(3)
    return pd.DataFrame(view, index=table.index)


_READING_GUIDE = """# 압축 후 무재보정과 세 보정법 비교

`uncalibrated_baseline.csv`의 한 행은 데이터셋·그룹·모델·압축·목표 오류율이 같은 조건이다.
완료 run의 시험 점수와 저장 임계값만 사용했다. 시험으로 임계값을 선택하거나 모델을 적합하지 않았다.

| 단계 | 적용한 임계값 |
| --- | --- |
| 0-A `frozen_origin` | 같은 모델과 목표의 `origin_1024`에서 저장한 `global_fit_threshold`. Pair는 같은 그룹과 fold의 값을 쓴다. Origin과 PCA cosine에 적용한다. |
| 0-B `fit_only` | 해당 프로파일의 `global_fit_threshold`. **safety 미적용 단일 재보정**으로, 화질과 safety 상향을 적용하기 전 기준이다. |
| 1 `global_safe` | 해당 점수 공간의 전역 임계값으로, fit과 safety 임계값 중 큰 값을 사용한다. |
| `continuous_const` | 같은 연속 추정기와 safety 절차에서 화질 입력을 뺀 대조군이다. |
| 2 `continuous_fiqa` | 화질을 사용하는 FBCC의 저장 임계값이다. |

0-B는 safety 적용의 영향을 살펴보는 진단 기준이다. 배포용 임계값으로 선택하거나 시험 FPIR/FMR 보장으로 사용할 수 없다.
Origin에서 0-A와 0-B는 같다. PCA의 0-A는 Origin cosine 경계를 옮겼을 때 시험에서 생기는 변화를 보여준다.

## PQ ADC에서 0-A가 비적용인 이유

PQ의 `negative_squared_l2_adc`는 Origin cosine과 점수 공간이 다르다. `frozen_applicability=not_applicable`인 행의 0-A 열은 비어 있다.
`pq_diagnostic_only=True`인 행에서 `*_pq_direct_diagnostic`는 cosine 경계를 ADC 점수에 그대로 대입한 수치 진단이다.
`*_pq_unit_sphere_diagnostic`는 두 벡터의 노름이 모두 1이라고 가정한 환산식 `2*cos_thr - 2`의 결과다.
PQ 재구성 벡터는 단위 노름으로 정규화되지 않으므로 이 환산값은 정확한 임계값 변환이 아니다.
두 진단 열은 정책 비교나 목표 충족 판정에 포함하지 않는다.

## 표를 읽는 순서

1. `dataset`, `group`, `model_alias`, `compression_profile`, `score_space`와 `target`을 확인한다.
2. SurvFace의 `tpir_*`는 정답 인물이 Top-20에 있고 그 정답 점수가 임계값 이상인 등록 질의의 비율이다.
   `fpir_*`는 미등록 질의의 최고 점수가 임계값을 통과한 비율이다.
3. LFW/RFW의 `tar_*`와 `fmr_*`는 각각 같은 사람 쌍의 정수락, 다른 사람 쌍의 오수락 비율이다.
   그룹과 fold마다 해당 임계값을 적용하고 그룹별로 건수·분모를 합산했다. 합산 fold를 독립 반복으로 취급하지 않는다.
4. `true_accept_count_*`, `false_accept_count_*`, `positive_count_*`, `negative_count_*`와 실제 오류율을 함께 본다.
   비율은 0–1 단위다. `target_met_*`는 반올림 전 실측 오류율의 목표 충족 여부다.
   Pair의 `folds_exceeding_target_*`와 `max_fold_fmr_*`에서 합산값에 가려질 수 있는 초과를 확인한다.
5. `_pp` 열은 앞·뒤 단계 인식률의 차이를 퍼센트포인트로 나타낸다. `fiqa_minus_const_pp`는 화질 항 추가의 차이다.
   보정법 간에는 실제 오류율이 다를 수 있으므로 인식률 변화와 실제 오탐률을 함께 해석한다.

비교에 새 신뢰구간을 적합하지 않았다. 기존 보정법의 구간은 원본 `metrics.csv`·`paired.csv` 및 원본 안내를 참고한다.
`manifest.json`의 원본 UID, 입력 해시 및 `COMPLETED`로 이 요약의 출처와 완료 상태를 확인한다.

이 폴더는 집계 요약만 담는다. `keep_raw_results`는 요청값으로 기록하며 이 분석에는 별도로 생성한 상세 원본이 없다.
새 샘플별 진단에는 원본 완료 run의 `details/`가 필요하다. 분석 공유 시 이 안내부터 읽고 CSV에서 질문에 해당하는 데이터셋·모델·그룹·목표를 선택한다.
"""


def _code_provenance():
    module = Path(__file__).resolve()
    repo = module.parents[2]
    relative = module.relative_to(repo).as_posix()
    digest = sha256_file(module)
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL, text=True).strip()
        pinned = subprocess.run(["git", "show", f"{head}:{relative}"], cwd=repo, capture_output=True, check=False)
        in_head = pinned.returncode == 0 and hashlib.sha256(pinned.stdout).hexdigest() == digest
    except (OSError, subprocess.CalledProcessError):
        head, in_head = None, False
    return {"commit": head, "module": relative, "module_sha256": digest, "module_matches_commit": in_head}


def _verify_existing(path, expected):
    try:
        manifest_bytes = (path / "manifest.json").read_bytes()
        manifest = json.loads(manifest_bytes)
        marker = (path / "COMPLETED").read_text(encoding="utf-8").strip()
        if marker != hashlib.sha256(manifest_bytes).hexdigest() or manifest["status"] != "completed":
            raise ValueError("Completion marker or manifest status differs")
        fields = ("schema", "source_run_uid", "source_run_manifest_sha256", "read_input_files",
                  "keep_raw_results", "raw_results_written", "formal_fpir_guarantee", "files")
        if any(manifest.get(key) != expected[key] for key in fields) or manifest["code"]["module_sha256"] != expected["code"]["module_sha256"]:
            raise ValueError("Published source, output or implementation hashes differ")
        if any(sha256_file(path / name) != digest for name, digest in expected["files"].items()):
            raise ValueError("Published comparison file hash differs")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot reuse immutable 0-stage artifact at {path}: {error}") from error


def _publish(result, tables, inputs, checks, keep_raw_results, derived_root):
    manifest = result["manifest"]
    source = Path(result["report_dir"]).resolve()
    uid = manifest["run_uid"]
    if uid != source.name or uid in ("", ".", "..") or manifest["status"] != "completed" or not (source / "COMPLETED").is_file():
        raise ValueError("Publishing requires an explicitly named, completed source report")
    source_bytes = (source / "run_manifest.json").read_bytes()
    if json.loads(source_bytes) != manifest:
        raise ValueError("Source report manifest changed after reading")
    root = Path(derived_root) if derived_root is not None else source.parent.parent / "derived" / "uncalibrated_baseline"
    destination = (root / uid).resolve()
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("Derived comparison directory must be separate from the source report")
    combined = pd.concat(tables.values(), ignore_index=True)
    csv_bytes = combined.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")
    files = dict(zip(PUBLISHED_FILES, (csv_bytes, _READING_GUIDE.encode("utf-8")), strict=True))
    expected = dict(schema="facex-uncalibrated-baseline-v1", status="completed", source_run_uid=uid,
                    source_report_dir=str(source), source_run_manifest_sha256=hashlib.sha256(source_bytes).hexdigest(),
                    read_input_files=dict(sorted(inputs.items())), code=_code_provenance(),
                    created_at_kst=datetime.now(timezone(timedelta(hours=9), "KST")).isoformat(),
                    keep_raw_results=keep_raw_results, raw_results_written=False, formal_fpir_guarantee=False,
                    retention="Aggregate comparison only. Per-query/pair details remain in the source report.",
                    checks=checks, comparison_rows=combined.groupby("dataset").size().to_dict(),
                    files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
                    summary={"file_count": len(files), "bytes": sum(map(len, files.values())),
                             "estimated_text_tokens": sum(map(len, files.values())) // 3,
                             "token_estimate_basis": "UTF-8 bytes / 3 (rough estimate)",
                             "read_order": ["HOW_TO_READ.md", "uncalibrated_baseline.csv"],
                             "filter_by": ["dataset", "model_alias", "group", "target"]})
    with artifact_lock(destination):
        if destination.exists():
            _verify_existing(destination, expected)
            return destination, True
        with TemporaryDirectory(prefix=f".{uid}.staging-", dir=destination.parent) as staging:
            pending = Path(staging) / uid
            pending.mkdir()
            for name, data in files.items():
                (pending / name).write_bytes(data)
            manifest_bytes = (json.dumps(expected, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
            (pending / "manifest.json").write_bytes(manifest_bytes)
            (pending / "COMPLETED").write_text(hashlib.sha256(manifest_bytes).hexdigest() + "\n", encoding="utf-8")
            _verify_existing(pending, expected)
            pending.rename(destination)
    return destination, False
