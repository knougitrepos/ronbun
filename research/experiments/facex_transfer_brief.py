"""Produce a small, count-based reading pack from the sealed clean_v3 study."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from research.experiments.facex_clean_v3_transfer import (
    HEADS, OLD_STUDY, OUTPUT_ROOT, PROFILES, REPRESENTATIONS, TARGETS,
)
from research.experiments.facex_direction_publish import verify_completed
from research.experiments.facex_inputs import write_json
from research.runtime.hashing import canonical_sha256, sha256_file


KEY = ["model_arm", "head", "arm", "transformed", "profile", "target", "registered", "non_mated"]
METHODS = {"global_safe": "safe", "continuous_const": "const", "continuous_fiqa": "fbcc"}


def _read(path):
    return pd.read_csv(path, float_precision="round_trip")


def _methods(rows, columns):
    indexed = []
    for method, name in METHODS.items():
        frame = rows.loc[rows.stage.eq(method)].set_index(KEY)
        if (frame.empty or not frame.index.is_unique
                or (indexed and not frame.index.sort_values().equals(indexed[0].index.sort_values()))):
            raise ValueError("Missing or mismatched method rows")
        indexed.append(frame[columns].add_prefix(name + "_"))
    return pd.concat(indexed, axis=1).reset_index()


def paired_counts(operating, iso):
    """Compare all three policies before rounding. Gate-off results remain labelled."""
    op = _methods(operating, ["tp", "fp", "rank_fail", "threshold_fail", "target_met"])
    matched = _methods(iso, ["tp", "matched_fp"])
    intervals = operating.loc[operating.stage.eq("continuous_fiqa"), KEY + [
        "delta_vs_const_low", "delta_vs_const_high",
    ]]
    data = op.merge(matched, on=KEY, suffixes=("", "_iso"), validate="one_to_one")
    data = data.merge(intervals, on=KEY, validate="one_to_one")
    if len(data) != len(op) or len(data) != len(matched) or data.isna().any().any():
        raise ValueError("Operating and matched-FP grids differ")
    for m in METHODS.values():
        tp, fp = data[m + "_tp"], data[m + "_fp"]
        if (not (tp + data[m + "_rank_fail"] + data[m + "_threshold_fail"] == data.registered).all()
                or not data[m + "_rank_fail"].eq(data.safe_rank_fail).all()
                or not data[m + "_target_met"].eq(fp / data.non_mated <= data.target).all()):
            raise ValueError("Inconsistent operating counts")
        if (not data[m + "_matched_fp"].eq(data.safe_matched_fp).all()
                or (data[m + "_matched_fp"] / data.non_mated > data.target).any()):
            raise ValueError("Inconsistent Iso-FP budget")
    data["op_pp"] = 100 * (data.fbcc_tp - data.const_tp) / data.registered
    data["iso_pp"] = 100 * (data.fbcc_tp_iso - data.const_tp_iso) / data.registered
    data["low_pp"] = 100 * data.delta_vs_const_low
    data["high_pp"] = 100 * data.delta_vs_const_high
    data["joint"] = (data.fbcc_target_met & data.const_target_met & data.op_pp.gt(0) & data.iso_pp.gt(0))
    data["joint_ci"] = data.joint & data.low_pp.gt(0)
    raw = data[data.arm.eq(REPRESENTATIONS[0])]
    auto = data[data.arm.eq(REPRESENTATIONS[1])]
    if len(raw) != len(auto) or len(raw) + len(auto) != len(data) or raw.transformed.any():
        raise ValueError("Invalid raw or automatic representation")
    base = [k for k in KEY if k not in ("arm", "transformed")]
    left = raw.drop(columns="arm").set_index(base)
    right = auto.drop(columns="arm").set_index(base)
    if (not left.index.is_unique or not right.index.is_unique
            or not left.index.sort_values().equals(right.index.sort_values())):
        raise ValueError("Unpaired representations")
    skipped = right[~right.transformed]
    if not skipped.eq(left.loc[skipped.index]).all().all():
        raise ValueError("Inactive gate has different results")
    data["unique_view"] = data.arm.eq(REPRESENTATIONS[0]) | data.transformed
    data = data.rename(columns={"safe_rank_fail": "rank_fail", "safe_matched_fp": "matched_fp"})
    return data[KEY + ["unique_view", "rank_fail", "safe_tp", "safe_fp", "const_tp", "const_fp",
                       "fbcc_tp", "fbcc_fp", "safe_target_met", "const_target_met", "fbcc_target_met",
                       "op_pp", "low_pp", "high_pp", "matched_fp", "safe_tp_iso", "const_tp_iso",
                       "fbcc_tp_iso", "iso_pp", "joint", "joint_ci"]]


def describe(data):
    # Also count conditions with a strict improvement over Global-safe.
    both = data.const_target_met & data.fbcc_target_met
    flags = data.assign(
        n=1, both_met=both, op_win=both & data.op_pp.gt(0), iso_win=data.iso_pp.gt(0),
        vs_safe=data.safe_target_met & data.fbcc_target_met & data.fbcc_tp.gt(data.safe_tp),
        vs_safe_iso=data.fbcc_tp_iso.gt(data.safe_tp_iso),
    )
    unique = flags.loc[flags.unique_view].assign(arm="unique_views")
    counters = ["n", "both_met", "op_win", "iso_win", "joint", "joint_ci", "vs_safe", "vs_safe_iso"]
    return (pd.concat([flags, unique]).groupby(["model_arm", "arm", "target"])[counters]
            .sum().reset_index())


def tables(source, manifest):
    plan = manifest["contract"]
    if (plan["phase1_run"] != OLD_STUDY.name
            or plan["phase1_manifest_sha256"] != sha256_file(OLD_STUDY / "manifest.json")):
        raise ValueError("Phase 1 reference differs from the sealed comparison")
    verify_completed(OLD_STUDY)
    op = _read(source / "survface_operating.csv")
    paired = paired_counts(op, _read(source / "survface_iso_fp.csv"))
    grid = pd.MultiIndex.from_product([
        op.model_arm.unique(), HEADS, REPRESENTATIONS, sorted(PROFILES), TARGETS,
    ])
    actual = pd.MultiIndex.from_frame(paired[["model_arm", "head", "arm", "profile", "target"]])
    if (not grid.sort_values().equals(actual.sort_values()) or len(grid) * 5 * 51 != manifest["counts"]["operating"]
            or not (paired.registered.eq(60423) & paired.non_mated.eq(121736)).all()):
        raise ValueError("Wrong number of SurvFace comparisons or probes")
    old = _read(OLD_STUDY / "partA_survface_summary.csv")
    old = old[old.arm.isin(REPRESENTATIONS) & old.stage.isin(METHODS) & old.target.eq(.1)]
    if len(old) != len(HEADS)*len(REPRESENTATIONS)*len(PROFILES)*len(METHODS):
        raise ValueError("Incomplete phase 1 reference")
    transfer = _read(source / "transfer_origin_summary.csv")
    transfer = transfer[transfer.stage.eq("continuous_fiqa") & transfer.target.eq(.1)]
    if len(transfer) != len(grid) // len(TARGETS) or not transfer.folds.eq(10).all():
        raise ValueError("Missing LFW/RFW ten-fold summary")
    full = _read(source / "survface_vs_original_full744.csv")
    full = full[full.stage.eq("global_safe") & full.profile.eq("origin_1024") & full.target.eq(.1)
                & full.arm.eq(REPRESENTATIONS[0])]
    if len(full) != op.model_arm.nunique()*len(HEADS) or full.duplicated(["model_arm", "head"]).any():
        raise ValueError("Incomplete original reference")
    yield "method_counts", describe(paired)
    yield "origin_prior", _read(source / "origin_direction_vs_prior.csv")
    yield "origin_full744", full[["model_arm", "head", "tp", "fp", "tp_official_full744", "fp_official_full744"]]
    yield "phase1_10", old[KEY[1:] + ["stage", "tp", "fp", "target_met"]]
    for target in (.1, .01, .05, .2):
        yield f"survface_{round(100*target):02d}", paired[paired.target.eq(target)]
    yield "transfer_origin_fbcc_10", transfer[[
        "model_arm", "head", "dataset", "group", "arm", "transformed", "registered", "non_mated",
        "tp", "fp", "target_met", "exceeded_folds", "max_fold_fmr",
    ]]


def publish(source):
    source = source.resolve(strict=True)
    if source.parent != OUTPUT_ROOT.resolve() or not source.name.startswith("clean-v3-"):
        raise ValueError("Specify an existing clean_v3 transfer result")
    manifest = verify_completed(source)
    guide = Path(__file__).with_name("facex_transfer_brief_GUIDE.md")
    contract = dict(source_run=source.name, source_manifest_sha256=sha256_file(source / "manifest.json"),
                    phase1_run=manifest["contract"]["phase1_run"],
                    phase1_manifest_sha256=manifest["contract"]["phase1_manifest_sha256"],
                    source_keep_raw_results=manifest["keep_raw_results"], raw_produced=False,
                    code_sha256=sha256_file(__file__), guide_sha256=sha256_file(guide))
    uid = "brief-" + canonical_sha256(contract)[:20]
    destination = source.parent / uid
    if destination.exists():
        if verify_completed(destination)["contract"] != contract:
            raise ValueError("Brief provenance mismatch")
        return destination
    with TemporaryDirectory(prefix=".brief-", dir=source.parent) as staging:
        path = Path(staging) / uid
        path.mkdir()
        (path / "HOW_TO_READ.md").write_bytes(guide.read_bytes())
        counts = {}
        for name, frame in tables(source, manifest):
            output = path / f"{name}.csv"
            frame.to_csv(output, index=False, float_format="%.17g")
            pd.testing.assert_frame_equal(_read(output), frame.reset_index(drop=True),
                                          check_dtype=False, check_exact=True)
            counts[output.name] = len(frame)
        inventory = {}
        for name in ["HOW_TO_READ.md", *counts]:
            n = (path / name).stat().st_size
            inventory[name] = dict(bytes=n, estimated_text_tokens=(n+2)//3, sha256=sha256_file(path / name))
        write_json(path / "manifest.json", dict(
            status="completed", run_uid=uid, contract=contract, files=inventory, counts=counts,
            source_counts=manifest["counts"], recommended_upload_order=list(inventory),
        ))
        (path / "COMPLETED").write_text(sha256_file(path / "manifest.json") + "\n", encoding="utf-8")
        verify_completed(path)
        os.rename(path, destination)
    verify_completed(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    print(publish(parser.parse_args().bundle))
