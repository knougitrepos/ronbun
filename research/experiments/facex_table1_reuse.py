"""Read sealed B3 aggregate results. No model loading, scoring or fitting on SurvFace."""
import csv
from itertools import product
from pathlib import Path

from research.experiments.facex_table1_closed import (
    DATA, DERIVED, HEADS, MS, PARENT, SEED, check, read, require, sha256_file,
)

STUDY = DERIVED / "clean_v3_transfer_study_v1/clean-v3-fa87cc12877b07fcd720"
S32 = DERIVED / "stage3_fbcc_pq32_b3e10_v1"
S64 = DERIVED / "stage3_fbcc_pq64_b3e10_v1"
GAIN = DERIVED / "survface_b3_origin_vs_pq64_fbcc_gain_20261219_v2"
FULL = DERIVED / "survface_b3_5319_v1/b3-full-8fe779a83d51cb3060fa"
TRAIN = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/clean-v3-controls-s8972-v1")
B3 = "B3_lowres_degradation_aug"
TARGETS = (20, 10, 5, 1)
PROFILES = {"origin_1024": 0, **{f"pq_1024_m{m}_b8": m for m in MS}}
CONST, FBCC = METHODS = ("continuous_const", "continuous_fiqa")
N, U = 60423, 121736
PAPER_PATH = Path("F:/FaceX-Zoo/paper/UCFace.pdf")
# Main text Table I, p. 7182. ArcFace FPIR 5% / 1% differ from the local appendix constants.
PAPER = {
    "arcface": [73.39, 67.36, 83.60, 97.15, 96.80, 92.52, 26.73, 21.80, 19.90, 13.16],
    "cosface": [73.16, 67.05, 83.30, 97.30, 96.90, 92.50, 28.51, 23.53, 19.33, 13.15],
    "magface": [73.33, 67.52, 86.55, 97.35, 97.50, 93.80, 29.85, 24.80, 19.01, 13.87],
    "adaface": [73.16, 67.32, 85.80, 97.35, 97.50, 93.55, 29.10, 24.15, 19.44, 13.42],
}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def checked_files(folder, files):
    for name, entry in files.items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()), "Untrusted source path")
        check(path, entry["sha256"] if isinstance(entry, dict) else entry)


def sealed(folder, digest):
    require((folder/"COMPLETED").read_text().strip() == digest, "Source completion marker changed")
    check(folder/"manifest.json", digest)
    manifest = read(folder/"manifest.json")
    require(manifest["status"] == "completed" and manifest["run_uid"] == folder.name, "Source not complete")
    checked_files(folder, manifest["files"])
    return manifest


def verify_sources():
    check(PAPER_PATH, "ad96d1534b8336a5c1d7ae7450e1d7d0e05901de3b230f7f0b6c69106e047173")
    study = sealed(STUDY, "ded765c3256f7259bab942b1a0848c3239a5c50d33f59afe726d87d229c33ce5")
    full = sealed(FULL, "872c3d14a4ef64dc36ec22e47250c5cec7674fb0d5bffbc5a15ea211e3b36ba8")
    train, plan = read(FULL/"training_plan.json"), read(FULL/"evaluation_plan.json")
    require(full["completed_roc"] == 8 and full["fixed_threshold_status"] == "unmeasured"
            and train["parent_sha256"] == PARENT and train["seed"] == SEED and train["arm"] == B3
            and train["head"] == "adaface" and train["recipe"]["classes"] == 5319
            and plan["official_epochs"] == [10, 40] and not plan["use_compression"]
            and not plan["fixed_calibration"] and not plan["selection_on_test"], "Full FR is Origin-only")
    check(TRAIN/"inventory.json", study["contract"]["new_training_inventory_sha256"])
    check(TRAIN/"inventory.json", (TRAIN/"FULL_TRAINING_COMPLETED").read_text().strip())
    lineage = read(STUDY/"lineage_and_direction.json")
    sv = DATA/"QMUL-SurvFace/protocols/shared_v1/9aeb13b96df3ae0e1912/protocol.json"
    check(sv, "a5357182556ab1952a2a675bc555ab99b2e1a0181c9fd06ff09876f9c784d6b7")
    protocol = read(sv)
    require(protocol["role_counts"]["test_gallery"] == dict(images=60294, identities=3000), "Gallery mismatch")
    weights = {}
    for row in read(TRAIN/"inventory.json")["models"]:
        if row["arm"] != B3:
            continue
        head = row["head"]
        path = TRAIN/"exports"/B3/head
        check(path/"export.json", (path/"COMPLETED").read_text().strip())
        meta = read(path/"export.json")
        require(all(row[k] == v for k, v in meta.items()) and row["status"] == "completed"
                and row["seed"] == SEED and row["classes"] == 4255 and row["epoch"] == 10
                and row["parent_sha256"] == PARENT and row["roles_sha256"] == protocol["roles_sha256"]
                and row["config"][0] == "resize_only" and head not in weights, "B3 checkpoint mismatch")
        check(path/"backbone.pt", meta["weights_sha256"])
        weights[head] = meta["weights_sha256"]
    require(set(weights) == set(HEADS) and weights == {
        r["model_head"]: r["weights_sha256"] for r in lineage["evaluation"]
        if r["model_arm"] == B3 and r["fit_epoch"] == 10}, "B3 lineage mismatch")

    check(S32/"COMPLETED.json", "4cc319349b4bddc25897d49f42a90e3ccdbf17e0dc27b9cc0ffac379ec88f239")
    receipt = read(S32/"COMPLETED.json")
    checked_files(S32, receipt["files"])
    done = read(GAIN/"COMPLETED.json")
    require(done["status"] == "completed" and done["bundle_manifest_sha256"] ==
            "af5ba5911cbaae2efdb709387e0427767bb2a227ef3cfbf12dcb345d955f42cf", "PQ64 report incomplete")
    check(GAIN/"bundle_manifest.json", done["bundle_manifest_sha256"])
    checked_files(GAIN, read(GAIN/"bundle_manifest.json")["files"])
    gain = read(GAIN/"analysis_summary.json")
    require(gain["model"]["backbone_sha256"] == weights["adaface"] and gain["calibration_arm"] == "raw_full744"
            and Path(gain["source_b3_dir"]) == S64, "Wrong PQ64 lineage")
    # The historical Stage 3 failed only in reporting. Use its separately sealed recovery and v2.
    checked_files(S64, gain["source_b3_digests"])
    recovery = read(S64/"report_recovery_v1/REPORT_RECOVERED.json")
    checked_files(S64, recovery["input_sha256"])
    checked_files(S64/"report_recovery_v1", recovery["files"])
    costs = [r for r in table(STUDY/"codec_cost.csv") if r["model_arm"] == B3 and r["fit_epoch"] == "10"
             and r["profile"] in PROFILES and r["transformed"] == "False"]
    require(len(costs) == 16 and {(r["model_head"], r["profile"]) for r in costs} == set(product(HEADS, PROFILES)),
            "B3 storage matrix incomplete")
    for r in costs:
        m = PROFILES[r["profile"]]
        require(int(r["payload_bytes"]) == (m or 4096) and (not m or (
            int(r["codec_parameter_bytes"]) == 1048576 and int(r["fit_count"]) == 52227
            and int(r["heuristic_min_points"]) == 39)), "Storage mismatch")
    for folder, m in ((S32, 32), (S64, 64)):
        p = read(folder/"plan.json")
        require(p["classes"] == 4255 and p["model"]["weights_sha256"] == weights["adaface"]
                and (p["fit_identities"], p["safety_identities"]) == (744, 320)
                and not p["direction_removal"] and not p["training_performed"]
                and p["input_manifest_sha"] == read(S32/"plan.json")["input_manifest_sha"], "Wrong 744 fit")
        cost = next(r for r in costs if r["model_head"] == "adaface" and PROFILES[r["profile"]] == m)
        check(folder/"codecs"/cost["codec_filename"], cost["codec_sha256"])
    important = [PAPER_PATH, TRAIN/"inventory.json", STUDY/"manifest.json", FULL/"manifest.json",
                 S32/"COMPLETED.json", GAIN/"COMPLETED.json", GAIN/"bundle_manifest.json",
                 S64/"report_recovery_v1/REPORT_RECOVERED.json", sv,
                 *(STUDY/f for f in ("survface_origin_roc.csv", "survface_iso_fp.csv",
                                    "survface_fbcc_vs_const_iso_fp.csv", "survface_operating.csv", "codec_cost.csv")),
                 *(s/f for s in (S32, S64) for f in ("matched_fp.csv", "fixed.csv", "plan.json")),
                 GAIN/"matched_fp_four_way_conditions.csv", GAIN/"protocol_b_frozen_separate.csv",
                 FULL/"A_origin_roc.csv"]
    return dict(weights=weights, full_checkpoints={str(i): plan["checkpoints"][str(i)] for i in (10, 40)},
                sources={str(p): sha256_file(p) for p in important}, codec_costs=costs)


def target(row):
    pct = float(row.get("target", row.get("target_fpir")))*100
    require(pct in TARGETS, "Unknown target")
    return int(pct)


def validate_rate(tp, fp, rate, realized, pct, iso):
    require(0 <= tp <= N and 0 <= fp <= U and tp / N == float(rate) and fp / U == float(realized),
            "SurvFace numerator or denominator mismatch")
    if iso:
        require(fp == U*pct//100, "Unmatched false-positive budget")


def measurement(r, fit, head, iso, source):
    pct, m = target(r), PROFILES[r["profile"]]
    space = "negative_squared_l2_adc" if m else "cosine"
    require(r["stage"] in METHODS and r["score_space"] == space and int(r["registered"]) == N
            and int(r["non_mated"]) == U, "Stage, score space or test cohort mismatch")
    tp, fp = int(r["tp"]), int(r["matched_fp"] if iso else r["fp"])
    validate_rate(tp, fp, r["tp_rate"], r["fp_rate"], pct, iso)
    out = dict(fit=fit, head=head, m=m, nbits=8 if m else 0, target_pct=pct, method=r["stage"],
               score_space=space, n=N, unknown=U, tp=tp, fp=fp, tpir=tp/N, actual_fpir=fp/U,
               target_met=fp*100 <= U*pct, source=source)
    if iso:
        require(r["diagnostic_only"] == "True" and int(r["requested_fp"]) == fp, "Invalid diagnostic")
        out.update(residual_offset=float(r["residual_offset"]), diagnostic_only=True)
    else:
        require(r["target_met"] == str(out["target_met"]) and r["applicable"] == "True"
                and tp+int(r["rank_fail"])+int(r["threshold_fail"]) == N, "Fixed outcome mismatch")
        out.update(rank_fail=int(r["rank_fail"]), threshold_fail=int(r["threshold_fail"]),
                   **{k: float(r[k]) for k in ("threshold_min", "threshold_max", "tp_ci_low", "tp_ci_high",
                                              "delta_vs_const_low", "delta_vs_const_high")})
    return out


def index(rows, fields):
    indexed = {tuple(r[k] for k in fields): r for r in rows}
    require(len(indexed) == len(rows), "Duplicate conditions")
    return indexed


def load_372():
    def subset(name):
        return [r for r in table(STUDY/name) if r["model_arm"] == B3 and r["arm"] == "raw_split372"
                and r["profile"] in PROFILES and r.get("stage", CONST) in METHODS]

    def collect(name, iso):
        rows = []
        for r in subset(name):
            require(r["fit_epoch"] == "10" and r["head"] == r["model_head"] and r["transformed"] == "False"
                    and (r["fit_non_mated"], r["safety_non_mated"]) == ("18870", "10929"), "Wrong split")
            rows.append(measurement(r, 372, r["head"], iso, STUDY.name+"/"+name))
        indexed = index(rows, ("head", "m", "target_pct", "method"))
        require(set(indexed) == set(product(HEADS, (0, *MS), TARGETS, METHODS)), "Incomplete 372 matrix")
        return indexed

    iso, fixed = collect("survface_iso_fp.csv", True), collect("survface_operating.csv", False)
    seen = set()
    for r in subset("survface_fbcc_vs_const_iso_fp.csv"):
        key = (r["head"], PROFILES[r["profile"]], target(r))
        require(key not in seen, "Duplicate FBCC pair")
        seen.add(key)
        for method in METHODS:
            item = iso[(*key, method)]
            require((int(r["tp_"+method]), int(r["matched_fp_"+method]), float(r["tp_rate_"+method])) ==
                    (item["tp"], item["fp"], item["tpir"]), "Paired iso-FP summary differs")
    require(len(seen) == 64, "Incomplete FBCC comparison")
    roc = [r for r in table(STUDY/"survface_origin_roc.csv")
           if r["model_arm"] == B3 and r["representation"] == "raw_split372" and r["fit_epoch"] == "10"]
    require(len(roc) == len({(r["model_head"], target(r)) for r in roc}) == 16, "Incomplete ROC")
    for r in roc:
        baseline = iso[r["model_head"], 0, target(r), CONST]
        require(int(r["true_positive_count"]) == baseline["tp"] and int(r["false_positive_count"]) == baseline["fp"]
                and float(r["tpir"]) == baseline["tpir"] and r["transformed"] == "False", "Origin ROC mismatch")
    return list(iso.values()), list(fixed.values())


def load_744():
    def stage(folder, iso):
        filename = "matched_fp.csv" if iso else "fixed.csv"
        data = table(folder/filename)
        require(all(r["calibration_arm"] == "raw_full744" for r in data), "744-fit source changed")
        rows = [measurement(r, 744, "adaface", iso, folder.name+"/"+filename)
                for r in data if r["stage"] in METHODS]
        return index(rows, ("m", "target_pct", "method"))

    iso, fixed = stage(S32, True), stage(S32, False)
    require(set(iso) == set(product((32,), TARGETS, METHODS)) and
            set(fixed) == set(product((0, 32), TARGETS, METHODS)), "Incomplete PQ32")
    prior, ops = stage(S64, True), stage(S64, False)
    for key in product((0,), TARGETS, METHODS):
        require({k:v for k,v in ops[key].items() if k != "source"} ==
                {k:v for k,v in fixed[key].items() if k != "source"}, "744 Origin differs across sources")
    fixed.update({k: v for k,v in ops.items() if k[0] == 64})
    for name, is_iso in (("matched_fp_four_way_conditions.csv", True), ("protocol_b_frozen_separate.csv", False)):
        verified = set()
        for row in table(GAIN/name):
            m, pct, method = PROFILES[row["profile"]], target(row), row["method"]
            key = m, pct, method
            require(row["calibration_arm"] == "raw_full744" and row["run_id"] == S64.name
                    and key not in verified and int(row["registered"]) == N and int(row["unknown"]) == U,
                    "Wrong PQ64 condition")
            verified.add(key)
            tp, fp = int(row["tp"]), int(row["common_matched_fp" if is_iso else "fp"])
            validate_rate(tp, fp, row["tpir_at_20"], row["actual_fpir"], pct, is_iso)
            if is_iso:
                if m:
                    require((prior[key]["tp"], prior[key]["fp"]) == (tp, fp), "Recovered iso-FP differs")
                iso[key] = measurement(dict(row, stage=method, non_mated=U, matched_fp=fp,
                                            tp_rate=row["tpir_at_20"], fp_rate=row["actual_fpir"],
                                            diagnostic_only="True"), 744, "adaface", True, GAIN.name+"/"+name)
            else:
                require((fixed[key]["tp"], fixed[key]["fp"]) == (tp, fp), "PQ64 fixed summary differs")
        require(verified == set(product((0, 64), TARGETS, METHODS)), "Incomplete 744 four-way table")
    for folder in (S32, S64):
        roc = [r for r in table(folder/"matched_fp.csv") if r["stage"] == "origin_cosine_roc"]
        require(len(roc) == 4 and all(iso[0, target(r), CONST]["tp"] == int(r["true_positive_count"])
                                     and iso[0, target(r), CONST]["fp"] == int(r["false_positive_count"])
                                     for r in roc), "744 Origin ROC differs")
    return list(iso.values()), list(fixed.values())


def reuse():
    provenance = verify_sources()
    iso, fixed = load_372()
    extra, operating = load_744()
    full = table(FULL/"A_origin_roc.csv")
    require(len(full) == 8 and {(int(r["epoch"]), target(r)) for r in full} == set(product((10, 40), TARGETS)),
            "Incomplete 5319 Origin-only reference")
    for row in full:
        require(int(row["registered"]) == N and int(row["non_mated"]) == U, "5319 cohort mismatch")
        validate_rate(int(row["tp"]), int(row["fp"]), row["tpir"], row["realized_fpir"], target(row), True)
    return dict(provenance=provenance, iso=iso+extra, fixed=fixed+operating, full=full)
