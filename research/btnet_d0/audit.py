"""Post-computation validation using only non-identifying summaries, no input or score access."""

from __future__ import annotations
import csv
import math
from pathlib import Path
from .contract import RUN, SUP, ID, dump, read, entry, need, now, sha, pin


def near(x, y, abs_tol=2e-12):
    need(math.isclose(float(x), float(y), abs_tol=abs_tol, rel_tol=1e-11), "aggregate identity")


def table_rows(filename):
    with (RUN / "summary" / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    draft = read(RUN / "COMPUTED.json")
    need(
        not (RUN / "HOLD.json").exists()
        and draft["phase"] == "computed"
        and draft["freeze_sha256"]
        == sha(SUP / "04_freeze.json")
        == read(SUP / "04_pin.json")["freeze"]["sha256"],
        "computation seal",
    )
    for r in draft["records"]:
        path = Path(r["path"])
        need(
            RUN in path.resolve().parents and path.suffix in (".json", ".jsonl", ".csv"), "payload boundary"
        )
        pin(path, r)
    check = RUN / "checks"
    summary = RUN / "summary"
    source = read(check / "01_inputs.json")
    code = read(check / "02_codec.json")
    occ = read(summary / "occupancy.json")
    cells = read(check / "03_cell_audit.json")
    numeric = read(check / "06_numeric.json")
    access = read(check / "07_access.json")
    b = read(summary / "screen.json")
    need(
        source["counts"] == {"Gd": [3000, 61433], "P": [1251, 51620], "inner": [496, 21533]}
        and source["fit_read_each"]["payload_bytes"] == 21533 * 512 * 4
        and not source["fit_read_each"]["whole_mixed_file_read"]
        and source["independent_reference_bytes_equal"],
        "row audit",
    )
    need(
        access["all_input_payloads_opened"] == 17
        and not access["cuda_initialized"]
        and not access["raw_kept"],
        "runtime audit",
    )
    blocks = table_rows("blocks.csv")
    need(
        len(blocks) == 64
        and cells["cells"] == 16384
        and cells["distinct_id_reference"]
        and cells["abs_max"] <= 2e-12
        and code["matched_byte_positions"] == 192000
        and not code["centroids_changed"],
        "cells and assignment",
    )
    need(
        sum(int(row["p_under10"]) for row in blocks) == occ["sparse_cells"]
        and sum(int(row["p_empty"]) for row in blocks) == occ["empty_cells"]
        and sum(int(row["gd_fallback"]) for row in blocks) == occ["substitutions"] <= 9600
        and sum(int(row["gd_empty"]) for row in blocks) == occ["empty_substitutions"]
        and occ["total_positions"] == 192000
        and occ["passed"],
        "sparse share",
    )
    for row in blocks:
        need(int(row["p_n"]) == 51620, "cell denominator")
        near(float(row["p_mean_residual_sq_per_dim"]) + float(row["p_centered_per_dim"]), row["v_block"])
    for name, col in [
        ("p_mse_per_dim", "v_block"),
        ("gd_mse_per_dim", "gd_real_mse_per_dim"),
        ("gd_mean_predicted_mse_per_dim", "gd_predicted_mse_per_dim"),
    ]:
        near(occ[name], sum(float(x[col]) for x in blocks) / 64)
    times = table_rows("timing.csv")
    need(
        len(times) == 85
        and all(
            int(r["first_ordinal"]) == 256 * i and int(r["stop_exclusive"]) == min(21533, (i + 1) * 256)
            for i, r in enumerate(times)
        ),
        "one-pass coverage",
    )
    prefix = read(check / "05_progress_002.json")
    need(
        prefix["completed_queries"] == 512 and prefix["aggregated_checks"]["pq_bit_matches"] == 512,
        "prefix audit",
    )
    need(
        numeric["pq_bit_matches"] == 21533
        and numeric["candidate_pairs"] == 64599000
        and numeric["min_scaled_mad"] > 1e-8
        and numeric["legacy_lex_rows"] >= 96
        and numeric["secondary_oracle"]["sample_n"] >= 64,
        "score counts",
    )
    need(
        numeric["origin_max_abs"] <= 2e-6
        and numeric["adc64_max_abs"] <= 1e-5
        and numeric["unit_max_abs"] <= 2.5e-6
        and max(
            numeric["identity_max_abs"],
            numeric["winner_identity_max_abs"],
            numeric["secondary_oracle"]["oracle_abs_max"],
        )
        <= 2e-12,
        "score audit",
    )
    groups = {r["group"]: r for r in table_rows("descriptive.csv")}
    g = groups["all"]
    lo, hi = groups["low_u"], groups["high_u"]
    pt = b["point"]
    need(
        int(g["n"]) == 21533
        and int(g["ids"]) == 496
        and int(lo["n"]) == pt["low_n"]
        and int(hi["n"]) == pt["high_n"],
        "counts",
    )
    for members in [["low_u", "middle_u", "high_u"], ["branch_7", "branch_14", "branch_28", "branch_112"]]:
        subs = [groups[k] for k in members if int(groups[k]["n"]) > 0]
        need(sum(int(s["n"]) for s in subs) == 21533, "disjoint group accounting")
        for k in [j for j in g if j.startswith("mean_")]:
            near(math.fsum(int(s["n"]) * float(s[k]) for s in subs) / 21533, g[k])
    for row in groups.values():
        if int(row["n"]) == 0:
            continue
        near(float(row["mean_loss_cell"]) - float(row["mean_loss_block"]), row["mean_delta"])
        near(-float(row["mean_r"]) - float(row["mean_bias"]), row["mean_raw_over"])
        near(row["adjusted_over_positive_part_mean"], row["mean_positive"])
    near(pt["loss_difference"], float(g["mean_loss_cell"]) - float(g["mean_loss_block"]))
    near(pt["positive_difference"], float(hi["mean_positive"]) - float(lo["mean_positive"]))
    need(
        b["ids"] == 496
        and b["seed"] == 8972
        and b["repetitions"] == b["valid"] == 2000
        and b["one_tail"] == 0.025
        and b["oracle_replicates"] == 32
        and b["oracle_max_abs"] <= 2e-12,
        "paired bootstrap",
    )
    upper, lower = b["oracle_bounds"]
    near(upper, b["loss_upper_975"])
    near(lower, b["tail_lower_025"])
    result = "PASS" if upper < 0 < lower else "FAIL"
    need(
        result == b["status"] == draft["status"]
        and (upper < 0) == b["loss_pass"]
        and (lower > 0) == b["tail_pass"],
        "predeclared decision",
    )
    return dict(
        at=now(),
        audit="PASS",
        d0_screen=result,
        eligible_to_propose_further_design=result == "PASS",
        checks=[
            "frozen execution",
            "manifest hashes",
            "role sizes",
            "range isolation",
            "occupancy",
            "code assignments",
            "table reductions",
            "prefix reused",
            "block coverage",
            "winner arithmetic",
            "identity bootstrap check",
            "branch and quartile totals",
            "predeclared decision",
        ],
        block_count=len(times),
        queries=21533,
        identity_count=496,
        pairs=64599000,
        bootstrap_n=2000,
        gamma_selected=False,
        stage_after_d0_executed=False,
        official_evaluation=False,
    )


def complete():
    need(not (RUN / "COMPLETED").exists() and not (RUN / "run_manifest.json").exists(), "immutable result")
    result = verify()
    audit_file = RUN / "checks/08_audit.json"
    dump(audit_file, result)
    records = {f.relative_to(RUN).as_posix(): entry(f) for f in sorted(RUN.rglob("*")) if f.is_file()}
    need(
        all(Path(k).suffix in (".json", ".csv", ".jsonl") for k in records), "no sensitive payload formats"
    )
    meta = dict(
        schema="d0.v1",
        run_id=ID,
        status="completed",
        started=read(RUN / "start.json")["kst"],
        finish=now(),
        keep_raw_results=False,
        freeze=entry(SUP / "04_freeze.json"),
        audit=result,
        selection=result["d0_screen"],
        model="FT",
        profile="PQ64",
        data="P Gd inner fit only",
        files=records,
        notes="Diagnostic only, no acceptance or reranking. Prior observations and possible FT exposure. No independent confirmation.",
    )
    path = RUN / "run_manifest.json"
    dump(path, meta)
    seal = sha(path)
    with (RUN / "COMPLETED").open("x", encoding="ascii") as f:
        f.write(seal + "\n")
    need(
        read(path)["status"] == "completed" and (RUN / "COMPLETED").read_text().strip() == sha(path), "seal"
    )
    print("AUDIT PASS", result["d0_screen"], seal)


if __name__ == "__main__":
    complete()
