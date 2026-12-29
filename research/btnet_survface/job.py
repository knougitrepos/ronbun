"""One-shot G2 metadata publication with explicit receipt checks and no real-data inference."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from .common import (
    CONFIG,
    CONFIG_SHA,
    ROOT,
    DEVELOPMENT,
    OFFICIAL,
    QUARANTINE,
    check_sha,
    config,
    dump_json,
    fingerprint,
    hex_hash,
    kst,
    read_json,
    require,
    sha,
)
from .design import plan, planned_conditions
from .evidence import REVIEW, evidence, repos
from .files import csv_file, development_manifest, export, location, smoke_plan
from .inventory import inventory
from .ledger import read_ledgers
from .partition import audit, derive
from .replay import verify_roles

JOB = "btnet-survface.g2.metadata.v1"
ROWS = CONFIG.with_name("btnet_survface_rows_v1.json")
ROWS_SHA = "b715dc6e53bfeb744132886e930fa81443d5e83a84273ba1869cd909d0d15723"
REQUIRED = {
    "configuration.json",
    "query_schema.json",
    "stages/start.json",
    "stages/evidence.json",
    "stages/ledgers.json",
    "stages/inventory.json",
    "stages/split.json",
    "stages/verification.json",
    "stages/smoke.json",
    "summary/HOW_TO_READ.md",
    "summary/summary.json",
    "summary/roles.csv",
    "summary/intersections.csv",
    "summary/planned_conditions.csv",
    "summary/branch_counts.csv",
    "summary/bundle.json",
}


def _check_run_id(value: str) -> None:
    require(
        re.fullmatch(r"btnet_sf_shared_S_[0-9]{8}T[0-9]{6}_" + CONFIG_SHA[:12], value),
        "Require explicit KST run_id with config prefix",
    )


def _paths(path: Path) -> dict:
    found = {}
    for p in path.rglob("*"):
        require(not p.is_symlink() and p.resolve().is_relative_to(path.resolve()), "Output redirection")
        if p.is_file():
            name = p.relative_to(path).as_posix()
            if name not in {"run_manifest.json", "COMPLETED"}:
                found[name] = fingerprint(p)
    return found


def source_files() -> dict:
    return {
        p.relative_to(ROOT).as_posix(): sha(p)
        for p in [
            *sorted(Path(__file__).parent.glob("*.py")),
            CONFIG,
            ROWS,
            REVIEW / "01_preseal.json",
            REVIEW / "02_authority.json",
            ROOT / "notebooks/btnet/RUNBOOK.md",
            *sorted((ROOT / "tests/research").glob("test_btnet_g2*.py")),
            *sorted((ROOT / "notebooks/btnet").glob("*.ipynb")),
        ]
    }


@contextmanager
def new_run(root: Path):
    """Use CreateNew throughout. Existing runs, even failed ones, are immutable."""
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    except BaseException as exc:
        if not (root / "COMPLETED").exists():
            dump_json(
                root / "FAILED.json",
                dict(
                    at=kst(),
                    error=type(exc).__name__,
                    traceback=traceback.format_exc(),
                    last_recorded=sorted(p.stem for p in (root / "stages").glob("*.json")),
                    restart="Preserve this directory. Repair the cause and use a new approved ID. Never reuse partial roles.",
                ),
            )
        raise


def _record_summary(path, cfg, results, role_summary, smoke, keep):
    path.mkdir()
    (path / "HOW_TO_READ.md").write_text(
        "# BTNet G2 메타데이터 검산\n\n"
        "1. summary.json에서 작업 범위와 HOLD를 확인한다. completed는 원장 검산에만 해당한다.\n"
        "2. roles.csv는 원본과 파생 신원·장수, intersections.csv는 명목 원본 ID와 SHA-256 "
        "교집합이다. U의 익명 행은 ID 교집합에서만 제외한다. quarantine은 사용에서 제외한다. "
        "Gd와 Kd, G와 K는 신원을 의도적으로 공유한다. 원래 시험 중복은 유지한다.\n"
        "3. branch_counts.csv는 긴 변 기반 메타데이터 분기다. planned_conditions.csv의 "
        "조건은 실행 전이다. 실측 FPIR·TPIR·신뢰구간·속도는 전부 미측정이다. "
        "B는 사전 고정 평가, A는 동일 오탐 ROC 진단이다. 시행 전에 칸을 구분한다.\n"
        "4. 각 파일의 SHA-256, 바이트 및 추정 토큰은 bundle.json을 본다. run_manifest.json과 "
        "COMPLETED가 일치해야 한다. 상세 해석은 C:/ronbun/notebooks/btnet/RUNBOOK.md를 따른다.\n"
        "5. KEEP_RAW_RESULTS가 true이면 접근이 제한된 로컬 역할표와 격리 기록을 유지한다. "
        "false이면 행 단위 재생은 원본을 다시 검산해야 한다. 사람 단위 자료는 외부 전송하지 않는다.\n",
        encoding="utf-8",
        newline="\n",
    )
    overview = dict(
        id=path.parent.name,
        metadata_status="validated",
        G2="HOLD",
        G3_authorized=False,
        scope=cfg["scope"],
        sha256=CONFIG_SHA,
        model_status="G1 CPU-only synthetic PASS reused",
        evidence=results["evidence"],
        source_ledger=results["ledgers"],
        inventory=results["inventory"],
        signed_split=results["split"],
        replay=results["verification"],
        keep_raw_results=keep,
        actual_face_inference_count=0,
        blocked=smoke["reasons"],
        smoke_state=smoke["state"],
        official_scores_read=0,
        measured_fpir=None,
        measured_tpir=None,
        formal_fpir_guarantee=False,
        strict_FR_unseen="unmeasured",
        fit_status="not_run",
        measured_throughput=None,
        counts=role_summary["after"]["counts"],
        mask_counts=role_summary["mask_counts"],
        affected_rows=role_summary["affected_rows"],
        affected_groups=role_summary["affected_groups"],
        movements=role_summary["moves"],
        unique_hashes=role_summary["unique_hashes"],
        design=plan(cfg),
    )
    overview["design"]["keep_raw_results"] = keep
    dump_json(path / "summary.json", overview)
    csv_file(
        path / "roles.csv",
        ("phase", "role", "named_ids", "images", "distinct_sha256", "repeated_sha256", "extra_rows"),
        (
            (
                phase,
                role,
                *pair,
                internal["distinct_hashes"],
                internal["repeated_hashes"],
                internal["excess_rows"],
            )
            for phase in ("before", "after")
            for role, pair in role_summary[phase]["counts"].items()
            for internal in [role_summary[phase]["internal"][role]]
        ),
    )
    csv_file(
        path / "intersections.csv",
        ("phase", "pair", "named_source_ids", "byte_groups", "image_keys", "paths"),
        (
            (phase, pair, d["named_source_ids"], d["byte_groups"], d["image_keys"], d["paths"])
            for phase in ("before", "after")
            for pair, d in role_summary[phase]["pairs"].items()
        ),
    )
    csv_file(
        path / "branch_counts.csv",
        ("phase", "role", "7", "14", "28", "112"),
        (
            (phase, role, *(v["branches"].get(str(r), 0) for r in (7, 14, 28, 112)))
            for phase in ("before", "after")
            for role, v in role_summary[phase + "_distribution"].items()
        ),
    )
    csv_file(
        path / "planned_conditions.csv",
        ("scope", "model", "profile", "method", "target_pct", "state"),
        planned_conditions(cfg),
    )
    verify_summary(path, cfg, role_summary)
    stats = _paths(path)
    size = sum(x["size"] for x in stats.values())
    dump_json(
        path / "bundle.json",
        dict(
            id=path.parent.name,
            files=stats,
            total_bytes=size,
            estimated_tokens=(size + 2) // 3,
            estimate="ceil(UTF8 bytes/3), excludes index",
            order=[
                "HOW_TO_READ.md",
                "summary.json",
                "roles.csv",
                "intersections.csv",
                "branch_counts.csv",
                "planned_conditions.csv",
            ],
        ),
    )


def verify_summary(path: Path, cfg: dict, split: dict) -> None:
    import csv

    def data(name):
        with (path / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    result = read_json(path / "summary.json")
    require(
        result["counts"] == cfg["S"]["counts_ids_images"] == split["after"]["counts"]
        and result["G2"] == "HOLD"
        and not result["G3_authorized"],
        "Summary scope",
    )
    matrix = [tuple(r.values()) for r in data("planned_conditions.csv")]
    require(
        matrix == [tuple(map(str, v)) for v in planned_conditions(cfg)] and len(set(matrix)) == 70,
        "Planned matrix export",
    )
    for name, cols in (
        ("roles.csv", ("named_ids", "images")),
        ("branch_counts.csv", ("7", "14", "28", "112")),
    ):
        values = data(name)
        require(len(values) == 17, "Missing summary role")
        for r in values:
            key, role = r["phase"], r["role"]
            expected = split[key]["counts"][role]
            if name == "roles.csv":
                require([int(r[k]) for k in cols] == expected, "Summary counts")
            else:
                require(sum(int(r[k]) for k in cols) == expected[1], "Branch counts")
    pairs = data("intersections.csv")
    require(len(pairs) == 64, "Pair tables")
    for r in pairs:
        require(
            all(int(r[k]) == v for k, v in split[r["phase"]]["pairs"][r["pair"]].items()),
            "Intersection table",
        )


def validate_payload(root: Path, manifest: dict) -> None:
    require(
        manifest["schema"] == JOB
        and manifest["run_id"] == root.name
        and manifest["status"] == "completed"
        and manifest["G2"] == "HOLD"
        and manifest["G3_authorized"] is False
        and not (root / "FAILED.json").exists(),
        "Only completed metadata jobs can be verified",
    )
    require(manifest["configuration"] == CONFIG_SHA, "Wrong configuration")
    check_sha(root / "configuration.json", CONFIG_SHA)
    check_sha(root / "query_schema.json", ROWS_SHA)
    files = _paths(root)
    require(files == manifest["files"] and REQUIRED.issubset(files), "Missing, extra or changed output")
    details = {location(k) for k in (*DEVELOPMENT, QUARANTINE, *OFFICIAL)}
    details.update({"restricted/repeated.csv", "restricted/movements.json"})
    if manifest["keep_raw_results"]:
        require(details.issubset(files), "Incomplete private ledgers")
    else:
        require(not details.intersection(files), "Unexpected private data")
    index = read_json(root / "summary/bundle.json")
    require(
        index["id"] == root.name
        and index["files"]
        == {
            k.removeprefix("summary/"): v
            for k, v in files.items()
            if k.startswith("summary/") and k != "summary/bundle.json"
        },
        "Summary fingerprint",
    )
    verify_summary(root / "summary", config(), read_json(root / "stages/split.json"))


def verify(root: Path, expected: str) -> dict:
    _check_run_id(root.name)
    require(
        (root / "COMPLETED").is_file() and (root / "COMPLETED").read_text().strip() == expected,
        "Missing or wrong completion receipt",
    )
    check_sha(root / "run_manifest.json", expected)
    manifest = read_json(root / "run_manifest.json")
    validate_payload(root, manifest)
    return dict(
        metadata="verified",
        G2="HOLD",
        G3=False,
        run_id=root.name,
        manifest_sha256=expected,
        files=len(manifest["files"]),
        current_code_matches=(source_files() == manifest["code"]),
    )


def build(parent: Path, run_id: str, *, keep_raw_results: bool = True) -> dict:
    cfg = config()
    _check_run_id(run_id)
    base = Path(cfg["roots"]["output"])
    require(
        parent.resolve().is_relative_to(base.resolve())
        and parent.resolve() == parent.absolute()
        and not parent.resolve().is_relative_to(ROOT.resolve()),
        "Use the designated external output tree",
    )
    require(shutil.disk_usage(base.parent).free >= 2 * 1024**3, "Need 2 GiB free for G2")
    require(
        "torch" not in sys.modules and "faiss" not in sys.modules,
        "Start a clean interpreter for metadata only",
    )
    run = parent / run_id
    start, born = time.perf_counter(), kst()
    with new_run(run):
        code = source_files()
        (run / "stages").mkdir()
        with (run / "configuration.json").open("xb") as dest:
            dest.write(CONFIG.read_bytes())
        check_sha(run / "configuration.json", CONFIG_SHA)
        check_sha(ROWS, ROWS_SHA)
        require(read_json(ROWS)["config_sha256"] == CONFIG_SHA, "Schema lineage")
        with (run / "query_schema.json").open("xb") as dest:
            dest.write(ROWS.read_bytes())
        check_sha(run / "query_schema.json", ROWS_SHA)
        results = {}

        def record(name, data):
            path = run / "stages" / (name + ".json")
            dump_json(path, data)
            results[name] = dict(
                sha256=sha(path), recorded=kst(), elapsed_s=round(time.perf_counter() - start, 3)
            )

        record(
            "start",
            dict(
                id=run_id,
                scope=cfg["scope"],
                started_kst=born,
                code=code,
                git=repos(cfg),
                interpreter=sys.executable,
                python=sys.version,
                os=platform.platform(),
                versions_semantics="installed only",
                free_bytes=shutil.disk_usage(run).free,
                arguments=sys.argv,
                keep_raw_results=keep_raw_results,
                config_sha256=CONFIG_SHA,
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                cpu_only=True,
                CUDA_device_probed=False,
                restart="Retain failed run and phases, revalidate all source pins and start under a new approved run ID.",
            ),
        )
        record("evidence", evidence(cfg))
        rows, meta = read_ledgers(cfg)
        record("ledgers", meta)
        record("inventory", inventory(cfg, rows, record))
        split = derive(rows, cfg["S"])
        summary = audit(rows, split, cfg["S"])
        record("split", summary)
        if keep_raw_results:
            export(run, split)
            replay = verify_roles(rows, summary, directory=run)
            digests = {location(k): fingerprint(run / location(k)) for k in DEVELOPMENT}
            for intent in cfg["S"]["roles"]:
                development_manifest(run, intent, digests)
        else:
            replay = verify_roles(rows, summary, in_memory=split.buckets)
        record("verification", replay)
        smoke = smoke_plan(split, cfg)
        selected = smoke.pop("sample_keys")
        smoke["sample_commitment"] = hex_hash(json.dumps(selected, sort_keys=True).encode())
        if keep_raw_results:
            smoke["sample_keys"] = selected
        record("smoke", smoke)
        _record_summary(run / "summary", cfg, results, summary, smoke, keep_raw_results)
        require(
            code == source_files() and "torch" not in sys.modules and "faiss" not in sys.modules,
            "Implementation changed during run or unexpected model import",
        )
        manifest = dict(
            schema=JOB,
            status="completed",
            scope="metadata_only",
            run_id=run_id,
            start_kst=born,
            finish_kst=kst(),
            elapsed_s=round(time.perf_counter() - start, 3),
            G2="HOLD",
            G3_authorized=False,
            keep_raw_results=keep_raw_results,
            stages=results,
            configuration=CONFIG_SHA,
            code=code,
            files=_paths(run),
            git=repos(cfg),
        )
        dump_json(run / "run_manifest.json", manifest)
        validate_payload(run, read_json(run / "run_manifest.json"))
        signed = sha(run / "run_manifest.json")
        with (run / "COMPLETED").open("x", encoding="ascii") as stream:
            stream.write(signed + "\n")
    return verify(run, signed)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="G2 only. Default reads the locked plan. No GPU or model API."
    )
    tasks = p.add_mutually_exclusive_group()
    tasks.add_argument("--build-metadata", action="store_true")
    tasks.add_argument("--verify", type=Path)
    p.add_argument("--run-id")
    p.add_argument("--output-root", type=Path)
    p.add_argument("--keep-raw-results", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--manifest-sha256")
    p.add_argument("--approve-config-sha256")
    args = p.parse_args(argv)
    if args.build_metadata:
        require(
            args.run_id and args.approve_config_sha256 == CONFIG_SHA and not args.manifest_sha256,
            "Explicit approval, exact pinned configuration and unused ID required",
        )
        result = build(
            args.output_root or Path(config()["roots"]["output"]),
            args.run_id,
            keep_raw_results=args.keep_raw_results,
        )
    elif args.verify:
        require(
            args.manifest_sha256 and not args.run_id and not args.approve_config_sha256,
            "Provide the explicit completion hash for the output being inspected",
        )
        base = Path(config()["roots"]["output"])
        require(args.verify.resolve().is_relative_to(base.resolve()), "Only read named G2 metadata runs")
        result = verify(args.verify, args.manifest_sha256)
    else:
        result = plan()
        result["keep_raw_results"] = args.keep_raw_results
    print(json.dumps(result, indent=2, ensure_ascii=False))
