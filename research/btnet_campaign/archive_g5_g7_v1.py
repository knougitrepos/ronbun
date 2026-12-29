"""Archive pristine G5-G7 baseline artifacts, dev embeddings, code, configs, tests, logs, and v1 report.

Creates ``F:/ronbun_archive/btnet_g5_g7_pq_fbcc_baseline_20261226_v1`` exclusively (never overwrites),
verifies upstream manifest/receipt digests, copies every file with ``shutil.copy2``, verifies source-vs-copy
byte length and SHA-256 equality, and writes ``COPY_MANIFEST.json`` and ``README.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from . import policy

DEFAULT_ARCHIVE_DIR = Path("F:/ronbun_archive/btnet_g5_g7_pq_fbcc_baseline_20261226_v1")
PRIOR_G3G4_ARCHIVE = Path("F:/ronbun_archive/btnet_origin_reproduced_g3_g4_20261225_v1")

BASELINE_CAMPAIGN_FILES = (
    "__init__.py",
    "calibration_pq.py",
    "peer_gate.py",
    "policy.py",
    "stage1_smoke.py",
    "stage2_3_eval.py",
    "stage2_3_extract.py",
    "stage4_g4_crossval.py",
    "stage5_7_pq_fbcc.py",
    "wsl_gpu_runner.py",
)

SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}


def _iter_clean_files(folder: Path) -> list[Path]:
    out: list[Path] = []
    if not folder.exists():
        return out
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not SKIP_PARTS.intersection(p.parts) and not p.name.endswith((".pyc", ".pyo")):
            out.append(p)
    return out


def _verify_upstream_g5_g7_integrity() -> dict[str, Any]:
    """Verify G5 dev embedding manifests and G5-G7 receipt digests before archiving."""
    g5_ft = policy.G4_G7_OUT_ROOT / "btnet_g5_ft_dev_emb_20261225_v1"
    g5_pa = policy.G4_G7_OUT_ROOT / "btnet_g5_parent_dev_emb_20261225_v1"
    g57 = policy.G4_G7_OUT_ROOT / "btnet_g5_g7_pq_fbcc_20261225_v1"
    rec_path = policy.CAMPAIGN_SUPPORT_DIR / "05_g5_g7_receipt.json"

    for fam, ddir in (("FT", g5_ft), ("Parent", g5_pa)):
        m = policy.read_json(ddir / "extraction_manifest.json")
        policy.require(
            m.get("status") == "PASS" and m.get("family") == fam and m.get("target") == "dev",
            f"Invalid dev extraction manifest: {ddir}",
        )
        for fname, finfo in m["files"].items():
            actual = policy.sha_file(ddir / fname)
            policy.require(actual == finfo["sha256"], f"Dev embedding hash drift: {ddir / fname}")

    rec = policy.read_json(rec_path)
    policy.require(rec.get("status") == "PASS", "05_g5_g7_receipt.json status != PASS")
    checks = {
        "summary_sha256": (g57 / "summary/summary.json", rec["summary_sha256"]),
        "summary_bundle_sha256": (g57 / "summary_bundle.zip", rec["summary_bundle_sha256"]),
        "ft_frozen_rules_sha256": (g57 / "frozen_rules/FT_frozen_rules.json", rec["ft_frozen_rules_sha256"]),
        "parent_frozen_rules_sha256": (
            g57 / "frozen_rules/Parent_frozen_rules.json",
            rec["parent_frozen_rules_sha256"],
        ),
    }
    verified_digests: dict[str, str] = {}
    for key, (fpath, expected) in checks.items():
        got = policy.sha_file(fpath)
        policy.require(got == expected, f"G5-G7 receipt mismatch on {key}: {got} != {expected}")
        verified_digests[key] = got
    return verified_digests


def _collect_copy_plan() -> list[tuple[Path, str]]:
    """Return ordered list of (source_path, archive_relative_posix_path)."""
    plan: list[tuple[Path, str]] = []

    # 1. Prior G3/G4 archive lineage files
    for fname in ("COPY_MANIFEST.json", "README.md"):
        src = PRIOR_G3G4_ARCHIVE / fname
        policy.require(src.is_file(), f"Missing prior G3/G4 archive file: {src}")
        plan.append((src, f"prior_g3_g4/{fname}"))

    # 2. G4 crossval & G5-G7 results (FT/Parent dev embeddings, PQ32/64/128 raw/frozen_rules/summary)
    result_dirs = (
        "btnet_g4_crossval_20261225_v1",
        "btnet_g5_ft_dev_emb_20261225_v1",
        "btnet_g5_parent_dev_emb_20261225_v1",
        "btnet_g5_g7_pq_fbcc_20261225_v1",
    )
    for dname in result_dirs:
        root = policy.G4_G7_OUT_ROOT / dname
        policy.require(root.is_dir(), f"Missing G4-G7 result directory: {root}")
        for fpath in _iter_clean_files(root):
            rel = fpath.relative_to(root).as_posix()
            plan.append((fpath, f"results/{dname}/{rel}"))

    # 3. Exact 10 baseline files in research/btnet_campaign + this archiver tool
    camp_dir = policy.REPO_ROOT / "research/btnet_campaign"
    for fname in BASELINE_CAMPAIGN_FILES:
        src = camp_dir / fname
        policy.require(src.is_file(), f"Missing baseline campaign module: {src}")
        plan.append((src, f"ronbun/research/btnet_campaign/{fname}"))
    this_file = Path(__file__).resolve()
    plan.append((this_file, f"archiver_tool/{this_file.name}"))

    # 4. Supporting research packages, scripts, configs, tests, notebooks, architect, receipts/logs, v1 report
    repo_folders = (
        "research/btnet_g3",
        "research/btnet_survface",
        "scripts/btnet",
        "notebooks/btnet",
        "publish/support/survface_btnet_campaign_20261225_v1",
    )
    for rel_folder in repo_folders:
        folder = policy.REPO_ROOT / rel_folder
        if folder.is_dir():
            for fpath in _iter_clean_files(folder):
                sub = fpath.relative_to(policy.REPO_ROOT).as_posix()
                plan.append((fpath, f"ronbun/{sub}"))

    explicit_repo_files = (
        "architect/20261225.md",
        "configs/experiments/btnet_survface_v1.json",
        "configs/experiments/btnet_survface_rows_v1.json",
        "research/calibration/continuous.py",
        "research/calibration/conditional.py",
        "research/calibration/rejection.py",
        "research/evaluation/cluster_bootstrap.py",
        "research/evaluation/metrics.py",
        "tests/research/test_btnet_campaign.py",
        "tests/research/test_btnet_g2_author.py",
        "tests/research/test_btnet_g2_decisions.py",
        "tests/research/test_btnet_g2_safety.py",
        "tests/research/test_btnet_g3_prep.py",
        "publish/SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md",
    )
    for rel_file in explicit_repo_files:
        src = policy.REPO_ROOT / rel_file
        policy.require(src.is_file(), f"Missing baseline repo file: {src}")
        plan.append((src, f"ronbun/{rel_file}"))

    return plan


def build_g5_g7_baseline_archive(archive_dir: Path = DEFAULT_ARCHIVE_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    archive_dir = Path(archive_dir)
    policy.require(not archive_dir.exists(), f"Refusing to overwrite existing archive: {archive_dir}")

    git_state = policy.check_repo_immutability()
    upstream_digests = _verify_upstream_g5_g7_integrity()
    plan = _collect_copy_plan()

    archive_dir.mkdir(parents=True, exist_ok=False)
    copied_entries: list[dict[str, Any]] = []
    total_bytes = 0

    for src, rel_posix in plan:
        dst = archive_dir / Path(rel_posix)
        policy.require(not dst.exists(), f"Duplicate archive destination: {dst}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_sha = policy.sha_file(src)
        src_size = int(src.stat().st_size)
        shutil.copy2(src, dst)
        dst_sha = policy.sha_file(dst)
        dst_size = int(dst.stat().st_size)
        policy.require(
            src_sha == dst_sha and src_size == dst_size,
            f"Archive SHA-256 verification failed for {src} -> {dst}",
        )
        total_bytes += dst_size
        copied_entries.append(
            {
                "source": str(src),
                "relative": str(Path(rel_posix)),
                "bytes": dst_size,
                "sha256": dst_sha,
            }
        )

    prior_manifest_sha = policy.sha_file(PRIOR_G3G4_ARCHIVE / "COPY_MANIFEST.json")
    ronbun_status = policy._git_cmd(policy.REPO_ROOT, "status", "--short", "--branch")
    facex_status = policy._git_cmd(policy.FACEX_ROOT, "status", "--short", "--branch")

    readme_lines = [
        "# BTNet G5–G7 PQ32/64/128 및 7종 보정 기준선 보존 아카이브 (2026-12-26)",
        "",
        "- **목적**: 신규 `D (Resolution+Norm+FIQA)` 중첩 보정 320조건 확장 실험 및 기존 보고서 정정 작업 착수 전, 2026-12-25 완료된 G5~G7 원본 산출물·개발 임베딩·동결 규칙·코드·설정·테스트·영수증·원본 통합보고서(v1)를 수정 없이 그대로 봉인한 불변 기준선 아카이브.",
        f"- **선행 아카이브 연결**: `{PRIOR_G3G4_ARCHIVE}` (`COPY_MANIFEST.json` SHA-256: `{prior_manifest_sha}`).",
        f"- **검증된 파일 수 / 총 용량**: `{len(copied_entries)}`개 파일, `{total_bytes:,}` bytes (`{total_bytes / (1024**2):.2f}` MiB), 원본 대비 복사본 파일별 SHA-256 100% 일치 검증 완료.",
        "",
        "## 주요 포함 범위",
        "1. `results/btnet_g5_ft_dev_emb_20261225_v1/` 및 `results/btnet_g5_parent_dev_emb_20261225_v1/`: FT·Parent 개발 분할(`P 51,620 / Gd 61,433 / Kd 62,545 / fit 33,754 / safety 10,929`, 총 220,281장) 원본 임베딩·노름·분기 순서 및 `extraction_manifest.json`.",
        "2. `results/btnet_g5_g7_pq_fbcc_20261225_v1/`: PQ32/64/128 코드북(`centroids.npy`), 갤러리 코드(`gd_codes.npy`, `g_codes.npy`), 공식 시험 점수·순위(`test_*`), 동결 보정 규칙 134개(`FT 82 + Parent 52`), 집계 JSON·CSV, `HOW_TO_READ.md`, `summary_bundle.zip`.",
        "3. `results/btnet_g4_crossval_20261225_v1/`: 공식 A0 vs A1a/A1b/A1c 프로토콜 교차검증 요약.",
        "4. `ronbun/`: 실행 당시 `research/btnet_campaign`(10개 모듈), `research/btnet_g3`, `research/btnet_survface`, 보정·평가 코어 모듈, `configs/experiments/btnet_survface*.json`, 단위 테스트 5종(72개 테스트), `publish/support/survface_btnet_campaign_20261225_v1/` 승인·영수증 로그 23종, 원본 `SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md`.",
        "",
        "## 보존 시점 주의사항 (후속 정정 아카이브와의 관계)",
        "- 본 아카이브의 `SurvFace_BTNet_G3_G7_PQ_FBCC_통합결과보고서_20261225_v1.md` 표 4.3(`Parent @1%` 대조군 11개 셀)에는 `protocol_b_fixed_thresholds.csv` 수치가 오기된 원본 상태가 역사적 증적으로 그대로 보존되어 있다(실제 CSV 원본 `protocol_a_controls_7method.csv`는 정상).",
        "- 본 아카이브의 `calibration_pq.py` 내 `Resolution+FIQA = ('fiqa_score', 'log2_res')` 역시 첫 변수 스플라인 규칙이 그대로 보존되어 있으며, 선언형 스플라인 정정 및 320개 전 조건 확장 결과는 별도 신규 아카이브(`btnet_nested_d_and_errata_20261226_v1`)에 분리 저장한다.",
        "- **윤리·보안 고지**: 기관 IRB 판단(`U1`) 및 DukeMTMC/MS1M 계보(`U2/U3`)는 미확인 상태(`real_face_authority_confirmed=False`)이며, 로컬 연구 전용으로만 보존하고 외부 공유·재배포·Git 커밋/푸시를 금지한다.",
        "",
        "## 무결성 재검증 명령 (PowerShell)",
        "```powershell",
        "$env:PYTHONDONTWRITEBYTECODE='1'",
        f"py -3.11 -B -m research.btnet_campaign.archive_g5_g7_v1 --verify-only --archive-dir \"{archive_dir}\"",
        "```",
        "",
    ]
    readme_path = archive_dir / "README.md"
    with readme_path.open("x", encoding="utf-8", newline="\n") as rf:
        rf.write("\n".join(readme_lines))
        rf.flush()
        os.fsync(rf.fileno())
    readme_sha = policy.sha_file(readme_path)

    manifest_doc = {
        "schema": "btnet.g5_g7.baseline.archive.v1",
        "created_kst": policy.kst_now(),
        "status": "PASS_ALL_SHA256_VERIFIED",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "prior_archive": str(PRIOR_G3G4_ARCHIVE),
        "prior_manifest_sha256": prior_manifest_sha,
        "upstream_verified_digests": upstream_digests,
        "readme_sha256": readme_sha,
        "file_count": len(copied_entries),
        "total_bytes": total_bytes,
        "git": [
            {
                "path": str(policy.REPO_ROOT),
                "head": git_state["ronbun_head"],
                "tracked_modifications": git_state["ronbun_tracked_modifications"],
                "staged_modifications": git_state["ronbun_staged_modifications"],
                "status": ronbun_status,
            },
            {
                "path": str(policy.FACEX_ROOT),
                "head": git_state["facex_head"],
                "clean": git_state["facex_clean"],
                "status": facex_status,
            },
        ],
        "files": copied_entries,
    }
    manifest_sha = policy.write_json_exclusive(archive_dir / "COPY_MANIFEST.json", manifest_doc)
    return {
        "archive_dir": str(archive_dir),
        "file_count": len(copied_entries),
        "total_bytes": total_bytes,
        "manifest_sha256": manifest_sha,
        "readme_sha256": readme_sha,
        "elapsed_s": manifest_doc["elapsed_s"],
    }


def verify_existing_archive(archive_dir: Path) -> dict[str, Any]:
    archive_dir = Path(archive_dir)
    manifest_path = archive_dir / "COPY_MANIFEST.json"
    doc = policy.read_json(manifest_path)
    policy.require(doc.get("status") == "PASS_ALL_SHA256_VERIFIED", "Archive manifest status != PASS")
    policy.require(policy.sha_file(archive_dir / "README.md") == doc["readme_sha256"], "Archive README hash mismatch")
    checked_bytes = 0
    for item in doc["files"]:
        rel_p = archive_dir / Path(item["relative"])
        policy.require(rel_p.is_file(), f"Missing archived file: {rel_p}")
        got_sha = policy.sha_file(rel_p)
        got_sz = int(rel_p.stat().st_size)
        policy.require(
            got_sha == item["sha256"] and got_sz == int(item["bytes"]),
            f"Archived file hash/size mismatch: {rel_p}",
        )
        src_p = Path(item["source"])
        if src_p.is_file():
            policy.require(policy.sha_file(src_p) == got_sha, f"Source vs archive drift: {src_p}")
        checked_bytes += got_sz
    policy.require(
        len(doc["files"]) == int(doc["file_count"]) and checked_bytes == int(doc["total_bytes"]),
        "Archive file count or byte total mismatch",
    )
    return {
        "status": "PASS",
        "archive_dir": str(archive_dir),
        "verified_files": len(doc["files"]),
        "verified_bytes": checked_bytes,
        "manifest_sha256": policy.sha_file(manifest_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        res = verify_existing_archive(args.archive_dir)
    else:
        res = build_g5_g7_baseline_archive(args.archive_dir)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
