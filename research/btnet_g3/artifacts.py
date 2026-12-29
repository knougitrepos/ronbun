"""G3 artifact retention, storage estimation, and ChatGPT-ready summary packaging."""

from __future__ import annotations

import json
import math
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from research.btnet_survface.common import dump_json, kst, require, sha

DEFAULT_G3_OUTPUT_ROOT = Path("F:/ronbun_results/btnet_g3_v1")

# Conservative per-model storage estimates (excluding full 2.2 GB+ cosine matrix).
EST_RAW_BYTES_PER_MODEL = (
    # Raw FP32 embeddings (G 60,294 + K 60,423 + U 121,736) * 512 * 4 = ~496.5 MB
    242453 * 512 * 4
    # Gallery templates 3,000 * 512 * 4 = ~6.1 MB
    + 3000 * 512 * 4
    # Per-query Top-20 indices/scores & diagnostics (~250 MB conservative)
    + 250 * 1024 * 1024
)
EST_SUMMARY_BYTES_PER_MODEL = 2 * 1024 * 1024


def estimate_storage_plan(
    free_bytes_c: int,
    free_bytes_f: int,
    *,
    num_models: int = 1,
    keep_raw_results: bool = True,
) -> dict[str, Any]:
    """Estimate storage budget against available C: and F: space."""
    per_model = EST_RAW_BYTES_PER_MODEL if keep_raw_results else EST_SUMMARY_BYTES_PER_MODEL
    expected = per_model * num_models
    return {
        "keep_raw_results": keep_raw_results,
        "num_models": num_models,
        "keep_full_score_matrix": False,
        "free_bytes_c": free_bytes_c,
        "free_bytes_f": free_bytes_f,
        "expected_bytes_per_model": per_model,
        "expected_bytes_total": expected,
        "expected_mib_total": round(expected / (1024**2), 2),
        "fits_f_with_headroom": free_bytes_f > expected + 2 * 1024**3,
        "recommended_root": str(DEFAULT_G3_OUTPUT_ROOT),
    }


def _how_to_read_markdown(meta: dict[str, Any], keep_raw_results: bool) -> str:
    retention_note = (
        "- `KEEP_RAW_RESULTS=True`: 원벡터 `.npy`(G/K/U/갤러리 템플릿), 1,000점 격자 CSV가 `raw/`에 보존됩니다. "
        "전체 유사도 행렬(약 2.2 GB+)은 용량 절감을 위해 저장하지 않습니다(`keep_full_score_matrix=False`)."
        if keep_raw_results
        else "- `KEEP_RAW_RESULTS=False`: 집계 요약(`summary/`)과 해석 안내·출처 기록만 남기고 임시 원자료(`raw/`)는 삭제했습니다. "
        "질의 단위 재분석·A1b 재집계·PQ 후속 적합에는 원벡터 재추출이 필요합니다."
    )
    return "\n".join([
        "# BTNet QMUL-SurvFace G3 공식 재현 결과 해석 안내",
        "",
        "## 1. 연구 질문 및 비교 조건",
        f"- 모델: `{meta['model_name']}` (`model_uid={meta['model_uid']}`)",
        "- 프로토콜: A0 (BTNet 저자 `eval_survface_1n_multi_reso.py` 원규약: `max+ceil`, 원 배치 200 내 필터링, FP32 순차 갤러리 평균 후 L2, `torch.topk(k=20)`, 엄격 `>`, 1,000점 CPU FP32 격자)",
        "- 목표 FPIR 5개 지점: 30%, 20%, 10%, 5%, 1%",
        "  - **30% / 20% / 10%**: BMVC 2023 Table 2 및 공식 README 보고치",
        "  - **1%**: 공식 README 단독 보고치 (논문 본문 미보고)",
        "  - **5%**: 논문·README **미공개 항목** (신규 기준선 측정, 재현 합격 게이트 제외)",
        "",
        "## 2. 지표 정의 및 읽기 순서",
        "1. `summary.json` → `comparison_table.csv` → `operating_points_diagnostics.json` → `retention_manifest.json` 순으로 확인합니다.",
        "2. `TPIR@20` = 정답 신원이 Top-20에 포함되고 **정답 신원 점수 > th**인 K 질의 비율 (분모 `n_K`).",
        "3. `realized_fpir` = U 이미지당 최대점수 > th인 비율 (분모 `n_U`). 목표 FPIR와 실제 FPIR의 차이(`fpir_gap_pp`)가 `±0.05%p` 초과이면 인접 격자를 진단합니다.",
        "4. `TP + rank_fail + threshold_fail == n_K` 항등식을 확인합니다.",
        "5. 판정 기준(로드맵 5.2절): 보고 4점 소수 첫째 자리 일치 시 `DISPLAY_MATCH`, 모두 `±0.10%p` 이내이면 `HOLD_NEAR`, 1점이라도 `>0.10%p`면 `STOP_MISMATCH`(`>0.30%p`면 전면 재검산).",
        "",
        "## 3. 원본 결과 보존 정책",
        retention_note,
        "",
        "## 4. 주의 및 한계",
        "- 본 요약본은 ChatGPT 채팅 분석용 경량 집계입니다. 원본 파일·개인별 식별 정보는 포함되지 않습니다.",
        "- FT 체크포인트는 SurvFace 학습 5,319명을 잠재 노출했을 가능성이 있으며, A0 시험 격자 임계값은 배포·보정용으로 사용할 수 없습니다.",
    ]) + "\n"


def save_g3_run_artifacts(
    out_dir: Path,
    eval_result: dict[str, Any],
    *,
    run_id: str,
    keep_raw_results: bool = True,
    source_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write immutable G3 artifacts + always-generated ChatGPT summary bundle.

    When ``keep_raw_results=False``, temporary raw arrays are never kept after summary
    consistency is verified. Never overwrites an existing ``out_dir``.
    """
    out_dir = Path(out_dir)
    require(not out_dir.exists(), f"Refusing to overwrite existing run dir: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)
    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=False)
    raw_dir = out_dir / "raw"

    grid_res = eval_result["grid_result"]
    grid = grid_res["grid"]
    table = eval_result["comparison_table"]
    meta_info = {
        "run_id": run_id,
        "created_kst": kst(),
        "model_uid": eval_result["model_uid"],
        "model_name": eval_result["model_name"],
        "is_ft": eval_result["is_ft"],
        "num_classes": eval_result["num_classes"],
        "n_k": grid_res["n_k"],
        "n_u": grid_res["n_u"],
        "auc": grid_res["auc"],
        "auc_pct": grid_res["auc_pct"],
        "gate": eval_result["gate"],
        "keep_raw_results": keep_raw_results,
        "keep_full_score_matrix": False,
        "source_meta": source_meta or {},
    }

    raw_files: dict[str, dict[str, Any]] = {}
    if keep_raw_results:
        raw_dir.mkdir(parents=True, exist_ok=False)
        arrays = {
            "gallery_templates_unit.npy": eval_result["gallery_templates"].unit.numpy(),
            "gallery_templates_raw.npy": eval_result["gallery_templates"].raw.numpy(),
            "k_raw_norm.npy": eval_result["k_raw_norm"].numpy(),
            "k_top20_ids.npy": eval_result["k_ranked"].top_ids.numpy(),
            "k_top20_scores.npy": eval_result["k_ranked"].top_scores.numpy(),
            "k_true_scores.npy": eval_result["k_ranked"].true_identity_score.numpy(),
            "k_true_ranks.npy": eval_result["k_ranked"].true_identity_rank.numpy(),
            "u_raw_norm.npy": eval_result["u_raw_norm"].numpy(),
            "u_max_scores.npy": eval_result["u_max"].numpy(),
        }
        for fname, arr in arrays.items():
            fpath = raw_dir / fname
            np.save(fpath, arr, allow_pickle=False)
            raw_files[f"raw/{fname}"] = {"bytes": fpath.stat().st_size, "sha256": sha(fpath)}

        grid_csv = raw_dir / "a0_grid_1000.csv"
        lines = ["grid_index,threshold,tp,fp,tpir,fpir"]
        for i in range(len(grid.thresholds)):
            lines.append(
                f"{i},{float(grid.thresholds[i]):.10g},{int(grid.tp[i])},{int(grid.fp[i])},"
                f"{float(grid.tpir[i]):.10g},{float(grid.fpir[i]):.10g}"
            )
        grid_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
        raw_files["raw/a0_grid_1000.csv"] = {"bytes": grid_csv.stat().st_size, "sha256": sha(grid_csv)}

    # Always write ChatGPT-ready compact summary artifacts (independent of keep_raw_results).
    dump_json(summary_dir / "summary.json", meta_info)
    (summary_dir / "comparison_table.csv").write_text(table["csv"], encoding="utf-8", newline="\n")
    (summary_dir / "comparison_table.md").write_text(table["markdown"] + "\n", encoding="utf-8", newline="\n")
    dump_json(summary_dir / "operating_points_diagnostics.json", grid_res["operating_points"])
    (summary_dir / "HOW_TO_READ.md").write_text(
        _how_to_read_markdown(meta_info, keep_raw_results),
        encoding="utf-8",
        newline="\n",
    )

    # Cross-check summary numbers match exact in-memory counts before finalizing retention.
    for pct, cell in grid_res["operating_points"].items():
        require(
            cell["tp"] + cell["rank_fail"] + cell["threshold_fail"] == grid_res["n_k"],
            f"Summary accounting mismatch at FPIR {pct}%",
        )

    retention = {
        "keep_raw_results": keep_raw_results,
        "keep_full_score_matrix": False,
        "raw_files": raw_files,
        "raw_dir_present": raw_dir.exists(),
        "raw_total_bytes": sum(v["bytes"] for v in raw_files.values()),
        "non_retained_reanalysis_limits": (
            []
            if keep_raw_results
            else [
                "A1a/A1b/A1c 재집계 불가 (원벡터 재추출 필요)",
                "질의 단위 순위/동점 재분석 불가",
                "PQ/FBCC 후속 적합 불가",
            ]
        ),
    }
    dump_json(summary_dir / "retention_manifest.json", retention)

    # Package compact summary_bundle.zip with byte & token estimates.
    bundle_files = sorted(p for p in summary_dir.iterdir() if p.is_file())
    uncompressed_bytes = sum(p.stat().st_size for p in bundle_files)
    bundle_path = out_dir / "summary_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in bundle_files:
            zf.write(p, arcname=p.name)
    bundle_index = {
        "bundle_file": bundle_path.name,
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": sha(bundle_path),
        "file_count": len(bundle_files),
        "uncompressed_bytes": uncompressed_bytes,
        "estimated_tokens_utf8_div3": math.ceil(uncompressed_bytes / 3),
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in bundle_files},
        "recommended_upload_order": [
            "HOW_TO_READ.md",
            "summary.json",
            "comparison_table.csv",
            "operating_points_diagnostics.json",
            "retention_manifest.json",
        ],
    }
    dump_json(summary_dir / "bundle_index.json", bundle_index)

    # Double-check keep_raw_results=False leaves zero raw/ artifacts.
    if not keep_raw_results and raw_dir.exists():
        shutil.rmtree(raw_dir)
    require(keep_raw_results == raw_dir.exists(), "Retention directory state mismatch")

    manifest = {
        "schema": "btnet-g3-a0.v1",
        "run_id": run_id,
        "status": "completed",
        "keep_raw_results": keep_raw_results,
        "summary_bundle_sha256": bundle_index["bundle_sha256"],
        "summary_files": bundle_index["files"],
        "raw_file_count": len(raw_files),
        "gate_state": eval_result["gate"]["state"],
    }
    dump_json(out_dir / "run_manifest.json", manifest)
    (out_dir / "COMPLETED").write_text(sha(out_dir / "run_manifest.json") + "\n", encoding="utf-8")
    return manifest
