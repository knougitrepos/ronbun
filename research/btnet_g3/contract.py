"""Pinned G2/BTNet contracts, official benchmark table, and G3 fail-closed authorization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from research.btnet_survface.common import (
    ContractError,
    config,
    read_json,
    require,
    sha,
)
from research.btnet_survface.decisions import a0_gate

ROOT = Path(__file__).resolve().parents[2]

# Pinned upstream completed artifacts (read-only lineage; never overwritten).
G2_METADATA_RUN = "btnet_sf_shared_S_20261225T045329_a9e2543ece8c"
G2_METADATA_MANIFEST_SHA256 = "a43ade417540453b7e2c3526f17396f2f648d61c81dbbb4a73f409f4841014b"
G2_STAGE2_FINAL_PATH = (
    ROOT / "publish/support/survface_btnet_g2_transfer_20261225_v1/07_stage2_final.json"
)
G2_STAGE2_FINAL_SHA256 = "ebc912fdecc22a54d12e20015e0c78a80f4cd40425bb9ce0b1f689233ffb28ef"

BTNET_COMMIT = "df06e02fa4cff2fafec52078ea6cf858f36d5f76"
BTNET_EVAL_SHA256 = "94d4ce7036196d858a9d039fad81454cc63a7f53c7ecc9623e9a552e6b685b45"

BRANCH_ORDER = (112, 28, 14, 7)
BRANCH_BOUNDS_INCLUSIVE: dict[int, tuple[int, int]] = {
    112: (29, 1000),
    28: (15, 28),
    14: (8, 14),
    7: (1, 7),
}
OFFICIAL_TARGETS_PCT = (30, 20, 10, 5, 1)
OFFICIAL_BATCH_SIZE = 200
OFFICIAL_WORKERS = 4

# Local verified QMUL-SurvFace official Identification Test Set counts (G2 run).
OFFICIAL_COUNTS = {
    "G_ids": 3000,
    "G_images": 60294,
    "G_single_image_ids": 988,
    "K_ids": 3000,
    "K_images": 60423,
    "U_images": 121736,
    "total_images": 242453,
    "branch_counts_total": {
        112: 87820,   # G 20,161 + K 23,134 + U 44,525
        28: 108092,   # G 27,284 + K 25,567 + U 55,241
        14: 46531,    # G 12,847 + K 11,720 + U 21,964
        7: 10,        # G 2 + K 2 + U 6
    },
}

# Official BTNet SurvFace FT (max+ceil) TPIR@20 (%) and AUC (%) references.
# 5% is NOT published in either the BMVC 2023 paper or the official README.
OFFICIAL_BENCHMARK_FT_MAX_CEIL: dict[str, dict[str, Any]] = {
    "30": {
        "tpir_pct": 31.2,
        "source": "BMVC 2023 Table 2 & README",
        "gate_role": "reproduction_target",
    },
    "20": {
        "tpir_pct": 26.9,
        "source": "BMVC 2023 Table 2 & README",
        "gate_role": "reproduction_target",
    },
    "10": {
        "tpir_pct": 20.6,
        "source": "BMVC 2023 Table 2 & README",
        "gate_role": "reproduction_target",
    },
    "5": {
        "tpir_pct": None,
        "source": "논문·README 미공개 (신규 기준선 측정)",
        "gate_role": "new_measurement_only",
    },
    "1": {
        "tpir_pct": 2.5,
        "source": "공식 README 단독 보고 (논문 본문 미보고)",
        "gate_role": "reproduction_target",
    },
    "AUC": {
        "value_pct": 35.4,
        "source": "BMVC 2023 Table 2 & README",
        "gate_role": "diagnostic_only",
    },
}


def evaluate_official_a0_gate(
    operating_points: dict[int, dict[str, int]],
    *,
    integrity_passed: bool = True,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Delegate strictly to G2's pinned roadmap §5.2 A0 reproduction gate."""
    loaded_cfg = config() if cfg is None else cfg
    return a0_gate(operating_points, loaded_cfg, integrity_passed=integrity_passed)


def require_g3_production_authorization(
    approval_path: Path,
    authority_path: Path,
    *,
    expected_token: str | None = None,
    stage2_final_path: Path = G2_STAGE2_FINAL_PATH,
) -> dict[str, Any]:
    """Fail-closed gate for real-face inference and official G3 evaluation.

    Requires BOTH:
      1) Confirmed institutional data-use basis (``real_face_authority_confirmed=True``)
      2) Explicit G3 approval receipt (``G3_approved=True``, token, matching Stage-2 SHA-256)
    """
    approval_path = Path(approval_path)
    authority_path = Path(authority_path)
    stage2_final_path = Path(stage2_final_path)

    require(stage2_final_path.is_file(), f"Missing Stage-2 final receipt: {stage2_final_path}")
    stage2_sha = sha(stage2_final_path)
    require(stage2_sha == G2_STAGE2_FINAL_SHA256, "Stage-2 final receipt SHA-256 mismatch")
    stage2_doc = read_json(stage2_final_path)
    require(
        stage2_doc.get("status") == "PASS"
        and stage2_doc.get("g2_gpu_transfer_technical_ready") is True,
        "Stage-2 technical readiness is not PASS",
    )

    require(authority_path.is_file(), f"Missing data authority confirmation: {authority_path}")
    authority_doc = read_json(authority_path)
    require(
        authority_doc.get("real_face_authority_confirmed") is True
        and bool(authority_doc.get("institutional_basis")),
        "Institutional real-face data authority is not confirmed (HOLD)",
    )

    require(approval_path.is_file(), f"Missing explicit G3 approval receipt: {approval_path}")
    approval_doc = read_json(approval_path)
    require(approval_doc.get("G3_approved") is True, "G3_approved is not True")
    token = approval_doc.get("token")
    require(isinstance(token, str) and len(token) >= 8, "Invalid G3 approval token")
    if expected_token is not None:
        require(token == expected_token, "G3 approval token mismatch")
    require(
        approval_doc.get("stage2_final_sha256") == stage2_sha,
        "G3 approval does not bind current Stage-2 final SHA-256",
    )
    require(
        approval_doc.get("authority_sha256") == sha(authority_path),
        "G3 approval does not bind current authority confirmation SHA-256",
    )

    return {
        "authorized": True,
        "stage2_final_sha256": stage2_sha,
        "authority_sha256": sha(authority_path),
        "approval_sha256": sha(approval_path),
        "token": token,
    }
