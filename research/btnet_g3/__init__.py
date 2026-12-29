"""BTNet official QMUL-SurvFace 1:N Origin reproduction preparation package.

Separated from ``research.btnet_survface`` so existing G2 AST safety tests and
immutable G2 metadata receipts remain untouched. Real-face execution requires
both confirmed institutional authority and explicit G3 approval receipts.
"""

from .contract import (
    BTNET_COMMIT,
    BTNET_EVAL_SHA256,
    G2_METADATA_MANIFEST_SHA256,
    G2_METADATA_RUN,
    G2_STAGE2_FINAL_SHA256,
    OFFICIAL_BENCHMARK_FT_MAX_CEIL,
    OFFICIAL_COUNTS,
    evaluate_official_a0_gate,
    require_g3_production_authorization,
)

__all__ = [
    "BTNET_COMMIT",
    "BTNET_EVAL_SHA256",
    "G2_METADATA_MANIFEST_SHA256",
    "G2_METADATA_RUN",
    "G2_STAGE2_FINAL_SHA256",
    "OFFICIAL_BENCHMARK_FT_MAX_CEIL",
    "OFFICIAL_COUNTS",
    "evaluate_official_a0_gate",
    "require_g3_production_authorization",
]
