"""Read-only experiment plan, lineage constraints and storage arithmetic. No codec fit."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from .common import CONFIG_SHA, config, require
from .decisions import fp_budget


def storage(dimension: int, m: int | None, size: int = 3000) -> dict:
    require(
        dimension in (512, 1024) and m in (None, 32, 64, 128) and type(size) is int and size > 0,
        "Unplanned cost condition",
    )
    raw = 4 * dimension * size
    codes = size * m if m else raw
    book = 4 * 256 * dimension if m else 0
    return dict(
        dimension=dimension,
        M=m,
        subspace=dimension // m if m else None,
        gallery=size,
        payload_bytes=codes,
        centroid_bytes=book,
        total_bytes=codes + book,
        nominal_ratio=raw / codes,
        including_book_ratio=raw / (codes + book),
    )


@dataclass(frozen=True)
class ScoreSpace:
    """A future fitted artifact is keyed by the actual representation and score domain."""

    model: str
    weights_uid: str
    aggregation: str
    profile: str
    codec_uid: str | None
    metric: str

    def __post_init__(self):
        require(self.model in ("FT", "Parent") and self.weights_uid, "Unbound model")
        require(self.aggregation == "A1b", "Only A1b is eligible for primary calibration")
        if self.profile == "Origin":
            require(self.metric == "cosine" and self.codec_uid is None, "Origin metric")
        else:
            require(
                self.profile in {"PQ32", "PQ64", "PQ128"}
                and self.codec_uid
                and self.metric == "negative_squared_L2_ADC",
                "PQ lineage or metric",
            )


@dataclass(frozen=True)
class RuleKey:
    space: ScoreSpace
    method: str
    target_pct: int
    P_or_null: str | None
    gallery_uid: str
    fit_uid: str
    safety_uid: str

    def __post_init__(self):
        require(
            self.target_pct in (20, 10, 5, 1)
            and self.method in {"Constant", "Continuous_FIQA", "Global-safe", "Resolution", "Norm"},
            "Rule contract",
        )
        require(
            all((self.gallery_uid, self.fit_uid, self.safety_uid))
            and len({self.gallery_uid, self.fit_uid, self.safety_uid}) == 3,
            "Role UID reuse",
        )
        if self.space.profile == "Origin":
            require(self.P_or_null is None, "Origin must not depend on a PQ fit")
        else:
            require(
                self.P_or_null
                and self.P_or_null not in (self.gallery_uid, self.fit_uid, self.safety_uid),
                "Invalid P UID",
            )
        if self.method in ("Resolution", "Norm", "Global-safe"):
            require(
                self.target_pct == 1
                and self.space.model == "FT"
                and self.space.profile in ("Origin", "PQ64"),
                "Unplanned control",
            )

    def require_exact(self, observed: RuleKey) -> None:
        require(self == observed, "Threshold lineage mismatch")


def plan(cfg=None) -> dict:
    cfg = config() if cfg is None else cfg
    c = cfg["comparison"]
    primary = list(product(c["models"], c["profiles"], c["core"], c["targets_pct"]))
    minimal = [v for v in primary if v[0] == "FT" and v[1] in ("Origin", "PQ64")]
    controls = list(product(["FT"], c["control_scope"]["profiles"], c["controls"], [1]))
    counts = cfg["S"]["counts_ids_images"]
    budgets = {
        role: {str(p): fp_budget(counts[role][1], p) for p in c["targets_pct"]}
        for role in ("fit", "safety", "U")
    }
    require((len(primary), len(minimal), len(controls)) == (64, 16, 6), "Design matrix changed")
    return {
        "configuration": CONFIG_SHA,
        "operation": "plan_only",
        "scope": cfg["scope"],
        "allowed_now": cfg["allowed_now"],
        "locked": cfg["locked"],
        "smoke": cfg["smoke"]["state"],
        "G3_authorized": False,
        "primary": c["primary"],
        "rules_per_protocol": {
            "core": len(primary),
            "minimal_core": len(minimal),
            "FT_supplement": len(controls),
            "minimal_total": len(minimal) + len(controls),
        },
        "budgets": budgets,
        "nominal_source_ids_images": counts,
        "storage_arithmetic_only": [storage(d, m) for d, m in product([512, 1024], [None, 32, 64, 128])],
        "fr_unseen_verified": False,
        "formal_fpir_guarantee": False,
        "use_legacy_features": False,
        "keep_raw_results": cfg["retention"]["keep_raw_results"],
    }


def planned_conditions(cfg: dict):
    c = cfg["comparison"]
    for model, profile, method, target in product(
        c["models"], c["profiles"], c["core"], c["targets_pct"]
    ):
        stage = "minimal" if model == "FT" and profile in ("Origin", "PQ64") else "extension"
        yield stage, model, profile, method, target, "planned_only"
    for profile, method in product(c["control_scope"]["profiles"], c["controls"]):
        yield "control", "FT", profile, method, 1, "planned_only"
