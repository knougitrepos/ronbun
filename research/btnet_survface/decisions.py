"""Pure low-cardinality reference checks. No fitting, serialization or official-data path."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter

from .common import require


def fp_budget(n: int, pct: int) -> int:
    require(
        type(n) is int and n > 0 and type(pct) is int and pct in (1, 5, 10, 20, 30),
        "Unknown denominator or operating point",
    )
    return (n * pct) // 100


def a0_gate(operating_points: dict, cfg: dict, *, integrity_passed: bool) -> dict:
    """Decide from exact TP/FP counts. No use of a favorable adjacent cell."""
    spec = cfg["author_eval"]
    refs = spec["paper_tpir_pct"] | spec["readme_only_tpir_pct"]
    if not integrity_passed or set(operating_points) != {1, 5, 10, 20, 30}:
        return {"state": "STOP_INTEGRITY"}
    diagnostic = {}
    state = "DISPLAY_MATCH"
    for pct, measured in operating_points.items():
        tp, fp, nk, nu = (measured[k] for k in ("tp", "fp", "n_k", "n_u"))
        if (
            not all(type(x) is int for x in (tp, fp, nk, nu))
            or (nk, nu) != (60423, 121736)
            or not (0 <= tp <= nk and 0 <= fp <= nu)
        ):
            return {"state": "STOP_INTEGRITY"}
        need = abs(Fraction(100 * fp, nu) - pct) > Fraction("0.05")
        item = {"recheck_fpir": need, "origin": "new"}
        if str(pct) in refs:
            observed = Fraction(100 * tp, nk)
            expected = Fraction(str(refs[str(pct)]))
            diff = abs(observed - expected)
            same = round(observed, 1) == expected
            item.update(
                origin="README" if pct == 1 else "paper",
                displayed_match=same,
                abs_diff_pp=float(diff),
                full_reaudit=diff > Fraction("0.30"),
            )
            if diff > Fraction("0.10"):
                state = "STOP_MISMATCH"
            elif not same and not state.startswith("STOP"):
                state = "HOLD_NEAR"
        diagnostic[pct] = item
    if state == "DISPLAY_MATCH" and any(x["recheck_fpir"] for x in diagnostic.values()):
        state = "HOLD_GRID_RECHECK"
    return {"state": state, "points": diagnostic}


def _finite(values) -> tuple[float, ...]:
    # Widen before subtraction. Never round before grouping equal values.
    frozen = tuple(float(v) for v in values)
    require(frozen and all(isfinite(v) for v in frozen), "Empty or non-finite score")
    return frozen


@dataclass(frozen=True)
class Panel:
    """Synthetic aligned per-query scores. K uses *genuine* scores even if rank>20."""

    k_keys: tuple[str, ...]
    u_keys: tuple[str, ...]
    rank: tuple[int, ...]
    genuine: tuple[float, ...]
    maxima: tuple[float, ...]

    def __post_init__(self):
        require(
            len(self.rank) == len(self.k_keys) == len(set(self.k_keys)) == len(self.genuine)
            and len(self.u_keys) == len(set(self.u_keys)) == len(self.maxima)
            and not set(self.k_keys).intersection(self.u_keys),
            "Query keys or coverage",
        )
        require(all(type(r) is int and 1 <= r <= 3000 for r in self.rank), "Missing exact rank")
        _finite(self.genuine)
        _finite(self.maxima)


@dataclass(frozen=True)
class FrozenValues:
    """Output of a previously frozen function, not a diagnostic translation."""

    k: tuple[float, ...]
    u: tuple[float, ...]


@dataclass(frozen=True)
class Counts:
    protocol: str
    accepted_k: tuple[bool, ...]
    accepted_u: tuple[bool, ...]
    rank_fail: int
    threshold_fail: int
    target_met: bool

    @property
    def tp(self):
        return sum(self.accepted_k)

    @property
    def fp(self):
        return sum(self.accepted_u)


def _residual(panel: Panel, rule: FrozenValues):
    require(isinstance(rule, FrozenValues), "A matched-FP cutoff is not a frozen function")
    return (
        _finite(a - b for a, b in zip(_finite(panel.genuine), _finite(rule.k), strict=True)),
        _finite(a - b for a, b in zip(_finite(panel.maxima), _finite(rule.u), strict=True)),
    )


def _judge(panel, known, unknown, k_cuts, u_cuts, pct, protocol):
    tp = tuple(r <= 20 and g >= cut for r, g, cut in zip(panel.rank, known, k_cuts, strict=True))
    fp = tuple(v >= cut for v, cut in zip(unknown, u_cuts, strict=True))
    rank_fail = sum(r > 20 for r in panel.rank)
    threshold_fail = sum(r <= 20 and g < cut for r, g, cut in zip(panel.rank, known, k_cuts, strict=True))
    require(sum(tp) + rank_fail + threshold_fail == len(panel.k_keys), "Genuine failure accounting")
    return Counts(protocol, tp, fp, rank_fail, threshold_fail, sum(fp) <= fp_budget(len(fp), pct))


def fixed_B(panel: Panel, rule: FrozenValues, pct: int) -> Counts:
    """The B API accepts no test-derived shift. It always compares against the fixed rule."""
    require(pct != 30, "30% is A0-only")
    require(isinstance(rule, FrozenValues), "Only pre-frozen B inputs")
    return _judge(
        panel,
        _finite(panel.genuine),
        _finite(panel.maxima),
        _finite(rule.k),
        _finite(rule.u),
        pct,
        "B_frozen",
    )


def attainable(values) -> set[int]:
    ordered = sorted(_finite(values), reverse=True)
    return {0, len(ordered)} | {j for j in range(1, len(ordered)) if ordered[j - 1] != ordered[j]}


def boundary(values, count: int) -> tuple[float, int]:
    """Smallest binary64 threshold above the first rejected value, including count zero."""
    ordered = sorted(_finite(values), reverse=True)
    require(
        type(count) is int
        and 0 <= count < len(ordered)
        and (count == 0 or ordered[count - 1] > ordered[count]),
        "Cannot split a tie",
    )
    rejected = ordered[count]
    shift = nextafter(rejected, inf)
    require(isfinite(shift) and sum(x >= shift for x in ordered) == count, "FP replay failed")
    return shift, ordered.count(rejected)


def matched_A(conditions: dict[str, tuple[Panel, FrozenValues]], pct: int) -> dict:
    """One diagnostic block only. The caller fixes its membership before observing U."""
    require(conditions and pct != 30, "Missing diagnostic block or A0-only target")
    first = next(iter(conditions.values()))[0]
    if set(conditions) == {"O0", "O1", "P0", "P1"}:
        for family in ("O", "P"):
            require(
                conditions[family + "0"][0] == conditions[family + "1"][0],
                "Changing a threshold cannot change the ranking or scores",
            )
    budget = fp_budget(len(first.u_keys), pct)
    shared = None
    residuals = {}
    for name, (panel, rule) in conditions.items():
        require(panel.k_keys == first.k_keys and panel.u_keys == first.u_keys, "Cohort/order mismatch")
        known, unknown = _residual(panel, rule)
        residuals[name] = (known, unknown)
        options = attainable(unknown)
        shared = options if shared is None else shared.intersection(options)
    b = max(count for count in shared if count <= budget)
    by_name = {}
    for name, (k, u) in residuals.items():
        shift, ties = boundary(u, b)
        counts = _judge(conditions[name][0], k, u, (shift,) * len(k), (shift,) * len(u), pct, "A_posthoc")
        require(counts.fp == b, "Paired FP accounting")
        by_name[name] = (counts, shift, ties)
    return dict(
        requested_fp=budget,
        matched_fp=b,
        tie_adjusted=budget != b,
        fp_gap=budget - b,
        hold_primary=b == 0 or 20 * (budget - b) >= budget,
        conditions=by_name,
    )


def recovery(origin: Panel, compressed: Panel, block: dict) -> dict:
    """Four-way transition accounting for an already matched exact-budget block."""
    require(
        origin.k_keys == compressed.k_keys and origin.u_keys == compressed.u_keys, "Unpaired rank masks"
    )
    require(set(block["conditions"]) == {"O0", "O1", "P0", "P1"}, "Expected a four-way core block")
    o0, o1, p0, p1 = (block["conditions"][k][0] for k in ("O0", "O1", "P0", "P1"))
    require(
        all(v.protocol == "A_posthoc" and v.fp == block["matched_fp"] for v in (o0, o1, p0, p1)),
        "Unmatched conditions",
    )
    loss, rank_loss, recovered, new, regressed = 0, 0, 0, 0, 0
    for a, b, c, d, ro, rp in zip(
        o0.accepted_k,
        o1.accepted_k,
        p0.accepted_k,
        p1.accepted_k,
        origin.rank,
        compressed.rank,
        strict=True,
    ):
        require(not ((a or b) and ro > 20 or (c or d) and rp > 20), "Threshold changed rank membership")
        loss += a and not c
        rank_loss += a and not c and rp > 20
        recovered += a and not c and d
        new += not a and not c and d
        regressed += c and not d
    dp, do = p1.tp - p0.tp, o1.tp - o0.tp
    require(
        dp == recovered + new - regressed and dp - do == (o0.tp - p0.tp) - (o1.tp - p1.tp),
        "Inconsistent transition totals",
    )
    return dict(
        loss=loss,
        rank_loss=rank_loss,
        threshold_loss=loss - rank_loss,
        recovery_count=recovered,
        recovery_rate=recovered / loss if loss else None,
        recoverable_rate=recovered / (loss - rank_loss) if loss > rank_loss else None,
        new_success=new,
        regressed=regressed,
        delta_p_count=dp,
        delta_o_count=do,
        interaction_pp=100 * (dp - do) / len(origin.k_keys),
    )
