"""Derive S from exact-byte conflicts. No scores, pixels or pretrained state."""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .common import (
    DEVELOPMENT,
    OFFICIAL,
    QUARANTINE,
    hex_hash,
    order_key,
    require,
)
from .ledger import ImageRef


@dataclass
class Split:
    buckets: dict[str, list[ImageRef]]
    repeats: dict[str, list[ImageRef]]
    quarantined: dict[str, list[str]]
    candidates: list[dict]


def repeated(rows) -> dict[str, list[ImageRef]]:
    first, duplicates = {}, {}
    for row in rows:
        if row.digest in first:
            duplicates.setdefault(row.digest, [first[row.digest]]).append(row)
        else:
            first[row.digest] = row
    return duplicates


def signature(group) -> str:
    return "+".join(sorted({ref.origin for ref in group}))


def collisions(rows, policy: dict) -> tuple[dict, dict]:
    duplicates = repeated(rows)
    stats = Counter(signature(group) for group in duplicates.values())
    require(stats == policy["expected_duplicate_groups"], "Unexpected byte-conflict groups")
    by_id = defaultdict(set)
    for group in duplicates.values():
        for row in group:
            if row.origin in DEVELOPMENT:
                require(row.subject and row.origin in {"P", "Gd", "Kd"}, "fit/safety contamination")
                by_id[row.subject].add(signature(group))
    require(len(by_id) == 4, "Unexpected number of affected train IDs")
    return duplicates, {sid: sorted(why) for sid, why in by_id.items()}


def replacement(rows: list[ImageRef], moves: list) -> tuple[dict[str, str], list[dict]]:
    """Take whole uncontaminated P IDs. Within each, the first half goes to Gd."""
    by_id = defaultdict(list)
    for ref in rows:
        require(ref.origin == "P" and ref.subject, "Promotion source must be a named P identity")
        by_id[ref.subject].append(ref)
    allocation, log = {}, []
    for size, eligible_count, n_gallery in moves:
        eligible = [sid for sid, group in by_id.items() if len(group) == size]
        require(len(eligible) == eligible_count and 0 < n_gallery < size, "Replacement pool changed")
        eligible.sort(key=lambda sid: (order_key("Gd", sid), sid))
        chosen = eligible[0]
        for sid in eligible:
            log.append(
                dict(
                    size=size,
                    source_id=sid,
                    digest=order_key("Gd", sid),
                    promoted=sid == chosen,
                    gallery=n_gallery if sid == chosen else 0,
                )
            )
        chosen_rows = sorted(by_id[chosen], key=lambda x: (order_key("Gd", chosen, x.path), x.path))
        for i, row in enumerate(chosen_rows):
            require(row.uid not in allocation, "Repeated promotion")
            allocation[row.uid] = "Gd" if i < n_gallery else "Kd"
    return allocation, log


def prior_groups(rows) -> dict:
    source = defaultdict(list)
    for row in rows:
        source[row.origin].append(row)
    return dict(source)


def derive(rows: dict[str, ImageRef], policy: dict) -> Split:
    dups, quarantine = collisions(rows.values(), policy)
    # The test provides no selection signal beyond its predeclared duplicate blocklist.
    remaining = [r for r in rows.values() if r.origin == "P" and r.subject not in quarantine]
    moves, log = replacement(remaining, policy["promotions"])
    buckets = {role: [] for role in (*DEVELOPMENT, QUARANTINE, *OFFICIAL)}
    for ref in rows.values():
        role = ref.origin
        if role in DEVELOPMENT:
            role = QUARANTINE if ref.subject in quarantine else moves.get(ref.uid, role)
        buckets[role].append(ref)
    for role in OFFICIAL:
        buckets[role].sort(key=lambda ref: ref.position)
    # New split CSV rows retain original ledger order within each derived training role.
    # Membership of the two promoted IDs is selected by the pre-sealed image order.
    counts = Counter(r.subject for r in buckets[QUARANTINE])
    require(sorted(counts.values()) == policy["quarantine_sizes"], "Quarantine count changed")
    return Split(buckets, dups, quarantine, log)


def pairwise(groups: dict, *, original: bool, policy: dict) -> dict:
    ids, hashes, keys, paths, internal, counts = {}, {}, {}, {}, {}, {}
    expected = policy["source_counts_ids_images" if original else "counts_ids_images"]
    require(groups.keys() == expected.keys(), "Missing or extra role")
    for role, rows in groups.items():
        ids[role] = {r.subject for r in rows if r.subject}
        hashes[role] = {r.digest for r in rows}
        keys[role] = {r.uid for r in rows}
        paths[role] = {r.path for r in rows}
        counts[role] = [len(ids[role]), len(rows)]
        require(
            counts[role] == expected[role] and len(rows) == len(keys[role]) == len(paths[role]),
            f"Wrong cardinality or duplicate path/UID in {role}",
        )
        internal[role] = dict(
            distinct_hashes=len(hashes[role]),
            repeated_hashes=len(repeated(rows)),
            excess_rows=len(rows) - len(hashes[role]),
        )
        if role in DEVELOPMENT and not original:
            require(len(hashes[role]) == len(rows), "Within-role byte overlap after quarantine")
    require(
        sum(not ref.subject for ref in groups["U"]) == policy["U_anonymous_images"],
        "Unknown anonymous count",
    )
    checks = {}
    for x, y in combinations(sorted(groups), 2):
        match = f"{x}+{y}"
        result = {
            "named_source_ids": len(ids[x] & ids[y]),
            "byte_groups": len(hashes[x] & hashes[y]),
            "image_keys": len(keys[x] & keys[y]),
            "paths": len(paths[x] & paths[y]),
        }
        shared = 3000 if match in policy["permitted_identity_intersections"] else 0
        require(
            result["named_source_ids"] == shared and result["image_keys"] == result["paths"] == 0,
            "Role intersection: " + match,
        )
        if not original and (x in DEVELOPMENT or y in DEVELOPMENT):
            require(result["byte_groups"] == 0, "Active split still contains conflicts: " + match)
        checks[match] = result
    dev_ids = set().union(*(ids[k] for k in DEVELOPMENT))
    require(len(dev_ids) == (5319 if original else 5315), "Development identity union")
    return dict(
        counts=counts,
        internal=internal,
        pairs=checks,
        dev_ids=len(dev_ids),
        dev_images=sum(len(groups[r]) for r in DEVELOPMENT),
        official_rows=sum(len(groups[r]) for r in OFFICIAL),
        anonymous_U_excluded_from_ID_intersections=policy["U_anonymous_images"],
    )


def _distribution(rows) -> dict:
    branches, cams, ids = Counter(), Counter(), Counter()
    max_side = []
    for r in rows:
        branches[str(r.route)] += 1
        match = re.search(r"_(cam[0-9]+)_", r.path)
        cams[match[1] if match else "unavailable"] += 1
        if r.subject:
            ids[r.subject] += 1
        max_side.append(max(r.width, r.height))
    n = sum(ids.values())
    return dict(
        branches=dict(branches),
        containers=dict(Counter(r.container for r in rows)),
        camera_tokens_only=dict(cams),
        long_side_min_median_max=[min(max_side), statistics.median(max_side), max(max_side)],
        named_n=n,
        named_images_per_id_median=statistics.median(ids.values()),
        named_images_per_id_max=max(ids.values()),
        named_occupancy_ratio_n2_over_sum_sq=n * n / sum(i * i for i in ids.values()),
        larger_than_1pct_budget_ids=sum(count > len(rows) // 100 for count in ids.values()),
    )


def audit(rows: dict[str, ImageRef], split: Split, policy: dict) -> dict:
    prior = prior_groups(rows.values())
    before = pairwise(prior, original=True, policy=policy)
    after = pairwise(split.buckets, original=False, policy=policy)
    for role in policy["unchanged"]:
        require(
            {r.uid for r in prior[role]} == {r.uid for r in split.buckets[role]},
            "Unchanged role was altered",
        )
    dups = split.repeats
    masked = {r: sum(x.digest in dups for x in split.buckets[r]) for r in OFFICIAL}
    require(masked == {"G": 0, "K": 128, "U": 218}, "Unexpected sensitivity mask")
    groups = defaultdict(list)
    for items in dups.values():
        groups[signature(items)].extend(items)
    changes = Counter(
        f"{x.origin}->{name}" for name, refs in split.buckets.items() for x in refs if x.origin != name
    )
    frozen = {
        role: hex_hash("\n".join(sorted(x.uid for x in split.buckets[role])).encode())
        for role in policy["unchanged"]
    }
    return dict(
        before=before,
        after=after,
        mask_counts=masked,
        unchanged_keyset_sha256=frozen,
        affected_groups=len(dups),
        affected_rows=sum(map(len, dups.values())),
        unique_hashes=len({x.digest for x in rows.values()}),
        moves=dict(changes),
        conflicts={
            k: dict(
                rows=len(v),
                roles=dict(Counter(x.origin for x in v)),
                named_per_role={
                    role: len({x.subject for x in v if x.origin == role and x.subject})
                    for role in {x.origin for x in v}
                },
            )
            for k, v in groups.items()
        },
        before_distribution={k: _distribution(v) for k, v in prior.items()},
        after_distribution={k: _distribution(v) for k, v in split.buckets.items()},
        replacements=[
            dict(n=size, candidates=n, selected=1, Gd=g, Kd=size - g)
            for size, n, g in policy["promotions"]
        ],
        pretraining_overlap="unknown",
        formal_fpir_guarantee=False,
        quarantine_excludes_whole_development_ID=True,
        official_rows_removed=0,
        previous_FT_exposure_undone=False,
    )
