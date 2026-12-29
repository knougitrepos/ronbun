"""Separate train-only role ledgers from test-order metadata and quarantine."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .common import (
    BRANCHES,
    DEVELOPMENT,
    OFFICIAL,
    QUARANTINE,
    check_sha,
    dump_json,
    order_key,
    require,
)
from .ledger import ImageRef
from .partition import Split, signature

FIELDS = (
    "role",
    "source_role",
    "uid",
    "relative_path",
    "source_id",
    "sha256",
    "source_position",
    "gallery_index",
    "width",
    "height",
    "container",
    "branch",
    "repeated_in_full_source",
)
ALLOWED = {
    "codec": "P",
    "gallery": "Gd",
    "diagnostic_only": "Kd",
    "coefficient": "fit",
    "one_sided_offset": "safety",
}


def location(role: str) -> str:
    require(role in (*DEVELOPMENT, QUARANTINE, *OFFICIAL), "Invalid role")
    if role in DEVELOPMENT:
        return f"development/{role}.csv"
    if role == QUARANTINE:
        return "restricted/quarantine.csv"
    return f"official/{role}.csv"


def csv_file(path: Path, fields, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def _record(role: str, ref: ImageRef, repeated: bool) -> tuple:
    return (
        role,
        ref.origin,
        ref.uid,
        ref.path,
        ref.subject,
        ref.digest,
        ref.position,
        ref.gallery_index,
        ref.width,
        ref.height,
        ref.container,
        ref.route,
        int(repeated),
    )


def export(root: Path, split: Split) -> None:
    for role, rows in split.buckets.items():
        csv_file(
            root / location(role), FIELDS, (_record(role, x, x.digest in split.repeats) for x in rows)
        )
    log = root / "restricted"
    dump_json(
        log / "movements.json",
        {
            "quarantined_whole_ids": split.quarantined,
            "candidate_order": split.candidates,
            "target_reason": "replace 400 images in Gd and Kd after excluding contaminated identities",
        },
    )
    csv_file(
        log / "repeated.csv",
        ("sha256", "intersection", "uid", "source_id", "source_role"),
        (
            (d, signature(group), r.uid, r.subject, r.origin)
            for d, group in sorted(split.repeats.items())
            for r in group
        ),
    )


def development_manifest(root: Path, intent: str, digests: dict[str, dict]) -> Path:
    """Require an exact allowlisted role, established pin, and development-only location."""
    require(intent in ALLOWED, "Test, quarantine and unknown operations are not development inputs")
    key = location(ALLOWED[intent])
    path = root / key
    require(path.resolve() == root.resolve() / key, "Development path redirected")
    check_sha(path, digests[key]["sha256"])
    return path


def smoke_plan(split: Split, cfg: dict) -> dict:
    """Seal only metadata commitments. No image access, even for the proposed eight rows."""
    policy = cfg["smoke"]
    require(
        policy["state"] == "HOLD"
        and policy["seed"] == cfg["seed"]
        and policy["model"] == "FT"
        and policy["passes"] == 1,
        "G2 has no permission to execute a real-data smoke job",
    )
    choices = defaultdict(list)
    for row in split.buckets["P"]:
        require(
            row.origin == "P"
            and row.digest not in split.repeats
            and row.subject not in split.quarantined,
            "Smoke metadata contamination",
        )
        choices[row.route].append((order_key("smoke", row.path), row.path, row.digest))
    per_branch = policy["per_branch"]
    selected = {str(r): sorted(choices[r])[:per_branch] for r in BRANCHES}
    enough = all(len(rows) == per_branch for rows in selected.values())
    require(
        len({item[2] for rows in selected.values() for item in rows})
        == sum(len(rows) for rows in selected.values())
        <= policy["max_images"],
        "Sample reuse",
    )
    return dict(
        state="HOLD",
        eligible_per_branch={str(k): len(v) for k, v in choices.items()},
        requested=policy["max_images"],
        enough_for_prespecified_plan=enough,
        source="P",
        sample_keys={r: [item[0] for item in values] for r, values in selected.items()},
        images_inferred=0,
        images_decoded=0,
        checkpoint_loads=0,
        device_probe=False,
        measured_throughput=None,
        measured_peak_bytes=None,
        reasons=["real_face_clearance_not_confirmed", "no_verified_isolated_gpu_path"],
    )
