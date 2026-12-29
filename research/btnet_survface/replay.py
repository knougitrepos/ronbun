"""Second derivation from original entries, independent of the split constructor.

Uses global multiplicities, not the constructor's conflict-to-role groups.
Cross-checks saved CSVs row by row and reconstructs allocation without reading
the private movement log.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .common import DEVELOPMENT, OFFICIAL, QUARANTINE, require
from .files import FIELDS, location
from .ledger import ImageRef


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def expected_roles(rows: dict[str, ImageRef]) -> tuple[dict[str, str], Counter]:
    multiplicity = Counter(x.digest for x in rows.values())
    quarantine = {
        x.subject
        for x in rows.values()
        if x.path.startswith("training_set/") and multiplicity[x.digest] > 1
    }
    sizes = Counter(
        x.subject for x in rows.values() if x.subject in quarantine and x.path.startswith("training_set/")
    )
    require(sorted(sizes.values()) == [3, 182, 204, 218], "Independent exclusion set changed")
    pool = defaultdict(list)
    roles = {}
    for row in rows.values():
        if row.path.startswith("training_set/") and row.subject in quarantine:
            roles[row.path] = QUARANTINE
        else:
            roles[row.path] = row.origin
            if row.origin == "P":
                pool[row.subject].append(row.path)
    for n, expected_n in ((184, 2), (216, 1)):
        ids = [sid for sid, items in pool.items() if len(items) == n]
        require(len(ids) == expected_n, "Independent promotion counts")
        winner = min(ids, key=lambda x: (_hash("8972,Gd," + x), x))
        ranked = sorted(pool[winner], key=lambda rel: (_hash("8972,Gd," + winner + "," + rel), rel))
        roles.update({rel: "Gd" for rel in ranked[: n // 2]})
        roles.update({rel: "Kd" for rel in ranked[n // 2 :]})
    return roles, multiplicity


def _read(path):
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(tuple(next(reader)) == FIELDS, "Role CSV header")
        yield from reader


def verify_roles(
    rows: dict[str, ImageRef],
    summary: dict,
    *,
    directory: Path | None = None,
    in_memory: dict | None = None,
) -> dict:
    require((directory is None) != (in_memory is None), "One verification source required")
    targets, repeated = expected_roles(rows)
    total = 0
    names = {}
    dev_seen = set()
    for role in (*DEVELOPMENT, QUARANTINE, *OFFICIAL):
        if directory is None:
            values = ((x, None) for x in in_memory[role])
        else:
            values = ((rows[v[3]], v) for v in _read(directory / location(role)))
        n, last = 0, -1
        ids = set()
        for ref, record in values:
            require(targets.pop(ref.path, None) == role, "Wrong, unexpected or repeated derived member")
            if record is not None:
                expected = (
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
                    int(repeated[ref.digest] > 1),
                )
                require(record == [str(v) for v in expected], "Derived metadata changed")
            require(
                ref.position > last and (role not in OFFICIAL or ref.position == n),
                "Derived role or evaluation order changed",
            )
            last = ref.position
            n += 1
            if ref.subject:
                ids.add(ref.subject)
            if role in DEVELOPMENT:
                require(
                    repeated[ref.digest] == 1 and ref.digest not in dev_seen,
                    "Development item sharing bytes",
                )
                dev_seen.add(ref.digest)
        require([len(ids), n] == summary["after"]["counts"][role], "Independent ID and image totals")
        names[role] = ids
        total += n
    require(not targets and total == 463341 and len(dev_seen) == 220281, "Partition does not cover input")
    require(names["Gd"] == names["Kd"] and names["G"] == names["K"], "Gallery mating")
    units = [names[k] for k in ("P", "Gd", "fit", "safety", "quarantine", "G", "U")]
    require(sum(map(len, units)) == len(set().union(*units)), "Source identities cross roles")
    return {
        "source": "CSV readback" if directory else "in-memory independent derivation",
        "rows": total,
        "unassigned": 0,
        "active_unique_sha256": len(dev_seen),
        "identity_unions": len(set().union(*units)),
        "mismatches": 0,
    }
