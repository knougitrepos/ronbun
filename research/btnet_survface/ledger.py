"""Read only pinned source ledgers, filenames and identification labels."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .common import (
    FOLDERS,
    OFFICIAL,
    SEED,
    SOURCE_ROLE,
    TEST_ROOT,
    check_sha,
    contained,
    hex_hash,
    read_json,
    require,
    branch,
)
from .evidence import SUPPORT

IMAGE = re.compile(r"(?:(\d+)_(?:cam\d+_)?|distractors_)\d+\.jpg")
DIGEST = re.compile("[0-9a-f]{64}")
EVALUATION = "Face_Identification_Evaluation"


@dataclass(slots=True)
class ImageRef:
    path: str
    uid: str
    subject: str  # source ID, blank for anonymous U. Never the split-prefixed ID.
    origin: str
    digest: str
    position: int
    gallery_index: int = -1
    width: int = 0
    height: int = 0
    container: str = ""

    @property
    def route(self) -> int:
        return branch(self.width, self.height)


def _assets(cfg: dict, d: Path, full: Path, legacy: Path) -> tuple[dict, dict, dict]:
    pins = cfg["sha256"]
    check_sha(d / "bundle.json", pins["shared_bundle"])
    bundle = read_json(d / "bundle.json")
    require(
        (d / "COMPLETED").is_file()
        and bundle["status"] == "completed"
        and bundle["counts"]["missing"] == 0,
        "Shared source was not completed",
    )
    for name, value in bundle["files"].items():
        check_sha(contained(d, name), value)
    protocols = {}
    for name, root in (("shared", d), ("full", full)):
        check_sha(root / "protocol.json", pins[name + "_protocol"])
        meta = read_json(root / "protocol.json")
        check_sha(root / "roles.csv", pins[name + "_roles"])
        require(
            meta["roles_sha256"] == pins[name + "_roles"] and meta["split_seed"] == SEED,
            "Unexpected roles or seed",
        )
        check_sha(root / "train_list.txt", meta["train_sha256"])
        ids = meta["training_identity_ids"]
        require(
            hex_hash("\n".join(ids).encode()) == meta["training_identity_sha256"]
            and len(ids) == len(set(ids)) == meta["num_classes"],
            "Class list fingerprint",
        )
        protocols[name] = meta
    require(
        not protocols["full"]["calibration_unseen_in_fr"]
        and protocols["full"]["policy"] == "paper_full_fr_training_v1",
        "Exposure declaration",
    )
    check_sha(legacy / "manifest.json", pins["legacy_manifest"])
    manifest = read_json(legacy / "manifest.json")
    require(
        (legacy / "COMPLETED").read_text().strip() == pins["legacy_manifest"]
        and manifest["schema"] == "survface-b3-inputs-v1"
        and manifest["status"] == "completed"
        and manifest["fiqa"]["checkpoint_sha256"] == pins["fiqa"],
        "Legacy metadata chain",
    )
    for name, key in (("population.csv", "shared_roles"), ("image_hashes.jsonl", "image_hashes")):
        require(manifest["files"][name] == pins[key], "Legacy source pins")
        check_sha(legacy / name, pins[key])
    # Do not access quality.npy or any previous test results.
    return protocols["shared"], protocols["full"], bundle["files"]


def check_key(path: str, sid: str, role: str) -> None:
    file = path.rsplit("/", 1)[-1]
    match = IMAGE.fullmatch(file)
    require(match is not None and (match[1] or "") == sid, "Filename vs source ID")
    require((sid and str(int(sid)) == sid) or (not sid and role == "U"), "Noncanonical ID")
    folder = f"{TEST_ROOT}/{FOLDERS[role]}" if role in OFFICIAL else f"training_set/{sid}"
    require(path == folder + "/" + file, "Unexpected source location")


def _paired_ledgers(shared: Path, full: Path, legacy: Path) -> dict[str, ImageRef]:
    data, uids = {}, set()
    with (
        (shared / "roles.csv").open(encoding="utf-8-sig", newline="") as s,
        (full / "roles.csv").open(encoding="utf-8-sig", newline="") as f,
        (legacy / "image_hashes.jsonl").open(encoding="utf-8-sig") as h,
    ):
        sr, fr = csv.reader(s), csv.reader(f)
        require(
            next(sr)
            == next(fr)
            == [
                "image_id",
                "identity_id",
                "source_identity_id",
                "image_path",
                "role",
                "fr_train",
                "group",
                "distance",
            ],
            "Legacy schema",
        )
        for i, (row, official, line) in enumerate(zip(sr, fr, h, strict=True)):
            uid, ident, sid, path, source_role, old, _, _ = row
            role = SOURCE_ROLE[source_role]
            test = role in OFFICIAL
            require(
                row[:5] == official[:5]
                and row[6:] == official[6:]
                and old == str(int(role in {"P", "Gd", "Kd"}))
                and official[5] == str(int(not test)),
                "Full vs shared ledger mismatch",
            )
            check_key(path, sid, role)
            expected = ("survface:test:" if test else "survface:train:") + sid if sid else ""
            require(
                ident == expected and uid and path not in data and uid not in uids,
                "Ambiguous identity, UID or file",
            )
            ref = json.loads(line)
            require(uid == ref["image_id"] and DIGEST.fullmatch(ref["sha256"]), "Image hash ledger join")
            uids.add(uid)
            data[path] = ImageRef(path, uid, sid, role, ref["sha256"], i)
    return data


def _training(path: Path, meta: dict, rows: dict, expected: set[str], n: int, ids: int) -> None:
    ordered = meta["training_identity_ids"]
    require((meta["images"], meta["num_classes"]) == (n, ids) and len(expected) == n, "Training size")
    used = set()
    with (path / "train_list.txt").open(encoding="utf-8-sig") as file:
        for line in file:
            rel, label = line.strip().rsplit(" ", 1)
            index = int(label)
            require(
                rel in expected and 0 <= index < len(ordered) and ordered[index] == rows[rel].subject,
                "Training roster or class mapping",
            )
            expected.remove(rel)
            used.add(index)
    require(not expected and len(used) == ids, "Incomplete training list")


def _source_panels(shared: Path, rows: dict) -> dict[str, int]:
    source = shared / "sources"
    seen, indices = set(), Counter()
    raw_labels = {}
    for which in ("training", "evaluation"):
        with (source / f"source_{which}_manifest.csv").open(encoding="utf-8-sig", newline="") as csvfile:
            for item in csv.DictReader(csvfile):
                path = item["image_path"]
                ref = rows[path]
                role = ref.origin
                official = role in OFFICIAL
                bucket = role if official else "train"
                require(
                    official == (which == "evaluation")
                    and path not in seen
                    and item["source_identity_id"] == ref.subject
                    and int(item["protocol_index"]) == indices[bucket],
                    "Source panel join",
                )
                indices[bucket] += 1
                seen.add(path)
                if role in ("G", "K"):
                    raw_labels[path] = int(item["official_identity_id"])
                else:
                    require(not item["official_identity_id"], "Spurious official ID")
    require(len(seen) == len(rows), "Incomplete source manifest")
    return raw_labels


def class_index(ids: list[int]) -> dict[int, int]:
    """The author's running counter is equivalent to first-occurrence remapping only for runs."""
    result = {}
    previous = None
    for label in ids:
        require(type(label) is int and label > 0, "Missing MAT identity")
        if label != previous:
            require(label not in result, "Non-contiguous MAT identity")
            result[label] = len(result)
            previous = label
    return result


def _mat(path: Path, stem: str, expected: int) -> tuple[list[str], list[int]]:
    # Only already-pinned local MATLAB metadata, with no image reads.
    from scipy.io import loadmat

    name, idx = stem + "_set", stem + "_ids"
    mat = loadmat(path, variable_names=[name, idx], verify_compressed_data_integrity=True)
    require(
        mat[name].shape == mat[idx].shape == (expected, 1) and mat[idx].dtype.kind in "ui", "MAT layout"
    )
    names = [str(c.item()) for c in mat[name].flat]
    labels = [int(x) for x in mat[idx].flat]
    require(len(set(names)) == expected, "Repeated filename in MAT")
    return names, labels


def _test_order(base: Path, rows: dict, raw: dict, pins: dict) -> dict:
    mapping, persons, receipts = {}, {}, {}
    for role, n in (("G", 60294), ("K", 60423)):
        folder = FOLDERS[role]
        name = folder + "_img_ID_pairs.mat"
        test, evaluation = base / TEST_ROOT / name, base / EVALUATION / name
        check_sha(test, pins[role + "_mat"])
        check_sha(evaluation, pins["G_mat" if role == "G" else "K_evaluation_mat"])
        names, labels = _mat(test, folder, n)
        require((names, labels) == _mat(evaluation, folder, n), "MAT copies disagree in values")
        index = class_index(labels)
        require(len(index) == 3000, "Wrong number of template IDs")
        by_label = {}
        counts = Counter(labels)
        for pos, (file, label) in enumerate(zip(names, labels, strict=True)):
            path = f"{TEST_ROOT}/{folder}/{file}"
            ref = rows[path]
            require(
                ref.origin == role
                and raw[path] == label
                and by_label.setdefault(label, ref.subject) == ref.subject,
                "Official/source label mismatch",
            )
            ref.position, ref.gallery_index = pos, index[label]
        mapping[role], persons[role] = index, by_label
        receipts[role] = dict(
            ids=len(index),
            images=n,
            single_image_ids=sum(v == 1 for v in counts.values()),
            first_appearance_label_sha256=hex_hash("\n".join(map(str, index)).encode()),
            mat_filenames_sha256=hex_hash("\n".join(names).encode()),
            mat_copy_name_label_differences=0,
            label_min=min(index),
            label_max=max(index),
        )
    require(
        mapping["G"] == mapping["K"]
        and persons["G"] == persons["K"]
        and len(set(persons["G"].values())) == 3000
        and receipts["G"]["single_image_ids"] == 988,
        "MAT class mapping or singleton count",
    )
    names = os.listdir(base / TEST_ROOT / FOLDERS["U"])
    require(len(names) == len(set(names)) == 121736, "Unknown panel directory")
    legacy = [x.path.rsplit("/", 1)[1] for x in rows.values() if x.origin == "U"]
    for pos, file in enumerate(names):
        row = rows[f"{TEST_ROOT}/{FOLDERS['U']}/{file}"]
        require(row.origin == "U" and row.gallery_index == -1, "U label")
        row.position = pos
    receipts["U"] = dict(
        order="os.listdir",
        images=len(names),
        order_sha256=hex_hash("\n".join(names).encode()),
        positional_differences_from_legacy=sum(x != y for x, y in zip(names, legacy, strict=True)),
    )
    return receipts


def read_ledgers(cfg: dict) -> tuple[dict[str, ImageRef], dict]:
    roots, pins = cfg["roots"], cfg["sha256"]
    base, legacy = Path(roots["dataset"]), Path(roots["legacy"])
    shared, full = base / roots["shared"], base / roots["full"]
    check_sha(base / "readme.txt", pins["dataset_readme"])
    prior = SUPPORT / "survface_fr_20261222_v1/branch.json"
    check_sha(prior, pins["header_reference"])
    old, all_ids, files = _assets(cfg, shared, full, legacy)
    rows = _paired_ledgers(shared, full, legacy)
    require(len(rows) == 463341, "Total rows")
    groups = defaultdict(set)
    for row in rows.values():
        groups[row.origin].add(row.path)
    _training(shared, old, rows, groups["P"] | groups["Gd"] | groups["Kd"], 176205, 4255)
    train = {r.path for r in rows.values() if r.origin not in OFFICIAL}
    _training(full, all_ids, rows, train, 220888, 5319)
    raw = _source_panels(shared, rows)
    order = _test_order(base, rows, raw, pins)
    counts = {SOURCE_ROLE[k]: [v["identities"], v["images"]] for k, v in old["role_counts"].items()}
    require(
        old["role_counts"] == all_ids["role_counts"] and counts == cfg["S"]["source_counts_ids_images"],
        "Upstream role counts",
    )
    return rows, dict(
        official_order=order,
        shared_files=files,
        historical_train=[4255, 176205],
        source_train=[5319, 220888],
        test_total=242453,
        full_list_sha256=all_ids["train_sha256"],
        full_id_order_sha256=all_ids["training_identity_sha256"],
        shared_completed=True,
        full_source_kind="pinned protocol and train_list, not a completed training run",
        previous_scores_read=False,
        rows=len(rows),
    )
