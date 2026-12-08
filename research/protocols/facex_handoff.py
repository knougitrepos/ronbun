"""Validate FaceX-Zoo's explicit, immutable identity-role handoff."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import pandas as pd

from research.runtime.hashing import sha256_file

TRAINING_DATASETS = ("survface", "tinyface", "scface")
EVALUATION_DATASETS = (*TRAINING_DATASETS, "lfw", "rfw")
CALIBRATION_ROLES = ("calibration_fit", "calibration_safety")


def calibration_is_fr_seen(record=None, population=None):
    """Read exposure from the bound protocol and its actual calibration rows."""
    if record and (record.get("calibration_unseen_in_fr") is False
                   or record.get("policy") == "paper_full_fr_training_v1"):
        return True
    return (population is not None and "fr_train" in population
            and bool((population.role.isin(CALIBRATION_ROLES) & population.fr_train.eq(1)).any()))


def audit_role_image_hashes(population):
    """Count exact content overlaps without changing the frozen role rows."""
    first = {}
    duplicates = defaultdict(Counter)
    population = population[["image_path", "role", "fr_train"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        # Bound queued reads even for the full SurvFace role file.
        for start in range(0, len(population), 4096):
            batch = population.iloc[start:start + 4096]
            hashes = pool.map(sha256_file, batch.image_path)
            for row, digest in zip(batch.itertuples(index=False), hashes, strict=True):
                entry = (row.role, row.fr_train == 1)
                if digest in first:
                    if digest not in duplicates:
                        duplicates[digest][first[digest]] += 1
                    duplicates[digest][entry] += 1
                else:
                    first[digest] = entry

    counts = defaultdict(lambda: [0, 0, 0])
    cross_role = 0
    for entries in duplicates.values():
        roles = Counter()
        for (role, _), count in entries.items():
            roles[role] += count
        cross_role += len(roles) > 1
        for left, right in combinations(sorted(roles), 2):
            totals = counts[("role", left, right)]
            totals[0] += 1
            totals[1] += roles[left]
            totals[2] += roles[right]
        training = sum(count for (_, is_fr), count in entries.items() if is_fr)
        if training:
            for (role, is_fr), count in entries.items():
                if not is_fr and (role.startswith("test_") or role in CALIBRATION_ROLES):
                    totals = counts[("fr_train", "fr_train", role)]
                    totals[0] += 1
                    totals[1] += training
                    totals[2] += count
    return dict(images=len(population), duplicate_hashes=len(duplicates), cross_role_hashes=cross_role,
                boundaries=[dict(kind=kind, left=left, right=right, shared_sha256=totals[0],
                                 left_images=totals[1], right_images=totals[2])
                            for (kind, left, right), totals in sorted(counts.items())])


def load_protocol(path, expected_sha256=None):
    path = Path(path).resolve()
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError("FaceX handoff protocol hash mismatch")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") not in ("facex-ronbun-roles-v1", "facex-ronbun-roles-v2") or record.get("name") not in TRAINING_DATASETS:
        raise ValueError("Unsupported training handoff; LFW/RFW cannot train FR")
    if record["schema"].endswith("v2"):
        for key in ("raw_root", "roles_path", "train_list"):
            record[key] = str((path.parent / record[key]).resolve())
        record["sources"] = {k: {**v, "path": str((path.parent / v["path"]).resolve())}
                             for k, v in record["sources"].items()}
    for key, hash_key in (("roles_path", "roles_sha256"), ("train_list", "train_sha256")):
        if sha256_file(record[key]) != record[hash_key]:
            raise ValueError(f"Changed FaceX handoff: {key}")
    frame = pd.read_csv(record["roles_path"], keep_default_na=False, dtype={"identity_id": str, "source_identity_id": str})
    required = {"image_id", "identity_id", "source_identity_id", "image_path", "role", "fr_train"}
    if not required <= set(frame) or frame.empty or frame.image_id.duplicated().any() or frame.image_path.duplicated().any():
        raise ValueError("Invalid or duplicate handoff rows")
    if not frame.fr_train.isin([0, 1]).all():
        raise ValueError("fr_train must be explicit 0/1")
    fr = frame.loc[frame.fr_train.eq(1)]
    test_rows = frame.loc[frame.role.str.startswith("test_")]
    paper_full_fr = record.get("policy") == "paper_full_fr_training_v1"
    if paper_full_fr:
        if (record["name"] != "survface" or record.get("calibration_unseen_in_fr") is not False
                or record.get("num_classes") != 5319 or record.get("images") != 220888):
            raise ValueError("Invalid SurvFace paper_full_fr_training_v1 protocol contract")
        if not frame.loc[~frame.role.str.startswith("test_"), "fr_train"].eq(1).all() or not test_rows["fr_train"].eq(0).all():
            raise ValueError("SurvFace paper_full_fr_training_v1 requires all non-test training rows to have fr_train=1")
    held = test_rows if calibration_is_fr_seen(record, frame) else frame.loc[
        frame.role.isin(CALIBRATION_ROLES) | frame.role.str.startswith("test_")]
    if set(fr.identity_id) & (set(held.identity_id) - {""}):
        raise ValueError("FR training/calibration/test identity overlap")
    # Canonical train:/test: namespaces alone cannot establish native-ID
    # separation. Compare the original labels before trusting that namespace.
    if set(fr.source_identity_id) & (set(held.source_identity_id) - {""}):
        raise ValueError("Native FR training/calibration/test identity overlap")
    expected_ids = [f"{record['name']}:{'test' if r.role.startswith('test_') else 'train'}:{r.source_identity_id}"
                    if r.source_identity_id else "" for r in frame.itertuples()]
    if list(frame.identity_id) != expected_ids:
        raise ValueError("Canonical identity does not match native identity/role")
    if not frame.loc[frame.role.eq("pq_development"), "fr_train"].eq(1).all():
        raise ValueError("PQ-development must be a declared FR-training subset")
    fit_ids = set(frame.loc[frame.role.eq("calibration_fit"), "identity_id"])
    safety_ids = set(frame.loc[frame.role.eq("calibration_safety"), "identity_id"])
    if fit_ids & safety_ids:
        raise ValueError("Fit/safety identities overlap")
    if fr.identity_id.nunique() != record["num_classes"] or len(fr) != record["images"]:
        raise ValueError("FR counts differ from producer")
    if record["name"] == "survface":
        gallery_ids = set(frame.loc[frame.role.eq("calibration_gallery"), "identity_id"])
        dev_ids = set(frame.loc[frame.role.eq("pq_development"), "identity_id"])
        if (gallery_ids & dev_ids or (fit_ids | safety_ids) & (gallery_ids | dev_ids)
                or not fit_ids or not safety_ids):
            raise ValueError("SurvFace role contract violated")
    frame["image_path"] = frame.image_path.map(lambda v: str(Path(record["raw_root"]) / v))
    return record, frame


def load_handoff(path):
    path = Path(path).resolve()
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("schema") not in ("facex-ronbun-handoff-v1", "facex-ronbun-handoff-v2"):
        raise ValueError("Unsupported handoff schema")
    return {name: load_protocol(path.parent / item["path"], item["sha256"])
            for name, item in index["protocols"].items()}


def load_pair_dataset(project_root, config, name):
    """Keep official test pairs; calibration is an additional research protocol."""
    from research.datasets.lfw_pairs import load_pairs
    root = Path(project_root)
    population = pd.read_csv(root / config["image_manifest"], keep_default_na=False,
                             dtype={"image_id": str, "identity_id": str, "image_path": str})
    required_population = {"image_id", "identity_id", "image_path"}
    if not required_population <= set(population.columns):
        raise ValueError("Pair image manifest requires image_id/identity_id/image_path")
    if population[list(required_population)].apply(lambda col: col.str.strip().eq("").any()).any():
        raise ValueError("Empty pair image/identity/path in manifest")
    if config.get("image_root"):
        image_root = Path(config["image_root"]).resolve()
        def located(value):
            path = (image_root / value).resolve()
            if not path.is_relative_to(image_root):
                raise ValueError("Pair image/archive escapes the configured data root")
            return path
        def image_location(value):
            if value.startswith("tar://"):
                archive, member = value[6:].split("#", 1)
                return f"tar://{located(archive).as_posix()}#{member}"
            return str(located(value))
        population["image_path"] = population.image_path.map(image_location)
    if name == "lfw":
        pairs, _ = load_pairs(root / config["pairs_file"], population)
        pairs["group"] = "all"
    elif name == "rfw":
        pairs = pd.read_csv(root / config["pairs_file"], keep_default_na=False, dtype=str)
        required = {"pair_id", "fold_index", "rfw_group", "left_image_id", "right_image_id",
                    "left_identity_id", "right_identity_id", "is_genuine"}
        if not required <= set(pairs.columns):
            raise ValueError("RFW pair protocol is missing required columns")
        pairs = pairs.rename(columns={"left_identity_id": "left_identity", "right_identity_id": "right_identity", "rfw_group": "group"})
        if not pairs.fold_index.str.fullmatch(r"[0-9]").all():
            raise ValueError("RFW fold_index must be an integer from 0 through 9")
        pairs["fold_index"] = pairs.fold_index.astype(int)
        pairs["fold"] = pairs.fold_index + 1
        groups = set(pairs.group)
        if groups != {"African", "Asian", "Caucasian", "Indian"}:
            raise ValueError("RFW must preserve all four official groups")
    else:
        raise ValueError(name)
    identifiers = ["pair_id", "left_image_id", "right_image_id", "left_identity", "right_identity"]
    if pairs[identifiers].apply(lambda col: col.str.strip().eq("").any()).any():
        raise ValueError("Empty pair/image/identity identifier")
    if pairs.pair_id.duplicated().any() or population.image_id.duplicated().any():
        raise ValueError("Duplicate official pair/image ID")
    lookup = population.set_index("image_id").identity_id
    pairs["is_genuine"] = pairs.is_genuine.astype(str).str.lower().map({"true": True, "false": False})
    if pairs.is_genuine.isna().any():
        raise ValueError("Invalid pair labels")
    if not pairs.is_genuine.eq(pairs.left_identity.eq(pairs.right_identity)).all():
        raise ValueError("Pair label contradicts endpoint identity equality")
    if pairs.left_image_id.eq(pairs.right_image_id).any():
        raise ValueError("Self-pair is not a verification trial")
    expected_groups = {"all"} if name == "lfw" else {"African", "Asian", "Caucasian", "Indian"}
    expected_grid = {(group, fold) for group in expected_groups for fold in range(1, 11)}
    if set(zip(pairs.group, pairs.fold)) != expected_grid:
        raise ValueError("Every official group must contain all ten pair folds")
    for (_, _), group in pairs.groupby(["group", "fold"]):
        if len(group) != 600 or group.is_genuine.sum() != 300:
            raise ValueError("Official pair fold requires 300 genuine/300 impostor")
    if set(pairs.fold) != set(range(1, 11)):
        raise ValueError("Ten official pair folds required")
    for side in ("left", "right"):
        ids = pairs[f"{side}_image_id"]
        if not ids.isin(lookup.index).all() or list(lookup.loc[ids]) != list(pairs[f"{side}_identity"]):
            raise ValueError("Pair image/identity mismatch")
    return population, pairs


def pair_partition(pairs, fold, *, seed=8972, safety_fraction=.3):
    """Purge outer-test identities for RFW; preserve original fold and group."""
    from research.datasets.lfw_pairs import calibration_partition
    test = pairs.loc[pairs.fold.eq(fold)]
    test_ids = set(test.left_identity) | set(test.right_identity)
    candidate = pairs.loc[pairs.fold.ne(fold)]
    retain = ~candidate.left_identity.isin(test_ids) & ~candidate.right_identity.isin(test_ids)
    clean = pd.concat([test, candidate.loc[retain]], ignore_index=True)
    cal, test, inventory = calibration_partition(clean, fold, seed, safety_fraction)
    inventory["test_identity_purged_pairs"] = int((~retain).sum())
    return cal, test, inventory
