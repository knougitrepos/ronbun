"""One clean_v3 inventory, closed-set Rank-1 only. Never publish a general workflow config."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time

import cv2
import numpy as np
import pandas as pd

from research.embeddings.facex_zoo import _read_validated_export, _spec_from_metadata
from research.experiments.facex_inputs import input_transform_from_metadata, load_affines
from research.experiments.facex_workflow import fit_codecs, validate_codec_budget
from research.runtime.hashing import canonical_sha256, sha256_file

MODELS = Path("F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3")
MATRIX = MODELS / "origin_matrix/paper_table1/d5a0a6710e2b0df637ec"
DATA = Path("F:/face_datasets")
DERIVED = Path("F:/ronbun_results/facex_workflow/derived")
PARENT = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
INVENTORY = "87848221441385be9ef0b8b8476b5761da726de752776f85466489087c72ebd3"
HEADS = ("arcface", "cosface", "magface", "adaface")
MS = (32, 64, 128)
SEED = 8972
BATCH = 128
DEV, GAL, PROBE, DIST = "pq_development", "test_gallery", "test_registered_probe", "test_gallery_distractor"
SPECS = {
    "tinyface": dict(folder="tinyface", version="394221dea5af128174d4", classes=2570, bits=7,
                     counts={DEV: 7804, GAL: 4443, PROBE: 3728, DIST: 153428},
                     protocol="3df9ba0963741df3538870df7fdb7a8e363856c4dc9a5b9da83c1c96d9056b98"),
    "scface": dict(folder="SCface_database", version="dca1e3f6d9df4daf750a", classes=50, bits=4,
                   counts={DEV: 800, GAL: 80, PROBE: 1200},
                   protocol="74ad89ce1454e65aa4b147b317055e8e2573d7fb257db00bc62624737581dee9"),
}
JOBS = tuple((d, h) for d in SPECS for h in HEADS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def check(path, expected):
    require(sha256_file(path) == expected, f"SHA-256 mismatch: {path}")


def completed(folder):
    summary = read(folder / "summary.json")
    require(summary["status"] == "completed", f"Incomplete: {folder}")
    check(folder / "summary.json", (folder / "COMPLETED").read_text().strip())
    check(folder / "plan.json", summary["plan_sha256"])
    return summary


def check_job(dataset, head, m=0):
    require((dataset, head) in JOBS and type(m) is int and m in (0, *MS),
            f"Outside closed-set scope: {dataset}/{head}/{m}")


def validate_roles(ds, pop, pixel_hashes):
    spec = SPECS[ds]
    require(pop.role.value_counts().to_dict() == spec["counts"] and pop.image_id.is_unique
            and pop.image_path.is_unique, f"Role roster changed: {ds}")
    fit = pop.role.eq(DEV)
    test = ~fit
    require((pop.fr_train == fit.astype(int).astype(str)).all(), "FR role mismatch")
    for col in ("image_id", "identity_id", "source_identity_id", "image_path"):
        require(not set(pop.loc[fit, col]).intersection(pop.loc[test, col]), f"Split overlap: {col}")
    require(pop.loc[fit, "identity_id"].nunique() == spec["classes"]
            and set(pop.loc[pop.role.eq(PROBE), "identity_id"]) <= set(pop.loc[pop.role.eq(GAL), "identity_id"])
            and pop.loc[~pop.role.eq(DIST), "identity_id"].ne("").all()
            and pop.loc[pop.role.eq(DIST), "identity_id"].eq("").all(), "Missing or ambiguous identity")
    require(not set(pixel_hashes[fit]).intersection(pixel_hashes[test]), "Development/test byte overlap")
    if ds == "scface":
        require(pop.loc[pop.role.eq(PROBE), "distance"].value_counts().to_dict() == dict.fromkeys("123", 400),
                "Wrong SCFace distance cohorts")
    return dict(counts=spec["counts"], fit_distinct_files=len(set(pixel_hashes[fit])),
                fit_test_byte_overlap=0, known_id_intersection=0, anonymous_distractors=spec["counts"].get(DIST, 0))


def roster(ds, model):
    spec = SPECS[ds]
    base = DATA / spec["folder"]
    folder = base / "protocols/shared_v1" / spec["version"]
    check(folder / "protocol.json", spec["protocol"])
    protocol = read(folder / "protocol.json")
    check(folder / "roles.csv", protocol["roles_sha256"])
    require(protocol["roles_sha256"] == model["roles_sha256"], "Protocol differs from model")
    pop = pd.read_csv(folder / "roles.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    affine = Path(model["path"]).parent / "affine.csv"
    check(affine, model["geometry"]["sha256"])
    transforms = load_affines(affine, model["geometry"], pop)
    hashes = pop.image_id.map(lambda key: transforms[key][0])
    audit = validate_roles(ds, pop, hashes)
    return base, pop, transforms, audit


def reference_counts(ds, metrics):
    base = metrics["without_distractors"]
    require((base["gallery"], base["probes"]) == (SPECS[ds]["counts"][GAL], SPECS[ds]["counts"][PROBE]),
            "Origin population mismatch")
    if ds == "tinyface":
        extra = metrics["with_distractors"]
        require((extra["gallery"], extra["probes"], extra["distractors"]) == (4443, 3728, 153428),
                "Incomplete distractor cohort")
        rows = {"wo": base, "with": extra}
    else:
        rows = {**{"d" + k: base["distances"][k] for k in "123"}, "avg": base}
        require(sum(rows["d"+k]["correct"] for k in "123") == base["correct"], "SCFace total differs")
    require(all(v["rank1"] == v["correct"]/v["probes"] for v in rows.values()), "Origin count/rate mismatch")
    return {k: [v["correct"], v["probes"]] for k, v in rows.items()}


def validate_model(row, rec):
    ds, head = row["dataset"], row["head"]
    check_job(ds, head)
    spec = SPECS[ds]
    root = MODELS / "models/paper_table1/clean_parent" / ds / head
    path = root / "export" / f"{ds}_{head}_s8972.pt"
    require(row["origin_only"] is True and row["parent_sha256"] == PARENT and row["seed"] == SEED
            and Path(row["path"]).resolve() == path.resolve(), "Unapproved checkpoint or parent")
    check(path, row["sha256"])
    _, meta, _ = _read_validated_export(path)
    require(all(meta[k] == v for k, v in row.items() if k != "path")
            and meta["schema"] == "facex-clean-export-v1" and meta["protocol_scope"] == "paper_table1"
            and meta["feat_dim"] == 1024 and meta["source_config"]["backbone"]["type"] == "MobileFaceNet",
            "Invalid clean_v3 model")
    model_uid = _spec_from_metadata(path, meta, "bgr").model_uid
    trained, origin = completed(root), completed(root / "origin")
    check(root / trained["checkpoint"], row["source_sha256"])
    check(root / "origin/summary.json", rec["evaluation_sha256"])
    plan = read(root / "plan.json")
    expected = dict(classes=spec["classes"], images=spec["counts"][DEV], batch=64, epochs=40,
                    dropout=0.6, optimizer="Adam", weight_decay=0.0, head_lr=2e-4, backbone_lr=1e-4,
                    dataset=ds, head=head)
    recipe = plan["recipe"]
    require(trained["epoch"] == 40 and trained["sha256"] == row["source_sha256"] == rec["source_sha256"]
            and plan["seed"] == SEED and plan["initial_weights"] == "clean_parent"
            and all(x["parent_sha256"] == PARENT for x in (plan, trained, origin))
            and recipe == meta["source_config"]["training"] and all(recipe[k] == v for k, v in expected.items()),
            "Training lineage or E40 recipe mismatch")
    protocol = DATA / spec["folder"] / "protocols/shared_v1" / spec["version"] / "protocol.json"
    check(protocol, spec["protocol"])
    require(read(protocol) == meta["protocol_record"], "Embedded protocol changed")
    geom = input_transform_from_metadata(meta)["geometry_package"]
    check(path.parent / "affine.csv", geom["sha256"])
    require(origin["geometry"] == geom and origin["include_distractors"] is (ds == "tinyface")
            and origin["source_sha256"] == row["source_sha256"] and origin["metrics"] == rec["metrics"]
            and origin["dataset"] == ds and origin["head"] == head and Path(origin["data_root"]) == DATA
            and origin["origin_only"] is True and origin["protocol_scope"] == "paper_table1",
            "Origin geometry, source or test panel mismatch")
    check("F:/FaceX-Zoo/fine-tune/modules/clean_benchmarks.py", origin["implementation"]["clean_benchmarks"])
    uid = canonical_sha256([model_uid, geom, spec["protocol"], meta["protocol_record"]["roles_sha256"], BATCH])
    return {**row, "model_uid": model_uid, "input_uid": uid, "geometry": geom, "protocol": str(protocol),
            "alignment": meta["preprocessing"]["alignment"], "roles_sha256": meta["protocol_record"]["roles_sha256"],
            "sidecar_sha256": sha256_file(path.with_name(path.stem+"_meta.json")), "training": expected,
            "training_plan_sha256": trained["plan_sha256"], "origin_summary_sha256": rec["evaluation_sha256"],
            "origin_counts": reference_counts(ds, origin["metrics"])}


def models():
    check(MATRIX / "inventory.json", INVENTORY)
    inv, matrix = read(MATRIX / "inventory.json"), completed(MATRIX)
    check(MATRIX / "summary.json", inv["report_sha256"])
    parent = completed(MODELS / "parent")
    require(parent["sha256"] == PARENT and parent["epoch"] == 24
            and read(MODELS / "parent/plan.json")["seed"] == SEED, "Parent E24 mismatch")
    check(MODELS / "parent" / parent["checkpoint"], PARENT)
    require(inv["schema"] == "facex-clean-inventory-v1" and inv["origin_only"] is True
            and inv["matrix_status"] == matrix["matrix_status"] == "completed"
            and inv["protocol_scope"] == matrix["protocol_scope"] == "paper_table1"
            and inv["models"] == [dict(dataset=r["dataset"], head=r["head"], **r["export"])
                                 for r in matrix["records"] if r["status"] == "completed"], "Inventory mismatch")
    # The inventory also declares four SurvFace models. None is opened or registered.
    selected = {(r["dataset"], r["head"]): (r, rec)
                for r, rec in zip(inv["models"], matrix["records"], strict=True) if r["dataset"] in SPECS}
    require(set(selected) == set(JOBS) and len(selected) == 8, "Incomplete closed-set grid")
    result = [validate_model(*selected[key]) for key in JOBS]
    require(len({r["model_uid"] for r in result}) == 8, "Model UID collision")
    for ds, spec in SPECS.items():
        require(len({x["geometry"]["sha256"] for x in result if x["dataset"] == ds}) == 1,
                "Geometry differs by head")
        for m in MS:
            validate_codec_budget(spec["counts"][DEV], 1024, dict(family="pq", m=m, nbits=spec["bits"]),
                                  min_points=39)
    return result


def decode_panel(base, pop, transforms, log):
    """Keep freshly decoded BGR in RAM for only the four exports with this same geometry."""
    import hashlib

    def decode(item):
        image_id, relative = item
        expected, matrix = transforms[image_id]
        data = (base / relative).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, f"Image differs from affine source: {image_id}")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        require(image is not None, f"Cannot decode: {image_id}")
        return cv2.warpAffine(image, matrix, (112, 112), flags=cv2.INTER_CUBIC)

    pixels = np.empty((len(pop), 112, 112, 3), np.uint8)
    started = time.perf_counter()
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(pop), 2048):
            part = pop.iloc[start:start+2048]
            pixels[start:start+len(part)] = np.stack(list(pool.map(decode, zip(part.image_id, part.image_path))))
            if start % 16384 == 0 or start + len(part) == len(pop):
                log("decode", dataset=base.name, done=start+len(part), total=len(pop),
                    elapsed=time.perf_counter()-started)
    return pixels, hashlib.sha256(memoryview(pixels)).hexdigest()


def extract(model, pop, pixels, log):
    import torch
    from research.embeddings.pytorch.facex_zoo import build_export_backbone

    check_job(model["dataset"], model["head"])
    path, meta, weights = _read_validated_export(model["path"])
    require(meta["sha256"] == model["sha256"] and meta["dataset"] == model["dataset"]
            and meta["head"] == model["head"] and meta["input_geometry"] == model["geometry"]
            and _spec_from_metadata(path, meta, "bgr").model_uid == model["model_uid"], "Export changed")
    net = build_export_backbone(meta)
    net.load_state_dict(weights, strict=True)
    net.eval().to("cuda:0")
    require(next(net.parameters()).is_cuda, "CUDA required")
    torch.cuda.reset_peak_memory_stats()
    result = np.empty((len(pop), 1024), np.float32)
    started = time.perf_counter()
    done = 0
    # Match clean_benchmarks.evaluate_aligned: restart 128-image batches at each panel boundary.
    with torch.inference_mode():
        for roles in ((GAL, PROBE), (DIST,), (DEV,)):
            ids = np.flatnonzero(pop.role.isin(roles))
            for start in range(0, len(ids), BATCH):
                idx = ids[start:start+BATCH]
                x = torch.from_numpy(pixels[idx]).to("cuda:0")
                feats = net(x.permute(0, 3, 1, 2).contiguous().float().sub_(127.5).div_(128.0))
                result[idx] = torch.nn.functional.normalize(feats, dim=1).cpu().numpy()
                done += len(idx)
                if start % 16384 == 0 or done == len(pop):
                    log("cuda", model=model["run_id"], done=done, total=len(pop),
                        peak_bytes=torch.cuda.max_memory_allocated(), elapsed=time.perf_counter()-started)
    require(done == len(pop) and np.allclose(np.linalg.norm(result, axis=1), 1, atol=2e-5),
            "Invalid or missing unit vectors")
    return result


def origin_scores(q, g, qids, gids, distractors=None):
    """Match the producer's float32 NumPy and CUDA reductions, including strict ties."""
    import torch
    genuine, other = [], []
    if distractors is None:
        for ix in np.array_split(np.arange(len(q)), (len(q)+255)//256):
            scores = q[ix] @ g.T
            match = qids[ix, None] == gids[None, :]
            genuine.append(np.where(match, scores, -np.inf).max(1))
            other.append(np.where(match, -np.inf, scores).max(1))
    else:
        gallery = torch.as_tensor(g, device="cuda:0")
        extra = torch.as_tensor(distractors, device="cuda:0")
        for ix in np.array_split(np.arange(len(q)), (len(q)+127)//128):
            src = torch.as_tensor(q[ix], device="cuda:0")
            scores = src @ gallery.T
            match = torch.as_tensor(qids[ix, None] == gids[None, :], device="cuda:0")
            genuine.append(scores.masked_fill(~match, -torch.inf).amax(1).cpu().numpy())
            maximum = scores.masked_fill(match, -torch.inf).amax(1)
            for begin in range(0, len(extra), 16384):
                maximum = torch.maximum(maximum, (src @ extra[begin:begin+16384].T).amax(1))
            other.append(maximum.cpu().numpy())
    pos, neg = np.concatenate(genuine), np.concatenate(other)
    require(np.isfinite(pos).all() and np.isfinite(neg).all(), "Unscorable gallery")
    return np.maximum(pos, neg), pos > neg, pos == neg


def adc_scores(codec, q, codes, qids, gids):
    # k exceeds the largest number of genuine gallery images for any query.
    # Even if Faiss returns only genuine matches first, the closest impostor is included.
    from collections import Counter
    k = max(Counter(gids[gids != ""]).values()) + 1
    distance, index = codec.search_adc(q, codes, top_k=k)
    equal = distance == distance[:, :1]
    same = gids[index] == qids[:, None]
    ok = np.all(~equal | same, axis=1)
    return -distance[:, 0], ok, equal[:, 1]


def cluster_ci(ids, hits, ref):
    """Paired identity bootstrap with gallery and fit fixed."""
    _, group = np.unique(ids, return_inverse=True)
    bins = np.bincount(group)
    count = np.bincount(group, weights=hits)
    loss = np.bincount(group, weights=ref.astype(int)-hits.astype(int))
    rng = np.random.default_rng(SEED)
    estimates = []
    for _ in range(10):
        idx = rng.integers(0, len(bins), (100, len(bins)))
        denom = bins[idx].sum(1)
        estimates.append(np.column_stack((count[idx].sum(1)/denom, 100*loss[idx].sum(1)/denom)))
    low, high = np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0)
    return dict(rank1_ci_low=float(low[0]), rank1_ci_high=float(high[0]),
                loss_pp_ci_low=float(low[1]), loss_pp_ci_high=float(high[1]))


def verify_origin(model, rows):
    counts = {r["condition"]: [r["tp"], r["n"]] for r in rows}
    require(counts == model["origin_counts"] and len(rows) == len(counts) and all(r["m"] == 0 for r in rows),
            f"Origin mismatch {model['run_id']}: actual {counts}, expected {model['origin_counts']}. "
            "Stop before PQ. Inspect the input hash, geometry, batch boundaries, normalization and score space.")


def verify_gate(models_, rows):
    keys = [(m["dataset"], m["head"]) for m in models_]
    require(len(keys) == 8 and set(keys) == set(JOBS) and len(rows) == 24, "Missing Origin jobs")
    for model in models_:
        verify_origin(model, [r for r in rows if r["input_uid"] == model["input_uid"]])


def fit_one(ds, m, pop, x, folder):
    require(ds in SPECS and m in MS, "Only declared closed-set codecs are permitted")
    spec = SPECS[ds]
    selected = pop.role.eq(DEV).to_numpy()
    require(int(selected.sum()) == spec["counts"][DEV] and pop.fr_train.eq("1").eq(selected).all(),
            "Development selection changed")
    settings = [dict(family="origin"), dict(family="pq", m=m, nbits=spec["bits"])]
    codecs = fit_codecs(x[selected], settings, folder, seed=SEED, min_points=39)
    _, codec, info = codecs[f"pq_1024_m{m}_b{spec['bits']}"]
    require(codec.fit_count == spec["counts"][DEV] and info["points_per_centroid"] >= 39,
            "PQ development budget changed")
    return codec, info


def evaluate(model, pop, vectors, m, folder, keep, origin_hits=None):
    ds, head = model["dataset"], model["head"]
    check_job(ds, head, m)
    require((m == 0) == (origin_hits is None), "Origin pairing required")
    folder.mkdir(parents=True, exist_ok=True)
    qmask, gmask, dmask = [pop.role.eq(role).to_numpy() for role in (PROBE, GAL, DIST)]
    gallery, query = vectors[gmask], vectors[qmask]
    gids = pop.identity_id.to_numpy()[gmask]
    probes = pop.loc[qmask]
    qids = probes.identity_id.to_numpy()
    extra = vectors[dmask]
    rows, arrays = [], {}
    info = dict(payload_bytes=4096, codec_parameter_bytes=0, codec_file_bytes=0)
    bits = SPECS[ds]["bits"] if m else 0
    if m:
        codec, info = fit_one(ds, m, pop, vectors, folder)
        codes = codec.encode(np.concatenate((gallery, extra)))
        require(codes.dtype == np.uint8 and codes.shape == (len(gallery)+len(extra), info["payload_bytes"]),
                "Unexpected packed code size")
        if keep:
            codes.tofile(folder / "gallery.codes")
    for distractors in ([False, True] if ds == "tinyface" else [False]):
        key = "with" if distractors else "wo"
        n_gallery = len(gallery) + (len(extra) if distractors else 0)
        if m:
            labels = np.concatenate((gids, np.full(len(extra), "", dtype=object))) if distractors else gids
            score, hits, ties = adc_scores(codec, query, codes[:n_gallery], qids, labels)
            space = "negative_squared_l2_adc"
        else:
            score, hits, _ = origin_scores(query, gallery, qids, gids, extra if distractors else None)
            ties, space = None, "cosine"
        arrays[key] = hits
        ref = origin_hits[key] if m else hits
        require(hits.shape == ref.shape and len(hits) == len(probes), "Probe pairing failed")
        if keep:
            detail = probes[["image_id", "identity_id", "distance"]].assign(
                best_score=score, correct=hits, origin_correct=ref)
            if m:
                detail["top_two_tied"] = ties
            detail.to_csv(folder / f"{key}_probes.csv", index=False, float_format="%.17g")
        conditions = {key if ds == "tinyface" else "avg": np.ones(len(hits), bool)}
        if ds == "scface":
            conditions.update({"d"+v: probes.distance.eq(v).to_numpy() for v in "123"})
        for condition, subset in conditions.items():
            h, o = hits[subset], ref[subset]
            tp, n, baseline = int(h.sum()), len(h), int(o.sum())
            payload = n_gallery * info["payload_bytes"]
            rows.append(dict(dataset=ds, head=head, input_uid=model["input_uid"], condition=condition,
                             m=m, nbits=bits, score_space=space, gallery=n_gallery, n=n, tp=tp, errors=n-tp,
                             rank1=tp/n, origin_tp=baseline, loss_pp=100*(baseline-tp)/n,
                             gained=int((h & ~o).sum()), lost=int((o & ~h).sum()),
                             top_two_tied=int(ties[subset].sum()) if m else None,
                             **cluster_ci(qids[subset], h, o),
                             bytes_per_vector=info["payload_bytes"], payload_bytes=payload,
                             codebook_bytes=info["codec_parameter_bytes"], codec_file_bytes=info["codec_file_bytes"],
                             total_bytes=payload+info["codec_parameter_bytes"],
                             serialized_bytes=payload+info["codec_file_bytes"]))
    if ds == "tinyface":
        require(not np.any(arrays["with"] & ~arrays["wo"]), "Adding distractors improved a Rank-1 decision")
    if not m:
        verify_origin(model, rows)
    return rows, arrays, info
