"""Separate diagnostic over the pinned FaceX report, including checkpoint inference."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from research.calibration.rejection import choose_non_mated_fpir_threshold
from research.evaluation.cluster_bootstrap import cluster_rate_draws
from research.experiments.facex_inputs import ImageReader, read_inputs, write_json
from research.experiments.facex_workflow import _events_summary, _gallery, _science_hash, normalize, rank_scores
from research.runtime.hashing import canonical_sha256, sha256_file
from research.runtime.storage import artifact_lock


ROOT = Path("F:/ronbun_results/facex_workflow")
SOURCE = ROOT / "reports/facex-ee4ea2091ff94d40dedafd71"
DESTINATION = ROOT / "derived/direction_and_early_epoch_v1"
MODELS = Path("F:/models/facex/checkpoints/shared_v1_boundary_mobilefacenet")
FACEX = Path("F:/FaceX-Zoo")
HEADS = ("adaface", "arcface", "cosface", "magface")
EPOCHS = (1, 3, 4, 5, 10, 20, 40)
TARGETS = (.01, .05, .1, .2)
SEED = 8972
KEEP_RAW_RESULTS = False
GATE_ALL_MAX = .50
GATE_TOP_MIN = .90


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pinned_report():
    report = read_json(SOURCE / "run_manifest.json")
    if not (SOURCE / "COMPLETED").is_file() or report["status"] != "completed":
        raise ValueError("Source run is incomplete")
    if report["completed_jobs"] != report["expected_jobs"] or report["run_uid"] != SOURCE.name:
        raise ValueError("Source run coverage mismatch")
    science = _science_hash()
    if len(science) != 129 or science != report["contract"]["science"] or (
        science != report["contract"]["inputs"]["identity"]["input_code"]
    ):
        raise ValueError("Source report science fingerprint mismatch")
    return report


def input_path(report, head, dataset):
    alias = f"survface_{head}_resize_only_s8972"
    entry = report["contract"]["inputs"]["inputs"][f"{alias}/{dataset}"]
    folder = Path(entry["path"])
    if sha256_file(folder / "manifest.json") != entry["manifest_sha256"]:
        raise ValueError(f"Changed input manifest for {head}/{dataset}")
    uid = report["contract"]["inputs"]["identity"]["models"][alias]
    return folder, uid


def split_ids(population):
    fit = population.role.eq("calibration_fit")
    identities = population.loc[fit, "identity_id"].unique().tolist()
    if len(identities) != 744 or "" in identities:
        raise ValueError("Expected 744 distinct calibration fit identities")
    order = sorted(identities, key=lambda value: (hashlib.sha256(f"{SEED}:{value}".encode()).digest(), value))
    direction = fit & population.identity_id.isin(order[:372])
    other = fit & ~direction
    safety = population.role.eq("calibration_safety")
    if (population.loc[direction | other | safety, "fr_train"] != "0").any():
        raise ValueError("Non-mated calibration identities must be FR-unseen")
    if set(identities) & set(population.loc[safety, "identity_id"]):
        raise ValueError("Safety and fit identities overlap")
    return direction.to_numpy(), other.to_numpy()


def cut(scores, mated, target):
    return choose_non_mated_fpir_threshold(np.asarray(scores, dtype=np.float64), mated, target)


def estimate_direction(vectors, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if len(vectors) != len(scores):
        raise ValueError("Direction vectors and scores differ in length")
    selected = scores >= cut(scores, np.zeros(len(scores), dtype=bool), .10)
    mean = vectors[selected].mean(axis=0, dtype=np.float64)
    top_length = float(np.linalg.norm(mean))
    all_length = float(np.linalg.norm(vectors.mean(axis=0, dtype=np.float64)))
    if not np.isfinite(top_length) or top_length <= 0:
        raise ValueError("Direction mean must be finite and nonzero")
    return (mean / top_length).astype(np.float32), dict(
        top10_count=int(selected.sum()), direction_query_count=len(scores),
        fit_all_length=all_length, fit_top_length=top_length,
        gate_applies=all_length < GATE_ALL_MAX and top_length >= GATE_TOP_MIN,
    )


def project(vectors, direction):
    transformed = np.empty(vectors.shape, dtype=np.float32)
    for start in range(0, len(vectors), 8192):
        part = vectors[start:start + 8192]
        transformed[start:start + len(part)] = normalize(part - (part @ direction)[:, None] * direction)
    return transformed


def score_roles(population, vectors, gallery_role, query_mask, *, family="origin", codec=None):
    gallery, ids = _gallery(population, vectors, gallery_role, templates=True)
    rows = population.loc[query_mask]
    scores, space = rank_scores(vectors[query_mask], gallery, rows.identity_id, ids, family=family, codec=codec)
    scores = scores.assign(sample_id=rows.image_id.to_numpy(), identity_id=rows.identity_id.to_numpy(),
                           role=rows.role.to_numpy(), score=scores.score.astype(float),
                           true_identity_score=scores.true_identity_score.astype(float))
    return scores, space


def calibration_cut(scores, fit, target, *, safety=True):
    selected = scores.loc[fit]
    boundary = cut(selected.score, selected.is_mated, target)
    if safety:
        held = scores.loc[scores.role.eq("calibration_safety")]
        boundary = max(boundary, cut(held.score, held.is_mated, target))
    return boundary


def origin_point(scores, threshold):
    counts, _ = _events_summary(scores, scores.score >= threshold, scores.true_identity_score >= threshold)
    counts.pop("fpir_ci_scope")
    return counts


def direction_for(pop, vectors, *, drop=None):
    direction_mask, _ = split_ids(pop)
    if drop is None:
        scores, _ = score_roles(pop, vectors, "calibration_gallery", direction_mask)
    else:
        retained = ~np.asarray(drop, dtype=bool)
        scores, _ = score_roles(pop.loc[retained].reset_index(drop=True), vectors[retained],
                               "calibration_gallery", direction_mask[retained])
    return estimate_direction(vectors[direction_mask], scores.score)


def select_early_epoch(points):
    eligible = [row for row in points if row["epoch"] < 40 and row["realized_fpir"] <= .10]
    if not eligible:
        raise ValueError("No eligible early epoch on the calibration partition")
    return max(eligible, key=lambda row: (row["tpir"], -row["epoch"]))["epoch"]


def paired_epoch_events(head, selected, events, identities):
    keys = list(events)
    draws = cluster_rate_draws(identities, np.column_stack(list(events.values())), resamples=2000, seed=SEED)
    draws = dict(zip(keys, draws.T))
    outcomes = []
    for target in TARGETS:
        for policy in ("roc", "global_safe"):
            for name, epoch, variant, baseline_epoch, baseline_variant in (
                ("selected_minus_40", selected, "raw", 40, "raw"),
                ("projected_minus_selected", selected, "top10_split372", selected, "raw_split372"),
            ):
                left = (baseline_epoch, baseline_variant, policy, target)
                right = (epoch, variant, policy, target)
                gained = int((events[right] & ~events[left]).sum())
                lost = int((events[left] & ~events[right]).sum())
                low, high = np.quantile((draws[right] - draws[left])*100, [.025, .975])
                outcomes.append(dict(head=head, selected_early_epoch=selected, target=target, policy=policy,
                                     comparison=name, reference_variant=baseline_variant, gained=gained, lost=lost,
                                     paired_ci_pp_low=float(low), paired_ci_pp_high=float(high)))
    return outcomes


def checkpoint_path(head, epoch):
    return MODELS / f"finetune_survface_{head}_seed8972" / f"finetune_mobilefacenet_1024d_{head}_epoch_{epoch}.pt"


def source_weights(report, head):
    config = report["contract"]["config"]
    alias = f"survface_{head}_resize_only_s8972"
    spec = read_json(Path(config["models"][alias]["spec"]))
    path = Path(spec["checkpoint"]["path"])
    if sha256_file(path) != spec["checkpoint"]["sha256"]:
        raise ValueError(f"Export checkpoint digest mismatch for {head}")
    meta = read_json(path.with_name(path.stem + "_meta.json"))
    return path, meta


def load_epoch(report, head, epoch):
    import torch
    from research.embeddings.pytorch.facex_zoo import build_export_backbone

    export, meta = source_weights(report, head)
    path = checkpoint_path(head, epoch)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (checkpoint["epoch"] != epoch or checkpoint["batch_idx"] != 0 or checkpoint["seed"] != SEED
            or checkpoint["stage"] != "finetune" or checkpoint["head"].lower() != head
            or checkpoint["is_smoke"] or checkpoint["config"]["head"]["num_class"] != 4255
            or checkpoint["parent_hash"] != meta["parent_hash"]):
        raise ValueError(f"Unexpected checkpoint provenance: {path}")
    weights = checkpoint["backbone_state_dict"]
    if epoch == 40:
        exported_weights = torch.load(export, map_location="cpu", weights_only=True)["state_dict"]
        if (set(weights) != set(exported_weights) or
                not all(torch.equal(weights[key], exported_weights[key]) for key in weights)):
            raise ValueError(f"Epoch 40 and export differ for {head}")
    model = build_export_backbone(meta)
    model.load_state_dict(weights, strict=True)
    return model.to(device="cuda", dtype=torch.float32).eval()


def infer(model, pixels, batch_size):
    import torch
    output = np.empty((len(pixels), 1024), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(pixels), batch_size):
            images = np.array(pixels[start:start + batch_size], copy=True)
            images = torch.from_numpy(images).to("cuda").permute(0, 3, 1, 2).float()
            raw = model((images - 127.5) / 128.)
            output[start:start + len(images)] = torch.nn.functional.normalize(raw).cpu().numpy()
    if not np.isfinite(output).all() or not np.allclose(np.linalg.norm(output, axis=1), 1, atol=2e-5):
        raise ValueError("Non-finite or non-unit checkpoint output")
    return output


def verified_pixels(folder, pop, transform, chosen, destination):
    """Decode the same image bytes once for all checkpoints into run-owned scratch."""
    reader = ImageReader(Path.cwd(), interpolation=transform["interpolation"])
    if transform["method"] != "resize_only":
        raise ValueError("Epoch diagnostic expects the pinned resize-only SurvFace policy")
    indices = np.flatnonzero(chosen)
    with (folder / "image_hashes.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != len(pop):
        raise ValueError("Image hash ledger length mismatch")
    entries = [(pop.image_path.iloc[i], pop.image_id.iloc[i], records[i]) for i in indices]
    if any(str(path).startswith("tar://") for path, _, _ in entries):
        raise ValueError("Epoch image source must be the pinned unpacked SurvFace")

    def decode(item):
        path, image_id, expected = item
        rgb, digest = reader.read(path)
        if expected != dict(image_id=image_id, sha256=digest):
            raise ValueError(f"Source image changed: {image_id}")
        return rgb[:, :, ::-1]

    needed = len(indices) * 112 * 112 * 3
    if needed > shutil.disk_usage(destination.parent).free:
        raise OSError(f"Insufficient scratch for {needed} bytes")
    pixels = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8,
                                       shape=(len(indices), 112, 112, 3))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(entries), 1024):
            image_batch = list(pool.map(decode, entries[start:start + 1024]))
            pixels[start:start + len(image_batch)] = image_batch
    pixels.flush()
    reader.close()
    return pixels


def epoch_diagnostics(report, scratch, *, batch_size=128, keep_raw=KEEP_RAW_RESULTS):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Epoch checkpoint extraction requires CUDA")
    folder, uid = input_path(report, HEADS[0], "survface")
    manifest, original, *_ = read_inputs(folder, expected_uid=uid)
    mask = ~original.role.eq("pq_development")
    population = original.loc[mask].reset_index(drop=True)
    _, threshold_fit = split_ids(population)
    calibration = population.role.str.startswith("calibration_").to_numpy()
    test = population.role.str.startswith("test_").to_numpy()
    cal_pop = population.loc[calibration].reset_index(drop=True)
    test_pop = population.loc[test].reset_index(drop=True)
    cal_queries = ~cal_pop.role.eq("calibration_gallery")
    test_queries = ~test_pop.role.eq("test_gallery")
    image_path = scratch / "epoch_pixels.npy"
    pixel_marker = scratch / "epoch_pixels.json"
    if not pixel_marker.exists():
        print("Epoch: decoding and verifying image pixels", flush=True)
        pixels = verified_pixels(folder, original, manifest["transform"], mask, image_path)
        write_json(pixel_marker, {"sha256": sha256_file(image_path), "input": str(folder)})
    else:
        if read_json(pixel_marker) != {"sha256": sha256_file(image_path), "input": str(folder)}:
            raise ValueError("Interrupted pixels do not match their receipt")
        pixels = np.load(image_path, mmap_mode="r")
    # Source order is recorded and verified per other model before index reuse.
    cal_pixels, test_pixels = np.asarray(pixels[calibration]), np.asarray(pixels[test])
    rows = []
    for head in HEADS:
        report_file = scratch / f"epoch_{head}.json"
        model_folder, uid = input_path(report, head, "survface")
        model_manifest, head_population, cached, _, _ = read_inputs(model_folder, expected_uid=uid)
        if (not head_population.equals(original)
                or model_manifest["files"]["image_hashes.jsonl"] != manifest["files"]["image_hashes.jsonl"]):
            raise ValueError("SurvFace populations differ across checkpoints")
        checkpoint_hashes = {str(epoch): sha256_file(checkpoint_path(head, epoch)) for epoch in EPOCHS}
        if report_file.exists():
            receipt = read_json(report_file)
            if receipt["checkpoints"] != checkpoint_hashes or "paired" not in receipt:
                raise ValueError("Interrupted Epoch receipt uses another source or result schema")
            rows.extend(receipt["rows"])
            continue
        cal_scores, cal_vectors, choices, parity = {}, {}, [], {}
        for epoch in EPOCHS:
            print(f"Epoch {head} {epoch}: calibration", flush=True)
            model = load_epoch(report, head, epoch)
            z = infer(model, cal_pixels, batch_size)
            if epoch == 40:
                reference = cached[mask.to_numpy()][calibration]
                parity["calibration_max_abs"] = float(np.max(np.abs(z-reference)))
                if parity["calibration_max_abs"] > 2e-4:
                    raise ValueError(f"Epoch 40 calibration output drift: {parity}")
            frame, _ = score_roles(cal_pop, z, "calibration_gallery", cal_queries)
            fit = frame.role.eq("calibration_fit")
            for target in TARGETS:
                tau = calibration_cut(frame, fit, target)
                point = origin_point(frame, tau)
                rows.append(dict(head=head, epoch=epoch, variant="raw", dataset="calibration", policy="global_safe",
                                 target=target, threshold=tau, **point))
                if target == .10:
                    choices.append(dict(epoch=epoch, **point))
            cal_scores[epoch] = frame
            cal_vectors[epoch] = z
            del model
        selected = select_early_epoch(choices)
        print(f"Epoch {head}: selected {selected} on calibration; starting test", flush=True)
        head_rows = [row for row in rows if row["head"] == head]
        paired_events = {}
        for epoch in EPOCHS:
            print(f"Epoch {head} {epoch}: test", flush=True)
            model = load_epoch(report, head, epoch)
            z = infer(model, test_pixels, batch_size)
            if epoch == 40:
                reference = cached[mask.to_numpy()][test]
                parity["test_max_abs"] = float(np.max(np.abs(z-reference)))
                if parity["test_max_abs"] > 2e-4:
                    raise ValueError(f"Epoch 40 test output drift: {parity}")
            directions = {"raw": None}
            if epoch == selected:
                axis, evidence = direction_for(cal_pop, cal_vectors[epoch])
                directions["raw_split372"] = None
                directions["top10_split372"] = axis
            if keep_raw:
                raw_folder = scratch / "raw"
                raw_folder.mkdir(exist_ok=True)
                np.save(raw_folder / f"{head}_{epoch}_calibration.npy", cal_vectors[epoch])
                np.save(raw_folder / f"{head}_{epoch}_test.npy", z)
            for variant, axis in directions.items():
                vectors = z if axis is None else project(z, axis)
                score, _ = score_roles(test_pop, vectors, "test_gallery", test_queries)
                if variant == "raw":
                    cal_score = cal_scores[epoch]
                    fit = cal_score.role.eq("calibration_fit")
                else:
                    if axis is None:
                        cal_score = cal_scores[epoch]
                    else:
                        cal_score, _ = score_roles(cal_pop, project(cal_vectors[epoch], axis),
                                                   "calibration_gallery", cal_queries)
                    fit = threshold_fit[calibration][cal_queries]
                unknown = ~score.is_mated.to_numpy()
                _, lengths = estimate_direction(vectors[test_queries.to_numpy()][unknown], score.score[unknown])
                distribution = dict(rank1=int(score.true_identity_rank.eq(1).sum()),
                                    top20=int(score.top_k_correct.sum()),
                                    unknown_ge_095=int((score.score[unknown] >= .95).sum()),
                                    unknown_all_length=lengths["fit_all_length"],
                                    unknown_top10_length=lengths["fit_top_length"])
                for target in TARGETS:
                    boundaries = dict(roc=cut(score.score, score.is_mated, target),
                                      global_safe=calibration_cut(cal_score, fit, target))
                    for policy, tau in boundaries.items():
                        point = origin_point(score, tau)
                        head_rows.append(dict(head=head, epoch=epoch, variant=variant, dataset="survface",
                                              policy=policy, target=target, threshold=tau, **distribution, **point))
                        if epoch in (selected, 40):
                            success = score.top_k_correct & score.true_identity_score.ge(tau)
                            paired_events[(epoch,variant,policy,target)] = success[~unknown].to_numpy()
            del model
        for row in head_rows:
            row["selected_early_epoch"] = selected
            row["selected"] = row["epoch"] == selected
            row["target_met_on_evaluation"] = row["realized_fpir"] <= row["target"]
        receipt = dict(head=head, selected_early_epoch=selected, epoch40_export_parity=parity,
                       checkpoints=checkpoint_hashes, rows=head_rows,
                       paired=paired_epoch_events(head, selected, paired_events,
                                                 test_pop.loc[test_pop.role.eq("test_registered_probe"),"identity_id"]))
        write_json(report_file, receipt)
        rows = [row for row in rows if row["head"] != head] + head_rows
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("epochs", "calibration"))
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--keep-raw-results", action="store_true", default=KEEP_RAW_RESULTS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(args.cpu_threads)
    with artifact_lock(args.scratch / args.phase), threadpool_limits(args.cpu_threads):
        report = pinned_report()
        if args.phase == "epochs":
            table = epoch_diagnostics(report, args.scratch, batch_size=args.batch_size, keep_raw=args.keep_raw_results)
            table.to_csv(args.scratch / "partB_epoch_trajectory.csv", index=False)
        else:
            from research.experiments.facex_direction_calibration import part_a

            tables = part_a(report, args.scratch, keep_raw=args.keep_raw_results)
            for name, table in tables.items():
                table.to_csv(args.scratch / f"partA_{name}.csv", index=False)


if __name__ == "__main__":
    main()
