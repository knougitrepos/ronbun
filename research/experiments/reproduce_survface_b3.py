"""Run fresh Origin/PQ32/PQ64 FBCC on a verified output of the FaceX-Zoo notebook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import faiss
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from research.experiments import facex_clean_v3_transfer as transfer
from research.experiments import facex_direction_calibration as calibration
from research.experiments import survface_b3_inputs as portable
from research.experiments.survface_b3_inputs import ROLES, check
from research.experiments.survface_b3_metrics import METHODS, TARGETS, evaluate, evaluate_with_models, scored
from research.experiments.survface_b3_provenance import capture_sources, collect_runtime_environment, verify_sources
from research.runtime.hashing import sha256_file as sha
from research.runtime.storage import artifact_lock
from .survface_b3_table import COMPARISON_COLUMNS, EXPECTED, PROTOCOL_B_CI_METHOD, collect_table
from .survface_b3_summary import SUMMARY_RECOMMENDED_ORDER, verify_summary_bundle, write_summary_bundle

# Keep the public notebook and historical aggregate helpers importable from this entry point.
__all__ = [
    "METHODS", "TARGETS", "COMPARISON_COLUMNS", "PROTOCOL_B_CI_METHOD", "SUMMARY_RECOMMENDED_ORDER",
    "collect_table", "evaluate", "evaluate_with_models", "read_handoff", "verify_result",
    "write_summary_bundle", "verify_summary_bundle", "execute", "main",
]

ARM = "B3_lowres_degradation_aug"
ROSTER = "7d71e1168ec718223850c30f47002ca9d22d893510aea98464d400fcbf90a5d8"
PARENT = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
WEIGHTS = "970b7165eb1fdeb42151ccb21fccfe93811722b58647131b473529a887a5f148"
B3_TRAINING_CODE_SHA256 = "5e4024c993e7d00fed8feaa76fc5956d4cfbc559edf1d68429730ea9970aaeb1"
EXPORT_CODE_SHA256 = "d115bc5bc7be28d511988fd97b6b9d5fa9cb97a3732a1d603dc56fdb8a27b852"
IMPLEMENTATION_SHA256 = "0222ebb2cdcfcb1c74c63b25a3a53f8b1b62e57e1e036aa7c48e0b0821caf129"
PARENT_RECIPE_DIGESTS = {
    "00e79140b10817b38e24999592df99ef6a4477ede731b42858847d3cbb7748a2",  # reference JSON
    "bb8af19ca63df76515f2fc4e23ff0070631e5937cee708b7180a1346d67a5152",  # clean.recipe
}
PARENT_PANEL_DIGEST = "ae957bace967c5b575879d470919eb3198fa50611045524f5b34678273fa9f46"
B3_RECIPE_SHA256 = "e6f98207a9f42fa3a8e3fcb05062c40e4223829e337173da1331785879ec2069"
DEGRADATION_SHA256 = "201b6fd5b32860ee49ec98263cf132efbdaface1b5ee98d4a25fd6d2d74b8f9a"

RONBUN_ROOT = Path(__file__).resolve().parents[2]
RONBUN_TRACKED_RELPATHS = (
    "research/experiments/reproduce_survface_b3.py",
    "research/experiments/survface_b3_inputs.py",
    "research/experiments/survface_b3_metrics.py",
    "research/experiments/survface_b3_summary.py",
    "research/experiments/survface_b3_table.py",
    "research/experiments/survface_b3_provenance.py",
    "research/experiments/survface_b3_duplicates.py",
    "research/experiments/facex_clean_v3_transfer.py",
    "research/experiments/facex_direction_calibration.py",
    "research/experiments/facex_direction_study.py",
    "research/experiments/facex_inputs.py",
    "research/experiments/facex_workflow.py",
    "research/embeddings/pytorch/facex_backbone.py",
    "research/compression/profiles.py",
    "research/fiqa/cr_fiqa.py",
    "research/calibration/continuous.py",
    "research/calibration/conditional.py",
    "research/calibration/rejection.py",
    "research/evaluation/cluster_bootstrap.py",
    "research/evaluation/lfw_verification.py",
    "research/runtime/hashing.py",
    "research/runtime/storage.py",
    "notebooks/reproduction/03_survface_b3_fbcc.ipynb",
)

DEFAULT_INPUTS = Path(os.getenv("RONBUN_RESULTS_ROOT", "F:/ronbun_results/facex_workflow")) / "reproduction/survface_v1"
REFERENCE_EXPORT = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/"
                        "clean-v3-controls-s8972-v1/exports") / ARM / "adaface"
def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def normalized_b3_recipe(recipe: dict) -> dict:
    """Match the six integer-valued JSON fields in reference_recipe.json.

    Never use this representation for file seals or the full training plan UID.
    """
    if not isinstance(recipe, dict) or not isinstance(recipe.get("augmentation"), dict):
        raise ValueError("Missing B3 training recipe or augmentation")
    result = dict(recipe, augmentation=dict(recipe["augmentation"]))
    for key in ("scale", "l_a", "u_a", "lamda", "weight_decay", "rotation_degrees"):
        section = result["augmentation"] if key == "rotation_degrees" else result
        value = section.get(key)
        if type(value) is float and value.is_integer():
            section[key] = int(value)
        elif type(value) is not int:
            raise ValueError(f"Expected an integer-valued B3 recipe field: {key}")
    return result


def model_contract(meta):
    keys = ("status", "role", "head", "arm", "epoch", "classes", "images", "feat_dim",
            "seed", "roles_sha256", "train_roster_sha256", "config")
    expected = ("completed", "calibration_study", "adaface", ARM, 10, 4255, 176205, 1024,
                8972, ROLES, ROSTER, ["resize_only", .0001, True])
    if tuple(meta.get(key) for key in keys) != expected:
        raise ValueError("Only the 4,255-ID AdaFace B3 E10 calibration lineage is accepted")


def check_export(export, digest):
    check(export / "export.json", digest)
    if (export / "COMPLETED").read_text(encoding="utf-8").strip() != digest:
        raise ValueError("The export completion seal does not match")
    model = read(export / "export.json")
    model_contract(model)
    check(export / "backbone.pt", model["weights_sha256"])
    return dict(model, path=str(export))


def _verify_parent_directory(parent_checkpoint: Path, expected_parent_sha: str, handoff: dict) -> None:
    parent_dir = parent_checkpoint.parent
    plan_file = parent_dir / "plan.json"
    summary_file = parent_dir / "summary.json"
    completed_file = parent_dir / "COMPLETED"
    if not handoff.get("parent_plan_sha256") or not handoff.get("parent_summary_sha256"):
        raise ValueError("Missing Parent plan or summary hash")
    if not (plan_file.is_file() and summary_file.is_file() and completed_file.is_file()):
        raise ValueError("Incomplete Parent provenance sidecars beside parent_checkpoint")
    check(plan_file, handoff["parent_plan_sha256"])
    check(summary_file, handoff["parent_summary_sha256"])
    check(summary_file, completed_file.read_text(encoding="utf-8").strip())
    parent_plan = read(plan_file)
    parent_summary = read(summary_file)
    check(plan_file, parent_summary["plan_sha256"])
    if (parent_plan.get("seed") != 8972
            or parent_plan.get("stage") != "parent" or parent_plan.get("parent_sha256") is not None
            or canonical_digest(parent_plan.get("recipe")) not in PARENT_RECIPE_DIGESTS
            or canonical_digest(parent_plan.get("monitor_inputs")) != PARENT_PANEL_DIGEST
            or parent_plan.get("initial_weights") != "random"
            or parent_summary.get("status") != "completed"
            or parent_summary.get("epoch") != 24
            or parent_summary.get("checkpoint") != parent_checkpoint.name
            or parent_summary.get("sha256") != expected_parent_sha
            or canonical_digest(parent_plan.get("implementation")) != IMPLEMENTATION_SHA256):
        raise ValueError("Parent provenance receipt does not match clean_v3 E24 contract")


def _check_start_receipt(folder, label, provenance):
    start_path = folder / "source_snapshot/start.json"
    check(start_path, provenance["start_receipt_sha256"])
    start = read(start_path)
    if (start["stage"] != label or start["git"] != provenance["git"]
            or start["runtime"] != provenance["runtime"] or start["scope"] != provenance["source_scope"]
            or start["keep_raw_results"] != provenance["keep_raw_results"]
            or start["parent_sha256"] != provenance.get("parent_sha256")):
        raise ValueError("Source snapshot provenance differs from start receipt")
    verify_sources(folder, start["git"], label)


def _verify_execution_sources(path, parent_ckpt, handoff):
    sources = handoff.get("execution_sources", {})
    receipts = {}
    if set(sources) - {"parent", "b3"} or (sources and handoff.get("run_id") != path.parent.parent.name):
        raise ValueError("Unexpected source stages or run ID")
    is_historical_parent = handoff["parent_sha256"] == PARENT
    for stage, root, filename in (
        ("parent", parent_ckpt.parent.parent, "parent_reproduction_provenance.json"),
        ("b3", path.parent, "provenance.json"),
    ):
        start = root / "source_snapshot/start.json"
        if stage == "parent" and not is_historical_parent:
            if "parent" not in sources:
                raise ValueError("New Parent handoff requires parent execution source receipt")
            if sources["parent"].get("provenance_sha256") is None:
                raise ValueError("New Parent handoff requires parent_reproduction_provenance.json")
        if stage not in sources:
            has_parent_prov = stage == "parent" and (root / filename).is_file()
            if start.is_file() or (root / "source_snapshot" / f"{stage}.zip").is_file() or has_parent_prov:
                raise ValueError("Handoff omitted execution source receipt")
            continue
        ref = sources[stage]
        check(start, ref["start_sha256"])
        source = read(start)
        if (source["stage"] != stage or source["scope"] != ref["scope"]
                or source["parent_sha256"] != (handoff["parent_sha256"] if stage == "b3" else None)):
            raise ValueError("Source snapshot stage mismatch")
        prov_file = root / filename
        if ref["provenance_sha256"] is not None:
            check(prov_file, ref["provenance_sha256"])
            prov = read(prov_file)
            _check_start_receipt(root, stage, prov)
            if stage == "parent" and (prov["parent_checkpoint_sha256"] != handoff["parent_sha256"]
                    or prov["parent_plan_sha256"] != handoff["parent_plan_sha256"]
                    or prov["parent_summary_sha256"] != handoff["parent_summary_sha256"]):
                raise ValueError("Parent execution provenance differs from handoff")
        elif prov_file.exists():
            raise ValueError("Missing source provenance hash")
        else:
            verify_sources(root, source["git"], stage)
        git = source["git"]
        receipts[stage] = dict(**ref, recorded_at_kst=git["recorded_at_kst"], commit_sha=git.get("commit_sha"),
                               branch=git.get("branch"), is_dirty=git.get("is_dirty"),
                               source_snapshot_sha256=git["snapshot"]["sha256"])
    return receipts


def read_handoff(path):
    path = Path(path).resolve()
    handoff = read(path)
    if handoff.get("schema") != "survface-b3-4255-handoff-v1":
        raise ValueError("Unrecognized FaceX-Zoo handoff schema")
    model_contract(handoff)
    if handoff["backbone"] != "export/backbone.pt" or handoff["export_manifest"] != "export/export.json":
        raise ValueError("Unexpected handoff layout")
    model = check_export(path.parent / "export", handoff["export_manifest_sha256"])
    if any(handoff[key] != model[key] for key in model if key != "path"):
        raise ValueError("Handoff fields do not match the sealed export")
    expected_mode = "historical" if model["parent_sha256"] == PARENT else "new"
    if handoff.get("parent_mode") != expected_mode:
        raise ValueError("Handoff parent_mode disagrees with Parent checkpoint digest")
    parent_ckpt = (path.parent / handoff["parent_checkpoint"]).resolve()
    check(parent_ckpt, model["parent_sha256"])
    _verify_parent_directory(parent_ckpt, model["parent_sha256"], handoff)
    training_sources = _verify_execution_sources(path, parent_ckpt, handoff)
    if handoff["training_plan"] != "training/plan.json":
        raise ValueError("Unexpected training plan path")
    checkpoint = Path(handoff["training_checkpoint"])
    if checkpoint.parts != ("training", "epoch_10.pt"):
        raise ValueError("Expected the training E10 checkpoint")
    check(path.parent / checkpoint, model["training_checkpoint_sha256"])
    plan = path.parent / "training/plan.json"
    check(plan, handoff["training_plan_file_sha256"])
    training = plan.parent
    progress_file = training / "progress.json"
    check(progress_file, (training / "COMPLETED").read_text(encoding="utf-8").strip())
    if handoff.get("training_progress") != "training/progress.json" or not handoff.get("training_progress_sha256"):
        raise ValueError("Missing training progress path or hash")
    check(progress_file, handoff["training_progress_sha256"])
    progress = read(progress_file)
    if (progress["plan_sha256"] != model["training_plan_sha256"]
            or progress["latest"] != dict(file="epoch_10.pt", sha256=model["training_checkpoint_sha256"])
            or progress["checkpoints"]["10"] != progress["latest"]
            or [entry["epoch"] for entry in progress["epochs"]] != list(range(1, 11))):
        raise ValueError("B3 E10 training completion mismatch")
    record = read(plan)
    plan_id = canonical_digest(record)
    if (plan_id != model["training_plan_sha256"]
            or record["parent_sha256"] != model["parent_sha256"]
            or record["cohort_sha256"] != ROSTER
            or record["recipe"]["epochs"] != 10 or record["arm"] != ARM
            or record["stage"] != "calibration_study" or record["head"] != "adaface"
            or record["roles_sha256"] != ROLES or record["seed"] != 8972
            or record["recipe"]["classes"] != 4255 or record["recipe"]["images"] != 176205
            or record.get("geometry") != "resize_only"
            or record.get("warmup_source") is not None):
        raise ValueError("B3 training receipt does not bind the expected parent and roster")
    if handoff.get("training_keep_raw_results") is not record.get("keep_raw_results"):
        raise ValueError("B3 retention policy differs from training receipt")
    if record.get("study_code_sha256") != B3_TRAINING_CODE_SHA256:
        raise ValueError("B3 training study_code_sha256 differs from the pinned contract")
    if canonical_digest(record.get("implementation")) != IMPLEMENTATION_SHA256:
        raise ValueError("B3 training implementation hashes differ from the pinned contract")
    if canonical_digest(normalized_b3_recipe(record.get("recipe"))) != B3_RECIPE_SHA256:
        raise ValueError("B3 training recipe differs from the pinned contract")
    if canonical_digest(record.get("degradation")) != DEGRADATION_SHA256:
        raise ValueError("B3 degradation policy differs from the pinned contract")
    if handoff.get("b3_training_code_sha256") != B3_TRAINING_CODE_SHA256:
        raise ValueError("Handoff b3_training_code_sha256 differs from the pinned contract")
    if handoff.get("export_code_sha256") != EXPORT_CODE_SHA256:
        raise ValueError("Handoff export_code_sha256 differs from the pinned contract")
    if handoff.get("implementation_sha256") != IMPLEMENTATION_SHA256:
        raise ValueError("Handoff implementation_sha256 differs from the pinned contract")
    prov_file = handoff.get("provenance_file")
    if prov_file not in (None, "provenance.json") or (path.parent / "provenance.json").is_file() != (prov_file is not None):
        raise ValueError("Missing or unexpected B3 provenance file")
    if prov_file is not None:
        prov_path = path.parent / prov_file
        if not handoff.get("provenance_file_sha256"):
            raise ValueError("Handoff provenance_file requires provenance_file_sha256")
        check(prov_path, handoff["provenance_file_sha256"])
        prov = read(prov_path)
        if ("snapshot" in prov.get("git", {}) and "b3" not in handoff.get("execution_sources", {})):
            raise ValueError("B3 snapshot missing from handoff")
        if (prov.get("parent_sha256") != model["parent_sha256"]
                or prov.get("training_checkpoint_sha256") != model["training_checkpoint_sha256"]
                or prov.get("training_plan_sha256") != model["training_plan_sha256"]
                or prov.get("keep_raw_results") != record["keep_raw_results"]
                or prov.get("export_code_sha256") != EXPORT_CODE_SHA256
                or prov.get("b3_training_code_sha256") != B3_TRAINING_CODE_SHA256
                or prov.get("weights_sha256") != model["weights_sha256"]):
            raise ValueError("Provenance file code or weight hashes differ from the pinned contract")
    run_id = path.parents[1].name if len(path.parents) >= 2 else path.parent.name
    return dict(
        model,
        run_id=run_id,
        handoff_sha256=sha(path),
        training_sources=training_sources,
        export_code_sha256=handoff["export_code_sha256"],
        b3_training_code_sha256=handoff["b3_training_code_sha256"],
        training_plan_file_sha256=handoff["training_plan_file_sha256"],
    )


def inputs(facex, data_root, folder):
    if not (facex / "fine-tune/modules/survface_clean_v3_controls.py").is_file():
        raise FileNotFoundError(f"FaceX-Zoo checkout is missing: {facex}")
    transfer.FACEX_SOURCE = facex / "fine-tune"
    meta, pop, ledger = portable.load_bundle(folder, data_root)
    verify_role_separation(pop)
    if pop.role.value_counts().to_dict() != EXPECTED or pop[pop.role.eq("test_gallery")].identity_id.nunique() != 3000:
        raise ValueError("Unexpected official gallery or probe population")
    return meta, folder, pop, ledger


def verify_role_separation(pop):
    train = pop[pop.fr_train.eq("1")]
    train_ids = set(train.source_identity_id)
    fit = set(pop.loc[pop.role.eq("calibration_fit"), "source_identity_id"])
    safety = set(pop.loc[pop.role.eq("calibration_safety"), "source_identity_id"])
    test_ids = set(pop.loc[pop.role.str.startswith("test_"), "source_identity_id"]) - {""}
    if fit & safety or train_ids & (fit | safety) or (train_ids | fit | safety) & test_ids:
        raise ValueError("Training, calibration-fit, safety or official test identities overlap")
    pq = pop.loc[pop.role.eq("pq_development")]
    if not pq.fr_train.eq("1").all() or not set(pq.source_identity_id) <= train_ids:
        raise ValueError("The frozen PQ codec-fit population is not train-only")
    train_roles = pop.role.isin(["pq_development", "calibration_gallery", "calibration_registered_probe"])
    if (not pop.fr_train.isin(["0", "1"]).all() or not train_roles.eq(pop.fr_train.eq("1")).all()
            or "" in train_ids | fit | safety or len(train) != 176205 or len(train_ids) != 4255
            or len(fit) != 744 or len(safety) != 320 or pq.source_identity_id.nunique() != 1255):
        raise ValueError("FR training and held-out roster differ from the 4,255/1,064 protocol")


def smoke(args, pop, ledger):
    if args.handoff:
        model = read_handoff(args.handoff)
    elif args.phase == "smoke-reference":
        export = args.reference_export
        model = check_export(export, (export / "COMPLETED").read_text(encoding="utf-8").strip())
        if model["weights_sha256"] != WEIGHTS or model["parent_sha256"] != PARENT:
            raise ValueError("The reference export is not the frozen historical B3")
    else:
        raise ValueError("CPU smoke requires a handoff or explicit smoke-reference")
    device = torch.device("cpu")
    torch.set_num_threads(2)
    feature = transfer.FaceXMobileFaceNet(1024).to(device).eval()
    feature.load_state_dict(torch.load(Path(model["path"]) / "backbone.pt", map_location="cpu", weights_only=True))
    # One codec-development sample; no official test scoring and no identifying output.
    idx = int(np.flatnonzero(pop.role.eq("pq_development").to_numpy())[0])
    raw = transfer.read_pixels(pop.image_path.iloc[idx], ledger[idx]["sha256"])
    image = cv2.resize(raw, (112, 112), interpolation=cv2.INTER_CUBIC)
    batch = torch.from_numpy(image.copy()).permute(2, 0, 1).unsqueeze(0).float()
    with torch.inference_mode():
        embedding = torch.nn.functional.normalize(feature((batch - 127.5) / 128.), dim=1)
    if tuple(embedding.shape) != (1, 1024) or not torch.isclose(embedding.norm(), torch.tensor(1.)):
        raise ValueError("Cross-repository backbone inference failed")
    print("PASS: sealed B3 export -> verified training-side sample -> normalized 1024D embedding (CPU)")


def _cleanup_pixel_cache(pixels: Path, quality: Path) -> list[str]:
    removed = []
    for file in (pixels, quality, pixels.parent / "receipt.json"):
        if file.exists():
            file.unlink()
            removed.append(file.name)
    for parent in (pixels.parent, pixels.parent.parent, pixels.parent.parent.parent):
        try:
            parent.rmdir()
        except OSError:
            break
    return removed


def _ronbun_tracked_files(repo_root: Path | None = None) -> list[Path]:
    root = Path(RONBUN_ROOT).resolve() if repo_root is None else Path(repo_root).resolve()
    return [root / rel for rel in RONBUN_TRACKED_RELPATHS]


def execute(args, model, meta, folder, pop, ledger):
    if not torch.cuda.is_available():
        raise RuntimeError("Full reference execution requires CUDA")
    if model != read_handoff(args.handoff):
        raise ValueError("Handoff changed after preflight")
    controls_file = Path(args.facex).resolve() / "fine-tune/modules/survface_clean_v3_controls.py"
    check(controls_file, B3_TRAINING_CODE_SHA256)
    keep_scores = bool(getattr(args, "keep_raw_results", False) or getattr(args, "keep_scores", False))
    keep_pixel_cache = bool(getattr(args, "keep_pixel_cache", False))
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 24 * 2**30:
        raise OSError("Need 24 GiB for verified pixels, codec training and scores")
    settings = [dict(family="origin"), *(dict(family="pq", m=m, nbits=8) for m in (32, 64))]
    cv2.setNumThreads(1)
    faiss.omp_set_num_threads(4)
    torch.set_num_threads(4)
    retention_policy = dict(
        keep_raw_results=keep_scores,
        keep_scores=keep_scores,
        keep_pixel_cache=keep_pixel_cache,
        preserved_artifacts=[
            "plan.json", "fixed.csv", "matched_fp.csv", "comparison.csv", "HOW_TO_READ.md",
            "codecs/", "summary/", "bundle_manifest.json", "source_snapshot/", "COMPLETED.json",
            *(["safety_and_test_scores.csv.gz"] if keep_scores else []),
            *(["scratch/pixels/"] if keep_pixel_cache else []),
        ],
        cleaned_before_completion=([] if keep_pixel_cache else ["scratch/pixels/survface_resize_only/{pixels.npy,quality.npy,receipt.json}"]),
    )
    ronbun_root = Path(RONBUN_ROOT).resolve()
    facex_root = Path(args.facex).resolve()
    provenance_env = dict(
        training_sources=model["training_sources"],
        runtime=collect_runtime_environment(
            seed=8972,
            batch_size=128,
            device=torch.cuda.get_device_name(0),
            settings=dict(
                input_mode=meta["mode"],
                pq_min_points=39,
                targets=list(TARGETS),
                compression=settings,
                no_direction_removal=True,
                no_origin_fallback=True,
                threshold_policy="empirical_safety",
                **retention_policy,
            ),
        ),
    )
    context = dict(
        run_id=model.get("run_id", out.name),
        model_id=f"{model['arm']}/{model['head']}/e{model['epoch']}/{model['weights_sha256'][:12]}",
        checkpoint_epoch=int(model["epoch"]),
        parent_sha256=model["parent_sha256"],
        b3_checkpoint_sha256=model["training_checkpoint_sha256"],
        b3_backbone_sha256=model["weights_sha256"],
        input_manifest_sha256=sha(folder / "manifest.json"),
        handoff_sha256=sha(args.handoff),
    )
    with artifact_lock(out), threadpool_limits(4):
        out.mkdir(exist_ok=False)
        provenance_env["git"] = dict(
            ronbun=capture_sources(ronbun_root, _ronbun_tracked_files(ronbun_root), out, "ronbun"),
            facex_zoo=capture_sources(facex_root, [controls_file], out, "facex_zoo"),
        )
        transfer.write_json(out / "plan.json", dict(
            schema="survface-b3-4255-fbcc-v1",
            model=model,
            handoff_sha256=context["handoff_sha256"],
            inputs_sha256=context["input_manifest_sha256"],
            input_mode=meta["mode"],
            keep_raw_results=keep_scores,
            keep_scores=keep_scores,
            keep_pixel_cache=keep_pixel_cache,
            retention_policy=retention_policy,
            device=torch.cuda.get_device_name(0),
            seed=8972,
            pq_min_points=39,
            targets=list(TARGETS),
            compression=settings,
            no_direction_removal=True,
            no_origin_fallback=True,
            threshold_policy="empirical_safety",
            code={Path(f).name: sha(Path(f)) for f in (__file__, sys.modules[scored.__module__].__file__,
                                                       transfer.__file__, calibration.__file__, portable.__file__)},
            provenance=provenance_env,
        ))
        print("Preparing hash-verified pixels and model-independent FIQA input", flush=True)
        pixels, quality, receipt = transfer.prepare_pixels("survface", "resize_only", pop, folder, ledger,
                                                           out / "scratch", None)
        expected_cache = out / "scratch/pixels/survface_resize_only"
        if (pixels.resolve() != expected_cache / "pixels.npy" or quality.resolve() != expected_cache / "quality.npy"
                or (expected_cache / "receipt.json").resolve() != expected_cache / "receipt.json"):
            raise ValueError("Pixel preparation returned paths outside this run")
        print("Extracting new 1024D B3 embeddings", flush=True)
        pixel_mmap = np.load(pixels, mmap_mode="r", allow_pickle=False)
        try:
            x = transfer.infer(transfer.load_new_backbone(model), pixel_mmap)
        finally:
            if getattr(pixel_mmap, "_mmap", None) is not None:
                pixel_mmap._mmap.close()
        q = np.load(quality, allow_pickle=False)
        codecs = transfer.fit_codecs(x[pop.role.eq("pq_development").to_numpy()], settings, out / "codecs",
                                     seed=8972, min_points=39)
        fixed, matched, details, threshold_models = [], [], [], []
        origin_cal = None
        for profile, (family, codec, _) in sorted(codecs.items(), key=lambda p: p[1][0] != "origin"):
            print(f"Scoring {profile}", flush=True)
            cal, test = (scored(pop, x, q, codec, k) for k in ("cal", "test"))
            if int(test.is_mated.sum()) != 60423 or len(test) != 182159:
                raise ValueError("Official test denominators changed")
            if family == "origin":
                origin_cal = cal
            a, b, d, t_models = evaluate_with_models(
                cal, test, "cosine" if codec is None else "negative_squared_l2_adc", profile, origin_cal,
                include_details=keep_scores,
            )
            fixed += a
            matched += b
            threshold_models += t_models
            if keep_scores:
                details += d
        table = collect_table(fixed, matched, context=context)
        bundle_info = write_summary_bundle(
            out,
            table,
            fixed=fixed,
            matched=matched,
            context=context,
            retention_policy=retention_policy,
            provenance=provenance_env,
            codecs={k: v[2] for k, v in codecs.items()},
            threshold_models=threshold_models,
            completed_tasks=len(codecs) * len(TARGETS),
            incomplete_tasks=0,
        )
        names = ["HOW_TO_READ.md", "comparison.csv", "plan.json", "fixed.csv", "matched_fp.csv", "bundle_manifest.json"]
        if keep_scores:
            pd.concat(details, ignore_index=True).to_csv(
                out / "safety_and_test_scores.csv.gz", index=False, float_format="%.17g"
            )
            names.append("safety_and_test_scores.csv.gz")
        file_digests = {n: sha(out / n) for n in names}
        file_digests.update(bundle_info["files"])
        verify_summary_bundle(out, context=context)
        verify_sources(out, provenance_env["git"]["ronbun"], "ronbun", live_repo=ronbun_root)
        verify_sources(out, provenance_env["git"]["facex_zoo"], "facex_zoo", live_repo=facex_root)
        if sha(args.handoff) != context["handoff_sha256"] or sha(folder / "manifest.json") != context["input_manifest_sha256"]:
            raise ValueError("Handoff or input manifest changed during execution")
        if not keep_pixel_cache:
            _cleanup_pixel_cache(pixels, quality)
        if any(p.is_file() != keep_pixel_cache for p in (pixels, quality, pixels.parent / "receipt.json")):
            raise OSError("Pixel cache cleanup or retention failed")
        transfer.write_json(out / "COMPLETED.json", dict(
            rows=len(table),
            files=file_digests,
            summary_bytes=bundle_info["bytes_by_file"],
            approximate_summary_tokens=bundle_info["approximate_summary_tokens"],
            recommended_upload_order=bundle_info["recommended_upload_order"],
            token_estimate="UTF-8 bytes // 3 per file",
            retention_policy=retention_policy,
            codecs={k: v[2] for k, v in codecs.items()},
            pixel_receipt=receipt,
            empirical_only=True,
        ))


def verify_result(out, handoff, inputs_dir):
    """Bind an existing result to this notebook's handoff and input manifest."""
    model = read_handoff(handoff)
    plan = read(Path(out) / "plan.json")
    if (model["handoff_sha256"] != plan["handoff_sha256"]
            or sha(Path(inputs_dir) / "manifest.json") != plan["inputs_sha256"]
            or any(plan["model"].get(k) != v for k, v in model.items() if k != "path")):
        raise ValueError("Existing result does not match the selected handoff and inputs")
    folder = Path(inputs_dir)
    portable.check(folder / "manifest.json", (folder / "COMPLETED").read_text(encoding="utf-8").strip())
    manifest = read(folder / "manifest.json")
    if manifest.get("status") != "completed" or manifest.get("mode") != plan["input_mode"]:
        raise ValueError("Result input mode or completion status differs")
    for name in portable.FILES:
        portable.check(folder / name, manifest["files"][name])
    return verify_summary_bundle(out, require_completed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=("plan", "smoke", "smoke-reference", "run", "migrate", "generate", "verify-images", "verify-result", "duplicate-analysis"),
    )
    parser.add_argument("--facex", type=Path, default=Path("F:/FaceX-Zoo"))
    parser.add_argument("--data-root", type=Path, default=Path(os.getenv("FACE_DATASET_ROOT", "F:/face_datasets")))
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--quality-cache", type=Path)
    parser.add_argument("--fiqa-checkpoint", type=Path)
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-export", type=Path, default=REFERENCE_EXPORT)
    parser.add_argument("--keep-raw-results", action="store_true")
    parser.add_argument("--keep-scores", action="store_true")
    parser.add_argument("--keep-pixel-cache", action="store_true")
    parser.add_argument("--progress-every", type=int, default=5000)
    parser.add_argument("--max-errors", type=int, default=100)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--check-decode", action="store_true")
    parser.add_argument("--pq32-dir", type=Path)
    parser.add_argument("--pq64-dir", type=Path)
    args = parser.parse_args()
    if args.phase == "verify-images":
        summary = portable.verify_all_images(
            args.input_dir.resolve(),
            args.data_root.resolve(),
            progress_every=args.progress_every,
            max_errors=args.max_errors,
            report_path=args.report_out,
            check_decode=args.check_decode,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary["status"] != "passed":
            raise SystemExit(1)
        return
    if args.phase == "duplicate-analysis":
        from research.experiments.survface_b3_duplicates import run_historical_sensitivity
        if not (args.pq32_dir and args.pq64_dir and args.output):
            parser.error("duplicate-analysis requires --pq32-dir, --pq64-dir, and --output")
        out_dir = run_historical_sensitivity(
            args.input_dir.resolve(),
            args.pq32_dir.resolve(),
            args.pq64_dir.resolve(),
            args.output.resolve(),
            data_root=args.data_root.resolve(),
        )
        print("Duplicate sensitivity analysis completed:", out_dir)
        return
    if args.phase == "verify-result":
        if not (args.output and args.handoff):
            parser.error("verify-result requires --output and --handoff")
        verified = verify_result(args.output, args.handoff, args.input_dir)
        print(json.dumps(verified, ensure_ascii=False, indent=2))
        return
    if args.phase == "run" and (not args.handoff or not args.output):
        parser.error("Fresh evaluation requires both --handoff and --output")
    if args.phase in ("migrate", "generate"):
        portable.prepare_bundle(args.input_dir.resolve(), args.data_root, args.phase,
                                cache=args.quality_cache, checkpoint=args.fiqa_checkpoint)
        return
    if args.phase == "smoke" and not args.handoff:
        parser.error("Use --handoff or explicitly choose smoke-reference")
    if args.phase == "smoke-reference" and args.handoff:
        parser.error("Reference smoke and new handoff are mutually exclusive")
    meta, folder, pop, ledger = inputs(args.facex.resolve(), args.data_root.resolve(), args.input_dir.resolve())
    model = read_handoff(args.handoff) if args.handoff and args.phase != "smoke" else None
    if args.phase == "plan":
        print(json.dumps(dict(cohorts=EXPECTED, identities=dict(train=4255, fit=744, safety=320),
                              handoff_verified=bool(model), fresh_embeddings_extracted=False,
                              target_fpir=list(reversed(TARGETS)), modes=["A_matched_fp_diagnostic", "B_frozen"]), indent=2))
    elif args.phase in ("smoke", "smoke-reference"):
        smoke(args, pop, ledger)
    else:
        execute(args, model, meta, folder, pop, ledger)


if __name__ == "__main__":
    main()
