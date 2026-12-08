"""Register an explicit completed FaceX selection and create its experiment config."""
import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from research.embeddings.facex_zoo import _read_validated_export, register_facex_export
from research.experiments.facex_workflow import (
    _config, _models, evaluation_datasets, inventory_pair_transfer_eligible, validate_model_scope,
)
from research.protocols.facex_handoff import calibration_is_fr_seen
from research.runtime.hashing import sha256_file
from research.runtime.storage import artifact_lock


def completed_inventory_rows(inventory):
    """Return the completed exports only when they cover the selected rows exactly once."""
    if (inventory.get("schema") not in ("facex-model-inventory-v1", "facex-model-inventory-v2")
            or inventory.get("status") != "completed"):
        raise ValueError("A completed FaceX model inventory is required")
    rows = inventory.get("models")
    selection = inventory.get("selection")
    planned = selection.get("rows") if isinstance(selection, dict) else None
    if not isinstance(rows, list) or not isinstance(planned, list) or not rows or len(rows) != len(planned):
        raise ValueError("Empty or partial model inventory")
    if any(not isinstance(row, dict) or not isinstance(row.get("run_id"), str) or not row["run_id"]
           for row in (*planned, *rows)):
        raise ValueError("Inventory rows must identify their selected run")
    expected = {row["run_id"]: row for row in planned}
    actual_ids = {row["run_id"] for row in rows}
    if len(expected) != len(planned) or len(actual_ids) != len(rows) or actual_ids != expected.keys():
        raise ValueError("Duplicate or unplanned model in inventory")
    for row in rows:
        if row.get("completed") is not True or any(row.get(k) != v for k, v in expected[row["run_id"]].items()):
            raise ValueError("Incomplete model or inventory differs from the selected plan")
    return rows


def write_inventory_config(inventory_path, baseline_yaml, registry, output, *, purpose="local_protocol_baseline",
                           origin_only=True, include_pair_benchmarks=False):
    if type(origin_only) is not bool:
        raise ValueError("origin_only must be a boolean")
    if type(include_pair_benchmarks) is not bool:
        raise ValueError("include_pair_benchmarks must be a boolean")
    if include_pair_benchmarks and (purpose != "local_protocol_baseline" or origin_only):
        raise ValueError("Pair benchmarks require purpose='local_protocol_baseline' and origin_only=False")
    inventory_path = Path(inventory_path).resolve()
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory.get("schema") == "facex-clean-inventory-v1":
        return _write_clean_inventory(inventory_path, inventory, baseline_yaml, registry, output,
                                      purpose, origin_only, include_pair_benchmarks)
    rows = completed_inventory_rows(inventory)
    if purpose not in ("local_protocol_baseline", "paper_baseline", "diagnostic_control", "legacy_local_control"):
        raise ValueError("This importer cannot certify exact UCFace reproduction")
    if purpose == "paper_baseline" and not origin_only:
        raise ValueError(
            "paper_baseline uses full 5,319-ID SurvFace training (calibration_unseen_in_fr=False); "
            "run with origin_only=True for UCFace Table I Origin comparison, and keep FR-unseen "
            "calibration studies on local_protocol_baseline"
        )
    legacy = inventory["schema"] == "facex-model-inventory-v1"
    if legacy:
        if purpose != "legacy_local_control":
            raise ValueError("Legacy inventory requires purpose='legacy_local_control'; it is not a verified UCFace baseline")
        scope = dict(purpose=purpose, exact_ucface_reproduction=False, origin_comparison_required=True)
    else:
        selection = inventory["selection"]
        scope = selection.get("reproduction_scope", {})
        if (selection.get("schema") != "facex-selection-v2" or purpose == "legacy_local_control"
                or selection.get("purpose") != purpose or scope.get("purpose") != purpose
                or scope.get("exact_ucface_reproduction") is not False
                or scope.get("origin_comparison_required") is not True):
            raise ValueError("Inventory purpose/claim differs; UCFace reproduction is not certified")
    datasets = []
    pair_candidates = {} if include_pair_benchmarks else None
    paper_survface = False
    # Validate every entry before registering any model.
    for row in rows:
        if row["recipe"] == "arcface_continuous_margin" and purpose in ("local_protocol_baseline", "paper_baseline"):
            raise ValueError("continuous_margin must remain a diagnostic control")
        parent_control = purpose == "diagnostic_control" and scope.get("parent_binding")
        if row["recipe"] in ("full_fr_resize_only", "full_fr_pfld_five_point_alignment") and purpose != "paper_baseline" and not parent_control:
            raise ValueError("Full 5,319-ID SurvFace recipes require purpose='paper_baseline'")
        if row["recipe"] in ("full_fr_resize_only", "full_fr_pfld_five_point_alignment") and not origin_only:
            raise ValueError("Full-FR SurvFace has calibration_unseen_in_fr=False; require origin_only=True")
        if sha256_file(row["export"]) != row["sha256"]:
            raise ValueError("Incomplete or modified model export")
        path, meta, state_dict = _read_validated_export(row["export"])
        ds = row["training_dataset"]
        if (ds != row["dataset"] or ds != meta["dataset"] or row["head"] != meta["head"]
                or row["seed"] != meta["seed"] or row["source_sha256"] != meta["source_sha256"]
                or row["evaluation_datasets"] != [ds] or ds not in ("scface", "tinyface", "survface")):
            raise ValueError("Inventory lineage or evaluation scope differs")
        source = meta.get("source_config", {})
        output_name = Path(output).name.lower()
        ft_control_scope = scope.get("finetune_control") if isinstance(scope, dict) else None
        ft_schema_scope = ft_control_scope.get("schema") if isinstance(ft_control_scope, dict) else None
        if "finetune_detach_margin" in output_name:
            if ft_schema_scope != "facex-finetune-detach-margin-control-v1":
                raise ValueError(
                    "finetune_detach_margin output config requires an inventory with finetune_detach_margin_control provenance"
                )
        elif "finetune_wd_zero_freeze_bias" in output_name:
            if ft_schema_scope != "facex-finetune-wd-zero-freeze-bias-control-v1":
                raise ValueError(
                    "finetune_wd_zero_freeze_bias output config requires an inventory with finetune_wd_zero_freeze_bias_control provenance"
                )
        elif "finetune_wd_zero" in output_name and ft_schema_scope != "facex-finetune-weight-decay-control-v1":
            raise ValueError("finetune_wd_zero output config requires an inventory with finetune_control (training.weight_decay=0.0)")
        elif "finetune_output_bn" in output_name and ft_schema_scope != "facex-finetune-output-bn-control-v1":
            raise ValueError("finetune_output_bn output config requires an inventory with finetune_output_bn_control provenance")
        if parent_control:
            binding = scope["parent_binding"]
            actual_binding = meta.get("execution_settings", {}).get("campaign", {}).get("parent_binding")
            ft_control = scope.get("finetune_control")
            actual_ft_control = meta.get("execution_settings", {}).get("campaign", {}).get("finetune_control")
            expected_wd = 0.0001
            exec_heads_all = meta.get("execution_settings", {}).get("heads")
            exec_mag = exec_heads_all.get("magface") if isinstance(exec_heads_all, dict) else None
            has_detach = (
                source.get("head", {}).get("detach_margin_norm") is True
                or (isinstance(exec_mag, dict) and exec_mag.get("detach_margin_norm") is True)
            )
            if bool(ft_control) != bool(actual_ft_control):
                raise ValueError("Fine-tune control provenance differs")
            if ft_control:
                if (
                    ft_control != actual_ft_control
                    or ft_control.get("purpose") != "diagnostic_control"
                    or (ft_control.get("parent_sha256") and ft_control.get("parent_sha256") != binding.get("sha256"))
                    or (ft_control.get("reference_sha256") and ft_control.get("reference_sha256") == row.get("source_sha256"))
                ):
                    raise ValueError("Fine-tune control provenance differs")
                schema = ft_control.get("schema")
                exec_training = meta.get("execution_settings", {}).get("training", {})
                source_training = source.get("training", {})
                if schema != "facex-finetune-detach-margin-control-v1" and has_detach:
                    raise ValueError("Non-detach-margin control export must not enable heads.magface.detach_margin_norm")
                if schema == "facex-finetune-weight-decay-control-v1":
                    if (
                        ft_control.get("changed_parameter") != "training.weight_decay"
                        or ft_control.get("reference_value") != 0.0001
                        or ft_control.get("control_value") != 0.0
                    ):
                        raise ValueError("Fine-tune control provenance differs")
                    expected_wd = 0.0
                    exec_wd = exec_training.get("weight_decay")
                    if exec_wd is not None and float(exec_wd) != 0.0:
                        raise ValueError("Fine-tune control execution_settings weight_decay must be 0.0")
                    if (
                        exec_training.get("output_bn_freeze_bias") is True
                        or exec_training.get("output_bn_weight_decay") is not None
                        or source_training.get("output_bn_freeze_bias") is True
                        or source_training.get("output_bn_weight_decay") is not None
                    ):
                        raise ValueError("WD=0 control export must not enable output_bn_freeze_bias or output_bn_weight_decay")
                elif schema == "facex-finetune-output-bn-control-v1":
                    import torch
                    if (
                        ft_control.get("changed_parameter") != "training.output_bn_freeze_bias+output_bn_weight_decay"
                        or ft_control.get("reference_value") != {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "output_bn_weight_decay": None}
                        or ft_control.get("control_value") != {"weight_decay": 0.0001, "output_bn_freeze_bias": True, "output_bn_weight_decay": 0.0}
                    ):
                        raise ValueError("Fine-tune control provenance differs")
                    if (
                        (exec_training.get("weight_decay") is not None and float(exec_training.get("weight_decay")) != 0.0001)
                        or exec_training.get("output_bn_freeze_bias") is not True
                        or exec_training.get("output_bn_weight_decay") is None
                        or float(exec_training.get("output_bn_weight_decay")) != 0.0
                        or source_training.get("output_bn_freeze_bias") is not True
                        or source_training.get("output_bn_weight_decay") != 0.0
                    ):
                        raise ValueError("Output BN control export requires weight_decay=0.0001, output_bn_freeze_bias=True, and output_bn_weight_decay=0.0")
                    bn_bias = state_dict.get("bn.bias")
                    if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
                        raise ValueError("Output BN control export must retain bn.bias frozen at exact zero")
                elif schema == "facex-finetune-wd-zero-freeze-bias-control-v1":
                    import torch
                    if (
                        ft_control.get("changed_parameter") != "training.weight_decay+output_bn_freeze_bias"
                        or ft_control.get("reference_value") != {"weight_decay": 0.0001, "output_bn_freeze_bias": False}
                        or ft_control.get("control_value") != {"weight_decay": 0.0, "output_bn_freeze_bias": True}
                    ):
                        raise ValueError("Fine-tune control provenance differs")
                    expected_wd = 0.0
                    exec_wd = exec_training.get("weight_decay")
                    if (
                        (exec_wd is not None and float(exec_wd) != 0.0)
                        or exec_training.get("output_bn_freeze_bias") is not True
                        or exec_training.get("output_bn_weight_decay") is not None
                        or source_training.get("output_bn_freeze_bias") is not True
                        or source_training.get("output_bn_weight_decay") is not None
                    ):
                        raise ValueError(
                            "WD=0 + freeze-bias control export requires weight_decay=0.0, output_bn_freeze_bias=True, and output_bn_weight_decay=None"
                        )
                    bn_bias = state_dict.get("bn.bias")
                    if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
                        raise ValueError("WD=0 + freeze-bias control export must retain bn.bias frozen at exact zero")
                elif schema == "facex-finetune-detach-margin-control-v1":
                    import torch
                    if (
                        ft_control.get("changed_parameter")
                        != "training.weight_decay+output_bn_freeze_bias+heads.magface.detach_margin_norm"
                        or ft_control.get("reference_value")
                        != {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "detach_margin_norm": False}
                        or ft_control.get("control_value")
                        != {"weight_decay": 0.0, "output_bn_freeze_bias": True, "detach_margin_norm": True}
                    ):
                        raise ValueError("Fine-tune control provenance differs")
                    expected_wd = 0.0
                    exec_wd = exec_training.get("weight_decay")
                    if (
                        (exec_wd is not None and float(exec_wd) != 0.0)
                        or exec_training.get("output_bn_freeze_bias") is not True
                        or exec_training.get("output_bn_weight_decay") is not None
                        or source_training.get("output_bn_freeze_bias") is not True
                        or source_training.get("output_bn_weight_decay") is not None
                        or source.get("head", {}).get("detach_margin_norm") is not True
                        or (isinstance(exec_heads_all, dict) and (not isinstance(exec_mag, dict) or exec_mag.get("detach_margin_norm") is not True))
                    ):
                        raise ValueError(
                            "Detach-margin control export requires weight_decay=0.0, output_bn_freeze_bias=True, output_bn_weight_decay=None, and detach_margin_norm=True"
                        )
                    bn_bias = state_dict.get("bn.bias")
                    if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
                        raise ValueError("Detach-margin control export must retain bn.bias frozen at exact zero")
                else:
                    raise ValueError("Fine-tune control provenance differs")
            else:
                source_training = source.get("training", {})
                if source_training.get("output_bn_freeze_bias") is True or source_training.get("output_bn_weight_decay") is not None or has_detach:
                    raise ValueError("Fine-tune control provenance differs")
            if (binding != actual_binding or source.get("parent_hash") != binding.get("sha256")
                    or meta.get("parent_hash") != binding.get("sha256")
                    or source.get("training", {}).get("weight_decay") != expected_wd):
                raise ValueError("Parent control lineage or unchanged fine-tune regularization differs")
            if row["recipe"] in ("full_fr_resize_only", "full_fr_pfld_five_point_alignment") and scope.get("calibration_unseen_in_fr") is not False:
                raise ValueError("Full-FR Parent control must declare calibration_unseen_in_fr=False")
        if (row["head"] == "arcface" and purpose in ("local_protocol_baseline", "paper_baseline")
                and source.get("head", {}).get("margin_am") != 0):
            raise ValueError("Baseline export must retain ArcFace margin_am=0")
        if ft_schema_scope != "facex-finetune-detach-margin-control-v1" and source.get("head", {}).get("detach_margin_norm") is True:
            raise ValueError("Non-detach-margin export must not enable heads.magface.detach_margin_norm")
        if not legacy:
            declared = scope.get("populations", {}).get(ds, {}).get("local_training", [])
            if (len(declared) != 2 or declared[0] != source.get("dataset", {}).get("num_classes")
                    or declared[1] != meta.get("protocol_record", {}).get("images")):
                raise ValueError("Inventory training population differs from the checkpoint")
        if ds == "survface" and calibration_is_fr_seen(meta.get("protocol_record")):
            paper_survface = True
        if pair_candidates is not None and ds == "survface":
            pair_candidates[row["run_id"]] = meta
        if meta.get("input_geometry"):
            geometry = meta["input_geometry"]
            local = (path.parent / geometry["file"]).resolve()
            if not local.is_relative_to(path.parent.resolve()) or sha256_file(local) != geometry["sha256"]:
                raise ValueError("Geometry is outside the export or has changed")
        if ds not in datasets:
            datasets.append(ds)
    if paper_survface and not origin_only:
        raise ValueError("Full-FR SurvFace has calibration_unseen_in_fr=False; require origin_only=True")
    return _publish_config(inventory_path, rows, datasets, paper_survface, scope, baseline_yaml, registry, output,
                           origin_only, pair_candidates=pair_candidates)


def _write_clean_inventory(path, inventory, baseline_yaml, registry, output, purpose, origin_only, include_pair_benchmarks):
    protocol_scope = inventory["protocol_scope"]
    paper = protocol_scope == "paper_table1"
    if (protocol_scope not in {"paper_table1", "calibration_study"}
            or inventory.get("origin_only") is not paper
            or purpose != ("paper_baseline" if paper else "local_protocol_baseline")
            or paper and not origin_only):
        raise ValueError("Clean inventory purpose or origin_only differs from its scope")
    summary = path.parent / "summary.json"
    digest = sha256_file(summary)
    if (inventory["report_sha256"] != digest or (path.parent / "COMPLETED").read_text().strip() != digest):
        raise ValueError("Clean inventory requires a verified completed report")
    report = json.loads(summary.read_bytes())
    declared = [dict(dataset=row["dataset"], head=row["head"], **row["export"])
                for row in report["records"] if row["status"] == "completed" and row.get("export")]
    if (report["status"] != "completed" or report["protocol_scope"] != protocol_scope
            or report["matrix_status"] != inventory["matrix_status"] or declared != inventory["models"]
            or not declared or len({row["run_id"] for row in declared}) != len(declared)
            or len({row["parent_sha256"] for row in declared}) != 1):
        raise ValueError("Clean inventory does not match the selected report")
    rows, datasets = [], []
    pair_candidates = {} if include_pair_benchmarks else None
    for row in declared:
        checkpoint, meta, _ = _read_validated_export(row["path"])
        if (meta.get("schema") != "facex-clean-export-v1" or meta.get("protocol_scope") != protocol_scope
                or any(meta.get(key) != row[key] for key in (
                    "dataset", "head", "sha256", "source_sha256", "parent_sha256", "seed", "run_id", "origin_only"
                ))):
            raise ValueError("Clean export differs from its inventory row")
        if geometry := meta.get("input_geometry"):
            if geometry.get("file") != "affine.csv" or sha256_file(checkpoint.parent / "affine.csv") != geometry["sha256"]:
                raise ValueError("Clean export alignment package differs")
        dataset = row["dataset"]
        if pair_candidates is not None and dataset == "survface":
            pair_candidates[row["run_id"]] = meta
        if dataset not in datasets:
            datasets.append(dataset)
        rows.append({**row, "export": str(checkpoint), "training_dataset": dataset, "evaluation_datasets": [dataset]})
    scope = dict(purpose=purpose, protocol_scope=protocol_scope, exact_ucface_reproduction=False,
                 origin_comparison_required=True, matrix_status=report["matrix_status"])
    return _publish_config(path, rows, datasets, paper and "survface" in datasets,
                           scope, baseline_yaml, registry, output, origin_only, pair_candidates=pair_candidates)


def _publish_config(inventory_path, rows, datasets, paper_survface, scope, baseline_yaml, registry, output, origin_only,
                    *, pair_candidates=None):
    cfg = copy.deepcopy(_config(baseline_yaml))
    models = {}
    if paper_survface:
        candidate_handoff = Path(cfg["handoff"]).resolve().parent.parent / "paper_baseline_v1/handoff.json"
        if not candidate_handoff.is_file():
            candidate_handoff = Path("F:/face_datasets/protocols/paper_baseline_v1/handoff.json")
        if candidate_handoff.is_file():
            cfg["handoff"] = str(candidate_handoff)
    cfg.update(models=models, datasets=datasets,
               study={"stage": "baseline"},
               model_scope=copy.deepcopy(scope),
               model_inventory=dict(path=str(inventory_path), sha256=sha256_file(inventory_path)))
    # Establish uncompressed FR performance before spending time on PCA/PQ.
    # Existing experiment YAMLs/results are never edited by this generator.
    if origin_only:
        cfg["compression"] = {ds: [{"family": "origin"}] for ds in datasets}
    cfg["model_scope"]["evaluation_phase"] = "origin_reference" if origin_only else "compression_and_calibration"
    from research.protocols.facex_handoff import load_handoff
    handoff = load_handoff(cfg["handoff"])
    if pair_candidates is not None:
        pairs = ("lfw", "rfw")
        bound = handoff.get("survface", (None, None))
        transfer_runs = {run for run, meta in pair_candidates.items() if inventory_pair_transfer_eligible(meta, *bound)}
        if not transfer_runs or not set(pairs) <= cfg.get("pairs", {}).keys():
            raise ValueError("Pair benchmarks require at least one FR-unseen resize_only SurvFace model and both pair protocols")
        cfg["datasets"] = [*datasets, *pairs]
        cfg["model_scope"].update(include_pair_benchmarks=True, calibration_unseen_in_fr=True)
        rows = [{**row, "evaluation_datasets": ["survface", *pairs]} if row["run_id"] in transfer_runs else row
                for row in rows]
    for row in rows:
        dataset = row["training_dataset"]
        if dataset in handoff:
            validate_model_scope(cfg, dataset, evaluation_datasets(row), *handoff[dataset])
    for row in rows:
        spec = register_facex_export(row["export"], registry)
        models[row["run_id"]] = dict(spec=str(Path(spec).resolve()), training_dataset=row["training_dataset"],
                                    evaluation_datasets=row["evaluation_datasets"])
    # Same dataset/protocol checks as 02, before publishing a usable config.
    _models(cfg, handoff)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    with artifact_lock(output):
        if output.exists():
            if output.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Different experiment config exists: {output}")
        else:
            with TemporaryDirectory(dir=output.parent) as temp:
                pending = Path(temp) / output.name
                pending.write_text(content, encoding="utf-8")
                pending.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--purpose", choices=("local_protocol_baseline", "paper_baseline", "diagnostic_control", "legacy_local_control"),
                        default="local_protocol_baseline")
    parser.add_argument("--with-compression", action="store_true", help="Keep baseline YAML compression profiles after reviewing Origin results")
    parser.add_argument("--include-pair-benchmarks", action="store_true",
                        help="Add LFW/RFW for eligible SurvFace models with --with-compression")
    args = parser.parse_args()
    print(write_inventory_config(args.inventory, args.baseline, args.registry, args.output, purpose=args.purpose,
                                 origin_only=not args.with_compression, include_pair_benchmarks=args.include_pair_benchmarks))


if __name__ == "__main__":
    main()
