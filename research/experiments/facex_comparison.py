"""Within-run contrasts for the control study. Rates are fractions; deltas are percentage points."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import yaml

# UCFace (IEEE TIFS 2024, Table I / Supplement Table XIII) MobileFaceNet 1024D VGGFace2 baseline (5-run mean, %).
UCFACE_TABLE_I_REFERENCE = {
    "cosface": {
        "tinyface": {False: 73.16, True: 67.05},
        "scface": {"1": 83.30, "2": 97.30, "3": 96.90, "all": 92.50},
        "survface": {0.20: 28.51, 0.10: 23.53, 0.05: 19.33, 0.01: 13.15},
    },
    "arcface": {
        "tinyface": {False: 73.39, True: 67.36},
        "scface": {"1": 83.60, "2": 97.15, "3": 96.80, "all": 92.52},
        "survface": {0.20: 26.73, 0.10: 21.80, 0.05: 18.84, 0.01: 12.21},
    },
    "magface": {
        "tinyface": {False: 73.33, True: 67.52},
        "scface": {"1": 86.55, "2": 97.35, "3": 97.50, "all": 93.80},
        "survface": {0.20: 29.85, 0.10: 24.80, 0.05: 19.01, 0.01: 13.87},
    },
    "adaface": {
        "tinyface": {False: 73.16, True: 67.32},
        "scface": {"1": 85.80, "2": 97.35, "3": 97.50, "all": 93.55},
        "survface": {0.20: 29.10, 0.10: 24.15, 0.05: 19.44, 0.01: 13.42},
    },
}


def _loss_from_alias(alias: str, uid: str = "") -> str:
    for h in ("arcface", "cosface", "magface", "adaface"):
        if h in str(alias).lower() or str(uid).lower().startswith(h):
            return h
    return ""


def verify_alignment_ranks(input_index):
    """Check native-cohort Rank-1 for the two released single-seed checkpoints."""
    from threadpoolctl import threadpool_limits
    from research.experiments.facex_inputs import read_inputs
    from research.experiments.facex_workflow import evaluate_rank
    from research.runtime.hashing import sha256_file

    expected = {"arcface-17aec48d7fb653e5ee0b": ("scface", {False: (1020, 1200)}),
                "arcface-d9e71f85b07b1e7540f4": ("tinyface", {False: (2297, 3728), True: (2071, 3728)})}
    index = json.loads(Path(input_index).read_text(encoding="utf-8"))
    verified = {}
    for job, entry in index["inputs"].items():
        alias, dataset = job.split("/")
        uid = index["identity"]["models"][alias]
        if uid not in expected:
            continue
        native, counts = expected[uid]
        if dataset != native:
            raise ValueError(f"Alignment control {alias} cannot be evaluated on {dataset}")
        folder = Path(entry["path"])
        manifest = folder / "manifest.json"
        if sha256_file(manifest) != entry["manifest_sha256"]:
            raise ValueError("Alignment control input no longer matches the index")
        _, population, vectors, _, _ = read_inputs(folder, expected_uid=uid,
            expected_population_hash=index["identity"]["populations"][dataset])
        with threadpool_limits(limits=2):
            scores, _, _ = evaluate_rank(population, vectors, {"origin_1024": ("origin", None, {"payload_bytes": 4096})}, dataset)
        rows = scores.loc[scores["rank"].eq(1) & scores.distance.eq("all")]
        actual = {r.distractors: (r.success_count, r.probe_count) for r in rows.itertuples()}
        if actual != counts:
            raise ValueError(f"{dataset} control differs from the original diagnostic: {actual} vs {counts}")
        verified[alias] = actual
    return verified


def write_survface_config(baseline_yaml, control_export, registry, output):
    """Register a completed control and select the matching baseline under identical evaluation settings."""
    from research.embeddings.facex_zoo import _read_validated_export, register_facex_export
    from research.embeddings.manifests import read_model_spec
    from research.experiments.facex_workflow import _config
    from research.runtime.storage import artifact_lock

    cfg = _config(baseline_yaml)
    alias = "survface_arcface_s8972"
    baseline = cfg["models"][alias]
    spec = read_model_spec(Path(cfg["project_root"]) / baseline["spec"])
    _, reference, _ = _read_validated_export(spec.checkpoint.path)
    _, control, _ = _read_validated_export(control_export)
    if (control["head"] != "arcface" or control["dataset"] != "survface" or control["seed"] != 8972
            or any(control[k] != reference[k] for k in ("head", "dataset", "seed", "parent_hash", "epochs",
                                                         "preprocessing", "protocol_record"))
            or reference["source_config"]["head"]["margin_am"] != 0):
        raise ValueError("Control model or reference lineage differs")
    trained = control["source_config"]["head"]
    expected_margin = 1 - math.cos(0.6)
    if (trained["margin_arc"] != 0.6 or trained["margin_am"] != round(expected_margin, 4)
            or control["execution_settings"]["heads"]["arcface"]["margin_am"] != expected_margin):
        raise ValueError("Control has a different ArcFace margin")
    # Check the canonical scientific configuration independently of the output paths.
    def invariant(meta):
        cfg = meta["source_config"].copy()
        cfg.pop("config_hash", None)
        cfg["head"] = {k: v for k, v in cfg["head"].items() if k != "margin_am"}
        return cfg
    if invariant(control) != invariant(reference):
        raise ValueError("Additional model or training settings differ between controls")
    if control["execution_settings"]["augmentation"] != reference["execution_settings"]["augmentation"]:
        raise ValueError("Training augmentation differs between controls")
    path = register_facex_export(control_export, registry)
    cfg["datasets"] = ["survface"]
    cfg["models"] = {alias: {**baseline, "evaluation_datasets": ["survface"]},
                     "survface_arcface_margin_s8972": dict(training_dataset="survface", evaluation_datasets=["survface"],
                                                           spec=str(path))}
    content = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with artifact_lock(output):
        if output.exists():
            if output.read_text(encoding="utf-8") != content:
                raise FileExistsError(f"Different config already exists: {output}")
            return output
        with TemporaryDirectory(dir=output.parent) as staging:
            pending = Path(staging) / output.name
            pending.write_text(content, encoding="utf-8")
            pending.replace(output)
    return output


def control_tables(result):
    metrics = result["metrics"]
    if result["manifest"].get("study_stage") == "calibration_size":
        return {}
    tables = {}
    rank = metrics.loc[metrics.dataset.isin(["scface", "tinyface"])].copy()
    if not rank.empty:
        rank = rank.loc[rank["rank"].eq(1) & rank.distance.eq("all")]
        keys = ["dataset", "model_uid", "distractors", "probe_count"]
        origin = rank.loc[rank.compression_profile.eq("origin_1024"), keys + ["recognition_rate"]]
        rank = rank.merge(origin.rename(columns={"recognition_rate": "origin_rank1"}), on=keys, validate="many_to_one")
        rank["rank1_change_pp"] = 100 * (rank.recognition_rate - rank.origin_rank1)
        tables["Rank-1 · Origin / compression"] = rank[["dataset", "model_alias", "compression_profile", "distractors",
                                                         "success_count", "probe_count", "origin_rank1", "recognition_rate", "rank1_change_pp"]]
    surv = metrics.loc[metrics.dataset.eq("survface")]
    if not surv.empty:
        keys = ["model_uid", "model_alias", "target_fpir", "mated_count", "non_mated_count"]
        g = surv.loc[surv.method.eq("global_safe")].copy()
        origin = g.loc[g.compression_profile.eq("origin_1024")]
        diagnostic = ["origin_test_roc_tpir_at_20", "origin_test_roc_fpir", "unknown_cosine_ge_095_count"]
        if set(diagnostic) <= set(origin):
            tables["SurvFace · Origin test ROC"] = origin[keys + diagnostic]
        g = g.merge(origin[keys + ["tpir"]].rename(columns={"tpir": "origin_global_tpir"}), on=keys, validate="many_to_one")
        g["compression_change_pp"] = 100 * (g.tpir - g.origin_global_tpir)
        pair_keys = keys + ["compression_profile", "score_space"]
        c = surv.loc[surv.method.eq("continuous_fiqa"), pair_keys + ["tpir", "realized_fpir", "target_met_on_test"]]
        both = g.merge(c, on=pair_keys, suffixes=("_global", "_continuous"), validate="one_to_one")
        both["calibration_change_pp"] = 100 * (both.tpir_continuous - both.tpir_global)
        both["both_target_met"] = both.target_met_on_test_global.eq(True) & both.target_met_on_test_continuous.eq(True)
        tables["SurvFace · compression / calibration"] = both[pair_keys + ["origin_global_tpir", "tpir_global",
            "compression_change_pp", "tpir_continuous", "calibration_change_pp", "realized_fpir_global",
            "realized_fpir_continuous", "both_target_met"]]

    ref_rows = []
    scope_pops = (result.get("manifest", {}).get("contract", {}).get("config", {})
                  .get("model_scope", {}).get("populations", {}))
    if not rank.empty:
        orig_rank = metrics.loc[metrics.dataset.isin(["scface", "tinyface"])
                                & metrics.compression_profile.eq("origin_1024")
                                & metrics["rank"].eq(1)].copy()
        for r in orig_rank.itertuples():
            loss = _loss_from_alias(getattr(r, "model_alias", ""), getattr(r, "model_uid", ""))
            if loss not in UCFACE_TABLE_I_REFERENCE:
                continue
            ds = r.dataset
            cond = str(r.distance) if ds == "scface" else bool(r.distractors)
            paper_val = UCFACE_TABLE_I_REFERENCE[loss][ds].get(cond)
            if paper_val is None:
                continue
            local_pct = 100.0 * float(r.recognition_rate)
            pop_info = scope_pops.get(ds, {}).get("local_training")
            ref_rows.append(dict(
                dataset=ds,
                condition=f"d={cond}" if ds == "scface" else ("w/ distractor" if cond else "w/o distractor"),
                loss=loss,
                model_alias=r.model_alias,
                local_train_ids=pop_info[0] if pop_info else None,
                local_origin_pct=round(local_pct, 2),
                ucface_table1_pct=paper_val,
                local_minus_paper_pp=round(local_pct - paper_val, 2),
            ))
    if not surv.empty and "origin_test_roc_tpir_at_20" in surv:
        orig_surv = surv.loc[surv.method.eq("global_safe") & surv.compression_profile.eq("origin_1024")]
        for r in orig_surv.itertuples():
            loss = _loss_from_alias(getattr(r, "model_alias", ""), getattr(r, "model_uid", ""))
            if loss not in UCFACE_TABLE_I_REFERENCE:
                continue
            fpir = round(float(r.target_fpir), 2)
            paper_val = UCFACE_TABLE_I_REFERENCE[loss]["survface"].get(fpir)
            if paper_val is None:
                continue
            local_pct = 100.0 * float(r.origin_test_roc_tpir_at_20)
            pop_info = scope_pops.get("survface", {}).get("local_training")
            ref_rows.append(dict(
                dataset="survface",
                condition=f"FPIR={fpir:.2f} (test ROC TPIR@20)",
                loss=loss,
                model_alias=r.model_alias,
                local_train_ids=pop_info[0] if pop_info else None,
                local_origin_pct=round(local_pct, 2),
                ucface_table1_pct=paper_val,
                local_minus_paper_pp=round(local_pct - paper_val, 2),
            ))
    if ref_rows:
        tables["UCFace Table I · Origin reference comparison"] = pd.DataFrame(ref_rows)
    return tables


def survface_origin_roc_table(result, *, expected_model_uid=None):
    """Extract validated SurvFace Origin test ROC metrics at all four UCFace Table I FPIR points."""
    df = result["metrics"]
    rows = df.loc[
        df["dataset"].eq("survface")
        & df["compression_profile"].eq("origin_1024")
        & df["method"].eq("global_safe")
    ].copy()
    if expected_model_uid is not None:
        rows = rows.loc[rows["model_uid"].eq(expected_model_uid)]
    if (
        len(rows) != 4
        or rows["model_uid"].nunique() != 1
        or rows["target_fpir"].duplicated().any()
        or set(rows["target_fpir"]) != {0.01, 0.05, 0.10, 0.20}
    ):
        raise ValueError("Expected exactly one SurvFace Origin model at all four FPIR operating points (0.20, 0.10, 0.05, 0.01)")
    cols = [
        "target_fpir",
        "model_uid",
        "mated_count",
        "non_mated_count",
        "origin_test_roc_tpir_at_20",
        "origin_test_roc_fpir",
        "unknown_cosine_ge_095_count",
    ]
    if not set(cols) <= set(rows.columns) or rows[cols].isna().any().any():
        raise ValueError("Missing SurvFace Origin test ROC columns or values")
    if (
        (rows["origin_test_roc_fpir"] > rows["target_fpir"]).any()
        or (rows["origin_test_roc_fpir"] < 0).any()
        or not rows["origin_test_roc_tpir_at_20"].between(0, 1).all()
    ):
        raise ValueError("SurvFace Origin test ROC violates its target FPIR or valid rate bounds")
    return rows[cols].sort_values("target_fpir", ascending=False).reset_index(drop=True)


def _pinned_json(path, digest, label):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Pinned {label} SHA-256 mismatch: {path}")
    document = json.loads(content)
    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object for {label}: {path}")
    return document


def _load_report_export_meta(manifest, alias, expected_uid):
    from research.embeddings.facex_zoo import _read_validated_export, _spec_from_metadata
    from research.embeddings.manifests import read_model_spec
    from research.experiments.facex_inventory import completed_inventory_rows

    cfg = manifest["contract"]["config"]
    inv = cfg.get("model_inventory")
    if not isinstance(inv, dict) or not inv.get("path") or not inv.get("sha256"):
        raise ValueError(f"Report lacks a pinned model inventory for {alias}")
    inventory = _pinned_json(inv["path"], inv["sha256"], "model inventory")
    rows = completed_inventory_rows(inventory)
    selection = inventory["selection"]
    planned = dict(run_id=alias, dataset="survface", head="magface", recipe="full_fr_resize_only", seed=8972)
    scope = selection.get("reproduction_scope")
    report_scope = cfg.get("model_scope", {})
    if (inventory["schema"] != "facex-model-inventory-v2" or selection.get("schema") != "facex-selection-v2"
            or selection.get("rows") != [planned] or selection.get("purpose") != "diagnostic_control"
            or report_scope.get("evaluation_phase") != "origin_reference"
            or scope != {k: v for k, v in report_scope.items() if k != "evaluation_phase"}):
        raise ValueError(f"Inventory selection or scope differs from the Origin report for {alias}")
    row = rows[0]
    models = cfg.get("models", {})
    if not isinstance(models, dict) or set(models) != {alias}:
        raise ValueError(f"Report models differ from the single inventory entry for {alias}")
    entry = models[alias]
    if not isinstance(entry, dict) or not entry.get("spec"):
        raise ValueError(f"Report manifest lacks model spec for {alias}")
    if (entry.get("training_dataset") != row.get("training_dataset") or row.get("training_dataset") != "survface"
            or entry.get("evaluation_datasets") != row.get("evaluation_datasets") or row.get("evaluation_datasets") != ["survface"]):
        raise ValueError(f"Inventory training or evaluation dataset differs for {alias}")
    spec = read_model_spec(Path(cfg["project_root"]) / entry["spec"])
    if spec.model_uid != expected_uid or spec.embedding_dim != 1024:
        raise ValueError(f"Model spec UID or dimension differs from the evaluated 1024D model for {alias}")
    if (not row.get("export") or Path(row["export"]).resolve() != Path(spec.checkpoint.path).resolve()
            or row.get("sha256") != spec.checkpoint.sha256):
        raise ValueError(f"Inventory export path or SHA-256 differs from the evaluated model spec for {alias}")
    path, meta, _ = _read_validated_export(spec.checkpoint.path)
    if (_spec_from_metadata(path, meta, "rgb").model_uid != expected_uid
            or any(meta.get(k) != v for k, v in planned.items())
            or not row.get("source_checkpoint") or not meta.get("source_checkpoint")
            or Path(row["source_checkpoint"]).resolve() != Path(meta["source_checkpoint"]).resolve()
            or row.get("source_sha256") != meta["source_sha256"]):
        raise ValueError(f"Inventory model or source checkpoint differs from the verified export for {alias}")
    return spec, meta


def _survface_input_snapshot(manifest, alias, model_uid, export_meta):
    from research.experiments.facex_inputs import input_transform_from_metadata
    from research.runtime.hashing import sha256_file

    inputs = manifest["contract"]["inputs"]
    entry = inputs.get("inputs", {}).get(f"{alias}/survface")
    if not isinstance(entry, dict) or not entry.get("path") or not entry.get("manifest_sha256"):
        raise ValueError(f"Report lacks a pinned SurvFace input manifest for {model_uid}")
    folder = Path(entry["path"])
    snapshot = _pinned_json(folder / "manifest.json", entry["manifest_sha256"], "SurvFace input manifest")
    if snapshot.get("status") != "completed" or not (folder / "COMPLETED").is_file():
        raise ValueError(f"Incomplete SurvFace input for {model_uid}")
    if (snapshot.get("model_uid") != model_uid or snapshot.get("dataset") != "survface"
            or snapshot.get("embedding_dim") != 1024
            or snapshot.get("population_hash") != inputs["identity"]["populations"]["survface"]):
        raise ValueError(f"SurvFace input model, dataset, dimension or population differs for {model_uid}")
    transform = input_transform_from_metadata(export_meta)
    if snapshot.get("transform") != transform:
        raise ValueError(f"SurvFace input transform differs from its export for {model_uid}")
    ledger = "image_hashes.jsonl"
    digest = snapshot.get("files", {}).get(ledger)
    if not digest or sha256_file(folder / ledger) != digest:
        raise ValueError(f"SurvFace image ledger differs from its input manifest for {model_uid}")
    return digest, transform


_WD_ZERO_SCHEMA = "facex-finetune-weight-decay-control-v1"
_OUTPUT_BN_SCHEMA = "facex-finetune-output-bn-control-v1"
_WD_ZERO_FREEZE_BIAS_SCHEMA = "facex-finetune-wd-zero-freeze-bias-control-v1"
_DETACH_MARGIN_SCHEMA = "facex-finetune-detach-margin-control-v1"


def _read_export_weights(spec):
    from research.embeddings.facex_zoo import _read_validated_export

    _, _, state_dict = _read_validated_export(spec.checkpoint.path)
    return state_dict


def _valid_finetune_control_spec(ft_control, ctrl_binding, expected_schema):
    if (
        not isinstance(ft_control, dict)
        or ft_control.get("schema") != expected_schema
        or ft_control.get("purpose") != "diagnostic_control"
        or ft_control.get("parent_sha256") != ctrl_binding.get("sha256")
    ):
        return False
    if expected_schema == _WD_ZERO_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.weight_decay"
            and ft_control.get("reference_value") == 0.0001
            and ft_control.get("control_value") == 0.0
        )
    if expected_schema == _OUTPUT_BN_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.output_bn_freeze_bias+output_bn_weight_decay"
            and ft_control.get("reference_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "output_bn_weight_decay": None}
            and ft_control.get("control_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": True, "output_bn_weight_decay": 0.0}
        )
    if expected_schema == _WD_ZERO_FREEZE_BIAS_SCHEMA:
        return (
            ft_control.get("changed_parameter") == "training.weight_decay+output_bn_freeze_bias"
            and ft_control.get("reference_value") == {"weight_decay": 0.0001, "output_bn_freeze_bias": False}
            and ft_control.get("control_value") == {"weight_decay": 0.0, "output_bn_freeze_bias": True}
        )
    if expected_schema == _DETACH_MARGIN_SCHEMA:
        return (
            ft_control.get("changed_parameter")
            == "training.weight_decay+output_bn_freeze_bias+heads.magface.detach_margin_norm"
            and ft_control.get("reference_value")
            == {"weight_decay": 0.0001, "output_bn_freeze_bias": False, "detach_margin_norm": False}
            and ft_control.get("control_value")
            == {"weight_decay": 0.0, "output_bn_freeze_bias": True, "detach_margin_norm": True}
        )
    return False


def _validate_survface_control_pair(
    reference_result,
    control_result,
    *,
    expected_schema,
    schema_label,
    verify_exports=True,
):
    if verify_exports is not True:
        raise ValueError("The fine-tune WD comparison requires verified model and input artifacts")
    alias = "survface_magface_full_fr_resize_only_s8972"
    ref_manifest = reference_result.get("manifest", {})
    ctrl_manifest = control_result.get("manifest", {})
    if ref_manifest.get("status") != "completed" or ctrl_manifest.get("status") != "completed":
        raise ValueError("Both reference and control reports must be completed")
    if ref_manifest.get("run_uid") == ctrl_manifest.get("run_uid"):
        raise ValueError("Control report must differ from reference report")

    ref_cfg = ref_manifest.get("contract", {}).get("config", {})
    ctrl_cfg = ctrl_manifest.get("contract", {}).get("config", {})
    ref_scope = ref_cfg.get("model_scope", {})
    ctrl_scope = ctrl_cfg.get("model_scope", {})
    ref_inputs = ref_manifest.get("contract", {}).get("inputs", {}).get("identity", {})
    ctrl_inputs = ctrl_manifest.get("contract", {}).get("inputs", {}).get("identity", {})

    ctrl_binding = ctrl_scope.get("parent_binding")
    ft_control = ctrl_scope.get("finetune_control")
    if (
        ctrl_scope.get("purpose") != "diagnostic_control"
        or ctrl_scope.get("evaluation_phase") != "origin_reference"
        or ctrl_scope.get("calibration_unseen_in_fr") is not False
        or ctrl_scope.get("populations", {}).get("survface", {}).get("local_training") != [5319, 220888]
        or not isinstance(ctrl_binding, dict)
        or len(str(ctrl_binding.get("sha256", ""))) != 64
        or not _valid_finetune_control_spec(ft_control, ctrl_binding, expected_schema)
    ):
        raise ValueError(f"Control report does not match verified {schema_label} provenance")

    ctrl_models = ctrl_inputs.get("models", {})
    if list(ctrl_models) != [alias] or ctrl_inputs.get("datasets") != ["survface"]:
        raise ValueError("Control report must evaluate only the single SurvFace full-FR MagFace model")
    ctrl_uid = ctrl_models[alias]

    ref_uid_expected = ft_control.get("reference_model_uid")
    ref_sha_expected = ft_control.get("reference_sha256")
    if not isinstance(ref_uid_expected, str) or not ref_uid_expected.strip() or len(str(ref_sha_expected or "")) != 64:
        raise ValueError("Control finetune_control provenance lacks pinned reference model UID or checkpoint SHA-256")
    if (
        ref_scope.get("purpose") != "diagnostic_control"
        or ref_scope.get("finetune_control") is not None
        or ref_scope.get("parent_binding") != ctrl_binding
        or ref_scope.get("calibration_unseen_in_fr") is not False
        or ref_scope.get("populations", {}).get("survface", {}).get("local_training") != [5319, 220888]
    ):
        raise ValueError("Reference report does not match the pinned WD=0 Parent ft_wd=0.0001 baseline")
    if (ref_inputs.get("models") != {alias: ref_uid_expected} or ref_uid_expected == ctrl_uid
            or ref_inputs.get("datasets") != ["survface"]):
        raise ValueError("Reference report must select the pinned reference_model_uid alone on SurvFace")
    ref_report_decl = ft_control.get("reference_report")
    if ref_report_decl and Path(ref_report_decl).name != ref_manifest.get("run_uid"):
        raise ValueError("Reference report run_uid differs from finetune_control.reference_report")

    if (
        not ref_inputs.get("handoff")
        or ref_inputs.get("handoff") != ctrl_inputs.get("handoff")
        or not ref_inputs.get("populations", {}).get("survface")
        or ref_inputs.get("populations", {}).get("survface") != ctrl_inputs.get("populations", {}).get("survface")
    ):
        raise ValueError("Reference and control reports differ in handoff or SurvFace test population hash")

    ctrl_spec, ctrl_meta = _load_report_export_meta(ctrl_manifest, alias, ctrl_uid)
    _, ref_meta = _load_report_export_meta(ref_manifest, alias, ref_uid_expected)
    expected_ctrl_wd = (
        0.0
        if expected_schema in (_WD_ZERO_SCHEMA, _WD_ZERO_FREEZE_BIAS_SCHEMA, _DETACH_MARGIN_SCHEMA)
        else 0.0001
    )
    for meta, expected_wd, expected_control in ((ctrl_meta, expected_ctrl_wd, ft_control), (ref_meta, 0.0001, None)):
        source = meta["source_config"]
        campaign = meta["execution_settings"]["campaign"]
        if (meta.get("epochs") != 40 or meta.get("parent_hash") != ctrl_binding["sha256"]
                or source.get("parent_hash") != ctrl_binding["sha256"]
                or source.get("training", {}).get("weight_decay") != expected_wd
                or campaign.get("parent_binding") != ctrl_binding or campaign.get("finetune_control") != expected_control):
            raise ValueError(f"Export fails WD=0 Parent / fine-tune weight_decay={expected_wd} verification")
    ctrl_src_tr = ctrl_meta["source_config"].get("training", {})
    ctrl_exec_tr = ctrl_meta["execution_settings"].get("training")
    ref_src_tr = ref_meta["source_config"].get("training", {})
    ctrl_src_head = ctrl_meta["source_config"].get("head", {})
    ref_src_head = ref_meta["source_config"].get("head", {})
    ctrl_exec_heads = ctrl_meta["execution_settings"].get("heads")
    ctrl_exec_mag = ctrl_exec_heads.get("magface") if isinstance(ctrl_exec_heads, dict) else None
    has_ctrl_detach = (
        ctrl_src_head.get("detach_margin_norm") is True
        or (isinstance(ctrl_exec_mag, dict) and ctrl_exec_mag.get("detach_margin_norm") is True)
    )
    if expected_schema != _DETACH_MARGIN_SCHEMA and has_ctrl_detach:
        raise ValueError("Non-detach-margin control export must not enable heads.magface.detach_margin_norm")
    if ref_src_head.get("detach_margin_norm") is True:
        raise ValueError("Reference baseline export must not enable heads.magface.detach_margin_norm")
    if expected_schema == _OUTPUT_BN_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") != 0.0
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails output BN control source_config regularization verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0001)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is None
            or float(ctrl_exec_tr.get("output_bn_weight_decay")) != 0.0
        ):
            raise ValueError("Export fails output BN control execution_settings regularization verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("Output BN control export weights must retain bn.bias frozen at exact zero")
    elif expected_schema == _WD_ZERO_FREEZE_BIAS_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") is not None
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails WD=0 + freeze-bias control source_config regularization verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails WD=0 + freeze-bias control execution_settings regularization verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("WD=0 + freeze-bias control export weights must retain bn.bias frozen at exact zero")
    elif expected_schema == _DETACH_MARGIN_SCHEMA:
        import torch

        if (
            ctrl_src_tr.get("output_bn_freeze_bias") is not True
            or ctrl_src_tr.get("output_bn_weight_decay") is not None
            or ctrl_src_head.get("detach_margin_norm") is not True
            or ref_src_tr.get("output_bn_freeze_bias") is True
            or ref_src_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails detach-margin control source_config verification")
        if isinstance(ctrl_exec_tr, dict) and (
            (ctrl_exec_tr.get("weight_decay") is not None and float(ctrl_exec_tr.get("weight_decay")) != 0.0)
            or ctrl_exec_tr.get("output_bn_freeze_bias") is not True
            or ctrl_exec_tr.get("output_bn_weight_decay") is not None
        ):
            raise ValueError("Export fails detach-margin control execution_settings regularization verification")
        if isinstance(ctrl_exec_heads, dict) and (
            not isinstance(ctrl_exec_mag, dict) or ctrl_exec_mag.get("detach_margin_norm") is not True
        ):
            raise ValueError("Export fails detach-margin control execution_settings detach_margin_norm verification")
        state_dict = _read_export_weights(ctrl_spec)
        bn_bias = state_dict.get("bn.bias")
        if bn_bias is None or torch.count_nonzero(bn_bias).item() != 0:
            raise ValueError("Detach-margin control export weights must retain bn.bias frozen at exact zero")
    elif (
        ctrl_src_tr.get("output_bn_freeze_bias") is True
        or ctrl_src_tr.get("output_bn_weight_decay") is not None
        or (
            isinstance(ctrl_exec_tr, dict)
            and (ctrl_exec_tr.get("output_bn_freeze_bias") is True or ctrl_exec_tr.get("output_bn_weight_decay") is not None)
        )
    ):
        raise ValueError("WD=0 control export must not carry output BN freeze/split parameters")

    if ref_meta["source_sha256"] != ref_sha_expected or ctrl_meta["source_sha256"] == ref_sha_expected:
        raise ValueError("Evaluated exports do not match the pinned reference checkpoint and a distinct control")

    ref_ledger, ref_transform = _survface_input_snapshot(ref_manifest, alias, ref_uid_expected, ref_meta)
    ctrl_ledger, ctrl_transform = _survface_input_snapshot(ctrl_manifest, alias, ctrl_uid, ctrl_meta)
    if ref_ledger != ctrl_ledger:
        raise ValueError("Reference and control SurvFace image ledgers differ")
    if ref_transform != ctrl_transform:
        raise ValueError("Reference and control SurvFace input transforms differ")

    ref_roc = survface_origin_roc_table(reference_result, expected_model_uid=ref_uid_expected)
    ctrl_roc = survface_origin_roc_table(control_result, expected_model_uid=ctrl_uid)
    for key in ("mated_count", "non_mated_count"):
        ref_vals = ref_roc.sort_values("target_fpir")[key].to_numpy()
        ctrl_vals = ctrl_roc.sort_values("target_fpir")[key].to_numpy()
        if (ref_vals != ctrl_vals).any():
            raise ValueError("Reference and control test cohort counts differ")
    return dict(
        ref_uid=ref_uid_expected,
        ctrl_uid=ctrl_uid,
        ctrl_source_sha256=ctrl_meta["source_sha256"],
        ledger=ref_ledger,
        transform=ref_transform,
        handoff=ctrl_inputs["handoff"],
        population=ctrl_inputs["populations"]["survface"],
        ref_roc=ref_roc,
        ctrl_roc=ctrl_roc,
    )


def compare_finetune_wd_zero_reports(reference_result, control_result, *, verify_exports=True):
    """Compare verified WD=0 Parent fine-tune weight_decay 0.0001 (reference) vs 0.0 (control) Origin test ROC."""
    verified = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=_WD_ZERO_SCHEMA,
        schema_label="finetune_wd_zero_control",
        verify_exports=verify_exports,
    )
    paired_roc = verified["ref_roc"].merge(
        verified["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", "_ctrl_wd0"),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ctrl_wd0"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def _merge_extra_control_roc(
    paired_roc,
    base_validated,
    control_result,
    reference_result,
    extra_result,
    *,
    expected_schema,
    schema_label,
    prefix,
    distinct_label,
    verify_exports=True,
):
    extra = _validate_survface_control_pair(
        reference_result,
        extra_result,
        expected_schema=expected_schema,
        schema_label=schema_label,
        verify_exports=verify_exports,
    )
    if (
        extra_result.get("manifest", {}).get("run_uid") == control_result.get("manifest", {}).get("run_uid")
        or extra["ctrl_uid"] == base_validated["ctrl_uid"]
        or extra["ctrl_source_sha256"] == base_validated["ctrl_source_sha256"]
    ):
        raise ValueError(f"{distinct_label} report must represent a distinct model from primary control")
    if extra["ledger"] != base_validated["ledger"] or extra["transform"] != base_validated["transform"]:
        raise ValueError(f"{distinct_label} and primary control reports differ in SurvFace image ledger or input transform")
    extra_roc = extra["ctrl_roc"].rename(columns={
        "model_uid": f"model_uid_{prefix}",
        "mated_count": f"mated_count_{prefix}",
        "non_mated_count": f"non_mated_count_{prefix}",
        "origin_test_roc_tpir_at_20": f"origin_test_roc_tpir_at_20_{prefix}",
        "origin_test_roc_fpir": f"origin_test_roc_fpir_{prefix}",
        "unknown_cosine_ge_095_count": f"unknown_cosine_ge_095_count_{prefix}",
    })
    merged = paired_roc.merge(extra_roc, on="target_fpir", validate="one_to_one")
    merged[f"{prefix}_tpir_pct"] = merged[f"origin_test_roc_tpir_at_20_{prefix}"] * 100.0
    merged[f"ctrl_minus_{prefix}_pp"] = merged["ctrl_tpir_pct"] - merged[f"{prefix}_tpir_pct"]
    return merged


def compare_finetune_output_bn_reports(reference_result, control_result, *, wd_zero_result=None, verify_exports=True):
    """Compare verified WD=0 Parent fine-tune baseline (0.0001) vs frozen-zero output BN bias & bn.weight WD=0 Origin test ROC."""
    obn = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=_OUTPUT_BN_SCHEMA,
        schema_label="finetune_output_bn_control",
        verify_exports=verify_exports,
    )
    paired_roc = obn["ref_roc"].merge(
        obn["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", "_ctrl_output_bn"),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ctrl_output_bn"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    if wd_zero_result is not None:
        try:
            paired_roc = _merge_extra_control_roc(
                paired_roc,
                obn,
                control_result,
                reference_result,
                wd_zero_result,
                expected_schema=_WD_ZERO_SCHEMA,
                schema_label="finetune_wd_zero_control",
                prefix="wd0",
                distinct_label="WD=0 control",
                verify_exports=verify_exports,
            )
        except ValueError as exc:
            msg = str(exc)
            if "WD=0 control" in msg and "primary control" in msg:
                raise ValueError("WD=0 control report must represent a distinct model from output BN control") from exc
            if "image ledger or input transform" in msg:
                raise ValueError("WD=0 and output BN reports differ in SurvFace image ledger or input transform") from exc
            raise
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def _compare_four_way_finetune_reports(
    reference_result,
    control_result,
    *,
    expected_schema,
    schema_label,
    ctrl_suffix,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    validated = _validate_survface_control_pair(
        reference_result,
        control_result,
        expected_schema=expected_schema,
        schema_label=schema_label,
        verify_exports=verify_exports,
    )
    paired_roc = validated["ref_roc"].merge(
        validated["ctrl_roc"],
        on="target_fpir",
        suffixes=("_ref_wd0001", ctrl_suffix),
        validate="one_to_one",
    )
    paired_roc["ref_tpir_pct"] = paired_roc["origin_test_roc_tpir_at_20_ref_wd0001"] * 100.0
    paired_roc["ctrl_tpir_pct"] = paired_roc[f"origin_test_roc_tpir_at_20{ctrl_suffix}"] * 100.0
    paired_roc["ctrl_minus_ref_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ref_tpir_pct"]
    if wd_zero_result is not None:
        paired_roc = _merge_extra_control_roc(
            paired_roc,
            validated,
            control_result,
            reference_result,
            wd_zero_result,
            expected_schema=_WD_ZERO_SCHEMA,
            schema_label="finetune_wd_zero_control",
            prefix="wd0",
            distinct_label="WD=0 control",
            verify_exports=verify_exports,
        )
    if output_bn_result is not None:
        paired_roc = _merge_extra_control_roc(
            paired_roc,
            validated,
            control_result,
            reference_result,
            output_bn_result,
            expected_schema=_OUTPUT_BN_SCHEMA,
            schema_label="finetune_output_bn_control",
            prefix="output_bn",
            distinct_label="Output BN control",
            verify_exports=verify_exports,
        )
    paired_roc["ucface_table_i_tpir_pct"] = paired_roc["target_fpir"].map(UCFACE_TABLE_I_REFERENCE["magface"]["survface"])
    paired_roc["ctrl_minus_ucface_pp"] = paired_roc["ctrl_tpir_pct"] - paired_roc["ucface_table_i_tpir_pct"]
    return paired_roc.sort_values("target_fpir", ascending=False).reset_index(drop=True)


def compare_finetune_wd_zero_freeze_bias_reports(
    reference_result,
    control_result,
    *,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    """Compare verified WD=0 Parent fine-tune WD=0 + frozen-zero output BN bias vs reference, Stage 1, Stage 2, and UCFace Table I."""
    return _compare_four_way_finetune_reports(
        reference_result,
        control_result,
        expected_schema=_WD_ZERO_FREEZE_BIAS_SCHEMA,
        schema_label="finetune_wd_zero_freeze_bias_control",
        ctrl_suffix="_ctrl_wd0_freeze_bias",
        wd_zero_result=wd_zero_result,
        output_bn_result=output_bn_result,
        verify_exports=verify_exports,
    )


def compare_finetune_detach_margin_reports(
    reference_result,
    control_result,
    *,
    wd_zero_result=None,
    output_bn_result=None,
    verify_exports=True,
):
    """Compare verified WD=0 Parent fine-tune Stage 3 + detach_margin_norm vs reference, Stage 1, Stage 2, and UCFace Table I."""
    return _compare_four_way_finetune_reports(
        reference_result,
        control_result,
        expected_schema=_DETACH_MARGIN_SCHEMA,
        schema_label="finetune_detach_margin_control",
        ctrl_suffix="_ctrl_detach_margin",
        wd_zero_result=wd_zero_result,
        output_bn_result=output_bn_result,
        verify_exports=verify_exports,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=write_survface_config.__doc__)
    parser.add_argument("control_export", type=Path)
    parser.add_argument("--baseline-yaml", default="configs/experiments/facex_workflow.yaml")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(write_survface_config(args.baseline_yaml, args.control_export, args.registry, args.output))

