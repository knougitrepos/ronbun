from pathlib import Path
import re

import nbformat
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["01_data_preparation.ipynb", "02_inputs.ipynb", "03_experiments.ipynb", "04_results.ipynb"])
def test_active_notebooks_have_clean_outputs_and_read_only_defaults(name, monkeypatch, tmp_path):
    from research.experiments import facex_workflow as workflow
    from research.experiments import facex_inventory
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("FACE_DATASET_ROOT", str(tmp_path / "datasets"))
    monkeypatch.setenv("FACE_MODEL_ROOT", str(tmp_path / "models"))
    calls = []
    defaults = ["survface", "tinyface", "scface", "lfw", "rfw"]
    monkeypatch.setattr(workflow, "inspect_workflow", lambda *a, **kw: pd.DataFrame({"dataset": kw["datasets"] or defaults}))
    def forbidden(*a, **kw):
        calls.append(True)
        raise AssertionError("Default notebook must not extract/train/run")
    monkeypatch.setattr(workflow, "prepare_inputs", forbidden)
    monkeypatch.setattr(workflow, "run_workflow", forbidden)
    monkeypatch.setattr(workflow, "read_results", forbidden)
    monkeypatch.setattr(facex_inventory, "write_inventory_config", forbidden)
    nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    nbformat.validate(nb)
    scope = {"display": lambda *a: None}
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            assert re.match(r"^# cell \d+ : .+", cell.source)
            exec(compile(cell.source, name, "exec"), scope)
    base = workflow._config(ROOT / "configs/experiments/facex_workflow.yaml")
    assert workflow._selected_datasets(base, None) == defaults
    if name.startswith(("02", "03")):
        assert scope["EXECUTE"] is False and scope["DATASETS"] is None
        assert scope["CONFIG_PATH"] == ROOT / "configs/experiments/facex_workflow.yaml"
        if name.startswith("02"):
            assert scope["INVENTORY_CONFIG_PATH"] is None and scope["MODEL_INVENTORY"] is None
            assert scope["INVENTORY_PURPOSE"] == "local_protocol_baseline"
            assert scope["INVENTORY_ORIGIN_ONLY"] is False
            assert scope["INVENTORY_INCLUDE_PAIR_BENCHMARKS"] is False
        else:
            assert scope["STUDY_STAGE"] == "baseline"
    else:
        assert "EXECUTE" not in scope  # inspection/result reading has no execution toggle
    if name.startswith("01"):
        assert scope["DATASETS"] is None and scope["CHECK_ROLE_IMAGE_HASHES"] is False
    if name.startswith("04"):
        assert scope["REPORT_DIR"] is None
        assert scope["REFERENCE_REPORT_DIR"] is None
    if name.startswith(("01", "02")):
        assert "REPORT_DIR" not in scope
    assert not calls


def test_experiment_notebook_passes_stage_and_explicit_baseline(monkeypatch, tmp_path):
    from research.experiments import facex_workflow as workflow
    monkeypatch.chdir(ROOT)
    calls = []
    def execute(*args, **kwargs):
        calls.append(kwargs)
        return dict(report_dir=str(tmp_path / "study"))
    monkeypatch.setattr(workflow, "run_workflow", execute)
    scope = {"display": lambda *a: None}
    notebook = nbformat.read(ROOT / "notebooks/03_experiments.ipynb", as_version=4)
    code = [cell.source for cell in notebook.cells if cell.cell_type == "code"]
    exec(compile(code[0], "settings", "exec"), scope)
    scope.update(EXECUTE=True, STUDY_STAGE="calibration_size", BASELINE_REPORT=str(tmp_path / "baseline"),
                 DATASETS=["survface", "lfw", "rfw"], KEEP_RAW_RESULTS=False)
    for source in code[1:]:
        exec(compile(source, "experiment", "exec"), scope)
    assert calls == [dict(datasets=["survface", "lfw", "rfw"], output_root=scope["OUTPUT_ROOT"],
                          keep_raw_results=False, study_stage="calibration_size", baseline_report=str(tmp_path / "baseline"))]
    assert scope["REPORT_DIR"] == str(tmp_path / "study")


def test_results_notebook_displays_main_before_optional_comparison(monkeypatch, tmp_path):
    from research.experiments import facex_comparison, facex_workflow

    monkeypatch.chdir(ROOT)
    notebook = nbformat.read(ROOT / "notebooks/04_results.ipynb", as_version=4)
    settings, results = [c.source for c in notebook.cells if c.cell_type == "code"]
    displayed = []
    scope = {"display": displayed.append}
    exec(compile(settings, "04:settings", "exec"), scope)
    reference, control = tmp_path / "reference", tmp_path / "control"
    reference.mkdir()
    control.mkdir()
    scope.update(REPORT_DIR=control, REFERENCE_REPORT_DIR=reference)
    reports = {p: dict(manifest=p.name, metrics="metrics", paired="paired") for p in (reference, control)}
    monkeypatch.setattr(facex_workflow, "read_results", reports.__getitem__)
    monkeypatch.setattr(facex_comparison, "control_tables", lambda result: {})
    monkeypatch.setattr(facex_comparison, "auxiliary_diagnostic_tables", lambda result: ({"Diagnostic": "aux"}, []))

    def reject_different_inputs(ref, candidate):
        assert ref is reports[reference] and candidate is reports[control]
        assert displayed == ["control", "metrics", "paired", "aux"]
        raise ValueError("image ledgers differ")

    monkeypatch.setattr(facex_comparison, "compare_finetune_wd_zero_reports", reject_different_inputs)
    with pytest.raises(ValueError, match="image ledgers differ"):
        exec(compile(results, "04:results", "exec"), scope)
    assert displayed == ["control", "metrics", "paired", "aux"]
    displayed.clear()
    scope["REFERENCE_REPORT_DIR"] = None
    exec(compile(results, "04:results", "exec"), scope)
    assert displayed == ["control", "metrics", "paired", "aux"] and scope["paired_roc"] is None
