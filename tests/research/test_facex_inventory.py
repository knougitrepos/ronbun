import copy
import json
from pathlib import Path

import pytest
import yaml

from research.experiments import facex_inventory as f


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    from research.protocols import facex_handoff
    exported = tmp_path / 'model.pt'
    exported.write_bytes(b'export')
    planned = dict(run_id='scface_arcface_test_s1', dataset='scface', head='arcface', seed=1, recipe='two_eye_alignment')
    row = dict(planned, completed=True, export=str(exported), sha256=f.sha256_file(exported), source_sha256='a'*64,
               training_dataset='scface', evaluation_datasets=['scface'])
    meta = dict(dataset='scface', head='arcface', seed=1, source_sha256='a'*64,
                source_config={'head': {'margin_am':0}, 'dataset': {'num_classes':50}},
                protocol_record={'images':800})
    path = tmp_path / 'inventory.json'
    scope = dict(purpose='local_protocol_baseline', exact_ucface_reproduction=False, origin_comparison_required=True,
                 populations={'scface': {'local_training':[50,800]}})
    data = dict(schema='facex-model-inventory-v2', status='completed',
                selection=dict(schema='facex-selection-v2', rows=[planned], purpose='local_protocol_baseline', reproduction_scope=scope), models=[row])
    path.write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (exported, meta, {}))
    monkeypatch.setattr(f, 'register_facex_export', lambda *a: tmp_path / 'spec.json')
    monkeypatch.setattr(f, '_config', lambda p: dict(project_root=str(tmp_path), handoff='h', models={}, datasets=['scface'],
                                                   compression={'scface':[{'family':'origin'}, {'family':'pca','dimensions':256}]}))
    monkeypatch.setattr(facex_handoff, 'load_handoff', lambda p: {})
    monkeypatch.setattr(f, '_models', lambda *a: {})
    return path, data, meta


def test_inventory_config_is_explicit_and_immutable(tmp_path, inventory):
    path, data, meta = inventory
    output = tmp_path / 'experiment.yaml'
    args = (path, 'baseline.yaml', tmp_path / 'registry', output)
    assert f.write_inventory_config(*args) == output
    original = output.read_bytes()
    assert f.write_inventory_config(*args) == output
    cfg = yaml.safe_load(original)
    assert cfg['datasets'] == ['scface']
    assert cfg['models'][data['models'][0]['run_id']]['evaluation_datasets'] == ['scface']
    assert cfg['model_inventory']['sha256'] == f.sha256_file(path)
    assert cfg['model_scope']['exact_ucface_reproduction'] is False
    assert cfg['compression'] == {'scface':[{'family':'origin'}]}
    assert cfg['model_scope']['evaluation_phase'] == 'origin_reference'
    output.write_text('different config', encoding='utf-8')
    with pytest.raises(FileExistsError):
        f.write_inventory_config(*args)
    assert output.read_text() == 'different config'


@pytest.mark.parametrize("scope, purpose, origin_only", [
    ("paper_table1", "paper_baseline", True),
    ("calibration_study", "local_protocol_baseline", False),
])
def test_clean_inventory_scope_keeps_published_lineage(tmp_path, inventory, scope, purpose, origin_only):
    path, previous, meta = inventory
    row = previous["models"][0]
    ref = {k: row[k] for k in ("run_id", "seed", "sha256", "source_sha256")}
    ref.update(path=row["export"], parent_sha256="b"*64, origin_only=scope == "paper_table1")
    meta.update(schema="facex-clean-export-v1", protocol_scope=scope,
                **{k:v for k,v in ref.items() if k != "path"})
    report = dict(status="completed", matrix_status="partial", protocol_scope=scope,
                  records=[dict(status="completed", dataset="scface", head="arcface", export=ref),
                           dict(status="pending", dataset="tinyface", head="cosface")])
    summary = tmp_path/"summary.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    digest = f.sha256_file(summary)
    (tmp_path/"COMPLETED").write_text(digest, encoding="ascii")
    record = dict(schema="facex-clean-inventory-v1", protocol_scope=scope, origin_only=ref["origin_only"],
                  matrix_status="partial", report_sha256=digest, models=[dict(dataset="scface", head="arcface", **ref)])
    path.write_text(json.dumps(record), encoding="utf-8")
    args = (path, "baseline.yaml", tmp_path/"registry", tmp_path/"clean.yaml")
    cfg = yaml.safe_load(f.write_inventory_config(*args, purpose=purpose, origin_only=origin_only).read_bytes())
    assert cfg["model_scope"]["protocol_scope"] == scope
    assert cfg["model_scope"]["matrix_status"] == "partial"
    assert len(cfg["compression"]["scface"]) == (1 if origin_only else 2)
    if scope == "paper_table1":
        with pytest.raises(ValueError, match="origin_only"):
            f.write_inventory_config(*args, purpose=purpose, origin_only=False)
    meta["parent_sha256"] = "c"*64
    with pytest.raises(ValueError, match="differs from its inventory"):
        f.write_inventory_config(*args, purpose=purpose, origin_only=origin_only)


@pytest.mark.parametrize('corruption', ['partial', 'duplicate', 'bytes', 'scope', 'head', 'geometry', 'margin', 'claim', 'population', 'images', 'purpose'])
def test_inventory_rejects_invalid_artifacts_before_registration(tmp_path, monkeypatch, inventory, corruption):
    path, data, meta = inventory
    data = copy.deepcopy(data)
    if corruption == 'partial':
        data['selection']['rows'].append(dict(data['selection']['rows'][0], run_id='untrained'))
    elif corruption == 'duplicate':
        data['models'] *= 2
    elif corruption == 'bytes':
        data['models'][0]['sha256'] = '0'*64
    elif corruption == 'scope':
        data['models'][0]['evaluation_datasets'] = ['lfw']
    elif corruption == 'head':
        meta['head'] = 'cosface'
    elif corruption == 'geometry':
        meta['input_geometry'] = dict(file='../escape.csv', sha256='0'*64)
    elif corruption == 'margin':
        meta['source_config']['head']['margin_am'] = .175
    elif corruption == 'claim':
        data['selection']['reproduction_scope']['exact_ucface_reproduction'] = True
    elif corruption == 'population':
        data['selection']['reproduction_scope']['populations']['scface']['local_training'][0] = 130
    elif corruption == 'images':
        data['selection']['reproduction_scope']['populations']['scface']['local_training'][1] = 2080
    elif corruption == 'purpose':
        data['selection']['purpose'] = 'diagnostic_control'
    path.write_text(json.dumps(data), encoding='utf-8')
    monkeypatch.setattr(f, 'register_facex_export', lambda *a: pytest.fail('Registration before full validation'))
    with pytest.raises(ValueError):
        f.write_inventory_config(path, 'baseline.yaml', tmp_path, tmp_path / 'config.yaml')


def test_legacy_inventory_is_only_an_explicit_local_control(tmp_path, inventory):
    path, data, meta = inventory
    data['schema'] = 'facex-model-inventory-v1'
    path.write_text(json.dumps(data), encoding='utf-8')
    with pytest.raises(ValueError, match='Legacy inventory'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'config.yaml')
    output = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'config.yaml', purpose='legacy_local_control')
    assert yaml.safe_load(output.read_text())['model_scope']['exact_ucface_reproduction'] is False


def test_compression_is_an_explicit_followup_config(tmp_path, inventory):
    path, _, _ = inventory
    output = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path/'compression.yaml', origin_only=False)
    cfg = yaml.safe_load(output.read_text())
    assert cfg['model_scope']['evaluation_phase'] == 'compression_and_calibration'
    assert cfg['compression']['scface'][1]['family'] == 'pca'


@pytest.mark.parametrize("purpose, origin_only, include_pairs", [
    ("local_protocol_baseline", True, True),
    ("paper_baseline", False, True),
    ("diagnostic_control", False, True),
    ("local_protocol_baseline", False, "true"),
    ("local_protocol_baseline", False, True),  # this fixture contains only SCFace
])
def test_pair_expansion_rejects_invalid_scope_before_registration(tmp_path, monkeypatch, inventory,
                                                                  purpose, origin_only, include_pairs):
    path, _, _ = inventory
    monkeypatch.setattr(f, "register_facex_export", lambda *a: pytest.fail("Invalid scope reached registry"))
    with pytest.raises(ValueError, match="Pair benchmarks|include_pair_benchmarks"):
        f.write_inventory_config(path, "baseline", tmp_path, tmp_path / "pairs.yaml", purpose=purpose,
                                 origin_only=origin_only, include_pair_benchmarks=include_pairs)


@pytest.mark.parametrize("unseen", [False, None])
def test_pair_expansion_requires_explicit_fr_unseen_survface(tmp_path, monkeypatch, inventory, unseen):
    path, data, meta = inventory
    data["selection"]["rows"][0].update(dataset="survface", recipe="resize_only")
    data["models"][0].update(dataset="survface", recipe="resize_only", training_dataset="survface",
                             evaluation_datasets=["survface"])
    data["selection"]["reproduction_scope"]["populations"] = {"survface": {"local_training": [4255, 176205]}}
    meta.update(dataset="survface", protocol_record={"images": 176205, "calibration_unseen_in_fr": unseen},
                preprocessing={"alignment_policy": {"method": "resize_only"}})
    meta["source_config"]["dataset"]["num_classes"] = 4255
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(f, "register_facex_export", lambda *a: pytest.fail("Invalid scope reached registry"))
    with pytest.raises(ValueError, match="calibration_unseen_in_fr=False|FR-unseen"):
        f.write_inventory_config(path, "baseline", tmp_path, tmp_path / "pairs.yaml",
                                 origin_only=False, include_pair_benchmarks=True)


def test_legacy_survface_transfer_requires_pinned_roles_with_no_fr_exposure():
    import pandas as pd
    from research.experiments.facex_workflow import inventory_pair_transfer_eligible

    record = dict(roles_sha256="roles", training_identity_sha256="training_ids")
    meta = dict(dataset="survface", protocol_record=record.copy(), preprocessing={"alignment_policy": {"method": "resize_only"}})
    population = pd.DataFrame(dict(role=["calibration_fit", "calibration_safety", "calibration_gallery"], fr_train=[0, 0, 1]))
    assert inventory_pair_transfer_eligible(meta, record, population)
    assert not inventory_pair_transfer_eligible(meta, record, population.iloc[1:])
    assert not inventory_pair_transfer_eligible(meta, {**record, "roles_sha256": "wrong"}, population)
    assert not inventory_pair_transfer_eligible({**meta, "input_geometry": {}}, record, population)
    population.loc[0, "fr_train"] = 1
    assert not inventory_pair_transfer_eligible(meta, record, population)


def test_selected_inventory_supports_exact_twenty_job_compression_plan(tmp_path):
    from research.experiments.facex_workflow import _config, inspect_workflow

    path = Path("F:/models/facex/selected/ucface_recipes_v1/inventories") / (
        "a0d381e891e1daec6db2314abfb1a0ed85fbdd92c5118026d895deea965c27e6.json")
    if not path.is_file():
        pytest.skip("Pinned completed local inventory is not mounted")
    baseline = Path(__file__).resolve().parents[2] / "configs/experiments/facex_workflow.yaml"
    assert f.sha256_file(path) == "38729d44114a71c2bd9b54b7b616e904247576b3861365ac4ef2a30bd1b41fc9"
    output = f.write_inventory_config(path, baseline, tmp_path / "registry", tmp_path / "compression_with_pairs.yaml",
                                      origin_only=False, include_pair_benchmarks=True)
    cfg, base = _config(output), _config(baseline)
    assert cfg["compression"] == base["compression"] and cfg["pairs"] == base["pairs"]
    for dataset, images, pair_count in (("lfw", 13_233, 6_000), ("rfw", 40_607, 24_000)):
        pair_cfg = cfg["pairs"][dataset]
        pair_info = pair_cfg["pair_preprocessing"]
        manifest = Path(pair_cfg["image_manifest"])
        report = Path(pair_info["report"])
        assert manifest.parent == report.parent and report.parent.name == "shared_v1_arc112"
        assert Path(pair_cfg["pairs_file"]).parent.name == "shared_v1"
        assert f.sha256_file(report) == pair_info["report_sha256"]
        assert (report.parent / "COMPLETED").read_text().strip() == pair_info["report_sha256"]
        facts = json.loads(report.read_bytes())
        assert facts["status"] == "completed" and facts["policy"] == pair_info["policy"]
        assert facts["files"]["image_manifest.csv"] == f.sha256_file(manifest)
        assert facts["validation"]["verified_images"] == images
        assert facts["validation"]["pair_endpoint_matches"] == 2 * pair_count
    assert len(cfg["models"]) == 12
    for spec in cfg["models"].values():
        ds = spec["training_dataset"]
        assert spec["evaluation_datasets"] == (["survface", "lfw", "rfw"] if ds == "survface" else [ds])
    plan = inspect_workflow(output).set_index("dataset")
    assert plan.selected_models.to_dict() == dict(survface=4, tinyface=4, scface=4, lfw=4, rfw=4)
    assert plan.selected_models.sum() == 20 and plan.protocol_ready.all()
    assert plan.loc["survface", "fr_identities"] == 4255
    assert not plan.loc["survface", "calibration_fr_seen"]
    assert plan.loc["lfw", "model_aliases"] == plan.loc["rfw", "model_aliases"] == plan.loc["survface", "model_aliases"]


@pytest.mark.parametrize('purpose, origin_only, include_pairs, phase', [
    ('local_protocol_baseline', False, False, 'compression'),
    ('local_protocol_baseline', False, True, 'compression_with_pairs'),
    ('paper_baseline', True, False, 'origin'),
    ('diagnostic_control', True, False, 'origin'),
])
def test_notebook_forwards_inventory_purpose_and_requested_phase(tmp_path, monkeypatch, purpose, origin_only, include_pairs, phase):
    from research.experiments import facex_workflow, facex_comparison
    root = Path(__file__).resolve().parents[2]
    monkeypatch.chdir(root)
    calls = []
    def write(*args, **kwargs):
        calls.append((args, kwargs))
        return tmp_path / 'origin.yaml'
    monkeypatch.setattr(f, 'write_inventory_config', write)
    monkeypatch.setattr(facex_workflow, 'prepare_inputs', lambda *a, **kw: {'input_index':'unused'})
    monkeypatch.setattr(facex_comparison, 'verify_alignment_ranks', lambda *a: {})
    cells = [c for c in json.loads((root/'notebooks/02_inputs.ipynb').read_text(encoding='utf-8'))['cells'] if c['cell_type']=='code']
    scope = {'display':lambda *a: None}
    exec(compile(''.join(cells[0]['source']), '02:settings', 'exec'), scope)
    inv_path = tmp_path / 'inventory.json'
    inv_path.write_text('{}', encoding='utf-8')
    scope.update(EXECUTE=True, MODEL_INVENTORY=inv_path, INVENTORY_PURPOSE=purpose,
                 INVENTORY_ORIGIN_ONLY=origin_only, INVENTORY_INCLUDE_PAIR_BENCHMARKS=include_pairs, OUTPUT_ROOT=tmp_path)
    for cell in cells[1:]:
        exec(compile(''.join(cell['source']), '02:run', 'exec'), scope)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] == inv_path
    assert args[3] == tmp_path / 'configs' / f'{purpose}_{f.sha256_file(inv_path)[:12]}_{phase}.yaml'
    assert kwargs == dict(purpose=purpose, origin_only=origin_only, include_pair_benchmarks=include_pairs)
    assert scope['CONFIG_PATH'] == tmp_path / 'origin.yaml'


def test_paper_baseline_inventory_enforces_origin_only_and_protocol_handoff(tmp_path, inventory):
    path, payload, meta = inventory
    meta.update(
        dataset='survface',
        training_dataset='survface',
        evaluation_datasets=['survface'],
        protocol_record={'images': 220888, 'policy': 'paper_full_fr_training_v1'},
    )
    meta['source_config']['dataset'] = {'num_classes': 5319}

    payload['selection']['purpose'] = 'paper_baseline'
    payload['selection']['reproduction_scope']['purpose'] = 'paper_baseline'
    payload['selection']['reproduction_scope']['populations']['survface'] = {
        'local_training': [5319, 220888],
        'paper_training': [5319, 220888],
        'counts_match': True,
        'calibration_unseen_in_fr': False,
    }
    payload['selection']['rows'][0].update(
        run_id='survface_arcface_full_fr_resize_only_s8972',
        dataset='survface',
        recipe='full_fr_resize_only',
    )
    row = payload['models'][0]
    row.update(
        run_id='survface_arcface_full_fr_resize_only_s8972',
        dataset='survface',
        training_dataset='survface',
        evaluation_datasets=['survface'],
        recipe='full_fr_resize_only',
    )
    path.write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(ValueError, match='calibration_unseen_in_fr=False'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad.yaml', purpose='paper_baseline', origin_only=False)

    out = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'paper_origin.yaml', purpose='paper_baseline', origin_only=True)
    cfg = yaml.safe_load(out.read_text(encoding='utf-8'))
    assert cfg['model_scope']['purpose'] == 'paper_baseline'
    assert cfg['model_scope']['evaluation_phase'] == 'origin_reference'
    assert 'paper_baseline_v1/handoff.json' in cfg['handoff'].replace('\\', '/')

    proto_file = Path('F:/face_datasets/QMUL-SurvFace/protocols/paper_baseline_v1/5319_full_fr_v1/protocol.json')
    if proto_file.exists():
        from research.protocols.facex_handoff import load_protocol
        proto, _ = load_protocol(proto_file)
        assert proto['policy'] == 'paper_full_fr_training_v1'
        assert proto['num_classes'] == 5319
        assert proto['images'] == 220888


def test_parent_control_requires_matching_lineage_and_origin_only(tmp_path, inventory, monkeypatch):
    path, payload, meta = inventory
    binding = dict(path='new_parent.pt', sha256='b'*64, reference=dict(path='old_parent.pt',sha256='a'*64))
    scope = payload['selection']['reproduction_scope']
    scope.update(purpose='diagnostic_control', parent_binding=binding, calibration_unseen_in_fr=False,
                 populations={'survface': {'local_training':[5319,220888]}})
    payload['selection']['purpose'] = 'diagnostic_control'
    for row in (payload['selection']['rows'][0], payload['models'][0]):
        row.update(run_id='survface_magface_control', dataset='survface', head='magface', recipe='full_fr_resize_only')
    payload['models'][0].update(training_dataset='survface',evaluation_datasets=['survface'])
    meta.update(dataset='survface',head='magface',parent_hash='b'*64,
                execution_settings={'campaign': {'parent_binding':binding}},
                protocol_record={'images':220888,'policy':'paper_full_fr_training_v1'})
    meta['source_config'].update(dataset={'num_classes':5319},parent_hash='b'*64,training={'weight_decay':.0001})
    path.write_text(json.dumps(payload),encoding='utf-8')
    result = f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'control.yaml',purpose='diagnostic_control')
    assert yaml.safe_load(result.read_text())['model_scope']['parent_binding'] == binding
    ft_control = dict(schema='facex-finetune-weight-decay-control-v1', purpose='diagnostic_control',
                      changed_parameter='training.weight_decay', reference_value=0.0001, control_value=0.0,
                      parent_sha256='b'*64, reference_sha256='d'*64)
    scope['finetune_control'] = ft_control
    meta['execution_settings']['campaign']['finetune_control'] = ft_control
    meta['source_config']['training']['weight_decay'] = 0.0
    path.write_text(json.dumps(payload),encoding='utf-8')
    ft_out = f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'finetune_wd_zero_v1_origin.yaml',purpose='diagnostic_control')
    assert yaml.safe_load(ft_out.read_text())['model_scope']['finetune_control'] == ft_control
    monkeypatch.setattr(f,'register_facex_export',lambda *a: pytest.fail('Registration before validation'))
    meta['source_config']['training']['weight_decay'] = .0001
    with pytest.raises(ValueError,match='regularization'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'bad_ft.yaml',purpose='diagnostic_control')
    meta['source_config']['training']['weight_decay'] = 0.0
    scope['finetune_control']['schema'] = 'wrong-schema'
    path.write_text(json.dumps(payload),encoding='utf-8')
    with pytest.raises(ValueError,match='provenance'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'bad_schema.yaml',purpose='diagnostic_control')
    scope.pop('finetune_control')
    meta['execution_settings']['campaign'].pop('finetune_control')
    meta['source_config']['training']['weight_decay'] = .0001
    path.write_text(json.dumps(payload),encoding='utf-8')
    # Old parent_control inventory (without finetune_control) must never claim finetune_wd_zero output YAML.
    with pytest.raises(ValueError,match='finetune_wd_zero'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'finetune_wd_zero_v1_origin.yaml',purpose='diagnostic_control')
    with pytest.raises(ValueError,match='origin_only'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'bad.yaml',purpose='diagnostic_control',origin_only=False)
    meta['source_config']['training']['weight_decay'] = 0
    with pytest.raises(ValueError,match='regularization'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'bad.yaml',purpose='diagnostic_control')
    meta['source_config']['training']['weight_decay'] = .0001
    meta['source_config']['parent_hash'] = 'c'*64
    with pytest.raises(ValueError,match='lineage'):
        f.write_inventory_config(path,'baseline',tmp_path,tmp_path/'bad.yaml',purpose='diagnostic_control')


@pytest.fixture
def wd_reports(tmp_path, monkeypatch):
    import pandas as pd
    from types import SimpleNamespace
    from research.experiments import facex_comparison as cmp
    from research.experiments.facex_inputs import input_transform_from_metadata

    alias = 'survface_magface_full_fr_resize_only_s8972'
    parent_sha = '6' * 64
    ref_sha = 'a' * 64
    ctrl_sha = 'f' * 64
    binding = dict(path='parent_wd0.pt', sha256=parent_sha, reference=dict(path='old.pt', sha256='3' * 64))
    ft_control = dict(
        schema='facex-finetune-weight-decay-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay',
        reference_value=0.0001,
        control_value=0.0,
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=ref_sha,
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )

    def make_report(run_uid, uid, wd, *, include_ft=False, pop_hash='pop1', handoff_hash='ho1',
                    tpir=0.2, fpir_override=None, mated=60423, drop_one=False):
        policy = dict(method='resize_only', interpolation='bicubic', input_size=[112, 112],
                      color='BGR', geometry='full_crop_stretch', face_detection='none')
        preprocessing = {'alignment_policy': policy}
        folder = tmp_path / f'{uid}-{pop_hash}'
        folder.mkdir(exist_ok=True)
        ledger = folder / 'image_hashes.jsonl'
        ledger.write_text(json.dumps(dict(image_id='sample', sha256='b' * 64)) + '\n', encoding='utf-8')
        snapshot = dict(status='completed', dataset='survface', embedding_dim=1024, model_uid=uid,
                        population_hash=pop_hash, transform=input_transform_from_metadata({'preprocessing': preprocessing}),
                        files={ledger.name: f.sha256_file(ledger)})
        manifest_path = folder / 'manifest.json'
        manifest_path.write_text(json.dumps(snapshot), encoding='utf-8')
        (folder / 'COMPLETED').touch()
        scope = dict(
            purpose='diagnostic_control',
            evaluation_phase='origin_reference',
            calibration_unseen_in_fr=False,
            parent_binding=copy.deepcopy(binding),
            populations={'survface': {'local_training': [5319, 220888]}},
        )
        if include_ft:
            scope['finetune_control'] = copy.deepcopy(ft_control)
        manifest = dict(
            status='completed',
            run_uid=run_uid,
            contract=dict(
                config=dict(
                    project_root=str(tmp_path),
                    models={alias: dict(spec=f'{uid}.json')},
                    model_scope=scope,
                ),
                inputs=dict(
                    inputs={f'{alias}/survface': dict(path=str(folder), manifest_sha256=f.sha256_file(manifest_path))},
                    identity=dict(
                        models={alias: uid},
                        datasets=['survface'],
                        handoff=handoff_hash,
                        populations={'survface': pop_hash},
                    )
                ),
            ),
        )
        rates = [0.01, 0.05, 0.10] if drop_one else [0.01, 0.05, 0.10, 0.20]
        metrics = pd.DataFrame([
            dict(
                dataset='survface',
                compression_profile='origin_1024',
                method='global_safe',
                target_fpir=r,
                model_uid=uid,
                mated_count=mated,
                non_mated_count=121736,
                origin_test_roc_tpir_at_20=tpir,
                origin_test_roc_fpir=fpir_override if fpir_override is not None else r * 0.99,
                unknown_cosine_ge_095_count=10,
            )
            for r in rates
        ])
        meta = dict(
            preprocessing=preprocessing,
            dataset='survface',
            head='magface',
            seed=8972,
            epochs=40,
            parent_hash=parent_sha,
            source_sha256=ctrl_sha if include_ft else ref_sha,
            source_config=dict(parent_hash=parent_sha, training=dict(weight_decay=wd)),
            execution_settings=dict(campaign=dict(
                parent_binding=copy.deepcopy(binding),
                **({'finetune_control': copy.deepcopy(ft_control)} if include_ft else {}),
            )),
        )
        return dict(manifest=manifest, metrics=metrics), meta

    ref_res, ref_meta = make_report('facex-ref', 'magface-ref', 0.0001, include_ft=False, tpir=0.003)
    ctrl_res, ctrl_meta = make_report('facex-ctrl', 'magface-ctrl', 0.0, include_ft=True, tpir=0.25)
    meta_by_uid = {'magface-ref': ref_meta, 'magface-ctrl': ctrl_meta}

    monkeypatch.setattr(
        cmp,
        '_load_report_export_meta',
        lambda manifest, a, expected_uid: (SimpleNamespace(model_uid=expected_uid), meta_by_uid[expected_uid]),
    )
    return make_report, ref_res, ctrl_res, meta_by_uid


def test_compare_finetune_wd_zero_reports_verifies_provenance_and_rejects_past_reports(wd_reports):
    from research.experiments import facex_comparison as cmp
    make_report, ref_res, ctrl_res, meta_by_uid = wd_reports
    ctrl_meta = meta_by_uid['magface-ctrl']
    table = cmp.compare_finetune_wd_zero_reports(ref_res, ctrl_res)
    assert len(table) == 4
    assert list(table['target_fpir']) == [0.20, 0.10, 0.05, 0.01]
    assert table.iloc[0]['ctrl_tpir_pct'] == pytest.approx(25.0)
    assert table.iloc[0]['ucface_table_i_tpir_pct'] == pytest.approx(29.85)
    with pytest.raises(ValueError, match='requires verified'):
        cmp.compare_finetune_wd_zero_reports(ref_res, ctrl_res, verify_exports=False)

    # Reject past report lacking finetune_control provenance
    bad_no_ft, _ = make_report('facex-other', 'magface-ctrl', 0.0001, include_ft=False)
    with pytest.raises(ValueError, match='finetune_wd_zero_control provenance'):
        cmp.compare_finetune_wd_zero_reports(ref_res, bad_no_ft)

    # Reject mismatched population hash
    bad_pop, _ = make_report('facex-ctrl', 'magface-ctrl', 0.0, include_ft=True, pop_hash='pop2')
    with pytest.raises(ValueError, match='population'):
        cmp.compare_finetune_wd_zero_reports(ref_res, bad_pop)

    # Reject wrong weight_decay inside control export metadata
    meta_by_uid['magface-ctrl'] = copy.deepcopy(ctrl_meta)
    meta_by_uid['magface-ctrl']['source_config']['training']['weight_decay'] = 0.0001
    with pytest.raises(ValueError, match='weight_decay=0.0'):
        cmp.compare_finetune_wd_zero_reports(ref_res, ctrl_res)
    meta_by_uid['magface-ctrl'] = ctrl_meta

    # Reject missing operating point or exceeded FPIR or mismatched cohort counts
    bad_drop, _ = make_report('facex-ctrl', 'magface-ctrl', 0.0, include_ft=True, drop_one=True)
    with pytest.raises(ValueError, match='four FPIR'):
        cmp.compare_finetune_wd_zero_reports(ref_res, bad_drop)
    bad_fpir, _ = make_report('facex-ctrl', 'magface-ctrl', 0.0, include_ft=True, fpir_override=0.5)
    with pytest.raises(ValueError, match='target FPIR'):
        cmp.compare_finetune_wd_zero_reports(ref_res, bad_fpir)
    bad_mated, _ = make_report('facex-ctrl', 'magface-ctrl', 0.0, include_ft=True, mated=60000)
    with pytest.raises(ValueError, match='cohort counts'):
        cmp.compare_finetune_wd_zero_reports(ref_res, bad_mated)

    # Verify against actual historical reports on disk if available (exact reproduction from v2 review)
    real_ref = Path('F:/ronbun_results/facex_workflow/reports/facex-1587c845c7c2c5f137132e9c')
    real_past = Path('F:/ronbun_results/facex_workflow/reports/facex-d4e520807eb04e6b5a376bfb')
    if real_ref.is_dir() and real_past.is_dir():
        from research.experiments.facex_workflow import read_results
        with pytest.raises(ValueError, match='finetune_wd_zero_control provenance'):
            cmp.compare_finetune_wd_zero_reports(read_results(real_ref), read_results(real_past))


@pytest.mark.parametrize(('change', 'error'), [
    ('missing_pin', 'pinned SurvFace input manifest'),
    ('wrong_pin', 'input manifest SHA-256'),
    ('incomplete', 'Incomplete SurvFace input'),
    ('wrong_model', 'input model'),
    ('wrong_population', 'population'),
    ('unrecorded_ledger', 'image ledger'),
    ('modified_ledger', 'image ledger'),
    ('different_images', 'image ledgers differ'),
    ('wrong_transform', 'transform differs from its export'),
    ('different_transforms', 'input transforms differ'),
])
def test_wd_comparison_binds_actual_input_artifacts(wd_reports, change, error):
    from research.experiments.facex_comparison import compare_finetune_wd_zero_reports
    _, ref, ctrl, metadata = wd_reports
    pins = ctrl['manifest']['contract']['inputs']['inputs']
    entry = next(iter(pins.values()))
    folder = Path(entry['path'])
    manifest = folder / 'manifest.json'
    snapshot = json.loads(manifest.read_bytes())
    ledger = folder / 'image_hashes.jsonl'
    if change == 'incomplete':
        (folder / 'COMPLETED').unlink()
    elif change == 'wrong_model':
        snapshot['model_uid'] = 'magface-ref'
    elif change == 'wrong_population':
        snapshot['population_hash'] = 'other'
    elif change == 'unrecorded_ledger':
        del snapshot['files'][ledger.name]
    elif change in ('modified_ledger', 'different_images'):
        records = json.loads(ledger.read_bytes())
        records['sha256'] = 'c' * 64  # same input ID and population, different image bytes
        ledger.write_text(json.dumps(records) + '\n', encoding='utf-8')
        if change == 'different_images':
            snapshot['files'][ledger.name] = f.sha256_file(ledger)
    elif change in ('wrong_transform', 'different_transforms'):
        snapshot['transform']['interpolation'] = 'bilinear'
        if change == 'different_transforms':
            metadata['magface-ctrl']['preprocessing']['alignment_policy']['interpolation'] = 'bilinear'
    manifest.write_text(json.dumps(snapshot), encoding='utf-8')
    entry['manifest_sha256'] = f.sha256_file(manifest)
    if change == 'wrong_pin':
        entry['manifest_sha256'] = 'e' * 64
    elif change == 'missing_pin':
        pins.clear()
    with pytest.raises(ValueError, match=error):
        compare_finetune_wd_zero_reports(ref, ctrl)


@pytest.mark.parametrize(('change', 'error'), [
    (None, None), ('missing_pin', 'pinned model inventory'), ('wrong_pin', 'inventory SHA-256'),
    ('old_scope', 'Inventory selection or scope'), ('duplicate_row', 'partial model inventory'),
    ('wrong_alias', 'unplanned model'), ('outside_plan', 'selected plan'),
    ('different_export', 'Inventory export path'), ('wrong_digest', 'Inventory export path or SHA-256'),
    ('wrong_source', 'source checkpoint'), ('wrong_source_digest', 'source checkpoint'),
    ('wrong_dataset', 'evaluation dataset'), ('extra_model', 'single inventory entry'), ('different_uid', 'Model spec UID'),
])
def test_wd_report_binds_inventory_to_model_spec_and_export(tmp_path, monkeypatch, change, error):
    from research.embeddings import facex_zoo
    from research.embeddings.manifests import write_model_spec
    from research.experiments.facex_comparison import _load_report_export_meta

    alias = 'survface_magface_full_fr_resize_only_s8972'
    plan = dict(run_id=alias, dataset='survface', head='magface', recipe='full_fr_resize_only', seed=8972)
    path = tmp_path / 'trained.pt'
    path.write_bytes(b'weight fixture')
    meta = dict(plan, sha256=f.sha256_file(path), parent_hash='1' * 64, source_sha256='2' * 64,
                source_checkpoint=str(tmp_path / 'epoch40.pt'), feat_dim=1024,
                source_config={'backbone': {'type': 'MobileFaceNet'}})
    monkeypatch.setattr(facex_zoo, '_read_validated_export', lambda file: (Path(file), meta, {}))
    spec = facex_zoo._spec_from_metadata(path, meta, 'rgb')
    spec_path = write_model_spec(tmp_path / 'spec.json', spec)
    scope = dict(purpose='diagnostic_control', finetune_control={'control_value': 0.0})
    row = dict(plan, completed=True, export=str(path), sha256=meta['sha256'], source_sha256=meta['source_sha256'],
               source_checkpoint=meta['source_checkpoint'], training_dataset='survface', evaluation_datasets=['survface'])
    inventory = dict(schema='facex-model-inventory-v2', status='completed', models=[row],
                     selection=dict(schema='facex-selection-v2', purpose='diagnostic_control',
                                    reproduction_scope=copy.deepcopy(scope), rows=[plan]))
    cfg = dict(project_root=str(tmp_path), model_scope={**scope, 'evaluation_phase': 'origin_reference'},
               models={alias: dict(spec=spec_path.name, training_dataset='survface', evaluation_datasets=['survface'])})
    uid = spec.model_uid
    if change == 'old_scope':
        del inventory['selection']['reproduction_scope']['finetune_control']
    elif change == 'duplicate_row':
        inventory['models'].append(row)
    elif change == 'wrong_alias':
        row['run_id'] = 'other'
    elif change == 'outside_plan':
        row['recipe'] = 'resize_only'
    elif change == 'different_export':
        other = tmp_path / 'other.pt'
        other.write_bytes(path.read_bytes())
        row['export'] = str(other)  # even a valid digest is insufficient for a different export path
    elif change == 'wrong_digest':
        row['sha256'] = 'e' * 64
    elif change == 'wrong_source':
        row['source_checkpoint'] = str(tmp_path / 'other_epoch40.pt')
    elif change == 'wrong_source_digest':
        row['source_sha256'] = 'c' * 64
    elif change == 'wrong_dataset':
        row['evaluation_datasets'] = ['lfw']
    elif change == 'extra_model':
        cfg['models']['extra'] = cfg['models'][alias]
    elif change == 'different_uid':
        uid = 'magface-other'
    pinned = tmp_path / 'inventory.json'
    pinned.write_text(json.dumps(inventory), encoding='utf-8')
    if change != 'missing_pin':
        cfg['model_inventory'] = dict(path=str(pinned), sha256='e' * 64 if change == 'wrong_pin' else f.sha256_file(pinned))
    manifest = dict(contract=dict(config=cfg))
    if error:
        with pytest.raises(ValueError, match=error):
            _load_report_export_meta(manifest, alias, uid)
    else:
        assert _load_report_export_meta(manifest, alias, uid)[0].model_uid == spec.model_uid


def test_output_bn_control_inventory_registration_and_rejections(tmp_path, inventory, monkeypatch):
    import torch

    path, payload, meta = inventory
    binding = dict(path='new_parent.pt', sha256='b' * 64, reference=dict(path='old_parent.pt', sha256='a' * 64))
    ft_control = dict(
        schema='facex-finetune-output-bn-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.output_bn_freeze_bias+output_bn_weight_decay',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'output_bn_weight_decay': None},
        control_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
        parent_sha256='b' * 64,
        reference_sha256='d' * 64,
    )
    scope = payload['selection']['reproduction_scope']
    scope.update(
        purpose='diagnostic_control',
        parent_binding=binding,
        calibration_unseen_in_fr=False,
        populations={'survface': {'local_training': [5319, 220888]}},
        finetune_control=copy.deepcopy(ft_control),
    )
    payload['selection']['purpose'] = 'diagnostic_control'
    for row in (payload['selection']['rows'][0], payload['models'][0]):
        row.update(run_id='survface_magface_full_fr_resize_only_s8972', dataset='survface', head='magface', recipe='full_fr_resize_only')
    payload['models'][0].update(training_dataset='survface', evaluation_datasets=['survface'])
    meta.update(
        dataset='survface',
        head='magface',
        parent_hash='b' * 64,
        execution_settings={
            'campaign': {'parent_binding': copy.deepcopy(binding), 'finetune_control': copy.deepcopy(ft_control)},
            'training': {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
        },
        protocol_record={'images': 220888, 'policy': 'paper_full_fr_training_v1'},
    )
    meta['source_config'].update(
        dataset={'num_classes': 5319},
        parent_hash='b' * 64,
        training={'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
    )
    path.write_text(json.dumps(payload), encoding='utf-8')
    weights = {'bn.bias': torch.zeros(1024)}
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    out = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_output_bn_v1_origin.yaml', purpose='diagnostic_control')
    loaded_cfg = yaml.safe_load(out.read_text(encoding='utf-8'))
    assert loaded_cfg['model_scope']['finetune_control'] == ft_control

    # Nonzero or missing bn.bias must be rejected.
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {'bn.bias': torch.ones(4)}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'missing_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    # Wrong regularization settings or YAML filename guard must be rejected.
    meta['source_config']['training']['output_bn_freeze_bias'] = False
    with pytest.raises(ValueError, match='output_bn_freeze_bias=True'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_reg.yaml', purpose='diagnostic_control')
    meta['source_config']['training']['output_bn_freeze_bias'] = True

    meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0001
    with pytest.raises(ValueError, match='output_bn_weight_decay=0.0'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_exec.yaml', purpose='diagnostic_control')
    meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0

    scope.pop('finetune_control')
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='finetune_output_bn'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_output_bn_v1_origin.yaml', purpose='diagnostic_control')


def test_compare_finetune_output_bn_reports_two_and_three_way_and_rejections(wd_reports, monkeypatch):
    import torch
    from research.experiments import facex_comparison as cmp

    make_report, ref_res, wd0_res, meta_by_uid = wd_reports
    obn_res, obn_meta = make_report('facex-obn', 'magface-obn', 0.0001, include_ft=False, tpir=0.22)
    binding = copy.deepcopy(wd0_res['manifest']['contract']['config']['model_scope']['parent_binding'])
    parent_sha = binding['sha256']
    obn_ft = dict(
        schema='facex-finetune-output-bn-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.output_bn_freeze_bias+output_bn_weight_decay',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'output_bn_weight_decay': None},
        control_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=obn_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    obn_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['source_sha256'] = '9' * 64
    obn_meta['source_config']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    obn_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['execution_settings']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    meta_by_uid['magface-obn'] = obn_meta

    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    two_way = cmp.compare_finetune_output_bn_reports(ref_res, obn_res)
    assert list(two_way['target_fpir']) == [0.20, 0.10, 0.05, 0.01]
    assert two_way.iloc[0]['ctrl_tpir_pct'] == pytest.approx(22.0)
    assert two_way.iloc[0]['ref_tpir_pct'] == pytest.approx(0.3)
    assert 'wd0_tpir_pct' not in two_way.columns

    three_way = cmp.compare_finetune_output_bn_reports(ref_res, obn_res, wd_zero_result=wd0_res)
    assert three_way.iloc[0]['wd0_tpir_pct'] == pytest.approx(25.0)
    assert three_way.iloc[0]['ctrl_minus_wd0_pp'] == pytest.approx(-3.0)
    assert three_way.iloc[0]['ucface_table_i_tpir_pct'] == pytest.approx(29.85)

    # Reject nonzero or missing bn.bias in exported weights.
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.tensor([0.1, 0.0])})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    # Reject wrong schema or metadata drift.
    with pytest.raises(ValueError, match='finetune_output_bn_control provenance'):
        cmp.compare_finetune_output_bn_reports(ref_res, wd0_res)
    obn_meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0001
    with pytest.raises(ValueError, match='output BN control execution_settings'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res)
    obn_meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0
    obn_meta['source_config']['training']['output_bn_freeze_bias'] = False
    with pytest.raises(ValueError, match='output BN control source_config'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res)
    obn_meta['source_config']['training']['output_bn_freeze_bias'] = True

    # Reject passing same report as both wd_zero and output_bn.
    with pytest.raises(ValueError, match='finetune_wd_zero_control provenance'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res, wd_zero_result=obn_res)

    # Reject mismatched input transforms between wd_zero and output_bn.
    bad_tf_wd0, bad_tf_meta = make_report('facex-wd0-badtf', 'magface-wd0-badtf', 0.0, include_ft=True, tpir=0.25)
    meta_by_uid['magface-wd0-badtf'] = bad_tf_meta
    bad_tf_entry = next(iter(bad_tf_wd0['manifest']['contract']['inputs']['inputs'].values()))
    bad_tf_dir = Path(bad_tf_entry['path'])
    bad_tf_snap = json.loads((bad_tf_dir / 'manifest.json').read_bytes())
    bad_tf_snap['transform']['interpolation'] = 'bilinear'
    (bad_tf_dir / 'manifest.json').write_text(json.dumps(bad_tf_snap), encoding='utf-8')
    bad_tf_entry['manifest_sha256'] = f.sha256_file(bad_tf_dir / 'manifest.json')
    bad_tf_meta['preprocessing']['alignment_policy']['interpolation'] = 'bilinear'
    with pytest.raises(ValueError, match='input transforms differ'):
        cmp.compare_finetune_output_bn_reports(ref_res, obn_res, wd_zero_result=bad_tf_wd0)


def test_wd_zero_freeze_bias_control_inventory_registration_and_rejections(tmp_path, inventory, monkeypatch):
    import torch

    path, payload, meta = inventory
    binding = dict(path='new_parent.pt', sha256='b' * 64, reference=dict(path='old_parent.pt', sha256='a' * 64))
    ft_control = dict(
        schema='facex-finetune-wd-zero-freeze-bias-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True},
        parent_sha256='b' * 64,
        reference_sha256='d' * 64,
    )
    scope = payload['selection']['reproduction_scope']
    scope.update(
        purpose='diagnostic_control',
        parent_binding=binding,
        calibration_unseen_in_fr=False,
        populations={'survface': {'local_training': [5319, 220888]}},
        finetune_control=copy.deepcopy(ft_control),
    )
    payload['selection']['purpose'] = 'diagnostic_control'
    for row in (payload['selection']['rows'][0], payload['models'][0]):
        row.update(run_id='survface_magface_full_fr_resize_only_s8972', dataset='survface', head='magface', recipe='full_fr_resize_only')
    payload['models'][0].update(training_dataset='survface', evaluation_datasets=['survface'])
    meta.update(
        dataset='survface',
        head='magface',
        parent_hash='b' * 64,
        execution_settings={
            'campaign': {'parent_binding': copy.deepcopy(binding), 'finetune_control': copy.deepcopy(ft_control)},
            'training': {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None},
        },
        protocol_record={'images': 220888, 'policy': 'paper_full_fr_training_v1'},
    )
    meta['source_config'].update(
        dataset={'num_classes': 5319},
        parent_hash='b' * 64,
        training={'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None},
    )
    path.write_text(json.dumps(payload), encoding='utf-8')
    weights = {'bn.bias': torch.zeros(1024)}
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    out = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_wd_zero_freeze_bias_v1_origin.yaml', purpose='diagnostic_control')
    loaded_cfg = yaml.safe_load(out.read_text(encoding='utf-8'))
    assert loaded_cfg['model_scope']['finetune_control'] == ft_control

    # Substring guard: finetune_wd_zero_v1_origin.yaml must reject Stage-3 schema, and vice versa.
    with pytest.raises(ValueError, match='finetune_wd_zero output config requires'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_wd_zero_v1_origin.yaml', purpose='diagnostic_control')

    # Nonzero or missing bn.bias must be rejected.
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {'bn.bias': torch.ones(4)}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'missing_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    # Wrong weight_decay, output_bn_freeze_bias, or non-None output_bn_weight_decay must be rejected.
    meta['source_config']['training']['weight_decay'] = 0.0001
    with pytest.raises(ValueError, match='regularization differs'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_wd.yaml', purpose='diagnostic_control')
    meta['source_config']['training']['weight_decay'] = 0.0

    meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0
    with pytest.raises(ValueError, match='output_bn_weight_decay=None'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_exec_obn.yaml', purpose='diagnostic_control')
    meta['execution_settings']['training']['output_bn_weight_decay'] = None

    meta['source_config']['training']['output_bn_freeze_bias'] = False
    with pytest.raises(ValueError, match='output_bn_freeze_bias=True'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'bad_src_freeze.yaml', purpose='diagnostic_control')
    meta['source_config']['training']['output_bn_freeze_bias'] = True

    # Stage-1 schema must reject Stage-3 filename AND reject output_bn_freeze_bias=True.
    wd0_control = dict(
        schema='facex-finetune-weight-decay-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay',
        reference_value=0.0001,
        control_value=0.0,
        parent_sha256='b' * 64,
        reference_sha256='d' * 64,
    )
    scope['finetune_control'] = copy.deepcopy(wd0_control)
    meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(wd0_control)
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='finetune_wd_zero_freeze_bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_wd_zero_freeze_bias_v1_origin.yaml', purpose='diagnostic_control')
    with pytest.raises(ValueError, match='output_bn_freeze_bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_wd_zero_v1_origin.yaml', purpose='diagnostic_control')


def test_compare_finetune_wd_zero_freeze_bias_reports_two_three_four_way_and_rejections(wd_reports, monkeypatch):
    import torch
    from research.experiments import facex_comparison as cmp

    make_report, ref_res, wd0_res, meta_by_uid = wd_reports
    wzb_res, wzb_meta = make_report('facex-wzb', 'magface-wzb', 0.0, include_ft=False, tpir=0.27)
    obn_res, obn_meta = make_report('facex-obn', 'magface-obn', 0.0001, include_ft=False, tpir=0.14)
    binding = copy.deepcopy(wd0_res['manifest']['contract']['config']['model_scope']['parent_binding'])
    parent_sha = binding['sha256']

    wzb_ft = dict(
        schema='facex-finetune-wd-zero-freeze-bias-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=wzb_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    wzb_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(wzb_ft)
    wzb_meta['source_sha256'] = '7' * 64
    wzb_meta['source_config']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    wzb_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(wzb_ft)
    wzb_meta['execution_settings']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    meta_by_uid['magface-wzb'] = wzb_meta

    obn_ft = dict(
        schema='facex-finetune-output-bn-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.output_bn_freeze_bias+output_bn_weight_decay',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'output_bn_weight_decay': None},
        control_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=obn_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    obn_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['source_sha256'] = '9' * 64
    obn_meta['source_config']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    obn_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['execution_settings']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    meta_by_uid['magface-obn'] = obn_meta

    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    two_way = cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
    assert list(two_way['target_fpir']) == [0.20, 0.10, 0.05, 0.01]
    assert two_way.iloc[0]['ctrl_tpir_pct'] == pytest.approx(27.0)
    assert two_way.iloc[0]['ref_tpir_pct'] == pytest.approx(0.3)
    assert 'wd0_tpir_pct' not in two_way.columns
    assert 'output_bn_tpir_pct' not in two_way.columns

    three_way = cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res, wd_zero_result=wd0_res)
    assert three_way.iloc[0]['wd0_tpir_pct'] == pytest.approx(25.0)
    assert three_way.iloc[0]['ctrl_minus_wd0_pp'] == pytest.approx(2.0)
    assert 'output_bn_tpir_pct' not in three_way.columns

    four_way = cmp.compare_finetune_wd_zero_freeze_bias_reports(
        ref_res, wzb_res, wd_zero_result=wd0_res, output_bn_result=obn_res
    )
    assert four_way.iloc[0]['wd0_tpir_pct'] == pytest.approx(25.0)
    assert four_way.iloc[0]['output_bn_tpir_pct'] == pytest.approx(14.0)
    assert four_way.iloc[0]['ctrl_minus_output_bn_pp'] == pytest.approx(13.0)
    assert four_way.iloc[0]['ucface_table_i_tpir_pct'] == pytest.approx(29.85)

    # Reject nonzero or missing bn.bias.
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.tensor([0.1, 0.0])})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    # Reject wrong schema or regularization drift.
    with pytest.raises(ValueError, match='finetune_wd_zero_freeze_bias_control provenance'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, obn_res)
    wzb_meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0
    with pytest.raises(ValueError, match='WD=0 \\+ freeze-bias control execution_settings'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
    wzb_meta['execution_settings']['training']['output_bn_weight_decay'] = None
    wzb_meta['source_config']['training']['output_bn_freeze_bias'] = False
    with pytest.raises(ValueError, match='WD=0 \\+ freeze-bias control source_config'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
    wzb_meta['source_config']['training']['output_bn_freeze_bias'] = True

    # Reject wrong schema in optional peer arguments.
    with pytest.raises(ValueError, match='finetune_wd_zero_control provenance'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res, wd_zero_result=wzb_res)
    with pytest.raises(ValueError, match='finetune_output_bn_control provenance'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res, output_bn_result=wd0_res)

    # Reject mismatched input transforms across comparison arms.
    bad_tf_wd0, bad_tf_meta = make_report('facex-wd0-badtf', 'magface-wd0-badtf', 0.0, include_ft=True, tpir=0.25)
    meta_by_uid['magface-wd0-badtf'] = bad_tf_meta
    bad_tf_entry = next(iter(bad_tf_wd0['manifest']['contract']['inputs']['inputs'].values()))
    bad_tf_dir = Path(bad_tf_entry['path'])
    bad_tf_snap = json.loads((bad_tf_dir / 'manifest.json').read_bytes())
    bad_tf_snap['transform']['interpolation'] = 'bilinear'
    (bad_tf_dir / 'manifest.json').write_text(json.dumps(bad_tf_snap), encoding='utf-8')
    bad_tf_entry['manifest_sha256'] = f.sha256_file(bad_tf_dir / 'manifest.json')
    bad_tf_meta['preprocessing']['alignment_policy']['interpolation'] = 'bilinear'
    with pytest.raises(ValueError, match='input transforms differ'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res, wd_zero_result=bad_tf_wd0)


def test_write_inventory_config_accepts_finetune_detach_margin_and_rejects_violations(tmp_path, inventory, monkeypatch):
    import torch

    path, payload, meta = inventory
    binding = dict(path='new_parent.pt', sha256='b' * 64, reference=dict(path='old_parent.pt', sha256='a' * 64))
    ft_control = dict(
        schema='facex-finetune-detach-margin-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias+heads.magface.detach_margin_norm',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'detach_margin_norm': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'detach_margin_norm': True},
        parent_sha256='b' * 64,
        reference_sha256='d' * 64,
    )
    scope = payload['selection']['reproduction_scope']
    scope.update(
        purpose='diagnostic_control',
        parent_binding=binding,
        calibration_unseen_in_fr=False,
        populations={'survface': {'local_training': [5319, 220888]}},
        finetune_control=copy.deepcopy(ft_control),
    )
    payload['selection']['purpose'] = 'diagnostic_control'
    for row in (payload['selection']['rows'][0], payload['models'][0]):
        row.update(run_id='survface_magface_full_fr_resize_only_s8972', dataset='survface', head='magface', recipe='full_fr_resize_only')
    payload['models'][0].update(training_dataset='survface', evaluation_datasets=['survface'])
    meta.update(
        dataset='survface',
        head='magface',
        parent_hash='b' * 64,
        execution_settings={
            'campaign': {'parent_binding': copy.deepcopy(binding), 'finetune_control': copy.deepcopy(ft_control)},
            'training': {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None},
            'heads': {'magface': {'detach_margin_norm': True}},
        },
        protocol_record={'images': 220888, 'policy': 'paper_full_fr_training_v1'},
    )
    meta['source_config'].update(
        dataset={'num_classes': 5319},
        parent_hash='b' * 64,
        head={'detach_margin_norm': True},
        training={'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None},
    )
    path.write_text(json.dumps(payload), encoding='utf-8')
    weights = {'bn.bias': torch.zeros(1024)}
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    out = f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_detach_margin_v1_origin.yaml', purpose='diagnostic_control')
    loaded_cfg = yaml.safe_load(out.read_text(encoding='utf-8'))
    assert loaded_cfg['model_scope']['finetune_control'] == ft_control

    # Substring guards must separate B-1 from Stage 1 and Stage 3 filenames.
    for other in ('finetune_wd_zero_v1_origin.yaml', 'finetune_wd_zero_freeze_bias_v1_origin.yaml'):
        with pytest.raises(ValueError, match='provenance|training.weight_decay=0.0'):
            f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / other, purpose='diagnostic_control')

    # Reject nonzero/missing bn.bias, wrong regularization, or False/missing detach_margin_norm.
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {'bn.bias': torch.ones(4)}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'dm_bad_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, {}))
    with pytest.raises(ValueError, match='bn.bias'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'dm_miss_bias.yaml', purpose='diagnostic_control')
    monkeypatch.setattr(f, '_read_validated_export', lambda p: (Path(p), meta, weights))

    meta['source_config']['head']['detach_margin_norm'] = False
    with pytest.raises(ValueError, match='detach_margin_norm=True'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'dm_bad_src_head.yaml', purpose='diagnostic_control')
    meta['source_config']['head']['detach_margin_norm'] = True

    meta['execution_settings']['heads']['magface']['detach_margin_norm'] = False
    with pytest.raises(ValueError, match='detach_margin_norm=True'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'dm_bad_exec_head.yaml', purpose='diagnostic_control')
    meta['execution_settings']['heads']['magface']['detach_margin_norm'] = True

    meta['execution_settings']['training']['output_bn_weight_decay'] = 0.0
    with pytest.raises(ValueError, match='output_bn_weight_decay=None'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'dm_bad_obn.yaml', purpose='diagnostic_control')
    meta['execution_settings']['training']['output_bn_weight_decay'] = None

    # Stage 3 schema must reject B-1 filename AND reject leaked detach_margin_norm=True.
    wzb_ft = dict(
        schema='facex-finetune-wd-zero-freeze-bias-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True},
        parent_sha256='b' * 64,
        reference_sha256='d' * 64,
    )
    scope['finetune_control'] = copy.deepcopy(wzb_ft)
    meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(wzb_ft)
    path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='finetune_detach_margin'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_detach_margin_v1_origin.yaml', purpose='diagnostic_control')
    with pytest.raises(ValueError, match='detach_margin_norm'):
        f.write_inventory_config(path, 'baseline', tmp_path, tmp_path / 'finetune_wd_zero_freeze_bias_v1_origin.yaml', purpose='diagnostic_control')


def test_compare_finetune_detach_margin_reports_two_three_four_way_and_rejections(wd_reports, monkeypatch):
    import torch
    from research.experiments import facex_comparison as cmp

    make_report, ref_res, wd0_res, meta_by_uid = wd_reports
    dm_res, dm_meta = make_report('facex-dm', 'magface-dm', 0.0, include_ft=False, tpir=0.31)
    wzb_res, wzb_meta = make_report('facex-wzb2', 'magface-wzb2', 0.0, include_ft=False, tpir=0.27)
    obn_res, obn_meta = make_report('facex-obn2', 'magface-obn2', 0.0001, include_ft=False, tpir=0.14)
    binding = copy.deepcopy(wd0_res['manifest']['contract']['config']['model_scope']['parent_binding'])
    parent_sha = binding['sha256']

    dm_ft = dict(
        schema='facex-finetune-detach-margin-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias+heads.magface.detach_margin_norm',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'detach_margin_norm': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'detach_margin_norm': True},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=dm_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    dm_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(dm_ft)
    dm_meta['source_sha256'] = '8' * 64
    dm_meta['source_config']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    dm_meta['source_config']['head'] = {'detach_margin_norm': True}
    dm_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(dm_ft)
    dm_meta['execution_settings']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    dm_meta['execution_settings']['heads'] = {'magface': {'detach_margin_norm': True}}
    meta_by_uid['magface-dm'] = dm_meta

    wzb_ft = dict(
        schema='facex-finetune-wd-zero-freeze-bias-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.weight_decay+output_bn_freeze_bias',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False},
        control_value={'weight_decay': 0.0, 'output_bn_freeze_bias': True},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=wzb_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    wzb_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(wzb_ft)
    wzb_meta['source_sha256'] = '7' * 64
    wzb_meta['source_config']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    wzb_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(wzb_ft)
    wzb_meta['execution_settings']['training'] = {'weight_decay': 0.0, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': None}
    meta_by_uid['magface-wzb2'] = wzb_meta

    obn_ft = dict(
        schema='facex-finetune-output-bn-control-v1',
        purpose='diagnostic_control',
        changed_parameter='training.output_bn_freeze_bias+output_bn_weight_decay',
        reference_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': False, 'output_bn_weight_decay': None},
        control_value={'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0},
        parent_sha256=parent_sha,
        reference_selection='followup/selection.json',
        reference_selection_sha256='4' * 64,
        reference_checkpoint='followup/epoch_40.pt',
        reference_sha256=obn_meta['source_sha256'],
        reference_model_uid='magface-ref',
        reference_report='F:/ronbun_results/facex_workflow/reports/facex-ref',
    )
    obn_res['manifest']['contract']['config']['model_scope']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['source_sha256'] = '9' * 64
    obn_meta['source_config']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    obn_meta['execution_settings']['campaign']['finetune_control'] = copy.deepcopy(obn_ft)
    obn_meta['execution_settings']['training'] = {'weight_decay': 0.0001, 'output_bn_freeze_bias': True, 'output_bn_weight_decay': 0.0}
    meta_by_uid['magface-obn2'] = obn_meta

    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    two_way = cmp.compare_finetune_detach_margin_reports(ref_res, dm_res)
    assert list(two_way['target_fpir']) == [0.20, 0.10, 0.05, 0.01]
    assert two_way.iloc[0]['ctrl_tpir_pct'] == pytest.approx(31.0)
    assert two_way.iloc[0]['ref_tpir_pct'] == pytest.approx(0.3)

    three_way = cmp.compare_finetune_detach_margin_reports(ref_res, dm_res, wd_zero_result=wd0_res)
    assert three_way.iloc[0]['ctrl_minus_wd0_pp'] == pytest.approx(6.0)

    four_way = cmp.compare_finetune_detach_margin_reports(
        ref_res, dm_res, wd_zero_result=wd0_res, output_bn_result=obn_res
    )
    assert four_way.iloc[0]['ctrl_minus_output_bn_pp'] == pytest.approx(17.0)
    assert four_way.iloc[0]['ucface_table_i_tpir_pct'] == pytest.approx(29.85)

    # Reject nonzero/missing bn.bias, wrong schema, or detach_margin_norm drift/leak.
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.tensor([0.1, 0.0])})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_detach_margin_reports(ref_res, dm_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {})
    with pytest.raises(ValueError, match='bn.bias'):
        cmp.compare_finetune_detach_margin_reports(ref_res, dm_res)
    monkeypatch.setattr(cmp, '_read_export_weights', lambda spec: {'bn.bias': torch.zeros(1024)})

    with pytest.raises(ValueError, match='finetune_detach_margin_control provenance'):
        cmp.compare_finetune_detach_margin_reports(ref_res, wzb_res)

    dm_meta['source_config']['head']['detach_margin_norm'] = False
    with pytest.raises(ValueError, match='detach-margin control source_config'):
        cmp.compare_finetune_detach_margin_reports(ref_res, dm_res)
    dm_meta['source_config']['head']['detach_margin_norm'] = True

    dm_meta['execution_settings']['heads']['magface']['detach_margin_norm'] = False
    with pytest.raises(ValueError, match='detach_margin_norm verification'):
        cmp.compare_finetune_detach_margin_reports(ref_res, dm_res)
    dm_meta['execution_settings']['heads']['magface']['detach_margin_norm'] = True

    with pytest.raises(ValueError, match='finetune_wd_zero_control provenance'):
        cmp.compare_finetune_detach_margin_reports(ref_res, dm_res, wd_zero_result=dm_res)

    # Reject leaked detach_margin_norm=True inside Stage 3 comparison.
    wzb_meta['source_config']['head'] = {'detach_margin_norm': True}
    with pytest.raises(ValueError, match='detach_margin_norm'):
        cmp.compare_finetune_wd_zero_freeze_bias_reports(ref_res, wzb_res)
