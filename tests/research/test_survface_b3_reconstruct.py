"""Synthetic guards. These tests must never read face images or start CUDA."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.calibration.continuous import ContinuousThresholdModel
from research.experiments import survface_b3_reconstruct as rec
from research.experiments import survface_b3_reconstruction_verify as audit


def population():
    return pd.DataFrame(dict(image_id=list("ABCDEFGH"), identity_id=list("arxascby"),
        role=[rec.GAL, "test_gallery", "pq_development", rec.REG, rec.SAFE,
              "test_unknown_probe", rec.FIT, "test_registered_probe"],
        fr_train=list("10110000")))


def test_selection_never_gathers_unused_pixels(monkeypatch):
    monkeypatch.setattr(rec, "COUNTS", {k: (1, 1) for k in rec.COUNTS})
    ids, cal = rec.select_calibration(population())
    assert list(ids) == [0, 3, 4, 6]
    assert list(cal.image_id) == list("ADEG")

    class Pixels:
        dtype = np.uint8
        shape = (8, 1)

        def __len__(self):
            return 8

        def __getitem__(self, indices):
            assert set(indices) <= {0, 3, 4, 6}
            return (indices + 1).reshape((-1, 1))

    padded = list(rec.selected_batches(Pixels(), ids, batch=4))
    assert [x.ravel().tolist() for x, _ in padded] == [[1, 0, 0, 4], [5, 0, 7, 0]]
    with pytest.raises(ValueError, match="unordered"):
        list(rec.selected_batches(Pixels(), ids[::-1], batch=4))


def test_selection_rejects_unknown_identity_overlap(monkeypatch):
    monkeypatch.setattr(rec, "COUNTS", {k: (1, 1) for k in rec.COUNTS})
    pop = population()
    pop.loc[pop.role.eq(rec.SAFE), "identity_id"] = "b"
    with pytest.raises(ValueError, match="partition"):
        rec.select_calibration(pop)


def sample():
    return pd.DataFrame(dict(role=[rec.SAFE, rec.SAFE], sample_id=["a", "b"], identity_id=["1", "2"],
                             is_mated=[False, False], score=[.25, .9], fiqa_score=[.2, .6],
                             winning_gallery_key=["G1", "G2"]))


@pytest.mark.parametrize("profile", list(rec.PROFILES))
@pytest.mark.parametrize("field,value", [
    ("score", np.nextafter(.25, 1.)), ("winning_gallery_key", "G2"), ("fiqa_score", .4),
    ("sample_id", "other"), ("identity_id", "0"),
])
def test_safety_is_exact_even_for_one_ulp(profile, field, value):
    refs = {k: sample() for k in rec.PROFILES}
    frames = {k: sample() for k in rec.PROFILES}
    frames[profile].loc[0, field] = value
    checks = rec.check_safety(frames, refs, 2)
    assert not checks[profile]["passed"]
    assert checks[profile]["differences"][field] == 1
    assert sum(v["passed"] for v in checks.values()) == 1


def test_safety_missing_duplicated_or_reordered_key():
    frames = {k: sample() for k in rec.PROFILES}
    assert all(x["passed"] for x in rec.check_safety(frames, frames, 2).values())
    with pytest.raises(ValueError, match="profiles"):
        rec.check_safety({}, frames, 2)
    refs = {k: v.iloc[::-1].reset_index(drop=True) for k, v in frames.items()}
    assert not any(x["passed"] for x in rec.check_safety(frames, refs, 2).values())
    refs["origin_1024"].loc[1, "sample_id"] = "b"
    with pytest.raises(ValueError, match="cohort"):
        rec.check_safety(frames, refs, 2)


def test_error_stops_before_optimizer(tmp_path, monkeypatch):
    rec.save(tmp_path / "safety_gate.json", {
        "origin_1024": {"passed": True}, "pq_1024_m64_b8": {"passed": False}})
    rec.file_seal(tmp_path, "SCORED.json", ["safety_gate.json"], safety_passed=False)
    monkeypatch.setattr(rec, "fit_continuous_threshold", lambda *a, **k: pytest.fail("called optimizer"))
    with pytest.raises(ValueError, match="STOP"):
        rec.fit_models(tmp_path, {})
    assert not (tmp_path / "FROZEN.json").exists()
    assert not (tmp_path / "threshold_models.json").exists()


def test_no_test_reference_before_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(rec.data, "check", lambda *a: pytest.fail("opened historical scores"))
    with pytest.raises(FileNotFoundError, match="FROZEN"):
        audit.replay(tmp_path)


def test_no_overwrite_and_detect_changed_file(tmp_path):
    rec.save(tmp_path / "models.json", {"a": 1})
    rec.file_seal(tmp_path, "seal.json", ["models.json"])
    rec.validate_seal(tmp_path, "seal.json")
    with pytest.raises(FileExistsError):
        rec.save(tmp_path / "models.json", {"a": 2})
    (tmp_path / "models.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        rec.validate_seal(tmp_path, "seal.json")


def test_postfreeze_replay_checks_every_threshold_and_decision(tmp_path, monkeypatch):
    # One safety, one true score exactly at threshold, one Top-20 miss, two unknowns.
    block = pd.DataFrame(dict(sample_id=list("abcde"),
        role=[rec.SAFE, "test_registered_probe", "test_registered_probe",
              "test_unknown_probe", "test_unknown_probe"],
        is_mated=[False, True, True, False, False], top_k_correct=[False, True, False, False, False],
        score=[.4, .9, .8, .5, .49], true_identity_score=[np.nan, .5, np.nan, np.nan, np.nan],
        fiqa_score=[.5] * 5, threshold=[.5] * 5,
        accepted_top_score=[False, True, True, True, False],
        identification_success=[False, True, False, False, False]))
    table, blocks, models = [], [], {}
    for profile, space in rec.PROFILES.items():
        for rate in rec.TARGETS:
            for method in ("global_safe", *rec.METHODS):
                blocks.append(block.assign(profile=profile, score_space=space, stage=method, target=rate,
                                           calibration_arm=rec.ARM))
                if method in rec.METHODS:
                    table.append(dict(profile=profile, target=rate, stage=method, fp=1, tp=1))
                    models[profile, rate, method] = SimpleNamespace(
                        predict=lambda f: np.full(len(f), .5), settings={"safety_false_accepts": 0},
                        model_uid="mock")
    path = tmp_path / "mock.csv.gz"
    pd.concat(blocks).to_csv(path, index=False, float_format="%.17g")
    pd.DataFrame(table).to_csv(tmp_path / "fixed.csv", index=False)
    for key, value in dict(HISTORY=path, OLD=tmp_path, SCORE_SHA=rec.sha(path),
                           FIXED_SHA=rec.sha(tmp_path / "fixed.csv")).items():
        monkeypatch.setattr(rec, key, value)
    for key, value in dict(CHUNK=5, SAFETY_N=1, UNKNOWN_N=2, MATED_N=2, load_models=lambda out: models).items():
        monkeypatch.setattr(audit, key, value)
    rows = audit.replay(tmp_path)
    assert len(rows) == 16 and all(r["exact"] and r["tp"] == 1 and r["fp"] == 1 for r in rows)
    changed = np.full(5, .5)
    changed[2] = np.nextafter(.5, 1.)
    row = audit.compare_block(block, changed, table[0])
    assert not row["exact"] and row["test_threshold_diffs"] == 1 and row["tp"] == 1
    # Same FP count, different unknown decisions.
    block.loc[[3, 4], "accepted_top_score"] = [False, True]
    row = audit.compare_block(block, np.full(5, .5), table[0])
    assert row["fp"] == row["fp_ref"] and row["test_accept_diffs"] == 2 and not row["exact"]


def test_serialized_hinge_and_constant_predict_identically(tmp_path):
    entries = []
    for profile, target, method in sorted(audit.CELLS):
        quality = method == "continuous_fiqa"
        model = ContinuousThresholdModel(
            method, target, rec.PROFILES[profile], ("fiqa_score",) if quality else (),
            (.2,) if quality else (), (.3,) if quality else (), (-2., 1.) if quality else (),
            (-.1, .2) if quality else (), (.2, .3, .5, -.4) if quality else (.4,), .7, .2, .01,
            dict(fit_non_mated_count=33754, safety_non_mated_count=10929, safety_target_met=True,
                 optimizer_success=True, threshold_fit_on_test=False))
        entries.append(dict(profile=profile, target_fpir=target, method=method,
                            model_uid=model.model_uid, model=model.as_dict()))
    rec.save(tmp_path / "threshold_models.json", dict(
        status="reconstructed", calibration_arm=rec.ARM, historical_plan_sha256=rec.PLAN_SHA,
        backbone_sha256=rec.WEIGHT_SHA, pq64_sha256=rec.CODEC_SHA, quality_sha256=rec.data.QUALITY,
        split_sha256=rec.data.ROLES, threshold_models=entries))
    rec.file_seal(tmp_path, "SCORED.json", [], safety_passed=True)
    rec.file_seal(tmp_path, "FROZEN.json", ["SCORED.json", "threshold_models.json"], models=16)
    restored = audit.load_models(tmp_path)
    for entry in entries:
        train = ContinuousThresholdModel(**entry["model"])
        loaded = restored[entry["profile"], train.target_fpir, train.method]
        assert rec.float_differences(train.predict(sample()), loaded.predict(sample())) == 0
