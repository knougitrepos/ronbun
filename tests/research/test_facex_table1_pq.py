import numpy as np
import pandas as pd
import pytest

from research.experiments import facex_table1_closed as c, facex_table1_pq as run
from research.experiments import facex_table1_report as report, facex_table1_reuse as sv


@pytest.mark.parametrize("ds,head,m", [
    ("survface", "adaface", 32), ("lfw", "arcface", 64), ("tinyface", "unknown", 128),
    ("scface", "arcface", 16), ("tinyface", "cosface", True)
])
def test_reject_unapproved_scope_before_io(ds, head, m, tmp_path):
    with pytest.raises(ValueError, match="scope"):
        c.evaluate(dict(dataset=ds, head=head), None, None, m, tmp_path, True)
    assert not list(tmp_path.iterdir())


def test_cross_identity_ties_and_repeated_genuine_gallery():
    q = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    g = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], np.float32)
    qids, gids = np.array(["a", "x", "b"]), np.array(["a", "a", "b", "x", "x"])
    _, hits, _ = c.origin_scores(q, g, qids, gids)
    assert hits.tolist() == [False, True, False]

    class TieCodec:
        def search_adc(self, src, codes, top_k):
            assert src is q and codes.dtype == np.uint8
            # A single nearest neighbour and even two would wrongly credit query a.
            return (np.array([[0.,0.,0.],[0.,0.,2.],[0.,0.,0.]]),
                    np.array([[0,1,2],[3,4,1],[2,0,1]]))

    _, pq_hits, _ = c.adc_scores(TieCodec(), q, np.zeros((5, 2), np.uint8), qids, gids)
    assert pq_hits.tolist() == hits.tolist()


def test_origin_gate_blocks_one_wrong_count_or_missing_model():
    models, rows = [], []
    for ds, h in c.JOBS:
        cols = ("wo", "with") if ds == "tinyface" else ("avg", "d1", "d2", "d3")
        models.append(dict(dataset=ds, head=h, input_uid=ds+h, run_id=ds+h,
                           origin_counts={k: [1, 400] for k in cols}))
        rows.extend(dict(input_uid=ds+h, condition=k, tp=1, n=400, m=0) for k in cols)
    c.verify_gate(models, rows)
    with pytest.raises(ValueError, match="Missing Origin"):
        c.verify_gate(models[:-1], rows)
    rows[1]["tp"] += 1
    with pytest.raises(ValueError, match="Origin mismatch"):
        c.verify_gate(models, rows)


def test_panel_byte_overlap_blocks_fit(monkeypatch):
    monkeypatch.setitem(c.SPECS, "tinyface", dict(counts={c.DEV: 1, c.GAL: 1, c.PROBE: 1}, classes=1))
    pop = pd.DataFrame(dict(image_id=["i1","i2","i3"], image_path=["a","b","c"],
                            identity_id=["d","t","t"], source_identity_id=["d","t","t"],
                            role=[c.DEV,c.GAL,c.PROBE], fr_train=["1","0","0"]))
    with pytest.raises(ValueError, match="byte overlap"):
        c.validate_roles("tinyface", pop, pd.Series(["A","B","A"]))


def test_fit_excludes_queries_and_gallery(monkeypatch, tmp_path):
    pop = pd.DataFrame(dict(role=[c.PROBE]+[c.DEV]*800+[c.GAL], fr_train=["0"]+["1"]*800+["0"]))
    x = np.ones((802,1024), np.float32)
    x[[0,-1]] = np.nan

    def intercepted(dev, settings, folder, *, seed, min_points):
        assert np.isfinite(dev).all() and dev.shape == (800,1024) and min_points == 39
        assert settings[-1] == dict(family="pq", m=64, nbits=4)
        raise LookupError("development only")

    monkeypatch.setattr(c, "fit_codecs", intercepted)
    with pytest.raises(LookupError, match="development only"):
        c.fit_one("scface",64,pop,x,tmp_path)
    pop.loc[0,"fr_train"] = "1"
    with pytest.raises(ValueError, match="selection"):
        c.fit_one("scface",64,pop,x,tmp_path)


def test_modified_resume_payload_is_rejected(tmp_path):
    model = {"input_uid":"abc"}
    f = tmp_path/"gallery.codes"
    f.write_bytes(b"1234")
    run.finish_unit(tmp_path, "original", model, 64, [], {})
    with pytest.raises(ValueError, match="Mismatched"):
        run.receipt(tmp_path, "wrong", model, 64)
    f.write_bytes(b"1235")
    with pytest.raises(ValueError, match="SHA-256"):
        run.receipt(tmp_path, "original", model, 64)


def test_distinct_fp_not_a_gain():
    rec = dict(fit=372, head="arcface", m=0, target_pct=10, fp=sv.U//10, tp=4606)
    rows = [dict(rec, method=sv.CONST), dict(rec, method=sv.FBCC, fp=rec["fp"]+1)]
    with pytest.raises(ValueError, match="Different false-positive"):
        report.paired_iso(rows)


def test_display_deltas_always_use_after_minus_before():
    cell = report.changes(100*(8848-2880)/sv.N, 100*(2995-2880)/sv.N)
    assert '<span class="worse">압축 −9.88</span>' in cell
    assert '<span class="gain">보정 +0.19</span>' in cell
    assert '<span class="worse">보정 −0.06</span>' in report.changes(2, -0.063)
    assert "압축" not in report.changes(fbcc_delta_pp=0.2)
    assert "보정" not in report.changes(1)
    assert '<span class="flat">압축 0.00</span>' in report.changes(0)


def test_unsafe_output_id():
    with pytest.raises(ValueError):
        run.folder_for("../stage3_fbcc_pq32_b3e10_v1")


def test_matrix_failure_and_resume_preserve_completed_units(tmp_path, monkeypatch):
    models = []
    specs = {}
    for ds in c.SPECS:
        folder = tmp_path/ds/"protocols/shared_v1/fixture"
        folder.mkdir(parents=True)
        (folder/"roles.csv").write_text("role\npq_development\n")
        run.write_json(folder/"protocol.json", dict(roles_sha256=c.sha256_file(folder/"roles.csv")))
        specs[ds] = dict(folder=ds, version="fixture", counts={c.DEV: 1}, bits=4,
                         protocol=c.sha256_file(folder/"protocol.json"))
    for ds, h in c.JOBS:
        names = ["wo", "with"] if ds == "tinyface" else ["avg", "d1", "d2", "d3"]
        models.append(dict(dataset=ds, head=h, input_uid=ds+h, run_id=ds+h,
                           origin_counts={key: [1, 1] for key in names}))
    plan = dict(models=models, keep_raw_results=True)
    run.write_json(tmp_path/"plan.json", plan)
    monkeypatch.setattr(run, "SPECS", specs)
    monkeypatch.setattr(c, "DATA", tmp_path)
    monkeypatch.setattr(c, "roster", lambda *a: (None, None, None, {}))
    monkeypatch.setattr(c, "decode_panel", lambda *a: (np.ones(1), "same"))
    monkeypatch.setattr(c, "extract", lambda *a: np.ones((1, 2), np.float32))
    calls = []

    def evaluation(model, pop, x, m, work, keep, origin_hits=None):
        if m:
            assert (tmp_path/"ORIGIN_VERIFIED.json").is_file()
            assert origin_hits["wo"].tolist() == [True]
            if len(calls) == 9:
                calls.append("interrupted")
                raise RuntimeError("injected interruption")
        calls.append((model["input_uid"], m))
        rows = [dict(input_uid=model["input_uid"], condition=k, m=m, tp=1, n=1)
                for k in model["origin_counts"]]
        return rows, {"wo": np.ones(1, bool)}, {}

    monkeypatch.setattr(c, "evaluate", evaluation)
    with pytest.raises(RuntimeError, match="injected interruption"):
        run.run_matrix(tmp_path, plan, run.Events(tmp_path))
    assert all(m == 0 for _, m in calls[:8])
    assert len(run.run_matrix(tmp_path, plan, run.Events(tmp_path))) == 96
    assert len(calls) == 33 and len(set(calls)) == 33
