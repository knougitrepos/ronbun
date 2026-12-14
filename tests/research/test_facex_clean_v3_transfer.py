import pandas as pd
import pytest

from research.experiments.facex_clean_v3_transfer import (
    OLD_STUDY, checked_geometry, origin_direction_reference, original_main_reference, require_equal,
)
from research.experiments.facex_direction_study import pinned_report
from research.runtime.hashing import sha256_file


def test_geometry_contract_checks_rates_bins_and_denominators():
    summary = {k:dict(images=2*n,aligned=n,fallback=n,align_rate=.5,fallback_rate=.5,
                      reasons={"aligned":n,"ordering":n})
               for k,n in (("all",4),("<16",1),("16–23",1),("24–31",1),(">=32",1))}
    assert checked_geometry(summary,8)["all"]["aligned"] == 4
    with pytest.raises(ValueError, match="coverage"):
        checked_geometry(summary,9)
    with pytest.raises(ValueError, match="coverage"):
        checked_geometry({k:v for k,v in summary.items() if k!="<16"},8)
    summary["<16"]["fallback_rate"] = .7
    with pytest.raises(ValueError, match="rates"):
        checked_geometry(summary,8)
    summary["all"]["aligned"] = 3
    with pytest.raises(ValueError, match="resolution totals"):
        checked_geometry(summary,8)


def test_source_hash_guard(tmp_path):
    f = tmp_path / "record"
    f.write_text("snapshot", encoding="utf-8")
    digest = sha256_file(f)
    require_equal(f, digest)
    f.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Hash verification"):
        require_equal(f, digest)


def test_original_main_operational_join_uses_official_744_key():
    old = pd.read_csv(OLD_STUDY / "partA_survface_summary.csv", float_precision="round_trip")
    one = old.query("head=='adaface' and arm=='raw_full744' and profile=='origin_1024' and stage=='global_safe' and target==.10")
    reference = original_main_reference(pinned_report(),one).iloc[0]
    assert int(reference.tp_official_full744) == int(reference.tp)
    assert int(reference.fp_official_full744) == int(reference.fp)


def test_direction_reference_joins_raw_origin_once():
    old = pd.read_csv(OLD_STUDY / "partB_epoch_trajectory.csv", float_precision="round_trip")
    a = old.query("epoch==40 and policy=='roc' and dataset=='survface' and variant=='raw'").copy()
    a["model_head"] = a["head"]
    a["representation"] = "raw_split372"
    result = origin_direction_reference(a)
    assert len(result) == 16
    assert (result["unknown_top10_length"] == result["unknown_top10_length_old"]).all()
