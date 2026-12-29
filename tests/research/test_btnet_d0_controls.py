"""Boundary tests. Test the file guard callback without registering a permanent process hook."""

import sys
from pathlib import Path
import numpy as np
import os
import pytest

from research.btnet_d0.contract import Hold, RUN
from research.btnet_d0.run import guard_open
from research.btnet_d0.statistics import bootstrap
from research.btnet_d0.diagnose import ordering


def test_entire_cluster_bootstrap_contract():
    ii = np.repeat(np.arange(496), [44] * 205 + [43] * 291)
    assert len(ii) == 21533
    x = np.random.default_rng(11).uniform(size=len(ii))
    a = bootstrap(ii, x - 1.0, x, np.zeros_like(x))
    assert a["loss_pass"] and not a["tail_pass"] and a["status"] == "FAIL"
    assert a["valid"] == 2000 and a["oracle_replicates"] == 32 and a["tail_lower_025"] == 0.0


def test_application_guard(monkeypatch):
    hooks = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    data = Path("F:/fictional/ok.bin")
    seen = guard_open({"sources": {data.as_posix(): {}}, "metadata": []})
    hook = hooks[0]
    if os.name == "nt":
        hook("open", (str(data), "rb", os.O_RDONLY))
        assert seen == {data}
        hook("open", (str(RUN / "synthetic.json"), "x", os.O_WRONLY | os.O_CREAT))
        with pytest.raises(Hold):
            hook("open", (str(data), "w", os.O_WRONLY))
        with pytest.raises(Hold):
            hook("open", ("F:/fictional/other.bin", "r", os.O_RDONLY))
    with pytest.raises(Hold):
        hook("socket.connect", ())


def test_adc_mad_on_equality_is_invalid():
    z = np.r_[np.ones(150), np.zeros(150)].reshape(1, -1)
    # The intended band needs 115 of each value.
    z[0, 135:150] = 0
    with pytest.raises(Hold, match="invalid MAD"):
        ordering(z, mad_min=0.7413)
