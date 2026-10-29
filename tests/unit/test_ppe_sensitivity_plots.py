"""Direct tests for scripts/validate/amip_bias/ppe_sensitivity_plots.py.

A synthetic sensitivity CSV in ppe_sensitivity.py's own format (written by its
``write_outputs``) and a control score row: the normalisation, the clipping,
the bias-removal fraction and the three figures.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

_D = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate" / "amip_bias"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, _D / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def sp():
    return _mod("ppe_sensitivity_plots")


@pytest.fixture
def csv_path(tmp_path):
    sens = _mod("ppe_sensitivity")
    keys = ["rsut@GLOBAL", "rlut@GLOBAL", "clt@Sc Peru"]
    rows = [
        # A: two-sided; rsut lo -2, hi +4 (control bias -5 -> hi end helps)
        ("A", "s", (0.5, "a_lo", None), (2.0, "a_hi", None),
         {"rsut@GLOBAL": (-2.0, 4.0, 6.0), "rlut@GLOBAL": (0.0, 1.0, 1.0),
          "clt@Sc Peru": (None, 2.0, None)}, "abc"),
        # B: one-sided (control is the low end); rsut +20 overshoots
        ("B", "s", (1.0, "CONTROL", None), (2.0, "b_x2", None),
         {"rsut@GLOBAL": (0.0, 20.0, 20.0), "rlut@GLOBAL": (0.0, -0.5, -0.5),
          "clt@Sc Peru": (0.0, -1.0, -1.0)}, "abc"),
    ]
    p, _ = sens.write_outputs(keys, rows, tmp_path / "sens")
    return p


CTL = {"metrics": {
    "rsut@GLOBAL": {"bias": {"observation_CERES-EBAF": -5.0}},
    "rlut@GLOBAL": {"bias": {"observation_CERES-EBAF": 10.0}},
    "clt@Sc Peru": {"bias": {"reanalysis_ERA5": "absent: no files",
                             "ESACCI_clt": 4.0}},
}}


def test_control_bias_takes_first_numeric_source(sp):
    assert sp.control_bias(CTL) == {"rsut@GLOBAL": -5.0, "rlut@GLOBAL": 10.0,
                                    "clt@Sc Peru": 4.0}


def test_normalisation_clip_and_removal(sp, csv_path):
    rows, keys = sp.read_csv(csv_path)
    assert keys == ["rsut@GLOBAL", "rlut@GLOBAL", "clt@Sc Peru"]
    params, d, lo, hi, norm, rem = sp.matrices(rows, keys, sp.control_bias(CTL))
    assert params == ["A", "B"]
    assert norm[0, 0] == pytest.approx(6.0 / 5.0)
    assert norm[1, 0] == pytest.approx(sp.CLIP)          # 20/5 clipped
    assert norm[0, 1] == pytest.approx(0.1)
    assert np.isnan(norm[0, 2])                          # hi - lo undefined
    # A on rsut: |-5 + 4| = 1 -> removes 80 %; B: |-5+20| = 15 > 5 -> none
    assert rem[0, 0] == pytest.approx(0.8)
    assert rem[1, 0] == pytest.approx(0.0)
    # A on clt: lo undefined, hi +2 makes |4+2| worse -> 0; B: |4-1| -> 25 %
    assert rem[0, 2] == pytest.approx(0.0)
    assert rem[1, 2] == pytest.approx(0.25)


def test_figures_written(sp, csv_path, tmp_path):
    out = sp.make_plots(csv_path, CTL, tmp_path / "figs", regions=None)
    for p in out.values():
        assert p.exists() and p.stat().st_size > 1000
    with pytest.raises(SystemExit):
        sp.make_plots(csv_path, CTL, tmp_path / "figs", regions=["Nowhere"])
