"""The --clearsky-reference switch shared by regional_bias / ppe_score /
ppe_maps (user decision 2026-10-29: default = CERES-EBAF clear-sky
total-region).

Known answers: two synthetic reference trees holding different constants
(total 260, cloud-free 262) -- the selected tree's constant is what the
binned climatology returns, both ways and back; "total" with no files is
FATAL; ppe_score rows of rsutcs/rlutcs carry the reference string; the CRE
observation in ppe_maps takes its clear-sky term from the same tree.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest
import xarray as xr

_D = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate" / "amip_bias"
NLAT, NLON = 36, 72
LAT = np.linspace(-87.5, 87.5, NLAT)
LON = np.linspace(2.5, 357.5, NLON)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _D / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def trees(tmp_path, monkeypatch):
    """(ppe_score, ppe_maps, regional_bias) with synthetic total / cloud-free
    / all-sky trees.  regional_bias is the instance the two tools share."""
    pm = _load("ppe_maps")
    ps, rb = pm.ps, pm.rb
    assert ps.rb is rb
    ps._OBS_CACHE.clear()
    vals = {"total": 260.0, "cloudfree": 262.0}
    for ref, v in vals.items():
        for var in rb.CLEARSKY_VARS:
            _obs(tmp_path / ref / var / f"{var}.nc", var, v)
    _obs(tmp_path / "cloudfree" / "rlut" / "rlut.nc", "rlut", 240.0)
    _obs(tmp_path / "cloudfree" / "rsut" / "rsut.nc", "rsut", 100.0)
    monkeypatch.setattr(rb, "CERES", str(tmp_path / "cloudfree"))
    monkeypatch.setitem(rb.CLEARSKY_REFS, "total", (str(tmp_path / "total"), "total-region"))
    monkeypatch.setitem(rb.CLEARSKY_REFS, "cloudfree", (str(tmp_path / "cloudfree"), "cloud-free"))
    for var in ("rsutcs", "rlutcs", "rsut", "rlut"):
        monkeypatch.setitem(rb._SOURCE, var, str(tmp_path / "cloudfree"))
    monkeypatch.setattr(rb, "CLEARSKY_REF", "total")
    return ps, pm, rb, vals, tmp_path


def _obs(path, var, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    t = np.array(["2007-01-16"], dtype="datetime64[ns]")
    xr.Dataset({var: (("time", "lat", "lon"), np.full((1, 180, 360), value),
                      {"units": "W m-2"})},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)


def test_default_is_total_in_every_cli():
    rb = _load("regional_bias")
    assert rb.CLEARSKY_REF == "total"
    import argparse
    ap = argparse.ArgumentParser()
    rb.add_clearsky_argument(ap)
    assert ap.parse_args([]).clearsky_reference == "total"
    with pytest.raises(SystemExit):
        ap.parse_args(["--clearsky-reference", "cloudy"])
    with pytest.raises(ValueError, match="unknown clear-sky reference"):
        rb.set_clearsky_reference("cloudy")


def test_switch_round_trip_selects_the_tree(trees):
    ps, pm, rb, vals, _ = trees
    for ref in ("total", "cloudfree", "total"):
        rb.set_clearsky_reference(ref)
        for var in rb.CLEARSKY_VARS:
            got = rb._ref_clim(var, [1], LAT, LON)
            np.testing.assert_allclose(got, vals[ref], rtol=0, atol=1e-9)
        assert rb.clearsky_label() == {"total": "clear-sky ref: total-region",
                                       "cloudfree": "clear-sky ref: cloud-free"}[ref]
    # an explicit src is never rerouted
    np.testing.assert_allclose(rb._ref_clim("rlutcs", [1], LAT, LON,
                                            src=rb.CLEARSKY_REFS["cloudfree"][0]),
                               vals["cloudfree"], atol=1e-9)


def test_cli_flags_set_the_reference(trees, monkeypatch):
    ps, pm, rb, vals, _ = trees
    seen = []
    monkeypatch.setattr(rb, "main", lambda runs, ctl=None: seen.append(
        (runs, ctl, rb.CLEARSKY_REF)))
    rb.cli(["--clearsky-reference", "cloudfree", "runA"])
    rb.cli(["--ctl", "c", "a1", "a2"])
    assert seen == [(["runA"], None, "cloudfree"), (["a1", "a2"], "c", "total")]


def test_total_without_files_is_fatal_no_fallback(trees, monkeypatch):
    ps, pm, rb, vals, tmp_path = trees
    monkeypatch.setitem(rb.CLEARSKY_REFS, "total", (str(tmp_path / "empty"), "total-region"))
    with pytest.raises(SystemExit, match="FATAL: clear-sky ref: total-region"):
        rb._ref_clim("rlutcs", [1], LAT, LON)


def test_ppe_score_rows_carry_the_reference(trees):
    ps, pm, rb, vals, _ = trees
    land = np.zeros((NLAT, NLON), bool)
    fields = {"rlutcs": np.full((NLAT, NLON), 255.0),
              "rsut": np.full((NLAT, NLON), 101.0)}
    for ref in ("total", "cloudfree"):
        rb.set_clearsky_reference(ref)
        rows = ps.cmor_metrics(fields, [1], LAT, LON, land)
        g = rows["rlutcs@GLOBAL"]
        assert g["clearsky_ref"] == rb.clearsky_label()
        (bias,) = g["bias"].values()
        assert bias == pytest.approx(255.0 - vals[ref])
        assert "clearsky_ref" not in rows["rsut@GLOBAL"]


def test_cre_obs_uses_the_same_clear_sky_reference(trees):
    ps, pm, rb, vals, _ = trees
    for ref in ("total", "cloudfree"):
        rb.set_clearsky_reference(ref)
        of = pm.obs_fields(["lwcre", "swcre"], [1], LAT, LON)
        np.testing.assert_allclose(of["lwcre"], vals[ref] - 240.0, atol=1e-9)
        np.testing.assert_allclose(of["swcre"], vals[ref] - 100.0, atol=1e-9)
        assert rb.clearsky_label() in pm.ref_label("lwcre")
