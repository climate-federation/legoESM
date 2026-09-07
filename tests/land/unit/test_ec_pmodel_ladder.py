"""Unit test for the P-model EC scoring ladder aggregator."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "validate" / "ec_pmodel_ladder.py"


def _write_site(path, rng, quality):
    n = 200
    obs = 10.0 + 5.0 * np.sin(np.arange(n) / 7.0)
    mod = obs + rng.normal(0.0, quality, n) + 0.5
    ds = xr.Dataset({
        "gpp_mod": ("time", mod), "gpp_obs": ("time", obs),
        "le_mod": ("time", 8.0 * mod), "le_obs": ("time", 8.0 * obs),
        "h_mod": ("time", 4.0 * mod), "h_obs": ("time", 4.0 * obs),
        "score_valid": ("time", np.ones(n, dtype="i1")),
    }, attrs={"pft": "DBF"})
    ds.to_netcdf(path)


def test_ladder_matched_sites_and_summary(tmp_path):
    rng = np.random.default_rng(0)
    base = tmp_path / "arms"
    for arm, quality in (("a0", 3.0), ("a1", 1.0)):
        d = base / arm
        d.mkdir(parents=True)
        for site in ("S1", "S2"):
            _write_site(d / f"{site}_driver_v2.nc_ec_diagnostic.nc", rng,
                        quality)
    # a1 has an EXTRA site that must be dropped by the matched-site protocol
    _write_site(base / "a1" / "S3_driver_v2.nc_ec_diagnostic.nc", rng, 1.0)

    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--base-dir", str(base),
         "--arms", "a0", "a1", "--parents", "none", "a0", "--plot"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    assert "matched sites (2)" in out.stdout
    assert "dropped from matched set" in out.stdout
    for png in ("ladder_r_by_site.png", "ladder_scatter.png"):
        assert (base / png).stat().st_size > 1000, png

    md = (base / "ladder_summary.md").read_text()
    assert "| a1 | GPP |" in md
    csv = (base / "ladder_skill.csv").read_text()
    # 2 arms x 2 matched sites x 3 fluxes = 12 data rows
    assert len(csv.strip().splitlines()) == 13
    # the cleaner arm must show a positive median-r delta vs its parent
    a1_gpp = [ln for ln in md.splitlines() if ln.startswith("| a1 | GPP")][0]
    assert "+" in a1_gpp.split("|")[6]


def test_ladder_refuses_disjoint_arms(tmp_path):
    rng = np.random.default_rng(1)
    base = tmp_path / "arms"
    (base / "a0").mkdir(parents=True)
    (base / "a1").mkdir(parents=True)
    _write_site(base / "a0" / "S1_driver_v2.nc_ec_diagnostic.nc", rng, 1.0)
    _write_site(base / "a1" / "S2_driver_v2.nc_ec_diagnostic.nc", rng, 1.0)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--base-dir", str(base),
         "--arms", "a0", "a1", "--parents", "none", "a0"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode != 0
    assert "nothing comparable" in (out.stdout + out.stderr)


def test_pooled_statistic_matches_an_independent_computation(tmp_path):
    """The number ANNOTATED on the scatter must equal an independent pooled
    computation over the same files, and a site the table drops as degenerate
    must not contribute to it (both reviewers' top finding)."""
    import importlib.util as ilu
    import numpy as np
    import xarray as xr

    spec = ilu.spec_from_file_location("ladder", str(SCRIPT))
    L = ilu.module_from_spec(spec)
    spec.loader.exec_module(L)

    rng = np.random.default_rng(7)
    arm = tmp_path / "a0"
    arm.mkdir(parents=True)
    for site in ("S1", "S2"):
        _write_site(arm / f"{site}_driver_v2.nc_ec_diagnostic.nc", rng, 1.0)
    # A DEGENERATE site: constant observations -> zero variance -> the summary
    # table scores it NaN, so the pooled statistic must exclude it too.
    n = 400
    flat = xr.Dataset({
        "gpp_mod": ("time", rng.normal(8.0, 3.0, n)),
        "gpp_obs": ("time", np.full(n, 5.0)),
        "le_mod": ("time", rng.normal(80.0, 20.0, n)),
        "le_obs": ("time", np.full(n, 60.0)),
        "h_mod": ("time", rng.normal(40.0, 15.0, n)),
        "h_obs": ("time", np.full(n, 30.0)),
        "score_valid": ("time", np.ones(n, dtype="i1")),
    })
    flat.to_netcdf(arm / "S9_driver_v2.nc_ec_diagnostic.nc")

    sites = {"S1", "S2", "S9"}
    m, o, n_sites, dropped = L._pooled_pairs(str(arm), sites, "gpp")
    assert dropped == ["S9"], dropped
    assert n_sites == 2

    # Independent recomputation from the two eligible files only.
    ms, os_ = [], []
    for site in ("S1", "S2"):
        ds = xr.open_dataset(arm / f"{site}_driver_v2.nc_ec_diagnostic.nc")
        keep = ds["score_valid"].values.astype(bool)
        ms.append(ds["gpp_mod"].values[keep])
        os_.append(ds["gpp_obs"].values[keep])
        ds.close()
    want_m, want_o = np.concatenate(ms), np.concatenate(os_)
    st = L.pooled_stats(m, o)
    assert st["n"] == want_m.size
    npt.assert_allclose(st["r"], np.corrcoef(want_m, want_o)[0, 1], rtol=1e-12)
    npt.assert_allclose(st["rmse"],
                        np.sqrt(np.mean((want_m - want_o) ** 2)), rtol=1e-12)
    npt.assert_allclose(st["bias"], np.mean(want_m - want_o), rtol=1e-12)


def test_two_outputs_for_one_site_is_a_hard_error(tmp_path):
    """A plain and a _gapfree driver for the same site used to leave the table
    silently keeping one file while a pooled statistic read both."""
    import importlib.util as ilu
    import numpy as np

    spec = ilu.spec_from_file_location("ladder", str(SCRIPT))
    L = ilu.module_from_spec(spec)
    spec.loader.exec_module(L)

    rng = np.random.default_rng(1)
    arm = tmp_path / "a0"
    arm.mkdir(parents=True)
    _write_site(arm / "S1_driver_v2.nc_ec_diagnostic.nc", rng, 1.0)
    _write_site(arm / "S1_driver_v2_gapfree.nc_ec_diagnostic.nc", rng, 1.0)
    with pytest.raises(SystemExit, match="two outputs for site"):
        L.arm_paths(str(arm))
