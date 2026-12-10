"""Every E&M2009 deck in config/esoteric/ builds through run_coupled."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _load("_run_coupled_esoteric", "scripts/run/run_coupled.py")
mg = _load("_make_geography_esoteric", "scripts/data/make_geography.py")
DECKS = sorted((REPO / "config" / "esoteric").glob("em2009_*.yaml"))
CASES = [p for p in DECKS if p.name != "em2009_base.yaml"]


def test_four_cases():
    assert [p.stem for p in CASES] == ["em2009_aquaplanet", "em2009_drake",
                                       "em2009_eqpas", "em2009_ridge"]


@pytest.mark.parametrize("deck", CASES, ids=lambda p: p.stem)
def test_deck_builds(deck, tmp_path):
    shape = deck.stem.split("_")[1]
    geo = str(tmp_path / f"{shape}.nc")
    mg.idealized(shape, barrier_lon=None if shape == "aquaplanet" else 0.0).to_netcdf(geo)
    d = rc.main(["--config", str(deck), "--geography", geo, "--output",
                 str(tmp_path / "run"), "--days", "1"], build_only=True)
    a, c = d._atm.config, d.coupled_cfg
    assert a.geography == geo and a.grid.resolution == 5 and a.dycore.dt == 225.0
    assert c.atm_owns_surface and c.land_mode == "none" and c.ocean_mode == "dynamic"
    assert a.use_multilayer_land == (shape != "aquaplanet") and a.gravity_wave_drag == "none" and not a.unfused_radiation
    assert a.zm_land_fraction == ("none" if shape == "aquaplanet" else "required")
    assert a.ic == "standard" and a.T_init == 300.0
    assert c.ocean_vertical_mixing == "tke"
    r = c.ocean_tracer_dt_level_ratio
    if shape == "ridge":
        r = np.asarray(r)
        assert r.shape == (20,) and r[:8].tolist() == [1.0] * 8 and r[-1] == 20.0
        np.testing.assert_allclose(r[8:], 20.0 ** ((np.arange(8, 20) - 7) / 12),
                                   rtol=1e-4)
    else:
        assert r is None
    assert a.sponge_enabled and a.sponge_coeff_per_day == 0.2 and a.sponge_sigma_top == 0.0471
    assert not a.dycore.column_lane   # the column-lane validator refuses the sponge
    a.validate_strict()      # the run validates the resolved config; so must the deck


def test_atmosphere_owned_land_keeps_its_rows_and_mesh_alias_is_eligible(tmp_path):
    from legoesm.driver.config import land_stress_eligibility, ocean_flux_surface_eligibility
    geo = str(tmp_path / "ridge.nc")
    mg.idealized("ridge", barrier_lon=0.0).to_netcdf(geo)
    d = rc.main(["--config", str(REPO / "config/esoteric/em2009_ridge.yaml"),
                 "--geography", geo, "--output", str(tmp_path / "run"), "--days", "1"],
                build_only=True)
    a = d._atm.config
    assert a.snow_albedo_feedback          # production row survives atm_owns_surface
    v = a._replace(grid=a.grid._replace(grid_type="voronoi"))
    assert ocean_flux_surface_eligibility(v)[0] and land_stress_eligibility(v)[0]


def test_ocean_vertical_mixing_flag_defaults_unset_and_refuses_other_lanes(tmp_path):
    assert rc.build_parser().parse_args([]).ocean_vertical_mixing is None
    with pytest.raises(SystemExit, match="MPAS dynamic ocean only"):
        rc.main(["--ocean-vertical-mixing", "tke", "--ocean", "slab",
                 "--output", str(tmp_path / "run"), "--days", "1"], build_only=True)


def test_tracer_dt_ratio_flag_defaults_unset_and_refuses_other_lanes(tmp_path):
    p = rc.build_parser()
    assert p.parse_args([]).ocean_tracer_dt_level_ratio is None
    assert p.parse_args(["--ocean-tracer-dt-level-ratio", "1", "2.5"]
                        ).ocean_tracer_dt_level_ratio == [1.0, 2.5]
    with pytest.raises(SystemExit, match="MPAS dynamic ocean only"):
        rc.main(["--ocean-tracer-dt-level-ratio", "1", "2", "--ocean", "slab",
                 "--output", str(tmp_path / "run"), "--days", "1"], build_only=True)
