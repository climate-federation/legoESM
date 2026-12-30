"""The pieces of ``bench_dycores_era5_3h.py`` that can break without an error."""

from __future__ import annotations

import json
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from scripts.bench import bench_dycores_era5_3h as bench

pytestmark = pytest.mark.usefixtures("float64")
CASES = [("mpas_h", 3), ("latlon", 24), ("spectral_h", 21)]
U0, TILT = 30.0, np.deg2rad(50.0)


def _grid(core, resolution):
    return bench.make_grid(bench.make_config(core, resolution, 450.0, "fp64"), "fp64")


def _wind(lat, lon):
    """Eastward and northward wind of a solid-body rotation about a tilted axis:
    smooth over the poles, both components of order U0 and of both signs."""
    return (U0 * (np.cos(lat) * np.cos(TILT) + np.sin(lat) * np.cos(lon) * np.sin(TILT)),
            -U0 * np.sin(lon) * np.sin(TILT))


def _era5(p_s=1.0e5):
    """That wind over a flat isothermal sphere."""
    from legoesm.training.era5_to_state import ERA5Slice

    lat, lon = np.linspace(-np.pi / 2, np.pi / 2, 91), 2 * np.pi * np.arange(180) / 180
    plev = np.array([1.0e2, 1.0e3, 1.0e4, 5.0e4, 1.0e5])
    column = lambda a: np.repeat(a[..., None], plev.size, -1)  # noqa: E731
    lon2, lat2 = np.meshgrid(lon, lat)
    u, v = _wind(lat2, lon2)
    flat = np.ones_like(lat2)
    return ERA5Slice(T=column(280.0 * flat), u=column(u), v=column(v), q=column(1e-3 * flat),
                     p_s=p_s * flat, sst=flat, phis=0.0 * flat, lat=lat, lon=lon, plev_Pa=plev)


@pytest.mark.parametrize("core,resolution", CASES)
def test_wind_direction_and_sign_at_cell_centres(core, resolution):
    grid, sigma = _grid(core, resolution), bench.levels(jnp.float64)
    f = bench.cell_fields(core, bench.start_state(core, _era5(), grid, sigma), grid, sigma)
    lat_c, lon_c, area = (np.asarray(a).reshape(-1, 1)
                          for a in (grid.grid_lat, grid.grid_lon, grid.grid_area))
    want = _wind(lat_c, lon_c)
    # The cell AT a pole is wrong at every resolution: MPAS loses the cross-polar
    # wind there, and lat-lon halves v in the first row (v = 0 on the pole face).
    w = area * (np.abs(lat_c) < np.deg2rad(80.0))

    def error(u, v):
        d2 = (u - want[0]) ** 2 + (v - want[1]) ** 2
        return float(np.sqrt((d2 * w).sum() / (w.sum() * bench.KM))) / U0

    assert f["u"].shape == (area.size, bench.KM)
    assert error(f["u"], f["v"]) < 0.01
    # the measure sees a flipped sign and swapped components
    assert min(error(f["u"], -f["v"]), error(-f["u"], f["v"]), error(f["v"], f["u"])) > 0.5


def test_dtype_check_refuses_a_promoted_array():
    state = {"T": jnp.zeros(3, jnp.float32), "vor": jnp.zeros(3, jnp.complex64)}
    assert bench.check_dtypes(state, "fp32", "now") == ["complex64", "float32"]
    assert bench.check_dtypes(bench.cast(state, "fp64"), "fp64", "now") == ["complex128", "float64"]
    for name, wide in (("T", jnp.float64), ("vor", jnp.complex128)):
        with pytest.raises(SystemExit, match=name):
            bench.check_dtypes({**state, name: state[name].astype(wide)}, "fp32", "now")
    with pytest.raises(SystemExit, match="fp64"):
        bench.check_dtypes(state, "fp64", "now")


@pytest.mark.parametrize("core,resolution", CASES)
def test_mass_sums_match_the_analytic_integrals(core, resolution):
    grid = _grid(core, resolution)
    lat = np.asarray(grid.grid_lat).reshape(-1)
    full = np.ones((lat.size, bench.KM), np.float32)  # an fp32 run: the sums stay fp64
    f = {"ps": 9.8e4 * full[:, 0], "q": 0.01 * np.sin(lat)[:, None] ** 2 * full,
         "T": 250.0 * full, "ke": 50.0 * full, "phis": 0.0 * full[:, 0]}
    got = bench.budgets(f, grid.grid_area.reshape(-1))
    ptop = float(bench.levels(jnp.float64).A_half[0]) * constants.p_ref
    per_area = 4.0 * np.pi * constants.R_earth**2 / constants.g
    # the area mean of sin(lat)^2 is 1/3 (an unweighted mean over rows gives 1/2)
    assert got["vapour_mass"] == pytest.approx(per_area * (9.8e4 - ptop) * 0.01 / 3, rel=5e-3)
    total = got["dry_mass"] + got["vapour_mass"]
    assert total == pytest.approx(per_area * 9.8e4, rel=1e-6)
    # an fp32 sum misses this one
    assert total == pytest.approx(
        9.8e4 / constants.g * np.asarray(grid.grid_area).sum(), rel=1e-12)
    assert got["energy"] == pytest.approx(
        per_area * (9.8e4 - ptop) * (constants.c_pd * 250.0 + 50.0), rel=1e-6)


def test_vapour_name_is_passive_and_conservatively_borrowed():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import moist_density_temperature
    from legoesm.core.conservation import is_borrow_eligible_tracer

    temp, q = jnp.full((2, 3), 280.0), jnp.full((2, 3), 0.01)
    assert moist_density_temperature(temp, {bench.TRACER: q}) is temp
    assert moist_density_temperature(temp, {"q_v": q}) is not temp
    assert is_borrow_eligible_tracer(bench.TRACER)


def test_config_is_the_production_deck_without_physics():
    # at the deck's own size and step nothing the runner rescales may differ
    cfg = bench.make_config("spectral_h", 31, 450.0, "fp64")
    assert cfg.dycore.spectral_sponge_nu_top_m2s == pytest.approx(1.16e6, rel=1e-12)
    assert (cfg.radiation, cfg.microphysics, cfg.dycore.column_lane) == ("none", "none", False)
    assert bench.make_config("mpas_h", 5, 225.0, "fp32").dycore.vertical_form == "as83"


def test_every_start_keeps_its_own_air_mass(tmp_path):
    """The spectral mass fixer holds the mass of the first state its model saw."""
    from legoesm.driver.component_factory import create_atmosphere_dycore

    core, n, dt = "spectral_h", 21, 450.0
    grid, sigma = _grid(core, n), bench.levels(jnp.float64)
    model = create_atmosphere_dycore(bench.make_config(core, n, dt, "fp64"), grid, sigma)
    args = SimpleNamespace(core=core, resolution=n, dt=dt, hours=dt / 3600, precision="fp64",
                           hybrid_implicit=False)
    area = np.asarray(grid.grid_area).reshape(-1)
    for p_s in (1.0e5, 0.98e5):
        out = tmp_path / f"{p_s}.npz"
        state = bench.start_state(core, _era5(p_s), grid, sigma)
        settings = {"start": str(p_s), "cells": area.size, "device": "cpu"}
        assert not bench.advance(args, model, grid, sigma, area, state, settings, 1, out, False)
        drift = json.loads(str(np.load(out)["settings"]))["relative_change"]
        assert abs(drift["dry_mass"]) < 1e-10
