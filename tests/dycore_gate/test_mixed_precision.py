"""``mixed`` is worth running: nearly all arithmetic in fp32, and the air mass
conserved as in fp64; SPEEDY's moist step runs in fp32 and mixed."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.forcing.idealized.kessler_forcing import (
    make_kessler_forcing_spectral)
from scripts.matrix.conservation_probes import fp64_share
from tests.dycore_gate.test_factory_products import deck_config


@pytest.fixture
def driver(tmp_path):
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver
    prev = get_policy()                 # setup() installs the run's policy

    def make(row, precision, microphysics="none"):
        cfg = deck_config(row, microphysics)._replace(precision=precision)
        cfg = cfg._replace(dycore=cfg.dycore._replace(
            fix_mass=False, energy_fixer=False))
        d = ModelDriver(cfg, output_dir=str(tmp_path))
        d.setup()
        return d
    yield make
    set_policy(prev)


@pytest.mark.parametrize("row", [("hydrostatic", "mpas", "mpas"),
                                 ("hydrostatic", "latlon_cgrid", "latlon")],
                         ids="-".join)
def test_mixed_is_fp32_work_and_exact_air_mass(row, driver):
    """The surface pressure is carried in fp64 and must not turn the layer
    masses, and with them most of the step, into fp64 (0.6 to 0.9 of it); the
    air fluxes are summed in fp64, or the air mass drifts (1e-14 in 20 steps)."""
    d = driver(row, "mixed")
    grid, s = d.grid, d.state
    if row[1] == "mpas":
        lat, lon = np.asarray(grid.latCell), np.asarray(grid.lonCell)
        area = np.asarray(grid.areaCell, np.float64)
    else:
        lat, lon = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon),
                               indexing="ij")
        area = np.asarray(grid.grid_area, np.float64)
    wave = np.cos(lat) ** 2 * np.sin(3 * lon)
    ps0 = np.asarray(s.p_s.data, np.float64) + 300.0 * wave
    s = s._replace(
        p_s=s.p_s.replace(data=jnp.asarray(ps0)),
        T=s.T.replace(data=s.T.data + jnp.asarray(5.0 * wave[..., None],
                                                  s.T.data.dtype)))
    dt = float(d.config.dycore.dt)
    step = jax.jit(lambda x: type(d.model).step(d.model, x, dt))
    for _ in range(20):
        s = step(s)
    ps = np.asarray(s.p_s.data)
    assert ps.dtype == np.float64 and s.T.data.dtype == jnp.float32
    assert np.abs(ps - ps0).max() > 10.0                    # it moves
    assert abs((area * (ps - ps0)).sum() / (area * ps0).sum()) < 1e-16
    assert fp64_share(step, s) < 0.15


SPEEDY = ("hydrostatic", "speedy", "gaussian")


def _wet(d):
    """Cloud and rain in scattered cells of dry air: they evaporate whole."""
    s = d.state
    wet = np.random.default_rng(0).random(s.tracers["q_c"].data.shape)
    q = jnp.asarray(np.where(wet < 0.1, 1e-3 * wet, 0.0),
                    s.tracers["q_c"].data.dtype)
    return s._replace(tracers={**s.tracers, **{
        k: s.tracers[k].replace(data=q) for k in ("q_c", "q_r")}})


@pytest.mark.parametrize("forcing", [None, {}], ids=["plain", "driver"])
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
def test_speedy_rain_empties_cells(precision, forcing, driver):
    """Kessler takes all the water of a cell.  The step refuses a sink beyond
    the carried mass, and a mass rounded to fp32, or physics that sees a rounded
    mixing ratio, turns that into a refusal (6e-8 Pa).  ``driver``: the route of
    a run with forcing data, which evaluates the physics before the step."""
    d = driver(SPEEDY, precision, "kessler")
    s = _wet(d)
    assert {v.data.dtype for v in s.tracers.values()} == {jnp.dtype("float32")}
    dt = float(d.config.dycore.dt)
    rain = make_kessler_forcing_spectral(dt)
    seen = []

    def physics(state, grid, sigma, forcing=None):
        seen.append(state.tracers["q_c"].data.dtype)
        return rain(state, grid, sigma)
    for _ in range(3):
        s = d.model.step(s, dt, physics, forcing_data=forcing)
    assert set(seen) == {jnp.dtype("float64")}
    carry = d.model._carry
    assert float(carry.tracer_sink_deficit) == 0.0
    assert carry.w_curr["q_c"].dtype == jnp.float64
    assert s.tracers["q_c"].data.dtype == jnp.float32


def test_speedy_still_refuses_a_sink_beyond_the_cell(driver):
    """1.001 of a cell's cloud water is refused in mixed as in fp64."""
    d = driver(SPEEDY, "mixed", "kessler")
    s, dt = _wet(d), float(d.config.dycore.dt)
    rain = make_kessler_forcing_spectral(dt)

    def greedy(state, grid, sigma):
        t = rain(state, grid, sigma)
        q = state.tracers["q_c"]
        return t._replace(tracers={**t.tracers, "q_c": q.replace(
            data=-1.001 * q.data / dt)})
    with pytest.raises(RuntimeError, match="physics sink exceeded the mass"):
        d.model.step(s, dt, greedy)
