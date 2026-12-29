"""The two-cell zigzag along longitude on the lat-lon C-grid (issue #3391).

A ``v`` wind that changes sign from one longitude to the next feels no
Coriolis force: the C-grid averages ``v`` to the ``u`` faces and the average is
zero.  Nothing then balances the shear of a jet, and the zigzag grows from
round-off or weather until the run stops.  Only the explicit damping holds it,
and the lat-lon viscosity ``a_h_scale * 3e-3 * (pole cell)^2 / dt`` is small.
"""
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonHydrostaticState,
    hydrostatic_to_cgrid,
)
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
from legoesm.driver.component_factory import create_atmosphere_dycore
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate

_REPO = Path(__file__).resolve().parents[4]
_JOB = _REPO / "scripts/cluster/cmip6_coupled/run_coarse5deg_gray_fullphys.sbatch"


def _job_option(name, default=None):
    text = "\n".join(line for line in _JOB.read_text().splitlines()
                     if not line.lstrip().startswith("#"))
    m = re.search(rf"--{name}[ =]([0-9.eE+-]+)", text)
    return float(m.group(1)) if m else default


def _zigzag(n_lon):
    return jnp.asarray((-1.0) ** np.arange(n_lon))[None, :, None]


def _core(a_h_scale):
    """The dry core of the committed job (its grid, time step and filter; ten
    sigma levels), built by the driver's factory."""
    n_lat = int(_job_option("resolution"))
    grid = create_latlon_grid(n_lat=n_lat, radius=constants.R_earth, omega=constants.Omega)
    sigma = create_sigma_coordinate(n_levels=10)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=n_lat, nlev=10),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="latlon_cgrid",
                            dt=_job_option("dt"), use_polar_filter=True,
                            a_h_scale=a_h_scale))
    return create_atmosphere_dycore(cfg, grid, sigma), grid, sigma


def _growth(a_h_scale, days=8):
    """Growth [1/day] of a 0.1 mm/s zigzag on the jet of the baroclinic-wave
    test, days 3 to 8."""
    model, grid, sigma = _core(a_h_scale)
    dt = _job_option("dt")
    state = hydrostatic_to_cgrid(baroclinic_wave_init_latlon(grid, sigma, perturbed=False), grid)
    zz = _zigzag(grid.n_lon)
    state = state._replace(v=state.v.at[1:-1].add(1e-4 * zz))

    @jax.jit
    def run(s):
        def day(s, _):
            s, _ = jax.lax.scan(lambda x, _: (model.step(x, dt), None), s, None,
                                length=int(86400 / dt))
            return s, jnp.abs((s.v * zz).mean(1)).max()
        return jax.lax.scan(day, s, None, length=days)[1]
    amp = np.asarray(run(state))
    assert np.isfinite(amp).all()
    return np.log(amp[-1] / amp[2]) / (days - 3)


def test_the_zigzag_feels_no_coriolis_force():
    """du/dt of the model itself for a 1e-6 m/s v wind on a resting state:
    f v for a uniform wind, nothing for the zigzag."""
    model, grid, _ = _core(0.0)                         # no viscosity
    n, m = grid.n_lat, grid.n_lon
    v = jnp.full((n + 1, m, 10), 1e-6).at[0].set(0.0).at[-1].set(0.0)

    def dudt(v):
        out = model.tendencies(CGridLatLonHydrostaticState(
            u=jnp.zeros((n, m + 1, 10)), v=v, T=jnp.full((n, m, 10), 300.0),
            p_s=jnp.full((n, m), 1.0e5), phis=jnp.zeros((n, m))))
        return float(jnp.abs(out[0]).max())
    uniform, zigzag = dudt(v), dudt(v * _zigzag(m))
    assert uniform > 1e-10                              # 1.4e-4 * 1e-6
    assert zigzag < 1e-6 * uniform


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="follows 0.1 mm/s on a 35 m/s jet")
def test_the_coarse_coupled_job_holds_the_zigzag():
    """The committed job names a viscosity that stops the growth; the default
    scale does not (the control: without it the job stops, #3391)."""
    default, job = _growth(1.0), _growth(_job_option("a-h-scale", 1.0))
    print(f"growth per day: default scale {default:.3f}, the job's {job:.3f}")
    assert default > 0.1
    assert job < 0.02
