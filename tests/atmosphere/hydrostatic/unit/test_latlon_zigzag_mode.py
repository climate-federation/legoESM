"""The two-cell zigzag along longitude on the lat-lon C-grid (issue #3391).

A ``v`` wind that changes sign from one longitude to the next feels no
Coriolis force: the C-grid averages ``v`` to the ``u`` faces and the average is
zero.  Nothing then balances the shear of a jet, and the zigzag grows from
round-off or weather until the run stops.  Only the explicit damping holds it,
and the lat-lon viscosity ``a_h_scale * 3e-3 * (pole cell)^2 / dt`` is small.

Every core here is the one the committed coarse coupled job runs (18 x 36
cells, whatever its file name says): its command line through run_coupled and
the driver's own set-up, without physics.
"""
import re
import shlex
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonHydrostaticState,
    hydrostatic_to_cgrid,
)
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
from scripts.run import run_coupled

_REPO = Path(__file__).resolve().parents[4]
_JOB = _REPO / "scripts/cluster/cmip6_coupled/run_coarse5deg_gray_fullphys.sbatch"


def _job_argv(out):
    """The options the job passes to run_coupled.py."""
    text = _JOB.read_text().replace("\\\n", " ")
    line, = re.findall(r"^[^#\n]*run_coupled\.py (.*)$", text, flags=re.M)
    return shlex.split(line.replace("$OUT", str(out)))


def _core(tmp_path, *more):
    atm = run_coupled.main(_job_argv(tmp_path) + list(more), build_only=True)._atm
    atm.preflight_build()
    return atm.model


def _zigzag(n_lon):
    return jnp.asarray((-1.0) ** np.arange(n_lon))[None, :, None]


def _growth(model, days=15, last=5):
    """Growth [1/day] of a 0.1 mm/s zigzag on the 28 m/s jet of the
    baroclinic-wave test over the last days, its fastest shape by then."""
    grid, dt = model.grid, model.dt
    state = hydrostatic_to_cgrid(
        baroclinic_wave_init_latlon(grid, model.sigma_coord, perturbed=False), grid)
    zz = _zigzag(grid.n_lon)
    state = state._replace(v=state.v.at[1:-1].add(1e-4 * zz))

    @jax.jit
    def run(s):
        def day(s, _):
            s, _ = jax.lax.scan(lambda x, _: (model.step(x, dt), None), s, None,
                                length=int(86400 / dt))
            return s, jnp.sqrt(((s.v * zz).mean(1) ** 2).mean())
        return jax.lax.scan(day, s, None, length=days)[1]
    amp = np.asarray(run(state))
    assert np.isfinite(amp).all()
    return np.log(amp[-1] / amp[-1 - last]) / last


def test_the_zigzag_feels_no_coriolis_force(tmp_path):
    """du/dt of the model itself for a 1e-6 m/s v wind on a resting state,
    without viscosity: f v for a uniform wind, nothing for the zigzag."""
    model = _core(tmp_path, "--a-h-scale", "0")
    n, m, nlev = model.grid.n_lat, model.grid.n_lon, model.sigma_coord.n_levels
    v = jnp.full((n + 1, m, nlev), 1e-6).at[0].set(0.0).at[-1].set(0.0)

    def dudt(v):
        out = model.tendencies(CGridLatLonHydrostaticState(
            u=jnp.zeros((n, m + 1, nlev)), v=v, T=jnp.full((n, m, nlev), 300.0),
            p_s=jnp.full((n, m), 1.0e5), phis=jnp.zeros((n, m))))
        return float(jnp.abs(out[0]).max())
    uniform, zigzag = dudt(v), dudt(v * _zigzag(m))
    assert uniform > 1e-10                              # 1.4e-4 * 1e-6
    assert zigzag < 1e-6 * uniform


@pytest.mark.usefixtures("float64")         # follows 0.1 mm/s on a jet; the job runs with x64
def test_the_coarse_coupled_job_holds_the_zigzag(tmp_path):
    """The viscosity the job asks for stops the growth; scale 1 does not (with
    it the job stops once anything depends on longitude, #3391)."""
    job = _growth(_core(tmp_path))
    scale_1 = _growth(_core(tmp_path, "--a-h-scale", "1"))
    print(f"growth per day: scale 1 {scale_1:.3f}, the job's {job:.3f}")
    assert scale_1 > 0.1
    assert job < 0.02
