"""Cube ocean barotropic selection + the non-duo cube solvers (#182).

User decision: on the cubed sphere ONLY the FV3 duo core is used, so the
cube ``OceanModel`` REFUSES the A-grid (``barotropic.barotropic_substeps``)
and C-grid (``barotropic_cgrid.barotropic_substeps_cgrid``) barotropic
solvers and defaults to ``"fv3_duo"``.  The two solver modules stay until a
separate retirement step, so their own properties (stability, volume) are
still checked by calling them DIRECTLY; the same properties of the
production ``fv3_duo`` barotropic are checked through ``OceanModel`` on the
inertia-gravity-wave state.

Run with: JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest tests/ocean/unit/test_barotropic_cgrid.py -v
"""

import pytest
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from legoesm.grids.cubed_sphere import create_cubed_sphere  # noqa: E402
from legoesm.grids.cubed_sphere_cdgrid import (  # noqa: E402
    create_cubed_sphere_cdgrid,
)
from legoesm.ocean.dynamics.barotropic import barotropic_substeps  # noqa: E402
from legoesm.ocean.dynamics.barotropic_cgrid import (  # noqa: E402
    barotropic_substeps_cgrid,
)
from legoesm.ocean.dynamics.ocean_model import OceanModel  # noqa: E402
from legoesm.ocean.experiments.inertia_gravity_wave import (  # noqa: E402
    InertiaGravityWaveConfig,
    create_initial_conditions,
)
from legoesm.ocean.state import OceanConfig  # noqa: E402
from legoesm.ocean.vertical import create_ocean_z_star  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _fp64_policy():
    """Volume to round-off is an fp64 statement (fp32 storage rounds eta at
    ~1e-8 relative); restore the process policy afterwards."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


@pytest.fixture(scope="module")
def z_coord():
    return create_ocean_z_star(n_levels=2, H_max=1000.0)


def _igw(grid, z_coord):
    return create_initial_conditions(
        "cubed_sphere", grid, z_coord, InertiaGravityWaveConfig())


def _config(staggering, alpha=None):
    if alpha is None:
        alpha = 0.01 if staggering == "c_grid" else 0.05
    return OceanConfig(
        A_h=1e2, K_h=0.0, A_v=1e-4, K_v=1e-5, n_barotropic_substeps=10,
        barotropic_staggering=staggering, barotropic_diffusion_alpha=alpha)


class TestCubeSelection:
    def test_default_is_fv3_duo(self):
        assert OceanConfig().barotropic_staggering == "fv3_duo"

    @pytest.mark.parametrize("staggering", ["a_grid", "c_grid"])
    def test_non_duo_cube_solvers_refused(self, staggering, z_coord):
        grid = create_cubed_sphere(8, gnomonic="ed")
        with pytest.raises(ValueError, match="only the FV3 duo"):
            OceanModel(grid, z_coord, _config(staggering))

    def test_invalid_staggering(self, z_coord):
        grid = create_cubed_sphere(8, gnomonic="ed")
        with pytest.raises(ValueError):
            OceanModel(grid, z_coord, _config("b_grid"))


class TestDuoBarotropicIGW:
    """The production cube barotropic on the IGW state: finite, volume
    conserved, the wave not damped away (the properties the A/C-grid tests
    below check on their solvers)."""

    def test_ten_steps_finite_conserving_undamped(self, z_coord):
        grid = create_cubed_sphere(8, gnomonic="ed", dtype=jnp.float64)
        model = OceanModel(grid, z_coord, _config("fv3_duo"))
        state = _igw(grid, z_coord)
        area = grid.area * state.land_mask.data
        vol_0 = float(jnp.sum(state.eta.data * area))
        eta_0 = float(jnp.max(jnp.abs(state.eta.data)))
        for _ in range(10):
            state = model.step(state, 300.0)
        assert jnp.all(jnp.isfinite(state.eta.data))
        assert jnp.all(jnp.isfinite(state.u.data))
        assert jnp.all(jnp.isfinite(state.v.data))
        # the wave moved (a frozen state would pass the other checks)
        eta_i = _igw(grid, z_coord).eta.data
        assert float(jnp.max(jnp.abs(state.eta.data - eta_i))) > 0.05 * eta_0
        # bounded: no growing mode (an IGW on a resting ocean cannot exceed
        # its initial amplitude), and the velocity responded
        assert float(jnp.max(jnp.abs(state.eta.data))) <= 1.05 * eta_0
        assert float(jnp.max(jnp.abs(state.u.data))) > 0.0
        vol_f = float(jnp.sum(state.eta.data * area))
        assert abs(vol_f - vol_0) <= 1e-12 * float(jnp.sum(area)) * eta_0
        assert float(jnp.max(jnp.abs(state.eta.data))) > 0.1 * eta_0


class TestRetiredSolversDirect:
    """The A/C-grid solvers called directly (no longer reachable from the
    cube OceanModel): stable, volume ~conserved, C-grid less damped."""

    @pytest.fixture(scope="class")
    def setup(self, z_coord):
        grid = create_cubed_sphere(8)
        return grid, create_cubed_sphere_cdgrid(grid), _igw(grid, z_coord)

    def _run_c(self, setup, z_coord, alpha):
        grid, cd, s = setup
        cfg = _config("c_grid", alpha)
        for _ in range(10):
            s = barotropic_substeps_cgrid(s, 30.0, 10, grid, cd, z_coord, cfg)
        return s

    def _run_a(self, setup, z_coord, alpha):
        grid, _, s = setup
        cfg = _config("a_grid", alpha)
        for _ in range(10):
            s = barotropic_substeps(s, 30.0, 10, grid, z_coord, cfg)
        return s

    def test_cgrid_stable_and_volume(self, setup, z_coord):
        grid, _, s0 = setup
        s = self._run_c(setup, z_coord, 0.01)
        assert jnp.all(jnp.isfinite(s.eta.data))
        assert jnp.all(jnp.isfinite(s.u.data))
        vol_ref = float(jnp.sum(grid.area)) * float(jnp.max(jnp.abs(s0.eta.data)))
        rel = abs(float(jnp.sum(s.eta.data * grid.area))
                  - float(jnp.sum(s0.eta.data * grid.area))) / vol_ref
        assert rel < 0.1

    def test_cgrid_less_damped_than_agrid(self, setup, z_coord):
        a = self._run_a(setup, z_coord, 0.05)
        c = self._run_c(setup, z_coord, 0.01)
        assert float(jnp.max(jnp.abs(c.eta.data))) > float(
            jnp.max(jnp.abs(a.eta.data)))
