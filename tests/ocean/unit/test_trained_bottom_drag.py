"""The bottom-drag coefficients can be trained on every ocean grid.

Under ``jax.jit`` a trained coefficient is traced and has no truth value, so a plain
``coefficient > 0`` raises.  (Eager ``jax.grad`` lets it pass, hence the jit here.)
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core.param_overrides import is_active  # noqa: E402
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy  # noqa: E402
from legoesm.ocean.vertical import create_ocean_z_star  # noqa: E402

R, U_BG, BAND = 2.5e-3, 0.1, 400.0
NLEV = 4


@pytest.fixture(autouse=True)
def _fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def test_a_number_keeps_the_sign_test_and_a_traced_value_is_on():
    assert is_active(1e-3) and is_active(np.float32(2.0))
    assert not is_active(0.0) and not is_active(0) and not is_active(-1.0)
    assert is_active(jnp.asarray(1.0)) and not is_active(jnp.asarray(0.0))
    seen = []
    jax.make_jaxpr(lambda x: seen.append(is_active(x)) or x)(0.0)
    assert seen == [True]


def _latlon():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
        _outside_shared_core,
        latlon_cgrid_ocean_baroclinic_tendencies,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig

    grid, z = create_latlon_grid(n_lat=8, n_lon=16), create_ocean_z_star(NLEV, H_max=500.0)
    state = rest_state_latlon_cgrid_ocean(grid, z, H_max=500.0, land_lat_threshold=90.0)
    state = state._replace(u=state.u.replace(data=jnp.full_like(state.u.data, 0.2)))

    def run(**drag):
        t = latlon_cgrid_ocean_baroclinic_tendencies(
            state, grid, z, LatLonCGridOceanConfig.from_flat(**drag))
        return t.du_dt.data

    return run, lambda **drag: _outside_shared_core(z, LatLonCGridOceanConfig.from_flat(**drag))


def _icosahedral():
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_pe_mpas import (
        _outside_shared_core,
        mpas_ocean_baroclinic_tendencies,
    )
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig

    mesh, z = create_voronoi_mesh(subdivision_level=2), create_ocean_z_star(NLEV, H_max=500.0)
    state = rest_state_mpas_ocean(mesh, z, H_max=500.0, land_lat_threshold=90.0)
    state = state._replace(u=state.u.replace(data=jnp.full_like(state.u.data, 0.2)))

    def run(**drag):
        return mpas_ocean_baroclinic_tendencies(state, mesh, z, MPASOceanConfig(**drag)).du_dt.data

    return run, lambda **drag: _outside_shared_core(z, MPASOceanConfig(**drag))


def _cube():
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
    from legoesm.ocean.dynamics.ocean_pe_cdgrid import ocean_baroclinic_tendencies_cdgrid
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig

    grid, z = create_cubed_sphere(8), create_ocean_z_star(NLEV, H_max=500.0)
    cdgrid = create_cubed_sphere_cdgrid(grid)
    state = rest_state_ocean(grid, z, H_max=500.0)
    state = state._replace(u=state.u.replace(data=jnp.full_like(state.u.data, 0.2)))

    def run(**drag):
        return ocean_baroclinic_tendencies_cdgrid(
            state, grid, z, cdgrid, OceanConfig(**drag)).du_dt.data

    return run, None


@pytest.fixture(scope="module", params=[_latlon, _icosahedral, _cube], ids=lambda f: f.__name__[1:])
def grid_case(request):
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield request.param()
    set_policy(previous)


@pytest.mark.parametrize("trained, fixed", [
    ("bottom_drag_r", {}),
    ("bottom_drag_r", dict(bottom_drag_bg_velocity=U_BG)),
    ("bottom_drag_r", dict(bottom_drag_bg_velocity=U_BG, bottom_drag_bbl_thickness=BAND)),
    ("bottom_drag_bg_velocity", dict(bottom_drag_r=R)),
    ("bottom_drag_bg_velocity", dict(bottom_drag_r=R, bottom_drag_bbl_thickness=BAND)),
    ("bottom_drag_bbl_thickness", dict(bottom_drag_r=R)),
])
def test_trained_coefficient_gives_the_fixed_result_and_the_right_gradient(
        grid_case, trained, fixed):
    run, outside_core = grid_case
    x0 = dict(bottom_drag_r=R, bottom_drag_bg_velocity=U_BG, bottom_drag_bbl_thickness=BAND)[trained]
    if outside_core is not None and trained == "bottom_drag_r" and not fixed:
        assert outside_core(bottom_drag_r=R) is None      # this case runs on the shared core

    def total(x):
        return 1e6 * jnp.sum(run(**{trained: x}, **fixed) ** 2)

    fixed_du = np.asarray(run(**{trained: x0}, **fixed))
    np.testing.assert_allclose(
        np.asarray(jax.jit(lambda x: run(**{trained: x}, **fixed))(x0)), fixed_du,
        rtol=0.0, atol=1e-12 * np.abs(fixed_du).max())
    slope = jax.jit(jax.grad(total))(x0)
    h = 1e-4 * x0
    difference = float(total(x0 + h) - total(x0 - h)) / (2 * h)
    assert difference != 0.0
    np.testing.assert_allclose(float(slope), difference, rtol=1e-5)


def test_all_three_coefficients_trained_together(grid_case):
    run, _ = grid_case
    names = ("bottom_drag_r", "bottom_drag_bg_velocity", "bottom_drag_bbl_thickness")
    x0 = (R, U_BG, BAND)

    def total(x):
        return 1e6 * jnp.sum(run(**dict(zip(names, x))) ** 2)

    slopes = jax.jit(jax.grad(total))(x0)
    for i, slope in enumerate(slopes):
        h = 1e-4 * x0[i]
        up, down = (total(x0[:i] + (x0[i] + s * h,) + x0[i + 1:]) for s in (1, -1))
        assert float(slope) != 0.0
        np.testing.assert_allclose(float(slope), float(up - down) / (2 * h), rtol=1e-5)
