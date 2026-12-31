"""Land that still carries a depth must act as rock in the lat-lon ocean (#3479).

A lat-lon bathymetry gives land the full depth, so the coordinate built from it counts land
as water.  The guard is one whole model step from the same state, once with that coordinate
and once with the coordinate of a bathymetry without depth on land: the wet cells must be
equal bit for bit, whichever operator is switched on.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks_3d
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.physics.combined import OceanPhysicsConfig
from legoesm.ocean.physics.convection.config import OceanConvectionConfig
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig, LateralMixingConfig
from legoesm.ocean.physics.lateral_mixing.eke import EKEConfig, GeometricConfig
from legoesm.ocean.physics.surface_forcing.config import SurfaceForcingConfig
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.state import Field, LatLonCGridOceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate, land_is_rock)

jax.config.update("jax_enable_x64", True)
DT = 600.0
GM = GMRediConfig(kappa_GM=800.0, kappa_Redi=800.0, slope_scheme="triads", implicit_K33=True)
BARE = OceanPhysicsConfig(
    vertical_mixing=VerticalMixingConfig(scheme="none"), lateral_mixing=LateralMixingConfig(scheme="none"),
    convection=OceanConvectionConfig(scheme="none"), surface_forcing=SurfaceForcingConfig(scheme="none"),
    shortwave_penetration=None)
FLUX_FRICTION = dict(lateral_viscosity_operator="flux_divergence", lateral_viscosity_mask_levels="surface")
LEAPFROG = dict(
    gm_redi=GM, coriolis_scheme="explicit_ab2", vorticity_scheme="een_total",
    tracer_combine="thickness_weighted", asselin_gamma=0.0)
CASES = {
    # one entry per user of the coordinate's wet cells named in #3479
    "advection": dict(tracer_advection="tvd"),
    "triads": dict(tracer_advection="none", gm_redi=GM),
    "both": dict(tracer_advection="superbee", gm_redi=GM),
    "flux friction": dict(tracer_advection="none", **FLUX_FRICTION),
    "momentum mask per level": dict(tracer_advection="none", momentum_face_mask="3d"),
    "eddy energy, realized": dict(gm_redi=GM._replace(eke=EKEConfig(eke_3d=True, gm_source_mode="realized"))),
    "eddy energy, geometric": dict(gm_redi=GM._replace(
        eke=EKEConfig(closure="geometric", geometric=GeometricConfig()))),
    # the mixing a driver runs with
    "kpp": dict(gm_redi=GM, physics=BARE._replace(vertical_mixing=VerticalMixingConfig(scheme="kpp"))),
    "tke": dict(gm_redi=GM, physics=BARE._replace(vertical_mixing=VerticalMixingConfig(scheme="tke"))),
    # the other time steps, each of which takes the coordinate itself
    "ab2": dict(gm_redi=GM, outer_integrator="ab2"),
    "leapfrog": dict(LEAPFROG, outer_integrator="leapfrog"),
    "nemo leapfrog": dict(LEAPFROG, outer_integrator="nemo_mlf", zdf_implicit_solver_evaluation="nemo_literal"),
    "staged rk3": dict(
        momentum_time_integrator="rk3_ws", tracer_time_integrator="rk3_ws", tracer_advection="fct2",
        momentum_advection="flux_form", momentum_flux_scheme="none", vertical_momentum_scheme="none",
        barotropic_solver="explicit_substep", barotropic_slow_forcing_depth_evaluation="min_rule_live",
        barotropic_face_depth="nemo_ssh_avg", surface_stress_implicit=True, implicit_vertical_mixing=False),
}


@pytest.fixture(autouse=True)
def fp64():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def ocean(n_lat=12, n_lon=24, seed=3, fill=(0.0, 0.0)):
    """Closed ocean with islands and a stepped floor, everything in motion.

    Returns the grid, the coordinate with depth on land, the one without, the state (same for
    both) and the wet points of each field."""
    grid = create_latlon_grid(n_lat, n_lon)
    z_star = create_ocean_z_star(n_levels=6, H_max=3000.0, dz_surface=100.0, dz_deep=900.0)
    rng = np.random.default_rng(seed)
    wet = np.ones((n_lat, n_lon))
    wet[0] = wet[-1] = 0.0
    wet[n_lat // 3:n_lat // 3 + 2, 5] = wet[n_lat // 2, 14:17] = wet[-3, 9] = 0.0
    depth = np.where(wet > 0, rng.uniform(400.0, 3000.0, wet.shape), 3000.0)
    filled = create_partial_cell_coordinate(z_star, jnp.asarray(depth))
    rock = create_partial_cell_coordinate(z_star, jnp.asarray(depth * wet))
    active = np.asarray(rock.is_active)
    assert (np.asarray(filled.is_active) & ~active).sum() == 6 * (wet == 0).sum()
    u_open, v_open = (np.asarray(m) > 0 for m in compute_face_masks_3d(rock.is_active, grid))
    y, x = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
    noise = lambda size: rng.standard_normal(active.shape) * size
    values = dict(
        T=np.where(active, 20.0 - 3.0 * np.arange(6) + (0.4 * y + np.sin(x))[..., None] + noise(0.1), fill[0]),
        S=np.where(active, 34.0 + 0.1 * np.arange(6) + (0.05 * y)[..., None] + noise(0.02), fill[1]),
        eta=0.3 * np.cos(2 * np.pi * x / n_lon) * wet)
    east = 0.05 * rng.standard_normal(u_open.shape)
    east[:, -1] = east[:, 0]
    values["u"], values["v"] = east * u_open, 0.05 * rng.standard_normal(v_open.shape) * v_open
    state = rest_state_latlon_cgrid_ocean(
        grid, filled, land_mask_override=jnp.asarray(wet), H_bathy_override=jnp.asarray(depth))
    state = state._replace(**{
        n: getattr(state, n).replace(data=jnp.asarray(a)) for n, a in values.items()})
    return grid, filled, rock, state, dict(T=active, S=active, eta=wet > 0, u=u_open, v=v_open)


def config(**options):
    return LatLonCGridOceanConfig.from_flat(**{**dict(
        A_h=1.0e4, K_h=100.0, implicit_vertical_mixing=True, n_barotropic_substeps=8,
        use_conservation_fixer=False, enable_runtime_checks=False, physics=BARE), **options})


def with_eddy_energy(state, cfg):
    eke = cfg.gm_redi.eke if cfg.gm_redi is not None else None
    if eke is None:
        return state
    if eke.eke_3d:         # on the interfaces between the layers
        shape = state.T.data.shape[:2] + (state.T.data.shape[2] - 1,)
        return state._replace(eke=Field(
            data=jnp.full(shape, 1.0e-3), name="eke", dims=("lat", "lon", "level"), units="m^2/s^2"))
    return state._replace(eke=Field(
        data=3.0 * state.land_mask.data, name="eke", dims=("lat", "lon"), units="m^3/s^2"))


def assert_same_water(a, b, points):
    for name, wet in points.items():
        x, y = (np.asarray(getattr(s, name).data) for s in (a, b))
        assert np.isfinite(y[wet]).all()
        np.testing.assert_array_equal(np.where(wet, x, 0.0), np.where(wet, y, 0.0), err_msg=name)


@pytest.mark.parametrize("case", CASES)
def test_one_step_is_the_same_with_and_without_depth_on_land(case):
    grid, filled, rock, state, points = ocean()
    cfg = config(**CASES[case])
    state = with_eddy_energy(state, cfg)
    a, b = (LatLonCGridOceanModel(grid, z, cfg).step(state, DT) for z in (filled, rock))
    assert np.abs(np.asarray(b.T.data - state.T.data)).max() > 0
    if cfg.gm_redi is not None and cfg.gm_redi.eke is not None:
        points = dict(points, eke=points["T"][..., 1:] if cfg.gm_redi.eke.eke_3d else points["eta"])
    assert_same_water(a, b, points)


@pytest.mark.parametrize("primed", [True, False])
@pytest.mark.parametrize("case", ["both", "flux friction", "eddy energy, realized", "eddy energy, geometric"])
def test_compiled_loop_over_steps(case, primed):
    """The drivers and the trainer scan ``_step_impl``; without ``prime_step_caches`` the land
    mask is a traced value there."""
    grid, filled, rock, state, points = ocean()
    cfg = config(**CASES[case])
    state = with_eddy_energy(state, cfg)

    def run(z):
        model = LatLonCGridOceanModel(grid, z, cfg)
        if primed:
            model.prime_step_caches(state)
        first = jax.jit(lambda s: model._step_impl(s, DT))(state)        # the carry of the loop
        assert (model._rock_coord is not None) == primed
        return jax.jit(lambda s: jax.lax.scan(
            lambda c, _: (model._step_impl(c, DT), None), s, None, length=3)[0])(first)

    assert_same_water(run(filled), run(rock), points)


def test_values_in_the_rock_change_nothing():
    grid, filled, _, state, points = ocean()
    other = ocean(fill=(30.0, 5.0))[3]
    assert np.abs(np.asarray(other.T.data - state.T.data)).max() == 30.0
    model = LatLonCGridOceanModel(grid, filled, config(**CASES["both"]))
    assert_same_water(model.step(state, DT), model.step(other, DT), points)


def test_heat_salt_and_volume_stay_with_depth_on_land():
    """in - out - d(storage) = 0 without forcing, global fixer off."""
    grid, filled, _, state, points = ocean()
    model = LatLonCGridOceanModel(grid, filled, config(**CASES["both"]))
    new = model.step(model.step(state, DT), DT)

    def content(s):
        h = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, filled))
        w = np.asarray(grid.area)[..., None] * h * points["T"]
        return np.array([(w * np.asarray(q)).sum() for q in (s.T.data, s.S.data, np.ones_like(h))])

    assert np.abs(np.asarray(new.eta.data - state.eta.data)).max() > 1e-4
    np.testing.assert_allclose(content(new), content(state), rtol=1e-13)


def test_gradient_is_finite_and_stays_out_of_the_rock():
    grid, filled, rock, state, points = ocean()
    wet = jnp.asarray(points["T"])

    def slope(z):
        model = LatLonCGridOceanModel(grid, z, config(**CASES["both"]))
        return jax.grad(lambda T: jnp.sum(jnp.where(wet, model._step_impl(
            state._replace(T=state.T.replace(data=T)), DT).T.data - 10.0, 0.0) ** 2))(state.T.data)

    a, b = np.asarray(slope(filled)), np.asarray(slope(rock))
    assert np.isfinite(a).all() and np.abs(a[points["T"]]).max() > 0
    assert (a[~points["T"]] == 0).all()
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-13 * np.abs(b).max())


def test_offline_tendencies_see_the_same_coast():
    """The probe calls the operators without the model step."""
    from legoesm.ocean.fidelity.tendency_probe import probe_latlon_cgrid
    grid, filled, rock, state, points = ocean()
    a, b = (probe_latlon_cgrid(state, grid, z, config(**CASES["both"]), dt=DT) for z in (filled, rock))
    for name in ("dT_gm_redi", "dS_gm_redi", "dT_dt_total", "dS_dt_total"):
        x, y = (np.asarray(getattr(r, name)) for r in (a, b))
        assert np.abs(y).max() > 0
        np.testing.assert_array_equal(np.where(points["T"], x, 0.0), np.where(points["T"], y, 0.0), err_msg=name)


def test_nothing_is_built_where_no_land_has_a_depth():
    """The compiled step of such a set-up (the tripole card) stays what it was."""
    grid, filled, rock, state, _ = ocean()
    model = LatLonCGridOceanModel(grid, rock, config(**CASES["both"]))
    model.prime_step_caches(state)
    assert model._coordinate(None, state) is rock
    other = LatLonCGridOceanModel(grid, filled, config(**CASES["both"]))
    other.prime_step_caches(state)
    masked = other._coordinate(None, state)
    assert masked is not filled and masked is other._coordinate(masked, state)


def test_the_mask_touches_land_alone():
    _, filled, rock, state, _ = ocean()
    masked = land_is_rock(filled, state.land_mask.data)
    np.testing.assert_array_equal(np.asarray(masked.is_active), np.asarray(rock.is_active))
    assert masked.is_active.dtype == filled.is_active.dtype
    assert masked.h_partial is filled.h_partial and masked.bottom_level is filled.bottom_level
    z_star = create_ocean_z_star(n_levels=6, H_max=3000.0)
    assert land_is_rock(z_star, state.land_mask.data) is z_star


@pytest.mark.parametrize("case", ["advection", "triads", "both", "kpp", "ab2"])
def test_same_step_with_depth_limited_walls(case):
    """Land carrying depth stays rock beside walls open only down to a level.

    This combines the coast regression with depth-limited faces and partial bottom
    cells; the separate wall tests compare walls between water columns instead.
    Adapted from the coast-repair author's walls_case.py, read before adoption.
    """
    from legoesm.grids.latlon import ensure_geometry
    grid, filled, rock, state, points = ocean()
    rng = np.random.default_rng(7)
    fu, fv = (np.where(rng.random(points[n].shape[:2]) < 0.4,
                       rng.integers(0, 6, points[n].shape[:2]), 6)
              for n in ("u", "v"))
    fu[:, -1] = fu[:, 0]
    grid = ensure_geometry(grid)._replace(
        face_nlev_u=jnp.asarray(fu, jnp.int32), face_nlev_v=jnp.asarray(fv, jnp.int32))
    u_open, v_open = (np.asarray(m) > 0 for m in compute_face_masks_3d(rock.is_active, grid))
    assert (points["u"] & ~u_open).sum() > 50 and (points["v"] & ~v_open).sum() > 50
    state = state._replace(u=state.u.replace(data=state.u.data * u_open),
                           v=state.v.replace(data=state.v.data * v_open))
    cfg = config(barotropic_solver="implicit_cn", **CASES[case])
    a, b = (LatLonCGridOceanModel(grid, z, cfg).step(state, DT) for z in (filled, rock))
    assert_same_water(a, b, dict(points, u=u_open, v=v_open))
