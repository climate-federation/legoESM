"""A_h_scale_placement="inside": latitude-varying A_h inside the divergence and curl.

Budget: area-weighted kinetic-energy work of the friction equals
-sum(A_T div^2 area_T + A_F curl^2 area_F) to round-off, and its torque equals minus
the same bilinear form against solid-body rotation.  The "outside" form closes neither.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.grids.latlon import create_latlon_geometry
from legoesm.ocean.dynamics.latlon_cgrid_operators import (
    compute_vertex_mask, curl_vertex_cgrid, divergence_cgrid, equatorial_boost_factor,
    laplacian_scaling_factor, vector_laplacian_cgrid)
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
    _bc_horizontal_viscosity, validate_A_h_scale_placement)
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
from legoesm.ocean.physics.lateral_mixing.eke import EKEConfig
from legoesm.ocean.state import LatLonCGridOceanConfig

A_H = 2.72e4
NLAT, NLON, NLEV = 36, 72, 2


def _cfg(placement="inside", **kw):
    base = dict(A_h=A_H, A_h_lat_scaling=True, A_h_eq_boost=4.0, A_h_eq_sigma_deg=5.0,
                A_h_scale_placement=placement, B_h=0.0)
    return LatLonCGridOceanConfig.from_flat(**{**base, **kw})


@pytest.fixture(scope="module")
def case():
    geo = create_latlon_geometry(NLAT, NLON, dtype=jnp.float64)  # fp32 metrics close to 3e-9 only
    m = np.ones((NLAT, NLON))
    m[:4] = m[-4:] = 0.0
    m[10:26, 8:20] = 0.0          # a continent across the equator
    um = np.minimum(np.roll(m, 1, 1), m)
    um = np.concatenate([um, um[:, :1]], 1)
    vm = np.pad(np.minimum(m[:-1], m[1:]), ((1, 1), (0, 0)))
    rng = np.random.default_rng(7)
    u = rng.standard_normal((NLAT, NLON, NLEV))
    u = np.concatenate([u, u[:, :1]], 1) * um[..., None]
    v = rng.standard_normal((NLAT + 1, NLON, NLEV)) * vm[..., None]
    return geo, *(jnp.asarray(x) for x in (m, um, vm, u, v))


def _friction(case, cfg, u=None, v=None):
    geo, m, um, vm, u0, v0 = case
    u, v = (u0 if u is None else u), (v0 if v is None else v)
    out = _bc_horizontal_viscosity(jnp.zeros_like(u), jnp.zeros_like(v), u, v, geo, m, um, vm,
                                   cfg, None, None, 1800.0)
    return out[0], out[1]


def _pair(geo, a, b):
    """Area-weighted inner product on the faces (periodic column counted once)."""
    au, av = (geo.dx_u * geo.dy_u)[:, :-1, None], (geo.dx_v * geo.dy_v)[..., None]
    return float(jnp.sum(a[0][:, :-1] * b[0][:, :-1] * au) + jnp.sum(a[1] * b[1] * av))


def _stress_form(case, a, b):
    """sum(A_T div(a) div(b) area_T + A_F curl(a) curl(b) area_F) on wet cells / vertices."""
    geo, m, um, vm, *_ = case
    cu, cv = laplacian_scaling_factor(geo)
    bu, bv = equatorial_boost_factor(geo, 5.0, 4.0)
    vx = compute_vertex_mask(m, grid=geo)[:, :-1, None]
    wet = [(x * um[..., None], y * vm[..., None]) for x, y in (a, b)]
    d = [divergence_cgrid(*x, geo) * m[..., None] for x in wet]
    z = [curl_vertex_cgrid(*x, geo)[:, :-1] * vx for x in wet]
    return float(jnp.sum((A_H * cu * bu)[:, None, None] * d[0] * d[1] * geo.area_T[..., None])
                 + jnp.sum((A_H * cv * bv)[:, None, None] * z[0] * z[1] * geo.area_q[:, :-1, None]))


def _solid_body(case):
    geo, _, um, vm, u, v = case
    return jnp.cos(geo.lat)[:, None, None] * um[..., None] * jnp.ones_like(u), jnp.zeros_like(v)


def test_energy_and_torque_budgets_close_inside_and_not_outside(case):
    vel = case[4], case[5]
    rot = _solid_body(case)
    work, torque = -_stress_form(case, vel, vel), -_stress_form(case, rot, vel)
    inside, outside = _friction(case, _cfg()), _friction(case, _cfg("outside"))
    print("RESID", case[0].dx_u.dtype, _pair(case[0], vel, inside) / work - 1.0,
          _pair(case[0], vel, outside) / work - 1.0)
    assert work < 0.0
    np.testing.assert_allclose(_pair(case[0], vel, inside), work, rtol=1e-12)
    gross = float(jnp.sum(jnp.abs(rot[0] * inside[0] * (case[0].dx_u * case[0].dy_u)[..., None])))
    assert abs(_pair(case[0], rot, inside) - torque) < 1e-12 * gross
    assert abs(_pair(case[0], vel, outside) / work - 1.0) > 1e-3
    assert abs(_pair(case[0], rot, outside) - torque) > 1e-3 * gross


def test_outside_can_create_energy_and_inside_cannot(case):
    """The symmetric part of the outside form is indefinite at the boost's edge."""
    for placement, positive in (("inside", False), ("outside", True)):
        cfg = _cfg(placement, A_h_eq_boost=1000.0)
        work = lambda vel: 0.5 * sum(  # noqa: E731
            jnp.sum(a * b * w) for a, b, w in zip(
                vel, _friction(case, cfg, *vel),
                ((case[0].dx_u * case[0].dy_u)[..., None] * (jnp.arange(NLON + 1) < NLON)[:, None],
                 (case[0].dx_v * case[0].dy_v)[..., None])))
        grad, vel = jax.jit(jax.grad(work)), (case[4], case[5])
        best = -np.inf
        shift = 0.0
        for _ in range(300):       # shifted power iteration towards the largest work
            g = grad(vel)
            g = tuple(x * m[..., None] for x, m in zip(g, case[2:4]))
            g = (g[0].at[:, -1].set(g[0][:, 0]), g[1])
            n = float(jnp.sqrt(sum(jnp.sum(x * x) for x in vel)))
            shift = max(shift, float(jnp.sqrt(sum(jnp.sum(x * x) for x in g))) / n)
            vel = tuple((x * shift + y) / n for x, y in zip(vel, g))
            s = float(jnp.sqrt(sum(jnp.sum(x * x) for x in vel)))
            vel = tuple(x / s for x in vel)
            best = max(best, float(work(vel)))
        assert (best > 0.0) is positive, (placement, best)


@pytest.mark.parametrize("lat_scaling", [True, False])
@pytest.mark.parametrize("b_h", [0.0, 2.0e9])
def test_every_scaled_branch_honours_the_placement(case, lat_scaling, b_h):
    """The four scaled branches route through the placement; B_h's part is untouched."""
    kw = dict(A_h_lat_scaling=lat_scaling, B_h=b_h)
    d_in, d_out = _friction(case, _cfg(**kw)), _friction(case, _cfg("outside", **kw))
    ref_in = _friction(case, _cfg(A_h_lat_scaling=lat_scaling))
    ref_out = _friction(case, _cfg("outside", A_h_lat_scaling=lat_scaling))
    for a, b, c, d in zip(d_in, d_out, ref_in, ref_out):
        assert float(jnp.max(jnp.abs(c - d))) > 1e-3 * float(jnp.max(jnp.abs(d)))
        scale = float(jnp.max(jnp.abs(a)))
        np.testing.assert_allclose(np.asarray(a - b), np.asarray(c - d), atol=1e-11 * scale)


def test_default_is_inside_and_outside_scales_the_finished_laplacian(case):
    geo, m, um, vm, u, v = case
    assert LatLonCGridOceanConfig().lateral_viscosity.A_h_scale_placement == "inside"
    lu, lv = vector_laplacian_cgrid(u, v, geo, mask=m, u_mask=um, v_mask=vm)
    cu, cv = laplacian_scaling_factor(geo)
    bu, bv = equatorial_boost_factor(geo, 5.0, 4.0)
    du, dv = _friction(case, _cfg("outside"))
    np.testing.assert_allclose(np.asarray(du), np.asarray(A_H * (cu * bu)[:, None, None] * lu), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(dv), np.asarray(A_H * (cv * bv)[:, None, None] * lv), rtol=1e-14)


def test_placements_agree_for_uniform_viscosity(case):
    kw = dict(A_h_lat_scaling=False, A_h_eq_boost=1.0)
    for a, b in zip(_friction(case, _cfg(**kw)), _friction(case, _cfg("outside", **kw))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_inside_is_differentiable_in_A_h_and_matches_under_jit(case):
    def f(a_h):
        du, dv = _friction(case, _cfg(A_h=a_h * A_H))
        return 1e10 * (jnp.sum(du ** 2) + jnp.sum(dv ** 2))
    check_grads(f, (jnp.float64(1.0),), order=2, modes=("fwd", "rev"))
    np.testing.assert_allclose(float(jax.jit(f)(1.0)), float(f(1.0)), rtol=1e-12)


@pytest.mark.parametrize("kw", [
    dict(A_h_scale_placement="insid"), dict(slope_foot_alpha=3.0),
    dict(A_h_scale_placement="insid", lateral_viscosity_operator="nemo_div_curl",
         lateral_viscosity_mask_levels="surface")])
def test_unsupported_selections_raise(case, kw):
    with pytest.raises(ValueError, match="A_h_scale_placement"):
        validate_A_h_scale_placement(_cfg(**kw))


@pytest.mark.parametrize("operator", ["nemo_div_curl", "flux_divergence"])
def test_placement_does_not_apply_to_other_operators(case, operator):
    kw = dict(lateral_viscosity_operator=operator, lateral_viscosity_mask_levels="surface",
              A_h_eq_boost=1.0, A_h_floor=0.0)
    for a, b in zip(_friction(case, _cfg(**kw)), _friction(case, _cfg("outside", **kw))):
        assert float(jnp.max(jnp.abs(a))) > 0.0
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_reference_cards_pin_the_outside_form():
    from legoesm.ocean.recipes import get_recipe
    for name in ("legoesm_nemo_like_v1", "nemo_dino_v1"):
        assert get_recipe(name)["A_h_scale_placement"] == "outside"


_UNIFORM = dict(A_h_lat_scaling=False, A_h_eq_boost=1.0)


def _kdiss_cfg(placement="inside", **kw):
    return _cfg(placement, gm_redi=GMRediConfig(
        eke=EKEConfig(source_kdiss_h=True, kdiss_h_flux_form=True)), **kw)


def test_slope_foot_is_refused_only_where_the_placements_differ():
    assert validate_A_h_scale_placement(_cfg("outside", slope_foot_alpha=3.0)) == "outside"
    assert validate_A_h_scale_placement(_cfg(slope_foot_alpha=3.0, **_UNIFORM)) == "inside"
    assert validate_A_h_scale_placement(_cfg(slope_foot_alpha=3.0, A_h=0.0)) == "inside"


def test_flux_form_dissipation_is_refused_only_where_the_placements_differ(case):
    with pytest.raises(ValueError, match="K_diss_h"):
        _friction(case, _kdiss_cfg())
    _friction(case, _kdiss_cfg("outside"))
    for a, b in zip(_friction(case, _kdiss_cfg(**_UNIFORM)), _friction(case, _cfg(**_UNIFORM))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.parametrize("name", ["GYRE-zco", "LOCK_EXCHANGE-zco", "OVERFLOW-zps"])
def test_nemo_cards_state_the_placement(name):
    from legoesm.ocean.fidelity.nemo_testcase_recipe import build_nemo_testcase_card
    lv = build_nemo_testcase_card(name).recipe.model_config.lateral_viscosity
    assert lv.A_h_scale_placement == "outside"
