"""The lat-lon C-grid PE core's DEFAULT vertical form conserves total energy.

User directive 2026-11-28: the undamped core must never lose or gain energy.
The default ``CGridLatLonPrimitiveEquationConfig.vertical_form`` is the
Arakawa-Suarez form, whose semi-discrete total energy

    E = sum_c A_c [ sum_k (c_pd T_k + K_k) dp_k / g + phis p_s / g ],

K the face-weighted (TRiSK) kinetic energy (the matrix's lat-lon energy), is
conserved to round-off on a hybrid coordinate (constant lid) for ANY state.
The legacy form leaks (measured, undamped 72x144, 2 d): the upwind vertical T
transport on sigma, the upwind vertical momentum transport, and over terrain
the advective horizontal T transport and the cell-averaged
kappa T v.grad(ln p) conversion.  Sigma runs the same form on the A = 0 hybrid
view; its lid p_top = sigma_top p_s moves, so only the continuous lid work
remains.  Each test fails with the default reverted to ``"legacy"``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="energy identity needs JAX_ENABLE_X64=1")


@pytest.fixture(autouse=True)
def _fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _setup(case, coord_kind, seed=7):
    import legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid as pl
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate, standard_hybrid_levels
    grid = create_latlon_grid(24, 48)
    coord = create_sigma_coordinate(20) if coord_kind == "sigma" else standard_hybrid_levels(20)
    if case == "jw":
        from tests.test_cases.baroclinic_wave import baroclinic_wave_init_latlon
        s = baroclinic_wave_init_latlon(grid, coord)
    else:
        from tests.test_cases.dcmip2008.mountain_rossby_5_0 import mountain_rossby_init_latlon
        s = mountain_rossby_init_latlon(grid, coord)
    s = pl.hydrostatic_to_cgrid(s, grid)
    r = np.random.RandomState(seed)
    u = s.u + jnp.asarray(r.randn(*s.u.shape))
    u = u.at[:, -1].set(u[:, 0])                       # periodic duplicate face
    v = (s.v + jnp.asarray(r.randn(*s.v.shape))).at[0].set(0.0).at[-1].set(0.0)
    s = s._replace(u=u, v=v, T=s.T + jnp.asarray(r.randn(*s.T.shape)),
                   p_s=s.p_s + 100.0 * jnp.asarray(r.randn(*s.p_s.shape)), tracers={})
    return pl, grid, coord, s


def _rates(case, coord_kind, cfg):
    """(dE/dt [W], gross [W]) of the core's tendency at the noisy state."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        cgrid_latlon_pe_tendencies, latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    pl, grid, coord, s = _setup(case, coord_kind)
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, latlon_sw_grid_operators(grid))
    area = jnp.asarray(grid.area)

    def E(u, v, T, ps):
        ph = coord.pressure_at_half(ps)
        ke = latlon_trisk_kinetic_energy(u, v, l_u * d_u, l_v * d_v, area)
        return jnp.sum(area * dycore_column_energy(T, ke, ph[..., 1:] - ph[..., :-1],
                                                   s.phis, ps))

    du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(s, grid, coord, cfg, dt=600.0)
    prim = (s.u, s.v, s.T, s.p_s)
    total = float(jax.jvp(E, prim, (du, dv, dT, dps))[1])
    z = [jnp.zeros_like(x) for x in prim]
    # gross: the enthalpy and kinetic-energy work of the tendency, separately
    gross = (abs(float(jax.jvp(E, prim, (z[0], z[1], dT, z[3]))[1]))
             + abs(float(jax.jvp(E, prim, (du, dv, z[2], z[3]))[1])))
    return total, gross


def _default_cfg():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig)
    return CGridLatLonPrimitiveEquationConfig(fix_mass=False, zero_mean_ps_tendency=False)


def test_default_form_is_arakawa_suarez():
    assert _default_cfg().vertical_form == "as83"


@pytest.mark.parametrize("case", ["jw", "mountain"])
def test_default_form_conserves_energy_hybrid(case):
    """Constant lid: the default core's dE/dt is round-off of its gross work
    (legacy: 1e-3..1e-2 of it)."""
    total, gross = _rates(case, "hybrid", _default_cfg())
    leg, _ = _rates(case, "hybrid", _default_cfg()._replace(vertical_form="legacy"))
    print(f"\n{case} hybrid: default {total / gross:.3e}, legacy {leg / gross:.3e} of gross")
    assert abs(total) < 1e-12 * gross


def test_default_form_runs_sigma_and_removes_the_leak():
    """Sigma (moving lid): the default form runs on the A = 0 hybrid view and
    its residual (the lid work) is far below the legacy leak."""
    total, gross = _rates("jw", "sigma", _default_cfg())
    leg, _ = _rates("jw", "sigma", _default_cfg()._replace(vertical_form="legacy"))
    print(f"\njw sigma: default {total / gross:.3e}, legacy {leg / gross:.3e} of gross")
    assert abs(total) < 1e-2 * abs(leg)


def test_sigma_runs_the_hybrid_view_bit_for_bit():
    """as83 on a SigmaCoordinate == as83 on sigma_as_hybrid of it."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
    from legoesm.grids.vertical import sigma_as_hybrid
    pl, grid, coord, s = _setup("jw", "sigma")
    a = cgrid_latlon_pe_tendencies(s, grid, coord, _default_cfg(), dt=600.0)
    b = cgrid_latlon_pe_tendencies(s, grid, sigma_as_hybrid(coord), _default_cfg(), dt=600.0)
    for x, y in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
