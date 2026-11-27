"""Static vertical cut-off of the MPAS horizontal THERMAL diffusivity K_h
(``MPASPrimitiveEquationConfig.K_h_cutoff_pressure_pa`` /
``DycoreConfig.mpas_k_h_cutoff_pressure_pa``): K_h(k) = K_h * f(k), f = 1 below
the cut-off and 0 above it on each level's static reference pressure, a C1
smoothstep over ``K_h_cutoff_width_lnp`` in ln p.  Unset = off, byte-identical;
winds, tracers and the sponge are untouched."""
from __future__ import annotations

import importlib.util
import math
import pathlib

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig, k_h_cutoff_profile)
from legoesm.core.field import Field
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.grids.vertical import make_cam6_l32_levels

NLEV = 32
K_H = 2.0e5          # m2/s, the production K_h (k_h_scale 0.375 at res 5)
CUT = 150.0e2        # Pa
FORM = "as83"        # the production vertical form


def _analytic_f(p_pa, cut_pa, width):
    t = np.clip((np.log(p_pa) - math.log(cut_pa)) / width + 0.5, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@pytest.fixture(scope="module")
def case():
    path = pathlib.Path(__file__).with_name("test_mpas_atmosphere.py")
    spec = importlib.util.spec_from_file_location("_mpas_atm_helpers", path)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    mesh = h._make_mesh(level=2)
    state = h._add_perturbation_hydro(h._make_hydrostatic_state(mesh, NLEV), mesh, NLEV)
    lat, lon = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    T = (np.linspace(210.0, 295.0, NLEV)[None, :] + 4.0 * np.cos(lat)[:, None]
         + 1.5 * np.sin(2 * lon)[:, None] + 0.7 * np.sin(3 * lat)[:, None]
         * np.cos(np.arange(NLEV))[None, :])
    q = 0.01 * (0.4 + 0.6 * np.cos(lat) ** 2)[:, None] * np.exp(-np.arange(NLEV)[::-1] / 6.0)[None, :]
    ps = 1.0e5 + 800.0 * np.sin(lat)
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(T)), p_s=state.p_s.replace(data=jnp.asarray(ps)),
        tracers={"q_v": Field(data=jnp.asarray(q), name="q_v", dims=("nCells", "nlev"),
                              units="kg/kg")})
    return mesh, state, make_cam6_l32_levels()


def _tend(case, cfg, T=None):
    mesh, state, crd = case
    if T is not None:
        state = state._replace(T=state.T.replace(data=T))
    return mpas_pe_tendencies(state, mesh, crd, cfg, vertical_form=FORM)


# Production-like dissipation: no background del2, own-base sponge, del4.
_BASE = MPASPrimitiveEquationConfig(nu_del2=0.0, nu_del4=1.0e15, K_h=K_H,
                                    sponge_del2_top_layers=2, sponge_del2_top_factor=8.0,
                                    sponge_del2_base=K_H, vertical_form=FORM)


def test_unset_is_the_default_and_cutoff_above_the_top_is_bit_identical(case):
    """(1) Unset = off.  A cut-off whose transition lies wholly above the model
    top gives f == 1.0 on every level, and the output is bitwise the unset one
    (the scaled path multiplies K_h by exactly 1.0)."""
    assert MPASPrimitiveEquationConfig().K_h_cutoff_pressure_pa is None
    assert DycoreConfig().mpas_k_h_cutoff_pressure_pa is None
    off = _tend(case, _BASE)
    on = _tend(case, _BASE._replace(K_h_cutoff_pressure_pa=1.0))   # 0.01 hPa
    assert np.array_equal(np.asarray(k_h_cutoff_profile(case[2], 1.0, 0.5)), np.ones(NLEV))
    for a, b in ((off.dT_dt, on.dT_dt), (off.du_dt, on.du_dt), (off.dp_s_dt, on.dp_s_dt)):
        assert np.array_equal(np.asarray(a.data), np.asarray(b.data))


@pytest.mark.parametrize("pressure_surfaces", [False, True])
def test_thermal_tendency_scaled_by_f_per_level(case, pressure_surfaces):
    """(2) The K_h temperature tendency is unchanged where f = 1, zero where
    f = 0, and f times the full one in between (f from the analytic formula)."""
    base = _BASE._replace(K_h_pressure_surfaces=pressure_surfaces)
    zero = np.asarray(_tend(case, base._replace(K_h=0.0, K_h_pressure_surfaces=False)).dT_dt.data)
    full = np.asarray(_tend(case, base).dT_dt.data) - zero
    cut = np.asarray(_tend(case, base._replace(K_h_cutoff_pressure_pa=CUT)).dT_dt.data) - zero
    p = np.asarray(case[2].pressure_at_full(jnp.asarray(constants.p_ref)), dtype=np.float64)
    f = _analytic_f(p, CUT, 0.5)
    below, above = f == 1.0, f == 0.0
    mid = ~(below | above)
    assert below.sum() >= 15 and above.sum() >= 3 and mid.sum() >= 1   # all three regimes exist
    assert np.abs(full[:, above]).max() > 0.0 and np.abs(full[:, mid]).max() > 0.0
    assert np.array_equal(cut[:, below], full[:, below])
    assert np.array_equal(cut[:, above], np.zeros_like(cut[:, above]))
    np.testing.assert_allclose(cut[:, mid], f[None, mid] * full[:, mid],
                               rtol=1e-9, atol=1e-12 * np.abs(full).max())
    np.testing.assert_allclose(np.asarray(k_h_cutoff_profile(case[2], CUT, 0.5, jnp.float64)), f,
                               rtol=0, atol=1e-14)


def test_winds_tracers_surface_pressure_and_sponge_unchanged(case):
    """(3) Only dT changes: momentum (incl. the del2 sponge and del4), surface
    pressure and tracer tendencies are bitwise those of the unset run."""
    off = _tend(case, _BASE)
    on = _tend(case, _BASE._replace(K_h_cutoff_pressure_pa=CUT))
    assert np.array_equal(np.asarray(off.du_dt.data), np.asarray(on.du_dt.data))
    assert np.array_equal(np.asarray(off.dp_s_dt.data), np.asarray(on.dp_s_dt.data))
    assert off.tracer_tendencies.keys() == on.tracer_tendencies.keys() == {"q_v"}
    assert np.array_equal(np.asarray(off.tracer_tendencies["q_v"].data),
                          np.asarray(on.tracer_tendencies["q_v"].data))
    assert not np.array_equal(np.asarray(off.dT_dt.data), np.asarray(on.dT_dt.data))
    # the sponge is live in this fixture
    nosp = _tend(case, _BASE._replace(sponge_del2_top_layers=0, sponge_del2_base=0.0,
                                      K_h_cutoff_pressure_pa=CUT))
    assert not np.array_equal(np.asarray(nosp.du_dt.data), np.asarray(on.du_dt.data))


def test_gradient_through_one_step_wrt_temperature(case):
    """(4) Reverse-mode gradient of a scalar of one forward-Euler step with
    respect to T, option on: finite, non-zero, matches finite differences."""
    cfg = _BASE._replace(K_h_cutoff_pressure_pa=CUT)
    T0 = case[1].T.data
    w = jnp.asarray(np.random.default_rng(0).standard_normal(T0.shape))

    def loss(T):
        return jnp.sum(w * (T + 225.0 * _tend(case, cfg, T).dT_dt.data))

    g = jax.grad(loss)(T0)
    assert np.all(np.isfinite(np.asarray(g))) and np.abs(np.asarray(g)).max() > 0.0
    check_grads(loss, (T0,), order=1, modes=["rev"], eps=1e-3)


def test_invalid_values_rejected(case):
    """(6) Profile, legacy form, strict validation and the factory range check."""
    from legoesm.driver.component_factory import _mpas_k_h_cutoff
    crd = case[2]
    for bad in ((0.0, 0.5), (-1.0, 0.5), (CUT, 0.0), (CUT, -0.1)):
        with pytest.raises(ValueError, match="k_h_cutoff_profile"):
            k_h_cutoff_profile(crd, *bad)
    mesh, state, _ = case
    with pytest.raises(ValueError, match="K_h_cutoff_pressure_pa"):
        mpas_pe_tendencies(state, mesh, crd, _BASE._replace(K_h_cutoff_pressure_pa=CUT),
                           vertical_form="legacy")
    grid = GridConfig(grid_type="mpas", vertical_coord="cam_l32", nlev=32, resolution=5)
    ok = dict(discretization="mpas", model_type="hydrostatic", vertical_form="as83",
              k_h_scale=0.375)
    ExperimentConfig(dycore=DycoreConfig(**ok, mpas_k_h_cutoff_pressure_pa=CUT),
                     grid=grid).validate_strict()
    for bad in (dict(mpas_k_h_cutoff_pressure_pa=-1.0),
                dict(mpas_k_h_cutoff_pressure_pa=0.0),
                dict(mpas_k_h_cutoff_pressure_pa=constants.p_ref),
                dict(mpas_k_h_cutoff_pressure_pa=float("nan")),
                dict(mpas_k_h_cutoff_pressure_pa=CUT, mpas_k_h_cutoff_width_lnp=0.0),
                dict(mpas_k_h_cutoff_width_lnp=float("inf")),
                dict(mpas_k_h_cutoff_pressure_pa=CUT, vertical_form="legacy"),
                dict(mpas_k_h_cutoff_pressure_pa=CUT, k_h_scale=0.0)):
        with pytest.raises(ValueError, match="mpas_k_h_cutoff"):
            ExperimentConfig(dycore=DycoreConfig(**{**ok, **bad}), grid=grid).validate_strict()
    with pytest.raises(ValueError, match="mpas_k_h_cutoff"):
        ExperimentConfig(dycore=DycoreConfig(discretization="cdgrid",
                                             mpas_k_h_cutoff_pressure_pa=CUT)).validate_strict()
    dc = DycoreConfig(**ok)
    assert _mpas_k_h_cutoff(dc, crd) is None
    assert _mpas_k_h_cutoff(dc._replace(mpas_k_h_cutoff_pressure_pa=CUT), crd) == CUT
    p_top = float(crd.pressure_at_half(jnp.asarray(constants.p_ref))[0])
    with pytest.raises(ValueError, match="outside the model's reference pressure range"):
        _mpas_k_h_cutoff(dc._replace(mpas_k_h_cutoff_pressure_pa=0.5 * p_top), crd)
