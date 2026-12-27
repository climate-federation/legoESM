"""Two-layer slab soil (``LandConfig.two_layer_soil``).

One 1 m slab is both the ground the canopy sees and the whole soil heat store,
so at night the ground cannot cool and the sensible heat stays positive and
rising.  The two-layer soil puts a thin top layer under the surface scheme
over the rest of the slab, exchanging ``k_soil (T_top - T_low) / (d_soil/2)``
implicitly.  Energy budget (top + lower layer, per column):

    C_soil (d_top dT_top + d_low dT_low) = dt (G - melt + evap_excess - R)

with ``R`` the semi-implicit surface correction (Robin term; on the canopy
also the shift of G to the start-of-step top layer), added to the sensible heat.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm

from legoesm import constants
from legoesm.core.field import Field
from legoesm.land.config import LandConfig
from legoesm.land.slab_land import (
    step_land,
    step_land_with_diagnostics,
    two_layer_soil_update,
)
from legoesm.land.surface_scheme import SimpleSEBConfig
from legoesm.thermo import surface_latent_heat

from tests._code_at_commit import arrays_at, assert_same_bits
from tests.land.unit import _slab_two_layer_cases
from tests.land.unit._slab_two_layer_cases import (
    DT,
    canopy_params,
    column_state,
    diurnal_forcing,
    single_layer_default,
)

x64 = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                         reason="needs JAX_ENABLE_X64=1 (fp64 budgets / fixture)")
SCHEMES = ("canopy", "simple_seb")


def _cfg(scheme, **kw):
    cfg = LandConfig(two_layer_soil=True, **kw)
    return cfg if scheme == "canopy" else cfg._replace(surface_scheme=SimpleSEBConfig())


def _lp(scheme, ncol):
    return canopy_params(ncol) if scheme == "canopy" else None


# ---------------------------------------------------------------------------
# Single-layer default: bit-for-bit what main computed
# ---------------------------------------------------------------------------

@x64
def test_single_layer_default_is_bitwise_main(tmp_path):
    assert LandConfig().two_layer_soil is False
    assert_same_bits(single_layer_default(),
                     arrays_at("dd4449c69d", _slab_two_layer_cases.__file__,
                               "single_layer_default", tmp_path))


# ---------------------------------------------------------------------------
# The two-node update against the analytic solution
# ---------------------------------------------------------------------------

def _analytic(T1, T2, Q, t, C, d1, d2, k, lam):
    """Exact solution of the linear pair (matrix exponential, augmented):
    c1 dT1/dt = Q - lam (T1 - T1(0)) - K (T1 - T2),  c2 dT2/dt = K (T1 - T2)."""
    K = k / (0.5 * (d1 + d2))
    c1, c2 = C * d1, C * d2
    A = np.array([[-(K + lam) / c1, K / c1, (Q + lam * T1) / c1],
                  [K / c2, -K / c2, 0.0],
                  [0.0, 0.0, 0.0]])
    return np.asarray(expm(jnp.asarray(A * t)) @ jnp.array([T1, T2, 1.0]))[:2]


@x64
@pytest.mark.parametrize("lam", [0.0, 25.0])
def test_two_layer_update_converges_to_the_analytic_two_node_solution(lam):
    T1, T2, Q, C, d1, d2, k = 303.0, 296.0, -60.0, 2.0e6, 0.05, 0.95, 1.2
    exact = _analytic(T1, T2, Q, DT, C, d1, d2, k, lam)
    errs = []
    for n in (1, 2, 4, 8, 16, 32):
        a, b = T1, T2
        for _ in range(n):  # Q, lam held over the step (lam about the sub-step start)
            a_new, b = two_layer_soil_update(a, b, Q - lam * (a - T1), DT / n, C, d1, d2, k,
                                             surface_conductance=lam)
            a = a_new
        errs.append(float(np.max(np.abs(np.array([a, b]) - exact))))
    # Backward Euler: first order, so halving dt halves the error (asymptotically).
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all(ratios > 1.5)
    np.testing.assert_allclose(ratios[-1], 2.0, rtol=0.05)


@x64
@pytest.mark.parametrize("lam", [0.0, 25.0])
def test_two_layer_update_closes_energy_and_solves_its_equations(lam):
    """One step: heat gained == dt (Q - lam dT_top), and both implicit
    equations hold at the solved temperatures (to round-off)."""
    T1, T2, Q, C, d1, d2, k = 303.0, 296.0, -60.0, 2.0e6, 0.05, 0.95, 1.2
    a, b = two_layer_soil_update(T1, T2, Q, DT, C, d1, d2, k, surface_conductance=lam)
    F = k / (0.5 * (d1 + d2)) * (a - b)
    np.testing.assert_allclose(C * d1 * (a - T1) / DT, Q - lam * (a - T1) - F, rtol=0, atol=1e-9)
    np.testing.assert_allclose(C * d2 * (b - T2) / DT, F, rtol=0, atol=1e-9)
    np.testing.assert_allclose(C * (d1 * (a - T1) + d2 * (b - T2)), DT * (Q - lam * (a - T1)),
                               rtol=0, atol=1e-5)


@x64
def test_two_layer_update_is_stable_for_a_huge_step():
    """Backward Euler: no overshoot or growth however long the step, heat conserved."""
    for dt in (3600.0, 1.0e5, 1.0e7):
        T1, T2 = two_layer_soil_update(310.0, 290.0, 0.0, dt, 2.0e6, 0.05, 0.95, 1.2)
        assert 0.0 <= float(T1 - T2) < 20.0
        np.testing.assert_allclose(0.05 * T1 + 0.95 * T2, 0.05 * 310.0 + 0.95 * 290.0,
                                   rtol=1e-15)


# ---------------------------------------------------------------------------
# Energy closure per column, both surface schemes
# ---------------------------------------------------------------------------

def _closure_state(ncol):
    """Wet column, water-limited (dry bucket) column, melting-snow column."""
    s = column_state(ncol, 299.0, T_low=296.5)
    T = jnp.array([299.0, 301.0, constants.T_freeze])
    return s._replace(
        T_soil=s.T_soil.replace(data=T),
        W_bucket=s.W_bucket.replace(data=jnp.array([150.0, 1.0e-3, 150.0])),
        snow_depth=s.snow_depth.replace(data=jnp.array([0.0, 0.0, 4.0])))


@x64
@pytest.mark.parametrize("scheme", SCHEMES)
def test_energy_closes_per_column(scheme):
    ncol = 3
    cfg = _cfg(scheme)
    s0 = _closure_state(ncol)
    for k in (12, 19):  # midday (melt, water limit) and dusk
        _, forc = diurnal_forcing(k, ncol)
        s1, resp, _, so = step_land_with_diagnostics(
            s0, forc, cfg, 1.0, DT, lat=jnp.zeros(ncol), doy=180.0,
            land_params=_lp(scheme, ncol))
        dT1 = s1.T_soil.data - s0.T_soil.data
        dT2 = s1.T_soil_low.data - s0.T_soil_low.data
        stored = cfg.C_soil * (cfg.d_top * dT1 + (cfg.d_soil - cfg.d_top) * dT2)
        # melt mass from the snow budget: snow0 + snowfall - snow1 - sublimation.
        # Over snow the vapour is ice (L_s) plus transpired water (L_v); mass
        # and heat of the exported flux together give the ice share.
        has_snow = s0.snow_depth.data > 1e-6
        L_v, L_s = (surface_latent_heat(s0.T_soil.data, f) for f in (0.0, 1.0))
        ice = (resp.lhflx - L_v * resp.surface_mass_flux) / (L_s - L_v)
        sublim = jnp.where(has_snow, ice, 0.0) * DT
        melt = s0.snow_depth.data + forc.precip_snow * DT - s1.snow_depth.data - sublim
        evap_excess = so.lhflx - resp.lhflx
        # Robin term, plus on the canopy the shift of G from its last Picard
        # ground temperature to the start-of-step top layer.
        R = so.surface_conductance * dT1
        if scheme == "canopy":
            R = R - so.surface_conductance * (so.surface_conductance_T_ref - s0.T_soil.data)
        budget = DT * (so.G_soil + evap_excess - R) - constants.L_f * melt
        np.testing.assert_allclose(stored, budget, rtol=0, atol=1e-6 * DT)
        if k == 12:  # the planted cases really exercise melt and the water limit
            assert float(melt[2]) > 0.0
            if scheme == "simple_seb":  # the canopy's soil demand scales with W
                assert abs(float(evap_excess[1])) > 1.0
        # R leaves as sensible heat
        np.testing.assert_allclose(resp.shflx, so.shflx + R, rtol=1e-12, atol=1e-9)


# ---------------------------------------------------------------------------
# The night sensible heat (the reason for the feature)
# ---------------------------------------------------------------------------

def _night_run(two_layer, days=6, t0=300.0):
    cfg = LandConfig(infiltration_excess=False, two_layer_soil=two_layer)
    lp = canopy_params(1)
    step = jax.jit(lambda s, f: step_land_with_diagnostics(
        s, f, cfg, 1.0, DT, lat=jnp.zeros(1), doy=180.0, land_params=lp))
    s = column_state(1, t0, T_low=t0 if two_layer else None)
    rows = []
    for k in range(days * 24):
        h, f = diurnal_forcing(k, 1)
        s = s._replace(W_bucket=s.W_bucket.replace(data=jnp.full(1, 150.0)))  # keep wet
        T_prev = float(s.T_soil.data[0])
        s, resp, _, _ = step(s, f)
        rows.append((h, float(resp.shflx[0]), float(s.T_soil.data[0]) - T_prev))
    last = np.array(rows[-24:])
    night = last[(last[:, 0] < 5) | (last[:, 0] > 19)]
    evening, morning = night[night[:, 0] > 19], night[night[:, 0] < 5]
    return night[:, 1].mean(), evening[0, 1], morning[-1, 1], np.abs(np.array(rows)[24:, 2]).max()


@x64
def test_two_layer_soil_turns_the_tropical_night_sensible_heat_negative():
    """q_air 0.013 kg/kg, T_air 297 +- 3.5 K, wet forest, 6 days hourly.

    One 1 m slab: the night ground stays warm, SH climbs from negative at dusk
    to positive before dawn (pfjax: +12 W/m2 night mean).  Two layers: the
    5 cm top cools, SH stays negative all night (pfjax -18, CLM -35 W/m2).
    """
    one_mean, one_dusk, one_dawn, _ = _night_run(False)
    two_mean, two_dusk, two_dawn, two_jump = _night_run(True)
    assert one_mean > 0.0 and one_dawn > 0.0 and one_dawn > one_dusk
    assert two_mean < -10.0 and two_dawn < 0.0 and two_dusk < 0.0
    # no dusk/dawn jumps of the top layer (the operator-split adapter: 8-15 K)
    assert two_jump < 3.0


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("bad, match", [
    (dict(d_top=0.0), "d_top"), (dict(d_top=1.0), "d_top"), (dict(d_top=-0.1), "d_top"),
    (dict(k_soil=0.0), "k_soil"), (dict(k_soil=-1.0), "k_soil"),
    (dict(k_soil=float("nan")), "k_soil"),
])
def test_invalid_two_layer_config_raises(scheme, bad, match):
    _, forc = diurnal_forcing(12, 1)
    with pytest.raises(ValueError, match=match):
        step_land(column_state(1, 300.0, T_low=300.0), forc, _cfg(scheme, **bad), 1.0, DT,
                  lat=jnp.zeros(1), land_params=_lp(scheme, 1))


@pytest.mark.parametrize("scheme", SCHEMES)
def test_state_must_match_the_layer_switch(scheme):
    _, forc = diurnal_forcing(12, 1)
    with pytest.raises(ValueError, match="needs LandState.T_soil_low"):
        step_land(column_state(1, 300.0), forc, _cfg(scheme), 1.0, DT,
                  lat=jnp.zeros(1), land_params=_lp(scheme, 1))
    with pytest.raises(ValueError, match="two_layer_soil is False"):
        step_land(column_state(1, 300.0, T_low=300.0), forc,
                  _cfg(scheme)._replace(two_layer_soil=False), 1.0, DT,
                  lat=jnp.zeros(1), land_params=_lp(scheme, 1))


# ---------------------------------------------------------------------------
# jit parity, cubed-sphere shape, gradient
# ---------------------------------------------------------------------------

@x64
@pytest.mark.parametrize("scheme", SCHEMES)
def test_jit_matches_eager_and_cubed_sphere_matches_columns(scheme):
    ncol, shape = 24, (6, 2, 2)
    cfg = _cfg(scheme)
    _, f_col = diurnal_forcing(19, ncol)
    s_col = column_state(ncol, 299.0, T_low=297.0)
    s_col = s_col._replace(T_soil=s_col.T_soil.replace(data=jnp.linspace(295.0, 303.0, ncol)))
    run = lambda s, f, lp: step_land(s, f, cfg, 1.0, DT, lat=jnp.zeros(f.sw_down.shape),  # noqa: E731
                                     doy=180.0, land_params=lp)
    eager = run(s_col, f_col, _lp(scheme, ncol))
    jitted = jax.jit(run)(s_col, f_col, _lp(scheme, ncol))
    np.testing.assert_allclose(jitted[0].T_soil_low.data, eager[0].T_soil_low.data, rtol=1e-12)
    np.testing.assert_allclose(jitted[1].shflx, eager[1].shflx, rtol=1e-10, atol=1e-10)

    grid = lambda x: x.reshape(shape) if getattr(x, "ndim", 0) == 1 else x  # noqa: E731
    s_cs = jax.tree.map(grid, s_col)
    f_cs = jax.tree.map(grid, f_col)
    lp_cs = None if scheme == "simple_seb" else jax.tree.map(grid, _lp(scheme, ncol))
    cs = run(s_cs, f_cs, lp_cs)
    assert cs[0].T_soil_low.data.shape == shape
    np.testing.assert_allclose(cs[0].T_soil_low.data.reshape(-1), eager[0].T_soil_low.data,
                               rtol=1e-12)
    np.testing.assert_allclose(cs[0].T_soil.data.reshape(-1), eager[0].T_soil.data, rtol=1e-12)


@functools.lru_cache(maxsize=None)
def _step_of_parameters(scheme):
    """One compiled step (and one compiled gradient) for both parameters."""
    base = _cfg(scheme)
    return jax.jit(lambda p, s, f: step_land(
        s, f, base._replace(**p), 1.0, DT, lat=jnp.zeros(1), doy=180.0,
        land_params=_lp(scheme, 1)))


@x64
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("field", ["k_soil", "d_top"])
def test_gradient_wrt_two_layer_parameters_matches_finite_difference(scheme, field):
    p0 = {k: float(getattr(_cfg(scheme), k)) for k in ("k_soil", "d_top")}

    def loss(p):
        s = column_state(1, 301.0, T_low=297.0)
        for k in (18, 19, 20):
            _, f = diurnal_forcing(k, 1)
            s, resp, _ = _step_of_parameters(scheme)(p, s, f)
        return jnp.sum(s.T_soil.data) + jnp.sum(resp.shflx) / 10.0

    g = float(jax.grad(loss)(p0)[field])
    h = 1e-5 * p0[field]
    fd = (float(loss({**p0, field: p0[field] + h}))
          - float(loss({**p0, field: p0[field] - h}))) / (2 * h)
    assert np.isfinite(g) and abs(g) > 1e-6
    np.testing.assert_allclose(g, fd, rtol=2e-3)


# ---------------------------------------------------------------------------
# Initialisation and restart
# ---------------------------------------------------------------------------

def test_initialisers_carry_the_lower_layer_only_when_on():
    from legoesm.coupler.coupler import init_surface_state
    from legoesm.land.scm import _init_slab_land_state

    for on in (False, True):
        sfc = init_surface_state((6, 2, 2), T_soil_init=291.0,
                                 land_config=LandConfig(two_layer_soil=on))
        scm = _init_slab_land_state(3, 291.0, 75.0, two_layer_soil=on)
        for land in (sfc.land, scm):
            if on:
                np.testing.assert_array_equal(land.T_soil_low.data, land.T_soil.data)
            else:
                assert land.T_soil_low is None


def test_coupled_restart_round_trip_and_single_layer_seed():
    from legoesm.coupler.coupler import init_surface_state
    from legoesm.driver.coupled_esm_driver import (
        _flatten_pytree_to_npz,
        _restore_pytree_from_npz,
        seed_lower_soil_layer,
    )

    shape = (6, 2, 2)
    two = init_surface_state(shape, T_soil_init=291.0,
                             land_config=LandConfig(two_layer_soil=True))
    saved = two._replace(land=two.land._replace(
        T_soil=two.land.T_soil.replace(data=two.land.T_soil.data + 3.0),
        T_soil_low=two.land.T_soil_low.replace(data=two.land.T_soil_low.data - 2.0)))

    # two-layer checkpoint -> two-layer run: the lower layer round-trips
    data = _flatten_pytree_to_npz(saved, "sfc_")
    assert any("T_soil_low" in k for k in data)
    restored, ok = _restore_pytree_from_npz(two, _Npz(data), "sfc_", "test")
    restored = seed_lower_soil_layer(restored, data.keys())
    assert ok
    np.testing.assert_array_equal(restored.land.T_soil_low.data, saved.land.T_soil_low.data)
    np.testing.assert_array_equal(restored.land.T_soil.data, saved.land.T_soil.data)

    # single-layer checkpoint -> two-layer run: lower layer seeded from restored T_soil
    one = init_surface_state(shape, T_soil_init=291.0, land_config=LandConfig())
    one = one._replace(land=one.land._replace(
        T_soil=one.land.T_soil.replace(data=one.land.T_soil.data + 5.0)))
    data1 = _flatten_pytree_to_npz(one, "sfc_")
    restored1, _ = _restore_pytree_from_npz(two, _Npz(data1), "sfc_", "test")
    assert float(restored1.land.T_soil_low.data[0, 0, 0]) == 291.0  # fresh init before seeding
    seeded = seed_lower_soil_layer(restored1, data1.keys())
    np.testing.assert_array_equal(seeded.land.T_soil_low.data, one.land.T_soil.data)

    # single-layer run: untouched
    assert seed_lower_soil_layer(one, data1.keys()) is one


class _Npz:
    """The ``.files`` + ``__getitem__`` face of ``np.load`` over a dict."""

    def __init__(self, d):
        self._d = d
        self.files = list(d)

    def __getitem__(self, k):
        return self._d[k]


def test_two_layer_state_is_a_static_field():
    """T_soil_low is a ``Field`` pytree leaf container, None when off."""
    s = column_state(2, 300.0, T_low=299.0)
    assert isinstance(s.T_soil_low, Field)
    assert len(jax.tree.leaves(s)) == len(jax.tree.leaves(column_state(2, 300.0))) + 1


# ---------------------------------------------------------------------------
# Review follow-ups (codex 2026-11-30)
# ---------------------------------------------------------------------------

class _DepthCanopyParams(NamedTuple):
    LAI: jax.Array
    SAI: jax.Array
    hc: jax.Array
    rz0m: jax.Array
    rd: jax.Array
    d_leaf: jax.Array
    fC4: jax.Array
    W_max: jax.Array
    d_soil: jax.Array


def test_per_cell_soil_depth_is_validated_elementwise():
    """A per-cell d_soil array is checked per cell (it once crashed the guard)."""
    from legoesm.land.slab_land import _check_two_layer_soil

    s = column_state(2, 300.0, T_low=299.0)
    cfg = _cfg("canopy")
    check = lambda d: _check_two_layer_soil(s, cfg, jnp.asarray(d))  # noqa: E731
    check([1.0, 1.0])
    jax.jit(check)([1.0, 1.0])  # traced d_soil: left unchecked, no crash
    with pytest.raises(ValueError, match="d_top"):  # concrete bad d_top still caught
        jax.jit(lambda d: _check_two_layer_soil(s, cfg._replace(d_top=-0.05), d))([1.0, 1.0])
    for bad in ([1.0, 0.03], [1.0, float("inf")]):
        with pytest.raises(ValueError, match="d_top"):
            check(bad)
    # and through the step with provider-supplied per-cell depths
    _, forc = diurnal_forcing(12, 2)
    lp = _DepthCanopyParams(*canopy_params(2), d_soil=jnp.array([1.0, 0.5]))
    new, _ = step_land(s, forc, cfg, 1.0, DT, lat=jnp.zeros(2), land_params=lp)[:2]
    assert np.all(np.isfinite(new.T_soil_low.data))
    with pytest.raises(ValueError, match="d_top"):
        step_land(s, forc, cfg, 1.0, DT, lat=jnp.zeros(2),
                  land_params=lp._replace(d_soil=jnp.array([1.0, 0.04])))


def test_lower_layer_shape_must_match():
    _, forc = diurnal_forcing(12, 2)
    s = column_state(2, 300.0, T_low=299.0)
    s = s._replace(T_soil_low=s.T_soil_low.replace(data=jnp.array(299.0)))
    with pytest.raises(ValueError, match="shape"):
        step_land(s, forc, _cfg("simple_seb"), 1.0, DT, lat=jnp.zeros(2))


def test_two_layer_checkpoint_into_single_layer_run_is_refused():
    from legoesm.coupler.coupler import init_surface_state
    from legoesm.driver.coupled_esm_driver import (
        _flatten_pytree_to_npz,
        check_soil_layer_checkpoint,
        seed_lower_soil_layer,
    )

    two = init_surface_state((6, 2, 2), land_config=LandConfig(two_layer_soil=True))
    one = init_surface_state((6, 2, 2), land_config=LandConfig())
    keys = _flatten_pytree_to_npz(two, "sfc_").keys()
    for fn in (check_soil_layer_checkpoint, seed_lower_soil_layer):
        with pytest.raises(ValueError, match="two_layer_soil=True"):
            fn(one, keys)
    assert check_soil_layer_checkpoint(two, keys) is True


def test_two_layer_tunables_are_inactive_when_off():
    from legoesm.land.config import inactive_land_param_names
    assert inactive_land_param_names(LandConfig()) == {"land.slab.d_top", "land.slab.k_soil"}
    assert inactive_land_param_names(LandConfig(two_layer_soil=True)) == frozenset()
