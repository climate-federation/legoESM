"""Host adapter of the WRF v4.8.0 Tiedtke port (``tiedtke.tiedtke_convection``).

The port itself is certified against the running Fortran in
tests/atmosphere/test_tiedtke_wrf_oracle.py.  These tests pin the MAPPING the
adapter adds on the same oracle fixture columns: the land weight (exactly the
oracle's land mask at land fraction 0 / 1, ocean for None), the output fields
onto ConvectionOutput, and the surface precipitation emitted in the lowest
layer (its column integral is exactly the oracle precipitation).
"""

from __future__ import annotations

import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics._shared import compute_rho
from legoesm.atmosphere.physics.convection import tiedtke
from legoesm.atmosphere.physics.convection.tiedtke import (
    tiedtke_convection, tiedtke_wrf,
)

_FIX = (Path(__file__).parents[1] / "atmosphere" / "oracle_fixtures"
        / "tiedtke_wrf.npz")
_IN = ("T", "q_v", "u", "v", "p_full", "p_half", "geopotential", "omega",
       "dq_v_dt_dyn", "dq_v_dt_pbl", "surface_moisture_flux", "sigma")


@pytest.fixture(scope="module")
def case():
    f = dict(np.load(_FIX))
    a = {k: jnp.asarray(f[f"F2/in/{k}"], jnp.float64) for k in _IN}
    land = np.asarray(f["F2/in/land"])
    assert land.any() and (~land).any()  # both surface types present
    return a, land, json.loads(str(f["meta"]))["dt"]


def _adapter(a, dt, land_frac, *, icon_koe=False, koe_config=None):
    return tiedtke_convection(
        a["T"], a["q_v"], a["p_full"], a["p_half"], a["u"], a["v"], dt,
        geopotential=a["geopotential"], omega=a["omega"],
        dq_v_dt_dyn=a["dq_v_dt_dyn"], dq_v_dt_pbl=a["dq_v_dt_pbl"],
        surface_moisture_flux=a["surface_moisture_flux"],
        land_frac=land_frac, sigma=a["sigma"], icon_koe=icon_koe, koe_config=koe_config)


def _port(a, dt, land):
    return tiedtke_wrf(**{k: a[k] for k in _IN}, land=jnp.asarray(land),
                       dt=dt)


def test_adapter_maps_port_outputs_exactly(case):
    """Land fraction 0/1 reproduces the oracle land mask BITWISE, and every
    ConvectionOutput field is the port's field."""
    a, land, dt = case
    out, mfu = _adapter(a, dt, jnp.asarray(land, jnp.float64))
    ref = _port(a, dt, land)
    assert int(np.asarray(ref.ldcum).sum()) >= 10
    # dT_dt adds the fusion heat of the detrained ice and surface snow (#2850)
    dT_ref = (ref.dT_dt + (constants.L_f / constants.c_pd) * ref.dq_i_dt
              + ref.dT_dt_snow_fusion)
    for ours, theirs in (
            (out.dT_dt, dT_ref), (out.dq_v_dt, ref.dq_v_dt),
            (out.dq_c_conv_dt, ref.dq_c_dt), (out.dq_i_conv_dt, ref.dq_i_dt),
            (out.du_dt_conv, ref.du_dt), (out.dv_dt_conv, ref.dv_dt),
            (out.precip_frozen_sfc, ref.precip_snow), (mfu, ref.mfu)):
        np.testing.assert_array_equal(np.asarray(ours), np.asarray(theirs))
    np.testing.assert_array_equal(np.asarray(out.convective_mask),
                                  np.asarray(ref.ldcum, np.float64))
    np.testing.assert_array_equal(np.asarray(out.cape), 0.0)


def test_land_weight_changes_answer_and_none_is_ocean(case):
    """The land weight is read (all-land differs from the mixed fixture on its
    ocean columns) and land_frac=None is the all-ocean oracle, bitwise."""
    a, land, dt = case
    ocean = np.zeros_like(land)
    out_none, _ = _adapter(a, dt, None)
    np.testing.assert_array_equal(np.asarray(out_none.dq_v_dt),
                                  np.asarray(_port(a, dt, ocean).dq_v_dt))
    out_land, _ = _adapter(a, dt, jnp.ones(land.shape, jnp.float64))
    np.testing.assert_array_equal(np.asarray(out_land.dq_v_dt),
                                  np.asarray(_port(a, dt, ~ocean).dq_v_dt))
    assert not np.array_equal(np.asarray(out_land.dT_dt),
                              np.asarray(out_none.dT_dt))


def test_surface_precip_is_lowest_layer_and_integrates_exactly(case):
    a, land, dt = case
    out, _ = _adapter(a, dt, jnp.asarray(land, jnp.float64))
    ref = _port(a, dt, land)
    dq_r = np.asarray(out.dq_r_conv_dt)
    np.testing.assert_array_equal(dq_r[:, :-1], 0.0)
    dp = np.diff(np.asarray(a["p_half"]), axis=1)
    col = np.sum(dq_r * dp, axis=1) / constants.g
    np.testing.assert_allclose(col, np.asarray(ref.precip), rtol=1e-13,
                               atol=0.0)
    assert np.max(np.asarray(ref.precip)) > 0.0


def test_adapter_jit_matches_eager(case):
    a, land, dt = case
    lf = jnp.asarray(land, jnp.float64)
    eager, _ = _adapter(a, dt, lf)
    jitted, _ = jax.jit(lambda aa, l: _adapter(aa, dt, l))(a, lf)
    for k in ("dT_dt", "dq_v_dt", "dq_r_conv_dt", "du_dt_conv"):
        # the oracle test's metric and tolerance: max|diff| / max|ref|
        x, ref = np.asarray(getattr(jitted, k)), np.asarray(getattr(eager, k))
        assert np.max(np.abs(x - ref)) <= 1e-10 * np.max(np.abs(ref)), k


def test_adapter_gradient_wrt_land_fraction_finite(case):
    """The smooth land weight carries a finite gradient (the fixture's land
    fractions sit at 0/1, where it is ~0; at 0.5 it is O(sharpness))."""
    a, land, dt = case

    def loss(lf):
        out, _ = _adapter(a, dt, lf)
        return jnp.sum(out.dT_dt)

    g = jax.grad(loss)(jnp.full(land.shape, 0.5, jnp.float64))
    assert np.all(np.isfinite(np.asarray(g)))


# ---------------------------------------------------------------------------
# RULE 0 column budgets (#2850), x64
# ---------------------------------------------------------------------------
_NLEV, _SIGMA_TOP, _DT = 30, 0.02, 600.0


def _moist_columns(T_top, T_sfc=300.0):
    """The #2850 report's 32 moist tropical columns (fp64 sigma levels,
    low-level moisture convergence 3e-8 kg/kg/s, surface exchange 3e-5)."""
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    from legoesm.grids.vertical import create_sigma_coordinate
    sig = create_sigma_coordinate(_NLEV, sigma_top=_SIGMA_TOP, dtype=jnp.float64)
    rng = np.random.default_rng(0)
    n, s3 = 32, (4, 8, _NLEV)
    Tp = T_sfc - (T_sfc - T_top) * np.linspace(0, 1, _NLEV)[::-1]
    T = np.broadcast_to(Tp, s3) + rng.normal(0, 0.3, s3)
    qp = 18e-3 * np.exp(-3 * np.linspace(0, 1, _NLEV)[::-1])
    q = np.broadcast_to(qp, s3) * (1 + 0.05 * rng.normal(0, 1, s3))
    T, q = (jnp.asarray(x.reshape(n, _NLEV)) for x in (T, q))
    ps = jnp.full(n, 1.0e5)
    ph = jnp.asarray(sig.sigma_half)[None] * ps[:, None]
    z, _ = compute_heights_from_sigma(T, ph, q)
    z0 = jnp.zeros((n, _NLEV))
    a = dict(T=T, q_v=q, u=z0, v=z0,
             p_full=jnp.asarray(sig.sigma_full)[None] * ps[:, None], p_half=ph,
             geopotential=constants.g * z, omega=z0,
             dq_v_dt_dyn=jnp.where(jnp.arange(_NLEV) >= _NLEV - 4, 3.0e-8, 0.0)
             * jnp.ones((n, 1)),
             dq_v_dt_pbl=z0, surface_moisture_flux=jnp.full(n, 3.0e-5),
             sigma=jnp.broadcast_to(jnp.asarray(sig.sigma_full), (n, _NLEV)))
    return a, (ph[:, 1:] - ph[:, :-1]) / constants.g


def test_water_closes_where_downdraft_outevaporates_the_updraft():
    """Weak convection (240 K top): active columns whose downdraft evaporates
    more than the updraft rains out.  WRF clips that negative surface flux and
    created up to 4.6e-5 kg/m2/s (7e-2 of int|dq_v| dp/g); the port now takes
    the deficit out of the downdraft evaporation, so int(dq_v + dq_c + dq_i)
    dp/g + precip = 0 to round-off in every column."""
    a, dpg = _moist_columns(240.0)
    o = tiedtke_wrf(**a, land=jnp.zeros(32), dt=_DT)
    ld, P = np.asarray(o.ldcum), np.asarray(o.precip)
    assert (ld & (P == 0.0)).sum() >= 5     # the clip binds in these columns
    resid, scale = _water_resid(o, dpg)
    assert np.all(np.abs(resid) <= 1e-12 * np.maximum(scale, 1e-30)), (
        np.max(np.abs(resid) / np.maximum(scale, 1e-30)))
    assert np.all(P >= 0.0)


def _water_resid(o, dpg):
    resid = np.asarray(jnp.sum((o.dq_v_dt + o.dq_c_dt + o.dq_i_dt) * dpg, -1)
                       + o.precip)
    return resid, np.asarray(jnp.sum(jnp.abs(o.dq_v_dt) * dpg, -1))


def test_water_closes_with_surface_rain_and_snow(monkeypatch):
    """Sub-cloud evaporation shared over rain AND snow: WRF shares the snow
    over the already-reduced rain + snow, losing less precipitation than the
    tendencies evaporated.  No fixture column brings both to the surface (the
    port melts all snow at tmelt + 2 K), so the melt threshold is lifted out
    of reach to make every deep column mixed."""
    import legoesm.atmosphere.physics.convection.tiedtke as tmod
    monkeypatch.setattr(tmod, "_WRF_MELT_DT", 1.0e3)
    a, dpg = _moist_columns(200.0)
    o = tmod.tiedtke_wrf(**a, land=jnp.zeros(32), dt=_DT)
    P, S = np.asarray(o.precip), np.asarray(o.precip_snow)
    assert ((S > 0.0) & (P - S > 0.0)).sum() >= 10     # mixed columns
    resid, scale = _water_resid(o, dpg)
    assert np.all(np.abs(resid) <= 1e-12 * np.maximum(scale, 1e-30)), (
        np.max(np.abs(resid) / np.maximum(scale, 1e-30)))


@pytest.mark.parametrize("T_sfc,min_snow", [(300.0, None), (272.0, 1.0e-3)])
def test_frozen_moist_enthalpy_closes_with_detrained_ice(T_sfc, min_snow):
    """Deep convection (200 K top) detrains ice into the host's frozen q_i.
    In the host convention h = c_pd T + L_v q_v - L_f q_i, with the surface
    snow leaving at -L_f per kg, int(c_pd dT + L_v dq_v - L_f dq_i) dp/g -
    L_f snow = 0.  Without the adapter's fusion heat it is -L_f int dq_i dp/g
    (283 W/m2 in the report); without the snow's it is -L_f snow (2.4 kW/m2
    on the cold columns)."""
    a, dpg = _moist_columns(200.0, T_sfc)
    out, _ = tiedtke_convection(
        a["T"], a["q_v"], a["p_full"], a["p_half"], a["u"], a["v"], _DT,
        geopotential=a["geopotential"], omega=a["omega"],
        dq_v_dt_dyn=a["dq_v_dt_dyn"], dq_v_dt_pbl=a["dq_v_dt_pbl"],
        surface_moisture_flux=a["surface_moisture_flux"], land_frac=None,
        sigma=a["sigma"])
    snow = np.asarray(out.precip_frozen_sfc)
    if min_snow is None:          # warm surface: all snow melts aloft
        np.testing.assert_array_equal(snow, 0.0)
    else:                         # cold surface: snow reaches the ground
        assert snow.min() > min_snow
    ice = np.asarray(jnp.sum(out.dq_i_conv_dt * dpg, -1))
    assert ice.max() * constants.L_f > 100.0     # > 100 W/m2 of fusion heat
    dH = np.asarray(jnp.sum((constants.c_pd * out.dT_dt
                             + constants.L_v * out.dq_v_dt
                             - constants.L_f * out.dq_i_conv_dt) * dpg, -1)
                    - constants.L_f * out.precip_frozen_sfc)
    scale = np.asarray(jnp.sum(jnp.abs(constants.c_pd * out.dT_dt) * dpg, -1))
    assert np.all(np.abs(dH) <= 1e-12 * scale), np.max(np.abs(dH) / scale)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("T_top,T_sfc", [(240.0, 300.0), (200.0, 272.0)])
def test_budget_corrections_have_finite_gradients(T_top, T_sfc, dtype):
    """The clip-deficit correction (240 K top, clip binds) and the snow fusion
    heat (272 K surface) carry finite, non-zero gradients, fp32 included."""
    a, _ = _moist_columns(T_top, T_sfc)
    a = {k: v.astype(dtype) for k, v in a.items()}

    def loss(T, q):
        out, _ = tiedtke_convection(
            T, q, a["p_full"], a["p_half"], a["u"], a["v"], _DT,
            geopotential=a["geopotential"], omega=a["omega"],
            dq_v_dt_dyn=a["dq_v_dt_dyn"], dq_v_dt_pbl=a["dq_v_dt_pbl"],
            surface_moisture_flux=a["surface_moisture_flux"], land_frac=None,
            sigma=a["sigma"])
        return jnp.sum(out.dT_dt) + 1.0e3 * jnp.sum(out.dq_v_dt)

    gT, gq = jax.grad(loss, argnums=(0, 1))(a["T"], a["q_v"])
    for g in (gT, gq):
        assert np.all(np.isfinite(np.asarray(g)))
    assert np.any(np.asarray(gT) != 0.0)


def test_icon_koe_exposes_tiedtke_detrainment_and_updraft_water(case):
    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig

    a, land, dt = case
    ordinary, ordinary_carry = _adapter(a, dt, land)
    out, carry = _adapter(a, dt, land, icon_koe=True,
                          koe_config=IconCloudCoverConfig(tiedtke_type_rel_width=0.))
    ref = _port(a, dt, land)
    assert ordinary.icon_koe_convection is None
    expected = (ordinary, ordinary_carry)
    actual = (out._replace(icon_koe_convection=None), carry)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
    plume = out.icon_koe_convection
    assert plume.class_weights is None
    np.testing.assert_array_equal(plume.ktype, jnp.where(ref.ldcum, ref.ktype, 0))
    for values in (plume.pmfude_rate, plume.plu):
        assert bool(jnp.all(jnp.isfinite(values)))
        assert bool(jnp.any(values > 0.))
        np.testing.assert_array_equal(values[~ref.ldcum], 0.)


@pytest.mark.parametrize("at_zero", [False, True], ids=["budget", "zero_rate_jvp"])
def test_icon_koe_tiedtke_volume_detrainment_uses_full_layer_thickness(
        case, monkeypatch, at_zero):
    a, land, dt = case
    ascent = tiedtke._wrf_cuasc
    mass_rate = jnp.linspace(0.001, 0.002, a["T"].shape[-1])

    def volume_rate(source):
        def prescribe_detrainment(*args, icon_koe=False, **kwargs):
            result = ascent(*args, icon_koe=icon_koe, **kwargs)
            if icon_koe:
                # Exercise both end layers even when the natural plume misses them.
                result["mass_detrainment"] = jnp.pad(source, (1, 0))
            return result

        with monkeypatch.context() as patch:
            patch.setattr(tiedtke, "_wrf_cuasc", prescribe_detrainment)
            out, _ = _adapter(a, dt, land, icon_koe=True)
        plume = out.icon_koe_convection
        return plume.pmfude_rate, plume.ktype != 0

    if at_zero:
        value, rate, active = jax.jvp(
            volume_rate, (jnp.zeros_like(mass_rate),), (mass_rate,), has_aux=True)
        np.testing.assert_array_equal(value, 0.)
    else:
        rate, active = volume_rate(mass_rate)
    dz = jnp.diff(a["p_half"]) / (
        constants.g * compute_rho(a["T"], a["p_full"], a["q_v"]))
    assert bool(jnp.any(active))
    assert bool(jnp.any(~active))
    recovered = rate * dz
    np.testing.assert_allclose(recovered, jnp.where(active[:, None], mass_rate, 0.),
                               rtol=1e-12, atol=0.)


def _koe_type_fixture(case):
    """Place the banked columns at known relative distances from the WRF threshold."""
    a, land, dt = case
    convergence = jnp.sum(
        (a["dq_v_dt_dyn"] + a["dq_v_dt_pbl"]) * jnp.diff(a["p_half"]), axis=-1)
    critical_flux = convergence / (tiedtke._WRF_TYPE1_EVAP_FACTOR * constants.g)
    return a, land, dt, critical_flux


def _koe_type_response(a, land, dt, flux, config):
    from types import SimpleNamespace

    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import run_icon_koe_columns

    inputs = {**a, "surface_moisture_flux": flux}
    out, _ = _adapter(inputs, dt, land, icon_koe=True, koe_config=config)
    coord = SimpleNamespace(
        pressure_at_full=lambda _: a["p_full"], pressure_at_half=lambda _: a["p_half"],
        reference_z_half=jnp.linspace(30000., 0., a["T"].shape[-1] + 1))
    zeros = jnp.zeros_like(a["T"])
    # Give the real Tiedtke weights a common plume and clear background so
    # saturated stratiform cover cannot mask the type-sensitive response.
    plume = out.icon_koe_convection._replace(
        pmfude_rate=jnp.full_like(zeros, 1e-4), plu=jnp.full_like(zeros, 1e-3))
    clouds = run_icon_koe_columns(
        a["T"], a["p_half"][:, -1], {"q_v": 1e-3 * a["q_v"], "q_c": zeros}, coord,
        jnp.zeros_like(a["p_half"]), zeros, dt, convection=(plume, zeros),
        config=config)
    return clouds, plume


def test_koe_tiedtke_type_default_gaps(case):
    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig

    a, land, dt, critical_flux = _koe_type_fixture(case)
    flux = critical_flux / 1.005
    default = IconCloudCoverConfig()
    # F2 columns in fixture order. The control gives deep clouds a distinct
    # lifetime so the blend is observable at the production routing width.
    production_gaps = np.zeros(21)
    control_gaps = np.zeros(21)
    control_gaps[18] = 0.08578488798865863
    for config, expected in ((default, production_gaps),
                             (default._replace(tune_tau_deep=3000.), control_gaps)):
        hard, _ = _koe_type_response(
            a, land, dt, flux, config._replace(tiedtke_type_rel_width=0.))
        smooth, plume = _koe_type_response(a, land, dt, flux, config)
        gaps = jnp.max(jnp.abs(smooth.cc_tot - hard.cc_tot), axis=-1)
        np.testing.assert_allclose(gaps, expected, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(plume.class_weights.sum(axis=0), 1., rtol=0., atol=1e-15)


def test_koe_tiedtke_type_default_gradient(case):
    from jax.test_util import check_grads

    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig

    a, land, dt, critical_flux = _koe_type_fixture(case)
    # The bank's deep column straddles the moisture-convergence switch.
    column = slice(18, 19)
    a = {name: values[column] for name, values in a.items()}
    config = IconCloudCoverConfig(tune_tau_deep=3000.)

    def response(ratio):
        clouds, _ = _koe_type_response(a, land[column], dt, critical_flux[column] / ratio, config)
        return clouds.cc_tot.sum()

    ratio = jnp.asarray(1.005)
    tangent = jax.grad(response)(ratio)
    assert bool(jnp.isfinite(tangent) & (tangent != 0.))
    check_grads(response, (ratio,), order=1, modes=("fwd", "rev"), eps=1e-6,
                atol=1e-7, rtol=1e-6)


def test_koe_tiedtke_outside_bands_is_one_hot(case):
    a, land, dt = case
    out, _ = _adapter(a, dt, land, icon_koe=True)
    plume = out.icon_koe_convection
    np.testing.assert_array_equal(plume.class_weights.T, jax.nn.one_hot(plume.ktype, 4))


def test_koe_tiedtke_accumulates_multiple_midlevel_launches(monkeypatch):
    nlev = 8
    width = 0.01
    p_half = jnp.linspace(1e4, 1e5, nlev + 2)
    height = jnp.linspace(2e4, 0., nlev + 2)
    full_height = (height[:-1] + height[1:]) / 2
    temp = jnp.full(nlev + 1, 280.)
    sat = jnp.full_like(temp, 0.01)
    threshold = tiedtke._WRF_MID_RH * sat
    # Two eligible launches with ramp fractions 1/2 and 1/4. Keep the
    # parcels unsaturated so the first launch cannot preempt the second.
    q = jnp.zeros_like(temp).at[6].set(threshold[6] * (1. + width / 2))
    q = q.at[5].set(threshold[5] * (1. + width / 4))
    zero = jnp.zeros_like(temp)
    monkeypatch.setattr(tiedtke, "_wrf_cuadjtq", lambda t, q, *args: (t, q))
    inputs = dict(
        K=nlev, dt=60., paph=p_half, pgeo=full_height, pgeoh=height,
        ptenh=temp, pqenh=q, pqsenh=sat, pten=temp, pqen=q, pqsen=sat,
        pap=(p_half[:-1] + p_half[1:]) / 2, puen=zero, pven=zero, pverv=zero,
        klwmin=3, khmin=3, zhhatt=zero, zhcbase=0.,
    )
    state = dict(
        ldcum=jnp.bool_(False), ktype=jnp.int32(0), klab=zero.astype(jnp.int32),
        kctop0=jnp.int32(2), kcbot=jnp.int32(7), pmfub=0., pentr=0.,
        ptu=temp, pqu=q, puu=zero, pvu=zero,
    )
    out = tiedtke._wrf_cuasc(inputs, state, koe_type_rel_width=width)
    assert not out["ldcum"]
    np.testing.assert_allclose(out["koe_mid"], 0.5 + 0.5 * 0.15625, rtol=1e-12)


@pytest.mark.parametrize("width", [-0.01, float("nan"), float("inf"), -float("inf")])
def test_tiedtke_wrf_rejects_invalid_koe_width(case, width):
    a, land, dt = case
    with pytest.raises(ValueError, match="Tiedtke KOE type"):
        tiedtke_wrf(**{k: a[k] for k in _IN}, land=land, dt=dt,
                   icon_koe=True, koe_type_rel_width=width)


@pytest.mark.parametrize("switch, expected_gap", [
    ("depth", 0.08578544677420147),
    ("midlevel", 0.2777507219098962),
])
def test_koe_tiedtke_depth_and_midlevel_bands(case, switch, expected_gap, monkeypatch):
    from jax.test_util import check_grads

    from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig

    a, land, dt = case
    index = 1 if switch == "depth" else 12
    column = slice(index, index + 1)
    a = {name: values[column] for name, values in a.items()}
    land = land[column]
    config = IconCloudCoverConfig(tune_tau_deep=3000.)
    hard_config = config._replace(tiedtke_type_rel_width=0.)
    if switch == "depth":
        # Column 1's first-ascent pressure depth, just inside the shallow band.
        monkeypatch.setattr(tiedtke, "_WRF_ZDNOPRC", 10326.131837305395 / 0.995)
        scale_inputs = lambda factor: {**a, "p_half": factor * a["p_half"]}
        hard_type, blended_type = 2, 1
    else:
        # Column 12's midlevel launch is at padded level 28 (input index 27).
        monkeypatch.setattr(tiedtke, "_WRF_MID_RH", 0.9499999920828613 / 1.005)
        scale_inputs = lambda factor: {**a, "q_v": a["q_v"].at[:, 27].multiply(factor)}
        hard_type, blended_type = 3, 0

    flux = a["surface_moisture_flux"]
    hard, hard_plume = _koe_type_response(a, land, dt, flux, hard_config)
    smooth, plume = _koe_type_response(a, land, dt, flux, config)
    np.testing.assert_array_equal(hard_plume.ktype, [hard_type])
    assert 0. < float(plume.class_weights[blended_type, 0]) < 1.
    if switch == "midlevel":
        np.testing.assert_allclose(plume.class_weights[:, 0], [0.5, 0., 0., 0.5],
                                   rtol=1e-6, atol=1e-12)
    assert jnp.count_nonzero(plume.class_weights) == 2
    gaps = jnp.max(jnp.abs(smooth.cc_tot - hard.cc_tot), axis=-1)
    np.testing.assert_allclose(gaps, [expected_gap], rtol=1e-6, atol=1e-12)

    def response(factor):
        out, _ = _adapter(scale_inputs(factor), dt, land, icon_koe=True, koe_config=config)
        return out.icon_koe_convection.class_weights[blended_type, 0]

    factor = jnp.asarray(1.)
    tangent = jax.grad(response)(factor)
    assert bool(jnp.isfinite(tangent) & (tangent != 0.))
    check_grads(response, (factor,), order=1, modes=("fwd", "rev"), eps=1e-7,
                atol=1e-7, rtol=1e-6)
