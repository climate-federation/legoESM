"""CAM6 dew limiter (qneg4): the hard limit against the CAM reference
(``oracle_fixtures/cam_qneg4.npz``, written by
``scripts/validate/oracle/cam_qneg4/make_fixture.py``), the recorded gaps of the
smooth default (RULE 5), its gradient, and the water and energy budgets of the
routed flux on the MPAS turbulence lane (RULE 0)."""
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig  # noqa: E402
from legoesm.atmosphere.physics.turbulence.dew_limiter import dew_limit_increase  # noqa: E402
from legoesm.atmosphere.physics.turbulence.integration import (  # noqa: E402
    _make_mpas_turbulence, materialize_sub_config,
)
from legoesm.thermo import charged_latent_heat  # noqa: E402

_FX = Path(__file__).resolve().parent / "oracle_fixtures"
REF, GAP = _FX / "cam_qneg4.npz", _FX / "cam_qneg4_default_gap.npz"
LIMITED, UNTOUCHED, IN_BAND = (2, 3, 5, 7, 9), (0, 1, 4, 8), (6, 7)
DEFAULT_W = 0.01


@pytest.fixture(scope="module")
def fx():
    return {k: jnp.asarray(v) for k, v in np.load(REF).items()}


def _new_flux(f, w):
    return f["qflx"] + dew_limit_increase(f["qflx"], f["q_bot"], f["dp_bot"], float(f["dt"]), w)


def measure_default_gap(f):
    return np.abs(np.asarray(_new_flux(f, DEFAULT_W) - f["qflx_ref"]))


def test_fixture_uses_this_models_constants(fx):
    assert float(fx["g"]) == constants.g and float(fx["L_v"]) == constants.L_v
    from legoesm.atmosphere.physics.turbulence import dew_limiter
    assert float(fx["qmin"]) == dew_limiter._QMIN_VAPOUR


def test_hard_limit_matches_cam(fx):
    E = _new_flux(fx, 0.0)
    np.testing.assert_allclose(E, fx["qflx_ref"], rtol=1e-13, atol=0)
    # CAM's heat move, at one latent heat (a single surface): latent -> sensible.
    d = E - fx["qflx"]
    np.testing.assert_allclose(fx["lhflx"] + d * constants.L_v, fx["lhflx_ref"], rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(fx["shflx"] - d * constants.L_v, fx["shflx_ref"], rtol=1e-13, atol=1e-12)
    assert np.all(np.asarray(d)[list(LIMITED)] > 0) and np.all(np.asarray(d)[list(UNTOUCHED) + [6]] == 0)


def test_default_gaps_are_the_recorded_ones(fx):
    stored, got = np.load(GAP)["qflx"], measure_default_gap(fx)
    np.testing.assert_allclose(got, stored, rtol=1e-6, atol=1e-12)
    # the default differs from CAM inside the band only; elsewhere it is CAM bitwise
    # (the limited cases to the round-off of E + (limit - E))
    assert stored[list(IN_BAND)].min() > 0 and stored[list(UNTOUCHED)].max() == 0.0
    assert stored[[2, 3, 5, 9]].max() < 1e-18


@pytest.mark.parametrize("w", [DEFAULT_W, 0.0, 0.5])
def test_never_below_the_limit_and_never_lowers_the_flux(fx, w):
    limit = (fx["qmin"] - fx["q_bot"]) * fx["dp_bot"] / (constants.g * fx["dt"])
    d = dew_limit_increase(fx["qflx"], fx["q_bot"], fx["dp_bot"], float(fx["dt"]), w)
    # to round-off of the sum E + d (|limit| ~ 1e-4, one ulp ~ 1e-20)
    assert bool(jnp.all(d >= 0.0))
    assert bool(jnp.all(fx["qflx"] + d - limit >= -1e-15 * jnp.abs(limit)))


def test_gradient_through_the_switch_at_the_default(fx):
    i = IN_BAND[0]
    dp, dt = float(fx["dp_bot"][i]), float(fx["dt"])

    def f(e, q):
        return dew_limit_increase(e, q, dp, dt, DEFAULT_W)

    args = (fx["qflx"][i], fx["q_bot"][i])
    # step well inside the band (+-1 % of |limit|), so the check stays on one branch
    eps = 1e-4 * DEFAULT_W * abs(float((fx["qmin"] - fx["q_bot"][i]) * dp / (constants.g * dt)))
    check_grads(f, args, order=1, modes=["fwd", "rev"], eps=eps)
    de = float(jax.grad(f)(*args))
    assert -1.0 < de < 0.0   # partly passed on inside the band, finite and non-zero


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_gradient_finite_where_the_band_is_zero(dtype):
    """q_bot = qmin puts the limit, and the band, at 0: the gradient stays finite."""
    def f(e, q):
        return dew_limit_increase(e, q, 2000.0, 1800.0, DEFAULT_W)
    for e in (0.0, 1e-5, -1e-5):
        g = jax.jit(jax.grad(f, argnums=(0, 1)))(jnp.asarray(e, dtype), jnp.asarray(1.0e-12, dtype))
        assert all(bool(jnp.isfinite(x)) for x in g), (e, g)
    # a tiny NONZERO band (q_bot just above qmin, flux at the limit; codex round 2)
    q = jnp.asarray(1.00001e-12, dtype)
    lim = (1.0e-12 - q) * 2000.0 / (constants.g * 1800.0)
    g = jax.jit(jax.grad(f, argnums=(0, 1)))(lim, q)
    assert all(bool(jnp.isfinite(x)) for x in g), g


def test_width_validated():
    for bad in (-0.1, 1.0, 1):
        with pytest.raises(ValueError, match="cam_dew_limiter_rel_width"):
            dew_limit_increase(jnp.zeros(1), jnp.zeros(1), 1.0, 1.0, bad)


# ---------------------------------------------------------------------------
# The routed flux on the MPAS turbulence lane (RULE 0)
# ---------------------------------------------------------------------------

DT = 300.0


@pytest.fixture(scope="module")
def lane():
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    coord = create_sigma_coordinate(8, sigma_top=0.05)
    state = held_suarez_init_mpas(mesh, coord, T_init=290.0, perturbation_amplitude=0.0)
    n, nlev = state.T.data.shape
    state = state._replace(tracers={"q_v": jnp.full((n, nlev), 1.0e-4)})
    # float64 everywhere: the kernel returns tendencies at the state's precision
    state = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64) if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x, state)
    assert all(jnp.asarray(x).dtype == jnp.float64 for x in jax.tree_util.tree_leaves(state)
               if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating))
    f_land = jnp.asarray(np.array([0.0, 0.5, 1.0])[np.arange(n) % 3])
    return SimpleNamespace(mesh=mesh, coord=coord, state=state, n=n, f_land=f_land)


def _tc(on, w=DEFAULT_W):
    tc = materialize_sub_config(TurbulenceConfig(scheme="louis"))
    s = tc.louis.surface._replace(cam_dew_limiter=on, cam_dew_limiter_rel_width=w)
    return tc._replace(louis=tc.louis._replace(surface=s))


def _forcing(n, evap_land, split=False):
    f = {"T_sfc": jnp.full((n,), 300.0), "shflx_land": jnp.full((n,), 10.0),
         "evap_land": jnp.full((n,), evap_land), "lhflx_land": jnp.full((n,), evap_land * constants.L_v)}
    if split:
        f.update(T_sfc_ocean=jnp.full((n,), 285.0), sea_ice_frac=jnp.full((n,), 0.3),
                 T_sfc_ice=jnp.full((n,), 260.0), T_sfc_water=jnp.full((n,), 290.0))
    return f


def _run(lane, on, forcing, w=DEFAULT_W):
    fn = _make_mpas_turbulence(_tc(on, w), DT, f_land=lane.f_land)
    out = fn(lane.state, lane.mesh, lane.coord, forcing=forcing)
    return out[0] if isinstance(out, tuple) else out


def _dp(lane):
    p_s = np.asarray(lane.state.p_s.data)
    return np.diff(np.asarray(lane.coord.pressure_at_half(jnp.asarray(p_s))), axis=-1)


def _a(x):
    return np.asarray(x.data if hasattr(x, "data") else x).reshape(-1)


@pytest.mark.parametrize("split", [False, True])
def test_routed_water_and_heat_close(lane, split):
    f = _forcing(lane.n, -2.0e-3, split)     # heavy dew on land: the cell limit binds
    off, on = _run(lane, False, f), _run(lane, True, f)
    fl = np.asarray(lane.f_land)
    ev_off, ev_on = _a(off.evap_sfc), _a(on.evap_sfc)
    mixed, all_land, sea = fl == 0.5, fl == 1.0, fl == 0.0
    # binds on the mixed cells; all-land cells (no non-land share) and the
    # evaporating sea cells are untouched, bitwise
    assert np.all(ev_on[mixed] > ev_off[mixed])
    np.testing.assert_array_equal(ev_on[~mixed], ev_off[~mixed])
    # water: the atmosphere receives exactly the surface's exported flux
    dp = _dp(lane)
    dq = np.asarray(on.tracer_tendencies["q_v"]).reshape(lane.n, -1)
    np.testing.assert_allclose((dq * dp).sum(1) / constants.g, ev_on, rtol=1e-10, atol=1e-16)
    # the limit holds: the lowest layer stays at or above qmin after the step
    q_bot = 1.0e-4 + DT * dq[:, -1]
    q_bot_off = 1.0e-4 + DT * np.asarray(off.tracer_tendencies["q_v"]).reshape(lane.n, -1)[:, -1]
    assert q_bot_off[mixed].max() < 0.0 and q_bot[mixed].min() >= 1.0e-12 - 1e-18
    # energy: latent heat moved to sensible, the total unchanged
    sh_off, sh_on, lh_off, lh_on = (_a(x) for x in (off.shflx_sfc, on.shflx_sfc, off.lhflx_sfc, on.lhflx_sfc))
    np.testing.assert_allclose(sh_on + lh_on, sh_off + lh_off, rtol=1e-13, atol=1e-10)
    bs = _tc(True).louis.surface.bulk_scheme
    d_area = (ev_on - ev_off) / np.where(fl < 1, 1 - fl, 1)   # per unit non-land area
    if not split:
        L = np.asarray(charged_latent_heat(bs, jnp.full((lane.n,), 300.0)))
        np.testing.assert_allclose(lh_on - lh_off, (1 - fl) * d_area * L, rtol=1e-12, atol=1e-10)
    else:
        L_i = np.asarray(charged_latent_heat(bs, jnp.full((lane.n,), 260.0)))
        L_w = np.asarray(charged_latent_heat(bs, jnp.full((lane.n,), 290.0)))
        np.testing.assert_allclose(lh_on - lh_off, (1 - fl) * d_area * (0.3 * L_i + 0.7 * L_w), rtol=1e-12, atol=1e-10)
        # the ice tile's own exported fluxes carry its share, per unit ice area
        np.testing.assert_allclose(_a(on.lhflx_ice) - _a(off.lhflx_ice), d_area * L_i, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(_a(on.shflx_ice) - _a(off.shflx_ice), -d_area * L_i, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("law", ["ice_most", "cice"])
def test_ice_tile_is_charged_sublimation(lane, law):
    """``sea_ice_tile_law="ice_most"`` / ``"cice"``: the ice tile's extra latent
    heat is the limiter's water times the law's own heat of sublimation (at the
    skin temperature / constant); total heat closes."""
    from legoesm.thermo import latent_heat_sublimation

    def run(on):
        tc = _tc(on)
        tc = tc._replace(louis=tc.louis._replace(
            surface=tc.louis.surface._replace(sea_ice_tile_law=law)))
        out = _make_mpas_turbulence(tc, DT, f_land=lane.f_land)(
            lane.state, lane.mesh, lane.coord, forcing=_forcing(lane.n, -2.0e-3, True))
        return out[0] if isinstance(out, tuple) else out

    off, on = run(False), run(True)
    fl = np.asarray(lane.f_land)
    d_area = (_a(on.evap_sfc) - _a(off.evap_sfc)) / np.where(fl < 1, 1 - fl, 1)
    assert d_area[fl == 0.5].min() > 0.0
    L_s = constants.L_s if law == "cice" else float(latent_heat_sublimation(jnp.asarray(260.0)))
    np.testing.assert_allclose(_a(on.lhflx_ice) - _a(off.lhflx_ice), d_area * L_s, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(_a(on.shflx_sfc) + _a(on.lhflx_sfc),
                               _a(off.shflx_sfc) + _a(off.lhflx_sfc), rtol=1e-13, atol=1e-10)


def test_land_share_of_the_bulk_sensible_heat_is_not_lowered(lane):
    """Prescribed land with latent heat only ("ts_lh"): the land share takes the
    bulk sensible heat, so the heat the limiter moves on the non-land share must
    not come out of it (that part would be lost: no latent heat matches it)."""
    f = _forcing(lane.n, -2.0e-3)
    del f["shflx_land"]
    off, on = _run(lane, False, f), _run(lane, True, f)
    mixed = np.asarray(lane.f_land) == 0.5
    assert np.all(_a(on.evap_sfc)[mixed] > _a(off.evap_sfc)[mixed])
    np.testing.assert_allclose(_a(on.shflx_sfc) + _a(on.lhflx_sfc),
                               _a(off.shflx_sfc) + _a(off.lhflx_sfc), rtol=1e-13, atol=1e-10)


def test_inactive_limiter_changes_nothing(lane):
    f = _forcing(lane.n, 3.0e-5)       # evaporation everywhere: nothing binds
    off, on = _run(lane, False, f), _run(lane, True, f)
    for k in ("evap_sfc", "lhflx_sfc", "shflx_sfc", "dT_dt"):
        np.testing.assert_array_equal(_a(getattr(on, k)), _a(getattr(off, k)), err_msg=k)
    np.testing.assert_array_equal(np.asarray(on.tracer_tendencies["q_v"]), np.asarray(off.tracer_tendencies["q_v"]))


def test_refused_where_the_water_cannot_be_routed(lane):
    with pytest.raises(ValueError, match="acts on the land-coupled"):
        _run(lane, True, {"T_sfc": jnp.full((lane.n,), 300.0)})
    f = _forcing(lane.n, -2.0e-3)
    z = jnp.zeros((lane.n,))
    f.update(shflx_hb=z, lhflx_hb=z, evap_hb=z, f_ow=1.0 - lane.f_land, taux_hb=z, tauy_hb=z)
    with pytest.raises(ValueError, match="routes its water"):
        _run(lane, True, f)


@pytest.mark.parametrize("model_type", ["hydrostatic", "nonhydrostatic", "spectral_pe"])
def test_refused_on_the_lanes_that_would_not_apply_it(model_type):
    from legoesm.atmosphere.physics.turbulence.integration import make_turbulence_physics
    with pytest.raises(NotImplementedError, match="cam_dew_limiter"):
        make_turbulence_physics(_tc(True), model_type, DT)


def test_driver_switch_reaches_the_surface_layer():
    from legoesm.driver.physics_pipeline import apply_surface_flux_config
    tc = apply_surface_flux_config(TurbulenceConfig(scheme="clubb"),
                                   SimpleNamespace(cam_dew_limiter=True, cam_dew_limiter_rel_width=0.0))
    assert tc.clubb.surface.cam_dew_limiter is True and tc.clubb.surface.cam_dew_limiter_rel_width == 0.0
    with pytest.raises(ValueError, match="cam_dew_limiter needs"):
        apply_surface_flux_config(TurbulenceConfig(scheme="none"),
                                  SimpleNamespace(cam_dew_limiter=True))


if __name__ == "__main__":
    import sys
    if "--write-gap" in sys.argv:
        np.savez(GAP, qflx=measure_default_gap({k: jnp.asarray(v) for k, v in np.load(REF).items()}))
