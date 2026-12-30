"""Heat that rain takes on its way down: from the layers, not from the lowest one alone (#3414)."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import falling_rain_heating  # noqa: E402
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig  # noqa: E402

T0, WIDTH = constants.T_freeze, SurfaceLayerConfig().rain_zero_width_K
# Celsius, top first; the lowest layer last.
PROFILES = {
    "warm": [-60.0, -30.0, -8.0, 3.0, 12.0, 19.0, 21.9],
    "inversion": [-60.0, -30.0, -8.0, 0.4, 12.0, 9.0, 4.0],
    "freezing rain": [-60.0, -30.0, -8.0, 2.0, 5.0, 0.3, -3.0],
    "two crossings of 0 C": [-60.0, -30.0, 0.7, -4.0, 6.0, 11.0, 14.0],
    "all frozen": [-60.0, -40.0, -30.0, -20.0, -15.0, -10.0, -5.0],
}
DP = jnp.array([20000.0, 20000.0, 20000.0, 20000.0, 12000.0, 5000.0, 1500.0])
RAIN = 7.8 / 1800.0          # kg/m2/s, the heaviest half hour of 1000 production cells in January
C = constants.c_sw * RAIN


def _column(name, width):
    T = jnp.array(PROFILES[name]) + T0
    below, dT = falling_rain_heating(T[None], DP[None], jnp.array([C]), width)
    return np.asarray(T), float(below[0]), np.asarray(dT[0]), np.asarray(
        dT[0] * constants.c_pd * DP / constants.g)


@pytest.mark.parametrize("receiver", ["sea", "land"])
@pytest.mark.parametrize("width", [0.0, WIDTH], ids=["hard", "default"])
@pytest.mark.parametrize("name", PROFILES)
def test_the_layers_and_the_surface_add_up_to_what_the_receiver_booked(name, width, receiver):
    """The surface flux holds what the receiver books: the sea ``-C (T_low - 0 degC)``, the
    land the same but nothing below 0 degC.  With ``below`` added to it the column loses
    exactly that, whatever the profile."""
    T, below, dT, heat = _column(name, width)
    x = T[-1] - T0
    booked = -C * (x if receiver == "sea" else max(x, 0.0))
    if name in ("freezing rain", "all frozen"):
        assert (booked == 0.0) if receiver == "land" else (booked > 0.0)
    np.testing.assert_allclose((booked + below) + heat.sum(), booked, rtol=0, atol=1e-10)
    assert dT[-1] == 0.0
    warm = np.maximum(T - T0, 0.0)
    if width == 0.0:
        np.testing.assert_allclose(heat[:-1], -C * np.diff(warm[:-1], prepend=0.0), atol=1e-10)
    if name == "inversion":
        assert heat[-2] > 0.0                               # the rain gives heat back
    if name == "all frozen":
        assert below == 0.0 and not dT.any()


# K: largest change of one layer's share at the default width against the hard form, per
# unit of the rain's heat capacity flux (KNOWN DIFFERENCE; 1 K is 18 W/m2 in this rain).
GAP = {"warm": 0.0, "inversion": 0.144, "freezing rain": 0.147, "two crossings of 0 C": 0.063,
       "all frozen": 0.0}


@pytest.mark.parametrize("name", PROFILES)
def test_the_rounded_onset_differs_from_the_hard_one_by_the_recorded_gap(name):
    hard, smooth = _column(name, 0.0), _column(name, WIDTH)
    np.testing.assert_allclose(np.abs(smooth[3] - hard[3]).max(), GAP[name] * C, rtol=1e-6, atol=1e-12)
    assert np.abs(smooth[3] - hard[3]).max() <= 2 * 4 / 27 * WIDTH * C
    near = jnp.array([[-5.0, WIDTH / 3, 10.0]]) + T0        # where the gap is largest
    a, b = (falling_rain_heating(near, DP[None, :3], jnp.array([C]), w)[0][0] for w in (0.0, WIDTH))
    np.testing.assert_allclose(float(a - b), 4 / 27 * WIDTH * C, rtol=1e-12)


def test_gradient_through_the_onset():
    dp = DP[None, :3]

    def f(T, c):
        below, dT = falling_rain_heating(T, dp, c, WIDTH)
        return below.sum() + (dT * jnp.array([1e4, 2e4, 3e4])).sum()
    at = (jnp.array([[-0.2, 0.4, 9.0]]) + T0, jnp.array([C]))
    check_grads(f, at, order=1, modes=["fwd", "rev"], rtol=1e-6)
    g = jax.grad(f)(*at)
    assert np.isfinite(np.asarray(g)).all() and abs(float(g[0, 1])) > 1e-3
    zero = jax.grad(f, argnums=(0, 1))(jnp.full((1, 3), T0), jnp.zeros(1))
    assert all(np.isfinite(np.asarray(x)).all() for x in zero)


def test_the_heaviest_rain_cools_no_layer_by_half_a_kelvin_in_one_step():
    """7.8 kg/m2 in 1800 s over production's levels and a tropical lapse rate; the whole heat
    in the lowest layer, unmixed, would be more than 3 K."""
    from legoesm.grids.vertical import make_cam6_l32_levels
    half = np.asarray(make_cam6_l32_levels().pressure_at_half(jnp.array(1.0e5)))
    p, dp = 0.5 * (half[1:] + half[:-1]), np.diff(half)
    T = np.maximum((T0 + 21.9) * (p / p[-1]) ** (constants.R_d * 6.5e-3 / constants.g), 200.0)
    below, dT = falling_rain_heating(jnp.asarray(T)[None], jnp.asarray(dp)[None], jnp.array([C]), WIDTH)
    low = (float(below[0]) - C * (T[-1] - T0)) * constants.g / (constants.c_pd * dp[-1])
    change = 1800.0 * np.append(np.asarray(dT[0])[:-1], low)
    alone = 1800.0 * C * (T[-1] - T0) * constants.g / (constants.c_pd * dp[-1])
    print("\nlayers from the ground [K]", -change[::-1][:14].round(3), "| all in the lowest", round(alone, 2))
    assert 0.02 < -change.min() < 0.5 < 3.0 < alone
    assert not change[T < T0].any()


@pytest.mark.parametrize("scheme", ["louis", "clubb"])
def test_the_turbulence_takes_the_rains_heat_from_the_layers_once(scheme, monkeypatch):
    """The column's whole heating and the reported fluxes do not see the new path, the lowest
    layer does; without the part taken out of the surface flux it would count twice."""
    from legoesm.atmosphere.physics.turbulence import config as tcfg
    from tests.unit.test_column_lane_handback import _mpas_case, _turb
    from tests.unit.test_coupled_water_heat import _column_heat
    real = tcfg.TurbulenceConfig
    monkeypatch.setattr(tcfg, "TurbulenceConfig", lambda **kw: real(**{**kw, "scheme": scheme}))
    mesh, sigma, state, n = _mpas_case()
    state = state._replace(T=state.T.replace(data=jnp.broadcast_to(
        T0 + jnp.linspace(-60.0, 25.0, state.T.data.shape[1]), state.T.data.shape)))
    case, z, x = (mesh, sigma, state, n), jnp.zeros(n), state.T.data[:, -1] - T0
    f = dict(T_sfc=z + 300.0, T_sfc_ocean=z + 300.0, shflx_land=z, lhflx_land=z, evap_land=z,
             water_heat_hb=-C * x)
    a, b = _turb(np.zeros(n), f, case), _turb(np.zeros(n), dict(f, rain_heat_capacity=z + C), case)
    p_s = state.p_s.data
    np.testing.assert_allclose(_column_heat(b, sigma, p_s), _column_heat(a, sigma, p_s), atol=1e-8)
    for name in ("shflx_sfc", "lhflx_sfc", "evap_sfc", "water_heat_sfc"):
        np.testing.assert_allclose(np.asarray(getattr(b, name).data), np.asarray(getattr(a, name).data),
                                   rtol=1e-10, atol=1e-10, err_msg=name)
    assert (np.asarray(b.dT_dt.data[:, -1] - a.dT_dt.data[:, -1]) > 0.0).all()     # spared
    assert (np.asarray(b.dT_dt.data[:, :-1] - a.dT_dt.data[:, :-1]).min(1) < 0.0).all()


def test_only_rain_of_this_step_fell_through_the_air():
    """The land tells the air the rain that entered soil and snow; water that drips off the
    leaves enters them too, and the air pays its heat, but it did not fall through the layers."""
    from legoesm.land.canopy.interception import InterceptionConfig
    from tests.unit import test_rain_heat_from_air_to_river as land_case
    cfg = land_case._CFG._replace(interception=InterceptionConfig())
    # warm and wet, dry, under snow; two millimetres on leaves that hold none
    s = land_case._ground(cfg, np.array([0, 1, 4]), 0.0)._replace(W_canopy=jnp.full(3, 2.0))
    T, q = jnp.array([22.0, 22.0, 4.0]) + T0, jnp.array([0.008, 0.008, 0.004])
    c_w = cfg.thermal.C_water_vol / constants.rho_water
    heat = {}
    for rain in (0.0, 2.0e-3):
        new, r, _, d = land_case._land(s, T, q, rain, cfg, None)
        assert not np.asarray(d.held).any() and float(new.W_canopy.max()) < 0.5       # it dripped
        assert np.asarray(new.theta_soil[:2, 0] > s.theta_soil[:2, 0]).all()
        heat[rain] = np.asarray(d.rain_heat_capacity)
    assert (heat[0.0] == 0.0).all()
    # rain and drip share every way they take, so no more than the rain, on snow as well
    print(heat[2.0e-3] / (c_w * 2.0e-3))
    assert (heat[2.0e-3] > 0.2 * c_w * 2.0e-3).all() and (heat[2.0e-3] <= 1.001 * c_w * 2.0e-3).all()
