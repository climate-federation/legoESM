"""Prognostic CLUBB against the original CESM 2.1 next to the ground (``CLUBBConfig.levels``).

The CLUBB release inside CESM 2.1 and 2.2 (CLUBB_CESM r8099) keeps a level under the ground that clubb_release, the
library the core is tested against, has dropped.  Two rules differ with it:

* stable air: where the turbulence length is short (< 60 m), the pressure damping of the heat and water fluxes grows,
  but not below 100 m.  r8099 reads length and height in the layer UNDER an interface.  The interface above a lowest
  layer of 130 m lies above 100 m, the middle of that layer does not: only the newer rule damps the flux there.
* fog: the closure at the ground takes the lowest layer's pressure in r8099, the surface pressure in clubb_release.  At
  the surface pressure that air is warmer and less often saturated.  That lowers the lowest layer's mean cloud water and
  cloud fraction; divided by the smaller filled depth the fog's water comes out too low or too high.

Fixture ``oracle_fixtures/clubb_cesm21_ground_call.npz``: sixteen land states of an unchanged CESM 2.1 run (January 1980;
0-7 stable air, 8-15 fog) in front of the first CLUBB call of a physics step and what the original made of them
(scripts/validate/oracle/clubb_cesm_levels/make_fixture.py).
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.turbulence import clubb as C  # noqa: N812
from tests.atmosphere.test_clubb_rcm_supersat_cesm21 import DT, call

FX = np.load(Path(__file__).parent / "oracle_fixtures" / "clubb_cesm21_ground_call.npz")
STABLE, FOG = slice(0, 8), slice(8, 16)
WPRTP, WPTHLP = 8, 9                                                            # slots of the packed moments


@pytest.fixture(scope="module")
def calls():
    return {k: call(FX, levels=k, rcm_supersat="cam21") for k in C.LEVEL_FORMS}


def test_the_flux_above_the_lowest_layer_is_the_originals_in_stable_air(calls):
    for name, slot in (("wpthlp", WPTHLP), ("wprtp", WPRTP)):
        want = FX[name + "_after"][STABLE, 1]
        ours, before = (np.asarray(calls[k][1])[STABLE, slot, 1] for k in ("cesm", "release"))
        print(name, "over the original: cesm", ours / want, "release", before / want)
        np.testing.assert_allclose(ours, want, rtol=0.09, err_msg=name)
        assert np.sum(np.abs(ours / want - 1.0) < 0.01) >= 6
        if slot == WPTHLP:                          # two of the eight are not damped by either rule
            assert np.sum(before / want < 0.65) == 6
    # so the layer above the flux cools as in the original [K in the call]
    want = (FX["T_after"] - FX["T"])[STABLE, -2]
    off = {k: np.abs(DT * np.asarray(calls[k][0].dT_dt)[STABLE, -2] - want) for k in calls}
    print("second layer, temperature off by [K]", off)
    assert off["cesm"].sum() < 0.3 * off["release"].sum()


def test_fog_holds_the_originals_water(calls):
    fog = lambda k: (FX["q_c"] + DT * np.asarray(calls[k][0].dq_c_dt))[FOG, -1]     # noqa: E731
    want = FX["q_c_after"][FOG, -1]
    print("fog water over the original: cesm", fog("cesm") / want, "release", fog("release") / want)
    np.testing.assert_allclose(fog("cesm"), want, rtol=0.035)
    assert np.sum(np.abs(fog("cesm") / want - 1.0) < 0.005) >= 6
    assert np.max(fog("release") / want) > 1.3 and np.min(fog("release") / want) < 0.91


def test_friction_heat_is_spread_as_the_original_does():
    """The heat of the wind energy lost near the ground goes to the whole mixed column in CAM
    (clubb_intr.F90 se_dis): static plus latent heat of the four lowest layers of the eight
    stable cases [W/m2]."""
    m = np.diff(FX["p_half"], axis=1) / constants.g / DT
    heat = lambda dT, dq: (m * (constants.c_pd * dT + constants.L_v * dq))[STABLE, -4:]     # noqa: E731
    want = heat(FX["T_after"] - FX["T"], FX["q_v_after"] - FX["q_v"])
    off = {}
    for form in C.FRICTION_HEATING_FORMS:
        out, _ = call(FX, levels="cesm", rcm_supersat="cam21", friction_heating=form)
        off[form] = np.sqrt(np.mean((heat(DT * np.asarray(out.dT_dt), DT * np.asarray(out.dq_v_dt)) - want) ** 2))
    print("heat of the four lowest layers off by [W/m2]", off)
    assert off["column"] < 0.5 * off["local"]


def _coefficients(levels):
    """Random columns: ours, and what the reference's lines need."""
    rng = np.random.default_rng(3)
    n, nzt = 24, 14
    dz = np.concatenate([rng.uniform(90.0, 260.0, (n, 1)), rng.uniform(100.0, 400.0, (n, nzt - 1))], 1)
    zm = np.concatenate([np.zeros((n, 1)), np.cumsum(dz, 1)], 1)
    zt = 0.5 * (zm[:, 1:] + zm[:, :-1])
    gr = C.make_clubb_grid(jnp.asarray(zm), jnp.asarray(zt))
    Lscale, Skw = rng.uniform(5.0, 150.0, (n, nzt)), rng.normal(size=(n, nzt + 1))
    cfg = C.CLUBBConfig(levels=levels)
    at_interface = jnp.maximum(C.zt2zm(jnp.asarray(Lscale), gr), 0.0)
    ours = [np.asarray(x) for x in C.compute_C6_C7_Skw_fnc(jnp.asarray(Skw), at_interface, cfg, gr, jnp.asarray(Lscale))]
    return ours, (cfg.params, zt, Lscale, Skw, at_interface, gr)


def test_the_damping_is_the_references_lines():
    ours, (p, zt, Lscale, Skw, _, _) = _coefficients("cesm")
    n, nzm = Skw.shape
    gr_zt = np.concatenate([-zt[:, :1], zt], 1)                                 # gr%zt(1) lies under the ground
    L = np.concatenate([Lscale[:, :1], Lscale], 1)
    damped = 0
    for got, c, cb, cc, high in ((ours[0], p.C6rt, p.C6rtb, p.C6rtc, p.C6rt_Lscale0),
                                 (ours[1], p.C6thl, p.C6thlb, p.C6thlc, p.C6thl_Lscale0),
                                 (ours[2], p.C7, p.C7b, p.C7c, p.C7_Lscale0)):
        for i in range(n):
            for k in range(nzm):                                                # advance_xm_wpxp_module.F90:296-335, 3299
                want = cb + (c - cb) * np.exp(-0.5 * (Skw[i, k] / cc) ** 2)
                if L[i, k] < p.wpxp_L_thresh and gr_zt[i, k] > 100.0:
                    want, damped = high + (c - high) / p.wpxp_L_thresh * L[i, k], damped + 1
                np.testing.assert_allclose(got[i, k], want, rtol=1e-12)
    assert 0 < damped < 3 * n * nzm
    newer, _ = _coefficients("release")
    low = zt[:, 0] <= 100.0                                                     # the lowest interface: never damped
    assert low.any() and np.all(ours[1][low, 1] <= max(p.C6thl, p.C6thlb))
    assert np.any(newer[1][low, 1] > max(p.C6thl, p.C6thlb))


def test_gradient_reaches_length_and_skewness():
    _, (_, _, Lscale, Skw, at_interface, gr) = _coefficients("cesm")
    cfg = C.CLUBBConfig(levels="cesm")

    def f(L, S):                                    # length in 10 m
        return sum(jnp.sum(x) for x in C.compute_C6_C7_Skw_fnc(S, at_interface, cfg, gr, 10.0 * L))
    L = jnp.asarray(np.where(np.abs(Lscale - 60.0) < 2.0, 50.0, Lscale)) / 10.0     # away from the 60 m switch
    check_grads(f, (L, jnp.asarray(Skw)), order=1, modes=["rev"], rtol=1e-6)
    assert float(jnp.abs(jax.grad(f)(L, jnp.asarray(Skw))).max()) > 0.0


@pytest.mark.parametrize("levels", C.LEVEL_FORMS)
def test_each_interface_hears_only_the_layer_under_it(levels):
    """d C6thl(interface k) / d Lscale(layer j): in "cesm" only j = k - 1, with the damping's own
    slope; in "release" the layer above counts as well."""
    _, (p, zt, Lscale, Skw, _, gr) = _coefficients(levels)
    cfg = C.CLUBBConfig(levels=levels)

    def c6(L):
        L = jnp.asarray(Lscale).at[0].set(L)
        return C.compute_C6_C7_Skw_fnc(jnp.asarray(Skw), jnp.maximum(C.zt2zm(L, gr), 0.0), cfg, gr, L)[1][0]
    J = np.asarray(jax.jacobian(c6)(jnp.asarray(Lscale[0])))                    # (interface, layer)
    k, j = np.nonzero(J)
    assert k.size >= 2
    if levels == "cesm":
        assert np.array_equal(j, k - 1) and np.all(zt[0, j] > 100.0) and np.all(Lscale[0, j] < p.wpxp_L_thresh)
        np.testing.assert_allclose(J[k, j], (p.C6thl - p.C6thl_Lscale0) / p.wpxp_L_thresh, rtol=1e-12)
    else:
        assert np.any(j == k)


def test_unknown_or_unread_choices_are_refused():
    with pytest.raises(ValueError, match="levels must be one of"):
        C.level_form(C.CLUBBConfig(levels="ground"))
    with pytest.raises(ValueError, match="levels.*prognostic"):
        C.refuse_prognostic_only_choices(C.CLUBBConfig(levels="cesm"), "diagnostic CLUBB")
    with pytest.raises(ValueError, match="friction_heating must be one of"):
        C.friction_heating_form(C.CLUBBConfig(friction_heating="floor"))
    with pytest.raises(ValueError, match="friction_heating.*prognostic"):
        C.refuse_prognostic_only_choices(C.CLUBBConfig(friction_heating="column"), "diagnostic CLUBB")
