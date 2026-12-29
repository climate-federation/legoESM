"""Retry seeds for canopy columns the cold start cannot solve.

On humid, light-wind nights the cold start (leaf and canopy air at the air
temperature) sits on the unstable side of the neutral-to-stable switch, where
the canopy residual has a local minimum that is not a root; the root lies past
the ridge, 1.5-2.2 K colder.  The retry pass therefore restarts slightly colder.
At dusk over a dense canopy wet from rain that is not enough: a second retry
starts well below the root.

Run under ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import legoesm.land.surface_scheme.two_leaf_canopy as tlc
from legoesm import constants
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.canopy.solver import CanopyForcingBundle, solve_canopy_closure_diag
from legoesm.land.canopy.stability import sat_specific_humidity
from tests.land.unit.test_canopy_warm_start import _canopy_call

jax.config.update("jax_enable_x64", True)

# Recorded from a production AMIP run (res6, 16 ranks): a dense canopy at night,
# air relative humidity 0.92, wind 1.0 m/s.
_NIGHT = dict(
    LAI=4.242029016153242, SZA=90.0, La=397.4852600097656, epsf=0.97, epss=0.96,
    fSun=0.00022359994708651707, APAR_Sun=0.0, APAR_Sh=0.0,
    Vcmax25_Sun=1.1536169692759934, Vcmax25_Sh=218.26662474520515,
    Vcmax25_C4Sun=0.0, Vcmax25_C4Sh=0.0, ASW_Sun=0.0, ASW_Sh=0.0, ASW_Soil=0.0,
    Ts_bc=296.69907605131897, Ca=415.0, Ps=97133.3618974805, Ta=297.2745210754717,
    lam=constants.L_v, Cp=constants.c_pd, rhoa=1.14072077397212,
    Tv_atm=300.51845674817014, q_atm=0.017954620436591545, m=8.45303901428033,
    b0=0.00939226557142259, alf=0.3, TgC=25.0, fC4=0.0,
    fStress_soil=0.9929684328870212, ur=1.0013755109486073, CI=0.75,
    z0m=1.8700695611198663, displa=16.705954746004142, z0=64.88022823463504,
    cv=0.0135, d_leaf=0.025, r_soil_surface=426.1079555640294, fwet=0.0)
# Recorded from the land runs for the Global Carbon Budget (2 degrees): five in the
# afternoon over a rainforest of New Guinea, 0.4 mm of rain on the leaves, less than 1 %
# of them sunlit.  All six passes failed.
_DUSK = dict(
    LAI=5.160825506850897, SZA=80.77155147468402, La=392.33995622782646, epsf=0.97,
    epss=0.96, fSun=0.0074629654900844125, APAR_Sun=46.33671521582252,
    APAR_Sh=110.81453639762542, Vcmax25_Sun=14.820446283496427,
    Vcmax25_Sh=122.01279312131332, Vcmax25_C4Sun=7.39286724373877,
    Vcmax25_C4Sh=60.86351006771624, ASW_Sun=15.815533895301074,
    ASW_Sh=41.809004406353864, ASW_Soil=14.48484096327372, Ts_bc=301.06567655670153,
    Ca=385.02, Ps=91731.54472178355, Ta=299.46576606393546, lam=2432728.71150221,
    Cp=constants.c_pd, rhoa=1.0568748333540288, Tv_atm=302.36923367330945,
    q_atm=0.015952600381173444, m=8.958803385048864, b0=0.010247179689706822, alf=0.3,
    TgC=24.433734359090273, fC4=0.008239322990227343, fStress_soil=0.9999329666715012,
    ur=1.7901366408466717, CI=0.75, z0m=2.3971501191158113, displa=21.41454106410125,
    z0=47.38604225525936, cv=0.0135, d_leaf=0.025, r_soil_surface=43.99196709455089,
    fwet=0.05, lam_soil=2432728.71150221, fwet_per_supply=429.5045179013873,
    ground_bare_weight=0.0027935773947717125, z0mg=0.01)
# The solution of the hour before, and the start 1 K below the air, as recorded.
_DUSK_SEEDS = (
    [299.39802834844613, 299.1810293451121, 310.0412228036538, 309.5714365923357,
     299.3770419399603, 0.020298531836772018],
    [298.46576606393546, 298.46576606393546, 268.5623087586908, 268.5623087586908,
     298.46576606393546, 0.021031886329843708])
_TA = _NIGHT["Ta"]
_COLD = [_TA, _TA, 290.5, 290.5, _TA, 0.01836278186548695]


def _solve(dT):
    x0 = jnp.asarray(_COLD).at[jnp.array([0, 1, 4])].add(-dT)
    b = CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in _NIGHT.items()})
    return solve_canopy_closure_diag(x0, b, CanopyConfig())


def test_cold_start_is_trapped_and_the_cooled_start_converges():
    assert not bool(_solve(0.0)[2])
    x, n_it, conv = _solve(tlc._RETRY_COOLING_K[0])[:3]
    assert bool(conv)
    assert float(x[4]) < _TA            # the root is the stable, colder branch


def test_retry_pass_uses_the_cooled_start(monkeypatch):
    """Stand-in solver that never converges from the cold start itself (canopy
    air seeded exactly at the air temperature): the canopy call converges with
    the cooled retry and not without it."""
    real = tlc.solve_canopy_closure_diag

    def picky(x0, bun, cc):
        x, n_it, conv, *rest = real(x0, bun, cc)
        return (x, n_it, conv & (x0[4] != bun.Ta), *rest)

    monkeypatch.setattr(tlc, "solve_canopy_closure_diag", picky)
    assert bool(np.all(np.asarray(_canopy_call(ncol=4).converged)))
    monkeypatch.setattr(tlc, "_RETRY_COOLING_K", (0.0, 0.0))
    assert not bool(np.any(np.asarray(_canopy_call(ncol=4).converged)))


def test_dusk_over_a_wet_forest_needs_the_colder_start():
    b = CanopyForcingBundle(**{k: jnp.asarray(v) for k, v in _DUSK.items()})
    solve = lambda x0: solve_canopy_closure_diag(jnp.asarray(x0), b, CanopyConfig(max_iters=50))
    assert not any(bool(solve(x0)[2]) for x0 in _DUSK_SEEDS)
    T, Ci = b.Ta - tlc._RETRY_COOLING_K[1], 0.7 * b.Ca
    q = tlc._RETRY_RH_CAP * sat_specific_humidity(T, b.Ps)
    x, n_it, conv = solve([T, T, Ci, Ci, T, q])[:3]
    assert bool(conv) and int(n_it) <= 5
    assert -3.0 < float(x[4] - b.Ta) < -1.0             # the stable branch


def test_the_colder_start_follows_the_first_retry(monkeypatch):
    """Stand-in solver that returns its start, and accepts it only if it is more than 5 K
    colder than the air: the canopy call converges with the second retry and not without."""
    real = tlc.solve_canopy_closure_diag

    def picky(x0, bun, cc):
        _, n_it, _, *rest = real(x0, bun, cc)
        return (x0, n_it, bun.Ta - x0[4] > 5.0, *rest)

    monkeypatch.setattr(tlc, "solve_canopy_closure_diag", picky)
    assert bool(np.all(np.asarray(_canopy_call(ncol=4).converged)))
    monkeypatch.setattr(tlc, "_RETRY_COOLING_K", tlc._RETRY_COOLING_K[:1] * 2)
    assert not bool(np.any(np.asarray(_canopy_call(ncol=4).converged)))
