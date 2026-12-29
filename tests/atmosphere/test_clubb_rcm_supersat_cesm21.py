"""Prognostic CLUBB against the original CESM 2.1: cloud water after one call (``rcm_supersat``).

CESM 2.1's CLUBB (CLUBB_CESM r8099, advance_clubb_core_module.F90:1578-1592) turns the vapour that its PDF closure
leaves above liquid saturation into cloud water.  Fixture ``oracle_fixtures/clubb_cesm21_call.npz``: eight ocean columns
of an unchanged CESM 2.1 run (1 January 1979) in front of the first CLUBB call of a physics step -- state, CLUBB's own
moments, surface fluxes, vertical motion -- and the original's state after the call.  Two columns each from the Southern
Ocean, the northern oceans, the subtropics and the tropics (scripts/validate/oracle/clubb_rcm_supersat/make_fixture.py).

Our closure is a later CLUBB release, so the comparison is not to round-off: the mismatch of every column is recorded.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho  # noqa: E402
from legoesm.atmosphere.physics.turbulence import clubb as C  # noqa: E402, N812
from legoesm.atmosphere.physics.turbulence.surface_layer import SurfaceLayerConfig  # noqa: E402
from legoesm.thermo import saturation_mixing_ratio  # noqa: E402

FX = np.load(Path(__file__).parent / "oracle_fixtures" / "clubb_cesm21_call.npz")
DT = 600.0


def call(fx, **choice):
    """One call of our scheme on the recorded state, moments and fluxes ``fx``: ``(output, moments)``."""
    x = {k: jnp.asarray(fx[k]) for k in fx.files}
    p_full = 0.5 * (x["p_half"][:, 1:] + x["p_half"][:, :-1])
    z_full, z_half = compute_heights_from_sigma(x["T"], x["p_half"], q_v=x["q_v"])
    rho = compute_rho(x["T"], p_full, q_v=x["q_v"])
    ustar = jnp.sqrt(jnp.hypot(x["tau_x"], x["tau_y"]) / rho[:, -1])
    cfg = C.CLUBBConfig(prognostic=True, clubb_dt=300.0, saturation_formula="gfdl", mixing_length_thvm="clubb",
                        lscale_exit_rel_width=0.0,   # CLUBB's one parcel, as in the original
                        host_thetal_form="cam21", surface=SurfaceLayerConfig(prescribed_evap_kg_m2_s=x["evap"]), **choice)
    return C.clubb_turbulence_prognostic(
        x["u"], x["v"], x["T"], x["q_v"], x["moments"], p_full, x["p_half"], z_full, z_half, x["T_sfc"],
        saturation_mixing_ratio(x["T_sfc"], x["p_half"][:, -1]), rho, DT, cfg, q_c=x["q_c"], lat=x["lat"], omega=x["omega"],
        omega_cam_layer_density=True, surface_flux=(x["tau_x"], x["tau_y"], x["shf"], x["lhf"], ustar))


def _gain(**choice):
    """Column cloud water gained in the call [g/m2]; cloud water [kg/kg] and temperature [K] of the layers after it."""
    out, _ = call(FX, **choice)
    dq_c = DT * np.asarray(out.dq_c_dt)
    dp = np.diff(FX["p_half"], axis=1)
    return 1e3 * (dq_c * dp).sum(1) / constants.g, FX["q_c"] + dq_c, FX["T"] + DT * np.asarray(out.dT_dt)


ORIGINAL = 1e3 * ((FX["q_c_after"] - FX["q_c"]) * np.diff(FX["p_half"], axis=1)).sum(1) / constants.g

# Measured column gain [g/m2] per case (fp64): the reference's hard test, and the smooth default.
_HARD = np.array([2.736433679, 36.642889516, 81.143714811, 388.304196794, 5.688770842, 8.484648474, 4.406057298,
                  18.276548719])
_SMOOTH = np.array([2.736433679, 36.642889516, 80.958971690, 388.304196794, 5.688770842, 8.484648474, 4.406057298,
                    18.276548719])


def test_hard_test_reproduces_the_original_call():
    gain, after, T = _gain(rcm_supersat="cam21", rcm_supersat_rel_width=0.0)
    np.testing.assert_allclose(gain, _HARD, rtol=1e-6)
    assert np.abs(gain - ORIGINAL).sum() < 0.006 * ORIGINAL.sum()             # g/m2 over the eight columns
    assert np.abs(after - FX["q_c_after"]).max() < 1.1e-5                     # kg/kg, any layer
    without, _, T_without = _gain()                                           # the step is what closes the gap
    assert (ORIGINAL - without > 9.9).sum() == 5, ORIGINAL - without
    # temperature, below the layers CLUBB leaves alone: the outbound map and the energy fixer are the original's
    err, err_without = (np.sqrt(np.mean((x - FX["T_after"])[:, 16:] ** 2, axis=1)) for x in (T, T_without))
    print("rms temperature error [K]", err, "without the step", err_without)
    assert err.max() < 0.02 and err_without.max() > 0.1, (err, err_without)


def test_smooth_default_gap_per_case():
    gain, _, _ = _gain(rcm_supersat="cam21")
    np.testing.assert_allclose(gain, _SMOOTH, rtol=1e-6)


def _state(rh, T=278.0, p=9.0e4, rcm=2.0e-4):
    """Layers whose vapour is ``rh`` times saturation at the closure's temperature ``T``."""
    exner = (p / constants.p_ref) ** constants.kappa
    rsat = C.sat_mixrat_liq_gfdl(jnp.asarray(p), jnp.asarray(T), 10.0)
    return jnp.full_like(rh, rcm), rh * rsat + rcm, jnp.full_like(rh, (T - constants.L_v / constants.c_pd * rcm) / exner), exner, p


def _step(rcm, rtm, thlm, exner, p, **kw):
    return C.leftover_supersat_to_liquid(rcm, rtm, thlm, exner, p, C.CLUBBConfig(saturation_formula="gfdl", **kw))


def test_step_is_the_reference_lines_and_the_ramp_stays_inside_them():
    rh = jnp.asarray([0.2, 0.999, 1.0, 1.0 + 2.0e-4, 1.0 + 9.0e-4, 1.0 + 1.1e-3, 1.02, 1.3])
    rcm, rtm, thlm, exner, p = _state(rh)
    # advance_clubb_core_module.F90:1583-1590, rsat = ep esat/(p - esat) at thlm2T_in_K(thlm, exner, rcm)
    T = np.asarray(thlm) * exner + constants.L_v * np.asarray(rcm) / constants.c_pd
    esat = np.asarray(C.saturation_vapor_pressure_goff_gratch(jnp.asarray(T)))
    rsat = constants.epsilon * esat / (p - esat)
    want = np.where((np.asarray(rtm) - np.asarray(rcm)) / rsat > 1.0,
                    np.asarray(rcm) + ((np.asarray(rtm) - np.asarray(rcm)) - rsat), np.asarray(rcm))
    hard = np.asarray(_step(rcm, rtm, thlm, exner, p, rcm_supersat_rel_width=0.0))
    np.testing.assert_allclose(hard, want, rtol=1e-11)
    smooth = np.asarray(_step(rcm, rtm, thlm, exner, p))
    np.testing.assert_allclose(smooth[[0, 1, 5, 6, 7]], hard[[0, 1, 5, 6, 7]], rtol=1e-11)
    gap = (hard - smooth)[[3, 4]]
    assert (gap > 0).all() and gap.max() < 0.15e-3 * rsat.max(), gap


def test_gradient_through_the_saturation_test():
    from jax.test_util import check_grads
    rcm, rtm, thlm, exner, p = _state(jnp.asarray([0.9, 1.0 + 3.0e-4, 1.0 + 7.0e-4, 1.01]))

    def f(a, b):       # vapour and theta_l in units of the ramp: 1e-6 kg/kg, 1e-3 K
        return 1.0e6 * _step(rcm, rtm + 1.0e-6 * a, thlm + 1.0e-3 * b, exner, p)

    zero = jnp.zeros_like(rcm)
    check_grads(f, (zero, zero), order=1, modes=("fwd", "rev"), eps=1e-3, rtol=1e-5)
    d_vapour = jax.grad(lambda a: f(a, zero).sum())(zero)
    assert np.isfinite(np.asarray(d_vapour)).all()
    assert d_vapour[0] == 0.0 and (np.asarray(d_vapour[1:]) > 0.3).all(), d_vapour


@pytest.mark.parametrize("form", ["cam21", "cam22"])
def test_budgets_close_and_off_changes_nothing(form):
    from tests.unit import test_clubb_column_budget as budget_t
    kw = budget_t._column()
    m = np.asarray(kw["p_half"][:, 1:] - kw["p_half"][:, :-1]) / constants.g
    cfg = C.CLUBBConfig(prognostic=True, clubb_dt=budget_t.CLUBB_DT, trop_cloud_top_press=15000.0, host_thetal_form=form)
    ref, off, on = (budget_t._run(kw, cfg=c) for c in (cfg, cfg._replace(rcm_supersat="off"), cfg._replace(rcm_supersat="cam21")))
    np.testing.assert_array_equal(np.asarray(ref.dq_c_dt), np.asarray(off.dq_c_dt))
    assert float(jnp.abs(on.dq_c_dt - ref.dq_c_dt).max()) * budget_t.DT > 1.0e-6           # the step acts here
    np.testing.assert_allclose((m * np.asarray(on.dq_v_dt + on.dq_c_dt)).sum(1), np.asarray(on.evap_sfc), rtol=1e-9)
    assert np.abs(budget_t._energy_residual(kw, on)).max() < 1e-7                          # W/m2


def test_unknown_names_and_widths_are_refused():
    for bad in ("cam2.1", "", None, True):
        with pytest.raises(ValueError, match="rcm_supersat must be one of"):
            _gain(rcm_supersat=bad)
    with pytest.raises(ValueError, match="rcm_supersat_rel_width"):
        _gain(rcm_supersat="cam21", rcm_supersat_rel_width=-1.0)
