"""``MorrisonConfig.mg2_berg_eff_factor`` = CAM MG2 ``micro_mg_berg_eff_factor``
(micro_mg_utils.F90:1531, :1540): one multiplier on both MG2 Bergeron
transfers (liquid -> cloud ice, liquid -> snow), applied before the q_c
limiter, so the limited rates carry the fusion heating.  x64.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402

from tests.atmosphere.microphysics.unit.test_morrison_cam6_ice_without_switch import (  # noqa: E402
    _cells, _cfg)
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402

# dt short enough that the q_c limiter is inactive, so applied rate = raw rate.
_DT_UNLIMITED = 1.0
_T = [250.0, 258.0, 266.0]


def _out(eff, dt=_DT_UNLIMITED):
    T, qv, hyd, p, ph, rho, dz, z = _cells(_T)
    cfg = _cfg(publish_qc_budget=True, mg2_berg_eff_factor=eff)
    return M.morrison_microphysics(T, qv, hyd, p, ph, rho, dz, dt, cfg,
                                   cloud_fraction=z + 1.0), ph


def test_default_is_cam6_namelist_value():
    assert MorrisonConfig().mg2_berg_eff_factor == 1.0
    assert _cfg().mg2_berg_eff_factor == 1.0


def test_half_efficiency_halves_both_bergeron_transfers():
    full, _ = _out(1.0)
    half, _ = _out(0.5)
    for k in ("bergeron", "bergeron_snow"):
        f = np.asarray(full.qc_budget[k])
        h = np.asarray(half.qc_budget[k])
        assert (f < 0).all(), k                      # active in every cell
        np.testing.assert_allclose(h, 0.5 * f, rtol=1e-12, atol=0.0)


def test_heating_follows_the_applied_transfers():
    full, _ = _out(1.0)
    half, _ = _out(0.5)
    d_frozen_from_liquid = sum(np.asarray(full.qc_budget[k]) - np.asarray(half.qc_budget[k])
                               for k in ("bergeron", "bergeron_snow"))   # <0: more liquid lost
    d_heat = C.c_pd * (np.asarray(full.dT_dt) - np.asarray(half.dT_dt))
    np.testing.assert_allclose(d_heat, -C.L_f * d_frozen_from_liquid, rtol=1e-9, atol=0.0)


def test_limiter_active_response_is_damped_but_nonzero():
    full, _ = _out(1.0, dt=600.0)
    half, _ = _out(0.5, dt=600.0)
    f = np.asarray(full.qc_budget["bergeron"])
    h = np.asarray(half.qc_budget["bergeron"])
    assert (np.abs(h) < np.abs(f)).all()
    # Applied before the shared q_c limiter (oracle order): less Bergeron demand
    # relaxes the limiter, so the other liquid sinks GROW where it binds.  A
    # factor applied after the limiter would leave them unchanged.
    others = ("autoconversion", "accretion", "riming_snow")
    o_full = sum(np.asarray(full.qc_budget[k]) for k in others)
    o_half = sum(np.asarray(half.qc_budget[k]) for k in others)
    assert (o_full < 0).all() and (np.abs(o_half) > np.abs(o_full) * (1 + 1e-6)).all()


def test_column_water_conserved_with_limiter_active():
    for eff in (1.0, 0.5, 0.0):
        out, ph = _out(eff, dt=600.0)
        dp = np.asarray(ph[:, 1:] - ph[:, :-1])
        dq = sum(np.asarray(getattr(out, f)) for f in
                 ("dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dq_s_dt", "dq_g_dt"))
        resid = (dq * dp / C.g).sum(axis=1) + np.asarray(out.precipitation)
        scale = np.abs(np.asarray(out.dq_c_dt) * dp / C.g).sum(axis=1)
        assert (np.abs(resid) <= 1e-12 * scale + 1e-20).all(), (eff, resid)


def test_gradient_through_efficiency():
    T, qv, hyd, p, ph, rho, dz, z = _cells(_T)

    def f(eff):
        out = M.morrison_microphysics(T, qv, hyd, p, ph, rho, dz, 600.0,
                                      _cfg(mg2_berg_eff_factor=eff),
                                      cloud_fraction=z + 1.0)
        return jnp.sum(out.dT_dt) + 1e3 * jnp.sum(out.dq_c_dt)

    g = jax.grad(f)(0.7)
    assert np.isfinite(g) and g != 0.0
    check_grads(f, (0.7,), order=1, modes=("fwd", "rev"), eps=1e-4)
