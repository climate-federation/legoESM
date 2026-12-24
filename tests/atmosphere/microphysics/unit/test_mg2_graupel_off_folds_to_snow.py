"""Graupel off: graupel present on entry joins snow (RULE 0 budget).

With do_graupel=False no process sources or sinks graupel, so a graupel-on
restart pool (and q_g the positivity borrow refills from vapour) used to stay
as an inert, growing pool.  The microphysics call now moves it to snow, the
same ice phase: total water and frozen static energy close per column, the
snow + graupel exchange is exactly the entry graupel, and nothing else moves.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from tests.atmosphere.microphysics.unit.test_mg2_snow_accretes_rain import (  # noqa: E402
    _cfg, _col, _columns)
from tests.atmosphere.microphysics.unit.test_mg2_warm_rain_oracle import (  # noqa: E402
    _production_morrison)

DT = 600.0


def _run(g, cfg, q_g, N_g=None):
    hyd = HydrometeorState(q_c=g["z"], q_r=g["q_r"], q_i=g["q_i"], q_s=g["q_s"], q_g=q_g,
                           N_c=g["z"], N_r=g["N_r"], N_i=g["N_i"], N_s=g["N_s"], N_g=N_g)
    return M.morrison_microphysics(g["T"], g["q_v"], hyd, g["p_full"], g["p_half"], g["rho"], g["dz"], DT, cfg,
                                   cloud_fraction=g["cf"])


@pytest.mark.parametrize("smooth", [False, True], ids=["hard", "production"])
def test_entry_graupel_moves_to_snow_and_budgets_close(smooth):
    g = _columns()
    cfg = (M.resolve_morrison_flavor(_production_morrison()._replace(warm_rain_scheme="kk2000_cam6"))
           if smooth else _cfg())._replace(do_graupel=False)
    q_g = jnp.asarray(10.0 ** np.random.default_rng(3).uniform(-6.0, -4.0, g["z"].shape))
    with_g, no_g = _run(g, cfg, q_g), _run(g, cfg, g["z"])
    scale = float(_col(g, q_g).max()) / DT

    # RULE 0: in - out - d(storage) = 0 per column, water and frozen static energy
    water = _col(g, with_g.dq_v_dt + with_g.dq_c_dt + with_g.dq_r_dt + with_g.dq_i_dt
                 + with_g.dq_s_dt + with_g.dq_g_dt)
    assert np.abs(water + np.asarray(with_g.precipitation)).max() <= 1e-12 * scale
    dh = _col(g, C.c_pd * with_g.dT_dt + C.L_v * with_g.dq_v_dt
              - C.L_f * (with_g.dq_i_dt + with_g.dq_s_dt + with_g.dq_g_dt))
    assert np.abs(dh - C.L_f * np.asarray(with_g.precip_frozen)).max() <= 1e-10 * C.L_f * scale

    # the graupel leaves (to round-off) and arrives as snow, level by level
    left = np.asarray(q_g + DT * with_g.dq_g_dt)
    assert np.abs(left).max() <= 1e-15 * float(q_g.max())
    np.testing.assert_allclose(np.asarray(with_g.dq_s_dt - no_g.dq_s_dt), np.asarray(q_g) / DT,
                               rtol=1e-12, atol=1e-12 * float(q_g.max()) / DT)
    # nothing else depends on the entry graupel
    for f in ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dN_c_dt", "dN_r_dt", "dN_i_dt", "dN_s_dt",
              "precipitation", "precip_frozen"):
        np.testing.assert_array_equal(np.asarray(getattr(with_g, f)), np.asarray(getattr(no_g, f)), err_msg=f)


def test_graupel_number_goes_with_the_mass():
    g = _columns()
    cfg = _cfg()._replace(do_graupel=False)
    q_g = jnp.asarray(10.0 ** np.random.default_rng(3).uniform(-6.0, -4.0, g["z"].shape))
    N_g = q_g / 1.0e-7
    with_n, no_n = _run(g, cfg, q_g, N_g), _run(g, cfg, q_g)
    assert no_n.dN_g_dt is None
    assert np.abs(np.asarray(N_g + DT * with_n.dN_g_dt)).max() <= 1e-15 * float(N_g.max())
    np.testing.assert_allclose(np.asarray(with_n.dN_s_dt - no_n.dN_s_dt), np.asarray(N_g) / DT,
                               rtol=1e-12, atol=1e-12 * float(jnp.abs(no_n.dN_s_dt).max()))
    np.testing.assert_array_equal(np.asarray(with_n.dq_s_dt), np.asarray(no_n.dq_s_dt))


def test_sublimated_graupel_takes_its_number_with_it():
    """sam flavour: graupel its small-condensate step sublimates in dry air reaches snow neither
    as mass nor as number."""
    g = dict(_columns())
    g.update({k: g["z"] for k in ("q_r", "N_r", "q_i", "N_i", "q_s", "N_s")}, q_v=0.3 * g["q_v"])
    cfg = M.MorrisonConfig(morrison_flavor="sam", warm_rain_scheme="kk2000", do_graupel=False)
    q_g = jnp.full_like(g["z"], 1.0e-10)
    N_g = q_g / 1.0e-7
    o = _run(g, cfg, q_g, N_g)
    mass, number = np.asarray(o.dq_s_dt * DT / q_g), np.asarray(o.dN_s_dt * DT / N_g)
    assert np.abs(mass).max() < 1e-3 and np.abs(number).max() < 1e-3
    for left, start in ((q_g + DT * o.dq_g_dt, q_g), (N_g + DT * o.dN_g_dt, N_g)):
        assert np.abs(np.asarray(left)).max() <= 1e-12 * float(start.max())
