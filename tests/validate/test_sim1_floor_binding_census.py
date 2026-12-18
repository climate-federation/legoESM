"""Direct test of scripts/validate/fv3_native/sim1_floor_binding_census.py.

The instrument is run on SIM1 columns whose answer is known: with p_fac
above every natural ratio the floor binds in every cell (count == size,
min ratio == p_fac); with p_fac = 0 it binds nowhere and the recovered
ratio equals (p1+pm)/pm from an unfloored call.
"""
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from legoesm.core.fv3_nh_core import sim1_solver  # noqa: E402
from tests.grids.test_fv3_nh_core import (  # noqa: E402
    FV3_KAPPA, FV3_RDGAS, GAMA, _perturbed_inputs)

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "sim1_floor_binding_census",
    _ROOT / "scripts/validate/fv3_native/sim1_floor_binding_census.py")
m = importlib.util.module_from_spec(_SPEC)
sys.modules["sim1_floor_binding_census"] = m
_SPEC.loader.exec_module(m)

DT = 75.0


def _census(p_fac):
    recs = []
    w = m.make_wrapper(sim1_solver, recs, None, 1e-9)
    dm, pm2, pem, w2, dz2, pt2, ws = (jnp.asarray(a) for a in _perturbed_inputs())
    out = w(DT, FV3_RDGAS, GAMA, FV3_KAPPA, dm, pm2, pem, w2, dz2, pt2, ws, p_fac)
    jax.effects_barrier()
    return recs, out, (dm, pm2, pt2)


def test_floor_everywhere_when_p_fac_above_natural_ratio():
    (mn, cnt, n, pf, bad), = _census(0.0)[0]
    assert bad == 0 and cnt == 0 and 0.0 < mn < 50.0
    (mn, cnt, n, pf, bad), = _census(50.0)[0]
    assert cnt == n and pf == 50.0
    np.testing.assert_allclose(mn, 50.0, rtol=1e-12)


def test_ratio_inverts_dz_backout():
    _, (pe, _w, dz), (dm, pm2, pt2) = _census(0.0)
    r = np.asarray(m.floor_ratio(dz, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    # rebuild dz from the recovered ratio: must reproduce SIM1's dz
    dz_back = -dm * FV3_RDGAS * pt2 * (r * pm2) ** (FV3_KAPPA - 1.0)
    np.testing.assert_allclose(np.asarray(dz_back), np.asarray(dz), rtol=1e-12)


def test_floored_ratio_equals_max_of_p_fac_and_unfloored_ratio():
    # Independent of the dz round trip: SIM1's p1 recurrence never reads the
    # floored dz, so the floored run's p_eff/pm must equal
    # max(p_fac, unfloored ratio) cell by cell, and the census count must be
    # the number of unfloored cells at or below p_fac.
    _, (_pe, _w, dz0), (dm, pm2, pt2) = _census(0.0)
    r0 = np.asarray(m.floor_ratio(dz0, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    p_fac = float(np.median(r0))
    recs, (_pe, _w, dz1), _ = _census(p_fac)
    r1 = np.asarray(m.floor_ratio(dz1, dm, pt2, pm2, FV3_RDGAS, FV3_KAPPA))
    np.testing.assert_allclose(r1, np.maximum(p_fac, r0), rtol=1e-12)
    (mn, cnt, n, pf, bad), = recs
    assert bad == 0
    assert 0 < cnt < n
    assert cnt == int(np.sum(r0 <= p_fac * (1.0 + 1e-9)))
    np.testing.assert_allclose(mn, p_fac, rtol=1e-12)
