"""Water and energy budget of the gSAM liquid saturation adjustment.

Budgets touched: total water q_v + q_c (one exchange amount moves between the
two with opposite signs) and the latent heat that goes with it
(dT = L_v/c_pd * dq_c, i.e. c_pd*T + L_v*q_v is unchanged).
The fp32 closure of the Morrison tendencies built on this exchange is tested
in tests/unit/test_plane_mixed_precision.py.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
from legoesm.thermo import saturation_specific_humidity

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64,
                                reason="needs JAX_ENABLE_X64=1")

GSAM_DEFAULT = dict(
    excess_sharpness=MorrisonConfig._field_defaults["gsam_satadj_excess_sharpness"],
    qc_floor_sharpness=MorrisonConfig._field_defaults["gsam_satadj_qc_floor_sharpness"],
    p_min_width_pa=MorrisonConfig._field_defaults["gsam_satadj_p_min_width_pa"])
GSAM_HARD = dict(excess_sharpness=math.inf, qc_floor_sharpness=math.inf,
                 p_min_width_pa=0.0)


def _states(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.uniform(200.0, 310.0, n)
    p = rng.uniform(5.0e3, 1.0e5, n)
    qs = np.asarray(saturation_specific_humidity(jnp.asarray(T), jnp.asarray(p)))
    q_v = qs * rng.uniform(0.5, 1.3, n)
    q_c = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.uniform(0.0, 1e-3, n))
    return [jnp.asarray(x) for x in (T, q_v, q_c, p)]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kw", [GSAM_DEFAULT, GSAM_HARD], ids=["smooth", "hard"])
def test_satadj_moves_water_and_heat_as_one_amount(kw, dtype):
    """Per cell, the water budget closes to 2 eps of the VAPOUR (measured
    1.9e-16 fp64 / 1.1e-7 fp32). Rebuilding q_v from q_v + q_c instead rounds
    at the total-water scale: 3.1e-14 fp64 / 9.0e-6 fp32 of the vapour."""
    T, q_v, q_c, p = (jnp.asarray(np.asarray(x), dtype) for x in _states())
    Tn, qvn, qcn = saturation_adjustment_gsam(T, q_v, q_c, p, **kw)
    assert qvn.dtype == qcn.dtype == Tn.dtype == dtype
    f = lambda a: np.asarray(a, np.float64)
    dqv, dqc, dT = f(qvn) - f(q_v), f(qcn) - f(q_c), f(Tn) - f(T)
    eps = np.finfo(dtype).eps
    # water: in - out - d(storage) = 0 per cell, to round-off of the vapour
    np.testing.assert_array_less(np.abs(dqv + dqc), 2 * eps * f(q_v))
    # energy: the heating is the latent heat of the moved water
    fac = constants.L_v / constants.c_pd
    np.testing.assert_array_less(np.abs(dT - fac * dqc), 8 * eps * f(T))
    assert np.abs(dqc).max() > 1e-6        # the adjustment actually acted


def _subsaturated_states(dtype, n=4000, seed=1):
    """Cells below liquid saturation of their total water, q_t = S q_sat(T_l)
    with S in [0, S_max] (S = 0 and S_max included), S_max = 1 - 64 eps of the
    dtype so the cell stays sub-saturated after the dtype's rounding of T_l and
    q_sat; half of them cloud-free and half carrying cloud that must evaporate."""
    rng = np.random.default_rng(seed)
    fac = constants.L_v / constants.c_pd
    s_max = 1.0 - 64 * np.finfo(dtype).eps
    T_l = rng.uniform(200.0, 310.0, n)
    p = rng.uniform(1.0e3, 1.0e5, n)
    S = rng.uniform(0.0, s_max, n)
    S[:4] = (0.0, s_max, min(1.0 - 1e-4, s_max), min(1.0 - 1e-6, s_max))
    q_t = S * np.asarray(saturation_specific_humidity(jnp.asarray(T_l), jnp.asarray(p)))
    frac = np.where(np.arange(n) % 2 == 0, 0.0, rng.uniform(0.0, 1.0, n))
    q_c = frac * q_t
    T = T_l + fac * q_c
    return [jnp.asarray(x, dtype) for x in (T, q_t - q_c, q_c, p)]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kw", [GSAM_DEFAULT, GSAM_HARD], ids=["smooth", "hard"])
def test_satadj_never_condenses_at_or_below_saturation(kw, dtype):
    """User 2026-12-16 ("this should not be possible"): a cell at or below
    liquid saturation gains no cloud water and keeps non-negative vapour; its
    existing cloud evaporates completely.  The softplus forms condensed
    log(2)/(s L_v/c_pd) = 2.78e-8 kg/kg in every such cell (negative vapour in
    dry air)."""
    T, q_v, q_c, p = _subsaturated_states(dtype)
    Tn, qvn, qcn = saturation_adjustment_gsam(T, q_v, q_c, p, **kw)
    qcn, qvn = np.asarray(qcn), np.asarray(qvn)
    assert np.all(qcn <= np.asarray(q_c)), "condensed at or below saturation"
    assert np.all(qvn >= 0.0), "vapour driven negative"
    gated = np.asarray(p) >= 5.0e3 + 20 * kw["p_min_width_pa"]  # gate fully open
    assert np.all(qcn[gated] == 0.0), "cloud left at or below saturation"


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kw", [GSAM_DEFAULT, GSAM_HARD], ids=["smooth", "hard"])
def test_satadj_exactly_saturated_total_water_gains_no_cloud(kw, dtype):
    """q_t = q_sat(T_l) exactly in the dtype (T_l = T - (L_v/c_pd) q_c formed as
    the adjustment forms it), clear and cloudy (q_c up to 0.1 q_sat(T), so
    q_v >= 0): the boundary of the invariant above, without its 64-eps margin
    (measured 0 of 20000 cells gain, .physics-validator/satadj_fix/invariant_probe.py)."""
    rng = np.random.default_rng(2)
    n = 4000
    fac = constants.L_v / constants.c_pd
    T = jnp.asarray(rng.uniform(200.0, 310.0, n), dtype)
    p = jnp.asarray(rng.uniform(5.0e3, 1.0e5, n), dtype)
    frac = np.where(np.arange(n) % 2 == 0, 0.0, rng.uniform(0.0, 0.1, n))
    q_c = jnp.asarray(frac, dtype) * saturation_specific_humidity(T, p)
    q_t = saturation_specific_humidity(T - fac * q_c, p)
    q_v = q_t - q_c
    exact = np.asarray((q_v + q_c == q_t) & (q_v >= 0))
    assert exact.sum() > n // 2 and np.asarray(q_c > 0)[exact].sum() > n // 4
    T, q_v, q_c, p = (x[exact] for x in (T, q_v, q_c, p))
    _, qvn, qcn = saturation_adjustment_gsam(T, q_v, q_c, p, **kw)
    assert np.all(np.asarray(qcn) <= np.asarray(q_c)), "condensed at saturation"
    assert np.all(np.asarray(qvn) >= 0.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("k", [0.01, 0.5])
def test_satadj_just_above_saturation_condenses_with_a_gradient(k, dtype):
    """A clear cell supersaturated by k/s of q_sat (inside the excess band) condenses
    and has d q_c / d q_v > 0 in fp32 too: the smooth path carries the Newton
    increment, so an increment below half an ulp of T (k = 0.01 at 280 K) is not
    rounded away (vote V5; forming tabs1 - tabs gave q_c = 0 and gradient 0 there)."""
    T, p = jnp.asarray(280.0, dtype), jnp.asarray(1.0e5, dtype)
    q_v = saturation_specific_humidity(T, p) * (1 + jnp.asarray(k / GSAM_DEFAULT["excess_sharpness"], dtype))
    f = lambda q: saturation_adjustment_gsam(T, q, jnp.asarray(0.0, dtype), p, **GSAM_DEFAULT)[2]
    assert float(f(q_v)) > 0.0
    g = float(jax.grad(f)(q_v))
    assert np.isfinite(g) and g > 0.0
