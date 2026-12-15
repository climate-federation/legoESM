"""Two stratospheric columns captured from July AMIP runs (2026-12-02/03) on
which the MG2 microphysics returned a NaN rain-number tendency in one cell.

Cause: the C2 step that splits frozen rain between cloud ice and snow evaluated
to 1 + 8 ulp, so the snow share ``X - f X`` was negative; with no snow in the
cell that negative source triggered the snow-number limiter on a zero
aggregation sink: ``0 * (negative / 0)``.  Two fixes, each tested alone:
the step is bounded to [0, 1]; the limiter skips (and counts) a zero sink.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import _warm_rain as W
from legoesm.core.smooth import smoothstep_quintic

FIX = Path(__file__).parent / "data" / "mg2_frozen_rain_split_columns.npz"
OMSM = 1.0 - 1.0e-5
pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="fp64 rounding pattern; JAX_ENABLE_X64=1")


def _raw_step(t):
    """The pre-fix step (no bound on the result)."""
    t = jnp.clip(t, 0.0, 1.0)
    return 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3


def _args():
    rng = np.random.default_rng(0)
    return jnp.asarray(np.concatenate([
        rng.uniform(0.0, 1.0, 400_000), 1.0 - 10.0 ** rng.uniform(-12, -2, 400_000),
        10.0 ** rng.uniform(-12, -2, 200_000), [0.0, 1.0]]))


def test_step_stays_inside_zero_one_and_the_raw_form_does_not():
    t = _args()
    s = np.asarray(smoothstep_quintic(t))
    assert s.max() <= 1.0 and s.min() >= 0.0, (s.max() - 1.0, s.min())
    assert float(jnp.max(_raw_step(t))) > 1.0          # the defect is real


def test_bound_only_acts_in_the_end_band():
    """Where the raw form is inside [0, 1] the result is bitwise the raw form;
    the raw form leaves [0, 1] only within 1e-4 of the ends (docstring)."""
    t = _args()
    raw, new = np.asarray(_raw_step(t)), np.asarray(smoothstep_quintic(t))
    out = (raw > 1.0) | (raw < 0.0)
    assert np.array_equal(new[~out], raw[~out])
    assert np.all(np.minimum(np.asarray(t)[out], 1.0 - np.asarray(t)[out]) < 1.0e-4)


def test_frozen_rain_shares_close_the_budget():
    """ice share + snow share = frozen total to round-off, both >= 0."""
    rng = np.random.default_rng(1)
    f = smoothstep_quintic(_args())
    X = jnp.asarray(10.0 ** rng.uniform(-30, 6, f.shape[0]))
    ice = f * X
    snow = X - ice
    assert float(jnp.min(snow)) >= 0.0 and float(jnp.min(ice)) >= 0.0
    np.testing.assert_allclose(np.asarray(ice + snow), np.asarray(X), rtol=4e-16, atol=0.0)
    assert float(jnp.min(X - _raw_step(_args()) * X)) < 0.0   # fails without the bound


def test_step_gradient_finite_everywhere_nonzero_inside_the_ramp():
    for t0 in (0.05, 0.3, 0.5, 0.9, 0.99):
        jax.test_util.check_grads(smoothstep_quintic, (jnp.asarray(t0),), order=2,
                                  modes=("fwd", "rev"), rtol=1e-6)
        assert float(jax.grad(smoothstep_quintic)(jnp.asarray(t0))) > 0.0
    g = jax.vmap(jax.grad(smoothstep_quintic))(_args())
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.min(g)) >= -1.0e-13   # round-off of the raw derivative at the ends


def _old_limiter(nsagg, N_s, nsrc, dt):
    lim = (-nsagg - nsrc) * dt > jnp.clip(N_s, 0.0)
    return nsagg * jnp.where(
        lim, (jnp.clip(N_s, 0.0) / dt + nsrc) / jnp.where(lim, -nsagg, 1.0) * OMSM, 1.0)


def test_limiter_bitwise_unchanged_on_nonzero_sinks():
    """Either sign of the sink, negative sources, absent snow, NaN inputs."""
    rng = np.random.default_rng(2)
    n = 8192
    nsagg = jnp.asarray(10.0 ** rng.uniform(-300, 3, n) * rng.choice([-1.0, -1.0, 1.0], n))
    N_s = jnp.asarray(10.0 ** rng.uniform(-300, 6, n) * (rng.uniform(size=n) > 0.2))
    nsrc = jnp.asarray(10.0 ** rng.uniform(-300, 3, n) * rng.choice([0.0, 1.0, -1.0], n))
    nsagg, N_s, nsrc = (x.at[i::97].set(jnp.nan) for i, x in enumerate((nsagg, N_s, nsrc)))
    new, skipped = W.mg2_snow_number_limiter(nsagg, N_s, nsrc, 600.0, OMSM, N_s > 0)
    old = _old_limiter(nsagg, N_s, nsrc, 600.0)
    assert np.array_equal(np.asarray(new), np.asarray(old), equal_nan=True)
    assert not bool(jnp.any(skipped))
    assert int(jnp.sum((old != nsagg) & (nsagg > 0))) > 0     # limited positive sinks are exercised


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_limiter_skips_and_counts_a_zero_sink_with_a_negative_source(zero):
    """The captured state: no snow, no aggregation, source -3.6e-10 (either sign of zero sink)."""
    z, src = jnp.full(1, zero), jnp.asarray([-3.637978807091713e-10])
    assert bool(jnp.isnan(_old_limiter(z, z, src, 600.0))[0])
    new, skipped = W.mg2_snow_number_limiter(z, z, src, 600.0, OMSM, z > 0)
    assert float(new[0]) == 0.0 and bool(skipped[0])
    # untriggered zero sink: unchanged and not counted
    new0, sk0 = W.mg2_snow_number_limiter(z, jnp.ones(1), jnp.zeros(1), 600.0, OMSM, z > 0)
    assert float(new0[0]) == 0.0 and not bool(sk0[0])
    g = jax.grad(lambda s: jnp.sum(W.mg2_snow_number_limiter(z, z, s, 600.0, OMSM, z > 0)[0]))(src)
    assert float(g[0]) == 0.0


def _run_column(col, dT=0.0):
    from legoesm.atmosphere.physics.microphysics import morrison as M
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    z = np.load(FIX)
    man = json.loads(str(z["config_json"]))
    cfg = MorrisonConfig()._replace(**{k: v for k, v in man.items() if k in MorrisonConfig._fields})
    t = {k[2:]: np.maximum(z[k], 0.0) for k in z.files
         if k.startswith(col + "_") and k[2:] not in ("T", "p_s", "hyam_hybm", "bad_level")}
    T, ps, vg = z[col + "_T"] + dT, z[col + "_p_s"].reshape(1), z[col + "_hyam_hybm"]
    ph = vg[0][None] * constants.p_ref + vg[1][None] * ps[:, None]   # p at interfaces, top first
    pf, dp = 0.5 * (ph[:, 1:] + ph[:, :-1]), ph[:, 1:] - ph[:, :-1]
    rho = pf / (constants.R_d * T * (1 + (1 / constants.epsilon - 1) * t["q_v"]))
    dz = dp / (rho * constants.g)
    hyd = M.HydrometeorState(**{k: (jnp.asarray(t[k] * rho if k in ("N_c", "N_r") else t[k]) if k in t else None)
                                for k in M.HydrometeorState._fields})
    # cloud fraction and relvar were not captured; the fault does not depend on them
    out = M.morrison_microphysics(jnp.asarray(T), jnp.asarray(t["q_v"]), hyd, jnp.asarray(pf), jnp.asarray(ph),
                                  jnp.asarray(rho), jnp.asarray(dz), 600.0, cfg,
                                  cloud_fraction=jnp.full(T.shape, 0.01), relvar=jnp.full(T.shape, 1.0))
    bad = {f: np.nonzero(~np.isfinite(np.asarray(getattr(out, f))))[-1].tolist() for f in out._fields
           if hasattr(getattr(out, f), "shape") and not np.isfinite(np.asarray(getattr(out, f))).all()}
    return out, bad, int(z[col + "_bad_level"])


@pytest.mark.parametrize("col", ["a", "b"])
def test_captured_column_gives_finite_tendencies(col):
    out, bad, lev = _run_column(col)
    assert not bad, f"non-finite tendencies (field: levels) {bad}; the run's bad level was {lev}"
    assert float(jnp.sum(out.snow_number_limiter_skipped)) == 0.0   # the split no longer feeds a negative source


@pytest.mark.parametrize("col", ["a", "b"])
def test_limiter_fix_alone_keeps_columns_finite_and_counts_the_skip(col, monkeypatch):
    """Step bound reverted: every column stays finite and the skip is counted.
    Which cell sits on the rounding knife-edge depends on upstream arithmetic,
    so the captured column and two warmed copies are tried."""
    monkeypatch.setattr(W, "smoothstep_quintic", _raw_step)
    skipped = 0.0
    for dT in (0.0, 15.0, 30.0):
        out, bad, _ = _run_column(col, dT)
        assert not bad, (dT, bad)
        skipped += float(jnp.sum(out.snow_number_limiter_skipped))
    assert skipped >= 1.0
