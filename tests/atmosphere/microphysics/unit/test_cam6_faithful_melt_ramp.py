"""RULE 5 record for the CAM-faithful deck's melting/freezing ramp (0.1 K;
``morrison_melt_sharpness: 40`` in config/amip/amip_production_cam6_faithful_micro.yaml,
user ruling 2026-12-03; production stays at 2 K).

Every process that reads the ramp is covered at once: per MG2 fixture column, the
whole-call tendencies at the deck width against the same call at the hard switch
(max |difference| / the column's largest hard tendency), stored in
``oracle_fixtures/cam6_faithful_melt_ramp_gaps.json`` (``CAM6_RAMP_WRITE_GAPS=1``
re-measures and fails the run).  Plus a temperature derivative through the ramp.  x64.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402

from tests.atmosphere.microphysics.unit.test_mg2_ice_snow_oracle import _cfg, _fx, _run_columns  # noqa: E402

GAPS = Path(__file__).resolve().parents[1] / "oracle_fixtures" / "cam6_faithful_melt_ramp_gaps.json"
DECK = Path(__file__).resolve().parents[4] / "config/amip/amip_production_cam6_faithful_micro.yaml"
FIELDS = ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_r_dt", "dq_i_dt", "dq_s_dt", "dN_r_dt", "dN_i_dt", "dN_s_dt")
HARD_SHARPNESS = 1.0e6


def _deck_sharpness():
    import yaml
    return float(yaml.safe_load(DECK.read_text())["morrison_melt_sharpness"])


def _run(sharpness, dT=0.0):
    """The MG2 snow fixture's columns with temperature profiles that cross every switch of the
    ramp (0 C, and the instant snow melt 2 K above it) in steps finer than 0.1 K."""
    fx = _fx()
    T0 = np.asarray(fx["col_T"])
    ncol, nlev = T0.shape
    prof = (W.constants.T_freeze - 0.3 + np.linspace(0.0, 2.7, nlev)[None, :]
            + 0.013 * np.arange(ncol)[:, None])
    fx = dict(fx, col_T=jnp.asarray(prof) + dT)
    return _run_columns(fx, _cfg(_fx())._replace(melt_sharpness=sharpness))


def _measure():
    soft, hard = _run(_deck_sharpness()), _run(HARD_SHARPNESS)
    out = {}
    for k in FIELDS:
        a, b = np.asarray(getattr(soft, k)), np.asarray(getattr(hard, k))
        den = np.abs(b).max(axis=1)
        out[k] = [float(x) for x in np.where(den > 0, np.abs(a - b).max(axis=1) / np.where(den > 0, den, 1.0), 0.0)]
    return out


def test_deck_ramp_is_a_tenth_of_a_kelvin():
    assert W.RAMP_WIDTH_PER_SHARPNESS / _deck_sharpness() == pytest.approx(0.1)


def test_recorded_gaps_per_column():
    got = _measure()
    if os.environ.get("CAM6_RAMP_WRITE_GAPS") == "1":
        GAPS.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        pytest.fail("gaps file re-measured: review its diff, then rerun without CAM6_RAMP_WRITE_GAPS")
    stored = json.loads(GAPS.read_text())
    assert sorted(stored) == sorted(FIELDS)
    assert max(max(v) for v in stored.values()) > 0.0, "the deck width equals the hard switch on every column"
    for k in FIELDS:
        np.testing.assert_allclose(got[k], stored[k], rtol=1e-6, atol=1e-12, err_msg=k)


def test_temperature_derivative_through_the_ramp():
    def f(d, s):
        o = _run(s, d)
        return 1e6 * (jnp.sum(o.dq_s_dt) + jnp.sum(o.dq_r_dt)) + jnp.sum(o.dT_dt)

    g = float(jax.grad(lambda d: f(d, _deck_sharpness()))(0.0))
    assert np.isfinite(g) and g != 0.0
    eps = 1e-4
    fd = float((f(eps, _deck_sharpness()) - f(-eps, _deck_sharpness())) / (2 * eps))
    assert abs(g - fd) <= 2e-3 * max(abs(g), abs(fd)), (g, fd)
