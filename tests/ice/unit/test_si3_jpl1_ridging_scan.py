"""Tests verifying that ``apply_si3_jpl1_ridging`` lowers its 19-iteration loop
as a single ``jax.lax.scan`` (not 19 unrolled copies), handles mixed-precision
inputs without carry dtype errors, closes RULE 0 budgets with non-zero snow and
pond losses, and preserves finite FD-verified ``jax.grad``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.ice.ridging import (
    SI3JPL1RidgingConfig,
    SI3JPL1RidgingState,
    apply_si3_jpl1_ridging,
)


def _sample_state():
    # Spatially varied 4x5 grid including an unlisted ice-free cell at (0, 0).
    rng = np.random.default_rng(17)
    shape = (4, 5)
    area = 0.70 + 0.25 * rng.uniform(size=shape)
    area[0, 0] = 0.0  # ice-free / unlisted cell
    open_water = 1.0 - area
    ice_volume = np.where(area > 0.0, area * (0.8 + 1.0 * rng.uniform(size=shape)), 0.0)
    snow_volume = np.where(area > 0.0, area * 0.25, 0.0)
    age = np.where(area > 0.0, 10.0 * area, 0.0)
    pond_area = np.where(area > 0.0, 0.05 * area, 0.0)
    pond_volume = np.where(area > 0.0, 0.02 * area, 0.0)
    pond_lid_volume = np.where(area > 0.0, 0.005 * area, 0.0)
    snow_enthalpy = np.where(area[..., None] > 0.0, 1.0e7 * area[..., None], 0.0)
    ice_enthalpy = np.where(area[..., None] > 0.0, 2.0e8 * np.ones(shape + (2,)), 0.0)
    salt_content = np.where(area[..., None] > 0.0, 5.0 * np.ones(shape + (2,)), 0.0)
    return SI3JPL1RidgingState(
        ice_area=jnp.asarray(area, dtype=jnp.float64),
        open_water_area=jnp.asarray(open_water, dtype=jnp.float64),
        ice_volume=jnp.asarray(ice_volume, dtype=jnp.float64),
        snow_volume=jnp.asarray(snow_volume, dtype=jnp.float64),
        age_content=jnp.asarray(age, dtype=jnp.float64),
        pond_area=jnp.asarray(pond_area, dtype=jnp.float64),
        pond_volume=jnp.asarray(pond_volume, dtype=jnp.float64),
        pond_lid_volume=jnp.asarray(pond_lid_volume, dtype=jnp.float64),
        snow_enthalpy=jnp.asarray(snow_enthalpy, dtype=jnp.float64),
        ice_enthalpy=jnp.asarray(ice_enthalpy, dtype=jnp.float64),
        ice_salt_content=jnp.asarray(salt_content, dtype=jnp.float64),
    )


def test_si3_jpl1_ridging_uses_single_lax_scan_conserves_and_differentiates():
    st = _sample_state()
    div = jnp.full((4, 5), -2.5e-5, dtype=jnp.float64)
    deform = jnp.full((4, 5), 3.5e-5, dtype=jnp.float64)
    dt = 1800.0
    # Partial snow & pond retention so snow/pond losses are strictly positive.
    cfg = SI3JPL1RidgingConfig(
        snow_ridge_retention=0.5,
        snow_raft_retention=0.75,
        pond_ridge_retention=0.5,
        pond_raft_retention=0.75,
    )

    fn = jax.jit(lambda s, d, df: apply_si3_jpl1_ridging(s, d, df, dt, config=cfg))
    # 1. Non-vacuous HLO check: lowered StableHLO contains exactly one while loop
    hlo = fn.lower(st, div, deform).as_text()
    assert hlo.count("stablehlo.while") == 1, (
        f"expected exactly 1 stablehlo.while loop, found {hlo.count('stablehlo.while')}"
    )

    out, losses = fn(st, div, deform)
    # Active ridging + non-zero losses + untouched unlisted cell (0, 0)
    assert int(jnp.max(losses.iterations)) >= 1
    assert float(jnp.max(losses.snow_volume)) > 0.0
    assert float(jnp.max(losses.pond_volume)) > 0.0
    assert float(jnp.max(losses.pond_lid_volume)) > 0.0
    assert float(out.ice_area[0, 0]) == 0.0 and int(losses.iterations[0, 0]) == 0

    # 2. RULE 0 exact conservation budgets (ice, enthalpy, salt, snow, ponds)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(np.asarray(out.ice_volume), np.asarray(st.ice_volume), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(out.ice_enthalpy), np.asarray(st.ice_enthalpy), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(out.ice_salt_content), np.asarray(st.ice_salt_content), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        np.asarray(out.snow_volume + losses.snow_volume), np.asarray(st.snow_volume), rtol=tol, atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(out.snow_enthalpy + losses.snow_enthalpy), np.asarray(st.snow_enthalpy), rtol=tol, atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(out.pond_volume + losses.pond_volume), np.asarray(st.pond_volume), rtol=tol, atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(out.pond_lid_volume + losses.pond_lid_volume), np.asarray(st.pond_lid_volume), rtol=tol, atol=tol,
    )

    # 3. Hard open-water branch + mixed-precision (fp64 state + fp32 divergence)
    cfg_hard = SI3JPL1RidgingConfig(open_water_limit_sharpness=math.inf)
    out_mix, _ = apply_si3_jpl1_ridging(
        st, div.astype(jnp.float32), deform, dt, config=cfg_hard,
    )
    assert np.all(np.isfinite(np.asarray(out_mix.ice_area)))

    # 4. End-to-end jax.grad finite and FD-verified
    loss = lambda d_in: jnp.sum(fn(st, d_in, deform)[0].ice_area ** 2)
    gd = jax.grad(loss)(div)
    assert np.all(np.isfinite(np.asarray(gd)))
    assert float(jnp.linalg.norm(gd)) > 0.0
    if jax.config.jax_enable_x64:
        eps = 1e-8
        e = jnp.zeros_like(div).at[1, 2].set(eps)
        fd = float((loss(div + e) - loss(div - e)) / (2.0 * eps))
        np.testing.assert_allclose(float(gd[1, 2]), fd, rtol=1e-5, atol=1e-5)
