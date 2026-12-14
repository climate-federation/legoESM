"""RICO / DYCOMS LES runners must not create water after microphysics (#2786).

The runners used a plain ``clip(q, 0)``, which adds every negative undershoot
as water with no sink. They now call the column-conserving borrow
``conserving_positive`` (as BOMEX does). Budget: column water
``sum(rho*dz*q)`` over the six water slots is unchanged by the positivity step.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.les.spectral_les_moist import conserving_positive

jax.config.update("jax_enable_x64", True)

_PLOT = (Path(__file__).resolve().parents[2] / "scripts" / "plot"
         / "plot_les_positivity_water_budget.py")


@pytest.fixture(scope="module")
def plot_mod():
    spec = importlib.util.spec_from_file_location("_les_pos_plot", _PLOT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_conserving_positive_closes_column_water():
    """in - out - d(storage) = 0 per column, where the plain clip does not."""
    rng = np.random.default_rng(0)
    nz = 12
    tr = rng.normal(2e-4, 2e-4, size=(3, 4, nz, 9))   # many small negatives
    rho = jnp.linspace(1.2, 0.8, nz)
    dz = 40.0
    w = (rho * dz)[None, None, :, None]
    out, created = conserving_positive(jnp.asarray(tr), rho, dz)
    col_in = jnp.sum(tr[..., :6] * w, axis=2)
    col_out = jnp.sum(out[..., :6] * w, axis=2)
    assert bool(jnp.all(col_in > 0))                  # no degenerate column
    np.testing.assert_allclose(col_out, col_in, rtol=1e-13, atol=0)
    assert bool(jnp.all(out >= 0))
    clip_add = float(jnp.sum(jnp.clip(-tr[..., :6], 0, None) * w))
    assert clip_add > 1e-3 and float(created) == pytest.approx(clip_add)


def test_conserving_positive_gradient_finite_with_empty_species():
    """An all-zero species column (no rain yet) must not give NaN gradients."""
    rng = np.random.default_rng(1)
    tr = jnp.asarray(rng.normal(2e-4, 2e-4, size=(2, 2, 6, 9)))
    tr = tr.at[..., 2].set(0.0)                      # empty rain column
    rho = jnp.linspace(1.2, 0.8, 6)

    def loss(t):
        return jnp.sum(conserving_positive(t, rho, 40.0)[0][..., :6] ** 2)

    g = jax.grad(loss)(tr)
    assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize("case,nz", [("rico", 20), ("dycoms", 24)])
def test_runner_positivity_routes_through_borrow(plot_mod, tmp_path, case, nz):
    """The runner's jitted step calls the borrow, and it adds no water.

    With the plain clip restored the runner never calls the borrow, so no
    record is made and this fails.
    """
    dt = {"rico": 2.0, "dycoms": 0.5}[case]
    argv = ["--nx", "8", "--ny", "8", "--nz", str(nz), "--dt", str(dt),
            "--hours", str(4 * dt / 3600.0), "--record-frames", "0",
            "--print-every", "100000", "--output", str(tmp_path)]
    # A 4-step run may have no undershoot; inject one so the borrow must act.
    r = plot_mod.run_arm(case, "borrow", argv, inject_negative=1e-6)
    assert len(r) >= 4
    print(f"{case}: clip would add {r[:, 1].sum():.3e} kg/m2, "
          f"negative-total pairs {r[:, 2].max():.0f}")
    assert r[:, 1].min() > 0            # the borrow had negatives to fill
    # Round-off scales with the water inventory: relative 1e-13 (voted).
    assert np.all(np.abs(r[:, 0]) <= 1e-13 * r[:, 4])
    # ... and per (column, species), not only domain-mean; no negative left.
    assert np.all(r[:, 5] <= 1e-13 * r[:, 4])
    assert np.all(r[:, 6] >= 0.0)
