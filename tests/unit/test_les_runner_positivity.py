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
    out, created, _ = conserving_positive(
        jnp.asarray(tr), rho, dz, theta=jnp.full(tr.shape[:-1], 290.0), exner=jnp.ones(nz))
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
        return jnp.sum(conserving_positive(t, rho, 40.0, theta=jnp.full(t.shape[:-1], 290.0), exner=jnp.ones(6))[0][..., :6] ** 2)

    g = jax.grad(loss)(tr)
    assert bool(jnp.all(jnp.isfinite(g)))


@pytest.mark.parametrize("case,nz", [("bomex", 20), ("rico", 20), ("dycoms", 24)])
def test_runner_positivity_routes_through_borrow(plot_mod, tmp_path, case, nz):
    """The runner's jitted step calls the borrow, and it adds no water.

    With the plain clip restored the runner never calls the borrow, so no
    record is made and this fails.
    """
    dt = {"bomex": 1.0, "rico": 2.0, "dycoms": 0.5}[case]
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
    # ... and per column, including vapour payment; no negative water left.
    assert np.all(r[:, 5] <= 1e-13 * r[:, 4])
    assert np.all(r[:, 6] >= 0.0)
    assert np.all(r[:, 7] <= 1e-15)
    assert np.all(r[:, 8] > 0.0)


@pytest.mark.parametrize("scheme", ["p3", "seifert_beheng"])
@pytest.mark.parametrize("arm", ["clip", "borrow"])
@pytest.mark.parametrize("explicit_slots", [False, True])
def test_runner_budget_uses_declared_mass_and_optional_hail(
        plot_mod, tmp_path, monkeypatch, scheme, arm, explicit_slots):
    """The instrument counts water and frozen energy, not P3 passengers."""
    runner = tmp_path / "runner.py"
    runner.write_text('''
import jax.numpy as jnp
from legoesm.atmosphere.dynamics.les.spectral_les_moist import conserving_positive as repair
from legoesm.atmosphere.physics.microphysics.config import (
    MicrophysicsConfig, SeifertBehengConfig, condensate_mass_slots)
from legoesm.core.tracers import option_tracer_slots

def conserving_positive(*args, **kwargs):
    expected = condensate_mass_slots(SCHEME) if EXPLICIT_SLOTS else None
    assert kwargs["mass_slots"] == expected
    return repair(*args, **kwargs)

def main():
    cfg = MicrophysicsConfig(scheme=SCHEME, seifert_beheng=
                             SeifertBehengConfig(variant="icon_2mom"))
    options = option_tracer_slots(cfg)
    n = max((8,) + tuple(options.values())) + 1
    tr = jnp.zeros((2, 2, 6, n)).at[..., 0].set(0.01)
    tr = tr.at[..., 1].set(-1e-6).at[..., 3].set(1e-4)
    if SCHEME == "p3":
        tr = tr.at[..., 4].set(-2e-4).at[..., 5].set(-1e-7)
    else:
        tr = tr.at[..., options["q_h"]].set(-3e-6)
    conserving_positive(tr, jnp.ones(6), 40.0,
                        theta=jnp.full(tr.shape[:-1], 290.0), exner=jnp.ones(6),
                        microphysics_config=cfg,
                        mass_slots=condensate_mass_slots(SCHEME) if EXPLICIT_SLOTS else None)
    return 0
'''.replace("SCHEME", repr(scheme)).replace("EXPLICIT_SLOTS", repr(explicit_slots)))
    monkeypatch.setitem(plot_mod._RUNNERS, "bomex", runner)
    r = plot_mod.run_arm("bomex", arm, [])
    assert r.shape == (1, 9)
    deficit = 1e-6 + (3e-6 if scheme == "seifert_beheng" else 0.0)
    inventory = (0.01 + 1e-4 - deficit) * 6 * 40.0
    clip_added = deficit * 6 * 40.0
    np.testing.assert_allclose(r[0, 1], clip_added, rtol=1e-13, atol=0)
    np.testing.assert_allclose(r[0, 4], inventory, rtol=1e-13, atol=0)
    assert r[0, 2] == 4 * (2 if scheme == "seifert_beheng" else 1)
    if arm == "borrow":
        assert abs(r[0, 0]) <= 1e-13 * inventory
        assert r[0, 5] <= 1e-13 * inventory
        assert r[0, 6] >= 0.0
        assert r[0, 7] <= 1e-15
    else:
        np.testing.assert_allclose(r[0, 0], clip_added, rtol=1e-13, atol=0)


@pytest.mark.parametrize("species", [1, 2, 3, 4, 5])
def test_negative_totals_close_water_and_energy(species):
    """Synthetic signed species; net deficits must be paid, including ice heat."""
    from legoesm import constants
    rho = jnp.array([1.2, 1.0, 0.7])
    dz = jnp.array([20.0, 40.0, 80.0])
    exner = jnp.array([1.0, 0.9, 0.8])
    theta = jnp.full((2, 1, 3), 290.0)
    tr = jnp.zeros((2, 1, 3, 9)).at[..., 0].set(0.01)
    tr = tr.at[..., species].set(jnp.array([1e-5, -2e-5, -3e-5]))
    tr = tr.at[1, ..., species].multiply(2.0)
    # Simultaneous liquid and frozen deficits, plus negative vapour cells.
    tr = tr.at[..., 1 if species != 1 else 3].set(-1e-6)
    tr = tr.at[0, 0, 0, 0].set(-1e-5)
    tr = tr.at[..., 6:].set(-2.0)
    w = rho * dz

    def budgets(q, th):
        water = jnp.sum(jnp.sum(q[..., :6], axis=-1) * w, axis=-1)
        energy = jnp.sum(w * (constants.c_pd * th * exner + constants.L_v * q[..., 0]
                              - constants.L_f * jnp.sum(q[..., 3:6], axis=-1)), axis=-1)
        return water, energy

    def repair(q, th):
        return conserving_positive(q, rho, dz, theta=th, exner=exner)

    out, created, th = repair(tr, theta)
    compiled = jax.jit(repair)(tr, theta)
    for a, b in zip((out, created, th), compiled):
        np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-18)
    w0, e0 = budgets(tr, theta)
    w1, e1 = budgets(out, th)
    np.testing.assert_allclose(w1, w0, rtol=1e-13, atol=0)
    np.testing.assert_allclose(e1, e0, rtol=1e-15, atol=0)
    assert float(jnp.min(out)) >= 0.0
    assert float(jnp.max(th - theta)) > 0.0
    separate = conserving_positive(tr[:1], rho, dz, theta=theta[:1], exner=exner)
    np.testing.assert_array_equal(out[:1], separate[0])
    np.testing.assert_array_equal(th[:1], separate[2])
    totals = jnp.sum(tr[..., :6] * w[None, None, :, None], axis=2)
    legacy_water = jnp.sum(jnp.maximum(-totals, 0.0), axis=-1)
    legacy_energy = constants.L_f * jnp.sum(jnp.maximum(-totals[..., 3:6], 0.0), axis=-1)
    print(f"legacy_species={species} water_relative={float(jnp.max(legacy_water/w0)):.3e} "
          f"energy_relative={float(jnp.max(legacy_energy/e0)):.3e}")
    print(f"species={species} water_relative={float(jnp.max(jnp.abs((w1-w0)/w0))):.3e} "
          f"energy_relative={float(jnp.max(jnp.abs((e1-e0)/e0))):.3e}")


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("vapour", [0.0, 1e-7, -1e-5])
def test_insufficient_vapour_is_refused(compiled, vapour):
    tr = jnp.zeros((1, 1, 3, 9)).at[..., 0].set(vapour).at[..., 3].set(-1e-6)

    def repair(q):
        return conserving_positive(q, jnp.ones(3), 40.0,
                                   theta=jnp.full(q.shape[:-1], 290.0), exner=jnp.ones(3))

    fn = jax.jit(repair) if compiled else repair
    with pytest.raises(Exception, match="insufficient same-column vapour"):
        jax.block_until_ready(fn(tr))


def test_paid_deficit_gradient():
    from jax.test_util import check_grads
    tr = jnp.zeros((1, 1, 3, 9)).at[..., 0].set(0.01)
    tr = tr.at[..., 3].set(jnp.array([1e-5, -2e-5, -3e-5]))
    theta = jnp.full(tr.shape[:-1], 290.0)

    def loss(ice):
        q = tr.at[..., 3].set(ice)
        out, _, th = conserving_positive(q, jnp.array([1.2, 1.0, 0.7]), 40.0,
                                         theta=theta, exner=jnp.array([1.0, 0.9, 0.8]))
        return jnp.sum(th + out[..., 0])

    ice = tr[..., 3]
    grad = jax.jit(jax.grad(loss))(ice)
    assert bool(jnp.all(jnp.isfinite(grad))) and float(jnp.linalg.norm(grad)) > 0.0
    check_grads(loss, (ice,), order=1, modes=("fwd", "rev"), eps=1e-9, rtol=1e-5, atol=1e-5)


def test_closure_plot_requires_all_species(plot_mod, tmp_path):
    log = tmp_path / "closure.log"
    log.write_text("".join(
        f"{prefix}species={i} water_relative=1e-16 energy_relative=2e-16\n"
        for prefix in ("", "legacy_") for i in range(1, 6)))
    plot_mod.plot_closure_log(log, tmp_path)
    assert (tmp_path / "b6_closure.png").stat().st_size > 1000
    log.write_text("")
    with pytest.raises(ValueError, match="all five species"):
        plot_mod.plot_closure_log(log, tmp_path)


def test_subfloor_positive_species_inventory_is_preserved():
    """A positive inventory below the old denominator guard is still water."""
    tr = jnp.zeros((1, 1, 3, 9)).at[..., 0].set(0.01).at[..., 1].set(1e-40)
    out, _, _ = conserving_positive(tr, jnp.ones(3), 1.0,
                                    theta=jnp.full(tr.shape[:-1], 290.0), exner=jnp.ones(3))
    np.testing.assert_array_equal(out[..., 1], tr[..., 1])


@pytest.mark.parametrize("n_water", [0, 7])
def test_invalid_water_slot_layout_is_refused(n_water):
    tr = jnp.zeros((1, 1, 3, 9))
    with pytest.raises(ValueError, match="requires 1..6 water mass slots"):
        conserving_positive(tr, jnp.ones(3), 40.0, n_water,
                             theta=jnp.full(tr.shape[:-1], 290.0), exner=jnp.ones(3))
