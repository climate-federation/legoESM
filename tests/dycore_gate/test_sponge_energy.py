"""The top sponge of the nonhydrostatic cores removes no energy.

The probes' decks barely move ``w`` in the sponge, so their energy gate cannot
see this sink.  Here ``w`` starts at 1 m/s through the depth, and the energy of
a run with the sponge is compared with the run without it.  The run is short:
over a long one the core's own damping of the sound waves this start excites
hides the sponge.  Energies are means of an upward and a downward run: the
truncation error of a core's vertical advection is linear in ``w`` and cancels,
what the sponge takes is quadratic and stays.
"""
from __future__ import annotations

import importlib

import jax
import jax.numpy as jnp
import pytest

from legoesm.core.sponge import w_sponge_step
from legoesm.thermo import density_temperature

from scripts.matrix import conservation_probes as cp

_GCM = "legoesm.atmosphere.dynamics.gcm."
CORES = {
    "nh_mpas": _GCM + "compressible_euler_mpas",
    "nh_spectral": _GCM + "spectral_nh",
    "nh_plane": "legoesm.atmosphere.dynamics.les.compressible_euler_plane",
}


def _with_w(state, z_half, H, sign):
    """1 m/s of vertical wind, zero at the ground and the lid."""
    w = sign * jnp.sin(jnp.pi * z_half / H)
    if hasattr(state, "w"):
        return state._replace(w=state.w.replace(
            data=jnp.broadcast_to(w, state.w.data.shape).astype(state.w.data.dtype)))
    # spectral: the n = 0 coefficient of a unit field is sqrt(4 pi)
    return state._replace(w_hat=state.w_hat.replace(
        data=state.w_hat.data.at[0].set(jnp.sqrt(4.0 * jnp.pi) * w)))


def _final_energy(name, monkeypatch, precision="fp64", steps=2, dt=0.1,
                  **patches):
    jax.clear_caches()      # the patched functions are traced into the step
    start, end = [], []

    def integrate(_name, *, model, state, diags, **deck):
        hc = model.height_coord
        if hasattr(model.config, "conserve_energy"):    # it would return the
            model.config = model.config._replace(       # sponge's loss itself
                conserve_energy=False)

        def energy(s):
            return float(diags(cp._cast(s, cp.PRECISIONS["fp64"]))[1])
        for sign in (1.0, -1.0):
            s = _with_w(state, hc.z_half, hc.H, sign)
            start.append(energy(s))
            for _ in range(steps):
                s = model.step(s, dt or deck["dt"])
            end.append(energy(s))
    module = importlib.import_module(CORES[name])
    with monkeypatch.context() as m:
        m.setattr(cp, "integrate", integrate)
        for attr, fn in patches.items():
            m.setattr(module, attr, fn)
        with cp._run_policy(precision):
            cp.PROBES[name]()
    return sum(end) / 2, sum(start) / 2


def _no_rate(z, *a):
    return jnp.zeros_like(z)


def _no_heat(w, theta, *a):
    return w_sponge_step(w, theta, *a)[0], jnp.zeros_like(theta)


@pytest.mark.parametrize("name", CORES)
def test_sponge_returns_what_it_damps(name, monkeypatch):
    assert jax.config.jax_enable_x64
    none, start = _final_energy(
        name, monkeypatch, w_sponge_rate=_no_rate)
    sink, _ = _final_energy(name, monkeypatch, w_sponge_step=_no_heat)
    twice, _ = _final_energy(
        name, monkeypatch,
        w_sponge_step=lambda w, theta, *a: (
            w_sponge_step(w, theta, *a)[0], 2.0 * w_sponge_step(w, theta, *a)[1]))
    closed, _ = _final_energy(name, monkeypatch)
    print(f"{name}: energy lost to the sponge {(none - sink) / start:.3e}, "
          f"with the heat returned {(none - closed) / start:.3e} (relative)")
    assert none - sink > 1.0e-12 * start        # the sponge does damp
    assert abs(none - closed) < 0.02 * (none - sink)
    assert twice - none > 0.9 * (none - sink)   # too much heat would show


@pytest.mark.parametrize("name", CORES)
def test_fp32_loses_no_sponge_heat(name, monkeypatch):
    """Twenty steps of the deck, all in fp32: many increments of the heating are
    below one fp32 ulp of theta'.  What the sponge changes in the energy is what
    it changes in fp64 (not zero: the damped flow drifts a little otherwise)."""
    def change(precision, **patches):
        run = dict(precision=precision, steps=20, dt=None)
        with_sponge, start = _final_energy(name, monkeypatch, **run, **patches)
        without, _ = _final_energy(name, monkeypatch, **run,
                                   w_sponge_rate=_no_rate)
        return (without - with_sponge) / start
    heat = change("fp64", w_sponge_step=_no_heat) - change("fp64")
    lost = change("fp32") - change("fp64")
    print(f"{name}: heat {heat:.3e} of the total energy, lost in fp32 {lost:.1e}")
    assert heat > 0.0 and abs(lost) < 0.02 * heat


@pytest.mark.parametrize("name", CORES)
def test_sponge_heats_only_what_an_fp32_state_loses(name, monkeypatch):
    """An fp32 state on an fp64 grid is stepped in fp64 and stored in fp32.  A
    sponge too weak to change the stored wind may not heat."""
    held = {}
    monkeypatch.setattr(cp, "integrate", lambda _, **kw: held.update(kw))
    cp.PROBES[name]()
    model, hc = held["model"], held["model"].height_coord
    state = _with_w(held["state"], hc.z_half, hc.H, 10.0)
    state = cp._cast(state, cp.PRECISIONS["fp32"])
    module, dt = importlib.import_module(CORES[name]), 0.1
    out = []
    for rate_dt in (0.0, 1.0e-8, 1.0e-3):
        jax.clear_caches()
        monkeypatch.setattr(module, "w_sponge_rate", lambda z, *a: jnp.where(
            z > 0.0, rate_dt / dt, 0.0))
        out.append(jax.tree.leaves(model.step(state, dt)))
    off, weak, strong = out
    assert all(x.dtype in cp.PRECISIONS["fp32"] for x in weak)
    assert all(jnp.array_equal(x, y) for x, y in zip(off, weak, strict=True))
    assert not all(jnp.array_equal(x, y) for x, y in zip(off, strong, strict=True))


@pytest.mark.parametrize("q_v", [0.0, 0.02])
def test_spectral_sponge_returns_the_heat_its_band_cuts(q_v, monkeypatch):
    """``w`` with small-scale horizontal structure heats in waves beyond the
    active band; their energy comes back too, in dry and in moist air (energy
    ``c_v T_rho``), and the wind at the ground, a boundary condition, is left
    alone by a sponge that reaches it.  300 m/s, so that the heat stands clear
    of the round-off of the total energy."""
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d

    module = importlib.import_module(CORES["nh_spectral"])
    held, heat = {}, []
    monkeypatch.setattr(cp, "integrate", lambda _, **kw: held.update(kw))
    cp.PROBES["nh_spectral"]()
    model, state = held["model"], held["state"]
    grid, hc = model.grid, model.height_coord
    model.config = model.config._replace(
        sponge_width=2.0 * hc.H, water_vapour_slot=0, condensate_slots=())

    def recording(*args):
        out = w_sponge_step(*args)
        heat.append(out[1])
        return out
    monkeypatch.setattr(module, "w_sponge_step", recording)

    def energy(s):
        theta_p, jrho_p, w = (sh_synthesis_3d(grid, x.data) for x in (
            s.theta_prime_hat, s.jrho_prime_hat, s.w_hat))
        jac = model.terrain_metric.jacobian
        rho = hc.rho_ref + jrho_p / jac[..., None]
        q = sh_synthesis_3d(grid, s.tracers_hat.data[..., 0]) / (
            jac[..., None] * rho)
        theta_rho = density_temperature(hc.theta_ref + theta_p, q, 0.0)
        still = jnp.zeros_like(theta_p)
        return float(cp._nh_energy(
            still, still, w, theta_rho - hc.theta_ref, rho - hc.rho_ref, hc, jac,
            grid.grid_area, 1))
    w = 300.0 * jnp.cos(0.4 * jnp.pi * hc.z_half / hc.H) * jax.random.normal(
        jax.random.PRNGKey(0), (grid.n_lat, grid.n_lon, 1))
    w = w.at[..., 0].set(0.0)
    jrho = (model.terrain_metric.jacobian[..., None] * hc.rho_ref
            + sh_synthesis_3d(grid, state.jrho_prime_hat.data))
    before = model._apply_state_truncation(state._replace(
        w_hat=state.w_hat.replace(data=sh_analysis_3d(grid, w)),
        tracers_hat=state.tracers_hat.replace(
            data=sh_analysis_3d(grid, q_v * jrho)[..., None])))
    after = model._damp_w(before, 20.0, before.w_hat.data.dtype)
    assert jnp.all(after.w_hat.data[:, -1] == before.w_hat.data[:, -1])
    assert jnp.any(before.w_hat.data[:, -1] != 0.0)

    def with_theta(theta_hat):
        return after._replace(theta_prime_hat=before.theta_prime_hat.replace(
            data=theta_hat))
    cold = before.theta_prime_hat.data
    taken = energy(before) - energy(with_theta(cold))
    cut = energy(model._apply_state_truncation(
        with_theta(cold + sh_analysis_3d(grid, heat[0]))))
    print(f"q_v {q_v}: of the energy taken the cut heat misses "
          f"{(energy(before) - cut) / taken:.2e}, the returned heat "
          f"{(energy(before) - energy(after)) / taken:.2e}")
    assert energy(before) - cut > 1.0e-6 * taken
    assert abs(energy(before) - energy(after)) < 1.0e-9 * taken
