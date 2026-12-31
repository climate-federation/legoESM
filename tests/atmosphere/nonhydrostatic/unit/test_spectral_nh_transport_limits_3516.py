"""Controlled measurements for PR 3516; see transport_3516_plan.md.

The missing-heat variant is a test-only ablation, never a production switch.
Run with -s to retain the measured brackets and energy rates in worker logs.
"""
import argparse
import json
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import spectral_nh as nh
from legoesm.atmosphere.dynamics.shared.sound_filter import reference_sound_speed
from legoesm.core.precision import PrecisionPolicy, set_policy
from tests.atmosphere.nonhydrostatic.unit import test_spectral_nh_sound_damping as sound
from tests.atmosphere.nonhydrostatic.unit.test_spectral_nh_full_split_2823 import probe


@pytest.fixture(params=["centred", "upwind3", "noheat"])
def variant(request, monkeypatch):
    set_policy(PrecisionPolicy.fp64())
    if request.param == "noheat":
        monkeypatch.setattr(nh, "_theta_upwind_heating",
                            lambda upwind, exner, rho, J, dz: jnp.zeros_like(rho))
    print("PROVENANCE", subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), request.param,
        "fp64, fix_mass=False, no energy fixer")
    return request.param


@pytest.mark.parametrize("damping", [0.1, 0.0])
def test_measure_sound_boundary(variant, damping):
    transport = "centred" if variant == "centred" else "upwind3"
    core, cfg = sound._rest(sound_damping=damping,
                            theta_vertical_transport=transport)
    hc = core.hc
    c = float(reference_sound_speed(hc).mean())
    crossing = float(hc.dz[0]) / c
    nlev = hc.n_levels
    k = np.arange(1, nlev)
    rho_h = 0.5 * np.asarray(hc.rho_ref[1:] + hc.rho_ref[:-1])
    w0 = 1e-3 * (-1.0) ** k * np.sin(np.pi * k / nlev) / np.sqrt(rho_h)
    shape = (core.grid.n_lat, core.grid.n_lon)
    w = jnp.pad(jnp.broadcast_to(w0, (*shape, nlev - 1)), ((0, 0), (0, 0), (1, 1)))
    zero = jnp.zeros((*shape, nlev))
    fields = (jnp.zeros((core.grid.n_sh, nlev), complex), w, zero, zero)

    @jax.jit
    def history(courant):
        def advance(f, _):
            _, div, wn, theta, flux = sound._substep(core, cfg, f, courant * crossing)
            rho = f[3] + jnp.diff(flux[2], axis=-1) / hc.dz
            p = nh.constants.c_pd * hc.theta_ref * nh.compute_exner_perturbation(
                rho, theta, hc) / c
            size = jnp.log(jnp.sqrt(
                (hc.rho_ref * p ** 2).sum(-1)
                + (rho_h * wn[..., 1:-1] ** 2).sum(-1)).mean())
            return (div, wn, theta, rho), size
        return jax.lax.scan(advance, fields, None, length=200)[1]

    def stable(courant):
        sizes = np.asarray(history(courant))
        return bool(np.isfinite(sizes).all() and sizes[-1] - sizes[0] <= 1.0)

    lo, hi = 0.8, 1.1
    assert stable(lo) and not stable(hi)
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2
        if stable(mid):
            lo = mid
        else:
            hi = mid
    model = nh.SpectralCompressibleEulerModel(core.grid, hc, core.tm, cfg)
    limit = model._sound_substep_max
    unsafe = np.asarray(history(1.05 * (np.sqrt(1 + damping ** 2) - damping)))
    nonfinite = np.flatnonzero(~np.isfinite(unsafe))
    print("SOUND", json.dumps(dict(
        variant=variant, damping=damping, courant_bracket=[lo, hi],
        seconds_bracket=[lo * crossing, hi * crossing], guard_seconds=limit,
        growth_20=unsafe[:20].tolist(),
        first_nonfinite=int(nonfinite[0] + 1) if nonfinite.size else None)))
    if np.isfinite(limit):
        assert stable(0.999 * limit / crossing), (variant, limit, lo * crossing)


@pytest.mark.parametrize("semi_implicit", [False, True])
def test_measure_balanced_energy(variant, semi_implicit):
    transport = "centred" if variant == "centred" else "upwind3"
    for integrator in ("ssp_rk3", "ws_rk3"):
        core = probe.Spectral(argparse.Namespace(
            size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0,
            set=[f"outer_integrator={integrator}",
                 f"semi_implicit_acoustic={semi_implicit}",
                 f"theta_vertical_transport={transport}",
                 "n_acoustic_substeps=12", "fix_mass=False"]))
        sample = jax.jit(core.sample)
        e0 = float(sample(core.state0)["E"])
        m0 = float(core.model.compute_dry_mass(core.state0))
        area = float(jnp.sum(core.grid.grid_area))
        for dt in (5.0, 2.5):
            @jax.jit
            def segment(state):
                def advance(s, _):
                    return core.model.step(s, dt), None
                return jax.lax.scan(advance, state, None, length=round(600 / dt))[0]

            state = core.model.step(core.state0, dt)
            e = float(sample(state)["E"])
            print("ENERGY", json.dumps(dict(
                variant=variant, implicit=semi_implicit, integrator=integrator,
                dt=dt, elapsed=dt, rate=(e - e0) / dt / area)))
            state = core.state0
            for i in range(12 if dt == 5 else 1):
                state = segment(state)
                data = sample(state)
                assert all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves(state))
                if i in (0, 11):
                    elapsed = (i + 1) * 600
                    mass = float(core.model.compute_dry_mass(state)) / m0 - 1
                    print("ENERGY", json.dumps(dict(
                        variant=variant, implicit=semi_implicit, integrator=integrator,
                        dt=dt, elapsed=elapsed, rate=(float(data["E"]) - e0) / elapsed / area,
                        mass_residual=mass, wmax=float(data["wmax"]))))
                    assert abs(mass) < 1e-12
