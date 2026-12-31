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
from legoesm.grids.gaussian import sh_synthesis_3d
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from tests.atmosphere.nonhydrostatic.unit import test_spectral_nh_sound_damping as sound
from tests.atmosphere.nonhydrostatic.unit.test_spectral_nh_full_split_2823 import probe


@pytest.fixture(params=["centred", "upwind3", "noheat"])
def variant(request, monkeypatch):
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    jax.clear_caches()
    calls = []
    if request.param == "noheat":
        def missing_heat(upwind, exner, rho, J, dz):
            calls.append(True)
            return jnp.zeros_like(rho)
        monkeypatch.setattr(nh, "_theta_upwind_heating", missing_heat)
    print("PROVENANCE", subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), request.param,
        nh.__file__, "fp64")
    try:
        yield request.param
        if request.param == "noheat":
            assert calls, "the missing-heat ablation was never traced"
    finally:
        jax.clear_caches()
        set_policy(previous)


@pytest.mark.parametrize("damping", [0.1, 0.0])
def test_measure_sound_boundary(variant, damping):
    transport = "centred" if variant == "centred" else "upwind3"
    core, cfg, crossing, fields, log_size = sound._vertical_wave_experiment(
        damping, transport=transport)
    assert cfg.theta_vertical_transport == transport
    assert cfg.sound_damping == damping
    assert not cfg.fix_mass
    initial_size = float(log_size(fields))
    print("CONFIG", json.dumps(cfg._asdict()))

    @jax.jit
    def history(courant):
        def advance(f, _):
            _, div, wn, theta, flux = sound._substep(core, cfg, f, courant * crossing)
            rho = f[3] + jnp.diff(flux[2], axis=-1) / core.hc.dz
            out = (div, wn, theta, rho)
            return out, log_size(out)
        return jax.lax.scan(advance, fields, None, length=2000)[1]

    def stable(courant):
        sizes = np.asarray(history(courant))
        return bool(np.isfinite(sizes).all()
                    and sizes.max() - initial_size <= np.log(1000.0))

    lo = 0.1
    assert stable(lo)
    hi = lo
    for candidate in np.arange(0.2, 1.21, 0.1):
        hi = float(candidate)
        if not stable(hi):
            break
        lo = hi
    else:
        pytest.fail("no unstable endpoint in the pre-registered scan")
    while hi - lo > 1e-4:
        mid = (lo + hi) / 2
        if stable(mid):
            lo = mid
        else:
            hi = mid

    model = nh.SpectralCompressibleEulerModel(core.grid, core.hc, core.tm, cfg)
    limit = model._sound_substep_max
    unsafe = np.asarray(history(1.05 * (np.sqrt(1 + damping ** 2) - damping)))
    nonfinite = np.flatnonzero(~np.isfinite(unsafe))
    print("SOUND", json.dumps(dict(
        variant=variant, damping=damping, courant_bracket=[lo, hi],
        seconds_bracket=[lo * crossing, hi * crossing], guard_seconds=limit,
        initial_log_size=initial_size, horizon=2000, growth_20=unsafe[:20].tolist(),
        first_nonfinite=int(nonfinite[0] + 1) if nonfinite.size else None)))
    if damping > 0:
        assert np.isfinite(limit) and limit > 0
        safe = np.asarray(history(0.999 * limit / crossing))
        assert np.isfinite(safe).all() and safe[-1] < initial_size
        assert stable(0.999 * limit / crossing), (variant, limit, lo * crossing)
    else:
        assert limit == float("inf")   # existing contract: filter disabled



@pytest.mark.parametrize("semi_implicit", [False, True])
def test_measure_balanced_energy(variant, semi_implicit):
    transport = "centred" if variant == "centred" else "upwind3"
    for integrator in ("ssp_rk3", "ws_rk3"):
        core = probe.Spectral(argparse.Namespace(
            size=10, nlev=10, u0=20.0, ic="balanced", noise=0.0,
            set=[f"outer_integrator={integrator}",
                 f"semi_implicit_acoustic={semi_implicit}",
                 f"theta_vertical_transport={transport}",
                 "n_acoustic_substeps=12", "fix_mass=False", "sound_damping=0.0"]))
        assert core.config.theta_vertical_transport == transport
        assert core.config.outer_integrator == integrator
        assert core.config.n_acoustic_substeps == 12
        assert core.config.semi_implicit_acoustic == semi_implicit
        assert core.config.sound_damping == 0 and not core.config.fix_mass
        print("CONFIG", json.dumps(core.config._asdict()))
        @jax.jit
        def sample(s):
            data = core.sample(s)
            w = sh_synthesis_3d(core.grid, s.w_hat.data)
            rho = core.hc.rho_ref + sh_synthesis_3d(core.grid, s.jrho_prime_hat.data)
            mass = core.grid.grid_area[..., None] * core.hc.dz * rho
            # Difference between interface-averaged KE and KE of averaged w.
            correction = jnp.sum(0.125 * mass * jnp.diff(w, axis=-1) ** 2)
            return {**data, "E_interface": data["E"] + correction}

        e0 = float(sample(core.state0)["E"])
        ei0 = float(sample(core.state0)["E_interface"])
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
                dt=dt, elapsed=dt, rate=(e - e0) / dt / area,
                interface_rate=(float(sample(state)["E_interface"]) - ei0) / dt / area,
                ulp_rate=float(np.spacing(e0)) / dt / area)))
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
                        interface_rate=(float(data["E_interface"]) - ei0) / elapsed / area,
                        mass_residual=mass, wmax=float(data["wmax"]))))
                    assert abs(mass) < 1e-12


def test_returned_heat_closes_its_energy_budget_and_reaches_the_update():
    """Dry upwind work + local heat = 0 to float64 round-off, with no fixer.

    Checking the update's actual increment also catches a calculated but unused
    heat return. The finite-step nonlinear total-energy error is separate.
    """
    from legoesm import constants
    from tests.atmosphere.nonhydrostatic.unit import test_spectral_nh_theta_transport as theta_test

    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        theta, omega, rho, J = theta_test._random_column(6)
        hc, cfg, dt = theta_test._Heights(), theta_test.UP, 2.0
        flux = jnp.pad(0.5 * (rho[..., :-1] + rho[..., 1:]) * omega[..., 1:-1],
                       ((0, 0), (0, 0), (1, 1)))
        rho_new = rho + dt * jnp.diff(flux, axis=-1) / (J[..., None] * hc.dz)
        full = nh._theta_interface_flux(theta, flux, cfg.theta_coef_3rd_order, hc, cfg)
        central = nh._theta_interface_flux(theta, flux, 0.0, hc, cfg)
        upwind = full - central
        pi = nh._exner(rho_new * theta)
        heat = nh._theta_upwind_heating(upwind, pi, rho_new, J, hc.dz)
        # Independently sum the energy divergence by parts (top-first indexing).
        work = constants.c_pd * jnp.sum(
            upwind[..., 1:-1] * (pi[..., 1:] - pi[..., :-1]), axis=-1)
        returned = jnp.sum(constants.c_pd * pi * rho_new * J[..., None] * hc.dz * heat,
                           axis=-1)
        scale = float(jnp.abs(work).max())
        assert float(jnp.abs(work).min()) > 1.0
        residual = float(jnp.abs(work + returned).max())
        np.testing.assert_allclose(work + returned, 0.0,
                                   atol=32 * np.finfo(float).eps * scale)
        raw = theta - dt * (jnp.diff(full, axis=-1)
                            + theta * jnp.diff(flux, axis=-1)) / (hc.dz * J[..., None] * rho_new)
        actual = nh._theta_vertical_update(theta, theta, omega, flux, rho_new,
                                            dt, hc, J, cfg)
        expected = dt * heat
        assert float(jnp.abs(expected).max()) > 1e-4
        np.testing.assert_allclose(actual - raw, expected, rtol=0,
                                   atol=8 * np.finfo(float).eps * float(jnp.abs(theta).max()))
        print("HEAT_BUDGET W/m2: work max", scale, "residual", residual,
              "relative", residual / scale)
    finally:
        set_policy(previous)


def test_plot_transport_measurements(tmp_path):
    """Exercise the log reader and plotter without re-running a model."""
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[4] / "scripts/plot/plot_nh_transport_limits_3516.py"
    spec = importlib.util.spec_from_file_location("plot_transport_3516", script)
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    rows = [dict(variant=v, damping=d, seconds_bracket=[5.5, 5.6], guard_seconds=5.1,
                 initial_log_size=0.0, growth_20=[1.0, 2.0], first_nonfinite=18)
            for v in ("centred", "upwind3", "noheat") for d in (0.0, 0.1)]
    log = tmp_path / "synthetic.log"
    log.write_text("\n".join("SOUND " + json.dumps(r) for r in rows))
    records = plot.read_records([log])
    assert len(records["SOUND"]) == 6 and not records["ENERGY"]
    plot.main(["--logs", str(log), "--out", str(tmp_path / "figure.png"),
               "--title", "Synthetic plot smoke test, six records"])
    assert (tmp_path / "figure.png").stat().st_size > 10000
