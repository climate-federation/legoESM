"""run_rce.py hands its water to the dynamics and leaves dry air alone (#3101)."""
import runpy
import sys

import jax.numpy as jnp
import pytest

from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
from legoesm.core.conservation import dry_surface_pressure
from legoesm.driver import component_factory
from tests.atmosphere.hydrostatic._rce_helpers import RUN_RCE


class _Done(Exception):
    pass


@pytest.mark.parametrize("grid_type,disc,res,dt,microphysics", [
    ("latlon", "latlon_cgrid", 8, 75, "none"),
    ("latlon", "latlon_cgrid", 8, 75, "morrison"),
    ("voronoi", "mpas", 2, 300, "none"),
    ("gaussian", "spectral", 10, 300, "none"),
])
def test_physics_keeps_transported_water_and_dry_mass(
        tmp_path, monkeypatch, float64, grid_type, disc, res, dt, microphysics):
    build = component_factory.create_atmosphere_dycore

    def watched(config, grid, sigma):
        model = build(config, grid, sigma)

        def means(state):
            """Area means of dry surface pressure and of column water, both [Pa]."""
            assert state.tracers, "the script keeps its water outside the model state"
            ps = (spectral_pe_to_grid(state, grid, sigma)["p_s"] if disc == "spectral"
                  else state.p_s.data)
            dry = dry_surface_pressure(ps, state.tracers, sigma)
            area = grid.grid_area / jnp.sum(grid.grid_area)
            return float(jnp.sum(dry * area)), float(jnp.sum((ps - dry) * area))

        class Watch:
            n, after = 0, None

            def __getattr__(self, name):
                return getattr(model, name)

            def step(self, state, dt):
                dry, water = means(state)
                if self.after:  # one physics step after the last dynamics step
                    assert dry == pytest.approx(self.after[0], rel=0, abs=1e-5)
                    assert water == pytest.approx(self.after[1], rel=0.03)
                    assert water != self.after[1]
                if self.n == 4:
                    raise _Done
                self.n += 1
                state = model.step(state, dt)
                if self.n == 2:  # stands for transport: the script must keep it
                    q = state.tracers["q_v"]
                    state = state._replace(
                        tracers={**state.tracers, "q_v": q.replace(data=0.9 * q.data)})
                self.after = means(state)
                return state

        return Watch()

    monkeypatch.setattr(component_factory, "create_atmosphere_dycore", watched)
    monkeypatch.setattr(sys, "argv", [
        str(RUN_RCE), "--grid-type", grid_type, "--discretization", disc,
        "--resolution", str(res), "--dt", str(dt), "--days", "1",
        "--microphysics", microphysics, "--output", str(tmp_path)])
    with pytest.raises(_Done):
        runpy.run_path(str(RUN_RCE), run_name="__main__")


def test_droplet_numbers_are_transported_per_mass(tmp_path, monkeypatch, float64):
    """The Morrison numbers ride the dynamics as counts per kg, and the
    scheme's per-volume rates change the count, not the ratio (#3101)."""
    from legoesm.atmosphere.physics.microphysics import morrison
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState

    numbers, rate, dt = ("N_c", "N_r", "N_i"), 1.0e-3, 75
    scheme = morrison.morrison_microphysics
    per_kg = {}   # the count profile the watched dynamics hands back

    def losing_numbers(T, q_v, hydro, p_full, p_half, rho, *args, **kwargs):
        # Only the number budget is under test: every count decays at `rate`.
        # Quadratic, so a number handed over in the wrong unit decays at another one.
        assert isinstance(hydro, HydrometeorState)
        due = {"N_c": per_kg["profile"] * rho, "N_r": per_kg["profile"] * rho,
               "N_i": per_kg["profile"]}
        return scheme(T, q_v, hydro, p_full, p_half, rho, *args, **kwargs)._replace(
            **{f"d{n}_dt": -rate * getattr(hydro, n) ** 2 / due[n] for n in numbers})

    monkeypatch.setattr(morrison, "morrison_microphysics", losing_numbers)
    build = component_factory.create_atmosphere_dycore

    def watched(config, grid, sigma):
        model = build(config, grid, sigma)
        shape = (*grid.grid_area.shape, sigma.sigma_full.size)
        per_kg["profile"] = 1.0e8 * (1.0 + sigma.sigma_full)
        profile = jnp.broadcast_to(per_kg["profile"], shape)

        def counts(state):
            """Area-integrated column count of each number tracer."""
            mass = sigma.layer_thickness_dp(state.p_s.data) * grid.grid_area[..., None]
            return [float(jnp.sum(mass * state.tracers[n].data)) for n in numbers]

        class Watch:
            after = None

            def __getattr__(self, name):
                return getattr(model, name)

            def step(self, state, dt_):
                if self.after:
                    assert counts(state) == pytest.approx(
                        [(1.0 - rate * dt) * c for c in self.after], rel=1e-12)
                    raise _Done
                state = model.step(state, dt_)
                # stands for transport: the script must keep what the core hands it
                state = state._replace(tracers={**state.tracers, **{
                    n: state.tracers[n].replace(data=profile) for n in numbers}})
                self.after = counts(state)
                return state

        return Watch()

    monkeypatch.setattr(component_factory, "create_atmosphere_dycore", watched)
    monkeypatch.setattr(sys, "argv", [
        str(RUN_RCE), "--resolution", "8", "--dt", str(dt), "--days", "1",
        "--microphysics", "morrison", "--output", str(tmp_path)])
    with pytest.raises(_Done):
        runpy.run_path(str(RUN_RCE), run_name="__main__")
