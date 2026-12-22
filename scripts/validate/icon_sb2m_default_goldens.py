"""Capture the seven default Seifert–Beheng lanes from the code on PYTHONPATH.

Run this script with JAX_ENABLE_X64=1 and the pinned main's src, package
roots and checkout root on PYTHONPATH. Pass --out in the working checkout.
The pytest comparison imports this same case code with the branch on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from functools import wraps
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.forcing.scm import scm
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
from legoesm.atmosphere.physics.microphysics import integration
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.core.tracers import make_full_moisture_registry
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.vertical import create_sigma_coordinate

from legoesm import constants

ROOT = Path(__file__).resolve().parents[2]
MAIN_SHA = "1ec774874006e102c23d23d2e74576460fae23a2"
STEPS = 2
SCHEME = "seifert_beheng"
MICRO = MicrophysicsConfig(scheme=SCHEME)
PHYSICS = PhysicsConfig(
    radiation=RadiationConfig(scheme="none"),
    convection=ConvectionConfig(scheme="none"),
    turbulence=TurbulenceConfig(scheme="none"),
    microphysics=MICRO,
    gravity_wave_drag=GravityWaveDragConfig(scheme="none"),
)


def code_root():
    """Resolve provenance from imported model code, independent of the cwd."""
    return Path(subprocess.check_output(
        ["git", "-C", str(Path(integration.__file__).parent), "rev-parse", "--show-toplevel"],
        text=True,
    ).strip())


def code_sha():
    return subprocess.check_output(
        ["git", "-C", str(code_root()), "rev-parse", "HEAD"], text=True,
    ).strip()


def observe(fn, calls, select=lambda result: result):
    """Record the real call even inside a JIT or scan, preserving its API markers."""
    @wraps(fn)
    def wrapped(*args, **kwargs):
        result = fn(*args, **kwargs)
        jax.debug.callback(calls.append, select(result), ordered=True)
        return result

    return wrapped


def observe_factory(factory, calls):
    @wraps(factory)
    def wrapped(*args, **kwargs):
        return observe(factory(*args, **kwargs), calls)

    return wrapped


def seed_packed_rain(tracers, surface):
    """Rain and rain number from the existing NH, CRM and LES bridge tests."""
    slots = make_full_moisture_registry().names
    return (tracers.at[..., surface, slots.index("q_r")].set(1e-3)
            .at[..., surface, slots.index("N_r")].set(1e5))


def cube_state(grid, sigma, *, temperature, u, v):
    dims = ("face", "x", "y", "level")
    surface = (6, grid.n, grid.n)
    shape = (*surface, sigma.n_levels)

    def field(value, name, units, axes=dims):
        return Field(jnp.full(shape if axes == dims else surface, value, jnp.float32),
                     name=name, dims=axes, units=units)

    state = HydrostaticState(
        u=field(u, "u", "m/s"), v=field(v, "v", "m/s"),
        T=field(temperature, "T", "K"),
        p_s=field(constants.p_ref, "p_s", "Pa", dims[:-1]),
        phis=field(0.0, "phis", "m^2/s^2", dims[:-1]),
    )
    # The warm-rain bridge fixtures seed cloud and rain in the lower column.
    low = sigma.sigma_full > 0.7
    q_v = jnp.where(low, 1.10, 0.5) * saturation(state.T.data, sigma, state.p_s.data)
    rain = jnp.broadcast_to(jnp.where(low, 1e-3, 0.0), shape)
    return state._replace(tracers=moist_tracers(q_v, rain, rain, dims, state.T.data.dtype))


def saturation(temperature, sigma, p_s):
    from legoesm.thermo import saturation_mixing_ratio

    return saturation_mixing_ratio(temperature, sigma.pressure_at_full(p_s))


def moist_tracers(q_v, q_c, q_r, dims, dtype):
    initial = {"q_v": q_v, "q_c": q_c, "q_r": q_r, "N_r": jnp.where(q_r > 0, 1e5, 0.0)}
    zero = jnp.zeros_like(q_v)
    return {
        tracer.name: Field(jnp.asarray(initial.get(tracer.name, zero), dtype),
                           name=tracer.name, dims=dims, units=tracer.units)
        for tracer in make_full_moisture_registry().tracers
    }


def hydrostatic_cube():
    # Gridpoint path in test_all_physics_schemes.py, with the warm-rain inputs.
    grid, sigma = create_cubed_sphere(8), create_sigma_coordinate(10)
    state = cube_state(grid, sigma, temperature=300.0, u=10.0, v=3.0)
    dt = 300.0
    physics = make_physics(PHYSICS, "hydrostatic", dt=dt, surface_bulk_coeffs=None)
    calls = []
    memory = None
    for _ in range(STEPS):
        tendencies, memory = physics(state, grid, sigma, phys_state=memory)
        calls.append(tendencies)
        state = scm.apply_tendencies(state, tendencies, dt)
    return (state, memory), calls


def spectral_pe():
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig,
        SpectralPrimitiveEquationModel,
        isothermal_rest_state_spectral,
    )
    from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis_3d

    # Small spectral tracer grid and the warm-rain surface-precipitation case.
    grid = create_gaussian_grid(10, dealiasing="quadratic")
    sigma = create_sigma_coordinate(3, sigma_top=0.1)
    state = isothermal_rest_state_spectral(grid, sigma, perturbation_amplitude=0.0)
    sf = sigma.sigma_full
    temperature = jnp.broadcast_to(
        jnp.maximum(300.0 * jnp.clip(sf, 0.05, None) ** 0.19, 200.0),
        (grid.n_lat, grid.n_lon, sigma.n_levels),
    )
    low = sf > 0.7
    q_v = jnp.where(low, 1.10, 0.5) * saturation(temperature, sigma, jnp.asarray(constants.p_ref))
    rain = jnp.broadcast_to(jnp.where(low, 1e-3, 0.0), temperature.shape)
    state = state._replace(
        T_hat=state.T_hat.replace(data=sh_analysis_3d(grid, temperature)),
        tracers=moist_tracers(q_v, rain, rain, ("lat", "lon", "level"), temperature.dtype),
    )
    dt = 300.0
    calls = []
    physics = observe(integration.make_microphysics_physics(MICRO, "spectral_pe", dt), calls)
    model = SpectralPrimitiveEquationModel(grid, sigma, SpectralPEConfig())
    for _ in range(STEPS):
        state = model.step(state, dt, physics_fn=physics)
    return state, calls


def compiled_pipeline():
    from legoesm.driver.compiled_segments import build_segment_fn, pack_carry, pack_forcing
    from legoesm.driver.config import ExperimentConfig, GridConfig
    from legoesm.driver.physics_pipeline import build_physics_pipeline

    class Dynamics:
        # The fixed dynamics increment from test_compiled_segments.py.
        _state_type = HydrostaticState

        def step(self, state, dt):
            return state._replace(T=state.T.replace(data=state.T.data + dt / 86400.0))

    grid, sigma = create_cubed_sphere(4), create_sigma_coordinate(3)
    state = cube_state(grid, sigma, temperature=280.0, u=0.5, v=-0.5)
    config = ExperimentConfig(
        grid=GridConfig(grid_type="cubed_sphere", resolution=grid.n, nlev=sigma.n_levels,
                        vertical_coord="sigma"),
        microphysics=SCHEME, radiation="none", convection="none", turbulence="none",
        surface_bulk_scheme="none", diurnal_cycle=False,
    )
    pipeline = build_physics_pipeline(grid, sigma, config)
    calls = []
    run = build_segment_fn(
        model=Dynamics(), step_unified=observe(pipeline.build_step_unified(), calls,
                                              select=lambda result: result[0]),
        grid=grid, sigma_full=sigma.sigma_full, dsigma=sigma.dsigma, dt=600.0,
        rad_update_steps=1, microphysics=SCHEME, fix_moisture=False, fix_mass=False,
        fric_decay=jnp.ones_like(sigma.sigma_full), qv_smooth_coeff=0.0,
        lat=grid.lat, lon=grid.lon, start_day=0.0, pipeline=pipeline,
    )
    z2, z3 = jnp.zeros_like(state.p_s.data), jnp.zeros_like(state.T.data)
    carry = pack_carry(
        state, **{name: field.data for name, field in state.tracers.items()},
        held_dT_rad=z3, held_sw_net_sfc=z2, held_lw_net_sfc=z2,
        held_sw_up_toa=z2, held_lw_up_toa=z2, held_sw_down_toa=z2, step_index=0,
    )
    forcing = pack_forcing(jnp.full_like(z2, 300.0), z2, 1.0, 0.0,
                           jnp.ones(14), constants.S_0, z3, z2)
    # The compiled entry donates the carry. Its zero fields must own buffers.
    carry = jax.tree.map(lambda array: array.copy(), carry)
    return run(carry, STEPS, forcing), calls


def mpas_nh():
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig,
        MPASCompressibleEulerModel,
    )
    from legoesm.core.state import MPASNonHydrostaticState
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh

    # Use the public step and bridge. The pinned main's RCEMIP CLI does not
    # select Seifert–Beheng on MPAS, although its MPAS-NH bridge supports it.
    # The mesh, resting fields and surface moisture come from the bridge tests.
    nlev, dt = 8, 1.0
    with patch.dict(os.environ, {"LEGOESM_MESH_CACHE_DISABLE": "1"}):
        mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    height = create_height_coordinate(nlev, H=20_000.0)
    terrain = compute_terrain_metric(jnp.zeros(mesh.nCells), height)
    config = MPASCompressibleEulerConfig(nu_del2=1e4, n_acoustic_substeps=4, fix_mass=False)
    model = MPASCompressibleEulerModel(mesh, height, terrain, config)

    def zero_field(shape, name, dims, units):
        return Field(jnp.zeros(shape, jnp.float64), name=name, dims=dims, units=units)

    cells = (mesh.nCells, nlev)
    dims = ("nCells", "nlev")
    shape = (*cells, integration.min_tracer_slots(SCHEME))
    q = seed_packed_rain(jnp.zeros(shape, jnp.float64).at[..., -1, 0].set(0.01), -1)
    state = MPASNonHydrostaticState(
        u=zero_field((mesh.nEdges, nlev), "u", ("nEdges", "nlev"), "m/s"),
        w=zero_field((mesh.nCells, nlev + 1), "w", ("nCells", "nlev_half"), "m/s"),
        theta_prime=zero_field(cells, "theta_prime", dims, "K"),
        rho_prime=zero_field(cells, "rho_prime", dims, "kg/m^3"),
        phis=zero_field((mesh.nCells,), "phis", ("nCells",), "m^2/s^2"),
        tracers=Field(q, name="tracers", dims=(*dims, "tracer"), units="kg/kg"),
    )
    calls = []
    physics = observe(integration.make_microphysics_physics(MICRO, "mpas_nh", dt), calls)
    for _ in range(STEPS):
        state = model.step(state, dt, physics_fn=physics)
    return state, calls


def plane_crm(output):
    from scripts.run import run_rcemip_plane

    states, calls = [], []
    model_class = run_rcemip_plane.PlaneCompressibleEulerModel
    step = model_class.step
    started = False

    def seed_first_step(model, state, *args, **kwargs):
        nonlocal started
        if not started:
            rain = seed_packed_rain(state.tracers.data, -1)
            state = state._replace(tracers=state.tracers.replace(data=rain))
            started = True
        return step(model, state, *args, **kwargs)

    def record_checkpoint(directory, step, time, state, **kwargs):
        states.append((step, state))

    argv = ["run_rcemip_plane", "--nx", "4", "--ny", "4", "--nlev", "10",
            "--dx", "4000", "--dt", "1", "--steps", str(STEPS), "--semi-implicit",
            "--radiation", "none", "--precision", "float64", "--output", str(output),
            "--checkpoint-every", str(STEPS), "--microphysics", SCHEME]
    # The runner imports this public writer as a sibling script inside main().
    scripts = str(Path(run_rcemip_plane.__file__).parent)
    with patch.object(sys, "path", [scripts, *sys.path]):
        checkpoint = import_module("rce_checkpoint")
    with (
        patch.object(sys, "argv", argv),
        patch.object(sys, "path", sys.path.copy()),
        patch.object(checkpoint, "save", record_checkpoint),
        patch.object(model_class, "step", seed_first_step),
        patch.object(run_rcemip_plane, "make_microphysics_physics",
                     observe_factory(run_rcemip_plane.make_microphysics_physics, calls)),
    ):
        run_rcemip_plane.main()
    [(step, state)] = states
    assert step == STEPS
    return state, calls


def spectral_les(output):
    from scripts.run import run_rico_les

    states, calls = [], []
    build = run_rico_les.bx.build
    profiles = run_rico_les.bx.moist_profiles

    def build_with_rain(*args, **kwargs):
        grid, state, *rest = build(*args, **kwargs)
        return grid, state._replace(tracers=seed_packed_rain(state.tracers, 0)), *rest

    def record_profiles(state, *args, **kwargs):
        states.append(state)
        return profiles(state, *args, **kwargs)

    # RICO uses the BOMEX builder's fixed seeds (theta/u/v: 0/1/2).
    argv = ["run_rico_les", "--nx", "4", "--ny", "4", "--nz", "24", "--dt", "0.1",
            "--hours", str(STEPS * 0.1 / 3600), "--record-frames", "0",
            "--case-dir", str(code_root() / "data/les_cases/RICO"),
            "--output", str(output), "--microphysics", SCHEME]
    with (
        patch.object(sys, "argv", argv),
        patch.object(run_rico_les.bx, "build", build_with_rain),
        patch.object(run_rico_les.bx, "moist_profiles", record_profiles),
        patch.object(run_rico_les, "make_les_microphysics_fn",
                     observe_factory(run_rico_les.make_les_microphysics_fn, calls)),
    ):
        assert run_rico_les.main() == 0
    [state] = states
    return state, calls


def single_column():
    # The tropical microphysics swap case in test_scm.py.
    nlev = 20
    sigma = jnp.linspace(0.01, 1.0, nlev)
    z = -8.0e3 * jnp.log(jnp.maximum(sigma, 1e-3))
    calls = []
    with patch.object(scm, "make_physics", observe_factory(scm.make_physics, calls)):
        model = scm.SingleColumnModel.create(
            physics_config=PHYSICS, nlev=nlev, dt=600.0,
            T_profile=jnp.maximum(300.0 - 6.5e-3 * z, 200.0),
            q_v_profile=1.8e-2 * jnp.exp(-z / 3.0e3), latitude_deg=0.0,
        )
    tracers = dict(model.state.tracers)
    for name, value in (("q_r", 1e-3), ("N_r", 1e5)):
        field = tracers[name]
        tracers[name] = field.replace(data=field.data.at[..., -1].set(value))
    model.state = model.state._replace(tracers=tracers)
    for _ in range(STEPS):
        model.step()
    return (model.state, model.phys_state), calls


CASES = {
    "hydrostatic_cube": hydrostatic_cube,
    "spectral_pe": spectral_pe,
    "compiled_pipeline": compiled_pipeline,
    "mpas_nh": mpas_nh,
    "plane_crm": plane_crm,
    "spectral_les": spectral_les,
    "scm": single_column,
}
RUNNERS = ("plane_crm", "spectral_les")


def run_lane(lane):
    cpu = jax.devices("cpu")[0]
    previous_policy = get_policy()
    try:
        set_policy(PrecisionPolicy.fp32())
        with jax.default_device(cpu), jax.enable_x64(True):
            if lane in RUNNERS:
                with TemporaryDirectory(prefix="sb2m-default-", dir=ROOT) as output:
                    state, calls = CASES[lane](Path(output))
            else:
                state, calls = CASES[lane]()
            jax.effects_barrier()
            assert len(calls) >= STEPS, f"{lane} ran microphysics only {len(calls)} times"
            arrays = {
                f"{name}{jax.tree_util.keystr(path)}": np.asarray(leaf)
                for name, tree in (("tendencies", tuple(calls)), ("state", state))
                for path, leaf in jax.tree_util.tree_leaves_with_path(tree)
            }
            meta = dict(lane=lane, steps=STEPS, x64=jax.config.x64_enabled,
                        backend=cpu.platform, dtype=sorted({str(a.dtype) for a in arrays.values()}))
    finally:
        set_policy(previous_policy)
    return arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sha = code_sha()
    print(f"Golden code SHA {sha}", flush=True)
    if sha != MAIN_SHA:
        parser.error(f"capture requires {MAIN_SHA} on PYTHONPATH")
    archive = {}
    for lane in CASES:
        arrays, meta = run_lane(lane)
        for name, array in arrays.items():
            if np.isnan(array).any():
                raise ValueError(f"{lane}/{name} contains NaN")
            archive[f"{lane}/{name}"] = array
        archive[f"{lane}/meta"] = np.array(json.dumps(dict(meta, git_sha=sha)))
        print(f"{lane}: {len(arrays)} arrays", flush=True)
    np.savez_compressed(args.out, **archive)


if __name__ == "__main__":
    main()
