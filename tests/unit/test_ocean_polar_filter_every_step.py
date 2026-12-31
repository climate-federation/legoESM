"""Every way to step the lat-lon ocean filters the polar currents exactly once a step.

``model._step_impl`` stops before the polar filter; ``model.step`` and the band step go on to it.
The single-device JRA55 scans of ``run_omip.py`` and the functional coupled step called
``_step_impl``, so the filter their configuration asks for never ran.  The filter's calls are counted
while the compiled step runs, so a path that filters twice fails as well.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_THIS = Path(__file__).resolve()
N_LAT, N_LON, DT, N_STEPS, K_HI = 32, 64, 600.0, 3, 20


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_pf_{name}", _THIS.parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _fp64():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    saved, x64 = get_policy(), jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(saved)
    jax.config.update("jax_enable_x64", x64)


@pytest.fixture
def calls(monkeypatch):
    return _count_filter(monkeypatch.setattr)


def _count_filter(setattr_):
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel as M
    log, inner = [], M._apply_polar_filter

    def counted(self, state, dt, **kw):
        jax.debug.callback(lambda _: log.append(1), state.eta.data[0, 0])
        return inner(self, state, dt, **kw)
    setattr_(M, "_apply_polar_filter", counted)
    return log


def _case(tmp_path, on=True):
    """Tiny global ocean of the driver with a wave of the grid scale in the currents of the top row."""
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import replace_land_mask
    h = _load("test_run_omip_jra55_dispatch")
    tmp_path.mkdir(exist_ok=True)
    cache = h._make_synthetic_cache(tmp_path, n_lat=N_LAT, n_lon=N_LON, n_records=64)
    grid, z, _, base, _ = h._make_tiny_latlon_setup(n_lat=N_LAT, n_lon=N_LON)
    model = LatLonCGridOceanModel(base.grid, z, base.config.replace_flat(
        use_polar_filter=on, polar_filter_cutoff_lat_deg=60.0))
    T, S = h._make_woa_like_targets(grid, nlev=4)
    state = h.run_omip._init_rest_state("latlon", grid, z, H_max=1000.0)
    land = np.array(state.land_mask.data)
    land[-1] = 1.0
    state = replace_land_mask(state, jnp.asarray(land))
    wave = 0.05 * np.cos(2 * np.pi * K_HI * np.arange(N_LON + 1) / N_LON)
    u = np.array(state.u.data)
    u[-1, :, 0] += wave * np.asarray(state.u_mask.data)[-1]
    assert np.abs(u[-1]).max() > 0.04                       # the row is water
    state = state._replace(u=state.u.replace(data=jnp.asarray(u)))
    js = h.run_omip._setup_jra55_forcing_state(
        h._argparse_namespace(jra55_cache=str(cache)), grid, "latlon", z_coord=z, T_woa=T, S_woa=S)
    model.prime_step_caches(state)
    return h.run_omip, model, state, js


def _block(run_omip, model, state, js, **kw):
    atm, runoff = run_omip._preload_jra55_forcing_block(0, N_STEPS, DT, js)
    return run_omip._build_jra55_block_fn(model, js, DT, **kw), atm, runoff


def _high(state):
    """Amplitude of the grid-scale wave in the currents of the top row."""
    return np.abs(np.fft.rfft(np.asarray(state.u.data)[-1, :N_LON, 0]))[K_HI] * 2 / N_LON


def _run_step(tmp_path):
    _, model, state, _ = _case(tmp_path)
    for _ in range(N_STEPS):
        state = model.step(state, DT)
    return state


def _run_block(tmp_path):
    case = _case(tmp_path)
    fn, atm, runoff = _block(*case)
    return fn(case[2], atm, runoff, jnp.int32(0))


def _run_block_interp(tmp_path):
    run_omip, model, state, js = _case(tmp_path)
    raw, runoff, meta = run_omip._preload_jra55_raw_records(0, N_STEPS, DT, js)
    return run_omip._build_jra55_block_fn_interp(model, js, DT)(N_STEPS)(
        state, raw, runoff, meta["record_days"], jnp.float64(meta["block_start_day"]),
        jnp.float64(meta["block_start_day_forcing"]))


def _run_functional(tmp_path):
    from legoesm.core.state import HydrostaticState
    from legoesm.coupler.functional_rollout import (
        CoupledFunctionalCarry, integrate_coupled_functional, make_coupled_functional_step)
    from legoesm.grids.vertical import create_sigma_coordinate
    _, model, state, _ = _case(tmp_path)
    shape = (N_LAT, N_LON, 5)
    atm = HydrostaticState(
        u=jnp.full(shape, 6.0), v=jnp.full(shape, 3.0), T=jnp.full(shape, 285.0),
        p_s=jnp.full(shape[:2], 1.0e5), phis=jnp.zeros(shape[:2]))
    step = make_coupled_functional_step(
        atm_step_fn=lambda s, _dt: s, sigma=create_sigma_coordinate(n_levels=5),
        atm_dt=N_STEPS * DT, n_atm_substeps=1, ocean_model=model, ocean_dt=DT)
    return integrate_coupled_functional(
        CoupledFunctionalCarry(atm_state=atm, ocean_state=state, q_v=jnp.full(shape, 0.008)),
        step, n_segments=1, checkpoint=False).ocean_state


@pytest.mark.parametrize("run", [_run_step, _run_block, _run_block_interp, _run_functional])
def test_filters_once_a_step(run, calls, tmp_path):
    out = run(tmp_path)
    jax.effects_barrier()
    assert len(calls) == N_STEPS
    assert _high(out) < 1e-10


@pytest.mark.parametrize("option", [{"outer_integrator": "ab2"}, {"freeze_floor": True}])
def test_functional_step_refuses_what_it_would_leave_out(option):
    from types import SimpleNamespace
    from legoesm.coupler.functional_rollout import make_coupled_functional_step
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.ocean.state import LatLonCGridOceanConfig
    model = SimpleNamespace(config=LatLonCGridOceanConfig.from_flat(**option), grid=None)
    with pytest.raises(ValueError, match="forward_euler"):
        make_coupled_functional_step(
            atm_step_fn=lambda s, _dt: s, sigma=create_sigma_coordinate(n_levels=5),
            atm_dt=DT, n_atm_substeps=1, ocean_model=model, ocean_dt=DT)


def _worker(tmp_dir):
    """Two devices against one, with the filter; and that the filter is what they agree on."""
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.ocean.dynamics.sharded_ocean_step import (
        gather_state_latlon, make_sharded_ocean_step, shard_forcing_stack_latlon, shard_state_latlon)
    from legoesm.parallel.mesh import create_latlon_mesh
    set_policy(PrecisionPolicy.fp64())
    calls = _count_filter(setattr)
    case = _case(Path(tmp_dir))
    fn, atm, runoff = _block(*case)
    one = fn(case[2], atm, runoff, jnp.int32(0))
    jax.effects_barrier()
    assert len(calls) == N_STEPS, len(calls)
    mesh = create_latlon_mesh(n_devices=2).mesh
    step = make_sharded_ocean_step(case[1], mesh)
    fn2, _, _ = _block(*case, spmd_step=step)
    calls.clear()
    two = gather_state_latlon(fn2(
        shard_state_latlon(case[2], mesh), shard_forcing_stack_latlon(atm, mesh),
        shard_forcing_stack_latlon(runoff, mesh), jnp.int32(0), aux=getattr(step, "aux", None)),
        mesh, to_host=True)
    jax.effects_barrier()
    assert len(calls) == 2 * N_STEPS, len(calls)            # once a step on each device
    off = _case(Path(tmp_dir) / "off", on=False)
    unfiltered = _block(*off)[0](off[2], atm, runoff, jnp.int32(0))
    for name in ("u", "v", "eta", "T", "S"):
        a, b, c = (np.asarray(getattr(s, name).data) for s in (one, two, unfiltered))
        print("DIFF", name, np.abs(a - b).max(), "without the filter", np.abs(a - c).max())
        assert np.abs(a - b).max() < 1e-10 * max(1.0, np.abs(a).max()), name
    assert np.abs(np.asarray(one.u.data) - np.asarray(unfiltered.u.data)).max() > 1e-3
    print("ONE_AND_TWO_AGREE")


def test_one_device_gives_the_run_of_two(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    code = (f"import sys; sys.path.insert(0, {str(_THIS.parent)!r}); "
            f"import {_THIS.stem} as t; t._worker({str(tmp_path)!r})")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=1500)
    assert "ONE_AND_TWO_AGREE" in r.stdout, r.stdout[-3000:] + "\n" + r.stderr[-5000:]
