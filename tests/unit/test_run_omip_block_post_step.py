"""The single-device JRA55 block scan must finish every step like ``model.step``.

The scan body calls ``model._step_impl`` directly, which never applies the
polar filter; before the fix the configured filter silently never ran on the
production single-device JRA55 path, and the uncapped 1-degree run blew up at
89.5N within 15 steps.  These tests run the real block builder with the filter
on and check that (a) zonal wavenumbers above the per-latitude cap are removed
from the poleward rows and (b) the filter adds no volume, heat or salt there.
Both fail on the old block (no filter in the scan body).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

xr = pytest.importorskip("xarray")
zarr = pytest.importorskip("zarr")

_DAY23 = Path(__file__).resolve().parent / "test_run_omip_jra55_dispatch.py"
_spec = importlib.util.spec_from_file_location("_day23_poststep", _DAY23)
_day23 = importlib.util.module_from_spec(_spec)
sys.modules["_day23_poststep"] = _day23
_spec.loader.exec_module(_day23)

run_omip = _day23.run_omip

jax.config.update("jax_enable_x64", True)

N_LAT, N_LON, DT = 32, 64, 600.0
K_HI = 20


@pytest.fixture(autouse=True)
def _fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    saved = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(saved)


def _setup(tmp_path, use_polar_filter):
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    cache = _day23._make_synthetic_cache(tmp_path, n_lat=N_LAT, n_lon=N_LON,
                                         n_records=64)
    grid, z_coord, _, model, _ = _day23._make_tiny_latlon_setup(n_lat=N_LAT,
                                                                n_lon=N_LON)
    cfg = model.config.replace_flat(use_polar_filter=use_polar_filter,
                                    polar_filter_cutoff_lat_deg=60.0)
    model = LatLonCGridOceanModel(model.grid, z_coord, cfg)
    T_woa, S_woa = _day23._make_woa_like_targets(grid, nlev=4)
    state = run_omip._init_rest_state("latlon", grid, z_coord, H_max=1000.0)
    from legoesm.ocean.init_latlon_cgrid import replace_land_mask
    land = np.array(state.land_mask.data)
    land[-1, :] = 1.0                                   # fully wet top row
    state = replace_land_mask(state, jnp.asarray(land))
    js = run_omip._setup_jra55_forcing_state(
        _day23._argparse_namespace(jra55_cache=str(cache)), grid, "latlon",
        z_coord=z_coord, T_woa=T_woa, S_woa=S_woa)
    # Isolate the post-step projections: nothing after the dynamics may touch
    # the fields the budget reads.
    js["enable_sss_restoring"] = False
    js["enable_freeze_cap"] = False
    js["enable_sponge"] = False
    lon = np.arange(N_LON)
    wave = np.cos(2 * np.pi * K_HI * lon / N_LON)
    T = np.array(state.T.data)
    u = np.array(state.u.data)
    T[-1, :, 0] += wave
    u[-1, :N_LON, 0] += 0.05 * wave
    u[:, N_LON] = u[:, 0]
    state = state._replace(T=state.T.replace(data=jnp.asarray(T)),
                           u=state.u.replace(data=jnp.asarray(u)))
    return model, state, js, z_coord


def _one_block_step(model, state, js):
    block_fn = run_omip._build_jra55_block_fn(model, js, DT)
    atm, runoff = run_omip._preload_jra55_forcing_block(0, 1, DT, js)
    return block_fn(state, atm, runoff, jnp.int32(0))


def test_block_removes_high_wavenumbers_at_the_pole(tmp_path):
    model, state, js, _ = _setup(tmp_path, use_polar_filter=True)
    assert np.all(np.asarray(state.land_mask.data)[-1] > 0.5)   # fully wet top row
    assert np.all(np.asarray(state.H_bathy.data)[-1] > 0.0)
    out = _one_block_step(model, state, js)
    spec_u = np.abs(np.fft.rfft(np.asarray(out.u.data)[-1, :N_LON, 0]))
    spec_T = np.abs(np.fft.rfft(np.asarray(out.T.data)[-1, :, 0]))
    # k_max at the top row (87.2N, dt=600 s) is 1; the injected k=20 mode
    # (u amplitude 1.6 and T amplitude 32 in rFFT units) must be gone.
    assert spec_u[K_HI] < 1e-10
    # T: the conserving sea-level filter rescales T by old/new layer thickness
    # after the T filter, which re-seeds ~1e-4 of the mode (measured 3.2e-3 of 32).
    assert spec_T[K_HI] < 1e-3 * (N_LON / 2)
    assert spec_u[3:].max() < 1e-10


def test_block_filter_adds_no_volume_heat_or_salt(tmp_path):
    from legoesm.ocean.vertical import compute_layer_thickness
    from legoesm.grids.latlon import ensure_geometry
    outs = {}
    for on in (False, True):
        model, state, js, z = _setup(tmp_path / str(on), use_polar_filter=on)
        outs[on] = (_one_block_step(model, state, js), z, model)
    area = np.asarray(ensure_geometry(outs[True][2].grid).area_T) * np.asarray(
        outs[True][0].land_mask.data)

    def totals(st, z):
        h = np.asarray(compute_layer_thickness(st.eta.data, st.H_bathy.data, z))
        return np.array([(np.asarray(st.eta.data) * area).sum(),
                         (np.asarray(st.T.data) * h * area[..., None]).sum(),
                         (np.asarray(st.S.data) * h * area[..., None]).sum()])

    off, on = totals(outs[False][0], outs[False][1]), totals(outs[True][0], outs[True][1])
    assert not np.array_equal(np.asarray(outs[True][0].T.data),
                              np.asarray(outs[False][0].T.data))   # it filtered
    scale = np.array([max(np.abs(np.asarray(outs[False][0].eta.data) * area).sum(), 1.0),
                      abs(off[1]), abs(off[2])])
    np.testing.assert_array_less(np.abs(on - off) / scale, 1e-12)
