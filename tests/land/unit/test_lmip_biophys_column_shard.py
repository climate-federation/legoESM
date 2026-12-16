"""Tests for axis-generalized column_shard helpers and run_lmip_biophys --n-devices sharding."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.parallel.column_shard import (
    pad_columns_repeat_axis,
    unpad_columns_axis,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_pad_unpad_columns_repeat_axis1_preserves_metadata():
    """Verify axis=1 repeat-padding on (n_steps, ncol, ...) and (n_slots, ncol)
    leaves without truncating an unrelated (n_steps, ncol+pad) metadata leaf."""
    ncol = 5
    n_dev = 4  # pads 5 -> 8 (pad=3)
    tree = {
        "forcing": jnp.arange(1, 3 * ncol + 1, dtype=jnp.float32).reshape(3, ncol, 1),
        "tape": jnp.arange(1, 2 * ncol + 1, dtype=jnp.float32).reshape(2, ncol),
        "meta_8": jnp.ones((3, 8), dtype=jnp.float32),
        "scalar": jnp.asarray(42.0, dtype=jnp.float32),
    }
    padded, pad, pmask = pad_columns_repeat_axis(tree, ncol=ncol, n_devices=n_dev, axis=1)
    assert pad == 3
    assert padded["forcing"].shape == (3, 8, 1)
    assert padded["tape"].shape == (2, 8)
    assert padded["meta_8"].shape == (3, 8)
    # Repeated tail matches last real column
    np.testing.assert_allclose(
        np.asarray(padded["tape"][:, 5:]),
        np.repeat(np.asarray(tree["tape"][:, -1:]), 3, axis=1),
    )

    unpadded = unpad_columns_axis(padded, ncol=ncol, pad=pad, padded_mask=pmask, axis=1)
    assert unpadded["forcing"].shape == (3, 5, 1)
    assert unpadded["tape"].shape == (2, 5)
    assert unpadded["meta_8"].shape == (3, 8)  # untouched!
    np.testing.assert_allclose(np.asarray(unpadded["forcing"]), np.asarray(tree["forcing"]))
    np.testing.assert_allclose(np.asarray(unpadded["tape"]), np.asarray(tree["tape"]))

    with pytest.raises(ValueError, match="axis >= 0"):
        pad_columns_repeat_axis(tree, ncol=ncol, n_devices=n_dev, axis=-1)
    with pytest.raises(ValueError, match="requires padded_mask"):
        unpad_columns_axis(padded, ncol=ncol, pad=pad, axis=1)


def test_shard_columns_axis1_multidevice_subprocess():
    """Verify axis=1 sharding + repeat padding across 2 emulated CPU devices,
    for both concrete arrays (exact PartitionSpec(None, 'col')) and JIT-traced
    arrays inside jax.jit (no ConcretizationTypeError)."""
    code = """
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import PartitionSpec as P
from legoesm.parallel.column_shard import (
    create_column_mesh, pad_columns_repeat_axis, shard_columns_axis, unpad_columns_axis,
)
assert len(jax.devices()) == 2
mesh = create_column_mesh(n_devices=2)
forcing = jnp.arange(1.0, 16.0, dtype=jnp.float32).reshape(3, 5)
padded, pad, pmask = pad_columns_repeat_axis(forcing, ncol=5, n_devices=2, axis=1)
assert pad == 1 and padded.shape == (3, 6)
sharded = shard_columns_axis(padded, mesh, axis=1)
assert sharded.sharding.spec == P(None, "col"), f"unexpected spec: {sharded.sharding.spec}"

@jax.jit
def _traced_fn(x):
    # Must succeed on a JAX Tracer without ConcretizationTypeError
    y = shard_columns_axis(x * 2.0 + 1.0 / x, mesh, axis=1)
    return y

out = _traced_fn(sharded)
assert out.sharding.spec == P(None, "col"), f"unexpected out spec: {out.sharding.spec}"
unpadded = unpad_columns_axis(out, ncol=5, pad=pad, padded_mask=pmask, axis=1)
np.testing.assert_allclose(np.asarray(unpadded), np.asarray(forcing * 2.0 + 1.0 / forcing), rtol=1e-6)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_run_lmip_biophys_sharded_vs_serial_parity_nondivisible(tmp_path):
    """End-to-end 4-device emulated column-sharded run vs 1-device serial run on
    non-divisible MPAS I1 (ncol=42, n_devices=4 -> pad=2) through the public
    main() CLI, verifying exact tape + restart parity and exact ncol=42 shapes."""
    pytest.importorskip("xarray")
    script = _REPO_ROOT / "scripts" / "run" / "run_lmip_biophys.py"
    smoke_tpl = _REPO_ROOT / "templates" / "land" / "biophysics" / "smoke_test.yaml"
    code = f"""
import importlib.util
from pathlib import Path
import numpy as np
import xarray as xr
import yaml

from legoesm.land.lmip_config import apply_overrides, validate_config
from legoesm.land.surface_data.schema import write_surfdata
from legoesm.land.surface_params import N_PFT_CLM5

spec = importlib.util.spec_from_file_location("run_lmip_biophys", {str(script)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

tmp = Path({str(tmp_path)!r})
sd_path = tmp / "sd.nc"
nlat, nlon, nlev = 8, 16, 7
lat = np.linspace(-85, 85, nlat)
lon = np.linspace(0, 337.5, nlon)
pft = np.zeros((1, N_PFT_CLM5, nlat, nlon)); pft[0, 4] = 100.0
lai = np.zeros((12, N_PFT_CLM5, nlat, nlon)); lai[:, 4] = 4.0
soil = lambda v: np.full((nlev, nlat, nlon), v)
write_surfdata(
    str(sd_path), lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic=soil(5.0),
    bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
    year=np.array([2015.0]),
    f_land=np.full((1, nlat, nlon), 100.0),
    f_lake=np.zeros((1, nlat, nlon)), f_glacier=np.zeros((1, nlat, nlon)),
    pft_frac=pft, monthly_lai=lai, monthly_sai=np.zeros_like(lai),
    monthly_height_top=np.zeros_like(lai), monthly_height_bot=np.zeros_like(lai),
)

with open({str(smoke_tpl)!r}) as f:
    base = yaml.safe_load(f)
merged = apply_overrides(base, [
    f"surfdata.path={{sd_path}}",
    "grid.type=mpas",
    "grid.resolution=1",
])
cfg_path = tmp / "config.yaml"
cfg_path.write_text(yaml.safe_dump(validate_config(merged).raw, sort_keys=False))

out1 = tmp / "run_1dev"
out4 = tmp / "run_4dev"
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out1), "--n-devices", "1"]) == 0
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out4), "--n-devices", "4"]) == 0

# Verify NetCDF tape parity, finiteness, provenance, and exact ncol=42
ds1 = xr.open_dataset(out1 / "lmip_biophys.step.nc")
ds4 = xr.open_dataset(out4 / "lmip_biophys.step.nc")
assert ds1.sizes["ncol"] == 42 and ds4.sizes["ncol"] == 42
assert int(ds1.attrs["n_devices"]) == 1 and int(ds4.attrs["n_devices"]) == 4
assert set(ds1.data_vars) == set(ds4.data_vars)
for var in ("T_sfc", "shflx", "lhflx"):
    assert var in ds1 and var in ds4, f"missing expected tape var {{var}}"
for var in ds1.data_vars:
    v1 = ds1[var].values
    v4 = ds4[var].values
    assert np.all(np.isfinite(v1)) and np.all(np.isfinite(v4)), f"non-finite in {{var}}"
    np.testing.assert_allclose(v4, v1, rtol=1e-12, atol=1e-12)

# Verify reverts NetCDF has exact ncol=42 (no padded slots leaked)
rev1 = xr.open_dataset(out1 / "lmip_biophys.reverts.nc")
rev4 = xr.open_dataset(out4 / "lmip_biophys.reverts.nc")
assert rev1.sizes["ncol"] == 42 and rev4.sizes["ncol"] == 42
for var in rev1.data_vars:
    np.testing.assert_allclose(rev4[var].values, rev1[var].values, rtol=1e-12, atol=1e-12)

# Verify restart parity and exact ncol=42
r1 = sorted(out1.glob("restart_*.npz"))
r4 = sorted(out4.glob("restart_*.npz"))
assert len(r1) == 1 and len(r4) == 1
d1 = np.load(r1[0])
d4 = np.load(r4[0])
for key in ("T_soil", "theta_soil", "snow_depth"):
    assert d1[key].shape == d4[key].shape, f"{{key}} shape mismatch: {{d1[key].shape}} vs {{d4[key].shape}}"
    assert d4[key].shape[0] == 42, f"padded slots leaked into {{key}}: shape={{d4[key].shape}}"
    assert np.all(np.isfinite(d4[key]))
    np.testing.assert_allclose(d4[key], d1[key], rtol=1e-12, atol=1e-12)

# Loud refusal on invalid --n-devices
for bad in ("0", "999"):
    try:
        mod.main(["--config", str(cfg_path), "--output-dir", str(tmp / f"bad_{{bad}}"), "--n-devices", bad])
        raise AssertionError(f"expected ValueError for n_devices={{bad}}")
    except ValueError:
        pass
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_run_lmip_biophys_sharded_slab_and_transient_years_parity(tmp_path):
    """End-to-end 4-device vs 1-device parity in slab mode with 2-year transient
    surfdata (exercises axis-1 annual cover padding (nyear, ncol) and slab carry)."""
    pytest.importorskip("xarray")
    script = _REPO_ROOT / "scripts" / "run" / "run_lmip_biophys.py"
    smoke_tpl = _REPO_ROOT / "templates" / "land" / "biophysics" / "smoke_test.yaml"
    code = f"""
import importlib.util
from pathlib import Path
import numpy as np
import xarray as xr
import yaml

from legoesm.land.lmip_config import apply_overrides, validate_config
from legoesm.land.surface_data.schema import write_surfdata
from legoesm.land.surface_params import N_PFT_CLM5

spec = importlib.util.spec_from_file_location("run_lmip_biophys", {str(script)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

tmp = Path({str(tmp_path)!r})
sd_path = tmp / "sd_2yr.nc"
nlat, nlon, nlev = 8, 16, 7
lat = np.linspace(-85, 85, nlat)
lon = np.linspace(0, 337.5, nlon)
pft = np.zeros((2, N_PFT_CLM5, nlat, nlon))
pft[0, 4] = 80.0; pft[0, 1] = 20.0
pft[1, 4] = 60.0; pft[1, 1] = 40.0
lai = np.zeros((12, N_PFT_CLM5, nlat, nlon)); lai[:, 4] = 4.0; lai[:, 1] = 2.0
soil = lambda v: np.full((nlev, nlat, nlon), v)
write_surfdata(
    str(sd_path), lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic=soil(5.0),
    bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
    year=np.array([2000.0, 2001.0]),
    f_land=np.full((2, nlat, nlon), 100.0),
    f_lake=np.zeros((2, nlat, nlon)), f_glacier=np.zeros((2, nlat, nlon)),
    pft_frac=pft, monthly_lai=lai, monthly_sai=np.zeros_like(lai),
    monthly_height_top=np.zeros_like(lai), monthly_height_bot=np.zeros_like(lai),
)

with open({str(smoke_tpl)!r}) as f:
    base = yaml.safe_load(f)
merged = apply_overrides(base, [
    f"surfdata.path={{sd_path}}",
    "grid.type=mpas",
    "grid.resolution=1",
    "physics.land_mode=slab",
])
cfg_path = tmp / "config_slab.yaml"
cfg_path.write_text(yaml.safe_dump(validate_config(merged).raw, sort_keys=False))

out1 = tmp / "slab_1dev"
out4 = tmp / "slab_4dev"
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out1), "--n-devices", "1"]) == 0
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out4), "--n-devices", "4"]) == 0

ds1 = xr.open_dataset(out1 / "lmip_biophys.step.nc")
ds4 = xr.open_dataset(out4 / "lmip_biophys.step.nc")
assert ds1.sizes["ncol"] == 42 and ds4.sizes["ncol"] == 42
assert int(ds4.attrs["n_devices"]) == 4
for var in ds1.data_vars:
    assert np.all(np.isfinite(ds1[var].values)) and np.all(np.isfinite(ds4[var].values))
    np.testing.assert_allclose(ds4[var].values, ds1[var].values, rtol=1e-12, atol=1e-12)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_run_lmip_biophys_land_pack_parity_and_restart_shapes(tmp_path):
    """On a mixed ocean/land grid (~65% ocean), default land-only packing
    (1-dev and 4-dev shard_map) must match --no-pack-land on every land cell,
    keep ocean cells NaN in tapes, and preserve global ncol=42 in restarts."""
    pytest.importorskip("xarray")
    script = _REPO_ROOT / "scripts" / "run" / "run_lmip_biophys.py"
    smoke_tpl = _REPO_ROOT / "templates" / "land" / "biophysics" / "smoke_test.yaml"
    code = f"""
import importlib.util
from pathlib import Path
import numpy as np
import xarray as xr
import yaml

from legoesm.land.lmip_config import apply_overrides, validate_config
from legoesm.land.surface_data.schema import write_surfdata
from legoesm.land.surface_params import N_PFT_CLM5

spec = importlib.util.spec_from_file_location("run_lmip_biophys", {str(script)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

tmp = Path({str(tmp_path)!r})
sd_path = tmp / "sd_mixed.nc"
nlat, nlon, nlev = 8, 16, 7
lat = np.linspace(-85, 85, nlat)
lon = np.linspace(0, 337.5, nlon)
# ~35% land (only a band of latitudes/longitudes), rest ocean (f_land=0)
f_land = np.zeros((1, nlat, nlon))
f_land[0, 2:5, 3:10] = 100.0
pft = np.zeros((1, N_PFT_CLM5, nlat, nlon)); pft[0, 4] = 100.0
lai = np.zeros((12, N_PFT_CLM5, nlat, nlon)); lai[:, 4] = 4.0
soil = lambda v: np.full((nlev, nlat, nlon), v)
write_surfdata(
    str(sd_path), lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic=soil(5.0),
    bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
    year=np.array([2015.0]),
    f_land=f_land,
    f_lake=np.zeros((1, nlat, nlon)), f_glacier=np.zeros((1, nlat, nlon)),
    pft_frac=pft, monthly_lai=lai, monthly_sai=np.zeros_like(lai),
    monthly_height_top=np.zeros_like(lai), monthly_height_bot=np.zeros_like(lai),
)

with open({str(smoke_tpl)!r}) as f:
    base = yaml.safe_load(f)
merged = apply_overrides(base, [
    f"surfdata.path={{sd_path}}",
    "grid.type=mpas",
    "grid.resolution=1",
])
cfg_path = tmp / "config_mixed.yaml"
cfg_path.write_text(yaml.safe_dump(validate_config(merged).raw, sort_keys=False))

out_unpacked = tmp / "unpacked_1dev"
out_packed1 = tmp / "packed_1dev"
out_packed4 = tmp / "packed_4dev"
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out_unpacked),
                 "--n-devices", "1", "--no-pack-land"]) == 0
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out_packed1),
                 "--n-devices", "1"]) == 0
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out_packed4),
                 "--n-devices", "4"]) == 0

ds_u = xr.open_dataset(out_unpacked / "lmip_biophys.step.nc")
ds_p1 = xr.open_dataset(out_packed1 / "lmip_biophys.step.nc")
ds_p4 = xr.open_dataset(out_packed4 / "lmip_biophys.step.nc")
assert int(ds_u.attrs["packed_land_columns"]) == 0
assert int(ds_p1.attrs["packed_land_columns"]) == 1
assert int(ds_p4.attrs["packed_land_columns"]) == 1
assert 0 < int(ds_p1.attrs["n_land_columns"]) < 42
assert ds_p1.sizes["ncol"] == 42 and ds_p4.sizes["ncol"] == 42

land_mask = ds_u["land_fraction"].values > 0.0
assert 0 < int(land_mask.sum()) < 42
for var in ds_u.data_vars:
    vu = ds_u[var].values
    for ds_p in (ds_p1, ds_p4):
        vp = ds_p[var].values
        assert vp.shape == vu.shape
        if vu.ndim == 2:
            assert np.all(np.isnan(vp[:, ~land_mask]))
            assert np.all(np.isfinite(vp[:, land_mask])), f"non-finite land cell in {{var}}"
            np.testing.assert_allclose(vp[:, land_mask], vu[:, land_mask], rtol=1e-12, atol=1e-12)
        else:
            np.testing.assert_allclose(vp, vu, rtol=1e-12, atol=1e-12)

# Verify restart global ncol=42 shape and land-cell parity across T_soil, theta_soil, snow_depth
rst_u = np.load(sorted(out_unpacked.glob("restart_*.npz"))[-1])
rst_p4 = np.load(sorted(out_packed4.glob("restart_*.npz"))[-1])
for k in ("T_soil", "theta_soil", "snow_depth"):
    assert rst_p4[k].shape == rst_u[k].shape
    assert rst_p4[k].shape[0] == 42
    assert np.all(np.isfinite(rst_p4[k][land_mask]))
    np.testing.assert_allclose(rst_p4[k][land_mask], rst_u[k][land_mask], rtol=1e-12, atol=1e-12)

# Edge case: fewer land columns than devices (2 land cells across 4 devices)
sd_tiny = tmp / "sd_2land.nc"
f_land2 = np.zeros((1, nlat, nlon))
f_land2[0, 3, 4] = 100.0
f_land2[0, 4, 8] = 100.0
write_surfdata(
    str(sd_tiny), lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic=soil(5.0),
    bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
    year=np.array([2015.0]),
    f_land=f_land2,
    f_lake=np.zeros((1, nlat, nlon)), f_glacier=np.zeros((1, nlat, nlon)),
    pft_frac=pft, monthly_lai=lai, monthly_sai=np.zeros_like(lai),
    monthly_height_top=np.zeros_like(lai), monthly_height_bot=np.zeros_like(lai),
)
merged2 = apply_overrides(base, [f"surfdata.path={{sd_tiny}}", "grid.type=mpas", "grid.resolution=1"])
cfg2 = tmp / "config_2land.yaml"
cfg2.write_text(yaml.safe_dump(validate_config(merged2).raw, sort_keys=False))
out_2l = tmp / "packed_2land_4dev"
assert mod.main(["--config", str(cfg2), "--output-dir", str(out_2l), "--n-devices", "4"]) == 0
ds_2l = xr.open_dataset(out_2l / "lmip_biophys.step.nc")
assert ds_2l.sizes["ncol"] == 42
assert 0 < int(ds_2l.attrs["n_land_columns"]) < 4
m2 = ds_2l["land_fraction"].values > 0.0
assert np.all(np.isfinite(ds_2l["T_sfc"].values[:, m2]))
assert np.all(np.isnan(ds_2l["T_sfc"].values[:, ~m2]))
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_USE_SHARDY_PARTITIONER"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_run_lmip_biophys_shard_map_shardy_zero_collectives(tmp_path):
    """Under Shardy (JAX_USE_SHARDY_PARTITIONER=1, -W error::DeprecationWarning)
    with 4 devices, _build_year_scan_runner must lower the full multilayer +
    two-leaf canopy scan inside shard_map with ZERO inter-device collectives."""
    script = _REPO_ROOT / "scripts" / "run" / "run_lmip_biophys.py"
    code = f"""
import importlib.util
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.boundary_data.step_updater import make_step_land_params_updater
from legoesm.land.canopy.config import CanopyConfig
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.global_surface_data import GlobalSurfaceData
from legoesm.land.multilayer_land import (
    init_multilayer_land_state,
    step_multilayer_land_with_diagnostics,
)
from legoesm.land.output_tapes import TapeSpec, accumulate_tape_step, init_tape_accumulator
from legoesm.land.surface_params import N_PFT_CLM5
from legoesm.parallel.column_shard import create_column_mesh

# Force backend/plugin discovery first, then pin Shardy True (on macOS with
# jax-mps installed, jax_plugins.mps.initialize() flips it to False on load).
assert len(jax.devices()) == 4
jax.config.update("jax_use_shardy_partitioner", True)
assert jax.config.jax_use_shardy_partitioner is True

spec = importlib.util.spec_from_file_location("run_lmip_biophys", {str(script)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

n_dev = 4
ncol_step = 16
n_steps = 2
col_mesh = create_column_mesh(n_devices=n_dev)
ncol_body = ncol_step // n_dev

cfg = MultiLayerLandConfig(surface_scheme=CanopyConfig(max_iters=4, tol=1e-2))
state = init_multilayer_land_state(ncol_step, cfg, T_init=288.0)
pft = np.zeros((1, ncol_step, N_PFT_CLM5), dtype=np.float64); pft[0, :, 4] = 1.0
lai = np.zeros((12, ncol_step, N_PFT_CLM5), dtype=np.float64); lai[:, :, 4] = 3.0
gsd = GlobalSurfaceData(
    sand_frac=np.full((ncol_step, 7), 0.4),
    clay_frac=np.full((ncol_step, 7), 0.2),
    organic=np.full((ncol_step, 7), 0.05),
    bulk_density=np.full((ncol_step, 7), 1300.0),
    soil_color=np.full((ncol_step,), 8, dtype=np.int32),
    cell_area=np.ones((ncol_step,)),
    f_land=np.ones((1, ncol_step)),
    f_lake=np.zeros((1, ncol_step)),
    f_glacier=np.zeros((1, ncol_step)),
    pft_frac=pft,
    lai_monthly=lai,
    sai_monthly=np.zeros_like(lai),
    htop_monthly=np.full_like(lai, 10.0),
    hbot_monthly=np.full_like(lai, 2.0),
    years=np.array([2015.0]),
    months=np.arange(1, 13, dtype=np.float64),
    config=None,
)
upd = make_step_land_params_updater(gsd, cfg.surface_scheme)
tape = TapeSpec(name="step", freq="step", average="mean", vars=("T_sfc", "shflx"))
accums = {{"step": init_tape_accumulator(tape, n_steps, ncol_step)}}
rev = jnp.zeros(ncol_step)
lat_rad = jnp.linspace(-0.5, 0.5, ncol_step)

f1 = lambda v: jnp.full((n_steps, ncol_step), v, dtype=jnp.float64)
forcing = AtmToSurface(
    sw_down=f1(300.0), lw_down=f1(320.0), precip_total=f1(0.0), precip_snow=f1(0.0),
    T_lowest=f1(290.0), q_lowest=f1(0.008), u_lowest=f1(2.0), v_lowest=f1(0.0),
    p_lowest=f1(99000.0), p_surface=f1(100000.0), rho_lowest=f1(1.2),
    cos_zenith=f1(0.6), co2_ppmv=f1(400.0), has_radiation=f1(1.0), has_precipitation=f1(1.0),
)
doy_xs = jnp.asarray([100.0, 100.02])
year_xs = jnp.asarray([2015.0, 2015.0])
slot_xs = {{"step": jnp.arange(n_steps, dtype=jnp.int32)}}

def _body(carry, xs, cfg_in, upd_in, lat_in, cstate_in, cphi_in):
    st, acc, rc, carb = carry
    f_t, doy_t, yr_t, slots = xs
    lp, _ = upd.apply_updater(upd_in, st.theta_soil[:, 0], doy_t, yr_t)
    new_st, resp, _, _ = step_multilayer_land_with_diagnostics(
        st, f_t, cfg_in, 1.0, 1800.0, lat=lat_in, land_params=lp, doy=doy_t)
    new_acc = {{"step": accumulate_tape_step(
        acc["step"], tape, slots["step"], {{"T_sfc": resp.T_sfc, "shflx": resp.shflx}})}}
    return (new_st, new_acc, rc, carb), None

runner = mod._build_year_scan_runner(
    _body, col_mesh=col_mesh, config_step=cfg, updater_inputs=upd.updater_inputs,
    lat_rad_step=lat_rad, carbon_state=None, carbon_phi=None,
    state_template=state, tape_accums_template=accums, revert_count_template=rev,
    carbon_carry_template=None, forcing_template=forcing, doy_template=doy_xs,
    year_xs_template=year_xs, slot_xs_template=slot_xs, ncol_step=ncol_step,
)
carry_sh = mod._place_with_specs((state, accums, rev, None), runner.carry_specs, col_mesh)
xs_sh = mod._place_with_specs((forcing, doy_xs, year_xs, slot_xs), runner.xs_specs, col_mesh)
lowered = runner.jitted.lower(carry_sh, xs_sh, *runner.static_args)
hlo = lowered.as_text()
compiled_hlo = lowered.compile().as_text()

# Non-vacuity: real shard_map + loops lowered under Shardy
assert "manual_computation" in hlo, "expected Shardy manual_computation from shard_map"
assert "stablehlo.while" in hlo, "expected canopy/scan loop in lowered StableHLO"
# Zero inter-device collectives in BOTH lowered StableHLO and compiled HLO
_COLLS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all",
          "collective_permute", "ragged_all_to_all",
          "all-reduce", "all-gather", "reduce-scatter", "all-to-all",
          "collective-permute", "ragged-all-to-all")
for coll in _COLLS:
    assert coll not in hlo, f"unexpected collective {{coll}} in lowered LMIP scan HLO"
    assert coll not in compiled_hlo, f"unexpected collective {{coll}} in compiled LMIP scan HLO"

# Planted-collective non-vacuity control: a psum inside the body MUST trip the check
def _body_with_planted_psum(carry, xs, cfg_in, upd_in, lat_in, cstate_in, cphi_in):
    out_carry, y = _body(carry, xs, cfg_in, upd_in, lat_in, cstate_in, cphi_in)
    st, acc, rc, carb = out_carry
    rc = rc + jax.lax.psum(jnp.zeros_like(rc), "col")
    return (st, acc, rc, carb), y

runner_bad = mod._build_year_scan_runner(
    _body_with_planted_psum, col_mesh=col_mesh, config_step=cfg, updater_inputs=upd.updater_inputs,
    lat_rad_step=lat_rad, carbon_state=None, carbon_phi=None,
    state_template=state, tape_accums_template=accums, revert_count_template=rev,
    carbon_carry_template=None, forcing_template=forcing, doy_template=doy_xs,
    year_xs_template=year_xs, slot_xs_template=slot_xs, ncol_step=ncol_step,
)
bad_hlo = runner_bad.jitted.lower(carry_sh, xs_sh, *runner_bad.static_args).as_text()
assert "all_reduce" in bad_hlo, "planted psum collective was not detected by HLO check"
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_USE_SHARDY_PARTITIONER"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    res = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        env=env, capture_output=True, text=True,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
