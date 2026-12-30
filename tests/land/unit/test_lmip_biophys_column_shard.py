"""Tests for column sharding along any axis and run_lmip_biophys --n-devices."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_shard_columns_axis1_multidevice_subprocess():
    """Verify axis=1 sharding across 2 emulated CPU devices,
    for both concrete arrays (exact PartitionSpec(None, 'col')) and JIT-traced
    arrays inside jax.jit (no ConcretizationTypeError)."""
    code = """
import jax, jax.numpy as jnp, numpy as np
from jax.sharding import PartitionSpec as P
from legoesm.parallel.column_shard import create_column_mesh, shard_columns_axis
assert len(jax.devices()) == 2
mesh = create_column_mesh(n_devices=2)
forcing = jnp.arange(1.0, 19.0, dtype=jnp.float32).reshape(3, 6)
sharded = shard_columns_axis(forcing, mesh, axis=1)
assert sharded.sharding.spec == P(None, "col"), f"unexpected spec: {sharded.sharding.spec}"

@jax.jit
def _traced_fn(x):
    # Must succeed on a JAX Tracer without ConcretizationTypeError
    y = shard_columns_axis(x * 2.0 + 1.0 / x, mesh, axis=1)
    return y

out = _traced_fn(sharded)
assert out.sharding.spec == P(None, "col"), f"unexpected out spec: {out.sharding.spec}"
np.testing.assert_allclose(np.asarray(out), np.asarray(forcing * 2.0 + 1.0 / forcing), rtol=1e-6)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_every_device_loops_for_itself():
    """on_each_device: a loop on one device does not wait for the columns of another (one loop would give 10 passes everywhere)."""
    code = """
import jax, jax.numpy as jnp, numpy as np
from legoesm.parallel.column_shard import create_column_mesh, on_each_device

def halve(carry, given):
    y, passes = jax.lax.while_loop(lambda c: jnp.any(c[0] >= 1), lambda c: (jnp.where(c[0] >= 1, c[0] / 2, c[0]), c[1] + 1), (carry["y"], 0))
    return {"y": y, "passes": jnp.full(y.shape, passes), "table": given["table"] + given["shared"][:, None], "count": carry["count"] + 1}

x = jnp.array([2.0, 3.0, 5.0, 600.0])
carry = {"y": x, "passes": jnp.zeros(4, int), "table": jnp.zeros((3, 4)), "count": jnp.zeros(3)}
given = {"table": jnp.arange(12.0).reshape(3, 4), "shared": jnp.array([10.0, 20.0, 30.0]), "missing": None}
axes = {"y": 0, "passes": 0, "table": 1, "count": -1}
out = on_each_device(halve, create_column_mesh(2), (axes, {"table": 1, "shared": -1, "missing": 0}), axes)(carry, given)
np.testing.assert_array_equal(out["passes"], [2, 2, 10, 10])
one = halve(carry, given)
for k in ("y", "table", "count"):
    np.testing.assert_array_equal(out[k], one[k])
"""
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", XLA_FLAGS="--xla_force_host_platform_device_count=2")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _assert_same_run(one, other):
    """Tapes, revert counts and the restart of two runs, to rounding."""
    import numpy as np
    import xarray as xr
    for name in ("lmip_biophys.step.nc", "lmip_biophys.reverts.nc"):
        with xr.open_dataset(one / name) as a, xr.open_dataset(other / name) as b:
            assert set(a.data_vars) == set(b.data_vars) and a.sizes == b.sizes
            for v in a.data_vars:
                np.testing.assert_allclose(b[v].values, a[v].values, rtol=1e-12, atol=1e-12, err_msg=v)
    (a,), (b,) = (sorted(p.glob("restart_*.npz")) for p in (one, other))
    with np.load(a) as a, np.load(b) as b:
        assert set(a.files) == set(b.files)
        for k in a.files:
            if a[k].dtype.kind == "f":
                np.testing.assert_allclose(b[k], a[k], rtol=1e-12, atol=1e-12, err_msg=k)


def test_run_lmip_biophys_sharded_vs_serial_parity_nondivisible(tmp_path):
    """End-to-end 3-device emulated column-sharded run vs 1-device serial run on the 32
    land columns of MPAS I1 (ncol=42, so one share is filled up) through the public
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
from legoesm.grids.surfdata_schema import write_surfdata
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
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic_carbon_pct=soil(5.0),
    bulk_density=soil(1300.0), soil_color=np.full((nlat, nlon), 8.0),
    year=np.array([2015.0]),
    f_land=np.where(np.arange(nlon) % 9 > 3, 100.0, 0.0) * np.ones((1, nlat, 1)),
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
out3 = tmp / "run_3dev"
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out1), "--n-devices", "1"]) == 0
assert mod.main(["--config", str(cfg_path), "--output-dir", str(out3), "--n-devices", "3"]) == 0

# Verify NetCDF tape parity, finiteness, provenance, and exact ncol=42
ds1 = xr.open_dataset(out1 / "lmip_biophys.step.nc")
ds3 = xr.open_dataset(out3 / "lmip_biophys.step.nc")
assert ds1.sizes["ncol"] == 42 and ds3.sizes["ncol"] == 42
land = ds1["land_fraction"].values > 0
assert 8 < land.sum() < 42 and land.sum() % 3, land.sum()      # ocean left out, the shares of the devices filled up
assert int(ds1.attrs["n_devices"]) == 1 and int(ds3.attrs["n_devices"]) == 3
assert set(ds1.data_vars) == set(ds3.data_vars)
for var in ("T_sfc", "shflx", "lhflx"):
    assert var in ds1 and var in ds3, f"missing expected tape var {{var}}"
for var in ds1.data_vars:
    v1 = ds1[var].values
    v3 = ds3[var].values
    if ds1[var].dims == ("time", "ncol"):
        assert np.all(np.isfinite(v1) == land) and np.all(np.isfinite(v3) == land), f"not finite on land only: {{var}}"
    np.testing.assert_allclose(v3, v1, rtol=1e-12, atol=1e-12)

# Verify reverts NetCDF has exact ncol=42 (no padded slots leaked)
rev1 = xr.open_dataset(out1 / "lmip_biophys.reverts.nc")
rev3 = xr.open_dataset(out3 / "lmip_biophys.reverts.nc")
assert rev1.sizes["ncol"] == 42 and rev3.sizes["ncol"] == 42
for var in rev1.data_vars:
    np.testing.assert_allclose(rev3[var].values, rev1[var].values, rtol=1e-12, atol=1e-12)

# Verify restart parity and exact ncol=42
r1 = sorted(out1.glob("restart_*.npz"))
r3 = sorted(out3.glob("restart_*.npz"))
assert len(r1) == 1 and len(r3) == 1
d1 = np.load(r1[0])
d3 = np.load(r3[0])
for key in ("T_soil", "theta_soil", "snow_depth"):
    assert d1[key].shape == d3[key].shape, f"{{key}} shape mismatch: {{d1[key].shape}} vs {{d3[key].shape}}"
    assert d3[key].shape[0] == 42, f"padded slots leaked into {{key}}: shape={{d3[key].shape}}"
    assert np.all(np.isfinite(d3[key]))
    np.testing.assert_allclose(d3[key], d1[key], rtol=1e-12, atol=1e-12)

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

    # Three processes with two devices each, as srun starts them: 11, 11 and 10 of the 32 columns, one set of files.
    sys.path.insert(0, str(_REPO_ROOT / "tests" / "parallel"))
    from multihost_harness import run_federated
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    slurm = dict(SLURM_STEP_NODELIST="localhost", SLURM_NTASKS="3", SLURM_STEP_NUM_TASKS="3")
    out = tmp_path / "run_3processes"
    codes, logs = run_federated(
        lambda rank, port: [sys.executable, "-c", f"import os, sys; os.environ.update(SLURM_JOB_ID='{port}', SLURM_PROCID='{rank}', SLURM_LOCALID='{rank}'); "
                            "import runpy; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
                            str(script), "--config", str(tmp_path / "config.yaml"), "--output-dir", str(out), "--n-devices", "2", "--multicontroller"],
        3, {**env, **slurm}, 600)
    assert codes == [0, 0, 0], "\n".join(logs)
    assert "in 3 processes with 2 devices" in logs[0] and "stepping" not in logs[1] + logs[2]
    _assert_same_run(tmp_path / "run_1dev", out)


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
from legoesm.grids.surfdata_schema import write_surfdata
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
    sand_pct=soil(40.0), clay_pct=soil(20.0), organic_carbon_pct=soil(5.0),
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
