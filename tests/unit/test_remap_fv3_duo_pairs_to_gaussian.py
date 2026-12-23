"""Cube sample pairs -> Gaussian grid: scalars, missing values, winds, stores."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)

_spec = importlib.util.spec_from_file_location(
    "remap_fv3_duo_pairs_to_gaussian",
    Path(__file__).resolve().parents[2] / "scripts/data/remap_fv3_duo_pairs_to_gaussian.py")
remap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(remap)

N = 12


def _cube_lonlat(n):
    """Equiangular cube cell centres, flat (6 n n), degrees."""
    a = (np.arange(n) + 0.5) / n * (np.pi / 2) - np.pi / 4
    x, y = np.meshgrid(np.tan(a), np.tan(a), indexing="ij")
    one = np.ones_like(x)
    faces = [(one, x, y), (-x, one, y), (-one, -x, y), (x, -one, y), (-y, x, one), (y, x, -one)]
    xyz = np.stack([np.stack(f) for f in faces])                      # (6, 3, n, n)
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    lon = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0])) % 360.0
    lat = np.rad2deg(np.arcsin(xyz[:, 2]))
    return lon.ravel(), lat.ravel()


@pytest.fixture(scope="module")
def setup():
    lon, lat = _cube_lonlat(N)
    grid, weights = remap.build_remap(lon, lat, 10, "quadratic")
    return (np.deg2rad(lon).reshape(6, N, N), np.deg2rad(lat).reshape(6, N, N), grid, weights)


def test_constant_stays_constant_and_smooth_field_keeps_its_mean(setup):
    clon, clat, grid, weights = setup
    np.testing.assert_allclose(remap.remap_scalar(np.full((6, N, N), 3.5), weights), 3.5,
                               rtol=1e-13)
    f = lambda lon, lat: 2.0 + np.sin(lat) ** 2 + 0.5 * np.cos(lat) * np.cos(lon)  # noqa: E731
    got = remap.remap_scalar(f(clon, clat), weights)
    lat2, lon2 = np.meshgrid(np.asarray(grid.lat), np.asarray(grid.lon), indexing="ij")
    assert np.max(np.abs(got - f(lon2, lat2))) < 0.05
    w = np.asarray(grid.weights)[:, None]
    mean = np.sum(got * w) / np.sum(w) / grid.n_lon
    np.testing.assert_allclose(mean, 2.0 + 1.0 / 3.0, rtol=2e-3)


def test_missing_values_follow_the_half_weight_rule(setup):
    clon, clat, grid, weights = setup
    field = 1.0 + np.cos(clat) * np.sin(clon)
    # a tilted cap, so Gaussian cells are cut at every fraction
    cosd = (np.sin(clat) * np.sin(-0.35) + np.cos(clat) * np.cos(-0.35) * np.cos(clon - 0.5))
    holed = np.where(cosd > np.cos(np.deg2rad(50.0)), np.nan, field)
    got = remap.remap_scalar(holed, weights).ravel()
    src, dst, w = (np.asarray(getattr(weights, k)) for k in
                   ("src_idx_flat", "dst_idx_flat", "weights"))
    ok = np.isfinite(holed).ravel()[src]
    den = np.bincount(dst, w * ok, minlength=got.size)
    num = np.bincount(dst, w * ok * np.nan_to_num(holed).ravel()[src], minlength=got.size)
    keep = den >= 0.5
    assert np.array_equal(np.isfinite(got), keep)
    np.testing.assert_allclose(got[keep], num[keep] / den[keep], rtol=1e-12)
    partial = keep & (den < 1.0 - 1e-9)
    assert partial.any() and (~keep & (den > 0.0)).any()      # both sides of the rule occur
    full = np.asarray(remap.remap_scalar(field, weights)).ravel()
    assert np.max(np.abs(got[partial] - full[partial])) > 1e-6  # the valid part, not the full mean


def _solid_body(lon, lat, axis):
    """Eastward/northward wind of a rotation about ``axis`` (unit speed at its equator)."""
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    vel = np.cross(np.asarray(axis)[:, None], r.reshape(3, -1), axis=0).reshape(r.shape)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)])
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    return (vel * east).sum(0), (vel * north).sum(0)


def test_wind_crosses_the_pole_as_a_vector(setup):
    clon, clat, grid, weights = setup
    axis = (1.0, 0.0, 0.0)                                   # flow straight over both poles
    u, v = _solid_body(clon, clat, axis)
    lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    ue, ve = _solid_body(lon2, lat2, axis)
    ug, vg = remap.remap_wind(u, v, clon, clat, lon, lat, weights)
    err = max(np.max(np.abs(ug - ue)), np.max(np.abs(vg - ve)))
    assert err < 0.02
    # control: the two components remapped as scalars are wrong at the polar rows
    us, vs = remap.remap_scalar(u, weights), remap.remap_scalar(v, weights)
    assert max(np.max(np.abs(us - ue)), np.max(np.abs(vs - ve))) > 5.0 * err


def test_main_writes_stores_and_skips_finished_ones(tmp_path, setup):
    clon, clat, grid, _ = setup
    src, out = tmp_path / "cube", tmp_path / "gauss"
    src.mkdir()
    lon, lat = _cube_lonlat(N)
    height = 1000.0 * np.cos(np.deg2rad(lat)) ** 2
    np.savez(src / "grid_static.npz", lon_deg=lon, lat_deg=lat, surface_height_m=height)
    plev = np.array([50000.0, 100000.0])
    (src / "settings.json").write_text('{"hours": 3.0, "dt": 150.0, "n_shards": 8}')
    rng = np.random.default_rng(0)
    for tag in ("1957-01-01T00", "1958-01-04T06"):
        data = {}
        for t in ("in", "out"):
            data[f"{t}_ps"] = (("cell",), rng.normal(1e5, 1e3, lon.size).astype(np.float32))
            for name in remap.LEVEL_VARS:
                a = rng.normal(size=(lon.size, 2)).astype(np.float32)
                a[lat < -60.0, 1] = np.nan                    # lower level below ground there
                data[f"{t}_{name}"] = (("cell", "plev"), a)
        ds = xr.Dataset(data, coords={"plev": plev})
        ds.attrs["time"] = tag
        ds.to_zarr(str(src / f"{tag}.zarr"), mode="w")
    args = ["--samples", str(src), "--out-dir", str(out), "--n-max", "10",
            "--dealiasing", "quadratic", "--shard", "0", "--n-shards", "1"]
    remap.main(args)
    static = np.load(out / "grid_static.npz")
    assert list(static["channels"]) == ["ps", "z500", "z1000", "t500", "t1000", "u500",
                                        "u1000", "v500", "v1000", "w500", "w1000",
                                        "q500", "q1000"]
    assert static["surface_height_m"].shape == (grid.n_lat, grid.n_lon)
    assert int(static["n_max"]) == 10 and str(static["dealiasing"]) == "quadratic"
    ds = xr.open_zarr(str(out / "1958-01-04T06.zarr"))
    assert ds["x"].shape == ds["y"].shape == (grid.n_lat, grid.n_lon, 13)
    assert ds["x"].dtype == np.float32 and ds.attrs["time"] == "1958-01-04T06"
    x = ds["x"].values
    south = np.asarray(grid.lat) < np.deg2rad(-75.0)
    assert np.all(np.isfinite(x[..., [0, 1, 3, 5, 7, 9, 11]]))            # ps and 500 hPa
    assert np.all(np.isnan(x[south][..., [2, 4, 6, 8, 10, 12]]))          # 1000 hPa, far south
    assert np.all(np.isfinite(x[~south & (np.asarray(grid.lat) > 0.0)]))
    # t, u, v, w, q share one validity pattern per level (the samples take them
    # from one interpolation; z has its own and can reach further down)
    low = np.isnan(x[..., [4, 6, 8, 10, 12]])
    assert low.any() and not low.all() and np.all(low == low[..., :1])
    stamp = (out / "1957-01-01T00.zarr").stat().st_mtime_ns
    remap.main(args)                                                      # nothing left to do
    assert (out / "1957-01-01T00.zarr").stat().st_mtime_ns == stamp
    assert not list(out.glob("tmp_shard*"))
    # the directory belongs to one dataset: another grid is refused, nothing is touched
    with pytest.raises(SystemExit, match="different dataset"):
        remap.main(args[:5] + ["8"] + args[6:])
    assert int(np.load(out / "grid_static.npz")["n_max"]) == 10
    # samples generated with other settings are another dataset; the split is not
    (src / "settings.json").write_text('{"hours": 3.0, "dt": 150.0, "n_shards": 2}')
    remap.main(args)
    (src / "settings.json").write_text('{"hours": 6.0, "dt": 150.0, "n_shards": 8}')
    with pytest.raises(SystemExit, match="different dataset"):
        remap.main(args)
    (src / "settings.json").write_text('{"hours": 3.0, "dt": 150.0, "n_shards": 8}')
    # levels that round to the same channel names are still another dataset
    st = dict(np.load(out / "grid_static.npz"))
    np.savez(out / "grid_static.npz", **{**st, "plev_pa": st["plev_pa"] + 0.5})
    with pytest.raises(SystemExit, match="different dataset"):
        remap.main(args)


def test_a_variable_with_its_own_missing_pattern_is_refused(setup):
    clon, clat, grid, weights = setup
    rng = np.random.default_rng(1)
    fields = {"ps": rng.normal(size=6 * N * N)}
    for name in remap.LEVEL_VARS:
        fields[name] = rng.normal(size=(6 * N * N, 2))
        if name != "z":
            fields[name][clat.ravel() < -1.0, 1] = np.nan
    remap.remap_state(fields.__getitem__, 2, clon, clat, grid, weights)   # z reaching further: fine
    fields["q"][clat.ravel() > 1.0, 0] = np.nan
    with pytest.raises(ValueError, match="validity pattern"):
        remap.remap_state(fields.__getitem__, 2, clon, clat, grid, weights)


def test_native_remap_keeps_layer_mass_vapour_and_uniform_fields(setup):
    clon, clat, grid, weights = setup
    rng, km = np.random.default_rng(3), 4
    shape = (6, N, N, km)
    ps = 9.0e4 + 5.0e3 * np.cos(clat) * np.sin(clon)
    ak, bk = np.linspace(500.0, 0.0, km + 1), np.linspace(0.0, 1.0, km + 1)
    delp = np.diff(ak) + np.diff(bk) * ps[..., None]
    state = dict(delp=delp, delz=np.full(shape, -700.0), pt=np.full(shape, 250.0),
                 w=np.full(shape, 0.2), q=rng.uniform(0.0, 1e-2, shape))
    solid = np.broadcast_to((20.0 * np.cos(clat))[..., None], shape)
    out = remap.remap_native(state, (solid, np.zeros(shape)), ak[0], clon, clat, grid, weights)
    np.testing.assert_allclose(out["ps"], remap.remap_scalar(ps, weights), rtol=1e-13)
    for k, v in (("delz", -700.0), ("t", 250.0), ("w", 0.2)):
        np.testing.assert_allclose(out[k], v, rtol=1e-12)
    # vapour per cell is the remapped vapour path, not the remapped q
    layer = np.diff(ak) + np.diff(bk) * out["ps"][..., None]
    path = remap.remap_scalar(np.moveaxis(delp * state["q"], -1, 0), weights)
    np.testing.assert_allclose(np.moveaxis(layer * out["q"], -1, 0), path, rtol=1e-12)
    plain = remap.remap_scalar(np.moveaxis(state["q"], -1, 0), weights)
    assert np.abs(np.moveaxis(out["q"], -1, 0) / plain - 1).max() > 1e-6
    want = 20.0 * np.cos(np.asarray(grid.lat))[:, None, None]
    assert np.abs(out["u"] - want).max() < 1.0 and np.abs(out["v"]).max() < 1.0


def test_native_main_packs_the_model_level_state(tmp_path, setup, monkeypatch):
    clon, clat, grid, weights = setup
    src, out, km = tmp_path / "cube", tmp_path / "gauss", 3
    src.mkdir()
    lon, lat = _cube_lonlat(N)
    ak, bk = np.linspace(500.0, 0.0, km + 1), np.linspace(0.0, 1.0, km + 1)
    np.savez(src / "grid_static.npz", lon_deg=lon, lat_deg=lat, ptop_pa=ak[0], ak_pa=ak, bk=bk,
             surface_height_m=1000.0 * np.cos(np.deg2rad(lat)) ** 2)
    (src / "settings.json").write_text('{"hours": 3.0, "n_shards": 1}')
    xr.Dataset(coords={"plev": np.array([5e4, 1e5])}).to_zarr(
        str(src / "1957-01-01T00.zarr"), mode="w")

    def read(ds, tag):
        shape = (6, N, N, km)
        ramp = np.arange(km) + (10.0 if tag == "state" else 0.0)
        full = lambda c: np.broadcast_to(c + ramp, shape)  # noqa: E731
        inner = dict(delp=np.full(shape, 3.0e4), delz=full(-900.0), pt=full(250.0),
                     w=full(0.0), q=full(0.0) * 1e-3)
        return None, inner, (np.zeros(shape), np.zeros(shape))

    monkeypatch.setattr(remap, "native_reader", lambda _: (None, None, read))
    args = ["--samples", str(src), "--out-dir", str(out), "--n-max", "10", "--dealiasing",
            "quadratic", "--shard", "0", "--n-shards", "1", "--native"]
    remap.main(args)
    static = np.load(out / "grid_static.npz")
    names = list(static["channels"])
    assert len(names) == 1 + 6 * km and names[:2] == ["ps", "u_00"] and names[-1] == "q_02"
    assert static["plev_pa"].size == 0
    np.testing.assert_array_equal(static["ak_pa"], ak)
    ds = xr.open_zarr(str(out / "1957-01-01T00.zarr"))
    for tag, first in (("x", 0.0), ("y", 10.0)):
        a = ds[tag].values
        assert a.shape == (grid.n_lat, grid.n_lon, len(names)) and a.dtype == np.float32
        for name, want in (("ps", 500.0 + 9.0e4), ("t_02", 252.0 + first), ("w_01", 1.0 + first),
                           ("delz_00", -900.0 + first), ("q_01", 1e-3 * (1.0 + first)),
                           ("u_01", 0.0)):
            np.testing.assert_allclose(a[..., names.index(name)], want, rtol=1e-6, atol=1e-6)
    # the pressure-level form of the same samples is another dataset
    with pytest.raises((SystemExit, KeyError)):
        remap.main(args[:-1])
