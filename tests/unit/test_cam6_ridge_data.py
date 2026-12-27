"""Direct tests: ``scripts/data/build_cam6_ridges.py``, ``load_cam6_ridges``,
the mesh partition carry of ``oro_ridges`` and the run-config wiring of
``gravity_wave_drag: cam6_ridge``."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_cam6_ridges", REPO / "scripts/data/build_cam6_ridges.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _topo(path, mutate=None):
    import netCDF4
    lat = np.linspace(-90.0, 90.0, 19)
    lon = np.arange(0.0, 360.0, 20.0)
    rng = np.random.default_rng(1)
    shp = (16, lat.size, lon.size)
    f = {"MXDIS": rng.uniform(0, 900, shp), "ANGLL": rng.uniform(-180, 180, shp),
         "ANIXY": rng.uniform(0, 1, shp), "HWDTH": rng.uniform(1, 50, shp),
         "CLNGT": rng.uniform(1, 90, shp)}
    f["MXDIS"][12:] = 0.0
    f["ANGLL"][12:] = -9000.0
    gbxar = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None] * 2e-4 + 1e-6, shp[1:]).copy()
    if mutate:
        mutate(f, gbxar)
    with netCDF4.Dataset(path, "w") as d:
        for n, s in (("nrdg", 16), ("lat", lat.size), ("lon", lon.size)):
            d.createDimension(n, s)
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("GBXAR", "f8", ("lat", "lon"))[:] = gbxar
        for k, a in f.items():
            d.createVariable(k, "f8", ("nrdg", "lat", "lon"))[:] = a
    return lat, lon, f, gbxar


def test_build_and_load_take_the_box_containing_each_cell(tmp_path):
    from legoesm.grids.topography import CAM6_RIDGE_FIELDS, load_cam6_ridges
    b = _builder()
    lat, lon, f, gbxar = _topo(tmp_path / "topo.nc")
    out = tmp_path / "ridges.npz"
    b.main(["--topo", str(tmp_path / "topo.nc"), "--out", str(out)])
    man = json.loads(Path(f"{out}.manifest.json").read_text())
    assert man["fields"] == list(CAM6_RIDGE_FIELDS)
    # cells: box centres nudged inside their box, incl. the dateline wrap
    jj, ii = np.array([0, 3, 9, 18, 7]), np.array([0, 17, 5, 2, 0])
    clat = np.deg2rad(np.clip(lat[jj] + 4.0, -90, 90))
    clon = np.deg2rad(lon[ii] + np.array([9.0, 9.9, -9.0, 0.0, -9.9]))
    got = load_cam6_ridges(clat, clon, str(out))
    assert got.shape == (5, 16, 5)
    for n, (j, i) in enumerate(zip(jj, ii)):
        np.testing.assert_array_equal(got[n, :, 0], f["MXDIS"][:, j, i])
        np.testing.assert_array_equal(got[n, :, 1], f["ANGLL"][:, j, i])
        np.testing.assert_array_equal(got[n, :, 3], f["HWDTH"][:, j, i])
        np.testing.assert_allclose(
            got[n, :, 4], f["HWDTH"][:, j, i] * f["CLNGT"][:, j, i]
            / (gbxar[j, i] * (b.CAM_REARTH_M / 1000.0) ** 2), rtol=1e-14)
    # a changed file no longer matches its manifest
    with open(out, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(ValueError, match="does not match its manifest"):
        load_cam6_ridges(clat, clon, str(out))


@pytest.mark.parametrize("field, bad", [("mxdis", -1.0), ("hwdth", -1.0), ("area_frac", -0.1), ("angll", np.nan)])
def test_loader_refuses_bad_values_its_manifest_matches(tmp_path, field, bad):
    """The hash pins the file, not that its ridge values make sense."""
    import hashlib

    from legoesm.grids.topography import CAM6_RIDGE_FIELDS, load_cam6_ridges
    out, table = tmp_path / "ridges.npz", np.ones((19, 18, 16, 5))

    def load():
        np.savez(out, lat=np.linspace(-90.0, 90.0, 19), lon=np.arange(0.0, 360.0, 20.0), ridges=table)
        Path(f"{out}.manifest.json").write_text(json.dumps(
            {"npz_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))
        return load_cam6_ridges(np.zeros(1), np.zeros(1), str(out))

    assert load().shape == (1, 16, 5)
    table[3, 4, 5, CAM6_RIDGE_FIELDS.index(field)] = bad
    with pytest.raises(ValueError, match="ridge values must be finite"):
        load()


@pytest.mark.parametrize("bad", ["neg", "nan", "area", "angle"])
def test_builder_refuses_bad_input(tmp_path, bad):
    def mutate(f, gbxar):
        if bad == "neg":
            f["HWDTH"][0, 0, 0] = -1.0
        elif bad == "nan":
            f["ANIXY"][0, 0, 0] = np.nan
        elif bad == "area":
            gbxar[0, 0] = 0.0
        else:
            f["ANGLL"][0, 0, 0] = -9000.0
    _topo(tmp_path / "topo.nc", mutate)
    with pytest.raises(ValueError):
        _builder().build(str(tmp_path / "topo.nc"))


def test_partition_helpers_keep_the_ridge_table_on_its_cells():
    """Every mesh rebuild (rank-local, device padding, reordering) moves the
    ridge rows with their cells: row c is tagged with the same number as the
    already-carried per-cell SSO field."""
    import jax.numpy as jnp
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel import sharded_dynamics
    from legoesm.parallel.voronoi_partition import (
        _pad_voronoi_for_sharding, build_local_mesh, partition_voronoi_mesh,
        reorder_voronoi_for_sharding,
    )
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    tag = np.arange(1, mesh.nCells + 1, dtype=np.float64)
    rdg = tag[:, None, None] * np.ones((1, 16, 5)) + np.arange(5) / 10.0
    mesh = mesh._replace(subgrid_topo_stddev=jnp.asarray(tag), oro_ridges=jnp.asarray(rdg))

    def aligned(m, n_real=None):
        r, t = np.asarray(m.oro_ridges), np.asarray(m.subgrid_topo_stddev)
        assert r.shape == (t.size, 16, 5)
        real = t > 0
        assert real.sum() == (mesh.nCells if n_real is None else n_real)
        np.testing.assert_array_equal(r[real, 3, 0], t[real])
        np.testing.assert_array_equal(r[real, 7, 4], t[real] + 0.4)
        assert not r[~real].any()          # padded cells carry no ridge

    for rank in range(3):
        part = partition_voronoi_mesh(mesh, 3, rank)
        local = build_local_mesh(mesh, part)
        aligned(local, n_real=int(local.nCells))
        assert 0 < int(local.nCells) < mesh.nCells
        aligned(sharded_dynamics._pad_local_mesh_to(
            local, int(local.nCells) + 3, int(local.nEdges) + 5,
            int(local.nVertices) + 2), n_real=int(local.nCells))
    aligned(_pad_voronoi_for_sharding(mesh, 5))
    aligned(reorder_voronoi_for_sharding(mesh, 4, edge_order="block"))
    aligned(reorder_voronoi_for_sharding(mesh, 5, edge_order="owner"))


def test_cli_rows_reach_the_scheme_config_and_missing_table_is_refused():
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args,
    )
    from legoesm.atmosphere.physics.gravity_wave_drag.config import CAM6RidgeConfig
    from legoesm.driver.config import CAM6_RIDGE_DECK_FIELDS
    from legoesm.driver.physics_pipeline import gwd_config_for
    parser = build_arg_parser()
    base = ["--dataset", "analytical", "--gravity-wave-drag", "cam6_ridge"]
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--oro-ridge-file", "/x/ridges.npz"]), parser))
    assert cfg.oro_ridge_path == "/x/ridges.npz"
    # the rows default to the CAM6 namelist values of the scheme config
    assert gwd_config_for(cfg).cam6_ridge == CAM6RidgeConfig()
    assert set(CAM6_RIDGE_DECK_FIELDS) <= set(CAM6RidgeConfig._fields)
    cfg2 = build_config_from_args(_postprocess_args(parser.parse_args(
        base + ["--oro-ridge-file", "/x/r.npz", "--cam6-ridge-effgw-rdg", "0.5",
                "--cam6-ridge-n-rdg", "6", "--cam6-ridge-prndl", "0.25"]), parser))
    rc = gwd_config_for(cfg2).cam6_ridge
    assert (rc.effgw_rdg, rc.n_rdg, rc.prndl) == (0.5, 6, 0.25)
    assert isinstance(rc.n_rdg, int)
    cfg3 = build_config_from_args(_postprocess_args(parser.parse_args(base), parser))
    with pytest.raises(ValueError, match="needs oro_ridge_path"):
        cfg3.validate_strict()
    for bad in (["--cam6-ridge-fr-c", "1.2"], ["--cam6-ridge-fr-c", "0"],
                ["--cam6-ridge-frx0", "3.0"], ["--cam6-ridge-n-rdg", "0"]):
        c = build_config_from_args(_postprocess_args(parser.parse_args(
            base + ["--oro-ridge-file", "/x/r.npz"] + bad), parser))
        with pytest.raises(ValueError, match="cam6_ridge rows need"):
            c.validate_strict()
