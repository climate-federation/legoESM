"""Per-cell subgrid orography over each Voronoi cell's footprint.

* Against a brute-force reference (nearest-generator owner, spherical-area
  weights, weighted std of max(z, 0) per cell) on a synthetic 0.5 degree field.
* Chunking does not change the result.
* A field constant inside every cell has sgh 0 there.
* Residual below a cutoff of N local cell spacings (#1712): brute force,
  between-cell relief, smooth long wave, uniform field, refusals, builder.
* The per-cell file is refused on another mesh or with the wrong length; the
  builder script writes what the loader reads.
"""
import numpy as np
import pytest

pytest.importorskip("scipy")

from legoesm.grids.topography import (  # noqa: E402
    _source_cell_areas, load_subgrid_orography_cells, subgrid_orography_per_cell)
from legoesm.grids.voronoi import create_voronoi_mesh  # noqa: E402


def _source():
    lat = np.arange(-89.75, 90.0, 0.5)
    lon = np.arange(0.25, 360.0, 0.5)
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    z = 3000.0 * np.sin(3 * lo) * np.cos(la) ** 2 + 800.0 * np.cos(7 * la) - 200.0
    return lat, lon, z


def test_matches_brute_force_and_chunking():
    from scipy.spatial import cKDTree
    mesh = create_voronoi_mesh(2, lloyd_iterations=0)
    lat, lon, z = _source()
    clat, clon = np.asarray(mesh.latCell, float), np.asarray(mesh.lonCell, float)
    sgh, mean, cnt = subgrid_orography_per_cell(
        clat, clon, lat, lon, lambda a, b: z[a:b], rows_per_chunk=37)
    sgh2, _, _ = subgrid_orography_per_cell(
        clat, clon, lat, lon, lambda a, b: z[a:b], rows_per_chunk=360)
    np.testing.assert_allclose(sgh, sgh2, rtol=1e-10, atol=1e-8)
    # brute force
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    cx = np.stack([np.cos(clat) * np.cos(clon), np.cos(clat) * np.sin(clon), np.sin(clat)], -1)
    own = cKDTree(cx).query(xyz)[1]
    w = _source_cell_areas(lat, lon).ravel()
    h = np.maximum(z, 0.0).ravel()
    for c in range(0, mesh.nCells, 17):
        m = own == c
        mu = np.sum(w[m] * h[m]) / np.sum(w[m])
        sd = np.sqrt(np.sum(w[m] * (h[m] - mu) ** 2) / np.sum(w[m]))
        assert cnt[c] == m.sum()
        np.testing.assert_allclose(mean[c], mu, rtol=1e-10)
        np.testing.assert_allclose(sgh[c], sd, rtol=1e-7, atol=1e-6)


def test_constant_inside_cells_gives_zero():
    from scipy.spatial import cKDTree
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    lat, lon, _ = _source()
    clat, clon = np.asarray(mesh.latCell, float), np.asarray(mesh.lonCell, float)
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    cx = np.stack([np.cos(clat) * np.cos(clon), np.cos(clat) * np.sin(clon), np.sin(clat)], -1)
    own = cKDTree(cx).query(xyz)[1].reshape(la.shape)
    z = 100.0 * own.astype(float)
    sgh, mean, _ = subgrid_orography_per_cell(clat, clon, lat, lon, lambda a, b: z[a:b])
    # one-pass variance in float64: cancellation of E[h^2] - mean^2 leaves
    # about 1e-3 m at 4,100 m mean (documented in the function)
    assert np.max(sgh) < 1e-2
    np.testing.assert_allclose(mean, 100.0 * np.arange(mesh.nCells), atol=1e-8)


def test_nonfinite_source_refused():
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    lat, lon, z = _source()
    z = z.copy()
    z[10, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        subgrid_orography_per_cell(np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
                                   lat, lon, lambda a, b: z[a:b])


def test_builder_and_loader(tmp_path):
    import xarray as xr
    from scripts.data.build_subgrid_orography_cells import build
    from legoesm.grids.voronoi_mesh_file import save_voronoi_mesh
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    mf = tmp_path / "m.npz"
    sha = save_voronoi_mesh(mesh, mf, resolution=1, lloyd_iterations=0)
    lat, lon, z = _source()
    # descending latitude, as ETOPO's GeoTransform suggests some files are
    xr.Dataset({"z": (("lat", "lon"), z[::-1].astype(np.float32))},
               coords={"lat": lat[::-1], "lon": lon}).to_netcdf(tmp_path / "s.nc")
    out = tmp_path / "sgh.npz"
    sgh, _, _ = build(str(mf), sha, str(tmp_path / "s.nc"), str(out), rows_per_chunk=50)
    ref, _, _ = subgrid_orography_per_cell(
        np.asarray(mesh.latCell), np.asarray(mesh.lonCell), lat, lon,
        lambda a, b: z.astype(np.float32)[a:b])
    np.testing.assert_allclose(sgh, ref, rtol=1e-10)
    got = load_subgrid_orography_cells(out, mesh.nCells, sha)
    np.testing.assert_array_equal(got, sgh)
    # an MPI rank's owned-then-halo cells, in the partition's order
    from legoesm.parallel.voronoi_partition import partition_voronoi_mesh
    part = partition_voronoi_mesh(mesh, 4, 1, halo_depth=1)
    got_r = load_subgrid_orography_cells(out, mesh.nCells, sha,
                                         cells=part.local_cells)
    np.testing.assert_array_equal(got_r, sgh[np.asarray(part.local_cells)])
    assert got_r.shape[0] < mesh.nCells
    with pytest.raises(ValueError, match="built for mesh"):
        load_subgrid_orography_cells(out, mesh.nCells, "f" * 64)
    with pytest.raises(ValueError, match="shape"):
        load_subgrid_orography_cells(out, mesh.nCells + 1, sha)


def test_per_cell_file_refused_with_ifs_vdf():
    """ifs_vdf reads SSO_STDH_FILT from a netCDF file; a per-cell .npz has only sgh."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=3, vertical_coord="sigma"),
        dycore=DycoreConfig(dt=600.0, model_type="hydrostatic", discretization="mpas"),
        topography="flat", radiation="gray", days=1,
        turbulence="ifs_vdf", subgrid_orography_path="sgh.npz")
    with pytest.raises(ValueError, match="per-cell .npz"):
        cfg.validate_strict()


# --- residual below an effective-resolution cutoff (#1712) ------------------

def _mesh_arrays(level):
    mesh = create_voronoi_mesh(level, lloyd_iterations=0)
    return (mesh, np.asarray(mesh.latCell, float), np.asarray(mesh.lonCell, float),
            np.asarray(mesh.areaCell, float))


def test_residual_matches_brute_force():
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    mesh, clat, clon, area = _mesh_arrays(3)
    lat, lon, z = _source()
    sgh, mean, _ = subgrid_orography_per_cell(clat, clon, lat, lon, lambda a, b: z[a:b])
    got = residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, 3.5)
    solid = area * 4 * np.pi / area.sum()
    for c in range(0, mesh.nCells, 13):
        # great-circle distance by the haversine-free arccos of the dot product
        d = np.arccos(np.clip(np.sin(clat[c]) * np.sin(clat) + np.cos(clat[c])
                              * np.cos(clat) * np.cos(clon - clon[c]), -1, 1))
        m = d <= 1.75 * np.sqrt(solid[c])
        assert m.sum() > 1
        s = np.sum(area[m] * mean[m]) / np.sum(area[m])
        np.testing.assert_allclose(got[c], np.hypot(sgh[c], mean[c] - s), rtol=1e-10)
    # never below the footprint field; strictly above it somewhere
    assert np.all(got >= sgh - 1e-12) and np.any(got > sgh * 1.01 + 1.0)


def test_residual_sees_between_cell_relief_the_footprint_misses():
    """Constant inside each cell, alternating cell means: the footprint field is
    0 everywhere (it cannot see relief at the cell scale), the residual is
    |mean - S| > 0.  Index parity is not a spatial 2-colouring (none exists on
    a hexagonal mesh), so a minority of discs hold one parity and get 0; the
    typical cell is asserted (VOTED: median, author/GLM)."""
    from scipy.spatial import cKDTree
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    mesh, clat, clon, area = _mesh_arrays(2)
    lat, lon, _ = _source()
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    cx = np.stack([np.cos(clat) * np.cos(clon), np.cos(clat) * np.sin(clon), np.sin(clat)], -1)
    own = cKDTree(cx).query(xyz)[1].reshape(la.shape)
    cell_h = np.where(np.arange(mesh.nCells) % 2 == 0, 1000.0, 0.0)
    z = cell_h[own]
    sgh, mean, _ = subgrid_orography_per_cell(clat, clon, lat, lon, lambda a, b: z[a:b])
    assert np.max(sgh) < 1e-2
    got = residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, 3.5)
    assert np.median(got) > 100.0, np.median(got)


def test_residual_never_removes_within_cell_slope():
    """A smooth wavenumber-1 field is resolved by the model at any cutoff, yet
    the per-cell residual keeps the footprint variance (S_c is constant inside
    a cell): residual >= footprint everywhere."""
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    _, clat, clon, area = _mesh_arrays(3)
    lat = np.arange(-89.75, 90.0, 0.5)
    lon = np.arange(0.25, 360.0, 0.5)
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    z = 2000.0 + 1500.0 * np.cos(la) * np.cos(lo)
    sgh, mean, _ = subgrid_orography_per_cell(clat, clon, lat, lon, lambda a, b: z[a:b])
    got = residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, 3.5)
    assert np.all(got >= sgh - 1e-12) and np.median(sgh) > 10.0


def test_residual_of_uniform_and_refusals():
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    _, clat, clon, area = _mesh_arrays(2)
    sgh = np.linspace(0.0, 50.0, clat.size)
    mean = np.full(clat.size, 700.0)
    got = residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, 3.5)
    np.testing.assert_allclose(got, sgh, atol=1e-9)
    for bad in (2.0, 1.5):   # first ring at ~1.07 dx: radius 1.0 dx holds the cell only
        with pytest.raises(ValueError, match="only the cell itself"):
            residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, bad)
    for bad in (0.0, float("nan")):
        with pytest.raises(ValueError, match="finite and > 0"):
            residual_subgrid_orography_per_cell(sgh, mean, clat, clon, area, bad)
    with pytest.raises(ValueError, match="share one shape"):
        residual_subgrid_orography_per_cell(sgh[:-1], mean, clat, clon, area, 3.5)
    with pytest.raises(ValueError, match="share one shape"):
        residual_subgrid_orography_per_cell(sgh, mean, clat, clon[:1], area, 3.5)


def test_builder_residual_option(tmp_path):
    import json
    import xarray as xr
    from scripts.data.build_subgrid_orography_cells import build, main
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    from legoesm.grids.voronoi_mesh_file import save_voronoi_mesh
    mesh = create_voronoi_mesh(1, lloyd_iterations=0)
    mf = tmp_path / "m.npz"
    sha = save_voronoi_mesh(mesh, mf, resolution=1, lloyd_iterations=0)
    lat, lon, z = _source()
    xr.Dataset({"z": (("lat", "lon"), z)},
               coords={"lat": lat, "lon": lon}).to_netcdf(tmp_path / "s.nc")
    foot, mean, _ = build(str(mf), sha, str(tmp_path / "s.nc"), str(tmp_path / "f.npz"))
    out = tmp_path / "r.npz"
    main(["--mesh-file", str(mf), "--mesh-sha256", sha, "--source", str(tmp_path / "s.nc"),
          "--out", str(out), "--resolved-cutoff-dx", "3.5"])
    ref = residual_subgrid_orography_per_cell(
        foot, mean, np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
        np.asarray(mesh.areaCell), 3.5)
    got = load_subgrid_orography_cells(out, mesh.nCells, sha)
    np.testing.assert_allclose(got, ref, rtol=1e-12)
    assert not np.allclose(got, foot)
    with np.load(out) as d:
        np.testing.assert_allclose(d["sgh_footprint"], foot, rtol=1e-12)
        assert json.loads(str(d["metadata"][()]))["resolved_cutoff_dx"] == 3.5
    with np.load(tmp_path / "f.npz") as d:
        assert set(d.files) == {"sgh", "mean_elev", "n_src", "mesh_sha256", "metadata"}
        assert "resolved_cutoff_dx" not in json.loads(str(d["metadata"][()]))


def test_plot_helpers_1712():
    import importlib.util
    from pathlib import Path
    p = Path(__file__).resolve().parents[2] / "scripts/plot/plot_sso_residual_cells_1712.py"
    spec = importlib.util.spec_from_file_location("plot1712", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lat = np.array([90.0, 45.0, -50.0, 10.0])
    area = np.ones(4)
    z = mod.zonal(np.array([4.0, 2.0, 1.0, 3.0]), lat, area, np.arange(-90.0, 90.1, 45.0))
    np.testing.assert_allclose(z, [1.0, np.nan, 3.0, 3.0])   # empty bin NaN; 90N kept
    land = np.array([True, True, True, False])
    r = mod.ratios({"old": np.ones(4), "x": np.array([2.0, 1.0, 3.0, 99.0])},
                   lat, area, land)
    np.testing.assert_allclose(r["global"]["x"], (4 + 1 + 9) / 3)
    np.testing.assert_allclose(r["40-60S"]["x"], 9.0)
    with pytest.raises(ValueError, match="baseline"):   # empty 40-60S band
        mod.ratios({"old": np.ones(4)}, lat, area, np.array([True, True, False, True]))
    with pytest.raises(ValueError, match="baseline"):   # zero baseline
        mod.ratios({"old": np.zeros(4)}, lat, area, land)


@pytest.mark.parametrize("field", ["sgh", "mean"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_residual_rejects_nonfinite_helper_inputs(field, bad):
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    _, lat, lon, area = _mesh_arrays(1)
    values = {"sgh": np.ones(lat.size), "mean": np.ones(lat.size),
              "lat": lat.copy(), "lon": lon.copy()}
    values[field][0] = bad
    with pytest.raises(ValueError, match="finite"):
        residual_subgrid_orography_per_cell(
            values["sgh"], values["mean"], values["lat"], values["lon"], area, 3.5)


def test_residual_queries_one_centre_at_a_time(monkeypatch):
    from scipy import spatial
    from legoesm.grids.topography import residual_subgrid_orography_per_cell
    _, lat, lon, area = _mesh_arrays(2)
    original = spatial.cKDTree
    calls = []

    class QueryControl:
        def __init__(self, xyz):
            self.tree = original(xyz)

        def query_ball_point(self, xyz, radius):
            # Planted whole-sphere cutoff would otherwise materialise n*n indices.
            assert np.shape(xyz) == (3,)
            calls.append(1)
            return self.tree.query_ball_point(xyz, radius)

    monkeypatch.setattr(spatial, "cKDTree", QueryControl)
    mean = np.arange(lat.size, dtype=float)
    sgh = np.linspace(1., 50., lat.size)
    got = residual_subgrid_orography_per_cell(sgh, mean, lat, lon, area, 1e6)
    np.testing.assert_allclose(got, np.hypot(sgh, mean - np.average(mean, weights=area)),
                               rtol=1e-12, atol=1e-8)
    assert len(calls) == lat.size


@pytest.mark.parametrize("kind", ["exact", "implicit_suffix", "symlink", "dangling"])
def test_builder_refuses_existing_output_before_reading(tmp_path, kind):
    from scripts.data.build_subgrid_orography_cells import build
    target = tmp_path / "existing.npz"
    sentinel = b"existing terrain must survive"
    target.write_bytes(sentinel)
    out = target
    if kind == "implicit_suffix":
        out = target.with_suffix("")
    elif kind in ("symlink", "dangling"):
        out = tmp_path / "link.npz"
        out.symlink_to(target if kind == "symlink" else tmp_path / "absent.npz")
    with pytest.raises(FileExistsError, match="refusing existing output"):
        build("missing mesh", "missing hash", "missing source", out)
    assert target.read_bytes() == sentinel
    if kind in ("symlink", "dangling"):
        assert out.is_symlink()


def test_builder_exclusive_create_closes_output_race(tmp_path, monkeypatch):
    import xarray as xr
    from scripts.data.build_subgrid_orography_cells import build
    from legoesm.grids import topography
    from legoesm.grids.voronoi_mesh_file import save_voronoi_mesh
    mesh, _, _, _ = _mesh_arrays(1)
    mf = tmp_path / "mesh.npz"
    sha = save_voronoi_mesh(mesh, mf, resolution=1, lloyd_iterations=0)
    lat, lon, z = _source()
    source = tmp_path / "source.nc"
    xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lat, "lon": lon}).to_netcdf(source)
    out = tmp_path / "race.npz"
    original = topography.subgrid_orography_per_cell

    def plant_output(*args, **kwargs):
        result = original(*args, **kwargs)
        out.write_bytes(b"competing writer")
        return result

    monkeypatch.setattr(topography, "subgrid_orography_per_cell", plant_output)
    with pytest.raises(FileExistsError):
        build(mf, sha, source, out)
    assert out.read_bytes() == b"competing writer"


def test_plot_model_terrain_roundtrip(tmp_path):
    import json
    import xarray as xr
    from scipy.spatial import cKDTree
    from scripts.data.build_subgrid_orography_cells import build
    from scripts.plot.plot_sso_residual_cells_1712 import main
    from legoesm import constants
    from legoesm.core.precision import get_policy
    from legoesm.grids.topography import load_real_topography, TopographyConfig
    from legoesm.grids.voronoi_mesh_file import save_voronoi_mesh
    mesh, clat, clon, area = _mesh_arrays(1)
    mf = tmp_path / "mesh.npz"
    sha = save_voronoi_mesh(mesh, mf, resolution=1, lloyd_iterations=0)
    lat, lon, z = _source()
    source = tmp_path / "source.nc"
    xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lat, "lon": lon}).to_netcdf(source)
    old = tmp_path / "old.npz"
    foot, mean, _ = build(mf, sha, source, old)
    output = tmp_path / "plot"
    argv = ["--mesh-file", str(mf), "--mesh-sha256", sha, "--source", str(source),
            "--old-cells", str(old), "--out-dir", str(output),
            "--precision", "fp64" if np.dtype(get_policy().storage).itemsize == 8 else "fp32",
            "--model-topography", str(source),
            "--model-land-mask-file", "",
            "--model-smoothing-passes", "4"]
    main(argv)
    rec = json.loads((output / "sgh_ratios_1712.json").read_text())
    phis, _ = load_real_topography(mesh, config=TopographyConfig(
        source="file", path=str(source), smoothing_passes=4, land_mask_path=""))
    model_height = np.asarray(phis).ravel() / constants.g
    # Independent fine-point RMS against the model height of each owner cell.
    lo, la = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    xyz = np.stack([np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)], -1).reshape(-1, 3)
    centres = np.stack([np.cos(clat)*np.cos(clon), np.cos(clat)*np.sin(clon), np.sin(clat)], -1)
    own = cKDTree(centres).query(xyz)[1]
    w = _source_cell_areas(lat, lon).ravel()
    diff = np.maximum(z, 0).ravel() - model_height[own]
    fine_mse = (np.bincount(own, weights=w*diff**2, minlength=mesh.nCells)
                / np.bincount(own, weights=w, minlength=mesh.nCells))
    land = mean > 0
    expected = np.sum(area[land]*fine_mse[land]) / np.sum(area[land]*foot[land]**2)
    np.testing.assert_allclose(rec["sgh2_ratio_vs_old"]["global"]["model"], expected, rtol=1e-12)
    assert rec["model_terrain"]["smoothing_passes"] == 4
    assert rec["input_sha256"][str(source)]
    assert len(rec["git_sha"]) == 40
    assert (output / "sso_residual_cells_1712.png").stat().st_size > 0
    # Both default and opt-in plot paths refuse collisions through the builder.
    before = old.read_bytes()
    with pytest.raises(FileExistsError):
        main(argv)
    assert old.read_bytes() == before
