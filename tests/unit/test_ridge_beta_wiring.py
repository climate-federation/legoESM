"""Wiring of the CAM6 beta-ridge GWD (``gravity_wave_drag='ridge_beta'``):
the topography loader, the factory dispatch, the MPAS bridge, the partition
helpers, ExperimentConfig validation and the run_amip CLI round trip."""
from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag import integration as gwd_int  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag.config import (  # noqa: E402
    GravityWaveDragConfig,
)
from legoesm.atmosphere.physics.gravity_wave_drag.ridge_beta import ridge_beta_gwd  # noqa: E402
from legoesm.grids.topography import load_ridge_beta  # noqa: E402

NRDG = 16


def _topo_file(tmp_path, *, drop=None):
    """A small CAM-like topo file: 4 x 8 boxes, ridge values encode the box."""
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    lon = np.arange(8) * 45.0
    box = np.arange(32, dtype=float).reshape(4, 8)
    r = np.arange(NRDG, dtype=float)[:, None, None]
    ds = xr.Dataset(
        {"MXDIS": (("nrdg", "lat", "lon"), 100.0 * box + r),
         "ANGLL": (("nrdg", "lat", "lon"), 10.0 * r + 0 * box),
         "ANIXY": (("nrdg", "lat", "lon"), 0.5 + 0 * r + 0 * box),
         "HWDTH": (("nrdg", "lat", "lon"), 20.0 + r + 0 * box),
         "CLNGT": (("nrdg", "lat", "lon"), 80.0 + r + 0 * box),
         "GBXAR": (("lat", "lon"), 1e-3 * (1.0 + box))},
        coords={"lat": lat, "lon": lon})
    if drop:
        ds = ds.drop_vars(drop)
    p = tmp_path / "topo.nc"
    ds.to_netcdf(p)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


class _Mesh:
    def __init__(self, lat_deg, lon_deg):
        self.latCell = np.deg2rad(np.asarray(lat_deg, float))
        self.lonCell = np.deg2rad(np.asarray(lon_deg, float))


def test_loader_copies_the_nearest_box_and_converts_gbxar(tmp_path):
    p, sha = _topo_file(tmp_path)
    mesh = _Mesh([21.0, -58.0, 59.0], [44.0, 350.0, 181.0])
    r = np.asarray(load_ridge_beta(mesh, str(p), sha))
    assert r.shape == (3, 6, NRDG)
    boxes = (2 * 8 + 1, 0 * 8 + 0, 3 * 8 + 4)        # nearest (lat, lon) box per cell
    for c, b in enumerate(boxes):
        np.testing.assert_array_equal(r[c, 0], 100.0 * b + np.arange(NRDG))
        np.testing.assert_allclose(r[c, 5], 1e-3 * (1.0 + b) * (constants.R_earth / 1e3) ** 2,
                                   rtol=1e-15)
    np.testing.assert_array_equal(r[0, 1], 10.0 * np.arange(NRDG))
    assert load_ridge_beta(None, str(p), sha) is None


def test_loader_refuses_bad_files(tmp_path):
    p, sha = _topo_file(tmp_path)
    with pytest.raises(ValueError, match="checksum"):
        load_ridge_beta(None, str(p), "0" * 64)
    with pytest.raises(ValueError, match="SHA256"):
        load_ridge_beta(None, str(p), "abc")
    with pytest.raises(ValueError, match="existing"):
        load_ridge_beta(None, str(tmp_path / "missing.nc"), sha)
    q, sq = _topo_file(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path,
                       drop=["HWDTH"])
    with pytest.raises(ValueError, match="HWDTH"):
        load_ridge_beta(None, str(q), sq)


def test_dispatch_and_lane_guard():
    name, fn, sub = gwd_int.get_gwd_fn(GravityWaveDragConfig(scheme="ridge_beta"))
    assert name == "ridge_beta" and fn is ridge_beta_gwd
    assert sub == GravityWaveDragConfig().ridge_beta
    for mt in ("hydrostatic", "nonhydrostatic", "spectral_pe"):
        with pytest.raises(ValueError, match="MPAS column lane"):
            gwd_int.make_gwd_physics(GravityWaveDragConfig(scheme="ridge_beta"), mt, 300.0)
    with pytest.raises(ValueError, match="Non-composable"):
        gwd_int.get_gwd_fn(GravityWaveDragConfig(scheme="ridge_beta+hines"))
    with pytest.raises(ValueError, match="Unknown GWD scheme"):
        gwd_int.get_gwd_fn(GravityWaveDragConfig(scheme="ridge_betaa"))


@pytest.fixture(scope="module")
def mpas_setup():
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)
    coord = make_cam6_l32_levels()
    state = held_suarez_init_mpas(mesh, coord, T_init=290.0, perturbation_amplitude=0.0)
    ncell, nlev = state.T.data.shape
    rng = np.random.default_rng(0)
    u_edge = jnp.asarray(8.0 + rng.standard_normal(state.u.data.shape) * 4.0)
    T = jnp.asarray(290.0 - 40.0 * np.linspace(1.0, 0.0, nlev)[None, :]
                    + rng.standard_normal((ncell, nlev)))
    state = state._replace(
        u=state.u.replace(data=u_edge), T=state.T.replace(data=T),
        tracers={"q_v": state.T.replace(data=jnp.full((ncell, nlev), 0.004),
                                        name="q_v", units="kg/kg")})
    ridge = np.zeros((ncell, 6, NRDG))
    ridge[:, 0, :3] = [1500.0, 900.0, 400.0]       # MXDIS [m]
    ridge[:, 1, :3] = [30.0, 100.0, 160.0]         # ANGLL [deg]
    ridge[:, 2, :3] = 0.8                          # ANIXY
    ridge[:, 3, :3] = [20.0, 40.0, 10.0]           # HWDTH [km]
    ridge[:, 4, :3] = [150.0, 100.0, 60.0]         # CLNGT [km]
    ridge[:, 5, :] = 5.0e4                         # GBXAR [km^2]
    return mesh, coord, state, jnp.asarray(ridge)


def test_mpas_bridge_runs_and_needs_ridges(mpas_setup):
    mesh, coord, state, ridge = mpas_setup
    fn = gwd_int._make_mpas_gwd(GravityWaveDragConfig(scheme="ridge_beta"), 1800.0)
    with pytest.raises(ValueError, match="ridge_beta"):
        fn(state, mesh, coord)
    tend, _ = fn(state, mesh._replace(ridge_beta=ridge), coord)
    assert float(jnp.abs(tend.du_dt.data).max()) > 0.0, "vacuous: no drag"
    assert bool(jnp.all(jnp.isfinite(tend.dT_dt.data)))
    assert tend.tracer_tendencies is not None and "q_v" in tend.tracer_tendencies
    # zero ridges (the padded ghost-cell fill, GBXAR = 0) give exactly no drag
    tz, _ = fn(state, mesh._replace(ridge_beta=jnp.zeros_like(ridge)), coord)
    assert bool(jnp.all(tz.du_dt.data == 0.0)) and bool(jnp.all(tz.dT_dt.data == 0.0))


def test_partition_helpers_carry_ridges():
    """Every mesh rebuild that carries the GWD's SSO std carries the ridges
    identically (local mesh, sharding pad, sharding reorder, local pad); the
    test_ifs_vdf_route pattern, with ghost cells zero in both."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.sharded_dynamics import _pad_local_mesh_to
    from legoesm.parallel.voronoi_partition import (
        _pad_voronoi_for_sharding, build_local_mesh, partition_voronoi_mesh,
        reorder_voronoi_for_sharding)
    mesh = create_voronoi_mesh(2, lloyd_iterations=0)
    f = jnp.linspace(1.0, 2.0, int(mesh.nCells))
    mesh = mesh._replace(subgrid_topo_stddev=f,
                         ridge_beta=f[:, None, None] * jnp.ones((1, 6, NRDG)))
    lm = build_local_mesh(mesh, partition_voronoi_mesh(mesh, 2, 0))
    outs = [lm, _pad_voronoi_for_sharding(mesh, 7), reorder_voronoi_for_sharding(mesh, 7),
            reorder_voronoi_for_sharding(mesh, 7, edge_order="block"),
            _pad_local_mesh_to(lm, int(lm.nCells) + 3, int(lm.nEdges) + 5, int(lm.nVertices) + 4)]
    for m in outs:
        assert m.ridge_beta is not None and m.ridge_beta.shape == (int(m.nCells), 6, NRDG)
        for i in range(6):
            np.testing.assert_array_equal(np.asarray(m.ridge_beta[:, i, 3]),
                                          np.asarray(m.subgrid_topo_stddev))


def test_experiment_config_validation_and_round_trip(tmp_path):
    from legoesm.driver.config import ExperimentConfig, VALID_GWD
    assert "ridge_beta" in VALID_GWD
    msg = str(pytest.raises(ValueError, ExperimentConfig(
        gravity_wave_drag="ridge_beta").validate_strict).value)
    assert "gwd_ridge_path" in msg
    p, sha = _topo_file(tmp_path)
    cfg = ExperimentConfig(gravity_wave_drag="ridge_beta", gwd_ridge_path=str(p),
                           gwd_ridge_sha256="0" * 64)
    assert "checksum" in str(pytest.raises(ValueError, cfg.validate_strict).value)
    cfg = cfg._replace(gwd_ridge_sha256=sha)
    back = ExperimentConfig.from_amip_config(cfg.to_amip_config())
    assert (back.gwd_ridge_path, back.gwd_ridge_sha256) == (str(p), sha)


def test_run_amip_cli_round_trip(tmp_path):
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    p, sha = _topo_file(tmp_path)
    args = build_arg_parser().parse_args(
        ["--gravity-wave-drag", "ridge_beta", "--gwd-ridge-file", str(p),
         "--gwd-ridge-sha256", sha])
    cfg = build_config_from_args(args)
    assert cfg.gravity_wave_drag == "ridge_beta"
    assert (cfg.gwd_ridge_path, cfg.gwd_ridge_sha256) == (str(p), sha)
    d = build_config_from_args(build_arg_parser().parse_args([]))
    assert (d.gwd_ridge_path, d.gwd_ridge_sha256) == ("", "")
    from legoesm.atmosphere.physics.gravity_wave_drag.config import RidgeBetaConfig
    from legoesm.driver.physics_pipeline import gwd_config_for
    assert gwd_config_for(cfg).ridge_beta == RidgeBetaConfig()
