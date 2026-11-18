"""CMOR ``tauu`` and the cloud profiles ``cl``/``cli``/``clw`` on the MPAS lane.

The ESMValTool evaluation suite plots all four, and the MPAS CMOR feed
(``DiagnosticCollector.feed_cmip_accumulators_native``, the symbol this lane
executes) published none of them.

* ``tauu`` is the eastward surface stress the MPAS turbulence bridge hands its
  kernel, exported with the CMOR sign: the stress ON THE SURFACE, positive
  down, so a westerly wind gives ``tauu > 0``.  The bulk laws' ``tau_x`` is the
  stress on the atmosphere (opposing the wind); a sign slip here would
  publish a confident, mirror-image wind-stress map.
* ``cl``/``cli``/``clw`` come from the same cloud call as ``clwvi``/``clivi``,
  so their model-level column integrals must reproduce those paths.
"""
from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.atmosphere.physics.clouds.config import build_cloud_config
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.integration import (
    _make_mpas_turbulence,
    schemes_accepting_surface_flux,
)
from legoesm.driver.diagnostics import DiagnosticCollector
from legoesm.grids.factory import create_grid

NLEV = 6


# ---------------------------------------------------------------------------
# tauu: sign and magnitude at the turbulence bridge
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mpas_mesh():
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)


@pytest.fixture(scope="module")
def sigma_coord():
    from legoesm.grids.vertical import create_sigma_coordinate
    return create_sigma_coordinate(8, sigma_top=0.05)


def _zonal_state(mesh, sigma_coord, u_east):
    """A resting Held-Suarez column with a UNIFORM zonal wind ``u_east``.

    Edge-normal velocity of a uniform eastward field: ``u_east *
    cos(angleEdge)`` (the bridge's own cell->edge projection, ``du_normal =
    du_east cos + dv_north sin``).
    """
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_mpas,
    )
    st = held_suarez_init_mpas(
        mesh, sigma_coord, T_init=290.0, perturbation_amplitude=0.0)
    ncell, nlev = st.T.data.shape
    u_e = u_east * jnp.cos(jnp.asarray(mesh.angleEdge))[:, None] * jnp.ones(
        (1, nlev))
    return st._replace(
        u=st.u.replace(data=u_e),
        tracers={"q_v": jnp.full((ncell, nlev), 0.008)})


def _land_forcing(ncell, **extra):
    """The prescribed-land hand-over that routes the BULK stress through the
    bridge (the production lane: ts_fluxes channels)."""
    return dict(
        T_sfc=jnp.full((ncell,), 290.0),
        shflx_land=jnp.full((ncell,), 20.0),
        lhflx_land=jnp.full((ncell,), 50.0),
        evap_land=jnp.full((ncell,), 50.0 / constants.L_v),
        **extra)


def _tend(fn, st, mesh, sc, forcing):
    out = fn(st, mesh, sc, forcing=forcing)
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.parametrize("scheme", schemes_accepting_surface_flux())
@pytest.mark.parametrize("u_east", [10.0, -10.0])
def test_tauu_follows_the_wind_on_the_bulk_path(mpas_mesh, sigma_coord,
                                                scheme, u_east):
    """Westerly -> tauu > 0, easterly -> tauu < 0, |tauu| ~ rho Cd U^2."""
    st = _zonal_state(mpas_mesh, sigma_coord, u_east)
    ncell = st.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme=scheme), 300.0,
                               f_land=jnp.zeros((ncell,)))
    t = _tend(fn, st, mpas_mesh, sigma_coord, _land_forcing(ncell))
    assert t.tauu_sfc is not None, "the bridge did not export tauu"
    assert t.tauu_sfc.units == "Pa"
    tauu = np.asarray(t.tauu_sfc.data)
    assert tauu.shape == (ncell,)
    # The cell wind the kernel sees: a uniform "eastward" field reconstructs
    # to ~0 at a polar cell (east is undefined there), so the sign is tested
    # against the reconstructed eastward wind, cell by cell.
    from legoesm.grids.voronoi import reconstruct_cell_velocity
    u_cell = np.asarray(reconstruct_cell_velocity(st.u.data, mpas_mesh)[0])[:, -1]
    windy = np.abs(u_cell) > 0.5 * abs(u_east)
    assert windy.sum() > 0.8 * ncell
    assert np.all(np.sign(tauu[windy]) == np.sign(u_east)), (
        f"{scheme}: tauu must have the sign of the zonal wind "
        f"(u={u_east}); got range [{tauu.min()}, {tauu.max()}]")
    assert np.all(tauu * u_cell >= 0.0)
    # Physical magnitude for 10 m/s over the sea: rho ~1.2, Cd ~1e-3..2e-3
    # gives 0.1-0.3 Pa.  Bounded generously; an order-of-magnitude slip
    # (kinematic m2/s2 instead of Pa, a missing rho) falls outside.
    assert (0.03 < np.abs(tauu[windy]).min()
            and np.abs(tauu).max() < 1.0), tauu
    # Same sign as the momentum the scheme REMOVES: the lowest-level wind is
    # decelerated, i.e. u_low * du_low < 0 summed over the edges.
    du_low = np.asarray(t.du_dt.data)[:, -1]
    u_low = np.asarray(st.u.data)[:, -1]
    assert np.sum(u_low * du_low) < 0.0


@pytest.mark.parametrize("scheme", schemes_accepting_surface_flux())
def test_tauu_over_rough_land_is_the_land_stress(mpas_mesh, sigma_coord,
                                                 scheme):
    """Westerly wind over a ROUGH land surface (land_stress_from_land): the
    published tauu is the land model's stress magnitude along the wind."""
    st = _zonal_state(mpas_mesh, sigma_coord, 10.0)
    ncell = st.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme=scheme), 300.0,
                               f_land=jnp.ones((ncell,)))
    forcing = _land_forcing(
        ncell, taumag_land=jnp.full((ncell,), 0.6),
        taumag_land_valid=jnp.full((ncell,), True),
        z0m_land=jnp.full((ncell,), 0.5), d_land=jnp.full((ncell,), 5.0))
    tauu = np.asarray(_tend(fn, st, mpas_mesh, sigma_coord, forcing)
                      .tauu_sfc.data)
    # Uniform westerly: the stress points along +x on the surface with the
    # handed magnitude, up to the Perot reconstruction of a uniform field.
    np.testing.assert_allclose(tauu, 0.6, rtol=2e-2)


def test_tauu_absent_when_the_kernel_computes_its_own_flux(mpas_mesh,
                                                           sigma_coord):
    """No hand-over -> no tauu (absent, not a zero plane)."""
    st = _zonal_state(mpas_mesh, sigma_coord, 10.0)
    ncell = st.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0)
    t = _tend(fn, st, mpas_mesh, sigma_coord,
              {"T_sfc": jnp.full((ncell,), 290.0)})
    assert t.tauu_sfc is None


def test_tauu_is_on_the_shared_slot_contract_and_accumulated():
    """The slot exists, the producers pick it up by name, and the per-step
    flux accumulator averages it (a slot outside ``SLOTS`` would publish
    the last step's instantaneous stress under a ``time: mean`` label)."""
    from legoesm.core.state import MPAS_SFC_DIAG_EXTRA_KEYS
    from legoesm.driver.model_driver import _MPASSfcFluxAccum, _sfc_diag_slot

    assert "tauu_sfc" in MPAS_SFC_DIAG_EXTRA_KEYS
    assert _sfc_diag_slot("tauu_sfc") in _MPASSfcFluxAccum.SLOTS


# ---------------------------------------------------------------------------
# The CMOR feed: tauu, cl, cli, clw
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mesh():
    return create_grid("mpas", 2, lloyd_iterations=10)


def _collector(mesh, cloud_config=None):
    sigma_full = np.linspace(0.05, 0.98, NLEV)
    dc = DiagnosticCollector(
        nlev=NLEV, sigma_full=sigma_full,
        dsigma=np.full(NLEV, 1.0 / NLEV),
        experiment_id="amip", monthly_means=True, cmip_output=True,
        n_days=30, cmip_resolution_deg=10.0, start_year=1979,
        cloud_config=cloud_config,
    )
    dc.set_cmip_grid_info(grid_type="mpas", grid=mesh, start_year=1979)
    return dc, sigma_full


def _fields(mesh, sigma_full):
    latc = np.asarray(mesh.latCell)
    n = int(mesh.nCells)
    T = 250.0 + 40.0 * sigma_full[None, :] + 10.0 * np.cos(latc)[:, None]
    q_v = 1.0e-3 * (1.0 - sigma_full)[None, :] * np.ones((n, 1))
    vert = np.exp(-((sigma_full - 0.55) ** 2) / 0.02)
    q_c = 3.0e-4 * vert[None, :] * np.cos(latc)[:, None] ** 2
    q_i = 1.0e-4 * vert[None, :] * np.sin(latc)[:, None] ** 2
    return dict(T=T, p_s=np.full(n, 1.0e5), q_v=q_v, q_c=q_c, q_i=q_i,
                lat_deg=np.degrees(latc), phis=np.zeros(n))


def _final(dc):
    return dc._spatial_monthly.finalize(min_sample_fraction=0)


def test_tauu_reaches_the_monthly_accumulator(mesh):
    dc, sig = _collector(mesh)
    f = _fields(mesh, sig)
    n = int(mesh.nCells)
    dc.feed_cmip_accumulators_native(
        15.0, T=f["T"], p_s=f["p_s"], lat_deg=f["lat_deg"],
        tauu=np.full(n, 0.07))
    out = _final(dc)
    assert "field_2d_tauu" in out
    # Uniform field through the IDW regrid stays uniform (weights sum to 1).
    np.testing.assert_allclose(out["field_2d_tauu"], 0.07, rtol=1e-12)


def test_tauu_wrong_shape_raises_before_commit(mesh):
    dc, sig = _collector(mesh)
    f = _fields(mesh, sig)
    with pytest.raises(ValueError, match="tauu"):
        dc.feed_cmip_accumulators_native(
            15.0, T=f["T"], p_s=f["p_s"], tauu=np.zeros(3))
    assert not dc._spatial_monthly._data_2d


def test_driver_forwards_the_tauu_slot(mesh):
    """``_mpas_cmip_native_kwargs`` reads slot ``tauu_sfc`` of the physics
    export: a populated accumulator is the end-to-end evidence."""
    from legoesm.core.state import (
        MPAS_SFC_DIAG_BASE_KEYS,
        MPAS_SFC_DIAG_EXTRA_KEYS,
    )
    from legoesm.driver.model_driver import ModelDriver, _sfc_diag_slot

    dc, sig = _collector(mesh)
    f = _fields(mesh, sig)
    n = int(mesh.nCells)

    def _fld(a):
        return types.SimpleNamespace(data=np.asarray(a))

    sd = [None] * (len(MPAS_SFC_DIAG_BASE_KEYS) + len(MPAS_SFC_DIAG_EXTRA_KEYS))
    sd[_sfc_diag_slot("tauu_sfc")] = _fld(np.full(n, -0.05))
    fake = types.SimpleNamespace(
        diagnostics=dc, grid=mesh,
        state=types.SimpleNamespace(
            u=_fld(np.full((int(mesh.nEdges), NLEV), 5.0)),
            v=None,
            T=_fld(f["T"]), p_s=_fld(f["p_s"]), phis=_fld(f["phis"]),
            tracers={"q_v": _fld(f["q_v"])}),
        model=types.SimpleNamespace(_sfc_diag=tuple(sd)),
    )
    import functools
    for _m in ("_mpas_cmip_native_kwargs", "_feed_mpas_moisture_budget"):
        setattr(fake, _m, functools.partial(getattr(ModelDriver, _m), fake))
    ModelDriver._feed_mpas_cmip_accumulators(fake, day=15.0)
    out = _final(dc)
    assert "field_2d_tauu" in out, "the driver did not forward tauu"
    np.testing.assert_allclose(out["field_2d_tauu"], -0.05, rtol=1e-12)


def _feed_clouds(dc, f, **kw):
    return dc.feed_cmip_accumulators_native(
        15.0, T=f["T"], p_s=f["p_s"], lat_deg=f["lat_deg"], q_v=f["q_v"],
        phis=f["phis"], **kw)


def test_cloud_profiles_are_published_with_physical_ranges(mesh):
    dc, sig = _collector(mesh, build_cloud_config("xu_randall"))
    f = _fields(mesh, sig)
    _feed_clouds(dc, f, q_c=f["q_c"], q_i=f["q_i"])
    out = _final(dc)
    for v in ("cl", "cli", "clw"):
        assert f"field_3d_{v}" in out, f"{v} absent from the MPAS CMOR feed"
        assert out[f"field_3d_{v}"].shape[-1] == 19, "not on plev19"
        assert np.all(np.isfinite(out[f"field_3d_{v}"])), v
    cl = out["field_3d_cl"]
    assert cl.min() >= 0.0 and cl.max() <= 100.0
    # Genuinely partial, and in PERCENT (a 0-1 fraction would fail this).
    assert np.any((cl > 1.0) & (cl < 99.0)), "cl is not a partial % field"
    assert out["field_3d_cli"].min() >= 0.0
    assert out["field_3d_clw"].min() >= 0.0


def test_cli_clw_are_the_grid_mean_condensate(mesh):
    """With no condensate floor ('resolved'), cli/clw are the grid-mean
    q_i/q_c themselves -- not in-cloud values -- through the same plev19 +
    regrid pipeline as ta."""
    dc, sig = _collector(mesh, build_cloud_config("resolved"))
    f = _fields(mesh, sig)
    _feed_clouds(dc, f, q_c=f["q_c"], q_i=f["q_i"])
    out = _final(dc)
    for v, q in (("cli", f["q_i"]), ("clw", f["q_c"])):
        want = dc._regrid_to_latlon_3d(dc._interp_to_plev19(q, f["p_s"]))
        np.testing.assert_allclose(out[f"field_3d_{v}"][0], want,
                                   rtol=1e-12, atol=1e-18)


def test_column_integrals_reproduce_clivi_and_clwvi(mesh):
    """Uniform mixing ratios: plev interpolation is exact, so the published
    cli/clw times the column air mass p_s/g (sum of dp = p_s here,
    sigma-top half level 0) must equal the published clivi and clwvi - clivi
    to round-off.  'resolved' has no condensate floor, so the column stays
    uniform (a floor varies with RH level by level)."""
    dc, sig = _collector(mesh, build_cloud_config("resolved"))
    f = _fields(mesh, sig)
    n = int(mesh.nCells)
    q_c = np.full((n, NLEV), 2.0e-4)
    q_i = np.full((n, NLEV), 5.0e-5)
    _feed_clouds(dc, f, q_c=q_c, q_i=q_i)
    out = _final(dc)
    air = f["p_s"][0] / constants.g
    cli_col = out["field_3d_cli"] * air
    clw_col = out["field_3d_clw"] * air
    for k in range(19):
        np.testing.assert_allclose(cli_col[..., k], out["field_2d_clivi"],
                                   rtol=1e-10)
        np.testing.assert_allclose(
            clw_col[..., k], out["field_2d_clwvi"] - out["field_2d_clivi"],
            rtol=1e-10)


def test_cl_file_is_written_on_plev_in_percent(mesh, tmp_path):
    """The vendored table carries ``cl`` (lookup failures are swallowed by
    the writer, so a missing entry would silently drop the file)."""
    xr = pytest.importorskip("xarray")
    from legoesm.io.cmor_output import CFWriter

    dc, _ = _collector(mesh)
    dc.cf_writer = CFWriter(output_dir=tmp_path, experiment_id="amip",
                            model_id="legoESM", ref_date="1979-01-01")
    nlat, nlon = dc._cmip_nlat, dc._cmip_nlon
    dc._write_cmip_data({
        "months": [(0, 1)],
        "field_2d_tauu": np.full((1, nlat, nlon), 0.05),
        "field_3d_cl": np.full((1, nlat, nlon, 19), 30.0),
        "field_3d_cli": np.full((1, nlat, nlon, 19), 1.0e-6),
        "field_3d_clw": np.full((1, nlat, nlon, 19), 2.0e-6),
    })
    want = {"tauu": ("surface_downward_eastward_stress", "Pa"),
            "cl": ("cloud_area_fraction_in_atmosphere_layer", "%"),
            "cli": ("mass_fraction_of_cloud_ice_in_air", "kg kg-1"),
            "clw": ("mass_fraction_of_cloud_liquid_water_in_air", "kg kg-1")}
    for v, (std, units) in want.items():
        files = sorted(tmp_path.rglob(f"{v}_Amon_*.nc"))
        assert files, f"{v} file not written"
        with xr.open_dataset(files[0]) as ds:
            assert ds[v].attrs["standard_name"] == std
            assert ds[v].attrs["units"] == units
            if v == "tauu":
                assert ds[v].attrs["positive"] == "down"
            else:
                assert "plev" in ds[v].dims
