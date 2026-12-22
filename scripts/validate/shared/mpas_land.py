"""Synthetic MPAS land map and loader patches."""
import jax.numpy as jnp
import numpy as np

MPAS_RES, MPAS_NLEV, DT = 3, 8, 300.0   # icosahedral level 3 = 642 cells


def _fake_surface_map(path, lat_deg, lon_deg, *, vg_air_entry_m):
    """Uniform-loam, all-bare-soil CLM map sized to the requested columns
    (same synthetic map as test_multilayer_land_driver)."""
    n = int(np.asarray(lat_deg).size)
    pft = np.zeros((n, 17)); pft[:, 0] = 1.0
    o = np.ones(n)
    return dict(
        pft_fractions=jnp.asarray(pft),
        theta_wp=jnp.asarray(0.12 * o), theta_fc=jnp.asarray(0.30 * o),
        glacier_frac=jnp.asarray(np.zeros(n)),
        pct_sand=jnp.asarray(40.0 * o), pct_clay=jnp.asarray(20.0 * o),
        theta_r=jnp.asarray(0.05 * o), theta_sat=jnp.asarray(0.45 * o),
        alpha_vg=jnp.asarray(2.0 * o), n_vg=jnp.asarray(1.4 * o),
        K_sat=jnp.asarray(1.0e-5 * o),
    )


def _patch_land_loaders(monkeypatch):
    import legoesm.land.clm_surface_map as clm
    import legoesm.grids.topography as topo
    monkeypatch.setattr(clm, "download_clm_surfdata", lambda *a, **k: "synthetic")
    monkeypatch.setattr(clm, "load_clm_surface", _fake_surface_map)
    # Half-land everywhere; grid_lat (GridProtocol) so the patch is
    # layout-agnostic (VoronoiMesh has no ``.lat``).
    monkeypatch.setattr(
        topo, "load_land_fraction",
        lambda grid, path, *a, **k: jnp.full(
            jnp.asarray(grid.grid_lat).shape, 0.5))
