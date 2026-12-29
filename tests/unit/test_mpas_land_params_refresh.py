"""MPAS land: per-step two-leaf parameter rebuild (seasonal LAI / canopy
height / wet-soil albedo), as the offline calibration runs it.

Pins: the rebuild at the start day reproduces the setup-time params leaf by
leaf; LAI follows the monthly climatology between two dates; fields the
rebuild leaves None are carried from the setup params (not dropped); the
packed gather of a full-grid rebuild equals the rebuild of the packed columns.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.driver.model_driver import mpas_land_step_params
from legoesm.land.boundary_data import (
    make_step_land_params_updater, surface_data_to_land_params)
from legoesm.land.canopy import CanopyConfig
from legoesm.land.global_surface_data import (
    GlobalSurfaceData, GlobalSurfaceDataConfig)
from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5

jax.config.update("jax_enable_x64", True)

_BD = CLM5_PFT_NAMES.index("broadleaf_deciduous_temperate")
_C3 = CLM5_PFT_NAMES.index("c3_grass")
# Deciduous seasonal cycle: ~0 in winter, 5 in July.
_LAI_BD = np.array([0.1, 0.1, 0.3, 1.0, 3.0, 4.5, 5.0, 4.5, 3.0, 1.0, 0.3, 0.1])


def _gsd(cols=(0, 1, 2)):
    """3-column fixture; ``cols`` keeps a subset (a rank's local columns)."""
    c = np.asarray(cols)
    ncol, npft = 3, N_PFT_CLM5
    pft = np.zeros((1, ncol, npft))
    pft[0, 0, _BD] = 1.0          # deciduous forest
    pft[0, 1, _C3] = 1.0          # grass
    # col 2: zero cover -> bare fallback
    lai = np.zeros((12, ncol, npft))
    lai[:, 0, _BD] = _LAI_BD
    lai[:, 1, _C3] = np.linspace(0.5, 2.0, 12)
    htop = np.zeros((12, ncol, npft))
    htop[:, 0, _BD] = np.linspace(18.0, 22.0, 12)
    htop[:, 1, _C3] = 0.5
    n = c.size
    z = np.zeros((n, 4))
    return GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((n, 4), 0.4)),
        clay_frac=jnp.asarray(np.full((n, 4), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray(np.array([5, 3, 8])[c]),
        cell_area=jnp.ones(n),
        years=jnp.asarray(np.array([2000.0])),
        f_land=jnp.ones((1, n)), f_lake=jnp.zeros((1, n)),
        f_glacier=jnp.zeros((1, n)),
        pft_frac=jnp.asarray(pft[:, c]),
        months=jnp.arange(12.0),
        lai_monthly=jnp.asarray(lai[:, c]), sai_monthly=jnp.zeros((12, n, npft)),
        htop_monthly=jnp.asarray(htop[:, c]), hbot_monthly=jnp.zeros((12, n, npft)),
        config=GlobalSurfaceDataConfig(),
    )


_THETA = jnp.full(3, 0.2)   # init_land_surface_data's nominal top-layer wetness


def _setup_and_update():
    gsd = _gsd()
    base = surface_data_to_land_params(gsd, CanopyConfig(), 0.0, _THETA,
                                       year=2000.0)
    upd = make_step_land_params_updater(gsd, CanopyConfig())
    return base, upd


def test_start_day_rebuild_reproduces_setup_params():
    base, upd = _setup_and_update()
    got = mpas_land_step_params(upd, base, _THETA, jnp.asarray(0.0),
                                jnp.asarray(2000.0))
    for f in base._fields:
        a, b = getattr(base, f), getattr(got, f)
        assert (a is None) == (b is None), f
        if a is not None:
            np.testing.assert_allclose(np.asarray(b), np.asarray(a),
                                       rtol=1e-12, atol=1e-12, err_msg=f)


def test_lai_follows_the_monthly_climatology():
    base, upd = _setup_and_update()
    fn = jax.jit(lambda th, d, y: mpas_land_step_params(upd, base, th, d, y))
    jan = fn(_THETA, jnp.asarray(15.5), jnp.asarray(2000.0))
    jul = fn(_THETA, jnp.asarray(196.5), jnp.asarray(2000.0))   # mid-July centre
    assert fn._cache_size() == 1                                  # no retrace
    np.testing.assert_allclose(float(jan.LAI[0]), _LAI_BD[0], rtol=1e-12)
    np.testing.assert_allclose(float(jul.LAI[0]), _LAI_BD[6], rtol=1e-12)
    # The setup params are January's for the whole run without the refresh.
    np.testing.assert_allclose(float(base.LAI[0]), float(jan.LAI[0]), rtol=0.05)
    assert float(jul.LAI[0]) > 10.0 * float(base.LAI[0])
    assert float(jul.hc[0]) > float(jan.hc[0])


def test_wetter_top_soil_darkens_the_soil_albedo():
    base, upd = _setup_and_update()
    dry = mpas_land_step_params(upd, base, jnp.full(3, 0.05), jnp.asarray(0.0),
                                jnp.asarray(2000.0))
    wet = mpas_land_step_params(upd, base, jnp.full(3, 0.40), jnp.asarray(0.0),
                                jnp.asarray(2000.0))
    assert np.all(np.asarray(wet.ALB_VIS) < np.asarray(dry.ALB_VIS))


def test_fields_the_rebuild_leaves_unset_are_carried():
    """Without calibrated root tables the driver keeps the CLM map's per-column
    root depth / wilting point / field capacity on the setup params; a rebuild
    that returned None for them must not drop them."""
    base, upd = _setup_and_update()
    assert base.root_depth is None
    roots = dict(root_depth=jnp.asarray([0.3, 0.6, 0.9]),
                 theta_wp=jnp.asarray([0.10, 0.11, 0.12]),
                 theta_fc=jnp.asarray([0.30, 0.31, 0.32]))
    base = base._replace(**roots)
    got = mpas_land_step_params(upd, base, _THETA, jnp.asarray(180.0),
                                jnp.asarray(2000.0))
    for f, v in roots.items():
        np.testing.assert_array_equal(np.asarray(getattr(got, f)), np.asarray(v))


def test_rank_local_rebuild_matches_the_global_columns():
    """Under MPI each rank builds its updater from its OWN columns' surfdata,
    and the driver packs the land columns of a full-grid rebuild.  Both are
    right only if the rebuild is column-local: a rebuild on a column subset
    must equal the global rebuild restricted to those columns."""
    from legoesm.land.multilayer_land import gather_land_columns
    theta = jnp.asarray([0.1, 0.2, 0.3])
    args = (jnp.asarray(150.0), jnp.asarray(2000.0))
    g = _gsd()
    full = mpas_land_step_params(
        make_step_land_params_updater(g, CanopyConfig()),
        surface_data_to_land_params(g, CanopyConfig(), 0.0, _THETA, year=2000.0),
        theta, *args)
    sub = (0, 2)
    gs = _gsd(sub)
    local = mpas_land_step_params(
        make_step_land_params_updater(gs, CanopyConfig()),
        surface_data_to_land_params(gs, CanopyConfig(), 0.0, _THETA[:2],
                                    year=2000.0),
        theta[np.asarray(sub)], *args)
    packed = gather_land_columns(full, jnp.asarray(sub), 3)
    for f in full._fields:
        a, b = getattr(packed, f), getattr(local, f)
        assert (a is None) == (b is None), f
        if a is not None:
            np.testing.assert_allclose(np.asarray(b), np.asarray(a),
                                       rtol=1e-12, atol=1e-12, err_msg=f)


def _synthetic_mpas_gsd(ncol: int, nyear: int):
    """Offline synthetic GlobalSurfaceData sized to an MPAS mesh."""
    npft = N_PFT_CLM5
    pft = np.zeros((nyear, ncol, npft), dtype=np.float64)
    for c in range(0, ncol, 2):
        if (c // 2) % 3 == 0:
            pft[0, c, _BD] = 0.7
            pft[0, c, _C3] = 0.3
            if nyear > 1:
                pft[1, c, _C3] = 0.9
                pft[1, c, _BD] = 0.1
        elif (c // 2) % 3 == 1:
            pft[:, c, _C3] = 1.0
    lai = np.zeros((12, ncol, npft), dtype=np.float64)
    lai[:, :, _BD] = _LAI_BD[:, None]
    lai[:, :, _C3] = np.linspace(0.5, 2.0, 12)[:, None]
    htop = np.zeros((12, ncol, npft), dtype=np.float64)
    htop[:, :, _BD] = 18.0
    htop[:, :, _C3] = 0.6
    f_land = np.zeros((nyear, ncol), dtype=np.float64)
    f_land[:, 0::2] = 0.8
    z = np.zeros((ncol, 10), dtype=np.float64)
    years = np.array([2000.0]) if nyear == 1 else np.array([2000.0, 2001.0])
    return GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((ncol, 10), 0.4)),
        clay_frac=jnp.asarray(np.full((ncol, 10), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray((np.arange(ncol) % 20) + 1),
        cell_area=jnp.ones(ncol, dtype=np.float64),
        years=jnp.asarray(years),
        f_land=jnp.asarray(f_land),
        f_lake=jnp.zeros((nyear, ncol), dtype=np.float64),
        f_glacier=jnp.zeros((nyear, ncol), dtype=np.float64),
        pft_frac=jnp.asarray(pft),
        months=jnp.arange(12.0, dtype=np.float64),
        lai_monthly=jnp.asarray(lai),
        sai_monthly=jnp.asarray(0.1 * lai),
        htop_monthly=jnp.asarray(htop),
        hbot_monthly=jnp.asarray(0.2 * htop),
        config=GlobalSurfaceDataConfig(),
    )


def _patch_mpas_canopy_loaders(monkeypatch, nyear: int):
    import legoesm.grids.topography as topo
    import legoesm.land.boundary_data as bd
    import legoesm.land.clm_surface_map as clm

    def _fake_clm(path, lat_deg, lon_deg, *, vg_air_entry_m):
        n = int(np.asarray(lat_deg).size)
        pft = np.zeros((n, 17))
        pft[:, 0] = 1.0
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

    def _half_land(grid, path, *a, **k):
        n = int(np.asarray(grid.grid_lat).size)
        fl = np.zeros(n, dtype=np.float64)
        fl[0::2] = 0.5
        return jnp.asarray(fl).reshape(np.asarray(grid.grid_lat).shape)

    def _fake_init(sd_path, grid, cfg, start_day, year=None,
                   pft_root_params=None, glacier_alb=None):
        ncol = int(np.asarray(grid.grid_lat).size)
        gsd = _synthetic_mpas_gsd(ncol, nyear)
        lp = surface_data_to_land_params(
            gsd, cfg.surface_scheme, float(start_day), jnp.full(ncol, 0.2),
            year=year, pft_root_params=pft_root_params, glacier_alb=glacier_alb)
        return cfg, lp, gsd

    monkeypatch.setattr(clm, "download_clm_surfdata", lambda *a, **k: "synthetic")
    monkeypatch.setattr(clm, "load_clm_surface", _fake_clm)
    monkeypatch.setattr(topo, "load_land_fraction", _half_land)
    monkeypatch.setattr(bd, "init_land_surface_data", _fake_init)


def _sample_a2s(ncell: int):
    from legoesm.core.coupling_fields import AtmToSurface

    return AtmToSurface(
        sw_down=jnp.full(ncell, 300.0), lw_down=jnp.full(ncell, 320.0),
        precip_total=jnp.zeros(ncell), precip_snow=jnp.zeros(ncell),
        T_lowest=jnp.full(ncell, 288.0), q_lowest=jnp.full(ncell, 0.008),
        u_lowest=jnp.full(ncell, 3.0), v_lowest=jnp.zeros(ncell),
        p_lowest=jnp.full(ncell, 98000.0), p_surface=jnp.full(ncell, 100000.0),
        rho_lowest=jnp.full(ncell, 1.2), cos_zenith=jnp.full(ncell, 0.6),
        co2_ppmv=jnp.full(ncell, 400.0),
        has_radiation=jnp.ones(ncell), has_precipitation=jnp.ones(ncell),
    )


@pytest.mark.parametrize("nyear", [1, 2])
def test_driver_land_step_packs_updater_as_traced_arg(monkeypatch, tmp_path, nyear):
    """MPAS _land_step must pre-pack CanopyUpdaterInputs to active land columns
    and pass it as a traced argument to the compiled pjit — keeping monthly
    surfdata tables out of HLO constants, dropping argmax for stationary cover,
    and never reading ocean columns."""
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
    )
    from legoesm.driver.model_driver import ModelDriver

    _patch_mpas_canopy_loaders(monkeypatch, nyear)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8,
                        vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        days=601.0 / 86400.0, dataset="analytical", radiation="gray",
        convection="none", turbulence="louis", precision="fp64",
        distributed=False, start_year=2000,
        land_mask_path="synthetic.nc", surfdata_path="synthetic_sd.nc",
        use_multilayer_land=True, land_surface_scheme="two_leaf",
        land_params_refresh=True, land_calibrated_physics=True,
        land_beta_soil=True, snow_albedo_feedback=True,
        multilayer_n_layers=10, multilayer_soil_depth=3.0,
    )
    d = ModelDriver(cfg, output_dir=str(tmp_path / f"ny{nyear}"))
    d.setup()
    d._mpas_step_export = {}
    assert d.run() == "EXPORTED"

    land_step = d._mpas_step_export["land_step"]
    land_st = d._mpas_step_export["land_state"]
    ncell = int(land_st.T_soil.shape[0])
    n_land = int(np.sum(np.asarray(d._f_land).reshape(-1) > 0.0))
    assert 0 < n_land < ncell

    a2s = _sample_a2s(ncell)
    args = (land_st, a2s, jnp.asarray(15.0), jnp.asarray(14.0),
            jnp.asarray(2000.25))
    closed = jax.make_jaxpr(land_step)(*args)

    pjit_eqns = [eq for eq in closed.jaxpr.eqns if eq.params.get("jaxpr") is not None]
    assert pjit_eqns, "expected compiled pjit inside land_step"
    inner_consts = [c for eq in pjit_eqns for c in eq.params["jaxpr"].consts
                    if hasattr(c, "shape")]
    # Monthly surfdata tables (leading dim 12) and full-grid pft_years must NOT
    # be closed over inside the compiled pjit HLO constants.
    monthly_in_consts = [c.shape for c in inner_consts
                         if len(c.shape) >= 2 and c.shape[0] == 12
                         and c.shape[1] in (ncell, n_land)]
    assert not monthly_in_consts, f"monthly tables closed into pjit: {monthly_in_consts}"
    pft_in_consts = [c.shape for c in inner_consts
                     if len(c.shape) == 3 and c.shape[2] == N_PFT_CLM5]
    assert not pft_in_consts, f"pft tables closed into pjit: {pft_in_consts}"

    # The dominant-plant-type pick is an argmax over the plant types: constant for
    # one year of surfdata (precomputed), traced when the cover changes by year.
    # Other argmaxes of the step (soil layers) are none of this test's business.
    def _plant_argmaxes(jaxpr):
        found = []
        for eq in jaxpr.eqns:
            if "argmax" in eq.primitive.name and eq.invars[0].aval.shape[-1] == N_PFT_CLM5:
                found.append(eq.invars[0].aval.shape)
            for sub in eq.params.values():
                if hasattr(sub, "eqns"):
                    found.extend(_plant_argmaxes(sub))
                elif hasattr(sub, "jaxpr"):
                    found.extend(_plant_argmaxes(sub.jaxpr))
        return found

    picks = [s for eq in pjit_eqns for s in _plant_argmaxes(eq.params["jaxpr"].jaxpr)]
    assert bool(picks) == (nyear > 1), f"plant-type argmax in land_step: {picks}"

    # Ocean columns must never enter the packed updater: poisoning ocean
    # theta_soil with NaN leaves every land output bit-identical.
    out_clean = land_step(*args)
    ocean_mask = np.asarray(d._f_land).reshape(-1) == 0.0
    land_mask = ~ocean_mask
    poisoned_theta = jnp.where(
        jnp.asarray(ocean_mask)[:, None], jnp.nan, land_st.theta_soil)
    st_poison = land_st._replace(theta_soil=poisoned_theta)
    out_poison = land_step(st_poison, *args[1:])

    np.testing.assert_array_equal(
        np.asarray(out_clean[0].T_soil)[land_mask],
        np.asarray(out_poison[0].T_soil)[land_mask])
    np.testing.assert_array_equal(
        np.asarray(out_clean[0].theta_soil)[land_mask],
        np.asarray(out_poison[0].theta_soil)[land_mask])
    assert np.isfinite(np.asarray(out_poison[0].T_soil)[land_mask]).all()
    for idx_field in (1, 2, 3, 4, 5):   # T_sfc, albedo, q_surface, shflx, lhflx
        np.testing.assert_array_equal(
            np.asarray(out_clean[idx_field])[land_mask],
            np.asarray(out_poison[idx_field])[land_mask])


def test_driver_land_step_packed_updater_on_device_mesh(tmp_path):
    """Multi-device shard_map (_land_mesh is not None) with a packed
    CanopyUpdaterInputs — including carried CLM root fields (land_calibrated_physics
    False) — must match the single-device solve."""
    script = textwrap.dedent("""
        import os, tempfile
        import numpy as np
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh
        jax.config.update("jax_enable_x64", True)

        import legoesm.grids.topography as topo
        import legoesm.land.boundary_data as bd
        import legoesm.land.clm_surface_map as clm
        from legoesm.driver.config import (
            DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
        )
        from legoesm.driver.model_driver import ModelDriver
        from legoesm.core.coupling_fields import AtmToSurface
        from legoesm.land.global_surface_data import (
            GlobalSurfaceData, GlobalSurfaceDataConfig,
        )
        from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5

        _BD = CLM5_PFT_NAMES.index("broadleaf_deciduous_temperate")
        _C3 = CLM5_PFT_NAMES.index("c3_grass")

        def _fake_clm(path, lat_deg, lon_deg, *, vg_air_entry_m):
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

        def _half_land(grid, path, *a, **k):
            n = int(np.asarray(grid.grid_lat).size)
            fl = np.zeros(n, dtype=np.float64)
            fl[0::2] = 0.5
            return jnp.asarray(fl).reshape(np.asarray(grid.grid_lat).shape)

        def _fake_init(sd_path, grid, cfg, start_day, year=None,
                       pft_root_params=None, glacier_alb=None):
            ncol = int(np.asarray(grid.grid_lat).size)
            pft = np.zeros((1, ncol, N_PFT_CLM5), dtype=np.float64)
            pft[0, 0::4, _BD] = 1.0
            pft[0, 2::4, _C3] = 1.0
            lai = np.zeros((12, ncol, N_PFT_CLM5), dtype=np.float64)
            lai[:, :, _BD] = 3.0; lai[:, :, _C3] = 1.2
            htop = np.zeros((12, ncol, N_PFT_CLM5), dtype=np.float64)
            htop[:, :, _BD] = 18.0; htop[:, :, _C3] = 0.6
            f_land = np.zeros((1, ncol), dtype=np.float64); f_land[:, 0::2] = 0.8
            z = np.zeros((ncol, 4), dtype=np.float64)
            gsd = GlobalSurfaceData(
                sand_frac=jnp.asarray(np.full((ncol, 4), 0.4)),
                clay_frac=jnp.asarray(np.full((ncol, 4), 0.2)),
                organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
                soil_color=jnp.asarray((np.arange(ncol) % 20) + 1),
                cell_area=jnp.ones(ncol, dtype=np.float64),
                years=jnp.asarray(np.array([2000.0])),
                f_land=jnp.asarray(f_land),
                f_lake=jnp.zeros((1, ncol)), f_glacier=jnp.zeros((1, ncol)),
                pft_frac=jnp.asarray(pft), months=jnp.arange(12.0),
                lai_monthly=jnp.asarray(lai), sai_monthly=jnp.asarray(0.1 * lai),
                htop_monthly=jnp.asarray(htop), hbot_monthly=jnp.asarray(0.2 * htop),
                config=GlobalSurfaceDataConfig(),
            )
            lp = bd.surface_data_to_land_params(
                gsd, cfg.surface_scheme, float(start_day), jnp.full(ncol, 0.2),
                year=year, pft_root_params=pft_root_params, glacier_alb=glacier_alb)
            return cfg, lp, gsd

        clm.download_clm_surfdata = lambda *a, **k: "synthetic"
        clm.load_clm_surface = _fake_clm
        topo.load_land_fraction = _half_land
        bd.init_land_surface_data = _fake_init

        assert jax.device_count() >= 2
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type="mpas", resolution=1, nlev=8,
                            vertical_coord="hybrid"),
            dycore=DycoreConfig(discretization="mpas", dt=300.0),
            output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
            days=601.0 / 86400.0, dataset="analytical", radiation="gray",
            convection="none", turbulence="louis", precision="fp64",
            distributed=False, start_year=2000,
            land_mask_path="synthetic.nc", surfdata_path="synthetic_sd.nc",
            use_multilayer_land=True, land_surface_scheme="two_leaf",
            land_params_refresh=True, land_calibrated_physics=False,
            land_beta_soil=True,
            multilayer_n_layers=4, multilayer_soil_depth=2.0,
        )
        outs = {}
        with tempfile.TemporaryDirectory() as td:
            for tag, mesh in (("serial", None),
                              ("mesh2", Mesh(np.array(jax.devices()[:2]), ("land",)))):
                d = ModelDriver(cfg, output_dir=os.path.join(td, tag))
                d.setup()
                if mesh is not None:
                    d.model.step_spmd_mesh = mesh
                d._mpas_step_export = {}
                assert d.run() == "EXPORTED"
                st = d._mpas_step_export["land_state"]
                ncell = int(st.T_soil.shape[0])
                a2s = AtmToSurface(
                    sw_down=jnp.full(ncell, 300.0), lw_down=jnp.full(ncell, 320.0),
                    precip_total=jnp.zeros(ncell), precip_snow=jnp.zeros(ncell),
                    T_lowest=jnp.full(ncell, 288.0), q_lowest=jnp.full(ncell, 0.008),
                    u_lowest=jnp.full(ncell, 3.0), v_lowest=jnp.zeros(ncell),
                    p_lowest=jnp.full(ncell, 98000.0), p_surface=jnp.full(ncell, 100000.0),
                    rho_lowest=jnp.full(ncell, 1.2), cos_zenith=jnp.full(ncell, 0.6),
                    co2_ppmv=jnp.full(ncell, 400.0),
                    has_radiation=jnp.ones(ncell), has_precipitation=jnp.ones(ncell),
                )
                outs[tag] = d._mpas_step_export["land_step"](
                    st, a2s, jnp.asarray(15.0), jnp.asarray(14.0),
                    jnp.asarray(2000.25))
        np.testing.assert_allclose(
            np.asarray(outs["mesh2"][0].T_soil),
            np.asarray(outs["serial"][0].T_soil), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(outs["mesh2"][1]),
            np.asarray(outs["serial"][1]), rtol=1e-13, atol=1e-13)
    """)
    env = dict(os.environ)
    xla = env.get("XLA_FLAGS", "")
    env["XLA_FLAGS"] = f"{xla} --xla_force_host_platform_device_count=2".strip()
    env["JAX_PLATFORMS"] = "cpu"
    res = subprocess.run([sys.executable, "-c", script], env=env,
                         capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
