"""Model-driver activation of the differentiable multilayer (Richards) land tile.

The slab->coupler differentiable refactor makes the segment forward *capable* of
advancing a per-column MultiLayerLandState (SegmentCarry.land_ml); this test covers
the production-driver wiring that *activates* it: ``use_multilayer_land`` ->
``_setup_multilayer_land`` populates the pipeline ``land_ml_*`` attrs, seeds the
state, and the run loop persists the evolved soil column across segments.

Loaders (CLM surfdata + land mask) are monkeypatched to synthetic data so the test
is offline + portable (no NetCDF, no network, no /tmp dependence).
"""

from __future__ import annotations

import jax
import numpy as np
import jax.numpy as jnp
from types import SimpleNamespace
import pytest

from legoesm.driver.config import (
    ExperimentConfig, GridConfig, DycoreConfig, OutputConfig,
)
from legoesm.driver.model_driver import ModelDriver

jax.config.update("jax_enable_x64", True)


_LOADER_HEADS = []   # the air-entry head each load_clm_surface call received


def _fake_surface_map(path, lat_deg, lon_deg, *, vg_air_entry_m):
    """A uniform-loam, all-bare-soil CLM map sized to the requested columns."""
    _LOADER_HEADS.append(vg_air_entry_m)
    n = int(np.asarray(lat_deg).size)
    pft = np.zeros((n, 17)); pft[:, 0] = 1.0          # 100% bare soil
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


def _run_hydraulics_stamp(drv):
    """The soil-hydraulics stamp a driver built under ``_patch_land_loaders`` checks."""
    from legoesm.land.restart import (
        HYDRAULICS_SOURCE_CLM_MAP, soil_hydraulics_stamp)
    return soil_hydraulics_stamp(
        drv.physics.land_ml_cfg.hydraulics.retention_curve,
        HYDRAULICS_SOURCE_CLM_MAP, __file__)


def _grid_lat(grid):
    """Per-column latitude in the driver's column layout: ``lat2d`` on lat-lon
    (``lat`` is the 1-D axis there), ``lat`` on the cube, ``latCell`` on MPAS."""
    for name in ("lat2d", "lat", "latCell"):
        if getattr(grid, name, None) is not None:
            return getattr(grid, name)


def _patch_land_loaders(monkeypatch):
    """Replace the CLM-surfdata + land-mask loaders with synthetic data."""
    import legoesm.land.clm_surface_map as clm
    import legoesm.grids.topography as topo
    # Any real file: the driver stamps its soil hydraulics with the parameter
    # file's md5, so the stand-in path must be readable.
    monkeypatch.setattr(clm, "download_clm_surfdata", lambda *a, **k: __file__)
    monkeypatch.setattr(clm, "load_clm_surface", _fake_surface_map)
    # Half-land everywhere so every column exercises the land tile blend.
    # Half-land everywhere so every column exercises the land tile blend.  The
    # Voronoi mesh names its cell coordinate ``latCell``, the structured grids
    # ``lat``; take whichever the grid has so both lanes can be driven here.
    # A CANOPY REFUSES TO RUN WITHOUT ITS PER-PLANT PARAMETERS, and the
    # calibrated tile now selects one. That guard is the point — it is what
    # stops a canopy quietly running on generic constants — so it stays, and the
    # fixture supplies synthetic canopy parameters instead of relaxing it.
    import legoesm.land.boundary_data as _bd
    import legoesm.driver.model_driver as _md

    def _fake_land_surface_data(path, grid, land_config, day, **kwargs):
        """Stand-in for the harmonized surface dataset.

        Built on the SAME bare-ground constructors the gap-filler falls back to,
        then overridden with vegetated values: the two are combined leaf by leaf,
        so a hand-rolled parameter set with a different optional-field pattern is
        a structure mismatch rather than a missing default.
        """
        from legoesm.land.boundary_data.gap_fill import (
            bare_canopy_params, bare_land_surface_params,
        )
        n = int(jnp.asarray(_grid_lat(grid)).size)
        f = lambda v: jnp.full(n, v)
        from legoesm.land.canopy import CanopyConfig
        from legoesm.land.canopy.config import CLMMLCanopyConfig
        # Mirror the REAL surface_data_to_land_params dispatch so each scheme
        # sees the struct its driver path reads: a two-leaf CanopyConfig gets a
        # CanopyLandParams (hc/rz0m); the CLM-ML canopy gets a LandSurfaceParams
        # with prescribed LAI/SAI/htop (it is NOT a CanopyConfig and has no hc);
        # SimpleSEB gets a LandSurfaceParams.  (Handing CLM-ML a CanopyLandParams
        # — the old fake — masked the driver's params.hc regression.)
        _ss = getattr(land_config, "surface_scheme", None)
        if isinstance(_ss, CanopyConfig):
            params = bare_canopy_params(
                n, pft_root_params=kwargs.get("pft_root_params"),
            )._replace(
                LAI=f(2.0), hc=f(5.0), FNonVeg=f(0.0), CI=f(0.75),
                Vcmax25_C3_leaf=f(60.0), rd=f(0.67), rz0m=f(0.055),
                ALB_VIS=f(0.12), ALB_NIR=f(0.21),
            )
        elif isinstance(_ss, CLMMLCanopyConfig):
            params = bare_land_surface_params(n)._replace(
                albedo_veg=f(0.15), LAI=f(2.0), SAI=f(0.5), htop=f(5.0))
        else:
            params = bare_land_surface_params(n)._replace(albedo_veg=f(0.15))
        # Every column covered by one plant type, so the gap-filler keeps these
        # values instead of reverting them to bare soil.
        gsd = SimpleNamespace(pft_frac=np.ones((n, 1), dtype=np.float32))
        return land_config, params, gsd

    monkeypatch.setattr(_bd, "init_land_surface_data", _fake_land_surface_data)
    monkeypatch.setattr(
        topo, "load_land_fraction",
        lambda grid, path, *a, **k: jnp.full(
            jnp.asarray(_grid_lat(grid)).shape, 0.5))


def _small_cfg():
    return ExperimentConfig(
        # The canopy tile refuses to build without per-plant parameters, and the
        # fixture above supplies them synthetically; this names the source the
        # guard checks for.
        surfdata_path="synthetic",
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(energy_fixer=False, dt=600.0,
                            discretization="latlon_cgrid"),
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical",
        radiation="gray",
        land_mask_path="synthetic.nc",     # truthy -> land block runs (loader patched)
        use_multilayer_land=True,
        multilayer_n_layers=6, multilayer_soil_depth=2.5,
        # NAME the surface scheme instead of inheriting it. These tests
        # drive the soil column, the transient cover and the restart
        # path on synthetic grids with no canopy parameter file, and
        # the canopy scheme refuses to start without one. Relying on
        # the default meant that flipping it turned twenty of them red
        # at once for a reason none of them is about.
        land_surface_scheme="simple_seb",
        # Moist physics with multilayer land off the column loop runs only on
        # the ML-training pipeline lane, and on the cube that lane is now the
        # dry FV3 duo (e137cbf996, #2523): drive the lat-lon pipeline instead.
        ml_pipeline=True,
    )


def _canopy_cfg():
    """Config for the tests that deliberately select a canopy scheme.

    Never skips: ``_patch_land_loaders`` supplies the per-plant canopy
    parameters synthetically, so the staged harmonized surfdata file is never
    read. A file-existence skip here hid a broken CLM-ML setup import (#2732).
    """
    return _small_cfg()

def test_setup_wires_multilayer_land(monkeypatch, tmp_path):
    """use_multilayer_land -> pipeline land_ml_* attrs + a seeded MultiLayerLandState."""
    from legoesm.land.state import MultiLayerLandState
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()

    ncol = int(jnp.asarray(_grid_lat(driver.grid)).size)
    assert driver.physics.land_ml_cfg is not None
    assert driver.physics.land_ml_params is not None
    assert driver.physics.land_ml_lat is not None
    assert driver.physics.land_ml_lat.shape == (ncol,)
    assert driver.physics.land_ml_cfg.soil_grid.n_layers == 6

    st = driver._land_ml_state
    assert isinstance(st, MultiLayerLandState)
    assert st.T_soil.shape == (ncol, 6)
    # warm-started from near-surface air T (physical soil temperatures)
    assert np.all((np.asarray(st.T_soil) > 180.0) & (np.asarray(st.T_soil) < 340.0))
    assert np.all((np.asarray(st.theta_soil) >= 0.0)
                  & (np.asarray(st.theta_soil) <= 1.0))


def test_the_default_land_surface_scheme_is_the_canopy():
    """Coverage of the DEFAULT that does not need the staged data file.

    The test below drives a real setup and therefore skips wherever the canopy
    parameter file is absent, which is every clean checkout -- so on its own it
    leaves the default itself untested and the next flip would go unnoticed.
    This asserts the declared default directly, and needs nothing staged.
    """
    default = ExperimentConfig._field_defaults["land_surface_scheme"]
    assert default == "two_leaf", (
        f"the default land surface scheme is {default!r}. The simplified "
        "scheme evaporates at potential with stomata off and its humidity "
        "gradient self-extinguishes with them on, which is why the canopy is "
        "the default; changing it back is a decision, not a tidy-up.")
    # And the value has to be one the driver will accept.
    ExperimentConfig(
        grid=GridConfig(resolution=8, nlev=8),
        dycore=DycoreConfig(energy_fixer=False, dt=600.0),
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical", radiation="gray",
        land_surface_scheme=default,
    ).validate_strict()


def test_setup_dispatches_land_surface_scheme(monkeypatch, tmp_path):
    """land_surface_scheme dispatches the right surface scheme onto the
    multilayer land config: each selection must arrive, and the DEFAULT must be
    the two-leaf canopy (the simplified scheme is academic-only since
    2026-08-20 — its evaporation runs at potential with stomata off and its
    humidity gradient self-extinguishes with them on)."""
    from legoesm.land.surface_scheme import SimpleSEBConfig, TwoLeafCanopyConfig
    _patch_land_loaders(monkeypatch)

    # The DEFAULT, asserted as a default rather than assumed.
    driver_default = ModelDriver(
        _canopy_cfg()._replace(land_surface_scheme=type(_small_cfg())
                               ._field_defaults["land_surface_scheme"]),
        output_dir=tmp_path / "default")
    driver_default.setup()
    assert isinstance(
        driver_default.physics.land_ml_cfg.surface_scheme, TwoLeafCanopyConfig)

    # And the simplified scheme still arrives when EXPLICITLY selected, so its
    # coverage is not lost with the default change.
    driver_seb = ModelDriver(
        _small_cfg()._replace(land_surface_scheme="simple_seb"),
        output_dir=tmp_path / "seb")
    driver_seb.setup()
    assert isinstance(
        driver_seb.physics.land_ml_cfg.surface_scheme, SimpleSEBConfig)

    driver_two_leaf = ModelDriver(
        _canopy_cfg()._replace(land_surface_scheme="two_leaf"),
        output_dir=tmp_path / "twoleaf")
    driver_two_leaf.setup()
    assert isinstance(
        driver_two_leaf.physics.land_ml_cfg.surface_scheme, TwoLeafCanopyConfig)


def test_setup_clm_ml_warm_starts_and_threads_gridinfo(monkeypatch, tmp_path):
    """A coupled clm_ml setup (S2) warm-starts the canopy and threads a per-column
    grid_info into the pipeline — it no longer raises.

    The setup runs ONE eager cold canopy step to build the per-column vertical
    structure, grafts the warm canopy_state onto the cold-start land state, and
    stores the concrete per-column GridInfo tuple on the pipeline so the jitted run
    steps run the ncol>1 traceable canopy.  Requires the clm-ml-jax backend."""
    import pytest
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    import inspect as _inspect
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLCanopyFluxesMod as _mlmod
    if "cos_zenith_device" not in _inspect.signature(
            _mlmod.MLCanopyFluxes).parameters:
        pytest.skip("clm-ml-jax build lacks MLCanopyFluxes(cos_zenith_device=)")

    _patch_land_loaders(monkeypatch)
    # A tiny grid keeps the eager warm-start + O(ncol) machinery cheap.
    cfg = _canopy_cfg()._replace(land_surface_scheme="clm_ml",
                                 grid=GridConfig(grid_type="latlon", resolution=2, nlev=8))
    driver_clm = ModelDriver(cfg, output_dir=tmp_path / "clmml")
    driver_clm.setup()

    gi = driver_clm.physics.clm_ml_grid_info
    assert isinstance(gi, tuple) and len(gi) >= 1, (
        f"expected a per-column GridInfo tuple, got {type(gi)}")
    ncol = int(driver_clm._land_ml_state.T_soil.shape[0])
    assert len(gi) == ncol, f"grid_info has {len(gi)} entries for {ncol} columns"
    # Each entry is a concrete GridInfo with a warm-started structure (ncan>=1).
    assert all(int(g.ncan) >= 1 for g in gi)
    # The land state carries a WARM canopy (mlcanopy populated), not a cold None.
    cs = driver_clm._land_ml_state.canopy_state
    assert cs is not None and cs.mlcanopy is not None, "canopy not warm-started"


def test_clm_ml_pipeline_step_jits(monkeypatch, tmp_path):
    """The coupled land tile runs the CLM-ML canopy over ncol>1 INSIDE jax.jit (S2
    + coupler threading).  Exercises the exact coupled-segment mechanism — the
    pipeline threads the per-column grid_info + concrete dt into step_multilayer_land
    with a TRACED mlcanopy carry (as in the lax.scan segment) — via one jitted land
    step, ~100x cheaper than a full-day run (which is 288 canopy sub-steps x ncol).

    A crash would surface here (trace or first exec); a finite, advanced land state
    with a still-warm canopy proves the jitted ncol>1 coupled canopy works."""
    import pytest
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    import inspect as _inspect
    import jax
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLCanopyFluxesMod as _mlmod
    if "cos_zenith_device" not in _inspect.signature(
            _mlmod.MLCanopyFluxes).parameters:
        pytest.skip("clm-ml-jax build lacks MLCanopyFluxes(cos_zenith_device=)")

    _patch_land_loaders(monkeypatch)
    cfg = _canopy_cfg()._replace(land_surface_scheme="clm_ml",
                                 grid=GridConfig(grid_type="latlon", resolution=2, nlev=8))
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    ncol = int(driver._land_ml_state.T_soil.shape[0])

    # One jitted coupled land step: land_ml (with the warm mlcanopy) is a jit ARG,
    # so canopy_state.mlcanopy is a TRACER exactly like the segment's scan carry;
    # the pipeline supplies grid_info + concrete dt from setup.
    tile = driver.physics._step_multilayer_land_tile

    @jax.jit
    def _step(land_ml, T, p_s, q_v, u, v):
        # Pass a real per-column cos_zenith (as compute_radiation_core threads for
        # clm_ml) to exercise the faithful-zenith param end to end.
        return tile(land_ml, jnp.full(ncol, 400.0), jnp.full(ncol, 350.0),
                    T, p_s, q_v, u, v, None, 600.0,
                    cos_zenith_col=jnp.full(ncol, 0.7))

    land_new, T_sfc_col, _ = _step(
        driver._land_ml_state, driver.state.T.data, driver.state.p_s.data,
        driver.q_v, driver.state.u.data, driver.state.v.data)

    assert jnp.isfinite(T_sfc_col).all(), "coupled CLM-ML skin T not finite"
    assert T_sfc_col.shape[0] == ncol
    # The canopy carry stays warm (structure came from the threaded grid_info, so
    # the traced mlcanopy did not need a host int()).
    assert land_new.canopy_state is not None
    assert land_new.canopy_state.mlcanopy is not None


def test_effective_cos_zenith_physical(monkeypatch, tmp_path):
    """The land-tile solar-zenith helper returns cos in [0,1], finite, on both the
    diurnal (instantaneous) and non-diurnal (daily-mean-effective) branches — the
    value threaded into the CLM-ML canopy radiation.  No backend needed."""
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    pipe = driver.physics
    lat = jnp.linspace(-1.4, 1.4, 8)   # radians
    lon = jnp.linspace(0.0, 6.0, 8)
    for diurnal in (True, False):
        pipe.diurnal_cycle = diurnal
        cz = np.asarray(pipe._effective_cos_zenith(lat, lon, 172.0, 43200.0, 1361.0))
        assert np.all(np.isfinite(cz)), f"non-finite cos_zenith (diurnal={diurnal})"
        assert np.all(cz >= 0.0) and np.all(cz <= 1.0), (
            f"cos_zenith outside [0,1] (diurnal={diurnal}): {cz}")


def test_multilayer_land_evolves_over_amip_segment(monkeypatch, tmp_path):
    """A 1-day AMIP run completes and the prognostic soil column advances."""
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    T_soil_0 = np.asarray(driver._land_ml_state.T_soil).copy()

    status = driver.run()

    assert status == "COMPLETED"
    st = driver._land_ml_state
    # readback persisted an EVOLVED state (not the seed, not None)
    assert st is not None
    assert not np.allclose(np.asarray(st.T_soil), T_soil_0), "soil column did not advance"
    assert np.all(np.isfinite(np.asarray(st.T_soil)))
    assert np.all((np.asarray(st.theta_soil) >= 0.0)
                  & (np.asarray(st.theta_soil) <= 1.0))


def test_multilayer_land_evolves_under_unfused_radiation(monkeypatch, tmp_path):
    """The UNFUSED radiation path (rad_update_steps>1, unfused_radiation=True)
    must still advance the soil. Before the C4 fix _run_rad discarded
    compute_radiation_core's advanced land state, so the Richards column FROZE
    across the whole run (the radiation cadence is the only place the tile is
    stepped in that mode). Regression: soil must change, not stay at the seed."""
    _patch_land_loaders(monkeypatch)
    cfg = _small_cfg()._replace(rad_update_steps=2, unfused_radiation=True)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    T_soil_0 = np.asarray(driver._land_ml_state.T_soil).copy()

    status = driver.run()

    assert status == "COMPLETED"
    st = driver._land_ml_state
    assert st is not None
    assert not np.allclose(np.asarray(st.T_soil), T_soil_0), (
        "unfused-radiation soil column did not advance (frozen — the "
        "_run_rad land_ml discard regression)")
    assert np.all(np.isfinite(np.asarray(st.T_soil)))


def test_slab_path_leaves_multilayer_inactive(monkeypatch, tmp_path):
    """use_multilayer_land=False -> all land_ml_* stay None (slab path unchanged)."""
    _patch_land_loaders(monkeypatch)
    cfg = _small_cfg()._replace(use_multilayer_land=False)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    assert driver._land_ml_state is None
    assert driver.physics.land_ml_cfg is None
    assert driver.physics.land_ml_params is None
    assert driver.physics.land_ml_lat is None


def test_build_training_segment_land_gradient(monkeypatch, tmp_path):
    """build_training_segment yields a DIFFERENTIABLE coupled segment whose land
    surface temperature carries a finite, non-zero gradient w.r.t. the land params
    fed through the pipeline attribute — the coupled-calibration mechanism
    (scripts/run/train_coupled_land_era5.py).  Synthetic loam soil keeps the
    van-Genuchten backward inside float32 (real stiff-clay soils need fp64)."""
    import jax
    import jax.numpy as jnp
    from legoesm.land.stomata import StomataConfig
    from legoesm.land.carbon.config import CarbonConfig
    from legoesm.land.carbon.carbon_cycle import init_carbon_state

    _patch_land_loaders(monkeypatch)
    # simple_seb named in the CONFIG, not patched onto the pipeline afterwards:
    # the loader keys off it, so a post-setup override leaves the CANOPY
    # parameters (no z0, no Vc_max25) under a bulk scheme that reads them.
    driver = ModelDriver(
        _small_cfg()._replace(land_surface_scheme="simple_seb"), output_dir=tmp_path)
    driver.setup()
    pipe = driver.physics
    # Trainable surface exchange: MOST (z0 active) + Farquhar stomata (Vc_max25/
    # g1/LCMA active via a prescribed carbon state).
    # simple_seb PINNED, matching train_coupled_land_era5: it is the scheme whose
    # per-PFT z0 / albedo / emissivity this calibration path optimises.  The
    # library default (two-leaf canopy) reads CANOPY properties instead, so the
    # trained roughness would carry ZERO gradient — which this test then catches,
    # correctly.  Wiring real canopy parameters onto the coupled path is the open
    # follow-up; until it lands, a canopy default cannot be calibrated this way.
    from legoesm.land.surface_scheme import SimpleSEBConfig
    assert isinstance(pipe.land_ml_cfg.surface_scheme, SimpleSEBConfig)
    pipe.land_ml_cfg = pipe.land_ml_cfg._replace(
        bulk_scheme="most", stomata=StomataConfig(enabled=True),
        carbon=CarbonConfig(scheme="differland"))
    ncol = int(jnp.asarray(_grid_lat(driver.grid)).size)
    pipe.land_ml_carbon = init_carbon_state((ncol,), pipe.land_ml_cfg.carbon)
    base_lp = pipe.land_ml_params

    run_seg, carry0, forcing = driver.build_training_segment(4)
    # forward is finite (real coupled atmosphere + land)
    fin0 = run_seg(carry0, 4, forcing)
    assert jnp.all(jnp.isfinite(fin0.land_ml.T_soil))

    def loss(scale):
        # feed a TRACED scaling of the land roughness through the pipeline attribute
        pipe.land_ml_params = base_lp._replace(z0=base_lp.z0 * scale)
        fin = run_seg(carry0, 4, forcing)
        return jnp.sum(fin.land_ml.T_soil[:, 0] ** 2)

    g = float(jax.grad(loss)(1.0))
    pipe.land_ml_params = base_lp           # drop the escaped tracer
    assert np.isfinite(g), "coupled land gradient is non-finite"
    assert g != 0.0, "coupled land gradient is zero (params not reaching the flux)"


def test_multilayer_elevation_land_enables_tiled_flux_without_slab_or_mask(monkeypatch, tmp_path):
    """File-derived land activates tiled fluxes outside the slab/mask branch."""
    _patch_land_loaders(monkeypatch)
    import legoesm.grids.topography as topo
    monkeypatch.setattr(
        topo, "load_real_topography",
        lambda grid, config: (jnp.zeros(grid.grid_shape_2d),
                              jnp.full(grid.grid_shape_2d, 0.5)))
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(energy_fixer=False, dt=600.0,
                            discretization="latlon_cgrid"),
        ml_pipeline=True,                     # see _small_cfg
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical", radiation="gray",
        topography="synthetic_elevation.nc",  # file loader patched above
        surface_tiled=True, turbulence="louis",
        use_multilayer_land=True,
        multilayer_n_layers=6, multilayer_soil_depth=2.5,
        # NAME the surface scheme instead of inheriting it. These tests
        # drive the soil column, the transient cover and the restart
        # path on synthetic grids with no canopy parameter file, and
        # the canopy scheme refuses to start without one. Relying on
        # the default meant that flipping it turned twenty of them red
        # at once for a reason none of them is about.
        land_surface_scheme="simple_seb",
    )
    cfg.validate_strict()  # the mask-free multilayer+tiled config is valid
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    assert bool(jnp.any(driver._f_land > 0)), "elevation file must supply land"
    assert driver.physics.surface_tiled is True, \
        "mask-free multilayer must still enable the tiled surface (not a silent no-op)"
    assert driver.physics.slab_land_active is False, \
        "multilayer land must not activate the slab tile"
    assert driver.physics.land_ml_cfg is not None, "multilayer land was set up"


def test_setup_seeds_aridity_aware_soil_moisture(monkeypatch, tmp_path):
    """#730/#837: the seeded soil column tracks the IC near-surface RH, not the
    legacy moisture-uniform 0.5*theta_sat.  Verifies the driver wires
    q_v/p_s -> RH -> aridity_theta_init with the per-column CLM theta_wp/theta_fc."""
    from legoesm.land import aridity_theta_init
    from legoesm.thermo import saturation_mixing_ratio
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()

    ad = driver.physics.adapter
    T_low = ad.flatten_2d(driver.state.T.data[..., -1]).reshape(-1)
    _qv = driver.q_v
    q_v_low = ad.flatten_2d(getattr(_qv, "data", _qv)[..., -1]).reshape(-1)
    p_s = ad.flatten_2d(
        getattr(driver.state.p_s, "data", driver.state.p_s)).reshape(-1)
    rh = np.asarray(q_v_low) / np.maximum(
        np.asarray(saturation_mixing_ratio(jnp.asarray(T_low), jnp.asarray(p_s))), 1e-12)
    # Use the SAME per-column thresholds the driver + tile beta read: the
    # PFT-weighted plant btran theta_wp/theta_fc from clm_multilayer_setup (NOT
    # the raw soil theta_wp/fc in the fake map -- clm_multilayer_setup overrides
    # them with the tuned PFT btran values).
    params = driver.physics.land_ml_params
    wp = np.asarray(params.theta_wp); fc = np.asarray(params.theta_fc)
    expected = np.asarray(aridity_theta_init(jnp.asarray(rh), jnp.asarray(wp), jnp.asarray(fc)))

    theta = np.asarray(driver._land_ml_state.theta_soil)   # (ncol, nlayers)
    # every layer seeded to the per-column aridity value (float32 state -> loose tol)
    np.testing.assert_allclose(theta[:, 0], expected, rtol=2e-3, atol=2e-3)
    for k in range(theta.shape[1]):
        np.testing.assert_allclose(theta[:, k], theta[:, 0], rtol=1e-6)
    # bounded to the per-column plant-available range, and NOT the legacy uniform
    # 0.5*theta_sat seed (which is aridity-blind).
    assert np.all((theta[:, 0] >= wp - 1e-4) & (theta[:, 0] <= fc + 1e-4))
    assert not np.allclose(theta, 0.5 * np.asarray(driver.physics.land_ml_cfg.hydraulics.theta_sat))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_land_ic_path_overrides_cold_start(monkeypatch, tmp_path):
    """#746: a spun-up land restart (land_ic_path) REPLACES the cold-start
    multilayer soil column at setup — the driver loads the equilibrated state
    and preserves its snow inventory instead of the cold-start template's.
    B5/#2172 retains offline spin-up snow: daily-mean snow cannot establish
    what was loaded at initialization. Regresses the day-0 cold-start shock
    behind the land cloud-albedo cold trap."""
    from legoesm.land.restart import save_land_restart

    _patch_land_loaders(monkeypatch)

    # 1) Build a driver, grab its cold-start state, perturb it to a distinct
    #    "spun-up" column (warmer deep soil, drier top), save as a restart.
    #    (src/dst use SEPARATE output dirs — the run-manifest guard refuses to
    #    mix two configs' provenance in one directory.)
    src = ModelDriver(_small_cfg(), output_dir=tmp_path / "src")
    src.setup()
    ncol = int(jnp.asarray(_grid_lat(src.grid)).size)
    n_layers = 6
    seed = src._land_ml_state
    spun = seed._replace(
        T_soil=jnp.asarray(np.asarray(seed.T_soil) + 7.5),      # +7.5 K deep soil
        theta_soil=jnp.asarray(np.asarray(seed.theta_soil) * 0.6),
        # Exactly representable, nonuniform SWE [kg/m2] and ages [s], distinct
        # from cold start; includes snow-free cells as well as a nonzero pack.
        snow_depth=jnp.asarray(np.arange(ncol) % 32, dtype=seed.snow_depth.dtype),
        snow_age=jnp.asarray(86400 + np.arange(ncol), dtype=seed.snow_age.dtype),
    )
    ic = tmp_path / "land_ic.npz"
    # Stamped with the column it was spun up on, as any real producer now is:
    # this run's column is not the historical default, and an unstamped file
    # is refused on those rather than warned about.
    save_land_restart(ic, spun, land_mode="multilayer",
                      t_end_s=20 * 365 * 86400.0,
                      n_steps_completed=1, metadata={},
                      soil_grid=src.physics.land_ml_cfg.soil_grid,
                      soil_hydraulics=_run_hydraulics_stamp(src),
                      hydraulics=src.physics.land_ml_cfg.hydraulics)

    # 2) A fresh driver with land_ic_path set must load THAT column, not the
    #    cold start.
    from legoesm.land import restart
    merge, given = restart.merge_land_restart_into_template, []
    monkeypatch.setattr(restart, "merge_land_restart_into_template",
                        lambda *args: given.append(args[2:]) or merge(*args))
    cfg = _small_cfg()._replace(land_ic_path=str(ic))
    dst = ModelDriver(cfg, output_dir=tmp_path / "dst")
    dst.setup()
    # What the file lacks can only start from the file's own snow and soil with the settings.
    assert len(given) == 1 and given[0][0].soil_grid == dst.physics.land_ml_cfg.soil_grid

    assert dst._land_ml_state.T_soil.shape == (ncol, n_layers)
    # Bit-identical to the saved spun-up column (modulo the storage-dtype cast),
    # and DISTINCT from the cold start (proves the override, not a coincidence).
    np.testing.assert_allclose(
        np.asarray(dst._land_ml_state.T_soil),
        np.asarray(spun.T_soil), rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(dst._land_ml_state.theta_soil),
        np.asarray(spun.theta_soil), rtol=1e-6, atol=1e-6)
    assert float(np.max(np.abs(
        np.asarray(dst._land_ml_state.T_soil) - np.asarray(seed.T_soil)))) > 5.0

    # Initialization has no snowfall, melt or sublimation: positive SWE is
    # stored water. File -> loaded state must have zero source PER COLUMN,
    # so spatial cancellation cannot conceal a lost or replaced snowpack.
    loaded_snow = np.asarray(dst._land_ml_state.snow_depth)
    saved_snow = np.asarray(spun.snow_depth)
    assert np.any(saved_snow != np.asarray(seed.snow_depth))
    np.testing.assert_array_equal(loaded_snow - saved_snow, np.zeros(ncol))
    np.testing.assert_array_equal(
        np.asarray(dst._land_ml_state.snow_age), np.asarray(spun.snow_age))

    # The skin carry T_land must ALSO seed from the spun-up TOP-SOIL (not the
    # cold-start air temp), so the first step's land turbulent fluxes are
    # consistent with the spun-up column (codex #746: else the day-0 shock
    # leaks into the BL at the closure seam).
    ctx = dst._prepare_run_context(0, cfg.start_day, restore_carry=False)
    T_land = np.asarray(ctx["T_land"])
    expected_skin = np.asarray(spun.T_soil[:, 0]).reshape(T_land.shape)
    np.testing.assert_allclose(T_land, expected_skin, rtol=1e-6, atol=1e-4)


def test_land_ic_soil_potential_is_rederived_on_the_runs_hydraulics(
        monkeypatch, tmp_path):
    """A regridded land IC keeps its WATER; its matric potential is recomputed
    on this run's soil.  The regridded flag lives in the file's metadata dict;
    reading it from the top of the loader's meta skipped the recompute, and the
    Richards step then dried the deep root zone to residual in a day."""
    from legoesm.land.restart import save_land_restart
    from legoesm.land.richards import psi_dry_floor
    from legoesm.land.soil_hydraulics import psi_from_theta

    _patch_land_loaders(monkeypatch)
    src = ModelDriver(_small_cfg(), output_dir=tmp_path / "src")
    src.setup()
    seed = src._land_ml_state
    stale = seed._replace(psi_soil=jnp.asarray(np.asarray(seed.psi_soil) * 7.0))
    common = dict(land_mode="multilayer", t_end_s=0.0, n_steps_completed=1,
                  soil_grid=src.physics.land_ml_cfg.soil_grid)

    ic = tmp_path / "regridded.npz"
    save_land_restart(ic, stale, metadata={"regridded_from": "other_grid.npz"},
                      soil_hydraulics=_run_hydraulics_stamp(src), **common)
    dst = ModelDriver(_small_cfg()._replace(land_ic_path=str(ic)),
                      output_dir=tmp_path / "dst")
    dst.setup()
    h = dst.physics.land_ml_cfg.hydraulics
    got = dst._land_ml_state
    want = jnp.maximum(psi_from_theta(got.theta_soil, h), psi_dry_floor(h))
    np.testing.assert_allclose(np.asarray(got.psi_soil), np.asarray(want),
                               rtol=1e-6)
    assert not np.allclose(np.asarray(got.psi_soil), np.asarray(stale.psi_soil))

    bare = tmp_path / "unstamped.npz"
    save_land_restart(bare, stale, metadata={}, **common)
    with pytest.raises(ValueError, match="soil-hydraulics stamp"):
        ModelDriver(_small_cfg()._replace(land_ic_path=str(bare)),
                    output_dir=tmp_path / "dst2").setup()


def test_land_ic_path_wrong_grid_raises(monkeypatch, tmp_path):
    """A restart whose n_layers/ncol don't match the run's grid must raise on
    load, not silently reshape (load_land_restart validates shapes)."""
    from legoesm.land.restart import save_land_restart

    _patch_land_loaders(monkeypatch)
    src = ModelDriver(_small_cfg(), output_dir=tmp_path / "src")
    src.setup()
    ic = tmp_path / "land_ic_6lay.npz"
    save_land_restart(ic, src._land_ml_state, land_mode="multilayer",
                      t_end_s=0.0, n_steps_completed=0, metadata={},
                      soil_grid=src.physics.land_ml_cfg.soil_grid)

    # Run config asks for 10 layers; the restart has 6 -> mismatch -> raise
    # (separate output dir so this is the SHAPE guard, not the manifest guard).
    cfg = _small_cfg()._replace(land_ic_path=str(ic), multilayer_n_layers=10)
    dst = ModelDriver(cfg, output_dir=tmp_path / "dst")
    with pytest.raises((ValueError, AssertionError)):
        dst.setup()


def test_setup_multilayer_land_on_latlon_grid(monkeypatch, tmp_path):
    """#869/#837 follow-up: the LAT-LON grid stores 1-D lat/lon axes; the land
    setup's flatten_2d(grid.lat) raised "cannot reshape (n_lat,) into ncol" and
    killed every latlon use_multilayer_land run at setup (the production
    latlon24 lane).  The setup must broadcast the axes to the (n_lat, n_lon)
    cell grid and seed a full-ncol state."""
    from legoesm.land.state import MultiLayerLandState

    _patch_land_loaders(monkeypatch)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(energy_fixer=False, dt=600.0, discretization="latlon_cgrid"),
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical",
        radiation="gray",
        land_mask_path="synthetic.nc",
        use_multilayer_land=True,
        multilayer_n_layers=6, multilayer_soil_depth=2.5,
        # NAME the surface scheme instead of inheriting it. These tests
        # drive the soil column, the transient cover and the restart
        # path on synthetic grids with no canopy parameter file, and
        # the canopy scheme refuses to start without one. Relying on
        # the default meant that flipping it turned twenty of them red
        # at once for a reason none of them is about.
        land_surface_scheme="simple_seb",
        ml_pipeline=True,
    )
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()          # raised TypeError (reshape) before the fix

    st = driver._land_ml_state
    assert isinstance(st, MultiLayerLandState)
    ncol = driver.grid.lat.size * driver.grid.lon.size   # n_lat * n_lon
    assert st.T_soil.shape == (ncol, 6)
    assert driver.physics.land_ml_lat.shape == (ncol,)
    # lat must VARY across columns (a broadcast bug that tiled one row would
    # leave it constant).
    import numpy as _np2
    assert _np2.unique(_np2.asarray(driver.physics.land_ml_lat)).size > 1


# ---------------------------------------------------------------------------
# Transient land-use cover (LULC) — the jitted AMIP dynamic-cover path
# ---------------------------------------------------------------------------


def _write_transient_cover(path, years, pft_by_year):
    """Minimal transient legoesm_surfdata (only the vars the cover loader reads):
    lat/lon/year + pft_frac(year, npft, lat, lon) in PERCENT.  Coarse global grid so
    every driver column nearest-maps into it."""
    import xarray as xr
    from legoesm.land.surface_params import N_PFT_CLM5
    lat = np.array([-60.0, 0.0, 60.0])
    lon = np.array([0.0, 120.0, 240.0])
    pft = np.zeros((len(years), N_PFT_CLM5, lat.size, lon.size))
    for i, idx in enumerate(pft_by_year):
        pft[i, idx] = 90.0                       # 90% of the cell = that PFT
    ds = xr.Dataset(
        {"pft_frac": (("year", "npft", "lat", "lon"), pft)},
        coords={"year": np.asarray(years, float), "npft": np.arange(N_PFT_CLM5),
                "lat": lat, "lon": lon},
    )
    ds.to_netcdf(path)


def _transient_cfg(surfdata_path):
    return _small_cfg()._replace(
        transient_land_cover=True, land_cover_surfdata=str(surfdata_path))


def test_transient_land_ml_params_none_when_off(monkeypatch, tmp_path):
    """Transient cover OFF (default) => _transient_land_ml_params is None, so the
    jitted step falls back to the closure-baked pipeline.land_ml_params (the
    byte-identical static path)."""
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    assert getattr(driver, "_land_cover_transient", "missing") is None
    assert driver._transient_land_ml_params(0.0) is None
    assert driver._transient_land_ml_params(3650.0) is None


def test_transient_cover_setup_reweights_by_year(monkeypatch, tmp_path):
    """Transient cover ON: setup loads the annual series and
    _transient_land_ml_params(day) re-weights the vegetation params per calendar
    year — forest at the start year, crop a decade later => different albedo_veg,
    while the frozen soil map is untouched."""
    from legoesm.land.surface_params import CLM5_PFT_NAMES
    idx = {n: i for i, n in enumerate(CLM5_PFT_NAMES)}
    p = tmp_path / "transient.nc"
    _write_transient_cover(
        p, years=[2000.0, 2010.0],
        pft_by_year=[idx["broadleaf_evergreen_tropical"], idx["crop_c3"]])

    _patch_land_loaders(monkeypatch)
    cfg = _transient_cfg(p)._replace(start_year=2000)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    cover, years, rebuild = driver._land_cover_transient
    assert list(np.asarray(years)) == [2000.0, 2010.0]
    ncol = int(jnp.asarray(_grid_lat(driver.grid)).size)
    assert cover.shape == (2, ncol, 17)

    lp_2000 = driver._transient_land_ml_params(0.0)          # cover_year 2000
    lp_2010 = driver._transient_land_ml_params(10 * 365.0)   # cover_year 2010
    assert lp_2000 is not None and lp_2010 is not None
    # forest -> crop cover shift re-weights the vegetation albedo
    assert not np.allclose(np.asarray(lp_2000.albedo_veg),
                           np.asarray(lp_2010.albedo_veg))
    # out-of-range years clamp to the series endpoints (interp_annual), so a
    # pre-2000 / post-2010 day reuses the boundary cover rather than extrapolating
    np.testing.assert_allclose(
        np.asarray(driver._transient_land_ml_params(-3650.0).albedo_veg),
        np.asarray(lp_2000.albedo_veg))


def test_transient_cover_amip_run_completes(monkeypatch, tmp_path):
    """End-to-end: a multi-segment AMIP run with transient cover ON completes
    through the real jitted _run_compiled path.  Exercises Stages 1-3 together —
    the per-segment land_ml_params flows as a traced SegmentForcing leaf into the
    compiled step (stable pytree => no retrace/crash)."""
    from legoesm.land.surface_params import CLM5_PFT_NAMES
    idx = {n: i for i, n in enumerate(CLM5_PFT_NAMES)}
    p = tmp_path / "transient.nc"
    _write_transient_cover(
        p, years=[2000.0, 2010.0],
        pft_by_year=[idx["broadleaf_evergreen_tropical"], idx["crop_c3"]])
    _patch_land_loaders(monkeypatch)
    # 2 diagnostic days so the run spans >1 segment (cover advances between them).
    cfg = _transient_cfg(p)._replace(start_year=2000, days=2)
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()
    assert driver._land_cover_transient is not None

    status = driver.run()

    assert status == "COMPLETED"
    st = driver._land_ml_state
    assert st is not None and np.all(np.isfinite(np.asarray(st.T_soil)))


def test_jitted_radiation_reads_traced_land_ml_params(monkeypatch, tmp_path):
    """The 5th-issue fix: a JITTED compute_radiation_core reads its per-call
    (traced) land_ml_params, not the closure-baked self.land_ml_params.  A
    brightened cover changes the surface net SW under the jit; passing None
    reproduces the baked-self result byte-for-byte (static path unchanged)."""
    import jax
    from legoesm import constants
    _patch_land_loaders(monkeypatch)
    # The brightened-cover probe below perturbs the BULK vegetation albedo, so
    # this names the bulk surface: the canopy carries per-band albedos instead
    # and does its own radiative transfer.
    driver = ModelDriver(
        _small_cfg()._replace(land_surface_scheme="simple_seb"), output_dir=tmp_path)
    driver.setup()
    pipe = driver.physics
    land_ml = driver._land_ml_state

    g2 = tuple(jnp.asarray(_grid_lat(driver.grid)).shape)
    nlev = _small_cfg().grid.nlev
    T = jnp.full((*g2, nlev), 285.0)
    p_s = jnp.full(g2, 1.0e5)
    q_v = jnp.full((*g2, nlev), 0.005)
    sst = jnp.full(g2, 290.0)
    sic = jnp.zeros(g2)
    lat = jnp.asarray(_grid_lat(driver.grid))
    lon = jnp.asarray(driver.grid.lon2d)
    u = jnp.full((*g2, nlev), 3.0)
    v = jnp.zeros((*g2, nlev))

    # The multilayer skin T rides SegmentCarry.T_land alongside land_ml (the tile
    # writes T_sfc back into it), so production always carries a concrete T_land.
    T_land = jnp.full(g2, 288.0)

    def _call(land_ml_params):
        return pipe.compute_radiation_core(
            T, p_s, q_v, sst, sic, lat, lon, 1.0, 0.0,
            jnp.zeros(0), constants.S_0, None, None,
            u=u, v=v, dt=600.0, T_land=T_land,
            land_ml=land_ml, land_ml_params=land_ml_params)

    rad = jax.jit(_call)
    base = pipe.land_ml_params
    bright = base._replace(
        albedo_veg=jnp.clip(jnp.zeros_like(base.albedo_veg) + 0.8, 0.0, 1.0))

    out_none = rad(None)      # traced None -> baked self.land_ml_params
    out_base = rad(base)      # explicit self
    out_bright = rad(bright)  # brightened cover

    sw_net_sfc = 1  # compute_radiation_core output index
    # None path == explicitly passing the baked params (byte-identical static path)
    np.testing.assert_array_equal(np.asarray(out_none[sw_net_sfc]),
                                  np.asarray(out_base[sw_net_sfc]))
    # a brighter land cover reflects more SW -> different surface net SW, proving
    # the jitted graph consumed the TRACED param (not the closure-baked attribute)
    assert not np.allclose(np.asarray(out_base[sw_net_sfc]),
                           np.asarray(out_bright[sw_net_sfc]))


def test_clm_ml_use_surfdata_pft_derives_mixed_pft_columns(monkeypatch, tmp_path):
    """The coupled driver with clm_ml_use_surfdata_pft=True gives each column its
    DOMINANT PFT (argmax of the surface map's pft_fractions), so the warm CLM-ML
    grid_info has MULTIPLE structure groups -> the group-by-structure scan engages.

    Uses a MIXED-PFT synthetic surface map (half columns dominant PFT 7, half PFT 11).
    Asserts (a) driver.physics.clm_ml_pft_per_col is the mixed {7,11} derivation, and
    (b) the extracted per-column grid_info spans >=2 distinct (ncan,ntop,nbot,pft)
    structures.  This is the end-to-end wiring of the per-column-PFT / group-by-
    structure work down through the coupled land driver."""
    import pytest
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    import inspect as _inspect
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLCanopyFluxesMod as _m
    if "cos_zenith_device" not in _inspect.signature(_m.MLCanopyFluxes).parameters:
        pytest.skip("clm-ml-jax build lacks MLCanopyFluxes(cos_zenith_device=)")

    import legoesm.land.clm_surface_map as _clm

    def _mixed_pft_surface_map(path, lat_deg, lon_deg, *, vg_air_entry_m):
        n = int(np.asarray(lat_deg).size)
        pft = np.zeros((n, 17))
        half = max(1, n // 2)
        pft[:half, 7] = 1.0    # dominant PFT 7
        pft[half:, 11] = 1.0   # dominant PFT 11
        o = np.ones(n)
        return dict(
            pft_fractions=jnp.asarray(pft),
            theta_wp=jnp.asarray(0.12 * o), theta_fc=jnp.asarray(0.30 * o),
            glacier_frac=jnp.asarray(np.zeros(n)),
            pct_sand=jnp.asarray(40.0 * o), pct_clay=jnp.asarray(20.0 * o),
            theta_r=jnp.asarray(0.05 * o), theta_sat=jnp.asarray(0.45 * o),
            alpha_vg=jnp.asarray(2.0 * o), n_vg=jnp.asarray(1.4 * o),
            K_sat=jnp.asarray(1.0e-5 * o))

    _patch_land_loaders(monkeypatch)
    monkeypatch.setattr(_clm, "load_clm_surface", _mixed_pft_surface_map)

    cfg = _canopy_cfg()._replace(land_surface_scheme="clm_ml",
                                clm_ml_use_surfdata_pft=True,
                                grid=GridConfig(grid_type="latlon", resolution=2, nlev=8))
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    ppc = driver.physics.clm_ml_pft_per_col
    assert ppc is not None, "clm_ml_pft_per_col must be set when use_surfdata_pft=True"
    ppc = np.asarray(ppc)
    assert set(np.unique(ppc).tolist()) == {7, 11}, (
        f"dominant-PFT derivation should give mixed {{7, 11}}, got {set(np.unique(ppc).tolist())}")

    gi = driver.physics.clm_ml_grid_info
    sigs = {(int(g.ncan), int(g.ntop), int(g.nbot), int(g.pft)) for g in gi}
    assert len(sigs) >= 2, (
        f"mixed PFT must yield >=2 structure groups (group-by-structure engages), got {sigs}")


def test_calibrated_physics_deploys_the_model_the_tables_were_fitted_to(
        monkeypatch, tmp_path):
    """The coupled tile must run the land model the baked tables were fitted to.

    Three things had to be true at once and none of them was: the stomatal switch
    on, the carbon scheme set, and a leaf-carbon state present.  With any one
    missing the flux code takes a different branch — no stomata at all, or the
    Jarvis model — and the baked canopy conductance (Vc_max25/g1/LCMA) never runs.
    The soil column has to match too, and it did not (3 m fitted, 6.375 m
    deployed, same layer count so nothing complained).
    """
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    from legoesm.driver.config import DycoreConfig, GridConfig
    _patch_land_loaders(monkeypatch)
    # The calibration the COUPLED driver deploys, so this exercises the model a
    # calibrated AMIP run actually builds.
    cal = biophysics_lmip_two_leaf_setup()

    # The MESH (Voronoi/MPAS) lane: the only one that hands the land tile's
    # solved fluxes to the atmosphere, and therefore the only one the calibrated
    # switch is allowed on.
    cfg = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        # The flux handoff rides the turbulence surface flux, so it needs a
        # turbulence scheme to ride (validation says so).
        turbulence="louis",
        land_calibrated_physics=True,
        # The canopy carries its own stomata, so the separate beta stays off.
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        # The land setup forces the snow-albedo feedback on, so the gate makes
        # the config state it rather than have it silently reversed.
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )
    cfg.validate_strict()
    driver = ModelDriver(cfg, output_dir=tmp_path)
    driver.setup()

    land_cfg = driver.physics.land_ml_cfg
    # Read the expectation off the setup rather than restating it: the two-leaf
    # canopy carries its own stomata, so the separate throttle is deliberately
    # off here, and a hardcoded True would fail for the right reason but the
    # wrong cause.
    assert land_cfg.stomata == cal["stomata"]
    assert type(land_cfg.surface_scheme) is type(cal["surface_scheme"])
    assert land_cfg.carbon.scheme == "differland"
    assert land_cfg.bulk_scheme == cal["bulk_scheme"]
    assert land_cfg.soil_grid == cal["soil_grid"]
    # The leaf-carbon state is the third condition; without it the SAME config
    # runs Jarvis instead, which is a different stomatal model with different
    # parameters, and the failure is completely silent.
    assert driver.physics.land_ml_carbon is not None
    ncol = int(jnp.asarray(driver.grid.latCell).size)   # mesh lane: per-cell
    assert driver.physics.land_ml_carbon.C_fol.shape == (ncol,)

    # And the CANOPY, not the Jarvis path, is the deployed GPP source.  The
    # two-leaf canopy carries its own Farquhar photosynthesis and publishes GPP
    # through ``SurfaceFluxOutput.gpp``, which the carbon cycle consumes directly
    # (multilayer_land.py: ``if surface_out.gpp is not None: gpp_override =
    # surface_out.gpp``) — it never falls back to the Jarvis
    # ``compute_effective_beta`` (that reads ``LandSurfaceParams.Vc_max25``,
    # which a ``CanopyLandParams`` does not carry).  So the meaningful checks
    # here are that the canopy scheme is deployed and its per-plant carbon
    # parameters are present and non-generic; the Jarvis-path beta check that
    # used to live here tested the wrong scheme for a two-leaf run.
    from legoesm.land.canopy.config import CanopyLandParams
    lp = driver.physics.land_ml_params
    assert isinstance(lp, CanopyLandParams), (
        "the calibrated two-leaf run must deploy CanopyLandParams (the GPP "
        "producer), not soil params")
    # The Farquhar carbon capacity the calibration baked must be present and
    # positive, so the canopy's photosynthesis is not inert.
    vc = np.asarray(lp.Vcmax25_C3_leaf)
    assert np.all(np.isfinite(vc)) and float(np.max(vc)) > 0.0, (
        "the baked per-plant Vcmax25 did not reach the canopy — its Farquhar "
        "photosynthesis is inert")


def test_without_the_flag_the_tile_is_unchanged(monkeypatch, tmp_path):
    """Default runs must be untouched: no stomata, no carbon state."""
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    assert driver.physics.land_ml_cfg.stomata.enabled is False
    assert driver.physics.land_ml_cfg.carbon.scheme == "none"
    assert driver.physics.land_ml_carbon is None


def test_driver_refuses_a_land_ic_from_a_different_soil_column(monkeypatch, tmp_path):
    """A soil state from another column must be refused by the RUN, not just by
    the loader in isolation.

    Both columns here have the same number of layers, which is exactly why the
    existing shape check let a state spun up over 6.375 m into a run using 3 m,
    where every soil temperature and moisture value would be read at the wrong
    depth and nothing anywhere would complain.
    """
    from legoesm.land.restart import save_land_restart
    from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid

    _patch_land_loaders(monkeypatch)
    src = ModelDriver(_small_cfg(), output_dir=tmp_path / "src")
    src.setup()
    n_layers = src.physics.land_ml_cfg.soil_grid.n_layers

    # Written as if spun up on a column with the SAME layer count and a
    # different depth.
    other = make_soil_grid(SoilGridConfig(n_layers=n_layers, total_depth=6.375,
                                          growth_factor=2.0)).dz
    ic = tmp_path / "wrong_column.npz"
    save_land_restart(ic, src._land_ml_state, land_mode="multilayer",
                      t_end_s=0.0, n_steps_completed=1, metadata={},
                      soil_dz=other)

    cfg = _small_cfg()._replace(land_ic_path=str(ic))
    with pytest.raises(ValueError, match="soil column"):
        ModelDriver(cfg, output_dir=tmp_path / "dst").setup()

    # The run's OWN column loads fine — so the guard is discriminating, not just
    # rejecting everything.
    ok = tmp_path / "right_column.npz"
    save_land_restart(ok, src._land_ml_state, land_mode="multilayer",
                      t_end_s=0.0, n_steps_completed=1, metadata={},
                      soil_dz=make_soil_grid(src.physics.land_ml_cfg.soil_grid).dz,
                      soil_hydraulics=_run_hydraulics_stamp(src),
                      hydraulics=src.physics.land_ml_cfg.hydraulics)
    dst = ModelDriver(_small_cfg()._replace(land_ic_path=str(ok)),
                      output_dir=tmp_path / "dst_ok")
    dst.setup()
    assert dst._land_ml_state.T_soil.shape[1] == n_layers


def test_snow_ageing_override_survives_the_calibration_reapply(monkeypatch, tmp_path):
    """The snow-albedo clock a run asks for must reach the land the run builds.

    This guards WIRING, not arithmetic. The existing coverage builds a
    ``LandAlbedoConfig`` directly, so deleting the driver's override would leave
    it green -- review caught that. The ordering is the whole point: the
    calibration re-apply rewrites every albedo scalar on the object the bake
    produced, so an override placed before it is silently discarded, and a run
    asking for a 150-day clock would quietly get the calibrated 3.674 days.

    Adopted into the production deck on 2026-09-13 against a measured 22 W/m2
    polar clear-sky reflection deficit, which makes the silent-discard failure
    mode expensive: the arm would score as "the snow clock does nothing".
    """
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()

    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        turbulence="louis",
        land_calibrated_physics=True,      # the re-apply that used to win
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )

    # CONTROL: no override => the calibration's own clock, whatever it is.
    # the CONTROL asks for the calibration's own clock (None); the default
    # is now the 150-day production value, so it must be set explicitly
    base = base._replace(land_snow_tau_days=None)
    base.validate_strict()
    ctl = ModelDriver(base, output_dir=tmp_path / "ctl")
    ctl.setup()
    tau_calibrated = float(ctl.physics.land_ml_cfg.land_albedo.tau_snow_decay)

    # ARM: the production value, in DAYS at the config boundary and SECONDS in
    # the physics -- the unit hop is where this would go wrong silently.
    cfg = base._replace(land_snow_tau_days=150.0)
    cfg.validate_strict()
    arm = ModelDriver(cfg, output_dir=tmp_path / "arm")
    arm.setup()
    tau_arm = float(arm.physics.land_ml_cfg.land_albedo.tau_snow_decay)

    assert tau_arm == pytest.approx(150.0 * 86400.0), (
        f"asked for a 150-day snow clock, the land model got {tau_arm / 86400.0:.3f} days")
    # NON-VACUITY: the calibration really does set a different value, so the
    # assertion above cannot pass by both sides happening to agree.
    assert tau_calibrated != pytest.approx(tau_arm), (
        "the calibration already used this value, so this test proves nothing")


def test_soil_freeze_thaw_reaches_the_land_the_mpas_run_builds(monkeypatch, tmp_path):
    """``land_soil_freeze_thaw`` must survive the bake, which rebuilds the soil
    thermal config with the switch at its library default (off). Same MPAS
    production-lane build as the snow-clock test above."""
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        turbulence="louis",
        land_calibrated_physics=True,
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )
    got = {}
    for on in (False, True):
        cfg = base._replace(land_soil_freeze_thaw=on)
        cfg.validate_strict()
        drv = ModelDriver(cfg, output_dir=tmp_path / f"ft{int(on)}")
        drv.setup()
        th = drv.physics.land_ml_cfg.thermal
        got[on] = th.enable_freeze_thaw
        # the per-column baked thermal inertia survives the override
        assert np.ndim(th.C_soil) == 2
    assert got == {False: False, True: True}


def test_soil_water_numerics_reach_the_mpas_land_and_the_run_record(monkeypatch, tmp_path):
    """The air-entry head must survive the bake (which rebuilds ``hydraulics``
    from the CLM map with library defaults) and be written to the run's
    resolved config."""
    import json
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        turbulence="louis",
        land_calibrated_physics=True,
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )
    cfg = base._replace(land_soil_vg_air_entry_m=-0.05)
    cfg.validate_strict()
    _LOADER_HEADS.clear()
    drv = ModelDriver(cfg, output_dir=tmp_path / "arm")
    drv.setup()
    # the CLM map (soil wilting point / field capacity) is built on the run's head
    assert _LOADER_HEADS and set(_LOADER_HEADS) == {-0.05}, _LOADER_HEADS
    lc = drv.physics.land_ml_cfg
    assert lc.hydraulics.retention_curve == "van_genuchten"
    assert np.ndim(lc.hydraulics.alpha_vg) == 2          # the baked per-column map survives
    assert lc.hydraulics.vg_air_entry_m == -0.05
    rec = json.loads((tmp_path / "arm" / "experiment_config.json").read_text())
    assert rec["land_soil_vg_air_entry_m"] == -0.05


def test_ice_sheet_firn_density_reaches_the_land_tile(monkeypatch):
    """The option exchanges the heat values of glacier cells in the deployed tile and of no other cell."""
    import legoesm.land.clm_surface_map as clm
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    glacier = jnp.asarray([0.0, 1.0, 1.0])
    monkeypatch.setattr(clm, "load_clm_surface", lambda *a, **k: {
        **_fake_surface_map(*a, **k), "glacier_frac": glacier})
    base = _small_cfg()._replace(land_soil_freeze_thaw=True)
    lat, lon = np.zeros(3), np.arange(3.0)
    ice, firn = (build_multilayer_land_tile(base._replace(land_ice_sheet_firn_density_kg_m3=r), lat, lon, None)[
        "cfg"].thermal for r in (None, 400.0))
    for k in ("C_soil", "k_solid"):
        a, b = np.asarray(getattr(ice, k))[:, 0], np.asarray(getattr(firn, k))[:, 0]
        assert a[0] == b[0] and (b[1:] < 0.7 * a[1:]).all(), (k, a, b)


def test_snow_layers_reach_the_land_tile(monkeypatch):
    """``land_snow_layers`` sets the conductivity, the store of meltwater and the thin upper
    layers of the deployed snowpack; the default changes nothing."""
    from legoesm.driver.model_driver import build_multilayer_land_tile
    from legoesm.land.snow_column import CLM5_LAYERS, SnowColumnConfig
    _patch_land_loaders(monkeypatch)
    base = _small_cfg()._replace(land_snow_scheme="layered")
    for layers, want in (("equal_mass", SnowColumnConfig()), ("clm5", SnowColumnConfig(**CLM5_LAYERS))):
        cfg = build_multilayer_land_tile(base._replace(land_snow_layers=layers), np.zeros(3), np.arange(3.0), None)["cfg"]
        assert (cfg.snow_scheme, cfg.snow_column) == ("layered", want)


def test_clm5_soil_water_reaches_the_land_tile(monkeypatch):
    """``land_soil_water_scheme="clm5"``: layered properties, supercooled water (none in an ice
    sheet) and the plants' limits by suction, which the plant tables must not replace."""
    import legoesm.land.clm_surface_map as clm
    from legoesm.driver.model_driver import build_multilayer_land_tile
    from legoesm.land.multilayer_land import plant_water_limits
    _patch_land_loaders(monkeypatch)
    layers = dict(pct_sand_levels=np.full((3, 10), 40.0), pct_clay_levels=np.full((3, 10), 20.0),
                  organic=np.tile(np.linspace(130.0, 0.0, 10), (3, 1)), glacier_frac=jnp.array([0.0, 0.5, 1.0]))
    monkeypatch.setattr(clm, "load_clm_surface", lambda *a, **k: {**_fake_surface_map(*a, **k), **layers})
    cfg = _small_cfg()._replace(land_surface_scheme="two_leaf", land_soil_freeze_thaw=True)
    tile = lambda c: build_multilayer_land_tile(c, np.zeros(3), np.arange(3.0), SimpleNamespace(lat=np.zeros(3)))
    off, on = tile(cfg), tile(cfg._replace(land_soil_water_scheme="clm5"))
    assert (off["cfg"].hydraulics.retention_curve, off["cfg"].thermal.supercooled, off["cfg"].plant_water_limits) == (
        "van_genuchten", None, "volumetric")
    soil, film = on["cfg"].hydraulics, on["cfg"].thermal.supercooled
    assert soil.retention_curve == "clapp_hornberger" and soil.theta_sat.shape[0] == 3 and soil.theta_sat[0, 0] > 0.8
    np.testing.assert_allclose(film.theta_sat, soil.theta_sat * np.array([[1.0], [0.5], [0.0]]))
    assert (on["cfg"].thermal.freeze_curve_width_K, off["cfg"].thermal.freeze_curve_width_K) == (0.05, 0.5)
    wilting, enough = plant_water_limits(on["params"], on["cfg"])
    assert wilting.shape == enough.shape == soil.theta_sat.shape and float(wilting[0, 0]) < float(wilting[0, -1])


def test_soil_heat_scheme_reaches_the_land_tile(monkeypatch):
    import legoesm.land.clm_surface_map as clm
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    levels = dict(pct_sand_levels=np.full((3, 10), 40.0), pct_clay_levels=np.full((3, 10), 20.0),
                  organic=np.tile(np.linspace(130.0, 0.0, 10), (3, 1)), glacier_frac=jnp.array([0.0, 0.5, 1.0]))
    monkeypatch.setattr(clm, "load_clm_surface", lambda *a, **k: {**_fake_surface_map(*a, **k), **levels})
    off, on, clm5 = (build_multilayer_land_tile(_small_cfg()._replace(land_soil_heat_scheme=s), np.zeros(3), np.arange(3.0),
                                                None)["cfg"].thermal for s in ("calibrated", "calibrated_organic", "clm5"))
    assert (off.scheme, on.scheme, clm5.scheme) == ("calibrated", "calibrated", "clm5") and off.organic_frac == 0.0
    assert on.organic_frac.shape == clm5.organic_frac.shape
    np.testing.assert_allclose(on.organic_frac[:, 0], [1.0, 0.5, 0.0], atol=0.12)
    np.testing.assert_allclose(on.k_solid[2], off.k_solid[2, 0], rtol=1e-6)              # ice sheet: as it was
    assert float(on.k_solid[0, 0]) < 0.5 * float(off.k_solid[0, 0])
    # the organic matter of our own map instead of CLM's: 65 kg/m3 to 0.2 m, none below
    import legoesm.land.global_surface_data as gsd
    monkeypatch.setattr(gsd, "organic_matter_of_surfdata", lambda path, grid: dict(
        organic=np.tile([65.0, 0.0], (3, 1)), organic_bottom_m=(0.2, np.inf)))
    ours = build_multilayer_land_tile(_small_cfg()._replace(
        land_soil_heat_scheme="calibrated_organic", land_soil_organic_source="surfdata"),
        np.zeros(3), np.arange(3.0), None)["cfg"].thermal
    np.testing.assert_allclose(ours.organic_frac[:, 0], [0.5, 0.25, 0.0], rtol=1e-6)
    assert float(ours.organic_frac[0, -1]) == 0.0


def test_clm5_soil_column_reaches_the_land_tile(monkeypatch):
    """``land_soil_column="clm5"``: CLM5's layers, rock below the depth of the surface file, none without it."""
    import legoesm.land.clm_surface_map as clm
    from legoesm.driver.model_driver import build_multilayer_land_tile
    from legoesm.land.soil_grid import CLM5_GRID
    _patch_land_loaders(monkeypatch)
    layers = dict(pct_sand_levels=np.full((3, 10), 40.0), pct_clay_levels=np.full((3, 10), 20.0),
                  organic=np.tile(np.linspace(130.0, 0.0, 10), (3, 1)), glacier_frac=jnp.array([0.0, 0.5, 1.0]))
    cfg = _small_cfg()._replace(
        land_surface_scheme="two_leaf", land_soil_freeze_thaw=True, land_soil_water_scheme="clm5",
        land_soil_heat_scheme="clm5", land_soil_column="clm5", land_ice_sheet_firn_density_kg_m3=400.0)
    tile = lambda: build_multilayer_land_tile(cfg, np.zeros(3), np.arange(3.0), SimpleNamespace(lat=np.zeros(3)))
    monkeypatch.setattr(clm, "load_clm_surface", lambda *a, **k: {**_fake_surface_map(*a, **k), **layers})
    with pytest.raises(ValueError, match="needs zbedrock"):
        tile()
    layers["bedrock_depth"] = np.array([1.0, 50.0, 0.0])
    got = tile()["cfg"]
    rock = np.asarray(got.thermal.bedrock)
    assert got.soil_grid == CLM5_GRID and (~rock).sum(1).tolist() == [9, 20, 20]
    for soil in (got.hydraulics, got.thermal.supercooled):
        assert (np.asarray(soil.theta_sat)[rock] < 0.03).all()
    assert (np.asarray(got.hydraulics.theta_sat)[~rock] > 0.3).all()


def test_rain_snow_split_reaches_the_land_tile(monkeypatch):
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    for split in ("air", "clm5"):
        tile = build_multilayer_land_tile(_small_cfg()._replace(land_rain_snow_split=split), np.zeros(3), np.arange(3.0), None)
        assert tile["cfg"].rain_snow_split == split


def test_snow_ground_heat_reaches_the_land_tile(monkeypatch):
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    for heat in ("shared", "own"):
        tile = build_multilayer_land_tile(_small_cfg()._replace(land_snow_ground_heat=heat), np.zeros(3), np.arange(3.0), None)
        assert tile["cfg"].snow_ground_heat == heat


def test_snow_brightness_refuses_a_surface_file_without_soot_and_dust(monkeypatch):
    """``land_snow_albedo_scheme="snicar"`` reads what falls on the snow from the surface file;
    without it the snow would silently stay clean."""
    import legoesm.land.boundary_data as bd
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    fake = bd.init_land_surface_data

    cfg = _small_cfg()._replace(land_surface_scheme="two_leaf", land_snow_scheme="layered",
                                land_snow_albedo_scheme="snicar")
    gap = np.zeros((12, 3, 2))
    gap[4, 1, 0] = np.nan
    for falls, message in ((None, "has no soot_deposition"), (gap, "has missing values")):
        def loader(*args, falls=falls, **kwargs):
            cfg, params, gsd = fake(*args, **kwargs)
            return cfg, params, SimpleNamespace(**vars(gsd), soot_dust_monthly=falls)
        monkeypatch.setattr(bd, "init_land_surface_data", loader)
        with pytest.raises(ValueError, match=message):
            build_multilayer_land_tile(cfg, np.zeros(3), np.arange(3.0), SimpleNamespace(lat=np.zeros(3)))


def test_surface_water_reaches_the_tile_and_refuses_a_file_without_its_fields(monkeypatch):
    """``land_surface_water_scheme="clm5"`` reads saturated area and slope from the surface file."""
    import legoesm.land.boundary_data as bd
    from legoesm.driver.model_driver import build_multilayer_land_tile
    _patch_land_loaders(monkeypatch)
    fake = bd.init_land_surface_data
    cfg = _small_cfg()._replace(land_surface_scheme="two_leaf", land_snow_scheme="layered",
                                land_soil_freeze_thaw=True)
    tile = lambda c: build_multilayer_land_tile(c, np.zeros(3), np.arange(3.0), SimpleNamespace(lat=np.zeros(3)))
    assert tile(cfg)["cfg"].surface_water_scheme == "pond"
    area, slope = np.full((12, 3), 0.1), np.ones(3)
    for wet in ((None, slope), (area, None), (area * np.nan, slope), (area + 1.0, slope), (area, -slope),
                (area, slope)):
        def loader(*args, wet=wet, **kwargs):
            cfg, params, gsd = fake(*args, **kwargs)
            return cfg, params, SimpleNamespace(**vars(gsd), saturated_area_monthly=wet[0], slope_deg=wet[1])
        monkeypatch.setattr(bd, "init_land_surface_data", loader)
        on = cfg._replace(land_surface_water_scheme="clm5")
        if wet[0] is area and wet[1] is slope:
            assert tile(on)["cfg"].surface_water_scheme == "clm5"
        else:
            with pytest.raises(ValueError, match="no saturated_area .* and topographic_slope"):
                tile(on)


def test_canopy_b0_stress_and_interception_reach_the_mpas_land(monkeypatch, tmp_path):
    """``land_canopy_stress_b0`` / ``land_canopy_interception`` must survive
    the calibration bake, which rebuilds the surface scheme at its library
    default, and interception must allocate the canopy water store."""
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.canopy.interception import InterceptionConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        turbulence="louis",
        land_calibrated_physics=True,
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )
    got = {}
    for arm, (sb0, icp) in {"default": (True, False),
                            "flipped": (False, True)}.items():
        cfg = base._replace(land_canopy_stress_b0=sb0,
                            land_canopy_interception=icp)
        cfg.validate_strict()
        drv = ModelDriver(cfg, output_dir=tmp_path / arm)
        drv.setup()
        lc = drv.physics.land_ml_cfg
        got[arm] = (lc.surface_scheme.stress_b0,
                    isinstance(lc.interception, InterceptionConfig),
                    drv._land_ml_state.W_canopy is not None)
    assert got == {"default": (True, False, False),
                   "flipped": (False, True, True)}


def test_canopy_snow_reaches_the_mpas_land(monkeypatch, tmp_path):
    """``land_canopy_snow`` (with the masking it needs) survives the
    calibration bake, carries its widths into CanopySnowConfig and allocates
    the canopy snow store; off leaves neither."""
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.canopy.interception import CanopySnowConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True, turbulence="louis", land_calibrated_physics=True,
        land_stomatal_beta=False, land_surface_scheme="two_leaf",
        snow_albedo_feedback=True, land_canopy_snow_masking=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
    )
    got = {}
    for arm, kw in {"off": {}, "on": dict(
            land_canopy_snow=True, land_canopy_snow_temperature_width_K=0.25,
            land_canopy_two_stream_albedo=True)}.items():
        cfg = base._replace(**kw)
        cfg.validate_strict()
        drv = ModelDriver(cfg, output_dir=tmp_path / arm)
        drv.setup()
        cs = drv.physics.land_ml_cfg.canopy_snow
        assert drv.physics.land_ml_cfg.canopy_two_stream_albedo is (arm == "on")
        got[arm] = (cs, drv._land_ml_state.W_canopy_snow is not None)
    assert got["off"] == (None, False)
    assert got["on"] == (CanopySnowConfig(temperature_width_K=0.25), True)


def test_two_leaf_land_stress_reaches_clubb_winds(monkeypatch, tmp_path):
    """land_stress_from_land on the production pairing: the TWO-LEAF
    canopy's solved stress handed to CLUBB on the mesh lane.  The run must
    complete finite and its winds must differ from the same run with the bulk
    stress (the canopy's tau reaches the boundary layer).  Unset (AUTO) on
    this eligible pairing must be bit-identical to explicit on."""
    from legoesm.driver.config import DycoreConfig, GridConfig
    _patch_land_loaders(monkeypatch)
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        days=2401.0 / 86400.0,               # 4 steps
        land_beta_soil=True, turbulence="clubb",
        land_surface_scheme="two_leaf", snow_albedo_feedback=True,
        land_params_refresh=False)   # the fixture has no LAI climatology
    runs = {}
    for name, on in (("off", False), ("on", True), ("auto", None)):
        cfg = base._replace(land_stress_from_land=on)
        cfg.validate_strict()
        d = ModelDriver(cfg, output_dir=tmp_path / name)
        d.setup()
        assert d.run() == "COMPLETED"
        runs[name] = np.asarray(d.state.u.data)
    assert np.isfinite(runs["on"]).all()
    assert np.max(np.abs(runs["on"] - runs["off"])) > 0.0, (
        "two-leaf land stress did not reach the CLUBB winds")
    np.testing.assert_array_equal(runs["auto"], runs["on"])


@pytest.mark.parametrize("schedule", [
    dict(solve_group=64), dict(compact_initial_passes=5, compact_batch_size=512, retry_steps=7)])
def test_canopy_smoothing_widths_survive_the_calibration(schedule, monkeypatch, tmp_path):
    """The calibration replaces surface_scheme with a fresh two-leaf config, so
    deck widths set before it would be discarded; they must reach the solve."""
    from legoesm.driver.config import DycoreConfig, GridConfig
    from legoesm.land.canopy.config import CanopyConfig
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    _patch_land_loaders(monkeypatch)
    cal = biophysics_lmip_two_leaf_setup()
    base = _small_cfg()._replace(
        grid=GridConfig(grid_type="mpas", resolution=2, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        land_beta_soil=True,
        turbulence="louis",
        land_calibrated_physics=True,
        land_stomatal_beta=False,
        land_surface_scheme="two_leaf",
        snow_albedo_feedback=True,
        multilayer_n_layers=cal["soil_grid"].n_layers,
        multilayer_soil_depth=cal["soil_grid"].total_depth,
        land_canopy_rh_cap_smoothing_width=0.02,
        land_canopy_zeta_cap_smoothing_width=0.03,
        land_canopy_most_n_iters=7,
        **{f"land_canopy_{k}": v for k, v in schedule.items()},
    )
    d = CanopyConfig()
    assert (d.rh_cap_smoothing_width, d.zeta_cap_smoothing_width, d.most_n_iters) != (0.02, 0.03, 7)
    assert all(getattr(d, k) != v for k, v in schedule.items())
    base.validate_strict()
    drv = ModelDriver(base, output_dir=tmp_path / "w")
    drv.setup()
    ss = drv.physics.land_ml_cfg.surface_scheme
    assert (ss.rh_cap_smoothing_width, ss.zeta_cap_smoothing_width, ss.most_n_iters) == (0.02, 0.03, 7)
    assert {k: getattr(ss, k) for k in schedule} == schedule


def test_pipeline_land_tile_gets_moist_lowest_level_density(monkeypatch, tmp_path):
    """F28 (review 2026-10-10): the PhysicsPipeline land tile forces the land
    with the canonical extractor's air -- the coordinate's lowest FULL-level
    pressure and the moist density there, ``p_lowest / (R_d T_v)`` -- not the
    surface-pressure dry form ``p_s / (R_d T)`` with ``p_lowest = 0.99 p_s``.
    The old form is ~1-2 % denser, so the 1e-12 check fails on a revert."""
    import legoesm.land.multilayer_land as _mll
    from legoesm import constants
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    seen = {}
    real = _mll.step_multilayer_land

    def _capture(land, forcing, *a, **k):
        seen["f"] = forcing
        return real(land, forcing, *a, **k)

    monkeypatch.setattr(_mll, "step_multilayer_land", _capture)
    ncol = int(driver._land_ml_state.T_soil.shape[0])
    rng = np.random.default_rng(0)
    T = driver.state.T.data
    q_v = jnp.asarray(rng.uniform(0.002, 0.018, size=T.shape))
    driver.physics._step_multilayer_land_tile(
        driver._land_ml_state, jnp.full(ncol, 400.0), jnp.full(ncol, 350.0),
        T, driver.state.p_s.data, q_v, driver.state.u.data,
        driver.state.v.data, None, 600.0)
    f = seen["f"]
    ps = np.asarray(f.p_surface)
    want_p = np.asarray(driver.physics.sigma_coord.pressure_at_full(
        jnp.asarray(ps)))[..., -1]
    np.testing.assert_allclose(np.asarray(f.p_lowest), want_p, rtol=1e-12)
    T_v = np.asarray(f.T_lowest) * (
        1.0 + (1.0 / constants.epsilon - 1.0) * np.asarray(f.q_lowest))
    np.testing.assert_allclose(np.asarray(f.rho_lowest),
                               want_p / (constants.R_d * T_v), rtol=1e-12)
    # the moisture really is in the forcing (q varies), so T_v != T matters
    assert float(np.max(np.asarray(f.q_lowest))) > 0.01


def _tile_forcing(monkeypatch, tmp_path, precip, frozen):
    """The forcing the pipeline land tile hands the land model for a given
    lagged precip / frozen pair (captured from step_multilayer_land)."""
    import legoesm.land.multilayer_land as _mll
    _patch_land_loaders(monkeypatch)
    driver = ModelDriver(_small_cfg(), output_dir=tmp_path)
    driver.setup()
    seen = {}
    real = _mll.step_multilayer_land

    def _capture(land, forcing, *a, **k):
        seen["f"] = forcing
        return real(land, forcing, *a, **k)

    monkeypatch.setattr(_mll, "step_multilayer_land", _capture)
    ncol = int(driver._land_ml_state.T_soil.shape[0])
    T = driver.state.T.data
    driver.physics._step_multilayer_land_tile(
        driver._land_ml_state, jnp.full(ncol, 400.0), jnp.full(ncol, 350.0),
        T, driver.state.p_s.data, driver.q_v, driver.state.u.data,
        driver.state.v.data, precip(ncol), 600.0,
        precip_frozen_col=None if frozen is None else frozen(ncol))
    return seen["f"]


def test_pipeline_land_tile_snow_is_the_atmosphere_frozen_flux(
        monkeypatch, tmp_path):
    """F29 (review 2026-10-10): the pipeline land tile takes its snowfall from
    the atmosphere's own (lagged) frozen surface flux, bounded by the total,
    not a hard 0 C re-split of the total.  The frozen flux here is a
    temperature-independent fraction (and one column exceeds the total), so
    the old where(T_low < 273.15, P, 0) cannot reproduce it."""
    rng = np.random.default_rng(1)
    P = rng.uniform(1e-5, 1e-4, size=4096)
    fr = 0.37 * P
    fr[0] = 2.0 * P[0]            # bounded by the total
    f = _tile_forcing(monkeypatch, tmp_path,
                      lambda n: jnp.asarray(P[:n]), lambda n: jnp.asarray(fr[:n]))
    n = int(np.asarray(f.precip_total).shape[0])
    want = np.minimum(fr[:n], P[:n])
    np.testing.assert_allclose(np.asarray(f.precip_snow), want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(f.precip_total), P[:n], rtol=1e-12)


def test_pipeline_land_tile_refuses_precip_without_its_frozen_part(
        monkeypatch, tmp_path):
    """F29: precipitation without its frozen part (an ML emulator) is refused,
    never re-split by temperature."""
    import pytest
    with pytest.raises(ValueError, match="precip_frozen"):
        _tile_forcing(monkeypatch, tmp_path,
                      lambda n: jnp.full(n, 1e-5), None)


def _strict_errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return str(e)
    return ""


def test_multilayer_land_off_the_column_loop_needs_ml_pipeline():
    """Production full physics runs only on the column loop; the compiled
    pipeline keeps it for ML training, which opts in with ml_pipeline."""
    pipe = dict(grid=GridConfig(grid_type="latlon"), use_multilayer_land=True,
                land_mask_path="land_mask.nc")
    assert "ml_pipeline=True" in _strict_errors(ExperimentConfig(**pipe))
    ExperimentConfig(ml_pipeline=True, **pipe).validate_strict()
    ExperimentConfig(dycore=DycoreConfig(column_lane=True),
                     **pipe).validate_strict()
    # the opt-in covers land only: CAM6 clouds were never wired on the pipeline
    assert "cam6_clubb' is wired on the MPAS lane only" in _strict_errors(
        ExperimentConfig(ml_pipeline=True, cloud_scheme="cam6_clubb", **pipe))


def _floor_off(monkeypatch):
    """The driver's seed lift disabled: the floor it reads becomes -1."""
    import legoesm.land.richards as rich
    real = rich.dry_floor
    monkeypatch.setattr(rich, "dry_floor", lambda h: (real(h)[0], -1.0))


def _dry_seed_cfg():
    """A cold-start seed at the residual (porosity fraction 0.1 = 0.045, clipped up to theta_r plus
    the edge guard, 0.051), below this soil's Richards dry floor (0.0512)."""
    return _small_cfg()._replace(land_soil_init="saturation_fraction",
                                 land_soil_moisture_init_frac=0.1)


def test_cold_start_seed_below_dry_floor_creates_no_water(monkeypatch, tmp_path):
    """A cold-start seed below the Richards dry floor starts AT the floor, so
    the first solve creates no water (it used to lift the column for free)."""
    from legoesm.land.richards import dry_floor, solve_richards
    from legoesm.land.soil_grid import make_soil_grid

    _patch_land_loaders(monkeypatch)
    drv = ModelDriver(_dry_seed_cfg(), output_dir=tmp_path)
    drv.setup()
    cfg = drv.physics.land_ml_cfg
    st = drv._land_ml_state
    floor = np.asarray(dry_floor(cfg.hydraulics)[1])
    seed = 0.0 * np.asarray(cfg.hydraulics.theta_sat) + np.asarray(
        cfg.hydraulics.theta_r) + 1.0e-3
    assert float(np.max(seed - floor)) < 0.0      # the seed IS below the floor
    theta = np.asarray(st.theta_soil)
    # storage dtype may be fp32: equal to the floor to its rounding
    np.testing.assert_allclose(theta, np.broadcast_to(floor, theta.shape),
                               rtol=1e-6)

    ncol, nl = theta.shape
    out = solve_richards(
        st.psi_soil, st.theta_soil, make_soil_grid(cfg.soil_grid),
        cfg.hydraulics, cfg.richards, jnp.zeros(ncol), jnp.zeros((ncol, nl)),
        600.0, surface_water=st.surface_water)
    # without the lift the column gains (floor - seed) x 2.5 m, ~5e-4 m here
    assert float(np.max(np.abs(np.asarray(out.water_created)))) < 1e-7


def test_cold_start_seed_above_floor_is_bitwise_unchanged(monkeypatch, tmp_path):
    from legoesm.land.richards import dry_floor

    _patch_land_loaders(monkeypatch)
    on = ModelDriver(_small_cfg(), output_dir=tmp_path / "on")
    on.setup()
    floor = np.asarray(dry_floor(on.physics.land_ml_cfg.hydraulics)[1])
    assert np.all(np.asarray(on._land_ml_state.theta_soil) > floor)
    _floor_off(monkeypatch)
    off = ModelDriver(_small_cfg(), output_dir=tmp_path / "off")
    off.setup()
    for name in ("theta_soil", "psi_soil", "T_soil"):
        np.testing.assert_array_equal(
            np.asarray(getattr(on._land_ml_state, name)),
            np.asarray(getattr(off._land_ml_state, name)), err_msg=name)


def _land_ic_at(theta, monkeypatch, tmp_path):
    """A same-hydraulics land start file with uniform soil water ``theta``."""
    from legoesm.land.restart import save_land_restart

    _patch_land_loaders(monkeypatch)
    src = ModelDriver(_dry_seed_cfg(), output_dir=tmp_path / "src")
    src.setup()
    spun = src._land_ml_state._replace(
        theta_soil=jnp.full_like(src._land_ml_state.theta_soil, theta),
        T_soil=jnp.asarray(np.asarray(src._land_ml_state.T_soil) + 3.0))
    ic = tmp_path / f"land_ic_{theta}.npz"
    save_land_restart(ic, spun, land_mode="multilayer",
                      t_end_s=365 * 86400.0, n_steps_completed=1, metadata={},
                      soil_grid=src.physics.land_ml_cfg.soil_grid,
                      soil_hydraulics=_run_hydraulics_stamp(src),
                      hydraulics=src.physics.land_ml_cfg.hydraulics)
    return _dry_seed_cfg()._replace(land_ic_path=str(ic))


def test_land_ic_file_start_is_bitwise_unchanged_by_the_floor_lift(
        monkeypatch, tmp_path):
    """A start file at or above the dry floor loads as written, bitwise the
    same with the cold-start lift disabled."""
    cfg = _land_ic_at(0.06, monkeypatch, tmp_path)   # floor here is 0.0512
    on = ModelDriver(cfg, output_dir=tmp_path / "on")
    on.setup()
    np.testing.assert_allclose(np.asarray(on._land_ml_state.theta_soil),
                               0.06, rtol=1e-6)
    _floor_off(monkeypatch)
    off = ModelDriver(cfg, output_dir=tmp_path / "off")
    off.setup()
    for name in ("theta_soil", "psi_soil", "T_soil", "snow_depth"):
        np.testing.assert_array_equal(
            np.asarray(getattr(on._land_ml_state, name)),
            np.asarray(getattr(off._land_ml_state, name)), err_msg=name)


def test_land_ic_file_below_the_dry_floor_is_refused(monkeypatch, tmp_path):
    """A same-hydraulics start file below the floor would have the first
    solve create the difference; setup refuses it, naming the amount."""
    cfg = _land_ic_at(0.0505, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="below this run's Richards dry floor"):
        ModelDriver(cfg, output_dir=tmp_path / "dst").setup()


def test_every_land_forcing_field_is_classed_extensive_or_intensive():
    """A new AtmToSurface field must be classed: an amount the land books
    over its step or a state it reads as is."""
    from legoesm.core.coupling_fields import AtmToSurface
    from legoesm.driver.model_driver import (
        LAND_EXTENSIVE_FORCING, LAND_INTENSIVE_FORCING)
    ext, inten = set(LAND_EXTENSIVE_FORCING), set(LAND_INTENSIVE_FORCING)
    assert not ext & inten
    assert ext | inten == set(AtmToSurface._fields)


def test_bootstrap_then_regular_call_books_each_sample_once():
    """Water booking across a start: the bootstrap call (one sample, advances
    K*DT) plus the next regular call (samples 2..K+1, K*DT) book exactly the
    sum of the samples' rain and snow x DT.  Downward SW/LW reach the
    bootstrap call unscaled (user 2026-11-19), so the radiation booked is the
    samples' plus (K-1) x the first sample."""
    import jax
    from legoesm.core.coupling_fields import AtmToSurface
    from legoesm.driver.model_driver import land_bootstrap_forcing
    K, DT = 3, 300.0
    rng = np.random.default_rng(0)

    def sample():
        return AtmToSurface(**{f: jnp.asarray(rng.uniform(0.0, 400.0, 4))
                               for f in AtmToSurface._fields})
    s = [sample() for _ in range(K + 1)]
    boot = land_bootstrap_forcing(s[0], 1, K)
    reg = jax.tree_util.tree_map(lambda *x: sum(x) / K, *s[1:])
    # named here, not read from the module, so dropping one there fails here
    for f in ("precip_total", "precip_snow"):
        booked = (np.asarray(getattr(boot, f))
                  + np.asarray(getattr(reg, f))) * K * DT
        fell = sum(np.asarray(getattr(x, f)) for x in s) * DT
        np.testing.assert_allclose(booked, fell, rtol=1e-12, err_msg=f)
    for f in ("sw_down", "lw_down"):
        np.testing.assert_array_equal(np.asarray(getattr(boot, f)),
                                      np.asarray(getattr(s[0], f)), err_msg=f)
        booked = (np.asarray(getattr(boot, f))
                  + np.asarray(getattr(reg, f))) * K * DT
        fell = sum(np.asarray(getattr(x, f)) for x in s) * DT
        np.testing.assert_allclose(
            booked - fell, (K - 1) * np.asarray(getattr(s[0], f)) * DT,
            rtol=1e-12, err_msg=f)
    np.testing.assert_array_equal(np.asarray(boot.T_lowest),
                                  np.asarray(s[0].T_lowest))
    # n > 1 samples (a start mid-interval): water x n/K, radiation as is
    boot2 = land_bootstrap_forcing(s[1], 2, 4)
    np.testing.assert_allclose(np.asarray(boot2.precip_total),
                               np.asarray(s[1].precip_total) * 0.5, rtol=1e-15)
    np.testing.assert_array_equal(np.asarray(boot2.sw_down),
                                  np.asarray(s[1].sw_down))


def test_clm5_plants_bring_their_leaf_exchange(monkeypatch):
    """``land_canopy_plant_constants: clm5`` sets CLM5's leaf transfer coefficient (0.01);
    the calibrated plants keep the canopy's own."""
    from legoesm.driver.model_driver import build_multilayer_land_tile
    from legoesm.land.surface_scheme import TwoLeafCanopyConfig
    _patch_land_loaders(monkeypatch)
    base = _canopy_cfg()._replace(land_surface_scheme="two_leaf")
    for plants, want in (("calibrated", TwoLeafCanopyConfig().cv), ("clm5", 0.01)):
        cfg = build_multilayer_land_tile(base._replace(land_canopy_plant_constants=plants),
                                         np.zeros(3), np.arange(3.0), SimpleNamespace(lat=np.zeros(3)))["cfg"]
        assert cfg.surface_scheme.cv == want
