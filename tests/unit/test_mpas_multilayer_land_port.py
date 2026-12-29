"""Multilayer (Richards) land tile on the MPAS lane (tasks/mpas_land_port.md).

Covers the port seams end-to-end, offline (loaders monkeypatched, no
network).  Tests on the default two-leaf canopy also need the harmonized
surfdata NetCDF for its per-PFT parameters and FAIL, never skip, without it
(``tests/_land_surfdata.py``; override with LEGOESM_TEST_SURFDATA):

1. ``_setup_multilayer_land`` builds per-cell land columns from
   ``VoronoiMesh.latCell/lonCell`` (the old crash: no ``lat/lat2d``).
2. The MPAS driver loop steps the tile (soil state EVOLVES over a short run)
   with the skin-T feedback through ``forcing['T_sfc']``, and the atmosphere
   stays finite.
3. The surface-flux export chain carries the new DOWNWELLING fields
   (``HydrostaticTendencies.sw_down_sfc/lw_down_sfc`` — the land forcing).
4. Checkpoint round-trip: ``land_ml_*`` ride the MPAS npz and restore
   bit-exact (fail-loud contract of #730/#770).
"""

from __future__ import annotations

import glob
import os

import numpy as np
from legoesm import constants
import jax
import jax.numpy as jnp
import pytest

from legoesm.driver.config import (
    ExperimentConfig, GridConfig, DycoreConfig, OutputConfig,
)
from legoesm.driver.model_driver import ModelDriver
from tests._land_surfdata import require_surfdata

from scripts.validate.shared.mpas_land import DT, MPAS_NLEV, MPAS_RES, _patch_land_loaders

FOUR_STEPS_DAYS = 1201.0 / 86400.0      # int(1201/300) = 4 steps
TWO_STEPS_DAYS = 601.0 / 86400.0


def _build_driver(tmpdir: str, days: float, *, turbulence: str = "none",
                  beta_soil: bool = False, radiation: str = "gray",
                  use_multilayer: bool = True, distributed: bool = False,
                  precision: str = "fp64", **extra) -> ModelDriver:
    # The default land scheme is the two-leaf canopy; it needs the real
    # per-PFT surfdata (soil hydraulics still come from the synthetic map).
    if use_multilayer and "land_surface_scheme" not in extra:
        extra["surfdata_path"] = require_surfdata()
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=MPAS_RES,
                        nlev=MPAS_NLEV, vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=DT),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        days=days, dataset="analytical", radiation=radiation,
        convection="none", turbulence=turbulence, precision=precision,
        distributed=distributed,
        land_mask_path="synthetic.nc",      # truthy -> land block (loader patched)
        use_multilayer_land=use_multilayer,
        multilayer_n_layers=4, multilayer_soil_depth=2.0,
        land_beta_soil=beta_soil,
        **extra,
    )
    d = ModelDriver(cfg, output_dir=tmpdir)
    d.setup()
    return d


def test_setup_builds_land_columns_on_voronoi(monkeypatch, tmp_path):
    """latCell/lonCell drive the column build: (nCells, n_layers) soil state,
    land_ml_lat == mesh.latCell (radians)."""
    from legoesm.land.state import MultiLayerLandState
    _patch_land_loaders(monkeypatch)
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS)

    from legoesm.land.canopy import CanopyConfig
    assert isinstance(d.physics.land_ml_cfg.surface_scheme, CanopyConfig)
    ncell = int(np.asarray(d.grid.latCell).size)
    st = d._land_ml_state
    assert isinstance(st, MultiLayerLandState)
    assert st.T_soil.shape == (ncell, 4)
    np.testing.assert_allclose(
        np.asarray(d.physics.land_ml_lat), np.asarray(d.grid.latCell))
    assert np.all((np.asarray(st.T_soil) > 180.0)
                  & (np.asarray(st.T_soil) < 340.0))


def test_run_steps_land_and_stays_finite(monkeypatch, tmp_path):
    """A short MPAS run advances the soil columns (state EVOLVES — the tile is
    stepped, not carried) and the atmosphere stays finite with the skin-T
    feedback active."""
    _patch_land_loaders(monkeypatch)
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS)
    T_soil_0 = np.asarray(d._land_ml_state.T_soil).copy()

    assert d.run() == "COMPLETED"

    T_soil_1 = np.asarray(d._land_ml_state.T_soil)
    assert np.all(np.isfinite(np.asarray(d.state.T.data)))
    assert np.all(np.isfinite(T_soil_1))
    # The tile stepped: surface soil layer moved somewhere on the mesh.
    assert np.max(np.abs(T_soil_1[:, 0] - T_soil_0[:, 0])) > 0.0


def test_tendencies_carry_downwelling_fields():
    """HydrostaticTendencies carries sw_down_sfc/lw_down_sfc (None defaults),
    and the MPAS surface-diagnostic tuple exports them at slots 8/9, which is
    where the land marshal reads them.  The tuple is built by NAME from
    MPAS_SFC_DIAG_EXTRA_KEYS after the 3 fixed slots (sw_net, lw_net, precip),
    so a rename or a reorder of those keys breaks the land forcing — this pins
    it.  The fields' position inside the NamedTuple is not the contract."""
    from legoesm.core.state import (
        HydrostaticTendencies, MPAS_SFC_DIAG_EXTRA_KEYS)
    fields = HydrostaticTendencies._fields
    assert "sw_down_sfc" in fields and "lw_down_sfc" in fields
    assert 3 + MPAS_SFC_DIAG_EXTRA_KEYS.index("sw_down_sfc") == 8
    assert 3 + MPAS_SFC_DIAG_EXTRA_KEYS.index("lw_down_sfc") == 9
    # Defaults are None so every positional constructor stays valid.
    assert HydrostaticTendencies._field_defaults["sw_down_sfc"] is None
    assert HydrostaticTendencies._field_defaults["lw_down_sfc"] is None


def test_traced_beta_soil_reaches_turbulence(monkeypatch, tmp_path):
    """#1312 phase 2b: land_beta_soil threads a per-cell root-zone
    beta_soil into the turbulence surface humidity (forcing['beta_land']).

    The synthetic map cold-starts the soil BETWEEN wilting and field capacity
    (theta ~ 0.5*theta_sat = 0.225, wp 0.12, fc 0.30) so beta_soil is strictly
    inside (beta_min, 1) — the throttle must CHANGE the integrated state
    relative to the same run without the flag (which runs the land fraction
    saturated, beta = 1)."""
    _patch_land_loaders(monkeypatch)
    d_off = _build_driver(str(tmp_path / "off"), FOUR_STEPS_DAYS,
                          turbulence="louis")
    assert d_off.run() == "COMPLETED"

    d_on = _build_driver(str(tmp_path / "on"), FOUR_STEPS_DAYS,
                         turbulence="louis", beta_soil=True)
    assert d_on.run() == "COMPLETED"

    # The seeded traced beta exists, has cell shape, and is a REAL throttle
    # (strictly below 1 somewhere: the soil is between wp and fc).
    from legoesm.land.multilayer_land import land_tile_beta_soil
    beta = np.asarray(land_tile_beta_soil(
        d_on._land_ml_state.theta_soil, d_on._land_ml_state.T_soil,
        d_on.physics.land_ml_cfg,
        d_on.physics.land_ml_params))
    ncell = int(np.asarray(d_on.grid.latCell).size)
    assert beta.shape == (ncell,)
    assert np.all((beta >= 0.0) & (beta <= 1.0))
    assert float(beta.min()) < 0.999, "soil between wp and fc must throttle"

    dq = np.max(np.abs(np.asarray(d_on.state.tracers["q_v"].data)
                       - np.asarray(d_off.state.tracers["q_v"].data)))
    assert np.isfinite(np.asarray(d_on.state.T.data)).all()
    assert dq > 0.0, (
        "land_beta_soil=True left q_v bit-identical to the saturated "
        "run — forcing['beta_land'] is not reaching the turbulence "
        "surface flux")


def test_land_stress_from_land_reaches_the_winds(monkeypatch, tmp_path):
    """land_stress_from_land hands the land tile's stress magnitude to the
    turbulence (forcing['taumag_land']); the run must differ from the same run
    with the bulk stress, and only in the winds' surface drag path."""
    _patch_land_loaders(monkeypatch)
    # The synthetic map carries no per-PFT canopy tables, so the bulk-flux
    # land scheme (which also solves a stress) stands in for the canopy.
    kw = dict(turbulence="louis", beta_soil=True,
              land_surface_scheme="simple_seb", land_params_refresh=False)
    d_off = _build_driver(str(tmp_path / "off"), FOUR_STEPS_DAYS, **kw,
                          land_stress_from_land=False)
    assert d_off.run() == "COMPLETED"
    d_on = _build_driver(str(tmp_path / "on"), FOUR_STEPS_DAYS, **kw,
                         land_stress_from_land=True)
    assert d_on.run() == "COMPLETED"
    u_on = np.asarray(d_on.state.u.data)
    assert np.isfinite(u_on).all()
    assert np.max(np.abs(u_on - np.asarray(d_off.state.u.data))) > 0.0, (
        "land_stress_from_land=True left the winds bit-identical — the "
        "land stress is not reaching the turbulence")


def test_beta_soil_without_multilayer_land_is_refused(monkeypatch, tmp_path):
    """Inert-corner rejection: the flag without the multilayer land has no
    soil moisture to derive beta from — refused FAIL-EARLY at config
    validation (driver construction), not silently ignored."""
    _patch_land_loaders(monkeypatch)
    with pytest.raises(ValueError, match="land_beta_soil"):
        _build_driver(str(tmp_path), FOUR_STEPS_DAYS, turbulence="louis",
                      beta_soil=True, use_multilayer=False)


def test_checkpoint_roundtrips_land_state(monkeypatch, tmp_path):
    """land_ml_* ride the MPAS checkpoint npz and restore bit-exact into a
    fresh driver (the #730 fail-loud restore contract, now on the MPAS lane)."""
    _patch_land_loaders(monkeypatch)
    outA = str(tmp_path / "a")
    dA = _build_driver(outA, TWO_STEPS_DAYS)
    assert dA.run() == "COMPLETED"
    ckpt = sorted(glob.glob(os.path.join(outA, "checkpoint_day_*.npz")))[-1]

    dB = _build_driver(str(tmp_path / "b"), TWO_STEPS_DAYS)
    dB.load_checkpoint(ckpt)
    for f in dA._land_ml_state._fields:
        a = getattr(dA._land_ml_state, f)
        b = getattr(dB._land_ml_state, f)
        if a is None:
            assert b is None, f"land_ml.{f}: None saved but restored non-None"
            continue
        np.testing.assert_array_equal(
            np.asarray(a), np.asarray(b),
            err_msg=f"land_ml.{f}: checkpoint round-trip not bit-exact")


def test_params_refresh_with_a_non_canopy_scheme_is_refused(monkeypatch, tmp_path):
    """The per-step rebuild is two-leaf only; asking for it with another land
    scheme is refused at config validation, never skipped silently."""
    _patch_land_loaders(monkeypatch)
    with pytest.raises(ValueError, match="land_params_refresh"):
        _build_driver(str(tmp_path), FOUR_STEPS_DAYS,
                      land_surface_scheme="simple_seb")
    _build_driver(str(tmp_path), FOUR_STEPS_DAYS,
                  land_surface_scheme="simple_seb",
                  land_params_refresh=False)


def _run_with_updater(tmp_path, monkeypatch, name, transform):
    """Short run whose land step takes its params from a stand-in updater
    returning ``transform(setup params)``; records (lai_doy, year) per call.
    The fixture has no canopy surfdata, so it runs the bulk scheme with the
    refresh switched on AFTER validation (which refuses it for that scheme)."""
    import jax
    _patch_land_loaders(monkeypatch)
    d = _build_driver(str(tmp_path / name), FOUR_STEPS_DAYS, start_year=2001,
                      land_surface_scheme="simple_seb",
                      land_params_refresh=False)
    d.config = d.config._replace(land_params_refresh=True)
    base = d.physics.land_ml_params
    traced, seen = [], []

    def updater(theta_top, doy, year):
        traced.append(1)
        jax.debug.callback(
            lambda a, b: seen.append((float(a), float(b))), doy, year)
        return transform(base), None

    d.physics.land_ml_params_update = updater
    assert d.run() == "COMPLETED"
    return d, traced, seen


def test_land_step_rebuilds_params_every_call(monkeypatch, tmp_path):
    """The compiled land step takes its params from the per-step updater on
    EVERY land call (a changed updater output changes the land solution), with
    the calibration's clock (0-based days since Jan 1) and the cover year, and
    is compiled once per step variant, not once per call."""
    d0, traced, seen = _run_with_updater(tmp_path, monkeypatch, "same",
                                         lambda p: p)
    d1, _, _ = _run_with_updater(
        tmp_path, monkeypatch, "bright",
        lambda p: p._replace(albedo_veg=jnp.minimum(p.albedo_veg + 0.3, 0.9)))
    assert not np.allclose(np.asarray(d1._land_ml_state.T_soil),
                           np.asarray(d0._land_ml_state.T_soil))
    assert len(seen) >= 3, seen
    days = [a for a, _ in seen]
    assert days == sorted(days) and days[-1] > days[0]
    assert all(0.0 <= a <= FOUR_STEPS_DAYS for a in days), days
    for a, y in seen:
        assert abs(y - (2001.0 + a / 365.0)) < 1e-6, (a, y)
    assert len(traced) <= 2, len(traced)   # step + bootstrap variants only


_LS_KW = dict(turbulence="louis", beta_soil=True,
              land_surface_scheme="simple_seb", land_params_refresh=False)
ONE_STEP_DAYS = 301.0 / 86400.0


def _n_land_cells(d):
    return int(np.sum(np.asarray(d._f_land).reshape(-1) > 0.0))


def test_land_stress_first_step_is_the_seed(monkeypatch, tmp_path):
    """The land model steps AFTER the atmosphere, so the first host step's land
    drag can only be the neutral seed of the static roughness: it must reach
    the winds (differ from the bulk-stress run) and be counted as one seeded
    step for every land column, none reused."""
    _patch_land_loaders(monkeypatch)
    u = {}
    for name, on in (("off", False), ("on", True)):
        d = _build_driver(str(tmp_path / name), ONE_STEP_DAYS, **_LS_KW,
                          land_stress_from_land=on)
        assert d.run() == "COMPLETED"
        u[name] = np.asarray(d.state.u.data)
    assert np.max(np.abs(u["on"] - u["off"])) > 0.0
    assert d._land_stress_seed_total == _n_land_cells(d)
    assert d._land_stress_reused_total == 0


THREE_STEPS_DAYS = 901.0 / 86400.0


def _ls_checkpoint(tmp_path):
    """Two land-stress steps, checkpointed; returns (driver, checkpoint path)."""
    dA = _build_driver(str(tmp_path / "a"), TWO_STEPS_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    assert dA.run() == "COMPLETED"
    ckpt = sorted(glob.glob(os.path.join(str(tmp_path / "a"),
                                         "checkpoint_day_*.npz")))[-1]
    return dA, ckpt


def test_land_stress_restart_matches_an_unbroken_run(monkeypatch, tmp_path,
                                                     caplog):
    """The land stress rides the checkpoint: the first post-restart step hands
    the boundary layer exactly the drag an unbroken run hands it on that step,
    and no land column is re-seeded (the seed count also pins the restored
    valid mask: a column restored as not-yet-solved would count as seeded)."""
    import logging
    _patch_land_loaders(monkeypatch)
    _, ckpt = _ls_checkpoint(tmp_path)
    with np.load(ckpt) as z:
        assert "land_taumag" in z.files and z["land_taumag_valid"].any()
    dC = _build_driver(str(tmp_path / "c"), THREE_STEPS_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    assert dC.run() == "COMPLETED"
    # On the MPAS lane ``days`` counts the steps of THIS job, so one step here
    # is absolute step 2: the first post-restart step.
    dB = _build_driver(str(tmp_path / "b"), ONE_STEP_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    step, day = dB.load_checkpoint(ckpt)
    assert step == 2
    with caplog.at_level(logging.WARNING):
        assert dB.run(start_step=step, start_day=day) == "COMPLETED"
    assert not any("RE-SEEDING" in r.getMessage() for r in caplog.records)
    np.testing.assert_array_equal(np.asarray(dB._land_stress_last),
                                  np.asarray(dC._land_stress_last))
    assert np.asarray(dB._land_stress_last).max() > 0.0
    assert int(dB._land_stress_seed_total) == 0


def test_restart_after_a_held_solve_counts_the_reuse(monkeypatch, tmp_path):
    """A column whose last pre-checkpoint land solve was held reuses an older
    drag on the first resumed step; the restart must count that reuse exactly
    as the unbroken run does (the "fresh" mask rides the checkpoint)."""
    import legoesm.land.multilayer_land as ml
    _patch_land_loaders(monkeypatch)
    orig = ml.step_multilayer_land_with_diagnostics

    def held_after_first(state, *a, **k):
        new_state, resp, carbon, sfc = orig(state, *a, **k)
        held = jnp.zeros(resp.tau_x.shape, bool).at[0].set(
            jnp.sum(state.T_soil) != _T0[0])
        return new_state, resp, carbon, sfc._replace(held=held)

    def build(name, days):
        d = _build_driver(str(tmp_path / name), days, **_LS_KW,
                          land_stress_from_land=True)
        _T0[0] = jnp.sum(d._land_ml_state.T_soil)
        return d

    _T0 = [None]
    monkeypatch.setattr(ml, "step_multilayer_land_with_diagnostics",
                        held_after_first)
    dC = build("c", THREE_STEPS_DAYS)
    assert dC.run() == "COMPLETED"
    dA = build("a", TWO_STEPS_DAYS)
    assert dA.run() == "COMPLETED"
    ckpt = sorted(glob.glob(os.path.join(str(tmp_path / "a"),
                                         "checkpoint_day_*.npz")))[-1]
    dB = _build_driver(str(tmp_path / "b"), ONE_STEP_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    step, day = dB.load_checkpoint(ckpt)
    assert dB.run(start_step=step, start_day=day) == "COMPLETED"
    unbroken = dC._land_stress_reused_total - dA._land_stress_reused_total
    assert unbroken == 1
    assert dB._land_stress_reused_total == unbroken


@pytest.mark.usefixtures("allow_version_drift")
def test_old_checkpoint_without_land_stress_reseeds_loudly(monkeypatch,
                                                          tmp_path, caplog):
    """A checkpoint written before the land stress was persisted still loads:
    every land column is re-seeded for the first land step, with a warning."""
    import logging
    _patch_land_loaders(monkeypatch)
    _, ckpt = _ls_checkpoint(tmp_path)
    old = str(tmp_path / "old_checkpoint_day_0000.npz")
    partial = str(tmp_path / "partial_checkpoint_day_0000.npz")
    with np.load(ckpt) as z:
        np.savez(old, **{k: z[k] for k in z.files
                         if not k.startswith("land_taumag")})
        np.savez(partial, **{k: z[k] for k in z.files
                             if k != "land_taumag_fresh"})
    dP = _build_driver(str(tmp_path / "p"), ONE_STEP_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    dP.load_checkpoint(partial)
    assert dP._land_stress_ckpt_missing
    dB = _build_driver(str(tmp_path / "b"), FOUR_STEPS_DAYS, **_LS_KW,
                       land_stress_from_land=True)
    step, day = dB.load_checkpoint(old)
    with caplog.at_level(logging.WARNING):
        assert dB.run(start_step=step, start_day=day) == "COMPLETED"
    assert any("RE-SEEDING" in r.getMessage() for r in caplog.records)
    assert int(dB._land_stress_seed_total) == _n_land_cells(dB)
    assert int(dB._land_stress_reused_total) == 0


def test_land_stress_held_column_reuses_its_last_valid_drag(monkeypatch,
                                                            tmp_path):
    """A column the land step holds from its second call on keeps the drag of
    its first solve: reused on host steps 2 and 3, and the drag handed to the
    boundary layer at the end is still that first solve's value.  Partial land
    (southern hemisphere ocean), so the land columns are packed and the first
    land column is not cell 0."""
    import jax
    import legoesm.grids.topography as topo
    import legoesm.land.multilayer_land as ml
    _patch_land_loaders(monkeypatch)
    monkeypatch.setattr(
        topo, "load_land_fraction",
        lambda grid, path, *a, **k: jnp.where(
            jnp.asarray(grid.grid_lat) > 0.0, 0.5, 0.0))
    d = _build_driver(str(tmp_path / "h"), FOUR_STEPS_DAYS, **_LS_KW,
                      land_stress_from_land=True)
    land = np.flatnonzero(np.asarray(d._f_land).reshape(-1) > 0.0)
    assert 0 < land.size < np.asarray(d._f_land).size and land[0] > 0
    j = int(land[0])
    t0 = float(np.asarray(d._land_ml_state.T_soil)[j, 0])
    orig = ml.step_multilayer_land_with_diagnostics
    solved = []

    def held_after_first(state, *a, **k):
        new_state, resp, carbon, sfc = orig(state, *a, **k)
        jax.debug.callback(lambda x: solved.append(float(x)), sfc.tau_mag[0])
        # The first (packed) land column is held once its soil has moved
        # off the initial value, i.e. on every call after the first.
        held = jnp.zeros(resp.tau_x.shape, bool).at[0].set(
            state.T_soil[0, 0] != t0)
        return new_state, resp, carbon, sfc._replace(held=held)
    monkeypatch.setattr(ml, "step_multilayer_land_with_diagnostics",
                        held_after_first)
    assert d.run() == "COMPLETED"
    assert d._land_stress_seed_total == land.size
    assert d._land_stress_reused_total == 2
    assert len(solved) == 4 and solved[1] != solved[0]
    assert float(np.asarray(d._land_stress_last)[j]) == solved[0]


def _record_turbulence_forcing_keys(monkeypatch):
    """Every trace of the MPAS turbulence records the forcing keys it saw."""
    from legoesm.atmosphere.physics.turbulence import integration as _ti
    orig, seen, gaps = _ti._make_mpas_turbulence, [], []

    def factory(*a, **k):
        fn = orig(*a, **k)

        def wrapped(state, mesh, sigma, phys_state=None, forcing=None):
            seen.append(frozenset(forcing or ()))
            if forcing is not None and "T_sfc_ocean" in forcing:
                # Runtime value: max |T_sfc - T_sfc_ocean| on this call.
                jax.debug.callback(
                    lambda g: gaps.append(float(g)),
                    jnp.max(jnp.abs(jnp.asarray(forcing["T_sfc"])
                                    - jnp.asarray(forcing["T_sfc_ocean"]))))
            return fn(state, mesh, sigma, phys_state=phys_state,
                      forcing=forcing)

        wrapped.reset_state = fn.reset_state
        return wrapped

    monkeypatch.setattr(_ti, "_make_mpas_turbulence", factory)
    return seen, gaps


@pytest.mark.parametrize("ice_skin,lapse", [(False, False), (True, False),
                                             (False, True)])
def test_ocean_surface_key_reaches_turbulence_from_the_first_step(
        monkeypatch, tmp_path, ice_skin, lapse):
    """ocean_flux_on_ocean_surface: T_sfc_ocean is in the turbulence
    forcing on EVERY trace (step 0 included, and on the prognostic ice-skin
    re-anchor path), never without it, and the run differs from the flag-off
    run; flag off, the key never appears.  Its VALUE is the non-land surface:
    without orography equal to T_sfc on step 0 (no land skin yet) and
    different once the land skin is blended into T_sfc; over a mountain with
    the land lapse correction on, different already on step 0 (the lapse
    cools only the land share of T_sfc, never the ocean anchor).  "On" is
    the default AUTO (None, oracle audit row 56), which resolves on here."""
    _patch_land_loaders(monkeypatch)
    u = {}
    for flag in (False, None):
        on = flag is None
        seen, gaps = _record_turbulence_forcing_keys(monkeypatch)
        extra = {}
        if lapse:
            # A 1 km plateau on every cell (loader patched; the half-land
            # mask above still decides f_land).
            import legoesm.grids.topography as topo
            monkeypatch.setattr(
                topo, "load_real_topography",
                lambda grid, config=None, data_path=None: (
                    jnp.full(jnp.asarray(grid.grid_lat).shape,
                             1000.0 * constants.g),
                    jnp.full(jnp.asarray(grid.grid_lat).shape, 0.5)))
            extra = dict(topography="synthetic_elevation.nc",
                         land_lapse_K_per_km=6.5)
        d = _build_driver(str(tmp_path / str(on)), TWO_STEPS_DAYS, **_LS_KW,
                          ice_skin_prognostic=ice_skin,
                          ocean_flux_on_ocean_surface=flag, **extra)
        assert d.run() == "COMPLETED"
        assert seen, "the turbulence was never traced"
        has = ["T_sfc_ocean" in s for s in seen]
        assert all(has) if on else not any(has), (on, has)
        if on:
            assert len(gaps) >= 2, gaps
            assert (gaps[0] > 1e-3) if lapse else (gaps[0] == 0.0), gaps
            assert max(gaps[1:]) > 1e-3, (
                f"T_sfc_ocean tracks the land-blended T_sfc: {gaps}")
        u[on] = np.asarray(d.state.u.data), np.asarray(d.state.T.data)
    assert np.isfinite(u[True][1]).all()
    assert np.max(np.abs(u[True][1] - u[False][1])) > 0.0, (
        "the flag left the run bit-identical: T_sfc_ocean is not reaching "
        "the non-land surface fluxes")


def _find_key(obj, key):
    """Every value stored under ``key`` anywhere in a nested JSON object."""
    if isinstance(obj, dict):
        hits = [obj[key]] if key in obj else []
        return hits + [h for v in obj.values() for h in _find_key(v, key)]
    if isinstance(obj, list):
        return [h for v in obj for h in _find_key(v, key)]
    return []


@pytest.mark.parametrize("kw,want", [
    (dict(), True), (dict(land_stress_from_land=False), False)])
def test_ocean_surface_auto_resolves_and_is_recorded(monkeypatch, tmp_path,
                                                     kw, want):
    """Unset (AUTO) on an eligible run: on -- T_sfc_ocean reaches the
    turbulence on every trace -- and the run manifest + saved config record
    the boolean, never null; ineligible (bulk stress over land): off, and
    recorded false."""
    import json
    _patch_land_loaders(monkeypatch)
    seen, _ = _record_turbulence_forcing_keys(monkeypatch)
    out = tmp_path / "auto"
    d = _build_driver(str(out), TWO_STEPS_DAYS, **_LS_KW, **kw)
    assert d.config.ocean_flux_on_ocean_surface is want
    assert d.run() == "COMPLETED"
    assert seen and all(("T_sfc_ocean" in s) is want for s in seen)
    for name in ("run_manifest.json", "experiment_config.json"):
        rec = _find_key(json.loads((out / name).read_text()),
                        "ocean_flux_on_ocean_surface")
        assert rec and all(v is want for v in rec), (name, rec)


# --- review 2026-10-10 F28 / F31 -------------------------------------------

def test_mpas_land_forcing_uses_moist_lowest_level_density(monkeypatch,
                                                           tmp_path):
    """F28: the MPAS column loop forces the land with the canonical
    extractor's air -- the coordinate's lowest FULL-level pressure and the
    moist density there, ``p_lowest / (R_d T_v)`` -- not ``p_s / (R_d T)`` with
    ``p_lowest = 0.99 p_s`` (~1-2 % denser; a revert fails at 1e-12)."""
    import legoesm.land.multilayer_land as _mll
    _patch_land_loaders(monkeypatch)
    seen = []
    real = _mll.step_multilayer_land_with_diagnostics

    def _capture(state, forcing, *a, **k):
        jax.debug.callback(
            lambda *xs: seen.append([np.asarray(x) for x in xs]),
            forcing.rho_lowest, forcing.p_lowest, forcing.p_surface,
            forcing.T_lowest, forcing.q_lowest)
        return real(state, forcing, *a, **k)

    monkeypatch.setattr(_mll, "step_multilayer_land_with_diagnostics",
                        _capture)
    d = _build_driver(str(tmp_path), TWO_STEPS_DAYS, **_LS_KW)
    assert d.run() == "COMPLETED"
    assert seen, "the land step never ran"
    rho, p_low, p_s, T, q = seen[-1]
    want_p = np.asarray(d.sigma.pressure_at_full(jnp.asarray(p_s)))[..., -1]
    np.testing.assert_allclose(p_low, want_p, rtol=1e-12)
    T_v = T * (1.0 + (1.0 / constants.epsilon - 1.0) * q)
    np.testing.assert_allclose(rho, want_p / (constants.R_d * T_v),
                               rtol=1e-12)
    assert float(np.max(q)) > 0.0


def test_land_reads_the_air_the_radiation_left(monkeypatch, tmp_path):
    """surface_coupler_air: the land takes the lowest layer after the radiation of the
    physics step just made (CESM's cam_export), which the next step's sea fluxes take
    too, not the state after the drags and the dynamics."""
    import legoesm.land.multilayer_land as _mll
    _patch_land_loaders(monkeypatch)
    seen = []
    real = _mll.step_multilayer_land_with_diagnostics

    def _capture(state, forcing, *a, **k):
        jax.debug.callback(
            lambda *xs: seen.append([np.asarray(x) for x in xs]),
            forcing.u_lowest, forcing.v_lowest, forcing.T_lowest,
            forcing.q_lowest, forcing.p_surface)
        return real(state, forcing, *a, **k)

    monkeypatch.setattr(_mll, "step_multilayer_land_with_diagnostics", _capture)
    d = _build_driver(str(tmp_path), TWO_STEPS_DAYS, surface_coupler_air=True,
                      surface_bulk_scheme="large_yeager_cesm", sea_ice_tile_law="cice",
                      cld_macmic_num_steps=2, **_LS_KW)
    assert d.run() == "COMPLETED"
    held = np.asarray(d._mpas_phys_state.surface_air)
    for i, name in enumerate(("u", "v", "T", "q_v", "p_s")):
        assert np.isin(seen[-1][i], held[:, i]).all(), name
    assert not np.isin(seen[-1][2], np.asarray(d.state.T.data)[:, -1]).any()


def _land_leaves(d):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(d._land_ml_state)]


@pytest.mark.usefixtures("allow_version_drift")
@pytest.mark.parametrize("scheme", ["simple_seb", "two_leaf"])
def test_land_window_restart_matches_an_unbroken_run(monkeypatch, tmp_path,
                                                     caplog, scheme):
    """F31: the pending land-cadence window and the held land outputs ride
    the checkpoint, so 2 steps + checkpoint + 2 resumed steps leave the land
    BIT-identical to 4 unbroken steps.  Non-vacuous: the same checkpoint with
    the window keys stripped (what every checkpoint was before) resumes with
    the pending sample dropped and a bootstrap call, and the land differs."""
    import logging
    _patch_land_loaders(monkeypatch)
    # Land stepped every 3 atmosphere steps: a 2-step link ends with ONE pending
    # sample (step 0 is the bootstrap call), which a restart used to drop.
    win_kw = dict(_LS_KW, land_update_seconds=3 * DT, land_surface_scheme=scheme)
    if scheme == "two_leaf":        # hands the land the solve's own sunlight too
        win_kw["surfdata_path"] = require_surfdata()
    dA = _build_driver(str(tmp_path / "a"), TWO_STEPS_DAYS, **win_kw)
    assert dA.run() == "COMPLETED"
    ckpt = sorted(glob.glob(os.path.join(str(tmp_path / "a"),
                                         "checkpoint_day_*.npz")))[-1]
    with np.load(ckpt) as z:
        assert int(z["land_win_n"]) == 1, "one sample pending at the checkpoint"
        assert "land_win_sum_precip_total" in z.files
        assert "land_held_T_skin" in z.files
        assert ("land_win_sum_sw_net" in z.files) is (scheme == "two_leaf")
        stripped = {k: z[k] for k in z.files
                    if not k.startswith(("land_win_", "land_held_"))}
    old = str(tmp_path / "old_checkpoint_day_0000.npz")
    np.savez(old, **stripped)

    dC = _build_driver(str(tmp_path / "c"), FOUR_STEPS_DAYS, **win_kw)
    assert dC.run() == "COMPLETED"

    dB = _build_driver(str(tmp_path / "b"), TWO_STEPS_DAYS, **win_kw)
    step, day = dB.load_checkpoint(ckpt)
    assert step == 2
    with caplog.at_level(logging.INFO):
        assert dB.run(start_step=step, start_day=day) == "COMPLETED"
    assert any("land window: resumed" in r.getMessage()
               for r in caplog.records)
    for a, b in zip(_land_leaves(dB), _land_leaves(dC)):
        np.testing.assert_array_equal(a, b)

    dO = _build_driver(str(tmp_path / "o"), TWO_STEPS_DAYS, **win_kw)
    step, day = dO.load_checkpoint(old)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert dO.run(start_step=step, start_day=day) == "COMPLETED"
    assert any("carries no land cadence state" in r.getMessage()
               for r in caplog.records)
    diff = max(float(np.max(np.abs(a - b))) for a, b in
               zip(_land_leaves(dO), _land_leaves(dC))
               if a.dtype.kind == "f")
    assert diff > 0.0, "dropping the window changed nothing: test is vacuous"


def test_land_window_payload_roundtrip():
    """The checkpoint payload pair is an exact inverse through an npz, and a
    window the current cadence cannot close is refused."""
    import io
    from legoesm.core.coupling_fields import AtmToSurface
    from legoesm.driver.model_driver import (
        _LAND_HELD_NAMES, land_window_checkpoint_payload, land_window_from_checkpoint,
    )
    n_cells = 5
    rng = np.random.default_rng(3)
    a2s = AtmToSurface(*[jnp.asarray(rng.normal(size=n_cells))
                         for _ in AtmToSurface._fields])
    # all held outputs: a shorter tuple would zip-truncate the tail
    held = tuple(jnp.asarray(rng.normal(size=n_cells)) for _ in _LAND_HELD_NAMES)
    cz, w = jnp.asarray(rng.normal(size=n_cells)), jnp.ones(n_cells)
    pay = land_window_checkpoint_payload(a2s, 2, cz, w, held)
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in pay.items()})
    buf.seek(0)
    with np.load(buf) as z:
        back = {k: z[k] for k in z.files}
    assert "land_held_beta" in back and "land_held_albedo_nir_dif" in back
    a2s_b, n_b, cz_b, w_b, held_b = land_window_from_checkpoint(back, 3, n_cells)
    assert n_b == 2 and len(held_b) == len(held)
    for x, y in zip(a2s, a2s_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(cz_b), np.asarray(cz))
    for x, y in zip(held, held_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    with pytest.raises(ValueError, match="land interval changed"):
        land_window_from_checkpoint(back, 2, n_cells)
    with pytest.raises(ValueError, match="mesh mismatch"):
        land_window_from_checkpoint(back, 3, n_cells + 1)
    # a file from before the solve's own sunlight was handed over
    old = {k: v for k, v in back.items() if k != "land_win_sum_sw_net"}
    assert land_window_from_checkpoint(old, 3, n_cells)[0].sw_net is None
    got = land_window_from_checkpoint(old, 3, n_cells, land_sw_net=True)[0].sw_net
    np.testing.assert_array_equal(
        np.asarray(got), np.asarray(a2s.sw_down) * (1.0 - np.asarray(held[1])))
    # a file from before the land told which part of its water left ice: recovered
    # from the latent heat, sublimation and frost alike
    from legoesm.thermo import surface_latent_heat
    T, ice = jnp.asarray([250.0, 265.0, 273.0, 285.0, 300.0]), jnp.asarray([1.0, 0.4, 0.0, 0.0, 0.0])
    E = 1.0e-5 * jnp.asarray([1.0, -2.0, 3.0, 4.0, 5.0])
    old = {**back, "land_held_T_skin": T, "land_held_evap": E,
           "land_held_lhflx": surface_latent_heat(T, ice) * E}
    del old["land_held_evap_frozen"]
    np.testing.assert_allclose(
        land_window_from_checkpoint(old, 3, n_cells)[-1][_LAND_HELD_NAMES.index("evap_frozen")],
        ice * E, rtol=1e-9, atol=1e-18)
    partial = {k: v for k, v in back.items() if k != "land_held_T_skin"}
    with pytest.raises(ValueError, match="incomplete land cadence state"):
        land_window_from_checkpoint(partial, 3, n_cells)
    # R-ex partial held sets, with NO pending samples (so only the
    # held-set check can refuse): one flux of the quartet missing, and a
    # held output without the skin T it was solved with.
    empty = {k: v for k, v in back.items() if not k.startswith("land_win_")}
    empty["land_win_n"] = np.asarray(0, dtype=np.int64)
    land_window_from_checkpoint(empty, 3, n_cells)
    for drop in ("land_held_evap", "land_held_T_skin", "land_held_emis",
                 "land_held_albedo_vis_dif"):
        bad = {k: v for k, v in empty.items() if k != drop}
        with pytest.raises(ValueError, match="partial held land-output set"):
            land_window_from_checkpoint(bad, 3, n_cells)


def test_the_mpas_run_freezes_once_after_its_first_hourly_step(
        monkeypatch, tmp_path):
    """By the first hourly output step every compiled path exists and lives
    for the run.  Freezing it (after a collection, so no dead cycle is
    frozen) keeps the full collections from scanning it and pausing one rank
    for most of a second while every other rank waits.  Once per process."""
    import gc
    import legoesm.driver.model_driver as md
    monkeypatch.setattr(md, "_GC_FROZEN", [False], raising=False)
    monkeypatch.setenv("LEGOESM_DIGEST_EVERY_STEPS", "1")
    _patch_land_loaders(monkeypatch)
    ev = []
    monkeypatch.setattr(gc, "collect", lambda *a: ev.append("collect"))
    monkeypatch.setattr(gc, "freeze", lambda: ev.append("freeze"))
    real = md.ModelDriver._write_step_digest
    monkeypatch.setattr(md.ModelDriver, "_write_step_digest",
                        lambda self, step, *a, **k: (ev.append(step),
                                                     real(self, step, *a, **k)))
    hour = int(round(3600.0 / DT))
    days = (hour + 2) * DT / 86400.0 + 1e-6
    d = _build_driver(str(tmp_path / "a"), days, use_multilayer=False)
    assert d.run() == "COMPLETED"
    i = ev.index("freeze")
    assert ev[i - 1] == "collect", ev
    steps = [e for e in ev if isinstance(e, int)]       # other gc.collect calls ignored
    assert [e for e in ev[:i] if isinstance(e, int)] == list(range(1, hour)), ev
    assert steps[len(range(1, hour))] == hour, ev        # frozen inside the hour's step
    assert ev.count("freeze") == 1, ev
    ev.clear()
    d2 = _build_driver(str(tmp_path / "b"), days, use_multilayer=False)
    assert d2.run() == "COMPLETED"
    assert "freeze" not in ev, ev                       # once per process
    assert [e for e in ev if isinstance(e, int)][-1] == hour + 2, ev


def test_radiation_upward_lw_is_the_lw_the_land_lost(monkeypatch, tmp_path):
    """Tier-5 U11-1: the upward LW the radiation emits from a cell is the area
    sum of what its tiles balanced their energy with,

        eps_r*sigma*T_r^4 + (1-eps_r)*La
            == (1-f)*[E*sigma*T_sea^4 + (1-E)*La] + f*LW_out_land,

    evaluated at the land's own downwelling La (the reflected term then
    cancels identically when the boundary is right).  (T_r, eps_r) are what
    the radiation backend is handed; LW_out_land, Tc and La come from the
    land call whose outputs that radiation step reads (land is called after
    radiation within a step, so radiation call i reads land call i-1).
    Before the fix the radiation emitted from the canopy-AIR temperature at
    the scalar E: this test fails by O(1) W/m2 there.  Runs the production
    two-leaf canopy, whose LW_out is the LW its solve balanced (SimpleSEB's
    exported lw_up is a post-step diagnostic of a linearized solve: vote
    SEB-a, a follow-up)."""
    import legoesm.land.multilayer_land as _mll
    import legoesm.atmosphere.physics.radiation.integration as _rint
    _patch_land_loaders(monkeypatch)
    land_calls, rad_calls = [], []
    real_land = _mll.step_multilayer_land_with_diagnostics

    def _land(state, forcing, *a, **k):
        out = real_land(state, forcing, *a, **k)
        resp = out[1]
        jax.debug.callback(
            lambda *xs: land_calls.append([np.asarray(x) for x in xs]),
            forcing.lw_down, resp.T_sfc, resp.lw_up)
        return out

    real_bc = _rint.resolve_prescribed_radiative_bc
    E_cfg = []

    def _bc(forcing, cfg, ncol, T_col, alb, emis):
        E_cfg.append(float(cfg.rrtmgp.sfc_emissivity))
        T_out, alb_out, emis_out = real_bc(forcing, cfg, ncol, T_col, alb,
                                           emis)
        e = (jnp.full((ncol,), cfg.rrtmgp.sfc_emissivity) if emis_out is None
             else jnp.broadcast_to(jnp.asarray(emis_out), (ncol,)))
        jax.debug.callback(
            lambda *xs: rad_calls.append([np.asarray(x) for x in xs]),
            jnp.asarray(forcing["T_sfc"]).reshape(-1), T_out, e)
        return T_out, alb_out, emis_out

    monkeypatch.setattr(_mll, "step_multilayer_land_with_diagnostics", _land)
    monkeypatch.setattr(_rint, "resolve_prescribed_radiative_bc", _bc)
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS, radiation="rrtmgp",
                      **{k: v for k, v in _LS_KW.items()
                         if k != "land_surface_scheme"})
    assert d.run() == "COMPLETED"
    assert len(land_calls) >= 2 and len(rad_calls) >= 2, (
        len(land_calls), len(rad_calls))
    f = np.asarray(d._f_land).reshape(-1)
    E = E_cfg[0]          # the scalar the radiation gives a column by default
    sb = constants.sigma_sb
    checked = 0
    for i in range(1, min(len(rad_calls), len(land_calls) + 1)):
        T_turb, T_r, eps_r = rad_calls[i]
        La, Tc, lw_out = land_calls[i - 1]
        land = f > 0.0
        assert La.shape == f.shape, "land response must be full-grid here"
        # The turbulent anchor is (1-f)*T_sea + f*Tc: recover the sea part.
        assert np.all(f < 1.0)       # half-land mesh: every cell is mixed
        T_sea = (T_turb - f * Tc) / (1.0 - f)
        seen = eps_r * sb * T_r ** 4 + (1.0 - eps_r) * La
        want = ((1.0 - f) * (E * sb * T_sea ** 4 + (1.0 - E) * La)
                + f * lw_out)
        np.testing.assert_allclose(seen[land], want[land], rtol=0.0,
                                   atol=1e-9)
        checked += int(land.sum())
    assert checked > 0


@pytest.mark.parametrize("land_prec, want", [("policy", jnp.float32),
                                             ("fp64", jnp.float64)])
def test_land_compute_precision_runs_land_in_fp64(monkeypatch, tmp_path,
                                                  land_prec, want):
    """In an fp32 run, land_compute_precision='fp64' hands the land step
    float64 forcing (the atmosphere's lowest-level T is fp32 storage) and the
    carried land state comes back at its own dtype."""
    import legoesm.land.multilayer_land as ML
    _patch_land_loaders(monkeypatch)
    seen = []
    real = ML.step_multilayer_land_with_diagnostics

    def spy(state, forcing, *a, **k):
        seen.append((forcing.T_lowest.dtype, state.T_soil.dtype))
        return real(state, forcing, *a, **k)

    monkeypatch.setattr(ML, "step_multilayer_land_with_diagnostics", spy)
    # default land scheme = the production two-leaf canopy
    d = _build_driver(str(tmp_path), TWO_STEPS_DAYS, precision="fp32",
                      land_compute_precision=land_prec)
    T_soil_dtype = d._land_ml_state.T_soil.dtype
    assert d.run() == "COMPLETED"
    assert seen, "land step never traced"
    assert all(f == want and s == want for f, s in seen), seen
    assert d.state.T.data.dtype == jnp.float32
    assert d._land_ml_state.T_soil.dtype == T_soil_dtype == jnp.float32
    for path, leaf in jax.tree_util.tree_leaves_with_path(d._land_ml_state):
        if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
            assert leaf.dtype == jnp.float32, (
                f"land_ml{jax.tree_util.keystr(path)}: {leaf.dtype} != float32"
            )
    assert np.all(np.isfinite(np.asarray(d._land_ml_state.T_soil)))


def test_land_compute_precision_fp64_refused_without_multilayer_land():
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=MPAS_RES,
                        nlev=MPAS_NLEV, vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=DT),
        dataset="analytical", land_compute_precision="fp64")
    with pytest.raises(ValueError, match="land_compute_precision"):
        cfg.validate_strict()


@pytest.mark.parametrize("micro_prec, want", [("policy", jnp.float32),
                                              ("fp64", jnp.float64)])
def test_microphysics_compute_precision_runs_microphysics_in_fp64(
        monkeypatch, tmp_path, micro_prec, want):
    """In an fp32 MPAS run, microphysics_compute_precision='fp64' hands the
    microphysics kernel float64 inputs; the atmosphere stays float32."""
    import legoesm.atmosphere.physics.microphysics.integration as MI
    seen = []
    real = MI.kessler_microphysics

    def spy(*a, **k):
        seen.append((a[0] if a else k["T"]).dtype)
        return real(*a, **k)

    monkeypatch.setattr(MI, "kessler_microphysics", spy)
    _patch_land_loaders(monkeypatch)
    d = _build_driver(str(tmp_path), TWO_STEPS_DAYS, use_multilayer=False,
                      precision="fp32", microphysics="kessler",
                      microphysics_compute_precision=micro_prec)
    assert d.run() == "COMPLETED"
    assert seen, "microphysics never traced"
    assert all(t == want for t in seen), seen
    assert np.all(np.isfinite(np.asarray(d.state.T.data)))


def test_microphysics_compute_precision_fp64_refused_without_microphysics():
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=MPAS_RES,
                        nlev=MPAS_NLEV, vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=DT),
        dataset="analytical", microphysics_compute_precision="fp64")
    with pytest.raises(ValueError, match="microphysics_compute_precision"):
        cfg.validate_strict()


def test_compute_precision_fp64_refused_on_backend_without_fp64(monkeypatch,
                                                                tmp_path):
    """A backend that cannot run float64 must refuse, not silently run the
    'fp64' module in float32."""
    import legoesm.core.precision as P
    _patch_land_loaders(monkeypatch)
    monkeypatch.setattr(P, "_clamp_to_backend", lambda dt: jnp.float32)
    with pytest.raises(RuntimeError, match="microphysics compute precision"):
        _build_driver(str(tmp_path), TWO_STEPS_DAYS, use_multilayer=False,
                      precision="fp32", microphysics="kessler",
                      microphysics_compute_precision="fp64")


def test_setup_snaps_roundoff_land_fraction_to_one(monkeypatch, tmp_path, float64):
    """A column carrying a 1e-14 (or 1e-16) water fraction from area-binning
    roundoff leaves setup with an exactly-zero water fraction; real fractions
    and tiny land fractions are kept."""
    import legoesm.grids.topography as topo
    _patch_land_loaders(monkeypatch)
    pattern = jnp.array([1.0 - 1e-14, 1.0 - 2.0 ** -53, 0.5, 1e-16, 1.0])
    monkeypatch.setattr(
        topo, "load_land_fraction",
        lambda grid, path, *a, **k: jnp.resize(
            pattern, jnp.asarray(grid.grid_lat).shape))
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS)
    f = np.asarray(d._f_land)
    want = np.resize(np.array([1.0, 1.0, 0.5, 1e-16, 1.0]), f.shape)
    np.testing.assert_array_equal(f, want)
    assert np.all(1.0 - f[f > 0.9] == 0.0)


_MPAS_LAND_FP32_CACHE_CHECK = r'''
import json, sys
import jax, jax.numpy as jnp, numpy as np
from legoesm.driver.config import (
    ExperimentConfig, GridConfig, DycoreConfig, OutputConfig,
)
from legoesm.driver.model_driver import ModelDriver
import legoesm.land.clm_surface_map as clm
import legoesm.grids.topography as topo

def _fake_surface_map(path, lat_deg, lon_deg, *, vg_air_entry_m):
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

clm.download_clm_surfdata = lambda *a, **k: "synthetic"
clm.load_clm_surface = _fake_surface_map
topo.load_land_fraction = (
    lambda grid, path, *a, **k: jnp.full(jnp.asarray(grid.grid_lat).shape, 0.5)
)

out_dir, mode = sys.argv[1], sys.argv[2]
beta_soil = mode != "policy_nobeta"
sea_ice_split = True if beta_soil else None
land_prec = "fp64" if mode == "land64_beta_split" else "policy"
micro_prec = "fp64" if mode == "micro64_autox64" else "policy"

cfg = ExperimentConfig(
    grid=GridConfig(grid_type="mpas", resolution=2, nlev=5,
                    vertical_coord="hybrid"),
    dycore=DycoreConfig(discretization="mpas", dt=300.0),
    output=OutputConfig(output_dir=out_dir, diag_days=0, checkpoint_days=0),
    days=(3 * 300.0 + 1.0) / 86400.0,
    dataset="analytical",
    radiation="gray",
    convection="none",
    turbulence="clubb",
    microphysics="kessler",
    precision="fp32",
    land_mask_path="synthetic.nc",
    use_multilayer_land=True,
    multilayer_n_layers=4,
    multilayer_soil_depth=2.0,
    land_surface_scheme="simple_seb",
    land_params_refresh=False,
    land_compute_precision=land_prec,
    microphysics_compute_precision=micro_prec,
    land_beta_soil=beta_soil,
    sea_ice_flux_split=sea_ice_split,
)
d = ModelDriver(cfg, output_dir=out_dir)
d.setup()
if mode == "staged_f64_ckpt":
    aux = {}
    for f, v in d._land_ml_state._asdict().items():
        if v is not None:
            aux[f"land_ml_{f}"] = np.asarray(v, dtype=np.float64)
    d._carry_aux = aux
    d._restore_land_ml_from_carry_aux()
    ncell = int(d.state.T.data.shape[0])
    d._carry_aux = {
        "land_win_n": np.asarray(0, dtype=np.int64),
        "land_held_T_skin": np.full(ncell, 290.0, dtype=np.float64),
        "land_held_albedo": np.full(ncell, 0.2, dtype=np.float64),
        "land_held_qsfc_last": np.full(ncell, 0.005, dtype=np.float64),
        "land_held_qsfc": np.full(ncell, 0.005, dtype=np.float64),
        "land_held_shflx": np.zeros(ncell, dtype=np.float64),
        "land_held_lhflx": np.zeros(ncell, dtype=np.float64),
        "land_held_evap": np.zeros(ncell, dtype=np.float64),
        "land_held_beta": np.full(ncell, 0.5, dtype=np.float64),
    }

def _f64_leaves(tree):
    return sorted(
        jax.tree_util.keystr(p)
        for p, v in jax.tree_util.tree_leaves_with_path(tree)
        if hasattr(v, "dtype") and str(v.dtype) == "float64"
    )

init_land_f64 = _f64_leaves(d._land_ml_state)
status = d.run()
end_land_f64 = _f64_leaves(d._land_ml_state)
ps = d.model._phys_state
print("RESULT " + json.dumps({
    "status": status,
    "x64": bool(jax.config.jax_enable_x64),
    "T_dtype": str(d.state.T.data.dtype),
    "u_dtype": str(d.state.u.data.dtype),
    "ps_dtype": str(d.state.p_s.data.dtype),
    "rad_h_dtype": str(ps.rad_heating.dtype),
    "pblh_dtype": str(ps.pblh.dtype),
    "ice_skin_dtype": str(d._ice_T_skin.dtype),
    "init_land_f64": init_land_f64,
    "end_land_f64": end_land_f64,
}))
'''


@pytest.mark.parametrize("mode, env_x64", [
    ("policy_nobeta", "1"),
    ("policy_beta_split", "1"),
    ("land64_beta_split", "1"),
    ("micro64_autox64", "0"),
    ("staged_f64_ckpt", "1"),
])
def test_mpas_multilayer_land_fp32_storage_dtype_no_recompile(
    tmp_path, mode, env_x64
):
    """Under x64-enabled fp32 MPAS runs (including microphysics_compute_precision='fp64'
    enabling x64 automatically and staged float64 land checkpoint restores via
    _carry_aux), multilayer land state, beta_soil, and step outputs must stay
    in float32 storage dtype so the atmosphere does not promote to float64 and
    the jitted step/land/surface functions each trace once."""
    import json
    import re
    import subprocess
    import sys

    out = tmp_path / mode
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "PMI", "PMIX", "OMPI_"))}
    env.update(
        JAX_ENABLE_X64=env_x64,
        JAX_PLATFORMS="cpu",
        JAX_EXPLAIN_CACHE_MISSES="1",
    )
    r = subprocess.run(
        [sys.executable, "-c", _MPAS_LAND_FP32_CACHE_CHECK, str(out), mode],
        env=env, capture_output=True, text=True, timeout=600,
    )
    combined = r.stdout + "\n" + r.stderr
    assert r.returncode == 0, combined[-3000:]
    res = json.loads(r.stdout.split("RESULT ", 1)[1].splitlines()[0])

    def _miss_count(fn_name: str) -> int:
        pat = (rf"(?:never seen function:\s+{re.escape(fn_name)}\b"
               rf"|for {re.escape(fn_name)} defined at)")
        return len(re.findall(pat, combined))

    assert res["status"] == "COMPLETED"
    assert res["x64"] is True
    assert res["T_dtype"] == "float32"
    assert res["u_dtype"] == "float32"
    assert res["ps_dtype"] == "float32"
    assert res["rad_h_dtype"] == "float32"
    assert res["pblh_dtype"] == "float32"
    assert res["ice_skin_dtype"] == "float32"
    assert res["init_land_f64"] == []
    assert res["end_land_f64"] == []
    assert _miss_count("_step_jit") == 1, combined[-3000:]
    assert _miss_count("_land_step") == 1, combined[-3000:]
    assert _miss_count("mpas_surface_anchors") == 1, combined[-3000:]
    assert _miss_count("advance_ice_skin") == 1, combined[-3000:]


def test_the_land_absorbs_the_sunlight_each_solve_delivered(monkeypatch, tmp_path):
    """Sunlight is booked once: at every land call the land absorbs what the held
    radiation solve let it absorb, at the albedo THAT solve was given.  Radiation
    runs every second step and the land's export is replaced by 0.4, so its own
    albedo is never the solve's; absorbing with it fails.  All-land cells take
    the solver's net, half-land cells the land's share of it."""
    import legoesm.grids.topography as topo
    import legoesm.land.multilayer_land as _mll
    _patch_land_loaders(monkeypatch)
    monkeypatch.setattr(topo, "load_land_fraction", lambda grid, path, *a, **k: (
        1.0 - 0.5 * (jnp.arange(jnp.asarray(grid.grid_lat).size) % 2)).reshape(
            jnp.asarray(grid.grid_lat).shape))
    calls = []
    real = _mll.step_multilayer_land_with_diagnostics

    def _land(state, forcing, *a, **k):
        new, resp, carbon, sfc = real(state, forcing, *a, **k)
        jax.debug.callback(
            lambda *xs: calls.append([np.asarray(x) for x in xs]),
            forcing.sw_down, forcing.sw_net, sfc.sw_net, resp.albedo, ordered=True)
        return new, resp._replace(albedo=jnp.full_like(resp.albedo, 0.4)), carbon, sfc

    monkeypatch.setattr(_mll, "step_multilayer_land_with_diagnostics", _land)
    d = _build_driver(str(tmp_path), FOUR_STEPS_DAYS, rad_update_steps=2,
                      **{k: v for k, v in _LS_KW.items() if k != "land_surface_scheme"})
    assert d.run() == "COMPLETED"
    assert len(calls) == 4
    first = np.broadcast_to(np.asarray(d.physics.albedo_land).reshape(-1), calls[0][0].shape)
    whole = np.arange(first.size) % 2 == 0
    for i, (down, delivered, absorbed, own) in enumerate(calls):
        solve = first if i < 2 else np.full_like(first, 0.4)
        lit = down > 1.0
        assert lit[whole].any() and lit[~whole].any()
        assert np.abs(own - solve)[lit].max() > 0.02      # else it proves nothing
        np.testing.assert_allclose(delivered, down * (1.0 - solve), rtol=2e-6, atol=1e-9)
        np.testing.assert_allclose(absorbed, delivered, rtol=1e-9, atol=1e-9)
    net = np.asarray(d.model._sfc_diag[0].data).reshape(-1)
    np.testing.assert_array_equal(calls[-1][1][whole], net[whole])
