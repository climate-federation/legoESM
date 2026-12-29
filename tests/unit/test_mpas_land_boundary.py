"""MPAS land surface boundary knobs (speckle fix, 2026-07-23).

Covers the full chain:
  - ``land_lapse_adjusted_surface_temperature`` (forcing.surface_utils):
    lapse math, ocean identity, below-sea-level clip.
  - ``beta_limited_surface_humidity`` (core.bulk_flux): swamp
    identity at beta=1, closed surface at beta=0 over full land, ocean
    fraction untouched.
  - Factory guards: ``make_turbulence_physics`` / ``make_physics`` REFUSE
    the knobs for non-MPAS model types (no silently-inert configuration).
  - ``_make_mpas_turbulence`` end-to-end on a small SCVT mesh: beta < 1
    reduces the land-cell surface moistening, leaves ocean cells
    bit-identical.
  - ``ExperimentConfig.validate_strict``: pipeline land-tile flags are
    refused on the MPAS lane (they never execute there); the MPAS knobs are
    refused on non-MPAS lanes; bounds are enforced.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.test_util import check_grads

from legoesm import constants
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.forcing.surface_utils import (
    land_lapse_adjusted_surface_temperature,
)
from legoesm.core.bulk_flux import beta_limited_surface_humidity
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.turbulence.integration import (
    _make_mpas_turbulence,
    make_turbulence_physics,
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_lapse_ocean_fraction_unchanged():
    T = jnp.array([300.0, 290.0])
    f_land = jnp.array([0.0, 0.0])
    z = jnp.array([0.0, 3000.0])
    out = land_lapse_adjusted_surface_temperature(T, f_land, z, 6.5e-3)
    np.testing.assert_allclose(np.asarray(out), np.asarray(T))


def test_lapse_land_cooling_matches_rate():
    # full land at 1 km with 6.5 K/km -> exactly -6.5 K
    out = land_lapse_adjusted_surface_temperature(
        jnp.array([300.0]), jnp.array([1.0]), jnp.array([1000.0]), 6.5e-3)
    np.testing.assert_allclose(np.asarray(out), [300.0 - 6.5], rtol=1e-12)
    # fractional land scales linearly
    out_half = land_lapse_adjusted_surface_temperature(
        jnp.array([300.0]), jnp.array([0.5]), jnp.array([1000.0]), 6.5e-3)
    np.testing.assert_allclose(np.asarray(out_half), [300.0 - 3.25], rtol=1e-12)


def test_lapse_below_sea_level_clipped_not_warmed():
    out = land_lapse_adjusted_surface_temperature(
        jnp.array([300.0]), jnp.array([1.0]), jnp.array([-400.0]), 6.5e-3)
    np.testing.assert_allclose(np.asarray(out), [300.0])


def test_lapse_zero_rate_identity():
    T = jnp.array([288.0, 301.5])
    out = land_lapse_adjusted_surface_temperature(
        T, jnp.array([1.0, 0.3]), jnp.array([500.0, 1500.0]), 0.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(T))


def test_beta_one_is_saturated_identity():
    q_sat = jnp.array([0.025, 0.020])
    q_air = jnp.array([0.010, 0.015])
    f_land = jnp.array([1.0, 0.4])
    out = beta_limited_surface_humidity(q_sat, q_air, f_land, 1.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(q_sat))


def test_beta_zero_full_land_closes_surface():
    q_sat = jnp.array([0.025])
    q_air = jnp.array([0.010])
    out = beta_limited_surface_humidity(q_sat, q_air, jnp.array([1.0]), 0.0)
    np.testing.assert_allclose(np.asarray(out), np.asarray(q_air))


def test_beta_ocean_fraction_stays_saturated():
    q_sat = jnp.array([0.025])
    q_air = jnp.array([0.010])
    out = beta_limited_surface_humidity(q_sat, q_air, jnp.array([0.0]), 0.3)
    np.testing.assert_allclose(np.asarray(out), np.asarray(q_sat))


def test_beta_half_land_half_beta_interpolates():
    # q_sfc = q_air + (1 - f*(1-beta)) * (q_sat - q_air)
    q_sat, q_air, f, beta = 0.030, 0.010, 0.5, 0.6
    out = beta_limited_surface_humidity(
        jnp.array([q_sat]), jnp.array([q_air]), jnp.array([f]), beta)
    expected = q_air + (1.0 - f * (1.0 - beta)) * (q_sat - q_air)
    np.testing.assert_allclose(np.asarray(out), [expected], rtol=1e-12)


# ---------------------------------------------------------------------------
# Factory guards: refuse silently-inert configurations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["hydrostatic", "nonhydrostatic",
                                        "spectral_pe"])
def test_make_turbulence_physics_refuses_knobs_off_mpas(model_type):
    with pytest.raises(ValueError, match="MPAS"):
        make_turbulence_physics(
            TurbulenceConfig(scheme="louis"), model_type, 300.0,
            f_land=jnp.zeros(4))
    with pytest.raises(ValueError, match="MPAS"):
        make_turbulence_physics(
            TurbulenceConfig(scheme="louis"), model_type, 300.0,
            land_beta=0.5)


def test_make_physics_refuses_knobs_off_mpas():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    cfg = PhysicsConfig()
    with pytest.raises(ValueError, match="MPAS-only"):
        make_physics(cfg, model_type="hydrostatic", dt=300.0,
                     land_beta=0.5)


# ---------------------------------------------------------------------------
# End-to-end on a small SCVT mesh: beta throttles land moistening only
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mpas_mesh():
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(subdivision_level=1, lloyd_iterations=2)


@pytest.fixture(scope="module")
def sigma_coord():
    from legoesm.grids.vertical import create_sigma_coordinate
    return create_sigma_coordinate(8, sigma_top=0.05)


@pytest.fixture(scope="module")
def mpas_state(mpas_mesh, sigma_coord):
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_mpas,
    )
    state = held_suarez_init_mpas(
        mpas_mesh, sigma_coord, T_init=290.0, perturbation_amplitude=0.0)
    ncell = state.T.data.shape[0]
    nlev = state.T.data.shape[1]
    # Moist but subsaturated boundary layer so a warm anchor evaporates.
    q_v = jnp.full((ncell, nlev), 0.008, dtype=state.T.data.dtype)
    return state._replace(tracers={"q_v": q_v})


def test_mpas_turbulence_beta_throttles_land_only(mpas_mesh, sigma_coord,
                                                  mpas_state):
    ncell = mpas_state.T.data.shape[0]
    # Land on one hemisphere of cells, ocean on the other.
    f_land = jnp.asarray(
        (np.arange(ncell) < ncell // 2).astype(np.float64))
    T_sfc = jnp.full((ncell,), 302.0)
    forcing = {"T_sfc": T_sfc}
    tc = TurbulenceConfig(scheme="louis")

    fn_swamp = _make_mpas_turbulence(tc, 300.0)
    fn_beta = _make_mpas_turbulence(tc, 300.0, f_land=f_land, land_beta=0.4)

    tend_swamp = fn_swamp(mpas_state, mpas_mesh, sigma_coord, forcing=forcing)
    tend_beta = fn_beta(mpas_state, mpas_mesh, sigma_coord, forcing=forcing)
    if isinstance(tend_swamp, tuple):
        tend_swamp = tend_swamp[0]
    if isinstance(tend_beta, tuple):
        tend_beta = tend_beta[0]

    dq_swamp = np.asarray(tend_swamp.tracer_tendencies["q_v"])[..., -1]
    dq_beta = np.asarray(tend_beta.tracer_tendencies["q_v"])[..., -1]
    land = np.asarray(f_land) > 0.5
    ocean = ~land

    # Ocean cells: bit-identical (the knob must not touch them).
    np.testing.assert_array_equal(dq_beta[ocean], dq_swamp[ocean])
    # Land cells: swamp moistens the surface layer; beta=0.4 moistens LESS
    # (strictly, since the anchor is 12 K warmer than the air => q_sat >
    # q_air everywhere).
    assert (dq_swamp[land] > 0.0).all(), "warm swamp must moisten land BL"
    assert (dq_beta[land] < dq_swamp[land]).all()
    # And the throttled flux is still non-negative (beta in (0,1) cannot
    # reverse the gradient sign).
    assert (dq_beta[land] >= 0.0).all()


def _land_forcing(ncell, shflx=None, lhflx=None):
    f = {"T_sfc": jnp.full((ncell,), 300.0)}
    if shflx is not None:
        f["shflx_land"] = jnp.full((ncell,), shflx)
        f["lhflx_land"] = jnp.full((ncell,), lhflx)
        # The land's own water flux must accompany its latent heat (pair rule).
        f["evap_land"] = jnp.full((ncell,), lhflx / constants.L_v)
    return f


# Which schemes may be handed the land model's own turbulent fluxes is decided
# by one property: does the kernel declare a ``surface_flux`` argument?  It is
# NOT the same question as whether the scheme carries prognostic turbulent
# energy — clubb and clubb_lite do both.
_LAND_FLUX_REFUSED = ["smagorinsky", "holtslag_boville", "ysu", "tke",
                      "mynn25", "edmf"]
_LAND_FLUX_ACCEPTED = ["louis", "clubb", "clubb_lite", "ifs_vdf",
                       "icon_turb", "icon_vdiff"]


def _land_flux_inputs(scheme, state, mesh, coord):
    """Seed ICON carry; clear sky, no radiation or subgrid relief for IFS VDF."""
    if scheme in ("icon_turb", "icon_vdiff"):
        from legoesm.atmosphere.physics.combined import PhysicsConfig
        from legoesm.atmosphere.physics.physics_state import init_physics_state
        from legoesm.atmosphere.physics.turbulence.integration import (
            icon_hydrostatic_initial_inputs,
        )
        state = state._replace(tracers=dict(
            state.tracers, q_c=jnp.zeros_like(state.T.data)))
        ncell, nlev = state.T.data.shape
        config = PhysicsConfig(turbulence=TurbulenceConfig(scheme=scheme))
        initial = None
        if scheme == "icon_turb":
            mesh = mesh._replace(subgrid_topo_stddev=jnp.zeros((ncell,)))
            forcing = _land_flux_forcing(scheme, _land_forcing(ncell))
            initial = icon_hydrostatic_initial_inputs(
                config.turbulence, state, mesh, coord, 300.0,
                T_sfc=forcing["T_sfc"], land_frac=jnp.ones((ncell,)),
                forcing=forcing)
        return state, mesh, init_physics_state(
            ncell, nlev, config, dtype=state.T.data.dtype,
            icon_turb_initial=initial)
    if scheme != "ifs_vdf":
        return state, mesh, None
    from types import SimpleNamespace
    zeros = jnp.zeros_like(state.T.data)
    state = state._replace(tracers=dict(state.tracers, q_c=zeros, q_i=zeros))
    from legoesm.grids.topography import SSOFields
    from legoesm.grids.voronoi import SSO_PAD_FILL
    flat = SSOFields(*(jnp.full_like(zeros[:, 0], x) for x in SSO_PAD_FILL))
    mesh = mesh._replace(subgrid_topo_filt_stddev=zeros[:, 0], sso=flat)
    return state, mesh, SimpleNamespace(rad_heating=zeros)


def _land_flux_forcing(scheme, forcing):
    """Declare the ice-free surface geography required by ICON turbulence."""
    if scheme == "icon_turb":
        forcing = dict(forcing, sea_ice_frac=jnp.zeros_like(forcing["T_sfc"]))
        if "shflx_land" in forcing:
            T_ocean = forcing.get("T_sfc_ocean", forcing["T_sfc"])
            forcing.update(T_sfc_ocean=T_ocean, T_sfc_water=T_ocean,
                           T_sfc_ice=T_ocean)
    return forcing


def test_the_admissible_set_matches_the_hand_written_split():
    """Ties the signature scan to the two lists the tests below are built from.

    Written out by hand on purpose: if a kernel gains or loses the argument,
    this fails and forces the parametrised cases to move with it, instead of
    both sides drifting together and proving nothing.
    """
    from legoesm.atmosphere.physics.turbulence.integration import (
        schemes_accepting_surface_flux,
    )
    # icon_tmx takes the flux too, but only on the ICON-grid lane (test_icon_nh_driver_lane.py)
    assert set(schemes_accepting_surface_flux()) == {*_LAND_FLUX_ACCEPTED, "icon_tmx"}
    assert not set(schemes_accepting_surface_flux()) & set(_LAND_FLUX_REFUSED)


@pytest.mark.parametrize("scheme", _LAND_FLUX_REFUSED)
def test_land_fluxes_are_refused_by_a_scheme_that_cannot_consume_them(
        mpas_mesh, sigma_coord, mpas_state, scheme):
    """Handing the land model's fluxes to a scheme that computes its own.

    These kernels take no ``surface_flux`` argument.  Passing the fluxes
    anyway used to raise TypeError from inside a traced column; silently
    dropping them would be worse still, because the run would advertise land
    coupling while the atmosphere applied a surface flux the land model never
    solved.
    """
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme=scheme), 300.0, f_land=jnp.ones((ncell,)))
    with pytest.raises(ValueError, match="cannot be handed the land surface"):
        fn(mpas_state, mpas_mesh, sigma_coord,
           forcing=_land_forcing(ncell, 40.0, 90.0))


@pytest.mark.parametrize("scheme", _LAND_FLUX_ACCEPTED)
def test_land_fluxes_actually_reach_every_scheme_the_guard_admits(
        mpas_mesh, sigma_coord, mpas_state, scheme):
    """The other half of the guard, for EVERY scheme it lets through.

    A guard that only ever refuses would be satisfied by a coupling that never
    works, and declaring the keyword is not the same as using it.  A large
    sensible-heat flux into the lowest layer must WARM it, so the direction is
    pinned too, not just that something moved: a sign-inverted hand-over would
    otherwise pass.
    """
    mpas_state, mpas_mesh, phys_state = _land_flux_inputs(scheme, mpas_state, mpas_mesh, sigma_coord)
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme=scheme), 300.0, f_land=jnp.ones((ncell,)))

    without = fn(mpas_state, mpas_mesh, sigma_coord, phys_state,
                 forcing=_land_flux_forcing(scheme, _land_forcing(ncell)))
    # Both far larger than anything the bulk formula produces here, so neither
    # the difference nor its sign can be round-off — and DELIBERATELY unequal,
    # so a consumer that swapped the sensible and latent members of the flux
    # tuple could not satisfy both assertions below.
    with_flux = fn(mpas_state, mpas_mesh, sigma_coord, phys_state,
                   forcing=_land_flux_forcing(scheme, _land_forcing(ncell, 400.0, 40.0)))
    if isinstance(without, tuple):
        without, with_flux = without[0], with_flux[0]
    # ``dT_dt`` is a Field on this lane; ``.data`` is (nCells, nlev).
    dT_without = np.asarray(without.dT_dt.data)[:, -1]
    dT_with = np.asarray(with_flux.dT_dt.data)[:, -1]
    assert not np.allclose(dT_without, dT_with), (
        f"{scheme}: the land sensible-heat flux was accepted and then ignored")
    assert (dT_with > dT_without).all(), (
        f"{scheme}: +400 W/m2 into the surface layer must warm it; the "
        "hand-over has the wrong sign")

    # The latent half is the headline of this coupling and needs its own pin:
    # a kernel that consumes the sensible flux and drops the latent one would
    # pass every assertion above.
    wetter = fn(mpas_state, mpas_mesh, sigma_coord, phys_state,
                forcing=_land_flux_forcing(scheme, _land_forcing(ncell, 400.0, 400.0)))
    if isinstance(wetter, tuple):
        wetter = wetter[0]
    dq_without = np.asarray(without.tracer_tendencies["q_v"])[:, -1]
    dq_with = np.asarray(with_flux.tracer_tendencies["q_v"])[:, -1]
    dq_wetter = np.asarray(wetter.tracer_tendencies["q_v"])[:, -1]
    assert not np.allclose(dq_without, dq_with), (
        f"{scheme}: the land latent-heat flux was accepted and then ignored")
    assert (dq_wetter > dq_with).all(), (
        f"{scheme}: raising the land latent flux from 40 to 400 W/m2 must "
        "moisten the surface layer more; the hand-over has the wrong sign")

    # Of the latent heat of ICE the air gets L_v alone: told that 1e-4 kg/m2/s of
    # the water left snow, the layer warms less (33 W/m2) and moistens the same.
    iced = fn(mpas_state, mpas_mesh, sigma_coord, phys_state,
              forcing={**_land_flux_forcing(scheme, _land_forcing(ncell, 400.0, 400.0)),
                       "evap_land_frozen": jnp.full((ncell,), 1.0e-4)})
    iced = iced[0] if isinstance(iced, tuple) else iced
    dT_iced, dT_wetter = (np.asarray(x.dT_dt.data)[:, -1] for x in (iced, wetter))
    np.testing.assert_allclose(np.asarray(iced.tracer_tendencies["q_v"])[:, -1], dq_wetter, rtol=1e-6)
    assert (dT_iced < dT_wetter).all(), scheme


def test_icon_tmx_is_refused_off_the_icon_grid(mpas_mesh, sigma_coord, mpas_state):
    """Here nothing would apply the surface fluxes that scheme publishes."""
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="icon_tmx"), 300.0)
    with pytest.raises(ValueError, match="ICON-NH column lane"):
        fn(mpas_state, mpas_mesh, sigma_coord,
           forcing={"T_sfc": jnp.full((mpas_state.T.data.shape[0],), 300.0)})


def test_mpas_turbulence_beta_one_bit_identical(mpas_mesh, sigma_coord,
                                                 mpas_state):
    """beta=1 with f_land supplied must be byte-identical to no knobs."""
    ncell = mpas_state.T.data.shape[0]
    f_land = jnp.asarray((np.arange(ncell) % 2).astype(np.float64))
    forcing = {"T_sfc": jnp.full((ncell,), 300.0)}
    tc = TurbulenceConfig(scheme="louis")
    base = _make_mpas_turbulence(tc, 300.0)(
        mpas_state, mpas_mesh, sigma_coord, forcing=forcing)
    with_knob = _make_mpas_turbulence(tc, 300.0, f_land=f_land, land_beta=1.0)(
        mpas_state, mpas_mesh, sigma_coord, forcing=forcing)
    if isinstance(base, tuple):
        base, with_knob = base[0], with_knob[0]
    np.testing.assert_array_equal(
        np.asarray(base.tracer_tendencies["q_v"]),
        np.asarray(with_knob.tracer_tendencies["q_v"]))


# ---------------------------------------------------------------------------
# validate_strict lane guards
# ---------------------------------------------------------------------------

def _mpas_cfg(**kw):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
    )
    # Turbulence + an elevation-file source by default so the land-boundary
    # knobs are non-inert (the inert corners are tested explicitly below).
    kw.setdefault("turbulence", "louis")
    kw.setdefault("topography", "elevation.nc")
    kw.setdefault("radiation", "gray")
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=8,
                        vertical_coord="sigma"),
        dycore=DycoreConfig(dt=600.0, discretization="mpas"),
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical",
        **kw,
    )


def _cdgrid_cfg(**kw):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
    )
    return ExperimentConfig(
        grid=GridConfig(resolution=8, nlev=8),
        dycore=DycoreConfig(dt=600.0),
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical", radiation="gray",
        **kw,
    )


@pytest.mark.parametrize("knob", ["land_lapse_K_per_km", "land_beta"])
def test_validate_mpas_accepts_land_boundary_knobs(knob):
    cfg = _mpas_cfg(**{knob: 6.5 if knob == "land_lapse_K_per_km" else 0.6})
    cfg.validate_strict()
    for topography in ("flat", "gaussian"):
        idealized = cfg._replace(topography=topography)
        with pytest.raises(ValueError, match=f"topography={topography!r}.*all-zero"):
            idealized.validate_strict()
        idealized._replace(land_mask_path="land_mask.nc").validate_strict()


@pytest.mark.parametrize("flag", ["slab_land_active", "land_soil_bucket",
                                  "surface_tiled"])
def test_validate_mpas_refuses_pipeline_land_flags(flag):
    kw = {flag: True}
    if flag == "land_soil_bucket":
        kw["slab_land_active"] = True   # bucket alone already fails elsewhere
    if flag == "surface_tiled":
        kw["slab_land_active"] = True   # tiled alone already fails elsewhere
        kw["turbulence"] = "louis"
    with pytest.raises(ValueError, match="silently inert on the MPAS lane"):
        _mpas_cfg(**kw).validate_strict()


def test_validate_cdgrid_refuses_mpas_knobs():
    with pytest.raises(ValueError, match="MPAS-lane"):
        _cdgrid_cfg(land_beta=0.6).validate_strict()
    with pytest.raises(ValueError, match="MPAS-lane"):
        _cdgrid_cfg(land_lapse_K_per_km=6.5).validate_strict()


def test_validate_refuses_inert_corners():
    """Codex F1-F3: a knob whose machinery is off must be refused, not
    silently accepted."""
    with pytest.raises(ValueError, match="silently inert"):
        _mpas_cfg(land_lapse_K_per_km=6.5,
                  radiation="none").validate_strict()
    with pytest.raises(ValueError, match="silently inert"):
        _mpas_cfg(land_beta=0.6, turbulence="none").validate_strict()
    for topography in ("flat", "gaussian"):
        with pytest.raises(ValueError, match=f"topography={topography!r}.*all-zero"):
            _mpas_cfg(land_beta=0.6, topography=topography).validate_strict()
    # beta without radiation is fine (the turbulence anchor falls back but
    # the humidity throttle still applies).
    _mpas_cfg(land_beta=0.6, radiation="none").validate_strict()


def test_validate_lane_guard_keys_on_grid_type_too():
    """Codex F4: _run_column dispatch keys on grid_type; a grid_type='mpas'
    config with the default discretization must still be treated as the
    MPAS lane by the guard (pipeline land flags refused with the
    MPAS-lane message, not the wrong-lane one)."""
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig,
    )
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=8,
                        vertical_coord="sigma"),
        dycore=DycoreConfig(dt=600.0),   # default discretization
        output=OutputConfig(diag_days=1),
        days=1, dataset="analytical", radiation="gray",
        turbulence="louis", topography="gaussian",
        slab_land_active=True,
    )
    with pytest.raises(ValueError, match="silently inert on the MPAS lane"):
        cfg.validate_strict()


def test_validate_bounds():
    with pytest.raises(ValueError, match="land_beta"):
        _mpas_cfg(land_beta=1.5).validate_strict()
    with pytest.raises(ValueError, match="land_beta"):
        _mpas_cfg(land_beta=float("nan")).validate_strict()
    with pytest.raises(ValueError, match="land_lapse_K_per_km"):
        _mpas_cfg(land_lapse_K_per_km=-1.0).validate_strict()
    with pytest.raises(ValueError, match="land_lapse_K_per_km"):
        _mpas_cfg(land_lapse_K_per_km=25.0).validate_strict()


def test_land_latent_heat_without_its_water_is_refused(mpas_mesh, sigma_coord,
                                                       mpas_state):
    """The pair rule: a land latent heat flux must arrive with the land's own
    water flux.  Inverting it with the ocean's L_v(T_sfc) would lose the
    snow-sublimation and canopy shares of the water."""
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme="louis"), 300.0, f_land=jnp.ones((ncell,)))
    f = _land_forcing(ncell, 40.0, 90.0)
    del f["evap_land"]
    with pytest.raises(ValueError, match="must come with"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=f)


def test_undefined_land_fluxes_over_ocean_cells_do_not_poison(mpas_mesh,
                                                              sigma_coord,
                                                              mpas_state):
    """Land values over pure-ocean cells may be NaN (the land model never solved
    them).  ``(1 - f) * ocean + f * NaN`` is NaN even at f = 0, so every land
    member of the blend (heat, latent heat AND water) is masked before it is
    weighted.  Ocean cells must be bit-identical to the no-land run."""
    ncell = mpas_state.T.data.shape[0]
    f_land = jnp.asarray((np.arange(ncell) < ncell // 2).astype(np.float64))
    fn_land = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                                    f_land=f_land)
    fn_none = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0)
    land = np.asarray(f_land) > 0.5
    nan_over_ocean = jnp.where(f_land > 0.0, 1.0, jnp.nan)
    f = {"T_sfc": jnp.full((ncell,), 300.0),
         "shflx_land": 40.0 * nan_over_ocean,
         "lhflx_land": 90.0 * nan_over_ocean,
         "evap_land": 90.0 / constants.L_v * nan_over_ocean}
    with_land = fn_land(mpas_state, mpas_mesh, sigma_coord, forcing=f)
    without = fn_none(mpas_state, mpas_mesh, sigma_coord,
                      forcing={"T_sfc": f["T_sfc"]})
    if isinstance(with_land, tuple):
        with_land, without = with_land[0], without[0]
    for name, a, b in (("dT_dt", with_land.dT_dt.data, without.dT_dt.data),
                       ("q_v", with_land.tracer_tendencies["q_v"],
                        without.tracer_tendencies["q_v"])):
        a, b = np.asarray(a), np.asarray(b)
        assert np.isfinite(a).all(), f"{name}: NaN leaked through the land blend"
        np.testing.assert_array_equal(a[~land], b[~land], err_msg=name)


# ---------------------------------------------------------------------------
# Land-model surface stress over the land fraction (land_stress_from_land)
# ---------------------------------------------------------------------------

from legoesm import constants as _const


def _lsf(n, **kw):
    """Inputs of land_stress_into_surface_flux for n columns; wind (3, 4)."""
    d = dict(
        surface_flux=(jnp.full(n, -0.03), jnp.full(n, -0.04), jnp.full(n, 10.0),
                      jnp.full(n, 20.0), jnp.full(n, 0.123)),
        tau_land_mag=jnp.full(n, 0.5), land_valid=jnp.ones(n, bool),
        z0m=jnp.full(n, 1.0), d=jnp.full(n, 10.0), u=jnp.full(n, 3.0),
        v=jnp.full(n, 4.0), z_low=jnp.full(n, 50.0), f_land=jnp.ones(n),
        rho_sfc=jnp.full(n, 1.25))
    d.update(kw)
    return d


def _call(**kw):
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        land_stress_into_surface_flux,
    )
    return land_stress_into_surface_flux(**kw)


def test_land_stress_direction_sign_and_fraction_isolation():
    """Opposes the wind (bulk convention), any direction (45 degrees too);
    blends linearly by land fraction (25/50/100 %), ocean-only bit-identical;
    heat fluxes untouched."""
    n = 4
    f = jnp.array([1.0, 0.5, 0.25, 0.0])
    out = _call(**_lsf(n, f_land=f))
    tx, ty = np.asarray(out[0]), np.asarray(out[1])
    np.testing.assert_allclose([tx[0], ty[0]], [-0.3, -0.4], rtol=1e-9)
    for k, fk in ((1, 0.5), (2, 0.25)):
        np.testing.assert_allclose(
            [tx[k], ty[k]], [(1 - fk) * -0.03 + fk * -0.3,
                             (1 - fk) * -0.04 + fk * -0.4], rtol=1e-12)
    np.testing.assert_array_equal([tx[3], ty[3]], [-0.03, -0.04])
    np.testing.assert_array_equal(np.asarray(out[2]), 10.0)
    np.testing.assert_array_equal(np.asarray(out[3]), 20.0)
    # 45-degree wind: magnitude kept, components equal and negative
    o45 = _call(**_lsf(1, u=jnp.array([5.0]), v=jnp.array([5.0])))
    np.testing.assert_allclose([float(o45[0][0]), float(o45[1][0])],
                               [-0.5 / np.sqrt(2)] * 2, rtol=1e-9)


def test_land_stress_magnitude_follows_land_not_wind_between_land_steps():
    """Between land steps the solved magnitude is held and only the direction
    follows the current wind (documented cadence)."""
    for u, v in ((3.0, 4.0), (-8.0, 1.0), (0.5, -0.2)):
        o = _call(**_lsf(1, u=jnp.array([u]), v=jnp.array([v])))
        np.testing.assert_allclose(np.hypot(float(o[0][0]), float(o[1][0])),
                                   0.5, rtol=1e-9)
        assert float(o[0][0]) * u + float(o[1][0]) * v < 0.0


def test_land_stress_before_any_valid_solve_is_neutral_land_drag_not_ocean():
    """No valid land solve yet (start / restart) or a non-finite value: the
    neutral log-law drag of the column's static land roughness, opposing the
    wind; never the bulk (ocean) stress."""
    rho, z, d, z0, U2 = 1.25, 50.0, 10.0, 1.0, 25.0
    expect = rho * (_const.kappa_von_karman / np.log((z - d) / z0)) ** 2 * U2
    for kw in (dict(land_valid=jnp.zeros(1, bool)),
               dict(tau_land_mag=jnp.array([jnp.nan])),
               dict(tau_land_mag=jnp.array([jnp.inf]))):
        o = _call(**_lsf(1, **kw))
        np.testing.assert_allclose([float(o[0][0]), float(o[1][0])],
                                   [-expect * 0.6, -expect * 0.8], rtol=1e-9)
    # displacement at/above the lowest level: log argument clamped (Cd <= 0.04)
    o = _call(**_lsf(1, land_valid=jnp.zeros(1, bool), d=jnp.array([60.0])))
    np.testing.assert_allclose(np.hypot(float(o[0][0]), float(o[1][0])),
                               rho * (_const.kappa_von_karman / 2.0) ** 2 * U2,
                               rtol=1e-9)


def test_land_stress_ignores_fill_values_on_columns_without_land():
    """NaN roughness / stress on a column with no land (fill values) must leave
    it exactly bulk, with finite gradients."""
    nan = jnp.array([jnp.nan])
    kw = dict(f_land=jnp.zeros(1), z0m=nan, d=nan, tau_land_mag=nan)
    for valid in (True, False):
        o = _call(**_lsf(1, land_valid=jnp.array([valid]), **kw))
        np.testing.assert_array_equal([float(x[0]) for x in o],
                                      [-0.03, -0.04, 10.0, 20.0, 0.123])
        g = jax.grad(lambda u: jnp.sum(jnp.stack(_call(**_lsf(
            1, u=u, land_valid=jnp.array([valid]), **kw)))))(jnp.array([3.0]))
        assert np.isfinite(np.asarray(g)).all()


def test_hold_last_valid_land_stress():
    """Held or non-finite solve keeps the previous magnitude; validity latches."""
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        hold_last_valid_land_stress,
    )
    prev = jnp.array([0.1, 0.2, 0.3, 0.4])
    pv = jnp.array([True, False, True, False])
    new = jnp.array([0.9, 0.8, jnp.nan, jnp.inf])
    held = jnp.array([0.0, 1.0, 0.0, 0.0])
    mag, valid, fresh = hold_last_valid_land_stress(prev, pv, new, held)
    np.testing.assert_array_equal(mag, [0.9, 0.2, 0.3, 0.4])
    np.testing.assert_array_equal(valid, [True, False, True, False])
    np.testing.assert_array_equal(fresh, [True, False, False, False])
    mag, valid, fresh = hold_last_valid_land_stress(
        mag, valid, jnp.full(4, 0.5), jnp.zeros(4))
    np.testing.assert_array_equal(mag, [0.5] * 4)
    assert bool(valid.all()) and bool(fresh.all())


def test_land_stress_ustar_bulk_off_land_rebuilt_on_land():
    """ustar: bulk bit-for-bit on ocean-only columns, sqrt(|tau|/rho) of the
    blended stress wherever there is land."""
    f = jnp.array([1.0, 0.5, 0.0])
    o = _call(**_lsf(3, f_land=f))
    us = np.asarray(o[4])
    assert us[2] == 0.123
    np.testing.assert_allclose(us[0], np.sqrt(0.5 / 1.25), rtol=1e-9)
    np.testing.assert_allclose(us[1], np.sqrt(0.5 * (0.05 + 0.5) / 1.25),
                               rtol=1e-9)


def test_land_stress_gradient_finite_calm_seed_and_nan():
    """Calm air, the neutral seed, a clamped displacement and a NaN land value
    must not produce NaN gradients."""
    def f(u, mag, valid, dd):
        o = _call(**_lsf(1, u=u, v=jnp.zeros(1), tau_land_mag=mag,
                         land_valid=valid, d=dd))
        return jnp.sum(o[0] + o[1] + o[4])
    for u, mag, valid, dd in ((0.0, 0.3, True, 10.0), (5.0, 0.3, False, 10.0),
                              (0.0, 0.0, False, 10.0), (5.0, np.nan, True, 10.0),
                              (5.0, 0.3, False, 60.0)):
        g = jax.grad(f, argnums=(0, 1, 3))(
            jnp.array([u]), jnp.array([mag]), jnp.array([valid]),
            jnp.array([dd]))
        assert all(np.isfinite(np.asarray(x)).all() for x in g), (u, mag, g)


def _windy(mpas_state):
    rng = np.random.default_rng(0)
    u_e = jnp.asarray(10.0 * rng.standard_normal(mpas_state.u.data.shape))
    return mpas_state._replace(u=mpas_state.u.replace(data=u_e))


def _du_low(out):
    if isinstance(out, tuple):
        out = out[0]
    return np.asarray(out.du_dt.data)[:, -1]


def _stress_forcing(ncell, mag, valid=True):
    return dict(_land_forcing(ncell, 0.0, 0.0),
                taumag_land=jnp.full((ncell,), mag),
                taumag_land_valid=jnp.full((ncell,), valid),
                z0m_land=jnp.full((ncell,), 0.5), d_land=jnp.full((ncell,), 5.0))


@pytest.mark.parametrize("scheme", _LAND_FLUX_ACCEPTED)
def test_land_stress_reaches_the_momentum_tendency(mpas_mesh, sigma_coord,
                                                   state64, scheme):
    """Every scheme the land stress can be handed to (no scheme may recompute
    the stress from the bulk law and drop it): a land stress far above the
    bulk one must DECELERATE the lowest-level
    wind more (sign pinned via the kinetic-energy tendency); an all-ocean
    column must reproduce the bulk stress."""
    st = _windy(state64)
    st, mpas_mesh, phys_state = _land_flux_inputs(scheme, st, mpas_mesh, sigma_coord)
    ncell = st.T.data.shape[0]
    u_low = np.asarray(st.u.data)[:, -1]
    land = _make_mpas_turbulence(
        TurbulenceConfig(scheme=scheme), 300.0, f_land=jnp.ones((ncell,)))
    base_f = _land_flux_forcing(scheme, _land_forcing(ncell, 0.0, 0.0))
    bulk = _du_low(land(st, mpas_mesh, sigma_coord, phys_state, forcing=base_f))
    strong = _du_low(land(st, mpas_mesh, sigma_coord, phys_state,
                          forcing=_land_flux_forcing(scheme, _stress_forcing(ncell, 5.0))))
    assert np.sum(u_low * strong) < np.sum(u_low * bulk) < 0.0, (
        f"{scheme}: a 5 Pa land stress must remove lowest-level kinetic "
        "energy faster than the bulk stress")
    ocean = _make_mpas_turbulence(
        TurbulenceConfig(scheme=scheme), 300.0, f_land=jnp.zeros((ncell,)))
    o_bulk = _du_low(ocean(st, mpas_mesh, sigma_coord, phys_state, forcing=base_f))
    o_with = _du_low(ocean(st, mpas_mesh, sigma_coord, phys_state,
                           forcing=_land_flux_forcing(scheme, _stress_forcing(ncell, 5.0))))
    np.testing.assert_allclose(o_with, o_bulk, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("form", ["vector", "implicit"])
def test_land_stress_takes_the_chosen_form_in_clubb(
        monkeypatch, mpas_mesh, sigma_coord, state64, form):
    """The land's stress reaches CLUBB as the tiles' flux, not as a prescribed one (which
    "implicit" refuses), and slows the lowest wind in either form."""
    from types import SimpleNamespace
    from legoesm.atmosphere.physics.turbulence import clubb as clubb_mod
    seen, real_core = [], clubb_mod.advance_clubb_core

    def core(*args, **kwargs):
        seen.append(kwargs["vector_sfc_stress"])
        return real_core(*args, **kwargs)

    monkeypatch.setattr(clubb_mod, "advance_clubb_core", core)
    st = _windy(state64)
    ncell, nlev = st.T.data.shape
    cfg = clubb_mod.CLUBBConfig(prognostic=True, surface_stress=form)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="clubb", clubb=cfg), 300.0, f_land=jnp.ones((ncell,)))
    phys_state = SimpleNamespace(clubb_moments=clubb_mod.pack_clubb_moments(
        clubb_mod.init_clubb_moments(ncell, nlev, cfg)))
    u_low = np.asarray(st.u.data)[:, -1]
    weak, strong = (np.sum(u_low * _du_low(fn(st, mpas_mesh, sigma_coord, phys_state,
                                             forcing=_stress_forcing(ncell, tau)))) for tau in (0.01, 1.0))
    assert set(seen) == {form == "vector"} and strong < weak < 0.0


def test_land_stress_seed_follows_the_static_land_roughness(
        mpas_mesh, sigma_coord, mpas_state):
    """Before any valid land solve the drag is the neutral law of (z0m, d) at
    the lowest level's height above the surface: rougher or more displaced
    land must remove more lowest-level kinetic energy; a displacement far
    above the lowest level hits the clamp (identical for any larger d)."""
    st = _windy(mpas_state)
    ncell = st.T.data.shape[0]
    u_low = np.asarray(st.u.data)[:, -1]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme="louis"), 300.0, f_land=jnp.ones((ncell,)))

    def ke(z0m, d):
        f = dict(_stress_forcing(ncell, 0.0, valid=False),
                 z0m_land=jnp.full((ncell,), z0m), d_land=jnp.full((ncell,), d))
        return np.sum(u_low * _du_low(fn(st, mpas_mesh, sigma_coord,
                                         forcing=f)))
    assert ke(1.0, 0.0) < ke(0.01, 0.0) < 0.0
    assert ke(0.1, 5.0) < ke(0.1, 0.0)
    assert ke(0.1, 1.0e5) == ke(0.1, 2.0e5)
    assert ke(0.1, 1.0e5) < ke(0.1, 5.0)


def test_land_stress_with_partial_keys_is_refused(
        mpas_mesh, sigma_coord, mpas_state):
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme="louis"), 300.0, f_land=jnp.ones((ncell,)))
    f = _stress_forcing(ncell, 1.0)
    del f["z0m_land"]
    with pytest.raises(ValueError, match="z0m_land"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=f)


def test_land_stress_without_land_heat_fluxes_is_refused(
        mpas_mesh, sigma_coord, mpas_state):
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(
        TurbulenceConfig(scheme="louis"), 300.0, f_land=jnp.ones((ncell,)))
    with pytest.raises(ValueError, match="taumag_land"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=dict(
            _land_forcing(ncell), taumag_land=jnp.ones((ncell,))))


def _eligible_cfg(**kw):
    kw.setdefault("use_multilayer_land", True)
    kw.setdefault("land_beta_soil", True)
    kw.setdefault("turbulence", "clubb")
    kw.setdefault("land_surface_scheme", "two_leaf")
    return _mpas_cfg(**kw)


@pytest.mark.parametrize("kw,why", [
    (dict(), None),
    (dict(land_surface_scheme="simple_seb"), None),
    (dict(use_multilayer_land=False, land_beta_soil=False),
     "use_multilayer_land"),
    (dict(land_beta_soil=False), "land_beta_soil"),
    (dict(turbulence="ysu"), "turbulence"),
    (dict(land_surface_scheme="clm_ml"), "land_surface_scheme"),
])
def test_land_stress_auto_resolution_per_predicate(kw, why):
    """AUTO (None) is ON exactly where eligible and OFF for each failing
    predicate (validation unchanged); explicit True is refused there; explicit
    False is always accepted and resolves off."""
    from legoesm.driver.config import (
        land_stress_eligibility, resolve_land_stress_from_land,
    )
    cfg = _eligible_cfg(**kw)
    ok, reason = land_stress_eligibility(cfg)
    assert ok is (why is None), reason
    assert resolve_land_stress_from_land(cfg) is ok
    assert resolve_land_stress_from_land(
        cfg._replace(land_stress_from_land=False)) is False
    if why is not None:
        assert why in reason
        with pytest.raises(ValueError, match="land_stress_from_land=True"):
            cfg._replace(land_stress_from_land=True).validate_strict()


def test_land_stress_auto_off_and_true_refused_off_the_mpas_lane():
    from legoesm.driver.config import resolve_land_stress_from_land
    cfg = _cdgrid_cfg()
    assert resolve_land_stress_from_land(cfg) is False
    cfg.validate_strict()
    with pytest.raises(ValueError, match="not the MPAS lane"):
        cfg._replace(land_stress_from_land=True).validate_strict()


def test_land_stress_lane_predicate_is_the_driver_dispatch():
    """The driver runs the MPAS lane on grid_type == 'mpas' (fv3_duo first);
    an mpas discretization on another grid never reaches it."""
    from legoesm.driver.config import land_stress_eligibility
    cfg = _eligible_cfg()
    assert land_stress_eligibility(cfg)[0]
    for bad in (cfg._replace(grid=cfg.grid._replace(grid_type="cubed_sphere")),
                cfg._replace(dycore=cfg.dycore._replace(
                    discretization="fv3_duo"))):
        ok, why = land_stress_eligibility(bad)
        assert not ok and "not the MPAS lane" in why
    # the duo COLUMN lane runs _run_column (the duo as the loop's dynamics
    # operator) and takes the land stress like MPAS (user 2026-10-09), on
    # its cube grid_type
    duo_col = cfg._replace(
        grid=cfg.grid._replace(grid_type="cubed_sphere"),
        dycore=cfg.dycore._replace(discretization="fv3_duo",
                                   column_lane=True))
    assert land_stress_eligibility(duo_col)[0]


# ---------------------------------------------------------------------------
# Non-land fraction on the ocean surface (ocean_flux_on_ocean_surface,
# #1320 stage 1)
# ---------------------------------------------------------------------------

_T_OCEAN = 304.0     # warm ocean/ice surface [K]
_T_SKIN = 268.0      # cold land skin [K], blended into T_sfc over the land share


def _ocean_sfc_forcing(ncell, f_land, *, with_key=True, T_blend=None):
    """Land-flux handoff forcing over a mixed mesh; T_sfc is the land-blended
    anchor, T_sfc_ocean (optional) the non-land surface."""
    T_oc = jnp.full((ncell,), _T_OCEAN)
    if T_blend is None:
        T_blend = (1.0 - f_land) * T_oc + f_land * _T_SKIN
    f = _land_forcing(ncell, 40.0, 90.0)
    f["T_sfc"] = T_blend
    f["q_sfc_land"] = jnp.full((ncell,), 0.004)
    f["T_sfc_land"] = jnp.full((ncell,), _T_SKIN)
    if with_key:
        f["T_sfc_ocean"] = T_oc
    return f


@pytest.fixture(scope="module")
def state64(mpas_state):
    """The fixture state in float64: the comparisons below are exact, and the
    fp32 state would make each run's output dtype follow its inputs' dtype."""
    return jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float64)
        if getattr(x, "dtype", None) == jnp.float32 else x, mpas_state)


def _fluxes(out):
    out = out[0] if isinstance(out, tuple) else out
    return {k: np.asarray(getattr(out, k).data)
            for k in ("shflx_sfc", "lhflx_sfc", "evap_sfc")}, out


@pytest.mark.parametrize("scheme", _LAND_FLUX_ACCEPTED)
def test_non_land_fraction_sees_the_ocean_surface(mpas_mesh, sigma_coord,
                                                  state64, scheme):
    """With T_sfc_ocean, the non-land share is the bulk flux of the OCEAN
    surface: it equals a run whose only surface IS that ocean surface (same
    land fluxes), whatever the land skin blended into T_sfc.  Tendencies too:
    with the flux injected the kernel must not re-read the blended T_sfc/q_sfc
    (if it did, the boundary state and the handed flux would disagree)."""
    state64, mpas_mesh, phys_state = _land_flux_inputs(scheme, state64, mpas_mesh, sigma_coord)
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme=scheme), 300.0,
                               f_land=f_land)
    on = fn(state64, mpas_mesh, sigma_coord, phys_state,
            forcing=_land_flux_forcing(scheme, _ocean_sfc_forcing(ncell, f_land)))
    ref_f = _ocean_sfc_forcing(ncell, f_land, with_key=False,
                               T_blend=jnp.full((ncell,), _T_OCEAN))
    del ref_f["q_sfc_land"]                     # q_sfc = q_sat(T_ocean)
    ref = fn(state64, mpas_mesh, sigma_coord, phys_state,
             forcing=_land_flux_forcing(scheme, ref_f))
    off = fn(state64, mpas_mesh, sigma_coord, phys_state,
             forcing=_land_flux_forcing(scheme, _ocean_sfc_forcing(ncell, f_land, with_key=False)))
    fl_on, t_on = _fluxes(on)
    fl_ref, t_ref = _fluxes(ref)
    fl_off, _ = _fluxes(off)
    for k in fl_on:
        np.testing.assert_allclose(fl_on[k], fl_ref[k], rtol=1e-12, atol=0,
                                   err_msg=k)
        assert not np.allclose(fl_on[k], fl_off[k]), (
            f"{k}: the ocean-surface key changed nothing (vacuous)")
    for name, a, b in (
            ("dT_dt", t_on.dT_dt.data, t_ref.dT_dt.data),
            ("du_dt", t_on.du_dt.data, t_ref.du_dt.data),
            ("q_v", t_on.tracer_tendencies["q_v"],
             t_ref.tracer_tendencies["q_v"])):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12,
                                   atol=0, err_msg=name)
    # Turbulent carry (CLUBB/clubb_lite energy, cloud fraction): same.
    assert jax.tree_util.tree_structure(on[1]) == jax.tree_util.tree_structure(ref[1])
    leaves = list(zip(jax.tree_util.tree_leaves(on[1]),
                      jax.tree_util.tree_leaves(ref[1])))
    if scheme == "icon_turb":
        # ICON untiled mode uses the cell-mean surface temperature (#3054).
        assert all(np.isfinite(x).all() for pair in leaves for x in pair)
        assert not all(np.allclose(a, b, rtol=1e-12, atol=0) for a, b in leaves)
        return
    for a, b in leaves:
        np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                   rtol=1e-12, atol=0, err_msg="carry")


def test_non_land_closure_and_sign(mpas_mesh, sigma_coord, state64):
    """Closure: the handed flux is exactly (1-f)*ocean + f*land, so changing
    the land flux by d moves the total by f*d.  Sign: a 304 K ocean under
    290 K air is a SENSIBLE SOURCE; diluting it with the cold land skin (the
    old path) under-estimates it on every mixed cell."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    f1 = _ocean_sfc_forcing(ncell, f_land)
    f2 = dict(f1, shflx_land=f1["shflx_land"] + 100.0)
    a, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord, forcing=f1))
    b, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord, forcing=f2))
    np.testing.assert_allclose(b["shflx_sfc"] - a["shflx_sfc"],
                               100.0 * np.asarray(f_land), rtol=1e-10)
    # Latent heat and water, which the inverse with L(T_sfc_ocean) feeds.
    f3 = dict(f1, lhflx_land=f1["lhflx_land"] + 100.0,
              evap_land=f1["evap_land"] + 1e-5)
    c, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord, forcing=f3))
    np.testing.assert_allclose(c["lhflx_sfc"] - a["lhflx_sfc"],
                               100.0 * np.asarray(f_land), rtol=1e-10)
    np.testing.assert_allclose(c["evap_sfc"] - a["evap_sfc"],
                               1e-5 * np.asarray(f_land), rtol=1e-8)
    # The non-land water is the non-land latent heat over L(T_sfc_ocean).
    from legoesm.thermo import charged_latent_heat
    fl = np.asarray(f_land)
    lh_oc = (a["lhflx_sfc"] - fl * 90.0) / (1.0 - fl)
    ev_oc = (a["evap_sfc"] - fl * 90.0 / constants.L_v) / (1.0 - fl)
    from legoesm.atmosphere.physics.turbulence.integration import (
        get_turbulence_fn,
    )
    _bulk = get_turbulence_fn(TurbulenceConfig(scheme="louis"))[2].surface
    L_oc = np.asarray(charged_latent_heat(_bulk.bulk_scheme,
                                          jnp.full((ncell,), _T_OCEAN)))
    np.testing.assert_allclose(ev_oc, lh_oc / L_oc, rtol=1e-9)
    sh_ocean = (a["shflx_sfc"] - np.asarray(f_land) * 40.0) / (
        1.0 - np.asarray(f_land))
    assert (sh_ocean > 0.0).all(), "warm ocean under cold air must heat it"
    old, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                        forcing=_ocean_sfc_forcing(ncell, f_land,
                                                   with_key=False)))
    assert (a["shflx_sfc"] > old["shflx_sfc"]).all()


def test_ocean_only_cells_bit_identical(mpas_mesh, sigma_coord, state64):
    """Where f_land = 0 the driver's T_sfc_ocean equals T_sfc bit for bit, so
    the key must change nothing there."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray((np.arange(ncell) % 2) * 0.6)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    on = fn(state64, mpas_mesh, sigma_coord,
            forcing=_ocean_sfc_forcing(ncell, f_land))
    off = fn(state64, mpas_mesh, sigma_coord,
             forcing=_ocean_sfc_forcing(ncell, f_land, with_key=False))
    ocean = np.asarray(f_land) == 0.0
    fo, to = _fluxes(on)
    ff, tf = _fluxes(off)
    for k in fo:
        np.testing.assert_array_equal(fo[k][ocean], ff[k][ocean], err_msg=k)
    np.testing.assert_array_equal(np.asarray(to.dT_dt.data)[ocean],
                                  np.asarray(tf.dT_dt.data)[ocean])


def test_ocean_surface_key_without_land_fluxes_is_refused(mpas_mesh,
                                                          sigma_coord,
                                                          state64):
    ncell = state64.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=jnp.full((ncell,), 0.5))
    f = {"T_sfc": jnp.full((ncell,), 300.0),
         "T_sfc_ocean": jnp.full((ncell,), 300.0)}
    with pytest.raises(ValueError, match="T_sfc_ocean"):
        fn(state64, mpas_mesh, sigma_coord, forcing=f)


def test_ocean_surface_gradient_finite_and_jit_parity(mpas_mesh, sigma_coord,
                                                     state64):
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    base = _ocean_sfc_forcing(ncell, f_land)

    def loss(T_oc):
        out = fn(state64, mpas_mesh, sigma_coord,
                 forcing=dict(base, T_sfc_ocean=T_oc))
        out = out[0] if isinstance(out, tuple) else out
        return jnp.sum(out.dT_dt.data[:, -1] ** 2)

    g = jax.grad(loss)(base["T_sfc_ocean"])
    assert np.isfinite(np.asarray(g)).all() and np.abs(np.asarray(g)).max() > 0
    np.testing.assert_allclose(float(jax.jit(loss)(base["T_sfc_ocean"])),
                               float(loss(base["T_sfc_ocean"])), rtol=1e-10)
    np.testing.assert_allclose(np.asarray(jax.jit(jax.grad(loss))(
        base["T_sfc_ocean"])), np.asarray(g), rtol=1e-8, atol=1e-30)


@pytest.mark.parametrize("kw,why", [
    (dict(use_multilayer_land=False, land_beta_soil=False),
     "use_multilayer_land"),
    (dict(land_beta_soil=False), "land_beta_soil"),
    (dict(turbulence="ysu"), "turbulence"),
])
def test_ocean_surface_flag_refused_where_inert(kw, why):
    cfg = _eligible_cfg(ocean_flux_on_ocean_surface=True)
    cfg.validate_strict()
    bad = cfg._replace(**kw)
    with pytest.raises(ValueError, match="ocean_flux_on_ocean_surface"):
        bad.validate_strict()
    from legoesm.driver.config import land_flux_handoff_eligibility
    ok, reason = land_flux_handoff_eligibility(bad)
    assert not ok and why in reason


def test_ocean_surface_flag_refused_without_sst_or_land_stress():
    cfg = _eligible_cfg(ocean_flux_on_ocean_surface=True)
    with pytest.raises(ValueError, match="radiation='none'"):
        cfg._replace(radiation="none").validate_strict()
    with pytest.raises(ValueError, match="land model's stress"):
        cfg._replace(land_stress_from_land=False).validate_strict()
    with pytest.raises(ValueError, match="land model's stress"):
        cfg._replace(land_surface_scheme="clm_ml").validate_strict()
    cfg._replace(land_stress_from_land=True).validate_strict()


@pytest.mark.parametrize("kw,want", [
    (dict(), True),
    (dict(land_beta_soil=False), False),          # no land-flux handoff
    (dict(radiation="none"), False),              # no SST anchor
    (dict(land_stress_from_land=False), False),   # bulk stress over land
], ids=["eligible", "no_handoff", "radiation_none", "land_stress_off"])
def test_ocean_surface_auto_on_exactly_where_true_is_accepted(kw, want):
    """AUTO (None, the default) resolves True exactly where an explicit True
    passes validate_strict and False for each of the three ineligible
    conditions; AUTO itself always validates; explicit True/False win."""
    from legoesm.driver.config import (
        ExperimentConfig, resolve_ocean_flux_on_ocean_surface as res)
    assert ExperimentConfig().ocean_flux_on_ocean_surface is None
    cfg = _eligible_cfg(**kw)
    assert cfg.ocean_flux_on_ocean_surface is None
    cfg.validate_strict()
    assert res(cfg) is want
    cfg._replace(ocean_flux_on_ocean_surface=res(cfg)).validate_strict()
    explicit_true = cfg._replace(ocean_flux_on_ocean_surface=True)
    if want:
        explicit_true.validate_strict()
    else:
        with pytest.raises(ValueError, match="ocean_flux_on_ocean_surface"):
            explicit_true.validate_strict()
    assert res(explicit_true) is True
    assert res(cfg._replace(ocean_flux_on_ocean_surface=False)) is False


@pytest.mark.parametrize("kw,want", [
    (dict(), True), (dict(land_stress_from_land=False), False),
    (dict(ocean_flux_on_ocean_surface=False), False),
])
def test_ocean_surface_auto_resolved_into_driver_config(kw, want):
    """ModelDriver setup writes the RESOLVED boolean into its config and the
    input-config snapshot (what the manifest and a replay record)."""
    from legoesm.driver.model_driver import ModelDriver
    d = ModelDriver(_eligible_cfg(**kw))
    d._resolve_ocean_flux_surface()
    assert d.config.ocean_flux_on_ocean_surface is want
    assert d._input_config.ocean_flux_on_ocean_surface is want


def test_ocean_surface_truthy_non_bool_is_still_validated():
    """A truthy non-boolean (a YAML-quoted "true") is checked like True."""
    with pytest.raises(ValueError, match="radiation='none'"):
        _eligible_cfg(radiation="none",
                      ocean_flux_on_ocean_surface="true").validate_strict()
@pytest.mark.parametrize("kw,why", [
    (dict(), None),
    (dict(land_surface_scheme="simple_seb", land_params_refresh=False), None),
    (dict(use_multilayer_land=False, land_beta_soil=False),
     "use_multilayer_land"),
    (dict(land_beta_soil=False), "land_beta_soil"),
    (dict(turbulence="ysu"), "turbulence"),
    (dict(radiation="none"), "radiation='none'"),
    (dict(land_stress_from_land=False), "land model's stress"),
    (dict(land_surface_scheme="clm_ml"), "land model's stress"),
])
def test_ocean_surface_auto_resolution_per_predicate(kw, why):
    """Oracle audit row 56: the default (None) is AUTO -- ON exactly where the
    explicit True is accepted, OFF (and accepted) for each failing predicate;
    explicit False always resolves off."""
    from legoesm.driver.config import (
        ExperimentConfig, ocean_flux_surface_eligibility,
        resolve_ocean_flux_on_ocean_surface,
    )
    assert ExperimentConfig._field_defaults["ocean_flux_on_ocean_surface"] is None
    cfg = _eligible_cfg(**kw)
    assert cfg.ocean_flux_on_ocean_surface is None
    ok, reason = ocean_flux_surface_eligibility(cfg)
    assert ok is (why is None), reason
    assert resolve_ocean_flux_on_ocean_surface(cfg) is ok
    assert resolve_ocean_flux_on_ocean_surface(
        cfg._replace(ocean_flux_on_ocean_surface=False)) is False
    if why is None:
        cfg._replace(ocean_flux_on_ocean_surface=True).validate_strict()
    else:
        assert why in reason
        with pytest.raises(ValueError, match="ocean_flux_on_ocean_surface=True"):
            cfg._replace(ocean_flux_on_ocean_surface=True).validate_strict()


def test_ocean_surface_auto_off_off_the_mpas_lane():
    from legoesm.driver.config import resolve_ocean_flux_on_ocean_surface
    cfg = _cdgrid_cfg()
    assert resolve_ocean_flux_on_ocean_surface(cfg) is False
    cfg.validate_strict()


def test_ocean_surface_flag_refused_off_the_mpas_lane():
    with pytest.raises(ValueError, match="not the MPAS lane"):
        _cdgrid_cfg(ocean_flux_on_ocean_surface=True).validate_strict()


# Composable-physics P1: what the PhysicsPipeline (cd-grid / lat-lon) and the
# spectral lane would silently drop is refused by name (opt-ins) or warned
# loudly (drops a default config already makes).
def _strict_msgs(cfg, caplog):
    """(error text, logged-warning text) from validate_strict."""
    caplog.clear()
    err = ""
    try:
        cfg.validate_strict()
    except ValueError as e:
        err = str(e)
    return err, caplog.text


@pytest.mark.parametrize("kw, match, refused", [
    (dict(cloud_vertical_overlap_optics="mcica"), "McICA", True),
    (dict(cloud_vertical_overlap_optics="max_random"), "McICA", True),
    (dict(convection="zhang_mcfarlane"), "momentum transport", False),
    (dict(convection="bechtold", bechtold_enable_cmt=True),
     "bechtold_enable_cmt=false", True),
    (dict(convection="emanuel", emanuel_enable_cmt=True),
     "emanuel_enable_cmt=false", True),
    (dict(turbulence="clubb", clubb_prognostic=True), "CLUBB-moment slot", True),
    (dict(convection="bechtold"), "bechtold_enable_cmt=false", False),
    (dict(use_multilayer_land=True), "land_params_refresh=True is inert",
     False),
])
def test_pipeline_silent_drops_refused_or_warned(kw, match, refused, caplog):
    import re
    from legoesm.driver.config import DycoreConfig, GridConfig
    latlon = _cdgrid_cfg(**kw)._replace(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=8),
        dycore=DycoreConfig(dt=600.0, discretization="latlon_cgrid"))
    zm = kw.get("convection") == "zhang_mcfarlane"
    for cfg in (_cdgrid_cfg(**kw), latlon):
        err, warn = _strict_msgs(cfg, caplog)
        assert bool(re.search(match, err)) == refused, err
        # ZM now supplies CMT. Only the lat-lon wind lift lacks heating.
        expect_warning = cfg is latlon if zm else not refused
        assert bool(re.search(match, warn)) == expect_warning, warn
    if zm:
        err, _ = _strict_msgs(latlon._replace(enable_latlon_spmd=True), caplog)
        assert "lagged PBL height" in err
    # Controls: none of these pipeline messages fire on the column loop (MPAS,
    # FV3-duo column lane) or spectral (spectral's own multilayer refusal is
    # tested below).
    duo = _cdgrid_cfg(**kw)._replace(dycore=DycoreConfig(
        dt=600.0, discretization="fv3_duo", column_lane=True))
    assert duo.column_loop_lane
    spectral = _cdgrid_cfg(**kw)._replace(
        dycore=DycoreConfig(dt=600.0, discretization="spectral"))
    for cfg in (_mpas_cfg(**kw), duo, spectral):
        assert not re.search(match, " ".join(_strict_msgs(cfg, caplog)))


def test_pipeline_cmt_off_not_flagged(caplog):
    err, warn = _strict_msgs(
        _cdgrid_cfg(convection="bechtold", bechtold_enable_cmt=False), caplog)
    assert "momentum transport" not in err + warn
    # WRF Tiedtke: the pipeline applies its cumulus friction (vote V15)
    err, warn = _strict_msgs(_cdgrid_cfg(convection="tiedtke"), caplog)
    assert "momentum transport" not in err + warn
    for kw in (dict(), dict(emanuel_enable_cmt=False)):
        err, warn = _strict_msgs(_cdgrid_cfg(convection="emanuel", **kw), caplog)
        assert "momentum transport" not in err + warn


@pytest.mark.parametrize("scheme, refused", [
    ("kuo", True), ("kain_fritsch", True), ("tiedtke", None), ("bechtold", False),
])
def test_column_lane_convection_without_its_grid_operator(scheme, refused, caplog):
    """F23/F24 (review 2026-10-10, majority vote): the column-loop meshes have
    no moisture-convergence / resolved-w operator.  Kuo (source) and
    Kain-Fritsch (trigger) are refused there; Tiedtke / Bechtold close on their
    saturation proxy and are named.  WRF Tiedtke (None) reads neither: its
    omega comes from the column lane's own continuity, so neither message
    fires for it.  The lat-lon / cube pipeline has the operators, so neither
    message fires there (control)."""
    from legoesm.driver.config import DycoreConfig
    duo = _cdgrid_cfg(convection=scheme)._replace(dycore=DycoreConfig(
        dt=600.0, discretization="fv3_duo", column_lane=True))
    for cfg in (_mpas_cfg(convection=scheme), duo):
        err, warn = _strict_msgs(cfg, caplog)
        assert ("reads a grid operator" in err) == bool(refused), err
        assert ("saturation proxy" in warn) == (refused is False), warn
    err, warn = _strict_msgs(_cdgrid_cfg(convection=scheme), caplog)
    assert "reads a grid operator" not in err and "saturation proxy" not in warn


def test_spectral_multilayer_land_refused():
    from legoesm.driver.config import DycoreConfig
    cfg = _cdgrid_cfg(use_multilayer_land=True)._replace(
        dycore=DycoreConfig(dt=600.0, discretization="spectral"))
    with pytest.raises(ValueError, match="never stepped on the spectral lane"):
        cfg.validate_strict()


# ---------------------------------------------------------------------------
# Prescribed land (land_prescribed_channels): the hand-off the driver builds
# from the climatology file -- T_sfc blended with the file's skin over the
# land fraction, the file's latent heat + its water hfls / L_v(ts) and, for
# "ts_fluxes", its sensible heat.  Fluxes positive UPWARD (into the air).
# ---------------------------------------------------------------------------
_TS_FILE = 300.0          # prescribed land skin [K] (air at 290 K)
_SH_FILE = -25.0          # file sensible heat [W/m2], downward (ice-sheet-like)
_LH_FILE = 60.0           # file latent heat [W/m2], upward


def _presc_forcing(ncell, f_land, mode, T_sea=290.0):
    """What the driver hands the turbulence in ``mode`` (see the run loop)."""
    from legoesm.thermo import latent_heat_vaporization
    fl = jnp.asarray(f_land)
    ts = jnp.full((ncell,), _TS_FILE)
    f = {"T_sfc": (1.0 - fl) * T_sea + fl * ts}
    if mode in ("ts_lh", "ts_fluxes"):
        f["lhflx_land"] = jnp.full((ncell,), _LH_FILE)
        f["evap_land"] = f["lhflx_land"] / latent_heat_vaporization(ts)
    if mode == "ts_fluxes":
        f["shflx_land"] = jnp.full((ncell,), _SH_FILE)
    return f


def _mixed_f_land(ncell):
    """Cells with f_land exactly 0 (ocean), exactly 1, and in between."""
    f = np.linspace(0.0, 1.0, ncell)
    f[::3] = 0.0
    f[1::3] = 1.0
    return jnp.asarray(f)


@pytest.mark.parametrize("mode", ["ts_lh", "ts_fluxes"])
def test_prescribed_land_flux_sign_magnitude_and_ocean_scope(
        mpas_mesh, sigma_coord, state64, mode):
    """The atmosphere receives the file's flux over the land fraction: the
    surface flux is (1 - f) * bulk + f * file, with the bulk value of the
    blended surface; on f = 1 cells it IS the file's (positive up, unscaled);
    on f = 0 cells nothing changes against a run without the land keys."""
    from legoesm.thermo import latent_heat_vaporization
    ncell = state64.T.data.shape[0]
    f_land = _mixed_f_land(ncell)
    fl = np.asarray(f_land)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    forc = _presc_forcing(ncell, f_land, mode)
    got, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord, forcing=forc))
    bulk, _ = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                         forcing={"T_sfc": forc["T_sfc"]}))
    ev_file = _LH_FILE / float(latent_heat_vaporization(jnp.asarray(_TS_FILE)))
    np.testing.assert_allclose(got["lhflx_sfc"],
                               (1 - fl) * bulk["lhflx_sfc"] + fl * _LH_FILE,
                               rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(got["evap_sfc"],
                               (1 - fl) * bulk["evap_sfc"] + fl * ev_file,
                               rtol=1e-10, atol=1e-16)
    want_sh = (fl * _SH_FILE + (1 - fl) * bulk["shflx_sfc"]
               if mode == "ts_fluxes" else bulk["shflx_sfc"])
    np.testing.assert_allclose(got["shflx_sfc"], want_sh, rtol=1e-10, atol=1e-10)
    land1 = fl == 1.0
    np.testing.assert_allclose(got["lhflx_sfc"][land1], _LH_FILE, rtol=1e-12)
    if mode == "ts_fluxes":
        np.testing.assert_allclose(got["shflx_sfc"][land1], _SH_FILE, rtol=1e-12)
        # the bulk value there is far from the file's downward flux, so the
        # check above discriminates (handed value is the file's, not bulk's)
        assert (bulk["shflx_sfc"][land1] - _SH_FILE > 10.0).all()
    ocean = fl == 0.0
    for k in got:
        np.testing.assert_allclose(got[k][ocean], bulk[k][ocean], rtol=1e-12,
                                   atol=0, err_msg=k)
    # non-vacuous: the land cells really differ from the bulk
    assert np.abs(got["lhflx_sfc"][land1] - bulk["lhflx_sfc"][land1]).min() > 1.0


@pytest.mark.parametrize("mode", ["ts_lh", "ts_fluxes"])
def test_prescribed_land_column_water_closes_on_the_handed_flux(
        mpas_mesh, sigma_coord, state64, mode):
    """Water budget at the surface: the column vapour gain is exactly the
    surface water flux the boundary layer was handed (round-off), and on
    pure-land cells that flux is the file's hfls / L_v(ts) -- the latent
    energy the file prescribes enters as that water, no more, no less."""
    from legoesm.thermo import latent_heat_vaporization
    ncell = state64.T.data.shape[0]
    f_land = _mixed_f_land(ncell)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    out = fn(state64, mpas_mesh, sigma_coord,
             forcing=_presc_forcing(ncell, f_land, mode))
    fl_, t = _fluxes(out)
    p_s = jnp.asarray(state64.p_s.data).reshape(-1)
    m = np.diff(np.asarray(sigma_coord.pressure_at_half(p_s)), axis=-1) / constants.g
    dW = np.sum(m * np.asarray(t.tracer_tendencies["q_v"]), axis=1)
    np.testing.assert_allclose(dW, fl_["evap_sfc"], rtol=1e-9, atol=1e-15)
    land1 = np.asarray(f_land) == 1.0
    L = float(latent_heat_vaporization(jnp.asarray(_TS_FILE)))
    np.testing.assert_allclose(fl_["evap_sfc"][land1] * L, _LH_FILE, rtol=1e-12)


@pytest.mark.parametrize("mode", ["ts_lh", "ts_fluxes"])
def test_prescribed_land_gradient_flows(mpas_mesh, sigma_coord, state64, mode):
    """With the feature on the boundary-layer heating is differentiable in
    the prescribed skin temperature and the prescribed latent heat (finite,
    non-zero), and matches finite differences."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.2, 0.9, ncell))
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    base = _presc_forcing(ncell, f_land, mode)

    def loss(ts, lh):
        f = dict(base, T_sfc=(1.0 - f_land) * 290.0 + f_land * ts,
                 lhflx_land=lh)
        out = fn(state64, mpas_mesh, sigma_coord, forcing=f)
        out = out[0] if isinstance(out, tuple) else out
        return (jnp.sum(out.dT_dt.data[:, -1] ** 2)
                + jnp.sum(out.lhflx_sfc.data) * 1e-6)

    args = (jnp.full((ncell,), _TS_FILE), jnp.full((ncell,), _LH_FILE))
    g = jax.grad(loss, argnums=(0, 1))(*args)
    for x in g:
        x = np.asarray(x)
        assert np.isfinite(x).all() and np.abs(x).max() > 0.0
    check_grads(loss, args, order=1, modes=["rev"], rtol=1e-5)


def test_prescribed_lh_only_refused_with_the_ocean_surface_key(
        mpas_mesh, sigma_coord, state64):
    """Latent-only land heat takes the land sensible heat from the bulk call;
    with T_sfc_ocean that call is on the OCEAN surface -- refused."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.full((ncell,), 0.5)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    f = dict(_presc_forcing(ncell, f_land, "ts_lh"),
             T_sfc_ocean=jnp.full((ncell,), 290.0))
    with pytest.raises(ValueError, match="T_sfc_ocean"):
        fn(state64, mpas_mesh, sigma_coord, forcing=f)


# ---------------------------------------------------------------------------
# land_prescribed_ice_sheet_bulk_sensible: land-tile-law sensible heat on a
# static share of the land fraction, the handed-over flux on the rest
# ---------------------------------------------------------------------------
_Z0_SNOW = 0.0024      # the config default (CLM5 snow roughness) [m]


def _strict_errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return [str(e)]
    return []


def _production_tc():
    tc = TurbulenceConfig(scheme="louis")
    return tc._replace(louis=tc.louis._replace(
        surface=tc.louis.surface._replace(bulk_scheme="large_yeager_cesm")))


def _land_law_tc(tc, z0):
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        land_tile_surface_cfg)
    return tc._replace(louis=tc.louis._replace(
        surface=land_tile_surface_cfg(tc.louis.surface, z0)))


def _sheet_keys(w, z0=_Z0_SNOW):
    return {"shflx_land_bulk_weight": w, "shflx_land_bulk_z0": jnp.asarray(z0),
            "T_sfc_glacier": jnp.full_like(w, 300.0)}


def _bulk_weight_runs(mpas_mesh, sigma_coord, state64, w):
    """presc: the file's flux on all land; ocean / land: the bulk sensible heat
    of the run's (ocean) law and of the land-tile law at the snow roughness,
    each from a latent-only ("ts_lh") run whose ONLY law it is; got: the
    option."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.2, 1.0, ncell))
    tc = _production_tc()
    fn = _make_mpas_turbulence(tc, 300.0, f_land=f_land)
    fn_land = _make_mpas_turbulence(_land_law_tc(tc, _Z0_SNOW), 300.0,
                                    f_land=f_land)
    f = _land_forcing(ncell, shflx=-25.0, lhflx=2.0)     # ice-sheet-like
    run = lambda h, g: _fluxes(h(state64, mpas_mesh, sigma_coord, forcing=g))[0]  # noqa: E731
    lh_only = {k: v for k, v in f.items() if k != "shflx_land"}   # "ts_lh"
    return (run(fn, f), run(fn, lh_only), run(fn_land, lh_only),
            run(fn, dict(f, **_sheet_keys(w))), np.asarray(f_land))


def test_ice_sheet_bulk_share_is_the_land_tile_law(mpas_mesh, sigma_coord, state64):
    """On the weighted share of the land fraction the sensible heat is the
    fixed-roughness LAND-tile law against the skin temperature -- not the
    run's ocean law -- and the file's flux on the rest; weight 0 is the file's
    flux everywhere (only ice-sheet cells change).  Latent heat and water are
    untouched.  Sign: positive upward throughout."""
    ncell = state64.T.data.shape[0]
    for w in (jnp.zeros((ncell,)), jnp.ones((ncell,)),
              jnp.asarray(np.linspace(0.0, 1.0, ncell))):
        presc, ocean, land, got, fl = _bulk_weight_runs(
            mpas_mesh, sigma_coord, state64, w)
        np.testing.assert_allclose(
            got["shflx_sfc"],
            presc["shflx_sfc"] + fl * np.asarray(w) * (land["shflx_sfc"] + 25.0),
            rtol=1e-11, atol=1e-11)
        for k in ("lhflx_sfc", "evap_sfc"):
            np.testing.assert_allclose(got[k], presc[k], rtol=1e-12, atol=1e-14)
    # w = linspace: not the ocean law's value on that share (non-vacuous).
    wrong = presc["shflx_sfc"] + fl * np.asarray(w) * (ocean["shflx_sfc"] + 25.0)
    assert np.abs(got["shflx_sfc"] - wrong)[-1] > 1.0      # f_land = w = 1
    assert not np.allclose(land["shflx_sfc"], ocean["shflx_sfc"], rtol=1e-3)
    # w = 0 cells (non-ice-sheet) are exactly the file's flux
    w0 = np.asarray(jnp.asarray(np.linspace(0.0, 1.0, ncell))) == 0.0
    np.testing.assert_allclose(got["shflx_sfc"][w0], presc["shflx_sfc"][w0],
                               rtol=1e-12)


def test_ice_sheet_land_law_exchanges_more_than_ocean_law_in_stable_air():
    """A stable ice-sheet column near ERA5's state (air 1.4 K warmer than the
    surface, 10 m/s, lowest level 52 m up as on the 32-level AMIP grid): the
    land-tile law at the snow roughness carries at least twice the downward
    sensible heat of the CESM open-ocean law (campaign branch, 2026-11-15:
    -13.0 against -5.3 W/m2).  NOT true in stronger stability under the
    linear Dyer stable function this law inherits (3.5 K, 6 m/s: -1.1 against
    -1.8; the non-linear stable functions give -3.3 to -5.7 there)."""
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        land_tile_surface_cfg, surface_fluxes_at_lowest_level)
    ocean_cfg = _production_tc().louis.surface
    assert ocean_cfg.z_ref_model_level is True
    z = jnp.asarray([52.0])
    args = (jnp.asarray([10.0]), jnp.asarray([0.0]),
            jnp.asarray([241.4]) - constants.g / constants.c_pd * z,
            jnp.asarray([3.0e-4]), jnp.asarray([240.0]), jnp.asarray([2.5e-4]),
            jnp.asarray([0.9]))
    sh_o = float(surface_fluxes_at_lowest_level(*args, ocean_cfg, z)[2][0])
    sh_l = float(surface_fluxes_at_lowest_level(
        *args, land_tile_surface_cfg(ocean_cfg, _Z0_SNOW), z)[2][0])
    assert sh_o < 0.0 and sh_l < 0.0
    assert abs(sh_l) >= 2.0 * abs(sh_o), (sh_o, sh_l)


def test_ice_sheet_bulk_weight_refused_when_inconsistent(
        mpas_mesh, sigma_coord, state64):
    ncell = state64.T.data.shape[0]
    f_land = jnp.full((ncell,), 0.5)
    fn = _make_mpas_turbulence(_production_tc(), 300.0, f_land=f_land)
    w = jnp.ones((ncell,))
    f = _land_forcing(ncell, shflx=-25.0, lhflx=2.0)
    lh_only = {k: v for k, v in f.items() if k != "shflx_land"}
    for g in (dict(lh_only, **_sheet_keys(w)),
              dict({"T_sfc": jnp.full((ncell,), 300.0)}, **_sheet_keys(w))):
        with pytest.raises(ValueError, match="shflx_land_bulk_weight"):
            fn(state64, mpas_mesh, sigma_coord, forcing=g)
    # The weight without its roughness (no fallback to the ocean law), and
    # the roughness without the weight.
    for g in (dict(f, shflx_land_bulk_weight=w),
              dict(f, shflx_land_bulk_z0=jnp.asarray(_Z0_SNOW)),
              {"T_sfc": jnp.full((ncell,), 300.0),
               "shflx_land_bulk_z0": jnp.asarray(_Z0_SNOW)}):
        with pytest.raises(ValueError, match="shflx_land_bulk_z0"):
            fn(state64, mpas_mesh, sigma_coord, forcing=g)


def test_ice_sheet_bulk_weight_gradient(mpas_mesh, sigma_coord, state64):
    """The surface sensible heat is differentiable in the handed flux and in
    the skin temperature through the land-tile-law share (finite, non-zero)."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.full((ncell,), 1.0)
    fn = _make_mpas_turbulence(_production_tc(), 300.0, f_land=f_land)
    f = dict(_land_forcing(ncell, shflx=-25.0, lhflx=2.0),
             **_sheet_keys(jnp.full((ncell,), 0.5)))

    def loss(T_skin, sh):
        out = fn(state64, mpas_mesh, sigma_coord,
                 forcing=dict(f, T_sfc=T_skin, T_sfc_glacier=T_skin, shflx_land=sh))
        out = out[0] if isinstance(out, tuple) else out
        return jnp.sum(out.shflx_sfc.data)

    args = (jnp.full((ncell,), 300.0), jnp.full((ncell,), -25.0))
    g = jax.grad(loss, argnums=(0, 1))(*args)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert (np.asarray(g[0]) > 0.0).all()                 # warmer skin, more upward heat
    np.testing.assert_allclose(np.asarray(g[1]), 0.5, rtol=1e-10)
    check_grads(loss, args, order=1, modes=["rev"], rtol=1e-5)


# ---------------------------------------------------------------------------
# validate_strict: the prescribed-land selection
# ---------------------------------------------------------------------------
def _presc_cfg(**kw):
    kw.setdefault("land_prescribed_channels", "ts_fluxes")
    kw.setdefault("land_prescribed_flux_file", "land_fluxes.nc")
    kw.setdefault("surfdata_path", "surfdata.nc")
    kw.setdefault("land_prescribed_z0_m", 0.1)
    kw.setdefault("land_beta", 0.6)
    return _mpas_cfg(**kw)


def _presc_errs(cfg):
    return "\n".join(e for e in _strict_errors(cfg) if "prescribed" in e)


def test_prescribed_land_default_off_and_accepted_where_valid():
    from legoesm.driver.config import (
        ExperimentConfig, resolve_land_prescribed_ice_sheet_bulk_sensible)
    d = ExperimentConfig()
    assert d.land_prescribed_channels == "off"
    assert d.land_prescribed_flux_file == ""
    assert d.land_prescribed_ice_sheet_bulk_sensible is None
    assert resolve_land_prescribed_ice_sheet_bulk_sensible(d) is False
    assert d.land_prescribed_ice_sheet_z0_m == _Z0_SNOW
    assert _presc_errs(_mpas_cfg()) == ""
    for mode in ("ts", "ts_lh", "ts_fluxes"):
        assert _presc_errs(_presc_cfg(land_prescribed_channels=mode)) == "", mode


@pytest.mark.parametrize("kw, match", [
    (dict(land_prescribed_channels="fluxes"), "expected one of"),
    pytest.param(dict(land_prescribed_channels="ts_lh", ocean_flux_on_ocean_surface=True),
                 "latent-only", id="latent-only-ocean-anchor"),
    (dict(land_prescribed_flux_file=""), "needs land_prescribed_flux_file"),
    (dict(land_prescribed_channels="off"), "silently unread"),
    (dict(use_multilayer_land=True), "replaces the land model"),
    (dict(slab_land_active=True), "replaces the land model"),
    (dict(land_beta_soil=True), "no soil"),
    (dict(topography="flat"), "needs a land fraction"),
    (dict(turbulence="ysu"), "takes no injected surface flux"),
    (dict(land_prescribed_ice_sheet_z0_m=0.0), "positive roughness"),
    (dict(land_prescribed_ice_sheet_z0_m=float("nan")), "positive roughness"),
    (dict(land_prescribed_channels="ts_lh",
          land_prescribed_ice_sheet_bulk_sensible=True), "only land_prescribed"),
    (dict(land_prescribed_channels="off", land_prescribed_flux_file="",
          land_prescribed_ice_sheet_bulk_sensible=True), "needs prescribed"),
])
def test_prescribed_land_refused_where_invalid(kw, match):
    assert match in _presc_errs(_presc_cfg(**kw))


def test_prescribed_land_refused_off_the_mpas_lane():
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=4, nlev=8),
        dycore=DycoreConfig(dt=600.0), topography="elevation.nc",
        land_prescribed_channels="ts", land_prescribed_flux_file="f.nc")
    assert "MPAS lane only" in _presc_errs(cfg)


def test_prescribed_land_ice_sheet_auto_resolution():
    """Auto = on exactly with 'ts_fluxes' (the tested campaign setting); the
    surfdata requirement only binds when it resolves on."""
    from legoesm.driver.config import (
        resolve_land_prescribed_ice_sheet_bulk_sensible as res)
    assert res(_presc_cfg()) is False
    assert res(_presc_cfg(land_prescribed_ice_sheet_bulk_sensible=True)) is True
    assert res(_presc_cfg(land_prescribed_channels="ts_lh")) is False
    assert res(_presc_cfg(land_prescribed_channels="ts")) is False
    assert res(_presc_cfg(land_prescribed_ice_sheet_bulk_sensible=False)) is False
    off = _presc_cfg(land_prescribed_ice_sheet_bulk_sensible=False,
                     surfdata_path="")
    assert _presc_errs(off) == ""


def test_prescribed_land_ice_sheet_needs_the_surfdata_glacier_map():
    """An empty surfdata_path is refused where the mask is built (setup),
    before any surface data is touched."""
    from legoesm.driver.model_driver import ModelDriver
    with pytest.raises(ValueError, match="glacier map"):
        ModelDriver._surfdata_glacier_mask(object(), "")


# ---------------------------------------------------------------------------
# Ice / open-water turbulent split (sea_ice_flux_split, #2573)
# ---------------------------------------------------------------------------

_T_ICE = 255.0       # cold ice skin under 290 K air [K]
_SH_LAND = 40.0      # land sensible heat in _land_forcing [W/m2]


def _split_forcing(ncell, f_land, sic, *, T_ice=_T_ICE, split=True):
    """Ocean-surface forcing whose non-land anchor is the sic blend of the
    ice skin and the SST; ``split`` adds the tile keys."""
    T_ice = jnp.full((ncell,), T_ice)
    T_w = jnp.full((ncell,), _T_OCEAN)
    f = _ocean_sfc_forcing(ncell, f_land)
    f["T_sfc_ocean"] = sic * T_ice + (1.0 - sic) * T_w
    if split:
        f.update(sea_ice_frac=sic, T_sfc_ice=T_ice, T_sfc_water=T_w)
    return f


def _split_setup(state64):
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    sic = jnp.asarray(np.linspace(0.8, 0.2, ncell))
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=f_land)
    return ncell, f_land, sic, fn


def _one_surface(fn, state64, mesh, sigma, ncell, f_land, T):
    """A run whose whole non-land surface is at ``T`` (no split)."""
    f = _ocean_sfc_forcing(ncell, f_land)
    f["T_sfc_ocean"] = jnp.full((ncell,), T)
    return _fluxes(fn(state64, mesh, sigma, forcing=f))


def test_ice_split_closure_and_exchanged_flux(mpas_mesh, sigma_coord, state64):
    """RULE 0 closure, per grid cell: the heat and water the atmosphere
    receives = land + ice area x ice tile + open-water area x water tile, with
    each tile the flux of a run whose only non-land surface IS that tile.  The
    ice-tile SH/LH exported for the ice skin is that same ice term (same value,
    same sign at both ends).  Fails without the split: no ice export, and the
    blended surface gives a different total (nonlinear exchange law)."""
    ncell, f_land, sic, fn = _split_setup(state64)
    fl, s = np.asarray(f_land), np.asarray(sic)
    on, t_on = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                          forcing=_split_forcing(ncell, f_land, sic)))
    ice, _ = _one_surface(fn, state64, mpas_mesh, sigma_coord, ncell,
                          f_land, _T_ICE)
    wat, _ = _one_surface(fn, state64, mpas_mesh, sigma_coord, ncell,
                          f_land, _T_OCEAN)
    for k in on:
        np.testing.assert_allclose(on[k], s * ice[k] + (1.0 - s) * wat[k],
                                   rtol=1e-12, atol=0, err_msg=k)
    land = {"shflx_sfc": _SH_LAND, "lhflx_sfc": 90.0,
            "evap_sfc": 90.0 / constants.L_v}
    tile = {k: (v - fl * land[k]) / (1.0 - fl) for k, v in ice.items()}
    wtile = {k: (v - fl * land[k]) / (1.0 - fl) for k, v in wat.items()}
    sh_i = np.asarray(t_on.shflx_ice.data)
    lh_i = np.asarray(t_on.lhflx_ice.data)
    np.testing.assert_allclose(sh_i, tile["shflx_sfc"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(lh_i, tile["lhflx_sfc"], rtol=1e-12, atol=0)
    # in - out - d(storage) = 0 with no storage in the exchange itself.
    for k, ice_k in (("shflx_sfc", sh_i), ("lhflx_sfc", lh_i)):
        resid = (on[k] - fl * land[k] - (1.0 - fl) * s * ice_k
                 - (1.0 - fl) * (1.0 - s) * wtile[k])
        np.testing.assert_allclose(resid, 0.0, atol=1e-10 * np.abs(on[k]).max())
    # Sign: the cold ice skin is HEATED by the 290 K air (downward sensible,
    # negative upward), the warm open water heats the air.
    assert (sh_i < 0.0).all() and (wtile["shflx_sfc"] > 0.0).all()
    off, t_off = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                            forcing=_split_forcing(ncell, f_land, sic,
                                                   split=False)))
    assert getattr(t_off, "shflx_ice", None) is None
    # Latent heat: the humidity law is nonlinear in T, so the blended surface
    # gives a different total (sensible can coincide under a linear law).
    assert not np.allclose(off["lhflx_sfc"], on["lhflx_sfc"], rtol=1e-6)


@pytest.mark.parametrize("cover,T_ref", [(0.0, _T_OCEAN), (1.0, _T_ICE)])
def test_ice_split_end_members(mpas_mesh, sigma_coord, state64, cover, T_ref):
    """No ice: the open-water run; full ice: the ice run (fluxes and the
    column tendencies)."""
    ncell, f_land, _, fn = _split_setup(state64)
    sic = jnp.full((ncell,), cover)
    on, t_on = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                          forcing=_split_forcing(ncell, f_land, sic)))
    ref, t_ref = _one_surface(fn, state64, mpas_mesh, sigma_coord, ncell,
                              f_land, T_ref)
    for k in on:
        np.testing.assert_allclose(on[k], ref[k], rtol=1e-12, atol=0,
                                   err_msg=k)
    np.testing.assert_allclose(np.asarray(t_on.dT_dt.data),
                               np.asarray(t_ref.dT_dt.data), rtol=1e-12,
                               atol=0)
    np.testing.assert_allclose(np.asarray(t_on.du_dt.data),
                               np.asarray(t_ref.du_dt.data), rtol=1e-12,
                               atol=0)


def test_ice_split_gradient(mpas_mesh, sigma_coord, state64):
    ncell, f_land, sic, fn = _split_setup(state64)
    base = _split_forcing(ncell, f_land, sic)

    def loss(T_ice):
        out = fn(state64, mpas_mesh, sigma_coord,
                 forcing=dict(base, T_sfc_ice=T_ice))
        out = out[0] if isinstance(out, tuple) else out
        return (jnp.sum(out.dT_dt.data[:, -1] ** 2)
                + jnp.sum(out.shflx_ice.data))

    from jax.test_util import check_grads
    check_grads(loss, (base["T_sfc_ice"],), order=1, modes=["rev"],
                rtol=1e-5)
    g = np.asarray(jax.grad(loss)(base["T_sfc_ice"]))
    assert np.isfinite(g).all() and np.abs(g).max() > 0


def test_ice_split_refusals(mpas_mesh, sigma_coord, state64):
    ncell, f_land, sic, fn = _split_setup(state64)
    f = _split_forcing(ncell, f_land, sic)
    with pytest.raises(ValueError, match="missing"):
        fn(state64, mpas_mesh, sigma_coord,
           forcing={k: v for k, v in f.items() if k != "T_sfc_water"})
    with pytest.raises(ValueError, match="T_sfc_ocean"):
        fn(state64, mpas_mesh, sigma_coord,
           forcing={k: v for k, v in f.items() if k != "T_sfc_ocean"})
    with pytest.raises(ValueError, match="handback"):
        fn(state64, mpas_mesh, sigma_coord,
           forcing=dict(f, shflx_hb=jnp.zeros((ncell,))))
    no_land = {k: f[k] for k in ("T_sfc", "sea_ice_frac", "T_sfc_ice",
                                 "T_sfc_water")}
    with pytest.raises(ValueError, match="sea_ice_frac"):
        fn(state64, mpas_mesh, sigma_coord, forcing=no_land)


# ---------------------------------------------------------------------------
# The ice tile's own law (sea_ice_tile_law="tiled", #1320 stage 2)
# ---------------------------------------------------------------------------

def _louis_surface(**kw):
    tc = TurbulenceConfig(scheme="louis")
    return tc._replace(louis=tc.louis._replace(
        surface=tc.louis.surface._replace(**kw)))


def _tiled_law_fn(f_land, law="tiled", ocean_scheme="constant"):
    return _make_mpas_turbulence(
        _louis_surface(sea_ice_tile_law=law, bulk_scheme=ocean_scheme),
        300.0, f_land=f_land)


# large_yeager_cesm: the production ocean law, whose charged latent heat
# differs from the constant ice law's, so a wrong water inverse is caught.
@pytest.mark.parametrize("ocean_scheme", ["constant", "large_yeager_cesm"])
def test_ice_tile_law_closure_and_exchanged_flux(mpas_mesh, sigma_coord,
                                                 state64, ocean_scheme):
    """RULE 0 with the ice tile on its own law: atmosphere heat and water =
    land + ice area x exported ice tile + water area x water tile (the water
    tile unchanged: the ocean-law run at the SST); the ice tile's water is its
    latent heat over the latent heat ITS law charged; and the ice tile is the
    tiled surface's ice law (sensible heat and stress equal a run whose whole
    non-land surface is the ice skin under the one owner's ice config).
    Fails with the ice law reverted to the ocean law (exported SH differs)."""
    from legoesm.driver.physics_pipeline import tiled_surface_tile_configs
    from legoesm.thermo import charged_latent_heat
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    sic = jnp.asarray(np.linspace(0.8, 0.2, ncell))
    fl, s = np.asarray(f_land), np.asarray(sic)
    fn = _tiled_law_fn(f_land, ocean_scheme=ocean_scheme)
    on, t_on = _fluxes(fn(state64, mpas_mesh, sigma_coord,
                          forcing=_split_forcing(ncell, f_land, sic)))
    ocean_tc = _louis_surface(bulk_scheme=ocean_scheme)
    ocean_fn = _make_mpas_turbulence(ocean_tc, 300.0, f_land=f_land)
    wat, _ = _one_surface(ocean_fn, state64, mpas_mesh, sigma_coord, ncell,
                          f_land, _T_OCEAN)
    land = {"shflx_sfc": _SH_LAND, "lhflx_sfc": 90.0,
            "evap_sfc": 90.0 / constants.L_v}
    wtile = {k: (v - fl * land[k]) / (1.0 - fl) for k, v in wat.items()}
    sh_i = np.asarray(t_on.shflx_ice.data)
    lh_i = np.asarray(t_on.lhflx_ice.data)
    ev_i = lh_i / np.asarray(charged_latent_heat(
        "constant", jnp.full((ncell,), _T_ICE)))
    for k, ice_k in (("shflx_sfc", sh_i), ("lhflx_sfc", lh_i),
                     ("evap_sfc", ev_i)):
        resid = (on[k] - fl * land[k] - (1.0 - fl) * s * ice_k
                 - (1.0 - fl) * (1.0 - s) * wtile[k])
        np.testing.assert_allclose(resid, 0.0, rtol=0,
                                   atol=1e-12 * np.abs(on[k]).max(),
                                   err_msg=k)
    # The ice law is the one owner's ice config (sensible heat: no humidity).
    tc = ocean_tc
    ice_cfg = tiled_surface_tile_configs(tc.louis.surface, None)[1]
    ice_fn = _make_mpas_turbulence(
        tc._replace(louis=tc.louis._replace(surface=ice_cfg)), 300.0,
        f_land=f_land)
    ice, _ = _one_surface(ice_fn, state64, mpas_mesh, sigma_coord, ncell,
                          f_land, _T_ICE)
    np.testing.assert_allclose(
        sh_i, (ice["shflx_sfc"] - fl * _SH_LAND) / (1.0 - fl),
        rtol=1e-12, atol=0)
    # Differs from the ocean law the split shipped with.
    _, t_oc = _fluxes(ocean_fn(state64, mpas_mesh, sigma_coord,
                               forcing=_split_forcing(ncell, f_land, sic)))
    assert not np.allclose(np.asarray(t_oc.lhflx_ice.data), lh_i, rtol=1e-6)


@pytest.mark.parametrize("law", ["tiled", "ice_most", "cice"])
def test_ice_tile_law_gradient(mpas_mesh, sigma_coord, state64, law):
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    sic = jnp.asarray(np.linspace(0.8, 0.2, ncell))
    fn = _tiled_law_fn(f_land, law=law)
    base = _split_forcing(ncell, f_land, sic)

    def loss(T_ice):
        out = fn(state64, mpas_mesh, sigma_coord,
                 forcing=dict(base, T_sfc_ice=T_ice))
        out = out[0] if isinstance(out, tuple) else out
        return (jnp.sum(out.dT_dt.data[:, -1] ** 2)
                + jnp.sum(out.lhflx_ice.data))

    from jax.test_util import check_grads
    check_grads(loss, (base["T_sfc_ice"],), order=1, modes=["rev"],
                rtol=1e-5)
    np.testing.assert_allclose(jax.jit(loss)(base["T_sfc_ice"]),
                               loss(base["T_sfc_ice"]), rtol=1e-12)
    g = np.asarray(jax.grad(loss)(base["T_sfc_ice"]))
    assert np.isfinite(g).all() and np.abs(g).max() > 0


@pytest.mark.parametrize("law", ["tiled", "ice_most", "cice"])
def test_ice_tile_law_refusals(mpas_mesh, sigma_coord, state64, law):
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    sic = jnp.asarray(np.linspace(0.8, 0.2, ncell))
    with pytest.raises(ValueError, match="sea_ice_tile_law"):
        _tiled_law_fn(f_land, law="cise")
    fn = _tiled_law_fn(f_land, law=law)
    with pytest.raises(ValueError, match="silently inert"):
        fn(state64, mpas_mesh, sigma_coord,
           forcing=_split_forcing(ncell, f_land, sic, split=False))
    with pytest.raises(ValueError, match="silently inert"):
        fn(state64, mpas_mesh, sigma_coord)
    cfg = _eligible_cfg(sea_ice_tile_law=law)
    cfg.validate_strict()
    with pytest.raises(ValueError, match="sea_ice_tile_law"):
        cfg._replace(sea_ice_flux_split=False).validate_strict()
    with pytest.raises(ValueError, match="sea_ice_tile_law"):
        _eligible_cfg(sea_ice_tile_law="cise").validate_strict()
    if law in ("ice_most", "cice"):
        for field in ("prescribed_lhflx_w_m2", "prescribed_evap_kg_m2_s"):
            tc = _louis_surface(sea_ice_tile_law=law, **{field: 10.0})
            prescribed_fn = _make_mpas_turbulence(tc, 300.0, f_land=f_land)
            with pytest.raises(ValueError, match="requires computed ice"):
                prescribed_fn(state64, mpas_mesh, sigma_coord,
                    forcing=_split_forcing(ncell, f_land, sic))
    # An override's own "tiled" is the effective law when the experiment is
    # unstated, and is refused the same way where no ice tile is evaluated.
    ov = _louis_surface(sea_ice_tile_law=law)
    with pytest.raises(ValueError, match="sea_ice_tile_law"):
        _eligible_cfg(turbulence="louis", turbulence_override=ov,
                      sea_ice_flux_split=False).validate_strict()


@pytest.mark.parametrize("mode", ["ts", "ts_lh"])
@pytest.mark.parametrize("law", ["tiled", "ice_most", "cice"])
def test_ice_tile_law_runs_with_prescribed_land(mpas_mesh, sigma_coord,
                                                state64, law, mode):
    """Prescribed land without a file sensible heat also evaluates the ice
    tile, so its law must act there, not be refused as inert."""
    ncell = state64.T.data.shape[0]
    f_land = jnp.asarray(np.linspace(0.1, 0.9, ncell))
    sic = jnp.asarray(np.linspace(0.8, 0.2, ncell))
    f = _split_forcing(ncell, f_land, sic)
    f["T_sfc_nonland"] = f.pop("T_sfc_ocean")
    for k in ("shflx_land",) + (("lhflx_land", "evap_land") if mode == "ts" else ()):
        f.pop(k)
    f.update(T_sfc_land=jnp.full(ncell, 285.0),
             prescribed_land_z0_m=jnp.asarray(0.1),
             prescribed_land_phase_width_K=jnp.asarray(1.0))
    sh = {}
    for name in ("ocean", law):
        out = _tiled_law_fn(f_land, law=name, ocean_scheme="large_yeager_cesm")(
            state64, mpas_mesh, sigma_coord, forcing=f)
        sh[name] = np.asarray(_fluxes(out)[1].shflx_ice.data)
    assert np.isfinite(sh[law]).all()
    assert not np.allclose(sh[law], sh["ocean"], rtol=1e-3)


@pytest.mark.parametrize("law", ["tiled", "ice_most", "cice"])
def test_ice_tile_law_reaches_the_mpas_surface_config(law):
    """ExperimentConfig.sea_ice_tile_law -> the surface layer the MPAS bridge
    reads; the default leaves the resolved config untouched."""
    from legoesm.driver.physics_pipeline import turbulence_config_for
    cfg = _eligible_cfg(sea_ice_tile_law=law)
    cfg.validate_strict()
    tc = turbulence_config_for(cfg)
    assert getattr(tc, tc.scheme).surface.sea_ice_tile_law == law
    tc0 = turbulence_config_for(_eligible_cfg())
    assert getattr(tc0, tc0.scheme).surface.sea_ice_tile_law == "ocean"
    # A turbulence override's own law stands when the experiment says
    # nothing, and an explicit experiment "ocean" wins over it.
    ov = _louis_surface(sea_ice_tile_law=law)
    for selection, want in ((None, law), ("ocean", "ocean"),
                            (law, law)):
        tco = turbulence_config_for(_eligible_cfg(
            turbulence="louis", turbulence_override=ov,
            sea_ice_tile_law=selection))
        assert tco.louis.surface.sea_ice_tile_law == want, selection


@pytest.mark.parametrize("kw,want", [
    (dict(), True),
    (dict(ocean_flux_on_ocean_surface=False), False),
    (dict(ice_skin_prognostic=False), False),
    (dict(land_beta_soil=False), False),
], ids=["eligible", "ocean_surface_off", "skin_off", "no_handoff"])
def test_ice_split_auto_on_exactly_where_true_is_accepted(kw, want):
    from legoesm.driver.config import (
        ExperimentConfig, resolve_sea_ice_flux_split as res)
    assert ExperimentConfig().sea_ice_flux_split is None
    cfg = _eligible_cfg(**kw)
    cfg.validate_strict()
    assert res(cfg) is want
    explicit = cfg._replace(sea_ice_flux_split=True)
    if want:
        explicit.validate_strict()
    else:
        with pytest.raises(ValueError, match="sea_ice_flux_split"):
            explicit.validate_strict()
    assert res(cfg._replace(sea_ice_flux_split=False)) is False


@pytest.mark.parametrize("kw,want", [
    (dict(), True), (dict(ocean_flux_on_ocean_surface=False), False),
    (dict(sea_ice_flux_split=False), False),
])
def test_ice_split_auto_resolved_into_driver_config(kw, want):
    from legoesm.driver.model_driver import ModelDriver
    d = ModelDriver(_eligible_cfg(**kw))
    d._resolve_ocean_flux_surface()
    assert d.config.sea_ice_flux_split is want
    assert d._input_config.sea_ice_flux_split is want


def test_ice_skin_is_charged_the_exported_ice_tile_flux():
    """Consumer side of the exchange: the skin advance reads the ice-tile
    SH/LH from the slots the MPAS producers fill (tuple built the producers'
    way), never the cell mean; a missing ice export raises.  The held-physics
    cache keeps the ice fields like every other diagnostic rate."""
    from legoesm.core.state import (
        HydrostaticTendencies, MPAS_SFC_DIAG_EXTRA_KEYS)
    from legoesm.driver.model_driver import ice_skin_turbulent_fluxes
    from legoesm.atmosphere.physics.combined import merge_physics_cache
    from legoesm.core.field import Field

    def fld(v):
        return Field(data=jnp.full((3,), v), name="x", units="W/m^2")
    zero = fld(0.0)
    tend = HydrostaticTendencies(
        du_dt=zero, dv_dt=None, dT_dt=zero, dp_s_dt=zero, dphis_dt=zero,
        shflx_sfc=fld(10.0), lhflx_sfc=fld(20.0),
        shflx_ice=fld(-30.0), lhflx_ice=fld(4.0))
    sd = (None, None, None) + tuple(
        getattr(tend, k, None) for k in MPAS_SFC_DIAG_EXTRA_KEYS)
    sh, lh = ice_skin_turbulent_fluxes(sd, True)
    np.testing.assert_array_equal(np.asarray(sh), -30.0)
    np.testing.assert_array_equal(np.asarray(lh), 4.0)
    sh, lh = ice_skin_turbulent_fluxes(sd, False)
    np.testing.assert_array_equal(np.asarray(sh), 10.0)
    np.testing.assert_array_equal(np.asarray(lh), 20.0)
    no_ice = tend._replace(shflx_ice=None, lhflx_ice=None)
    sd0 = (None, None, None) + tuple(
        getattr(no_ice, k, None) for k in MPAS_SFC_DIAG_EXTRA_KEYS)
    with pytest.raises(RuntimeError, match="ice tile"):
        ice_skin_turbulent_fluxes(sd0, True)
    held = merge_physics_cache(tend, tend._replace(shflx_ice=fld(-7.0)))
    np.testing.assert_array_equal(np.asarray(held.shflx_ice.data), -7.0)


# ---------------------------------------------------------------------------
# Prescribed land, land_prescribed_z0m_from_file: the land fraction's stress
# from the land-tile Monin-Obukhov law at the file's momentum roughness
# (forcing["z0m_land_presc"], ERA5 fsr), momentum only.
# ---------------------------------------------------------------------------
def _z0m_forcing(ncell):
    """Both file fluxes on the prescribed land tile (fixed roughness 0.1 m)."""
    return dict(_land_forcing(ncell, 40.0, 90.0),
                T_sfc_land=jnp.full(ncell, 300.0),
                T_sfc_nonland=jnp.full(ncell, 290.0),
                prescribed_land_z0_m=jnp.asarray(0.1),
                prescribed_land_phase_width_K=jnp.asarray(1.0))


def _z0m_out(fn, st, mesh, sigma, ncell, z0m):
    f = _z0m_forcing(ncell)
    if z0m is not None:
        f["z0m_land_presc"] = jnp.full((ncell,), z0m)
    out = fn(st, mesh, sigma, forcing=f)
    out = out[0] if isinstance(out, tuple) else out
    tau = np.hypot(np.asarray(out.taux_sfc.data), np.asarray(out.tauy_sfc.data))
    return out, tau


def test_presc_z0m_land_stress_follows_the_roughness_heat_untouched(
        mpas_mesh, sigma_coord, mpas_state):
    """All-land columns: the stress grows with the file's roughness and
    equals the fixed-roughness stress at that same 0.1 m; heat and water fluxes are
    exactly those of the run without the key (momentum only).  All-ocean
    columns: the key is never read (identical to the run without it)."""
    st = _windy(mpas_state)
    ncell = st.T.data.shape[0]
    land = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                                 f_land=jnp.ones((ncell,)))
    base, tau_bulk = _z0m_out(land, st, mpas_mesh, sigma_coord, ncell, None)
    taus = []
    for z0 in (1.0e-3, 0.1, 1.0):
        out, tau = _z0m_out(land, st, mpas_mesh, sigma_coord, ncell, z0)
        taus.append(tau)
        for k in ("shflx_sfc", "lhflx_sfc", "evap_sfc"):
            np.testing.assert_allclose(np.asarray(getattr(out, k).data),
                                       np.asarray(getattr(base, k).data),
                                       rtol=1e-12, atol=0, err_msg=k)
    assert (taus[0] < taus[1]).all() and (taus[1] < taus[2]).all()
    np.testing.assert_allclose(taus[1], tau_bulk, rtol=1e-6)
    assert not np.allclose(taus[2], tau_bulk, rtol=1e-3)
    ocean = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                                  f_land=jnp.zeros((ncell,)))
    o0, _ = _z0m_out(ocean, st, mpas_mesh, sigma_coord, ncell, None)
    o1, _ = _z0m_out(ocean, st, mpas_mesh, sigma_coord, ncell, 1.0)
    for k in ("taux_sfc", "tauy_sfc", "du_dt", "dT_dt"):
        np.testing.assert_array_equal(np.asarray(getattr(o1, k).data),
                                      np.asarray(getattr(o0, k).data))


def test_presc_z0m_computed_heat_and_land_skin_stress(
        mpas_mesh, sigma_coord, state64):
    """Sensible heat the tile computes itself ('ts_lh') keeps the fixed
    roughness, and the stress follows the land skin, not the blended one."""
    st = _windy(state64)
    ncell = st.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=jnp.ones((ncell,)))

    def fluxes(**change):
        f = dict(_z0m_forcing(ncell), z0m_land_presc=jnp.full(ncell, 0.4))
        del f["shflx_land"]
        out = fn(st, mpas_mesh, sigma_coord, forcing=dict(f, **change))
        out = out[0] if isinstance(out, tuple) else out
        return (np.asarray(out.shflx_land.data),
                np.hypot(np.asarray(out.taux_land.data), np.asarray(out.tauy_land.data)))

    heat, stress = fluxes()
    heat_rough, stress_rough = fluxes(z0m_land_presc=jnp.full(ncell, 1.0))
    np.testing.assert_array_equal(heat_rough, heat)
    assert (stress_rough > stress).all()
    heat_fixed, stress_fixed = fluxes(prescribed_land_z0_m=jnp.asarray(0.2))
    assert (heat_fixed != heat).all()
    np.testing.assert_array_equal(stress_fixed, stress)
    np.testing.assert_array_equal(fluxes(T_sfc=jnp.full(ncell, 285.0))[1], stress)
    assert (fluxes(T_sfc_land=jnp.full(ncell, 285.0))[1] != stress).any()


def test_presc_z0m_gradient(mpas_mesh, sigma_coord, state64):
    # float64 state: on the fp32 fixture the central differences carry fp32
    # noise (AD-FD error grew as eps shrank, 1.3e-4 -> 5.8e-3 for eps 1e-4 ->
    # 1e-6, while eps 1e-3 agreed to 2e-5).
    st = _windy(state64)
    ncell = st.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=jnp.asarray(np.linspace(0.2, 1.0, ncell)))
    base = _z0m_forcing(ncell)

    def loss(log_z0):
        out = fn(st, mpas_mesh, sigma_coord,
                 forcing=dict(base, z0m_land_presc=jnp.exp(log_z0)))
        out = out[0] if isinstance(out, tuple) else out
        return jnp.sum(out.taux_sfc.data ** 2 + out.tauy_sfc.data ** 2)

    from jax.test_util import check_grads
    x = jnp.full((ncell,), np.log(0.1))
    check_grads(loss, (x,), order=1, modes=["rev"], rtol=1e-5)
    g = np.asarray(jax.grad(loss)(x))
    assert np.isfinite(g).all() and (g > 0).any()


def test_presc_z0m_refusals(mpas_mesh, sigma_coord, mpas_state):
    ncell = mpas_state.T.data.shape[0]
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=jnp.ones((ncell,)))
    with pytest.raises(ValueError, match="both"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=dict(
            _stress_forcing(ncell, 1.0), z0m_land_presc=jnp.full((ncell,), 0.1)))
    with pytest.raises(ValueError, match="needs the prescribed land tile"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=dict(
            _land_forcing(ncell, 40.0, 90.0), z0m_land_presc=jnp.full((ncell,), 0.1)))
    with pytest.raises(ValueError, match="z0m_land_presc"):
        fn(mpas_state, mpas_mesh, sigma_coord, forcing=dict(
            _land_forcing(ncell), z0m_land_presc=jnp.full((ncell,), 0.1)))


@pytest.mark.parametrize("mode,ok", [("ts_fluxes", True), ("ts_lh", True),
                                     ("ts", False), ("off", False)])
def test_presc_z0m_config_selection(mode, ok):
    from legoesm.driver.config import ExperimentConfig
    assert ExperimentConfig().land_prescribed_z0m_from_file is False
    kw = dict(land_prescribed_channels=mode, land_prescribed_z0m_from_file=True)
    if mode == "off":
        kw["land_prescribed_flux_file"] = ""
    errs = [e for e in _strict_errors(_presc_cfg(**kw))
            if "land_prescribed_z0m_from_file" in e]
    assert (errs == []) is ok, errs


def test_presc_z0m_cli_flag_round_trip():
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    p = build_arg_parser()
    off = build_config_from_args(_postprocess_args(
        p.parse_args(["--dataset", "analytical"]), p))
    on = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--land-prescribed-z0m-from-file"]), p))
    assert off.land_prescribed_z0m_from_file is False
    assert on.land_prescribed_z0m_from_file is True


def test_presc_z0m_mixed_vector_and_solver_budget(
        mpas_mesh, sigma_coord, state64, monkeypatch):
    """The computed land law is handed through without a neutral fallback.

    Check both vector components with the Louis solver's rho*dz mass and
    the host pressure mass dp/g, rather than a lowest-level sign proxy.
    """
    from functools import wraps
    from legoesm.atmosphere.physics.turbulence import integration as integ

    shape = state64.T.data.shape
    st = state64._replace(u=state64.T.replace(data=jnp.full(shape, 8.0)),
                          v=state64.T.replace(data=jnp.full(shape, -6.0)))
    ncell = shape[0]
    print("mixed-cell budget columns", ncell, "levels", shape[1])
    f = np.resize(np.array([0.0, 0.25, 0.5, 1.0]), ncell)
    calls, kernels = [], []
    original_surface = integ.surface_fluxes_at_lowest_level
    original_kernel = integ.louis_turbulence

    @wraps(original_surface)
    def surface(*args, **kwargs):
        out = original_surface(*args, **kwargs)
        if args[7].bulk_scheme == "most" and invalid_land:
            out = (jnp.full_like(out[0], jnp.nan),) * 2 + out[2:]
        calls.append((args, out))
        return out

    @wraps(original_kernel)
    def kernel(*args, **kwargs):
        kernels.append((args, kwargs["surface_flux"]))
        return original_kernel(*args, **kwargs)

    monkeypatch.setattr(integ, "surface_fluxes_at_lowest_level", surface)
    monkeypatch.setattr(integ, "louis_turbulence", kernel)
    fn = _make_mpas_turbulence(TurbulenceConfig(scheme="louis"), 300.0,
                               f_land=jnp.asarray(f))
    # One regression: finite closure and invalid-solve propagation must both
    # hold. Restoring the original fallback fails this test as a whole.
    for invalid_land in (False, True):
        calls.clear()
        kernels.clear()
        out, _ = fn(st, mpas_mesh, sigma_coord, forcing=dict(
            _z0m_forcing(ncell), z0m_land_presc=jnp.full(ncell, 0.4)))
        assert len(calls) == 3 and len(kernels) == 1
        ocean, _fixed, land = calls
        args, flux = kernels[0]
        rho = np.asarray(args[10])
        mass = rho * np.abs(np.diff(np.asarray(args[7]), axis=1))
        land_x, land_y = (np.asarray(land[1][i]) for i in (0, 1))
        if invalid_land:
            for component in flux[:2]:
                assert np.isnan(np.asarray(component)[f > 0]).all()
            for got, bulk in zip(flux[:2], ocean[1][:2]):
                np.testing.assert_array_equal(np.asarray(got)[f == 0], np.asarray(bulk)[f == 0])
            return
        want_x = (1 - f) * np.asarray(ocean[1][0]) + f * land_x
        want_y = (1 - f) * np.asarray(ocean[1][1]) + f * land_y
        dp_mass = np.diff(np.asarray(args[5]), axis=1) / constants.g
        for got, want, tendency in zip(flux[:2], (want_x, want_y),
                                        (out.du_dt.data, out.dv_dt.data)):
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)
            residual = np.sum(mass * np.asarray(tendency), axis=1) - want
            print("solver momentum closure max [Pa]", np.max(np.abs(residual)))
            np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1e-12)
            pressure_residual = np.sum(dp_mass * np.asarray(tendency), axis=1) - want
            print("pressure momentum closure max [Pa]", np.max(np.abs(pressure_residual)))
            np.testing.assert_allclose(pressure_residual, 0.0, rtol=0, atol=1e-12)
        # The external ledger's land stress is the one the atmosphere received.
        for exported, want in ((out.taux_land, land_x), (out.tauy_land, land_y)):
            np.testing.assert_array_equal(np.asarray(exported.data)[f > 0], want[f > 0])
        assert np.all(want_x * 8.0 + want_y * -6.0 < 0.0)
        # u* is rebuilt from the actual vector, including the owner's tiny floor.
        expected_us = np.sqrt(np.sqrt(want_x**2 + want_y**2 + 1e-12**2) / rho[:, -1])
        np.testing.assert_allclose(np.asarray(flux[4])[f > 0], expected_us[f > 0], rtol=1e-12)


def test_prescribed_temperature_requires_explicit_humidity_and_roughness():
    from legoesm.driver.config import prescribed_land_errors
    cfg = _presc_cfg(land_prescribed_channels="ts", land_beta=None,
                     land_prescribed_z0_m=None)
    errors = prescribed_land_errors(cfg)
    assert any("explicit land_beta" in e for e in errors)
    assert any("land_prescribed_z0_m" in e for e in errors)
    assert not prescribed_land_errors(cfg._replace(land_beta=1.0, land_prescribed_z0_m=0.1))
    assert any("SST anchor" in e for e in prescribed_land_errors(
        cfg._replace(radiation="none")))


@pytest.mark.parametrize("mode", ["ts", "ts_lh", "ts_fluxes"])
def test_prescribed_tiles_close_heat_water_and_momentum(
        mpas_mesh, sigma_coord, state64, mode):
    state64 = _windy(state64)
    n = state64.T.data.shape[0]
    f = jnp.linspace(0.0, 1.0, n)
    forcing = dict(T_sfc=jnp.full(n, 290.0), T_sfc_land=jnp.full(n, 300.0),
                   T_sfc_nonland=jnp.full(n, 280.0), prescribed_land_z0_m=jnp.asarray(0.1),
                   prescribed_land_phase_width_K=jnp.asarray(1.0))
    if mode != "ts":
        forcing.update(lhflx_land=jnp.full(n, 60.), evap_land=jnp.full(n, 2.e-5))
    if mode == "ts_fluxes":
        forcing.update(shflx_land=jnp.full(n, -25.))
    def run(frac, extra=None):
        fn = _make_mpas_turbulence(_production_tc(), 300., f_land=frac, land_beta=.6)
        return _fluxes(fn(state64, mpas_mesh, sigma_coord,
                          forcing=dict(forcing, **(extra or {}))))[1]
    ocean, land, mixed = run(jnp.zeros(n)), run(jnp.ones(n)), run(f)
    for key in ("shflx_sfc", "lhflx_sfc", "evap_sfc", "taux_sfc", "tauy_sfc"):
        a, b, got = (np.asarray(getattr(o, key).data) for o in (ocean, land, mixed))
        np.testing.assert_allclose(got, (1-np.asarray(f))*a + np.asarray(f)*b,
                                   rtol=1e-10, atol=1e-12)
    mass = np.diff(np.asarray(sigma_coord.pressure_at_half(state64.p_s.data)), axis=-1) / constants.g
    water_gain = np.sum(mass * np.asarray(mixed.tracer_tendencies["q_v"]), axis=-1)
    np.testing.assert_allclose(water_gain, mixed.evap_sfc.data, rtol=1e-9, atol=1e-15)
    if mode == "ts":
        # A zero ice/lake handback retains the existing land exchange; it is
        # not an all-ocean handback when prescribed land computes its fluxes.
        zero = jnp.zeros(n)
        hb = run(f, dict(shflx_hb=zero,lhflx_hb=zero,evap_hb=zero,
            taux_hb=zero,tauy_hb=zero,f_ow=1-f,T_sfc_ocean=forcing["T_sfc_nonland"]))
        np.testing.assert_allclose(hb.shflx_sfc.data,mixed.shflx_sfc.data,rtol=1e-12)
        np.testing.assert_allclose(hb.evap_sfc.data,mixed.evap_sfc.data,rtol=1e-12)
    # The cell-blended skin has no influence on either tile's bulk law.
    shifted = run(f, {"T_sfc": jnp.full(n, 320.)})
    np.testing.assert_allclose(mixed.shflx_sfc.data, shifted.shflx_sfc.data, rtol=1e-12)
    # Column-integrated received water is exactly the injected surface mass.
    from legoesm.thermo import prescribed_land_latent_heat
    if mode == "ts":
        np.testing.assert_allclose(land.lhflx_land.data,
            land.evap_land.data * prescribed_land_latent_heat(forcing["T_sfc_land"]), rtol=1e-12)
    # Stress must respond to the explicitly selected LAND roughness.
    rough = run(jnp.ones(n), {"prescribed_land_z0_m": jnp.asarray(1.0)})
    assert not np.allclose(land.taux_sfc.data, rough.taux_sfc.data, rtol=1e-6, atol=1e-14)


def test_glacier_tile_temperature_is_independent_of_coastal_blend(
        mpas_mesh, sigma_coord, state64):
    n = state64.T.data.shape[0]
    f = _land_forcing(n, shflx=-25., lhflx=2.)
    f.update(_sheet_keys(jnp.ones(n)))
    fn = _make_mpas_turbulence(_production_tc(), 300., f_land=jnp.full(n,.4))
    # Isolate the land increment by subtracting an otherwise-identical
    # no-replacement call at each blended temperature (ocean flux may change).
    def increment(temp):
        g = dict(f, T_sfc=jnp.full(n,temp))
        a = _fluxes(fn(state64,mpas_mesh,sigma_coord,forcing=g))[0]["shflx_sfc"]
        b = _fluxes(fn(state64,mpas_mesh,sigma_coord,
                       forcing=dict(g,shflx_land_bulk_weight=jnp.zeros(n))))[0]["shflx_sfc"]
        return a-b
    np.testing.assert_allclose(increment(290.), increment(250.), rtol=1e-10,atol=1e-10)


def test_land_canopy_stress_plus_tofd_once(mpas_mesh,sigma_coord,mpas_state):
    from legoesm.atmosphere.physics.combined import PhysicsConfig,make_physics
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.tofd import make_tofd_physics
    st=_windy(mpas_state)
    # Combined physics uses the production Field-valued tracer contract.
    st=st._replace(tracers={k:st.T.replace(data=x,name=k,units="kg/kg")
                           for k,x in st.tracers.items()})
    ncell=st.T.data.shape[0]
    grid=mpas_mesh._replace(tofd_sgh30=jnp.full((ncell,),160.))
    cfg=PhysicsConfig(radiation=RadiationConfig(scheme='none'),convection=ConvectionConfig(scheme='none'),
        microphysics=MicrophysicsConfig(scheme='none'),turbulence=TurbulenceConfig(scheme='louis'))
    dt=300.
    fn=make_physics(cfg,model_type='mpas',dt=dt,f_land=jnp.ones(ncell))
    forcing=_stress_forcing(ncell,5.)
    base=fn(st,grid,sigma_coord,forcing=forcing)
    if type(base) is tuple: base=base[0]
    post=st._replace(u=st.u.replace(data=st.u.data+dt*base.du_dt.data),
                     T=st.T.replace(data=st.T.data+dt*base.dT_dt.data))
    extra=make_tofd_physics(dt)(post,grid,sigma_coord)
    on=make_physics(cfg._replace(tofd_beljaars=True),model_type='mpas',dt=dt,f_land=jnp.ones(ncell))(
        st,grid,sigma_coord,forcing=forcing)
    if type(on) is tuple: on=on[0]
    np.testing.assert_allclose(on.du_dt.data,base.du_dt.data+extra.du_dt.data,rtol=1e-12,atol=1e-15)
    assert np.any(np.asarray(extra.du_dt.data)!=0)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(on.du_dt.data,base.du_dt.data+2*extra.du_dt.data,rtol=1e-12,atol=1e-15)


@pytest.mark.parametrize("ocean_scheme", ["constant", "large_yeager_cesm"])
@pytest.mark.parametrize("T_ice", [240.0, 259.0, 271.0])
@pytest.mark.parametrize("law", ["ice_most", "cice"])
def test_ice_law_reference_and_exchange_closure(
        mpas_mesh, sigma_coord, state64, law, ocean_scheme, T_ice):
    """Independent core-law reference plus per-cell heat/water/stress closure.

    Synthetic stable and unstable cells use a nonzero 8 m/s wind. Reverting
    candidate dispatch, ice humidity, L_s charge, or mass inverse must fail.
    """
    from legoesm.core.bulk_flux import (
        compute_most_fluxes, compute_sam_oceflx_fluxes, surface_reference_state)
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
    from legoesm.thermo import (
        latent_heat_sublimation, latent_heat_vaporization,
        saturation_specific_humidity_ice,
    )
    nc, nl = state64.T.data.shape
    T = jnp.full((nc, nl), 260.0)
    q = jnp.full((nc, nl), 0.0015)
    u, v = jnp.full_like(T, 8.0), jnp.zeros_like(T)
    state = state64._replace(T=state64.T.replace(data=T),
        u=state64.u.replace(data=u), v=state64.T.replace(data=v),
        tracers={"q_v": q})
    fl = jnp.linspace(0.1, 0.9, nc)
    sic = jnp.linspace(0.8, 0.2, nc)
    cfg = _louis_surface(bulk_scheme=ocean_scheme).louis.surface
    forcing = _split_forcing(nc, fl, sic, T_ice=T_ice)
    fn = _tiled_law_fn(fl, law=law, ocean_scheme=ocean_scheme)
    actual, tend = _fluxes(fn(state, mpas_mesh, sigma_coord, forcing=forcing))
    p = sigma_coord.pressure_at_full(state.p_s.data)[:, -1]
    rho = compute_rho(T[:, -1], p, q_v=q[:, -1])
    z_full, z_half = compute_heights_from_sigma(
        T, sigma_coord.pressure_at_half(state.p_s.data), q_v=q)
    T_ref, z_ref = surface_reference_state(
        T[:, -1], cfg.z_ref, z_full[:, -1] - z_half[:, -1])
    Ti = forcing["T_sfc_ice"]
    qi = saturation_specific_humidity_ice(Ti, state.p_s.data)
    tx, ty, sh, lh_v, _ = compute_most_fluxes(
        u[:, -1], v[:, -1], T_ref, q[:, -1], Ti, qi, rho,
        z_ref=z_ref, z0_init=constants.z0_ice_default,
        scheme="most", n_iter=cfg.bulk_n_iter,
        stability_scheme="grachev2007_sheba",
        unstable_scheme="businger_dyer", gustiness_w_zi=0.0,
        z0h_z0_ratio=cfg.z0h_z0_ratio)
    ev = lh_v / latent_heat_vaporization(Ti)
    lh = latent_heat_sublimation(Ti) * ev
    if law == "cice":
        tx, ty, sh, lh, _ = compute_sam_oceflx_fluxes(
            u[:, -1], v[:, -1], T_ref, q[:, -1], Ti, qi, rho, z_bot=z_ref, variant="cice")
        ev = lh / constants.L_s
    np.testing.assert_allclose(tend.shflx_ice.data, sh, rtol=1e-12)
    np.testing.assert_allclose(tend.lhflx_ice.data, lh, rtol=1e-12)
    water_fn = _make_mpas_turbulence(
        _louis_surface(bulk_scheme=ocean_scheme), 300.0, f_land=fl)
    water, water_t = _one_surface(water_fn, state, mpas_mesh, sigma_coord,
                                  nc, fl, _T_OCEAN)
    land = {"shflx_sfc": _SH_LAND, "lhflx_sfc": 90.0,
            "evap_sfc": 90.0 / constants.L_v}
    for key, ice in (("shflx_sfc", sh), ("lhflx_sfc", lh), ("evap_sfc", ev)):
        expected = fl * land[key] + (1.0 - fl) * sic * ice
        expected += (1.0 - sic) * (water[key] - fl * land[key])
        residual = actual[key] - expected
        print("exchange_closure", ocean_scheme, T_ice, key,
              "max_abs", float(np.max(np.abs(residual))),
              "relative_scale", float(np.max(np.abs(residual)) / np.max(np.abs(actual[key]))))
        np.testing.assert_allclose(residual, 0.0, rtol=0,
                                   atol=1e-12 * np.max(np.abs(actual[key])))
    # The existing diffusion solver budgets rho*dz, whereas its exported
    # stress diagnostic uses dp/g. Pin the actually injected momentum under
    # the solver's own mass weights, and report physical inventory residuals
    # separately; the theta solver explicitly disclaims enthalpy conservation.
    from legoesm.atmosphere.physics._shared import compute_layer_dz
    rho_all = compute_rho(T, sigma_coord.pressure_at_full(state.p_s.data), q_v=q)
    mass = rho_all * compute_layer_dz(T, sigma_coord.pressure_at_half(state.p_s.data), q_v=q)
    for key, ice_stress, tendency in (
            ("taux_sfc", tx, tend.du_dt.data),
            ("tauy_sfc", ty, tend.dv_dt.data)):
        water_tendency = water_t.du_dt.data if key == "taux_sfc" else water_t.dv_dt.data
        expected = sic * ice_stress + (1.0 - sic) * jnp.sum(water_tendency * mass, axis=-1)
        momentum_in = jnp.sum(tendency * mass, axis=-1)
        np.testing.assert_allclose(momentum_in, expected, rtol=1e-12, atol=1e-12)
    assert np.abs(np.asarray(tx)).min() > 0
    evap_solver = jnp.sum(tend.tracer_tendencies["q_v"] * mass, axis=-1)
    np.testing.assert_allclose(evap_solver, actual["evap_sfc"], rtol=1e-12, atol=1e-12)
    dp = jnp.diff(sigma_coord.pressure_at_half(state.p_s.data), axis=-1)
    evap_in = jnp.sum(tend.tracer_tendencies["q_v"] * dp, axis=-1) / constants.g
    energy_in = jnp.sum(tend.dT_dt.data * dp, axis=-1) * constants.c_pd / constants.g
    energy_in += constants.L_v * evap_in
    # POST-HOC diagnostic of documented pre-existing solver debt, not an
    # acceptance tolerance or an assertion that physical enthalpy closes.
    print("physical_inventory_residual", ocean_scheme, T_ice,
          "water_kg_m2_s", float(jnp.max(jnp.abs(evap_in - actual["evap_sfc"]))),
          "heat_W_m2", float(jnp.max(jnp.abs(
              energy_in - actual["shflx_sfc"] - actual["lhflx_sfc"]))))
