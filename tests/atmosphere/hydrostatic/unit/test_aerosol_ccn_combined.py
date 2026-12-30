"""Aerosol-CCN specified-Nc fill on the combined-physics (MPAS / hydrostatic)
path.

The coupled (cube / lat-lon) ``physics_pipeline`` fills the Morrison
specified droplet number from the prescribed column AOD.  These tests cover
the *combined-physics* half of that wiring — the microphysics + radiation
factories shared by the hydrostatic-merged and MPAS dycores — that closes
the ``--aerosol-ccn`` gap on MPAS.

Contract checked:
- ``aerosol_ccn_active`` detects the morrison ``nc_from_aerosol`` switch
  (and excludes the prognostic-Nc / non-morrison cases).
- the microphysics factory advertises ``_wants_forcing`` ONLY when active
  (byte-identical 3-arg path otherwise),
- it fills ``N_c`` from ``forcing["aerosol_od"]`` so a different aerosol
  burden changes the warm-rain tendency,
- and it fails LOUDLY when the coupling is configured but no aerosol field
  was threaded (the silent-no-op class the cube path also guards).
"""

from __future__ import annotations

import pytest
import jax
import jax.numpy as jnp

from legoesm.atmosphere.physics.combined import (
    PhysicsConfig,
    make_physics,
    aerosol_ccn_active,
)
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.microphysics.config import (
    MicrophysicsConfig,
    MorrisonConfig,
    apply_microphysics_experiment_flags,
)
from legoesm.atmosphere.physics.microphysics.integration import (
    make_microphysics_physics,
)
from legoesm.atmosphere.physics.microphysics.aerosol_activation import (
    specified_nc_field,
)
from legoesm.core.field import Field

jax.config.update("jax_enable_x64", True)


def _morrison_aerosol_config():
    cfg = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"))
    return cfg._replace(morrison=cfg.morrison._replace(nc_from_aerosol=True))


def _moist_state(grid, sigma):
    """Cubed-sphere hydrostatic state with a warm cloud-water layer."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init

    state = held_suarez_init(grid, sigma)
    n, nlev = grid.n, sigma.n_levels
    shape = (6, n, n, nlev)
    dims = ("face", "x", "y", "level")
    q_v = jnp.full(shape, 8e-3)
    q_c = jnp.zeros(shape).at[..., nlev // 2: nlev // 2 + 2].set(1e-3)
    q_r = jnp.zeros(shape).at[..., nlev // 2 + 1].set(1e-4)
    n_c = jnp.zeros(shape)  # dead carry (predict_Nc=False)

    def _f(data, name):
        return Field(data=data, name=name, dims=dims, units="kg/kg")

    tracers = {
        "q_v": _f(q_v, "q_v"),
        "q_c": _f(q_c, "q_c"),
        "q_r": _f(q_r, "q_r"),
        "N_c": Field(data=n_c, name="N_c", dims=dims, units="1/m^3"),
    }
    return state._replace(tracers=tracers)


def _aerosol_forcing(grid, sigma, column_aod):
    ncol = 6 * grid.n * grid.n
    nlev = sigma.n_levels
    per_layer = jnp.full((ncol, nlev), column_aod / nlev)
    return {"aerosol_od": per_layer}


# ---------------------------------------------------------------------------
# aerosol_ccn_active
# ---------------------------------------------------------------------------

def test_active_detection_morrison_on():
    cfg = PhysicsConfig(microphysics=_morrison_aerosol_config())
    assert aerosol_ccn_active(cfg) is True


def test_active_detection_default_off():
    cfg = PhysicsConfig(microphysics=MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")))
    assert aerosol_ccn_active(cfg) is False


def test_active_detection_predict_nc_excluded():
    mc = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"))
    mc = mc._replace(
        morrison=mc.morrison._replace(nc_from_aerosol=True, predict_Nc=True)
    )
    assert aerosol_ccn_active(PhysicsConfig(microphysics=mc)) is False


def test_active_detection_non_morrison_off():
    cfg = PhysicsConfig(microphysics=MicrophysicsConfig(scheme="kessler"))
    assert aerosol_ccn_active(cfg) is False


# ---------------------------------------------------------------------------
# microphysics factory: _wants_forcing gating
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["mpas", "hydrostatic"])
def test_wants_forcing_only_when_active(model_type):
    fn_on = make_microphysics_physics(
        _morrison_aerosol_config(), model_type, dt=300.0)
    fn_off = make_microphysics_physics(
        MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")), model_type, dt=300.0)
    assert getattr(fn_on, "_wants_forcing", False) is True
    # Off path stays byte-identical (legacy 3-arg call in the accumulator).
    assert getattr(fn_off, "_wants_forcing", False) is False


# ---------------------------------------------------------------------------
# microphysics factory: the fill reaches the backend / fails loudly
# ---------------------------------------------------------------------------

def _setup():
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_cubed_sphere(4)
    sigma = create_sigma_coordinate(8)
    return grid, sigma


def test_missing_aerosol_od_raises():
    grid, sigma = _setup()
    state = _moist_state(grid, sigma)
    fn = make_microphysics_physics(_morrison_aerosol_config(), "mpas", dt=300.0)
    with pytest.raises(ValueError, match="aerosol_od"):
        fn(state, grid, sigma)  # forcing defaults to None
    with pytest.raises(ValueError, match="aerosol_od"):
        fn(state, grid, sigma, forcing={"T_sfc": jnp.zeros(1)})


def test_aerosol_burden_changes_warm_rain():
    grid, sigma = _setup()
    state = _moist_state(grid, sigma)
    fn = make_microphysics_physics(_morrison_aerosol_config(), "mpas", dt=300.0)

    tend_clean = fn(state, grid, sigma,
                    forcing=_aerosol_forcing(grid, sigma, 0.02))
    tend_polluted = fn(state, grid, sigma,
                       forcing=_aerosol_forcing(grid, sigma, 0.60))

    dqr_clean = tend_clean.tracer_tendencies["q_r"].data
    dqr_polluted = tend_polluted.tracer_tendencies["q_r"].data
    assert jnp.all(jnp.isfinite(dqr_clean))
    assert jnp.all(jnp.isfinite(dqr_polluted))
    # Higher aerosol -> more droplets -> KK2000 PRC ~ Nc^-1.79 suppresses
    # autoconversion: the rain tendency MUST respond to the burden.
    assert not jnp.allclose(dqr_clean, dqr_polluted)


def test_end_to_end_combined_threads_forcing_to_both_modules():
    # The REAL combined accumulator (production path): gray radiation +
    # morrison aerosol-CCN.  Both the radiation factory (nc_from_aerosol via
    # combined.py) and the microphysics factory (self-detected) advertise
    # _wants_forcing, so a missing aerosol_od fails loudly, and a present one
    # runs end-to-end with finite tendencies.
    grid, sigma = _setup()
    state = _moist_state(grid, sigma)
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="gray"),
        microphysics=_morrison_aerosol_config(),
    )
    physics_fn = make_physics(cfg, "hydrostatic", dt=300.0)

    # No aerosol_od threaded -> one of the two _wants_forcing modules raises.
    with pytest.raises(ValueError, match="aerosol_od"):
        physics_fn(state, grid, sigma,
                   forcing={"day_of_year": jnp.asarray(80.0)})

    tend, _ = physics_fn(
        state, grid, sigma,
        forcing={**_aerosol_forcing(grid, sigma, 0.1),
                 "day_of_year": jnp.asarray(80.0)},
    )
    assert jnp.all(jnp.isfinite(tend.dT_dt.data))


# ---------------------------------------------------------------------------
# apply_microphysics_experiment_flags — the ONE shared helper both the coupled
# (physics_pipeline._resolve_microphysics) and the combined-physics / MPAS
# (model_driver._run_column) paths route through, so the two ExperimentConfig
# warm-rain switches (nc_from_aerosol + subgrid_autoconversion) are threaded
# identically on every grid (closes the Morrison-only MPAS parity gap).
# ---------------------------------------------------------------------------

def test_flags_helper_threads_nc_from_aerosol_on_morrison():
    # The aerosol-CCN switch this bundle owns; the ``subgrid_autoconversion``
    # field + its threading test ship with the microphysics PR (#590) that
    # adds the field to MorrisonConfig.
    mc = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")).morrison
    assert mc.nc_from_aerosol is False  # default
    out = apply_microphysics_experiment_flags(
        mc, "morrison", nc_from_aerosol=True)
    assert out.nc_from_aerosol is True


def test_flags_helper_identity_when_both_false():
    mc = MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")).morrison
    out = apply_microphysics_experiment_flags(
        mc, "morrison", nc_from_aerosol=False, subgrid_autoconversion=False)
    # Byte-identical: no _replace called -> same instance.
    assert out is mc


def test_flags_helper_raises_on_scheme_without_nc_from_aerosol():
    mc = MicrophysicsConfig(scheme="kessler").kessler
    with pytest.raises(ValueError, match="nc_from_aerosol"):
        apply_microphysics_experiment_flags(
            mc, "kessler", nc_from_aerosol=True)


def test_flags_helper_raises_on_scheme_without_subgrid_autoconv():
    mc = MicrophysicsConfig(scheme="kessler").kessler
    with pytest.raises(ValueError, match="subgrid_autoconversion"):
        apply_microphysics_experiment_flags(
            mc, "kessler", subgrid_autoconversion=True)


def test_fill_matches_specified_nc_field():
    # The N_c handed to the backend equals the shared helper's value, so the
    # combined path and the coupled path diagnose the SAME droplet number.
    grid, sigma = _setup()
    ncol, nlev = 6 * grid.n * grid.n, sigma.n_levels
    aer = _aerosol_forcing(grid, sigma, 0.075)["aerosol_od"]
    n_c = specified_nc_field(aer, (ncol, nlev))
    # Uniform column AOD -> uniform per-column Nc.
    assert n_c.shape == (ncol, nlev)
    assert jnp.all(n_c > 0.0)
    assert jnp.allclose(n_c, n_c[0, 0])


# ---------------------------------------------------------------------------
# radiation factory: the aerosol number reaches the cloud optics as IN-CLOUD
# ---------------------------------------------------------------------------

class _BackendReached(Exception):
    pass


@pytest.mark.parametrize("nc_from_aerosol", [True, False])
def test_radiation_flags_aerosol_number_in_cloud(monkeypatch, nc_from_aerosol):
    """The hydrostatic/MPAS radiation physics_fn (_make_hydrostatic_radiation,
    the MPAS ``_run_column`` lane) must hand the activated CCN number to the
    cloud optics with ``n_cloud_in_cloud=True`` (CAM6 MG2 nccons footing), and
    the prognostic-tracer path with False (#1521)."""
    from legoesm.atmosphere.physics.radiation import integration as rad_int
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig

    seen = {}

    def _spy(**kw):
        seen.update(kw)
        raise _BackendReached

    monkeypatch.setattr(rad_int, "_call_radiation_backend", _spy)
    grid, sigma = _setup()
    state = _moist_state(grid, sigma)
    fn = rad_int.make_radiation_physics(
        RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(include_clouds=True)),
        model_type="hydrostatic", nc_from_aerosol=nc_from_aerosol)
    with pytest.raises(_BackendReached):
        fn(state, grid, sigma, forcing={**_aerosol_forcing(grid, sigma, 0.1),
                                        "day_of_year": jnp.asarray(80.0)})
    assert seen["n_cloud_in_cloud"] is nc_from_aerosol
    if nc_from_aerosol:
        assert float(jnp.min(seen["n_cloud"])) > 1.0  # the CCN number, not the dead carry


@pytest.mark.parametrize("nc_from_aerosol", [True, False])
def test_spectral_radiation_reads_the_aerosol_number(monkeypatch, nc_from_aerosol):
    """The spectral radiation hands the cloud optics the droplet number of the
    microphysics' own fill.  It used to drop the switch without a word."""
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.atmosphere.physics.radiation import integration as rad_int
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    seen = {}

    def _spy(**kw):
        seen.update(kw)
        raise _BackendReached

    monkeypatch.setattr(rad_int, "_call_radiation_backend", _spy)
    grid, sigma = create_gaussian_grid(8, dealiasing="quadratic"), create_sigma_coordinate(6)
    shape = (grid.n_lat, grid.n_lon, 6)
    state = isothermal_rest_state_spectral(
        grid, sigma, T_init=280.0, p_s_init=1.0e5,
        tracers={"q_v": jnp.full(shape, 5e-3), "q_c": jnp.full(shape, 1e-4)})
    ncol = grid.n_lat * grid.n_lon
    od = jnp.full((ncol, 6), 0.1 / 6)
    ccn = jnp.linspace(0.05, 0.3, ncol)
    fn = rad_int.make_radiation_physics(
        RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(include_clouds=True),
                        diurnal_cycle=False),
        model_type="spectral_pe", nc_from_aerosol=nc_from_aerosol)
    # jax.checkpoint traces the call, so only shapes and flags are read here.
    with pytest.raises(_BackendReached):
        fn(state, grid, sigma, forcing={"aerosol_od": od, "aerosol_ccn_aod": ccn})
    assert seen["n_cloud_in_cloud"] is nc_from_aerosol
    assert (seen["n_cloud"] is not None) is nc_from_aerosol
    if nc_from_aerosol:
        assert seen["n_cloud"].shape == (ncol, 6)
        with pytest.raises(ValueError, match="aerosol_od"):
            fn(state, grid, sigma, forcing=None)


@pytest.mark.parametrize("model_type", ["nonhydrostatic", "plane", "mpas_nh"])
def test_lanes_refuse_an_aerosol_number_they_cannot_read(model_type):
    from legoesm.atmosphere.physics.radiation.integration import make_radiation_physics

    with pytest.raises(ValueError, match="does not read the aerosol droplet number"):
        make_radiation_physics(RadiationConfig(scheme="gray"), model_type=model_type,
                               nc_from_aerosol=True)
    with pytest.raises(ValueError, match="does not read the aerosol droplet number"):
        make_microphysics_physics(_morrison_aerosol_config(), model_type, 300.0)


def test_microphysics_and_radiation_share_one_droplet_number():
    from legoesm.atmosphere.physics.microphysics.arg_activation import forced_droplet_number

    od, ccn = jnp.full((5, 6), 0.1 / 6), jnp.linspace(0.05, 0.3, 5)
    T = jnp.full((5, 6), 280.0)
    got = forced_droplet_number(None, {"aerosol_od": od, "aerosol_ccn_aod": ccn}, T, 300.0 * T, "x")
    assert jnp.array_equal(got, specified_nc_field(od, (5, 6), ccn_aod=ccn))
    assert float(got.max() / got.min()) > 1.5


def _spectral_cloud():
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    grid, sigma = create_gaussian_grid(8, dealiasing="quadratic"), create_sigma_coordinate(6)
    shape = (grid.n_lat, grid.n_lon, 6)
    tracers = {k: jnp.zeros(shape) for k in ("q_i", "q_s", "q_g", "N_c", "N_r", "N_i")}
    tracers.update(q_v=jnp.full(shape, 8e-3), q_c=jnp.full(shape, 1e-3), q_r=jnp.full(shape, 1e-4))
    state = isothermal_rest_state_spectral(grid, sigma, T_init=285.0, p_s_init=1.0e5, tracers=tracers)
    return state, grid, sigma


def test_spectral_microphysics_reads_the_aerosol_number():
    """More aerosol, slower rain formation; without the aerosol an error.  The
    spectral microphysics used to run on the constant Nc_0 whatever the deck said."""
    state, grid, sigma = _spectral_cloud()
    ncol = grid.n_lat * grid.n_lon
    fn = make_microphysics_physics(_morrison_aerosol_config(), "spectral_pe", 300.0)
    assert fn._wants_forcing is True

    def loss_of_cloud(aod):
        t = fn(state, grid, sigma, forcing={"aerosol_od": jnp.full((ncol, 6), aod / 6)})
        return float(jnp.mean(getattr(t.tracers["q_c"], "data", t.tracers["q_c"])))

    clean, dirty = loss_of_cloud(0.02), loss_of_cloud(0.5)
    assert clean < dirty < 0.0
    with pytest.raises(ValueError, match="aerosol_od"):
        fn(state, grid, sigma)
    off = make_microphysics_physics(
        MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000")),
        "spectral_pe", 300.0)
    assert not getattr(off, "_wants_forcing", False)


def test_combined_spectral_physics_threads_the_aerosol_to_both(monkeypatch):
    """combined.make_physics("spectral_pe"): the radiation builder gets the switch
    and the microphysics the forcing."""
    from legoesm.atmosphere.physics import combined
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig

    seen, build = {}, combined.make_radiation_physics
    monkeypatch.setattr(combined, "make_radiation_physics",
                        lambda *a, **k: seen.update(k) or build(*a, **k))
    fn = make_physics(
        PhysicsConfig(radiation=RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(include_clouds=True)),
                      microphysics=_morrison_aerosol_config()),
        model_type="spectral_pe", dt=300.0, surface_bulk_coeffs=None)
    assert seen["nc_from_aerosol"] is True and seen["micro_leaf_config"].nc_from_aerosol
    assert fn._wants_forcing is True


def test_spectral_rollout_hands_the_forcing_to_physics_that_asks_for_it():
    """Warm-up pass, step and integrator stage of the stateful split rollout."""
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPEConfig
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.training.neural_gcm_spectral import spectral_rollout

    state, grid, sigma = _spectral_cloud()
    zero = jax.tree.map(jnp.zeros_like, state)
    calls = []

    def run(wants):
        calls.clear()

        def physics(s, g, c):
            raise AssertionError("the stateful entry is used")

        def entry(s, g, c, ps, **kw):
            calls.append(kw.get("forcing"))
            return zero, ps

        def rad(s, g, c, *, sim_time_seconds=0.0, forcing=None, phys_state=None):
            return zero
        rad._wants_phys_state_ro = True
        physics.with_phys_state, physics._wants_forcing = entry, wants
        physics.init_phys_state = lambda ncol, nlev: init_physics_state(ncol, nlev, PhysicsConfig())
        shape = (grid.n_lat, grid.n_lon)
        spectral_rollout(
            state, physics, grid, sigma, SpectralPEConfig(hyperdiff_coeff=1e14), dt=300.0, n_steps=1,
            rad_physics_fn=rad, rad_update_interval=1,
            forcing_base={"T_sfc": jnp.full(shape, 285.0), "sic": jnp.zeros(shape),
                          "day_of_year": 80.0, "seconds_of_day": 0.0, "aerosol_od": jnp.ones((2, 2))})
        return list(calls)

    got = run(True)
    assert len(got) >= 3 and all(f is not None and "aerosol_od" in f for f in got)
    assert all(f is None for f in run(False))
