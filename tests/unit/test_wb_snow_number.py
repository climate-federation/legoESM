"""Snow number on the classical WeatherBench training lane.

Morrison's CAM6 MG2 mode (``warm_rain_incloud``) runs two-moment snow only when
the state carries the snow number ``N_s``; without it the scheme falls back to
single-moment snow and the two-moment snow parameters have no reader (the
gradient-access gate of 2026-11-16/17).  The spectral training lane now seeds
``N_s`` by the driver registry's own slot rule and carries it through the
carry <-> named-tracer conversions and the spectral microphysics bridge.

Budgets touched: column water (vapour + five condensate species + surface
precipitation) and moist enthalpy ``c_p T + L_v q_v - L_f (q_i + q_s + q_g)``
with the frozen surface precipitation as its boundary flux.  ``N_s`` is a
number, not a mass: it enters neither total.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.core.tracers import make_full_moisture_registry  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml"
_NINE = make_full_moisture_registry().names
_LIVE_SNOW_KNOBS = ("fall_a_s", "lams_max", "snow_vent_f1", "snow_vent_f2",
                    "snow_collect_eff")
_SNOW_KNOBS = _LIVE_SNOW_KNOBS + ("graupel_embryo_mass",)


def _deck_morrison():
    from legoesm.training.scale_build import wb_ic_microphysics_config
    return wb_ic_microphysics_config("physics", yaml.safe_load(open(DECK)))


# --- seeding and the container ------------------------------------------------

def test_the_seed_follows_the_driver_registry_slot_rule():
    from legoesm.driver.physics_pipeline import moisture_registry_for
    from legoesm.training.era5_to_state import prognostic_carry_seeds

    shape = (4, 8, 3)
    mg2 = MorrisonConfig(warm_rain_incloud=True)
    seeds = prognostic_carry_seeds("morrison", "none", shape,
                                   microphysics_config=mg2)
    # same names, same order as the registry the MPAS driver builds
    assert _NINE[:3] + tuple(seeds) == moisture_registry_for("morrison", mg2).names
    assert seeds["N_s"].shape == shape and not np.any(np.asarray(seeds["N_s"]))
    # every other selection keeps the nine-species (or warm-rain) carry
    for cfg in (None, MorrisonConfig()):
        assert tuple(prognostic_carry_seeds(
            "morrison", "none", shape, microphysics_config=cfg)) == _NINE[3:]
    # Zhao-Carr carries its previous-step thermodynamic state, but no snow
    # number or other double-moment tracers (as on the driver lane).
    assert set(prognostic_carry_seeds(
        "sundqvist", "none", shape, microphysics_config=mg2)) == {
            "zc_T_prev", "zc_q_v_prev", "zc_p_s_prev"}
    assert prognostic_carry_seeds("kessler", "none", shape,
                                  microphysics_config=mg2) == {}


def test_the_wb_cam6_deck_selects_the_snow_number_and_other_arms_do_not():
    from legoesm.driver.physics_pipeline import required_microphysics_tracer_slots
    from legoesm.training.scale_build import wb_ic_microphysics_config

    deck = yaml.safe_load(open(DECK))
    cfg = wb_ic_microphysics_config("physics", deck)
    assert cfg.warm_rain_incloud is True
    assert required_microphysics_tracer_slots("morrison", cfg) == 10
    assert wb_ic_microphysics_config("neural_gcm", deck) is None
    assert wb_ic_microphysics_config("sfno_full", deck) is None


def _carry(grid, nlev=4, n_species=3):
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.driver.compiled_segments import pack_carry

    d3, d2 = ("lat", "lon", "level"), ("lat", "lon")
    s3, s2 = (grid.n_lat, grid.n_lon, nlev), (grid.n_lat, grid.n_lon)
    z3, z2 = jnp.zeros(s3), jnp.zeros(s2)
    hstate = HydrostaticState(
        u=Field(z3, name="u", dims=d3, units="m/s"),
        v=Field(z3, name="v", dims=d3, units="m/s"),
        T=Field(jnp.full(s3, 280.0), name="T", dims=d3, units="K"),
        p_s=Field(jnp.full(s2, 1.0e5), name="p_s", dims=d2, units="Pa"),
        phis=Field(z2, name="phis", dims=d2, units="m2/s2"))
    names = make_full_moisture_registry(snow_number=True).names[3:n_species]
    return pack_carry(
        hstate, q_v=jnp.full(s3, 1e-3), q_c=z3, q_r=z3,
        held_dT_rad=z3, held_sw_net_sfc=z2, held_lw_net_sfc=z2,
        held_sw_up_toa=z2, held_lw_up_toa=z2, held_sw_down_toa=z2,
        step_index=0, **{n: jnp.full(s3, 1.0 + i) for i, n in enumerate(names)})


def test_the_container_field_is_last_and_none_unless_seeded():
    from legoesm.driver.compiled_segments import SegmentCarry
    from legoesm.grids.gaussian import create_gaussian_grid

    assert SegmentCarry._fields[-1] == "N_s"          # positional layout kept
    assert SegmentCarry._field_defaults["N_s"] is None
    grid = create_gaussian_grid(5)
    assert _carry(grid, n_species=9).N_s is None
    assert _carry(grid, n_species=10).N_s is not None


@pytest.mark.parametrize("n_species", [3, 9, 10])
def test_the_round_trip_keeps_the_species_set(n_species):
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.neural_gcm_spectral import (
        carry_to_spectral_state, spectral_state_to_carry)

    grid, sigma = create_gaussian_grid(5), create_sigma_coordinate(4)
    carry = _carry(grid, n_species=n_species)
    state = carry_to_spectral_state(carry, grid)
    assert tuple(sorted(state.tracers)) == tuple(sorted(
        make_full_moisture_registry(snow_number=True).names[:n_species]))
    back = spectral_state_to_carry(state, grid, sigma)
    assert jax.tree.structure(back) == jax.tree.structure(carry)
    if n_species == 10:
        np.testing.assert_allclose(np.asarray(back.N_s), np.asarray(carry.N_s))


def test_a_carry_without_the_snow_number_is_refused_for_the_mg2_mode():
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.training.scale_build import validate_carry_holds_scheme

    grid = create_gaussian_grid(5)
    nine, ten = _carry(grid, n_species=9), _carry(grid, n_species=10)
    mg2 = MorrisonConfig(warm_rain_incloud=True)
    assert validate_carry_holds_scheme(nine, "morrison", context="t") == 9
    assert validate_carry_holds_scheme(
        ten, "morrison", context="t", scheme_config=mg2) == 10
    with pytest.raises(ValueError, match="need=10"):
        validate_carry_holds_scheme(nine, "morrison", context="t",
                                    scheme_config=mg2)


def test_existing_state_stores_keep_their_names():
    """The store name hashes the record's structure text.  A carry without the
    snow number must give the text it gave before the field existed, or every
    other arm's cached states would be rebuilt under a new name."""
    from typing import NamedTuple

    from legoesm.driver.compiled_segments import SegmentCarry
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.training import wb_state_cache as wsc

    grid = create_gaussian_grid(5)
    nine, ten = _carry(grid, n_species=9), _carry(grid, n_species=10)

    def text_then(carry, *later):
        names = [f for f in SegmentCarry._fields if f in later
                 or f not in wsc._LATER_CARRY_FIELDS]
        Legacy = NamedTuple("SegmentCarry", [(f, object) for f in names])
        old = Legacy(*(getattr(carry, f) for f in names))
        return old, str(jax.tree.structure(old))

    legacy, old = text_then(nine)
    assert len(legacy) == len(SegmentCarry._fields) - 6
    assert wsc._flat(nine)[1] == old
    # the stores with the snow number, written before main's other new fields
    assert wsc._flat(ten)[1] == text_then(ten, "N_s")[1] != old
    # a later field that is in use changes what a record holds, so the name
    used = ten._replace(qc_sgs=ten.N_s)
    assert wsc._flat(used)[1] == text_then(used, "N_s", "qc_sgs")[1] != wsc._flat(ten)[1]
    assert wsc._paths(nine) == wsc._paths(legacy)
    assert ".N_s" in wsc._paths(ten)


# --- the kernel: budgets and which parameters the snow number wakes -----------

_SH = (6, 24)


def _columns(seed, qc, qs, ns, t_range, dt):
    rng = np.random.default_rng(seed)
    uni = lambda a, b: jnp.asarray(rng.uniform(a, b, _SH))                    # noqa: E731
    log = lambda a, b: jnp.asarray(np.exp(rng.uniform(np.log(a), np.log(b), _SH)))  # noqa: E731
    T = jnp.asarray(np.linspace(*t_range, _SH[1]))[None] + uni(-1.0, 1.0)
    return dict(
        T=T, q_v=uni(5e-4, 4e-3), rho=uni(0.4, 1.2), cf=uni(0.05, 1.0), dt=dt,
        N_s=log(*ns),
        hyd=dict(q_c=log(*qc), q_r=log(1e-7, 3e-4), q_i=log(1e-7, 3e-4),
                 q_s=log(*qs), q_g=log(1e-8, 1e-4), N_c=log(2e7, 3e8),
                 N_r=log(1e2, 1e5), N_i=log(1e2, 1e6)))


_FIXTURES = {
    "mixed": _columns(1, (1e-6, 8e-4), (1e-6, 8e-4), (1e1, 1e5), (235.0, 280.0), 600.0),
    "heavy_riming": _columns(2, (5e-4, 3e-3), (1e-4, 3e-3), (1e0, 1e3), (250.0, 272.0), 600.0),
    "tropical_anvil": _columns(5, (1e-7, 2e-4), (1e-5, 2e-3), (1e2, 1e6), (205.0, 265.0), 600.0),
}
_DZ = 300.0


def _kernel(cfg, fx, snow_number=True):
    from legoesm.atmosphere.physics.microphysics.morrison import (
        morrison_microphysics)
    hyd = HydrometeorState(**fx["hyd"], N_s=fx["N_s"] if snow_number else None)
    p = jnp.full(_SH, 5.0e4)
    # hydrostatic interfaces (pdel = rho g dz, increasing downward) centred on
    # the full level: a zero pdel makes the MG2 sedimentation NaN
    pdel = fx["rho"] * constants.g * _DZ
    edge = jnp.concatenate([jnp.zeros((_SH[0], 1)), jnp.cumsum(pdel, axis=1)], axis=1)
    p_half = 5.0e4 + edge - 0.5 * edge[:, -1:]
    return morrison_microphysics(
        fx["T"], fx["q_v"], hyd, p, p_half,
        fx["rho"], jnp.full(_SH, _DZ), fx["dt"], cfg, cloud_fraction=fx["cf"])


def _flat(out):
    return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(out)
                           if hasattr(x, "dtype")])


@pytest.mark.parametrize("name", sorted(_FIXTURES))
@pytest.mark.parametrize("snow_number", [True, False])
def test_column_water_and_enthalpy_close(name, snow_number):
    """in - out - d(storage) = 0 per column, to round-off, with and without
    the snow number: water against the surface precipitation, moist enthalpy
    against the latent heat of the frozen precipitation leaving the column."""
    fx = _FIXTURES[name]
    out = _kernel(_deck_morrison(), fx, snow_number)
    col = lambda x: np.asarray(jnp.sum(x * fx["rho"] * _DZ, axis=1))  # noqa: E731
    frozen = out.dq_i_dt + out.dq_s_dt + out.dq_g_dt
    water = col(out.dq_v_dt + out.dq_c_dt + out.dq_r_dt + frozen)
    w_scale = col(jnp.abs(out.dq_c_dt) + jnp.abs(out.dq_s_dt)).max()
    assert w_scale > 0 and np.asarray(out.precipitation).max() > 0
    assert np.abs(water + np.asarray(out.precipitation)).max() <= 1e-12 * w_scale
    enthalpy = col(constants.c_pd * out.dT_dt + constants.L_v * out.dq_v_dt
                   - constants.L_f * frozen)
    e_scale = col(constants.c_pd * jnp.abs(out.dT_dt)).max()
    flux = constants.L_f * np.asarray(out.precip_frozen)
    assert e_scale > 0
    assert np.abs(enthalpy - flux).max() <= 1e-12 * e_scale
    assert (out.dN_s_dt is not None) == snow_number
    assert np.isfinite(_flat(out)).all()


@pytest.mark.parametrize("snow_number", [True, False])
def test_the_enthalpy_closure_sees_frozen_precipitation(snow_number):
    """Non-vacuity of the enthalpy check above, per setting: some fixture's
    frozen precipitation carries a latent flux above round-off of the column
    heating ('mixed' reaches 280 K at its base, where most snow melts)."""
    def ratio(fx):
        out = _kernel(_deck_morrison(), fx, snow_number)
        e_scale = np.asarray(jnp.sum(constants.c_pd * jnp.abs(out.dT_dt)
                                     * fx["rho"] * _DZ, axis=1)).max()
        return (constants.L_f * np.abs(np.asarray(out.precip_frozen)).max()
                / e_scale)
    assert max(ratio(fx) for fx in _FIXTURES.values()) > 1e-6


def test_the_snow_number_switches_the_snow_physics():
    cfg, fx = _deck_morrison(), _FIXTURES["mixed"]
    two, one = _kernel(cfg, fx, True), _kernel(cfg, fx, False)
    assert float(jnp.max(jnp.abs(two.dN_s_dt))) > 0.0
    assert not np.allclose(np.asarray(two.dq_s_dt), np.asarray(one.dq_s_dt))


def _moves(knob, factor, fx, snow_number=True):
    cfg = _deck_morrison()
    alt = cfg._replace(**{knob: factor * getattr(cfg, knob)})
    return float(np.max(np.abs(_flat(_kernel(cfg, fx, snow_number))
                               - _flat(_kernel(alt, fx, snow_number)))))


@pytest.mark.parametrize("knob", _SNOW_KNOBS)
def test_no_snow_knob_is_read_without_the_snow_number(knob):
    for fx in _FIXTURES.values():
        assert _moves(knob, 1.3, fx, snow_number=False) == 0.0, knob


@pytest.mark.parametrize("knob,fixture,factor", [
    ("fall_a_s", "mixed", 1.3), ("snow_vent_f1", "mixed", 1.3),
    ("snow_vent_f2", "mixed", 1.3), ("lams_max", "tropical_anvil", 0.1),
    ("snow_collect_eff", "heavy_riming", 0.5)])
def test_the_snow_number_wakes_the_two_moment_snow_knobs(knob, fixture, factor):
    assert _moves(knob, factor, _FIXTURES[fixture]) > 1e-6, knob


def _knob_grad(knob, fx):
    cfg = _deck_morrison()

    def loss(v):
        out = _kernel(cfg._replace(**{knob: v}), fx)
        return jnp.sum(out.dT_dt ** 2) + jnp.sum(out.dq_s_dt ** 2) * 1e6
    return float(jax.grad(loss)(jnp.asarray(getattr(cfg, knob), jnp.float64)))


@pytest.mark.parametrize("knob,fixture", [
    ("fall_a_s", "mixed"), ("snow_vent_f1", "mixed"), ("snow_vent_f2", "mixed"),
    ("lams_max", "tropical_anvil"), ("snow_collect_eff", "heavy_riming")])
def test_autodiff_reaches_the_two_moment_snow_knobs(knob, fixture):
    """The gate needs a GRADIENT, not a finite difference: jax.grad of scored
    tendencies with respect to each knob is finite and nonzero."""
    g = _knob_grad(knob, _FIXTURES[fixture])
    assert np.isfinite(g) and g != 0.0, (knob, g)


@pytest.mark.parametrize("q_s_scale", [0.0, 1.0])
def test_zero_snow_number_seed_is_finite_and_differentiable(q_s_scale):
    """The training state seeds N_s = 0, with or without snow mass: the
    kernel and its knob gradients stay finite in that corner."""
    fx = dict(_FIXTURES["mixed"])
    fx["N_s"] = jnp.zeros_like(fx["N_s"])
    fx["hyd"] = {**fx["hyd"], "q_s": q_s_scale * fx["hyd"]["q_s"]}
    assert np.isfinite(_flat(_kernel(_deck_morrison(), fx))).all()
    for knob in _LIVE_SNOW_KNOBS:
        g = _knob_grad(knob, fx)
        assert np.isfinite(g), knob
        # with snow mass present the mass-path knobs must stay live at N_s=0
        # (no silent single-moment fallback in the seeded corner); the slope
        # cap cannot bind there, and collection is live only in the
        # heavy-riming regime, not in this mixed-phase fixture
        if q_s_scale and knob not in ("lams_max", "snow_collect_eff"):
            assert g != 0.0, knob


def test_graupel_embryo_mass_stays_unread_in_the_mg2_mode():
    """Its only reader is the snow-number sink of the snow-to-graupel
    conversion, which the CAM6 MG2 snow-number budget omits (and no registry
    carries a graupel number), so it is frozen by name."""
    from legoesm.training import aimip_params as ap

    for fx in _FIXTURES.values():
        assert _moves("graupel_embryo_mass", 3.0, fx) == 0.0
    deck = yaml.safe_load(open(DECK))["classical"]
    frozen = ap.aimip_inactive_fields(
        cloud_scheme=deck["cloud"], microphysics=deck["microphysics"],
        gwd=deck["gwd"], subgrid_orography=True, turbulence=deck["turbulence"],
        param_fixed=deck["param_fixed"])
    mor = "atm.micro.MorrisonConfig."
    assert mor + "graupel_embryo_mass" in frozen
    assert not frozen & {mor + k for k in _LIVE_SNOW_KNOBS}
    # the SAM double-moment budget (mode off) does read it
    assert mor + "graupel_embryo_mass" not in ap.aimip_inactive_fields(
        cloud_scheme=deck["cloud"], microphysics=deck["microphysics"],
        gwd=deck["gwd"], subgrid_orography=True, turbulence=deck["turbulence"],
        param_fixed={**deck["param_fixed"], "atm.micro.MorrisonConfig": {
            **deck["param_fixed"]["atm.micro.MorrisonConfig"],
            "warm_rain_incloud": False}})


# knob -> perturbation factor; the ice floor (1e-9) must rise above the
# fixtures' smallest cloud ice (1e-7) for its control to see it
_MG2_UNREAD = {"rime_coeff": 3.0, "q_i_min_growth": 1.0e3, "cooper_T_act": 3.0,
               "a_v_s": 3.0, "b_v_s": 3.0}


@pytest.mark.parametrize("knob", sorted(_MG2_UNREAD))
def test_mg2_mode_leaves_the_frozen_morrison_knobs_unread(knob):
    """Frozen by name in the CAM6 MG2 mode (resolved_inactive_fields): bitwise
    inert with the snow number on every fixture; control: the same fixtures
    move without it (single-moment snow: bulk riming, Cooper gate, m2005
    deposition floor, single-moment snow speed)."""
    f = _MG2_UNREAD[knob]
    assert all(_moves(knob, f, fx) == 0.0 for fx in _FIXTURES.values())
    assert any(_moves(knob, f, fx, snow_number=False) > 0.0
               for fx in _FIXTURES.values())


# --- the spectral bridge --------------------------------------------------------

def _spectral(with_snow_number):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        isothermal_rest_state_spectral)
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.combined import PhysicsConfig
    from legoesm.atmosphere.physics.convection import ConvectionConfig
    from legoesm.atmosphere.physics.microphysics import MicrophysicsConfig
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.radiation import RadiationConfig
    from legoesm.atmosphere.physics.turbulence import TurbulenceConfig
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    nlev = 6
    grid = create_gaussian_grid(8, dealiasing="quadratic")
    sigma = create_sigma_coordinate(nlev)
    shp = (grid.n_lat, grid.n_lon, nlev)
    top = (jnp.arange(nlev) < nlev // 2)[None, None, :] * jnp.ones(shp)
    tracers = {"q_v": jnp.maximum(jnp.full(shp, 6.0e-4), 2.0e-3 * top),
               "q_c": jnp.full(shp, 2.0e-4), "q_r": jnp.full(shp, 1.0e-5),
               "q_i": 1.0e-5 * top, "q_s": jnp.full(shp, 3.0e-4),
               "q_g": jnp.zeros(shp), "N_c": jnp.full(shp, 1.0e8),
               "N_r": jnp.full(shp, 1.0e3), "N_i": 1.0e4 * top}
    if with_snow_number:
        tracers["N_s"] = jnp.full(shp, 2.0e3)
    state = isothermal_rest_state_spectral(
        grid, sigma, T_init=255.0, p_s_init=1.0e5, perturbation_amplitude=0.5,
        tracers=tracers)
    cloud = CloudConfig(scheme="cam6_clubb")
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    cfg = PhysicsConfig(
        radiation=RadiationConfig(scheme="none", cloud_config=cloud),
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="clubb", clubb=CLUBBConfig()),
        microphysics=MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(warm_rain_scheme="kk2000",
                                    warm_rain_incloud=True)))
    ps = init_physics_state(int(grid.n_lat) * int(grid.n_lon), nlev, cfg)
    return cfg, cloud, grid, sigma, state, ps


def _bridge_call(monkeypatch, with_snow_number):
    from legoesm.atmosphere.physics.microphysics import integration as mi

    cfg, cloud, grid, sigma, state, ps = _spectral(with_snow_number)
    seen = {}
    real = mi.morrison_microphysics

    def spy(T, q_v, hyd, p_full, p_half, rho, dz, dt, *a, **k):
        out = real(T, q_v, hyd, p_full, p_half, rho, dz, dt, *a, **k)
        seen.update(hyd=hyd, rho=rho, dz=dz, out=out)
        return out
    monkeypatch.setattr(mi, "morrison_microphysics", spy)
    fn = mi.make_microphysics_physics(
        cfg.microphysics, "spectral_pe", 600.0, cloud_config=cloud,
        clubb_config=cfg.turbulence.clubb)
    tend, precip = fn(state, grid, sigma, phys_state=ps, return_sfc_precip=True)
    data = lambda t: np.asarray(t.data if hasattr(t, "data") else t)  # noqa: E731
    return state, {k: data(v) for k, v in tend.tracers.items()}, precip, seen


def test_the_spectral_bridge_reads_and_writes_the_snow_number(monkeypatch):
    """Every species the kernel updates, the snow number included, reaches the
    state the dycore integrates, and the water the bridge hands back closes
    against the surface precipitation it reports."""
    state, tend, precip, seen = _bridge_call(monkeypatch, True)
    out, shape = seen["out"], tend["q_v"].shape
    assert seen["hyd"].N_s is not None
    np.testing.assert_array_equal(
        np.asarray(seen["hyd"].N_s).reshape(shape), 2.0e3)
    np.testing.assert_array_equal(tend["N_s"],
                                  np.asarray(out.dN_s_dt).reshape(shape))
    assert np.abs(tend["N_s"]).max() > 0.0 and np.isfinite(tend["N_s"]).all()
    mass = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
    for name in mass:
        np.testing.assert_array_equal(
            tend[name], np.asarray(getattr(out, f"d{name}_dt")).reshape(shape))
    w = np.asarray(seen["rho"] * seen["dz"]).reshape(shape)
    column = sum(tend[n] for n in mass)
    resid = (column * w).sum(-1) + np.asarray(precip[0])
    scale = (np.abs(tend["q_s"]) * w).sum(-1).max()
    assert scale > 0 and np.abs(resid).max() <= 1e-12 * scale


def test_a_state_without_the_snow_number_runs_as_before(monkeypatch):
    """Lanes that seed no snow number (AIMIP, the compiled driver lanes) keep
    single-moment snow: nothing is read, nothing is written, no key appears."""
    state, tend, _, seen = _bridge_call(monkeypatch, False)
    assert seen["hyd"].N_s is None and seen["out"].dN_s_dt is None
    assert set(tend) == set(state.tracers) and "N_s" not in tend
