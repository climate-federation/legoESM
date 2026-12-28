"""The aerosol-aware WRF Thompson scheme (mp_physics=28) in the model.

``microphysics: thompson_aerosol`` carries droplet number (N_c), water-friendly
(nwfa) and ice-friendly aerosols (nifa).  The port itself is certified against
the Fortran elsewhere; these tests pin what the model adds: selection and
refusals, unit conversion, sources, number and water budgets, start values,
restart, and the response of a supercooled cloud to nifa with its gradient.
"""

from __future__ import annotations

import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import thompson as TA
from legoesm.atmosphere.physics.microphysics.config import (
    MicrophysicsConfig,
    ThompsonAerosolConfig,
    ThompsonConfig,
    validate_thompson_aerosol_config,
)
from legoesm.atmosphere.physics.microphysics.integration import (
    get_microphysics_fn,
    make_microphysics_physics,
    min_tracer_slots,
    require_thompson_tracers,
)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_air_density
from legoesm.atmosphere.physics.microphysics.thompson_wrf_aerosol import wrf_aerosol_profiles
from legoesm.core.conservation import is_borrow_eligible_tracer
from legoesm.core.param_overrides import apply_param_overrides
from legoesm.core.tracers import (
    checkpoint_option_tracers,
    make_full_moisture_registry,
    option_tracers,
)
from legoesm.driver.config import (
    DycoreConfig,
    ExperimentConfig,
    GridConfig,
    OutputConfig,
    experiment_config_from_dict,
    experiment_config_to_dict,
)
from legoesm.driver.physics_pipeline import moisture_registry_for

SCHEME = "thompson_aerosol"
DT = 60.0
SPECIES = ("q_c", "q_r", "q_i", "q_s", "q_g")


# ---------------------------------------------------------------------------
# selection, configuration, refusals
# ---------------------------------------------------------------------------

def test_dispatch_registry_and_units():
    leaf = ThompsonAerosolConfig(nifa_surface_source=2.0)
    cfg = MicrophysicsConfig(scheme=SCHEME, thompson_aerosol=leaf)
    name, fn, got = get_microphysics_fn(cfg)
    assert name == SCHEME and callable(fn) and got is leaf
    # the scheme without aerosols keeps its own config and nine tracers
    assert isinstance(get_microphysics_fn(MicrophysicsConfig(scheme="thompson"))[2], ThompsonConfig)
    assert option_tracers(MicrophysicsConfig(scheme="thompson")) == ()
    registry = moisture_registry_for(SCHEME)
    assert registry.names == (*make_full_moisture_registry().names, "nwfa", "nifa")
    assert registry.n_tracers == min_tracer_slots(SCHEME) == 11
    for tracer in registry.tracers[-2:]:
        assert tracer.units == "1/kg" and tracer.transported and tracer.positive_definite
        assert is_borrow_eligible_tracer(tracer.name)
    assert checkpoint_option_tracers({"q_v", "nwfa", "nifa"}) == ("nwfa", "nifa")
    for carried in (set(registry.names) - {"nifa"}, 10):
        with pytest.raises(ValueError, match="nifa"):
            require_thompson_tracers(SCHEME, carried)
    require_thompson_tracers(SCHEME, registry.names)


@pytest.mark.parametrize("bad, match", [
    ({"aer_init_opt": 3}, "aer_init_opt"),
    ({"nwfa_init_scale": -1.0}, "nwfa_init_scale"),
    ({"nwfa_surface_source": float("nan")}, "nwfa_surface_source"),
    ({"nifa_surface_source": -1.0}, "nifa_surface_source"),
    ({"nifa_layer_source": 5.0}, "nifa_layer_p_top_pa"),
    ({"nifa_layer_source": 5.0, "nifa_layer_p_top_pa": 9e4, "nifa_layer_p_bottom_pa": 8e4},
     "nifa_layer_p_top_pa"),
    ({"cloud_sedimentation_to_precip": 1}, "cloud_sedimentation_to_precip"),
])
def test_unusable_settings_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_thompson_aerosol_config(ThompsonAerosolConfig(**bad))


def _experiment(**kw):
    base = dict(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        days=301.0 / 86400.0, dataset="analytical", distributed=False,
        n_devices=1, turbulence="none", radiation="none", convection="none",
        microphysics=SCHEME, gravity_wave_drag="none", cloud_scheme="none",
        precision="fp64")
    return ExperimentConfig(**{**base, **kw})


def test_experiment_block_round_trips_and_refuses():
    block = ThompsonAerosolConfig(nifa_layer_source=20.0, nifa_layer_p_top_pa=8.5e4,
                                  nifa_layer_p_bottom_pa=9.5e4)
    cfg = _experiment(thompson_aerosol=block)
    cfg.validate_strict()
    stored = json.loads(json.dumps(experiment_config_to_dict(cfg)))
    assert experiment_config_from_dict(stored).thompson_aerosol == block
    assert "thompson_aerosol" not in experiment_config_to_dict(_experiment())
    stored["thompson_aerosol"]["nifa_layer_rate"] = 1.0
    with pytest.raises(ValueError, match="nifa_layer_rate"):
        experiment_config_from_dict(stored)
    with pytest.raises(ValueError, match="requires microphysics='thompson_aerosol'"):
        _experiment(microphysics="thompson", thompson_aerosol=block).validate_strict()
    with pytest.raises(ValueError, match="aer_init_opt"):
        _experiment(thompson_aerosol=ThompsonAerosolConfig(aer_init_opt=7)).validate_strict()


@pytest.mark.parametrize("grid, dycore", [
    (GridConfig(grid_type="latlon"), DycoreConfig(discretization="latlon_cgrid")),
    (GridConfig(grid_type="mpas", resolution=3), DycoreConfig(
        discretization="mpas", model_type="nonhydrostatic")),
])
def test_other_driver_lanes_refuse(grid, dycore):
    with pytest.raises(ValueError, match="runs on the hydrostatic MPAS lane"):
        _experiment(grid=grid, dycore=dycore).validate_strict()


@pytest.mark.parametrize("model_type", ["nonhydrostatic", "plane", "mpas_nh", "spectral_pe"])
def test_other_factory_lanes_refuse(model_type):
    with pytest.raises(ValueError, match="hydrostatic/mpas lanes only"):
        make_microphysics_physics(MicrophysicsConfig(scheme=SCHEME), model_type, DT)
    # the scheme without aerosols still builds there
    assert callable(make_microphysics_physics(MicrophysicsConfig(scheme="thompson"), model_type, DT))


# ---------------------------------------------------------------------------
# unit conversion and sources, on the adapter
# ---------------------------------------------------------------------------

def _columns(nlev=20):
    """Two moist columns with some of every species, top level first."""
    ph = jnp.linspace(4.0e4, 1.0e5, nlev + 1)[None, :] * jnp.asarray([[1.0], [0.8]])
    p = 0.5 * (ph[:, 1:] + ph[:, :-1])
    T = 288.0 * (p / 1.0e5) ** 0.19
    q = 5.0e-3 * (p / 1.0e5) ** 3
    one = jnp.ones_like(T)
    hyd = HydrometeorState(
        q_c=2e-4 * one, q_r=1e-5 * one, q_i=1e-5 * one, q_s=1e-5 * one, q_g=1e-6 * one,
        N_c=8e7 * one, N_r=1e3 * one, N_i=1e4 * one, nwfa=3e8 * one, nifa=2e6 * one)
    return T, q, hyd, p, ph, 0.1 * one, jnp.asarray([0.0, 1800.0])


def _unchanged(received):
    """A kernel that changes nothing but adds the surface sources as WRF's
    driver does, and records what it was given."""
    def step(T, p, dz, w, *r, dt=None, n_sed_max, cloud_sed_to_rain, **aer):
        qv, qc, qi, qr, qs, qg, ni, nr, dt_ = (*r, dt) if dt is not None else r
        received.update(aer, T=T, p=p, dz=dz, qv=qv, dt=dt_)
        zero = jnp.zeros(T.shape[0])
        out = {"T": T, "qv": qv, "qc": qc, "qi": qi, "qr": qr, "qs": qs, "qg": qg, "ni": ni,
               "nr": nr, "nc": aer["nc"],
               "nwfa": aer["nwfa"].at[:, 0].add(aer["nwfa2d"] * dt_),
               "nifa": aer["nifa"].at[:, 0].add(aer["nifa2d"] * dt_),
               "pptrain": zero, "pptsnow": zero, "pptgraul": zero, "pptice": zero}
        return type("Out", (), out)
    return step


def _run_unchanged(monkeypatch, config):
    received = {}
    monkeypatch.setattr(TA, "thompson_wrf_step", _unchanged(received))
    T, q, hyd, p, ph, w, z_sfc = _columns()
    out = TA.thompson_microphysics(T, q, hyd, p, ph, None, None, DT, config, w=w, z_sfc=z_sfc)
    return received, out, (T, q, hyd, p, ph, z_sfc)


def _column_sum(rate, ph):
    return np.asarray(jnp.sum(rate * (ph[:, 1:] - ph[:, :-1]), axis=-1) / constants.g)


def test_numbers_reach_the_kernel_per_kg_dry_air_and_come_back(monkeypatch):
    got, out, (T, q, hyd, p, ph, _) = _run_unchanged(
        monkeypatch, ThompsonAerosolConfig(nwfa_surface_source=0.0, aer_init_opt=2))
    dry = 1.0 - q - sum(getattr(hyd, k) for k in SPECIES)
    up = lambda x: np.asarray(x)[:, ::-1]                      # noqa: E731
    np.testing.assert_allclose(got["nwfa"], up(hyd.nwfa / dry), rtol=1e-14)
    np.testing.assert_allclose(got["nifa"], up(hyd.nifa / dry), rtol=1e-14)
    rho = thompson_air_density(got["T"], got["p"], got["qv"])
    np.testing.assert_allclose(got["nc"], up(hyd.N_c) / rho, rtol=1e-14)
    assert got["aer_init_opt"] == 2
    # nothing happened in the kernel: the round trip is the identity
    for rate, held in ((out.dN_c_dt, hyd.N_c), (out.dnwfa_dt, hyd.nwfa),
                       (out.dnifa_dt, hyd.nifa), (out.dN_i_dt, hyd.N_i)):
        assert float(jnp.max(jnp.abs(rate * DT / held))) <= 4e-16


def test_sources_add_the_number_they_promise(monkeypatch):
    top, bottom, rate, sfc_a, sfc_i = 6.03e4, 7.41e4, 25.0, 3.0e4, 40.0
    config = ThompsonAerosolConfig(
        nwfa_surface_source=sfc_a, nifa_surface_source=sfc_i, nifa_layer_source=rate,
        nifa_layer_p_top_pa=top, nifa_layer_p_bottom_pa=bottom)
    _, out, (*_, ph, _) = _run_unchanged(monkeypatch, config)
    low = np.asarray(ph[:, -1] - ph[:, -2]) / constants.g      # kg/m2 of the lowest layer
    np.testing.assert_allclose(_column_sum(out.dnwfa_dt, ph), sfc_a * low, rtol=1e-9)
    # the layer source does not depend on the vertical grid: rate * dp / g
    np.testing.assert_allclose(_column_sum(out.dnifa_dt, ph),
                               sfc_i * low + rate * (bottom - top) / constants.g, rtol=1e-9)
    outside = np.asarray((ph[:, :-1] >= bottom) | (ph[:, 1:] <= top))
    outside[:, -1] = False                                     # the surface source
    assert np.all(np.abs(np.asarray(out.dnifa_dt))[outside] <= 1e-8 * rate)


def test_default_emission_is_wrfs(monkeypatch):
    """nwfa_surface_source=None: WRF's emission from the default profile."""
    got, _, (T, q, hyd, p, ph, z_sfc) = _run_unchanged(
        monkeypatch, ThompsonAerosolConfig(nwfa_init_scale=0.5))
    w_level = np.asarray(z_sfc)[:, None] + np.cumsum(got["dz"], axis=1) - got["dz"]
    want = 0.5 * np.asarray(wrf_aerosol_profiles(jnp.asarray(w_level))[2])
    np.testing.assert_allclose(got["nwfa2d"], want, rtol=1e-13)
    assert np.all(want > 0.0)
    np.testing.assert_array_equal(got["nifa2d"], 0.0)


def test_start_values_follow_wrfs_profile():
    T, q, _, p, ph, _, z_sfc = _columns()
    start = TA.initial_aerosol_numbers(T, q, p, ph, z_sfc, ThompsonAerosolConfig(nifa_init_scale=10.0))
    dry = 1.0 - q
    rho = thompson_air_density(T[:, ::-1], p[:, ::-1], (q / dry)[:, ::-1])
    dz = ((ph[:, 1:] - ph[:, :-1]) * dry)[:, ::-1] / (constants.g * rho)
    nwfa, nifa, _ = wrf_aerosol_profiles(z_sfc[:, None] + jnp.cumsum(dz, axis=1) - dz)
    np.testing.assert_allclose(start["nwfa"], nwfa[:, ::-1] * dry, rtol=1e-13)
    np.testing.assert_allclose(start["nifa"], 10.0 * nifa[:, ::-1] * dry, rtol=1e-13)
    with pytest.raises(ValueError, match="nwfa = 0 everywhere"):
        TA.require_aerosols(jnp.zeros(3))


def test_start_droplet_number_is_wrfs():
    """make_DropletNumber: 30 um mean size in clean air (nu_c = 15 there)."""
    rho, q_c = 1.1, 3.0e-4
    n = float(TA.initial_droplet_number(q_c, 1.0e8 / rho, rho))
    lam = 19.0 / 30.0e-6
    want = q_c / (16.0 * 17.0 * 18.0) * lam**3 / (np.pi * constants.rho_water / 6.0)
    assert n == pytest.approx(want, rel=2e-3)
    assert float(TA.initial_droplet_number(0.0, 1.0e8, rho)) == 0.0
    # polluted air: smaller and many more droplets
    assert float(TA.initial_droplet_number(q_c, 1.2e10, rho)) > 5.0 * n


def test_missing_inputs_refuse():
    T, q, hyd, p, ph, w, z_sfc = _columns()
    with pytest.raises(ValueError, match="nwfa and nifa"):
        TA.thompson_microphysics(T, q, hyd._replace(nifa=None), p, ph, None, None, DT,
                                 ThompsonAerosolConfig(), w=w, z_sfc=z_sfc)
    with pytest.raises(ValueError, match="z_sfc"):
        TA.thompson_microphysics(T, q, hyd, p, ph, None, None, DT, ThompsonAerosolConfig(), w=w)
    with pytest.raises(ValueError, match="vertical velocity"):
        TA.thompson_microphysics(T, q, hyd, p, ph, None, None, DT, ThompsonAerosolConfig(), z_sfc=z_sfc)


def test_traced_source_strength_reaches_the_tendency(monkeypatch):
    """The seeding strength is a traced value through apply_param_overrides."""
    monkeypatch.setattr(TA, "thompson_wrf_step", _unchanged({}))
    T, q, hyd, p, ph, w, z_sfc = _columns()
    base = ThompsonAerosolConfig(nwfa_surface_source=0.0, nifa_layer_p_top_pa=6e4,
                                 nifa_layer_p_bottom_pa=7e4)

    def total(strength):
        config = apply_param_overrides(base, strength)
        out = TA.thompson_microphysics(T, q, hyd, p, ph, None, None, DT, config, w=w, z_sfc=z_sfc)
        return jnp.sum(out.dnifa_dt * (ph[:, 1:] - ph[:, :-1])) / constants.g

    grad = jax.jit(jax.grad(total))({"nifa_layer_source": 3.0, "nifa_surface_source": 2.0})
    assert float(grad["nifa_layer_source"]) == pytest.approx(2 * 1e4 / constants.g, rel=1e-6)
    low = float(jnp.sum(ph[:, -1] - ph[:, -2])) / constants.g
    assert float(grad["nifa_surface_source"]) == pytest.approx(low, rel=1e-6)
