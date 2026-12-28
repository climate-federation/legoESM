"""The aerosol-aware WRF Thompson scheme (mp_physics=28) in the model.

``microphysics: thompson_aerosol`` carries droplet number (N_c), water-friendly
(nwfa) and ice-friendly aerosols (nifa).  The port itself is certified against
the Fortran in test_thompson_wrf_aerosol_oracle.py; these tests pin what the
model adds: selection and refusals, unit conversion (on the same Fortran
columns), sources, number and water budgets, start values, transport and
restart on MPAS, and the response of a supercooled cloud to nifa with its
gradient.  Comparisons with the Fortran select ``smoothing="wrf"``; everything
else runs the smooth default (its own tests: test_thompson_wrf_smooth.py).
"""

from __future__ import annotations

import json

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.forcing.scm.scm import with_prescribed_w
from legoesm.atmosphere.physics._shared import compute_rho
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
from legoesm.atmosphere.physics.microphysics.thompson_wrf import (
    thompson_air_density,
    thompson_wrf_step,
)
from legoesm.atmosphere.physics.microphysics.thompson_wrf_aerosol import wrf_aerosol_profiles
from legoesm.atmosphere.physics.microphysics.thompson_wrf_smooth import (
    THOMPSON_HARD,
    ThompsonSmoothing,
)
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
from legoesm.driver.model_driver import ModelDriver
from legoesm.driver.physics_pipeline import moisture_registry_for
from scripts.plot import plot_thompson_aerosol_column as C
from tests.unit.test_thompson_adapter import _FIN, _FIX, _TOL, _host, _rel

_AEROSOL_FIX = _FIX.with_name("thompson_wrf_aerosol.npz")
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
    ({"smoothing": "hard"}, "smoothing must be 'smooth', 'wrf'"),
    ({"smoothing": 0.0}, "smoothing must be 'smooth', 'wrf'"),
    ({"smoothing": {"temperature_width": 1.0}}, "temperature_width"),
    ({"smoothing": ThompsonSmoothing(temperature_width_K=-1.0)}, "temperature_width_K"),
])
def test_unusable_settings_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        validate_thompson_aerosol_config(ThompsonAerosolConfig(**bad))


@pytest.mark.parametrize("choice, want", [
    ({}, ThompsonSmoothing()),
    ({"smoothing": "wrf"}, THOMPSON_HARD),
    ({"smoothing": ThompsonSmoothing(number_rel_width=0.2)}, ThompsonSmoothing(number_rel_width=0.2)),
])
def test_smoothing_choice_reaches_the_kernel(monkeypatch, choice, want):
    """The default is the smooth form; WRF's own switches are asked for."""
    assert _run(monkeypatch, ThompsonAerosolConfig(**choice))[0]["smoothing"] == want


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
    # a block of widths, as a deck gives it, comes back as the same widths
    stored["thompson_aerosol"]["smoothing"] = {"temperature_width_K": 2.0}
    wide = experiment_config_from_dict(stored)
    assert wide.thompson_aerosol.smoothing == ThompsonSmoothing(temperature_width_K=2.0)
    again = json.loads(json.dumps(experiment_config_to_dict(wide)))
    assert experiment_config_from_dict(again) == wide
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


def test_clubb_may_mix_the_aerosols_of_a_run():
    """The how-to's settings for a source at the surface pass the driver's checks and
    reach CLUBB (what the mixing does: test_clubb_hydrometeor_mixing.py)."""
    from legoesm.driver.physics_pipeline import turbulence_config_for
    cfg = _experiment(turbulence="clubb", clubb_prognostic=True, clubb_hydrometeor_mixing="cam6")
    cfg.validate_strict()
    assert turbulence_config_for(cfg).clubb.hydrometeor_mixing == "cam6"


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
    """Two moist columns with some of every species, top level first:
    ``(T, q_v, hydrometeors, p_full, p_half, rho, w, z_sfc)``."""
    ph = jnp.linspace(4.0e4, 1.0e5, nlev + 1)[None, :] * jnp.asarray([[1.0], [0.8]])
    p = 0.5 * (ph[:, 1:] + ph[:, :-1])
    T = 288.0 * (p / 1.0e5) ** 0.19
    q = 5.0e-3 * (p / 1.0e5) ** 3
    one = jnp.ones_like(T)
    hyd = HydrometeorState(
        q_c=2e-4 * one, q_r=1e-5 * one, q_i=1e-5 * one, q_s=1e-5 * one, q_g=1e-6 * one,
        N_c=8e7 * one, N_r=1e3 * one, N_i=1e4 * one, nwfa=3e8 * one, nifa=2e6 * one)
    return T, q, hyd, p, ph, compute_rho(T, p, q), 0.1 * one, jnp.asarray([0.0, 1800.0])


def _run(monkeypatch, config):
    """One adapter call on :func:`_columns` with the kernel's arguments and
    result recorded: ``(kwargs, positional, kernel output, adapter output, state)``."""
    seen = []
    kernel = TA.thompson_wrf_step
    monkeypatch.setattr(TA, "thompson_wrf_step", lambda *a, **kw: seen.append(
        (kw, a, kernel(*a, **kw))) or seen[-1][2])
    T, q, hyd, p, ph, rho, w, z_sfc = _columns()
    out = TA.thompson_microphysics(T, q, hyd, p, ph, rho, None, DT, config, w=w, z_sfc=z_sfc)
    return (*seen[0], out, (T, q, hyd, rho, z_sfc))


def _column_sum(rate, ph):
    return np.asarray(jnp.sum(rate * (ph[:, 1:] - ph[:, :-1]), axis=-1) / constants.g)


def test_numbers_reach_the_kernel_per_kg_dry_air_and_come_back(monkeypatch):
    got, _, o, out, (T, q, hyd, rho, _) = _run(
        monkeypatch, ThompsonAerosolConfig(nwfa_surface_source=0.0, aer_init_opt=2))
    dry = 1.0 - q - sum(getattr(hyd, k) for k in SPECIES)
    up = lambda x: np.asarray(x)[:, ::-1]                      # noqa: E731
    assert got["aer_init_opt"] == 2
    for name, to_kernel in (("nc", up(1.0 / (rho * dry))), ("nwfa", up(1.0 / dry)),
                            ("nifa", up(1.0 / dry))):
        held = getattr(hyd, "N_c" if name == "nc" else name)
        rate = getattr(out, "dN_c_dt" if name == "nc" else f"d{name}_dt")
        np.testing.assert_allclose(got[name], up(held) * to_kernel, rtol=1e-14)
        # there and back is the identity, so the tendency is the kernel's change
        change = (np.asarray(getattr(o, name)) - np.asarray(got[name])) / to_kernel
        np.testing.assert_allclose(up(rate) * DT, change, rtol=0,
                                   atol=1e-14 * float(jnp.max(held)))
        assert np.max(np.abs(change)) > 0.0


def _clear():
    """The columns of :func:`_columns` without condensate: no process runs."""
    T, q, hyd, *rest = _columns()
    zero = jnp.zeros_like(T)
    return T, q, hyd._replace(**{k: zero for k in (*SPECIES, "N_c", "N_r", "N_i")}), *rest


def test_sources_add_the_number_they_promise():
    top, bottom, rate, sfc_a, sfc_i = 6.03e4, 7.41e4, 25.0, 3.0e4, 40.0
    config = ThompsonAerosolConfig(
        nwfa_surface_source=sfc_a, nifa_surface_source=sfc_i, nifa_layer_source=rate,
        nifa_layer_p_top_pa=top, nifa_layer_p_bottom_pa=bottom)
    T, q, hyd, p, ph, rho, w, z_sfc = _clear()
    out = TA.thompson_microphysics(T, q, hyd, p, ph, rho, None, DT, config, w=w, z_sfc=z_sfc)
    low = np.asarray(ph[:, -1] - ph[:, -2]) / constants.g      # kg/m2 of the lowest layer
    np.testing.assert_allclose(_column_sum(out.dnwfa_dt, ph), sfc_a * low, rtol=1e-9)
    # the layer source does not depend on the vertical grid: rate * dp / g
    np.testing.assert_allclose(_column_sum(out.dnifa_dt, ph),
                               sfc_i * low + rate * (bottom - top) / constants.g, rtol=1e-9)
    outside = np.array((ph[:, :-1] >= bottom) | (ph[:, 1:] <= top))
    outside[:, -1] = False                                     # the surface source
    np.testing.assert_allclose(np.asarray(out.dnifa_dt)[outside], 0.0, atol=1e-8 * rate)


def test_default_emission_is_wrfs(monkeypatch):
    """nwfa_surface_source=None: WRF's emission from the default profile,
    which reads the height of each layer's lower interface above sea level."""
    got, (_, _, dz, *_), _, _, (*_, z_sfc) = _run(
        monkeypatch, ThompsonAerosolConfig(nwfa_init_scale=0.5))
    w_level = np.asarray(z_sfc)[:, None] + np.cumsum(dz, axis=1) - dz
    want = 0.5 * np.asarray(wrf_aerosol_profiles(jnp.asarray(w_level))[2])
    np.testing.assert_allclose(got["nwfa2d"], want, rtol=1e-13)
    assert np.all(want > 0.0)
    np.testing.assert_array_equal(got["nifa2d"], 0.0)


def test_start_values_follow_wrfs_profile():
    T, q, h, p, ph, *_, z_sfc = _columns()
    start = TA.initial_aerosol_numbers(
        T, q, h.q_c, p, ph, z_sfc, ThompsonAerosolConfig(nifa_init_scale=10.0))
    dry = 1.0 - q - h.q_c
    rho = thompson_air_density(T[:, ::-1], p[:, ::-1], (q / dry)[:, ::-1])
    dz = ((ph[:, 1:] - ph[:, :-1]) * dry)[:, ::-1] / (constants.g * rho)
    nwfa, nifa, _ = wrf_aerosol_profiles(z_sfc[:, None] + jnp.cumsum(dz, axis=1) - dz)
    np.testing.assert_allclose(start["nwfa"], nwfa[:, ::-1] * dry, rtol=1e-13)
    np.testing.assert_allclose(start["nifa"], 10.0 * nifa[:, ::-1] * dry, rtol=1e-13)
    TA.require_aerosols(start["nwfa"])
    with pytest.raises(ValueError, match="nwfa = 0 in a whole column"):
        TA.require_aerosols(start["nwfa"].at[1].set(0.0))


def test_start_droplet_number_is_wrfs():
    """make_DropletNumber: 30 um mean size and nu_c = 15 in clean air, 10 um at
    1e10 aerosols per m3, where NINT(2.5) = 3."""
    rho, q_c = 1.1, 3.0e-4
    am_r = np.pi * constants.rho_water / 6.0
    n = float(TA.initial_droplet_number(q_c, 1.0e8 / rho, rho))
    assert n == pytest.approx(q_c / (16.0 * 17.0 * 18.0) * (19.0 / 30.0e-6)**3 / am_r, rel=2e-3)
    assert float(TA.initial_droplet_number(q_c, 1.0e10, 1.0)) == pytest.approx(
        q_c / (4.0 * 5.0 * 6.0) * (7.0 / 10.0e-6)**3 / am_r, rel=2e-3)
    assert float(TA.initial_droplet_number(0.0, 1.0e8, rho)) == 0.0
    # polluted air: smaller and many more droplets
    assert float(TA.initial_droplet_number(q_c, 1.2e10, rho)) > 5.0 * n


def test_missing_inputs_refuse():
    T, q, hyd, p, ph, rho, w, z_sfc = _columns()

    def call(hyd=hyd, rho=rho, **kw):
        return TA.thompson_microphysics(T, q, hyd, p, ph, rho, None, DT, ThompsonAerosolConfig(), **kw)

    for bad in (dict(hyd=hyd._replace(nifa=None), w=w, z_sfc=z_sfc),
                dict(rho=None, w=w, z_sfc=z_sfc), dict(w=w)):
        with pytest.raises(ValueError, match="nwfa and nifa, the density rho .* surface height z_sfc"):
            call(**bad)
    with pytest.raises(ValueError, match="vertical velocity"):
        call(z_sfc=z_sfc)


def test_traced_source_strength_reaches_the_tendency():
    """The seeding strength is a traced value through apply_param_overrides."""
    T, q, hyd, p, ph, rho, w, z_sfc = _clear()
    base = ThompsonAerosolConfig(nwfa_surface_source=0.0, nifa_layer_p_top_pa=6e4,
                                 nifa_layer_p_bottom_pa=7e4)

    def total(strength):
        config = apply_param_overrides(base, strength)
        out = TA.thompson_microphysics(T, q, hyd, p, ph, rho, None, DT, config, w=w, z_sfc=z_sfc)
        return jnp.sum(out.dnifa_dt * (ph[:, 1:] - ph[:, :-1])) / constants.g

    grad = jax.jit(jax.grad(total))({"nifa_layer_source": 3.0, "nifa_surface_source": 2.0})
    assert float(grad["nifa_layer_source"]) == pytest.approx(2 * 1e4 / constants.g, rel=1e-6)
    low = float(jnp.sum(ph[:, -1] - ph[:, -2])) / constants.g
    assert float(grad["nifa_surface_source"]) == pytest.approx(low, rel=1e-6)


# ---------------------------------------------------------------------------
# the columns of the compiled WRF scheme, through the adapter
# ---------------------------------------------------------------------------

#: (fixture set, smoothing): the budgets of both forms on the Fortran's columns.
CASES = [("dt300", "wrf"), ("guess", "wrf"), ("dt300", "smooth"), ("guess", "smooth")]


def _fortran(tag):
    """``(inputs, outputs, dt, aer_init_opt)`` of one fixture set."""
    f = np.load(_AEROSOL_FIX)
    take = lambda pre, names: {k: jnp.asarray(f[f"{tag}_{pre}{k}"]) for k in names}   # noqa: E731
    a = take("", (*_FIN, "nc", "nwfa", "nifa", "nwfa2d", "nifa2d"))
    ref = {**take("out_", ("T", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa")),
           **take("ten_", ("nwfaten", "nifaten")),
           **take("", ("pptrain", "pptsnow", "pptgraul", "pptice"))}
    return a, ref, float(f[f"{tag}_dt"]), int(f[f"{tag}_aer_init_opt"])


def _reference(tag, form):
    """:func:`_fortran`, with the kernel's own outputs for the smooth form."""
    a, ref, dt, opt = _fortran(tag)
    if form == "smooth":
        numbers = {k: a[k] for k in ("nc", "nwfa", "nifa", "nwfa2d", "nifa2d")}
        o = thompson_wrf_step(
            *(a[k] for k in _FIN), dt, **numbers, aer_init_opt=opt, cloud_sed_to_rain=False,
            n_sed_max=ThompsonAerosolConfig().sed_substeps_max)
        ref = {k: getattr(o, k) for k in ref}
    return a, ref, dt, opt


def _wet(a):
    return 1.0 + sum(a[k] for k in ("qv", "qc", "qi", "qr", "qs", "qg"))


def _adapt(a, dt, opt, form="wrf", to_rain=False):
    """The adapter on the fixture's columns: ``(output, host inputs)``;
    ``to_rain=False`` is WRF, which books settling cloud water nowhere."""
    T, qv, hyd, p, ph, w = _host(a)
    fl = lambda x: x[:, ::-1]                                  # noqa: E731
    wet, rho = _wet(a), thompson_air_density(a["T"], a["p"], a["qv"])
    hyd = hyd._replace(N_c=fl(a["nc"] * rho), nwfa=fl(a["nwfa"] / wet), nifa=fl(a["nifa"] / wet))
    config = ThompsonAerosolConfig(
        aer_init_opt=opt, cloud_sedimentation_to_precip=to_rain, smoothing=form,
        nwfa_surface_source=a["nwfa2d"] / wet[:, 0], nifa_surface_source=a["nifa2d"] / wet[:, 0])
    out = TA.thompson_microphysics(T, qv, hyd, p, ph, fl(rho * wet), None, dt, config, w=w,
                                   z_sfc=jnp.zeros(T.shape[0]))
    return out, (T, qv, hyd, ph)


@pytest.mark.parametrize("tag", ["dt300", "guess"])
def test_adapter_returns_the_fortrans_columns(tag):
    """Host units in, host units out: the state after one step is WRF's."""
    a, ref, dt, opt = _fortran(tag)
    out, (T, qv, h, _) = _adapt(a, dt, opt)
    fl = lambda x: np.asarray(x)[:, ::-1]                      # noqa: E731
    wet, rho = _wet(a), thompson_air_density(a["T"], a["p"], a["qv"])
    assert _rel(T + dt * out.dT_dt, fl(ref["T"])) <= _TOL
    for host, rate, name, factor in (
            (qv, out.dq_v_dt, "qv", 1 / wet), (h.q_c, out.dq_c_dt, "qc", 1 / wet),
            (h.q_r, out.dq_r_dt, "qr", 1 / wet), (h.q_i, out.dq_i_dt, "qi", 1 / wet),
            (h.q_s, out.dq_s_dt, "qs", 1 / wet), (h.q_g, out.dq_g_dt, "qg", 1 / wet),
            (h.N_i, out.dN_i_dt, "ni", 1 / wet), (h.N_r, out.dN_r_dt, "nr", rho),
            (h.N_c, out.dN_c_dt, "nc", rho), (h.nwfa, out.dnwfa_dt, "nwfa", 1 / wet),
            (h.nifa, out.dnifa_dt, "nifa", 1 / wet)):
        assert _rel(host + dt * rate, fl(ref[name] * factor)) <= _TOL, name
    assert _rel(out.precipitation * dt, sum(ref[k] for k in (
        "pptrain", "pptsnow", "pptgraul", "pptice"))) <= _TOL


#: Largest share of a column's number that the bounds add in one step, either form.
_BOUNDS_GAIN = {("dt300", "nwfa"): 0.089, ("dt300", "nifa"): 0.022,
                ("guess", "nwfa"): 3e-6, ("guess", "nifa"): 3e-6}


def _dry_mass(a):
    """Dry air of each layer of the fixture's columns [kg/m2]."""
    return np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"])


@pytest.mark.parametrize("tag, form", CASES)
def test_column_number_budget(tag, form):
    """Column number change = surface source + the scheme's own tendency
    (activation, nucleation, scavenging, release by evaporation) + what the
    bounds on nwfa and nifa add or remove, to round-off."""
    a, ref, dt, opt = _reference(tag, form)
    out, (_, _, h, ph) = _adapt(a, dt, opt, form)
    mass = _dry_mass(a)
    for name in ("nwfa", "nifa"):
        start = np.asarray(a[name])
        process = dt * np.asarray(ref[f"{name}ten"])
        source = dt * np.asarray(a[f"{name}2d"])
        bounds = np.asarray(ref[name]) - start - process
        bounds[:, 0] -= source
        number = np.sum(start * mass, axis=1)
        change = dt * _column_sum(getattr(out, f"d{name}_dt"), ph)
        total = np.sum((process + bounds) * mass, axis=1) + source * mass[:, 0]
        np.testing.assert_allclose(change / number, total / number, rtol=0, atol=1e-12)
        assert np.max(np.abs(np.sum(process * mass, axis=1)) / number) > 1e-3
        moved = np.abs(bounds) > 1e-9 * np.max(start)
        gain = np.sum(np.where(moved, bounds, 0.0) * mass, axis=1) / number
        print(tag, form, name, "cells moved by the bounds:", int(np.sum(moved)), "column gain up to",
              gain.max(), "loss up to", gain.min())
        # not a closed budget, as in WRF: the sizes the how-to quotes (the loss is
        # the upper bound, in the two columns that start above it)
        assert 0.0 < gain.max() <= _BOUNDS_GAIN[tag, name]


@pytest.mark.parametrize("tag, form", CASES)
def test_numbers_change_hands_without_loss(tag, form):
    """What droplets, rain and crystals gain in the host's column is what the
    scheme gave them, on the same layer mass as the aerosols."""
    a, ref, dt, opt = _reference(tag, form)
    out, (_, _, h, ph) = _adapt(a, dt, opt, form)
    mass = _dry_mass(a)
    rho = np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]) * _wet(a))[:, ::-1]
    for name, rate in (("nc", out.dN_c_dt / rho), ("nr", out.dN_r_dt / rho), ("ni", out.dN_i_dt)):
        given = np.sum((np.asarray(ref[name]) - np.asarray(a[name])) * mass, axis=1)
        scale = np.sum(np.asarray(ref[name] + a[name]) * mass, axis=1) + 1.0
        np.testing.assert_allclose(dt * _column_sum(rate, ph) / scale, given / scale, rtol=0, atol=1e-10)


@pytest.mark.parametrize("tag, form", CASES)
def test_water_error_is_the_schemes_own(tag, form):
    """The adapter adds no water error to the scheme's own on any column.  WRF
    makes water where rain meets snow or cloud ice, lets rain fall through layers
    of another mass and loses the cloud water that settles out of the column (fog).
    The default form, with that water booked as rain, closes every column to
    round-off, also "dry" with its negative input vapour."""
    a, ref, dt, opt = _reference(tag, form)
    names = [str(n) for n in np.load(_AEROSOL_FIX)[f"{tag}_names"]]
    sp = ("qv", "qc", "qi", "qr", "qs", "qg")
    wrf = np.sum(np.asarray(sum(ref[k] - a[k] for k in sp)) * _dry_mass(a), axis=1) + np.asarray(
        sum(ref[k] for k in ("pptrain", "pptsnow", "pptgraul", "pptice")))

    def error(to_rain):
        out, (_, qv, h, ph) = _adapt(a, dt, opt, form, to_rain)
        rates = (out.dq_v_dt, out.dq_c_dt, out.dq_r_dt, out.dq_i_dt, out.dq_s_dt, out.dq_g_dt)
        return (dt * (_column_sum(sum(rates), ph) + np.asarray(out.precipitation)),
                _column_sum(qv + sum(getattr(h, k) for k in SPECIES), ph))

    left, held = error(False)
    np.testing.assert_allclose(left / held, wrf / held, rtol=0, atol=1e-12)
    arctic = [i for i, n in enumerate(names) if n.startswith("arctic")]
    fog = names.index("fog")
    assert len(arctic) >= 5 and np.max(np.abs(left[arctic])) < 1e-6      # [kg/m2] of 1.5 to 4
    booked = error(True)[0]
    worst = np.max(np.abs(booked / held))
    assert worst < 1e-11 if form == "smooth" else worst > 1e-2
    print(tag, form, "fog", left[fog], booked[fog], "largest", names[int(np.argmax(np.abs(left)))],
          left[np.argmax(np.abs(left))], "with settling water booked", worst)
    assert left[fog] < -5e-4 and abs(booked[fog]) < 1e-6


# ---------------------------------------------------------------------------
# a supercooled cloud in the single column
# ---------------------------------------------------------------------------

def _final_paths(nsteps, **how):
    """options -> liquid and ice water path [kg/m2] after nsteps."""
    layer = {k: v for k, v in C.SEEDING.items() if k != "nifa_layer_source"}

    def final(options):
        config = apply_param_overrides(ThompsonAerosolConfig(**layer), options)
        paths, _ = C.run(C.supercooled_column(config), nsteps, **how)
        return paths["liquid"][-1], paths["ice"][-1]
    return final


def test_more_ice_friendly_aerosol_leaves_less_liquid():
    final = jax.jit(_final_paths(60))
    liquid, ice = zip(*(final({"nifa_init_scale": s, "nifa_layer_source": q})
                        for s, q in ((0.1, 0.0), (1.0, 0.0), (1.0, 2.0e3), (10.0, 0.0))))
    print("liquid", [float(x) for x in liquid], "ice", [float(x) for x in ice])
    assert all(b < 0.98 * a for a, b in zip(liquid, liquid[1:]))


def test_liquid_water_path_gradient_matches_finite_differences():
    """The derivative of the run, for the start value and for the seeding (the
    surface source stays below this cloud: the column has no mixing): forward
    mode over 20 steps, and reverse mode over 3, stepped in Python because the
    compiled reverse loop takes 45 GB to compile."""
    at = {"nifa_init_scale": 1.0, "nifa_layer_source": 2.0e3}

    def slopes(nsteps):
        path = jax.jit(lambda x: _final_paths(nsteps)(x)[0])
        ends = {k: [float(path({**at, k: v * (1.0 + e)})) for e in (1e-3, -1e-3)] for k, v in at.items()}
        return {k: (up - low) / (2e-3 * at[k]) for k, (up, low) in ends.items()}

    forward = jax.jit(lambda x, dx: jax.jvp(lambda y: _final_paths(20)(y)[0], (x,), (dx,))[1])
    got = {k: float(forward(at, {j: 1.0 * (j == k) for j in at})) for k in at}
    back = jax.grad(lambda x: _final_paths(3, scan=False)(x)[0])(at)
    for nsteps, grad in ((20, got), (3, back)):
        for name, slope in slopes(nsteps).items():
            print(nsteps, name, float(grad[name]), slope)
            assert slope < 0.0 and float(grad[name]) == pytest.approx(slope, rel=1e-5, abs=0.0), name


def test_column_closes_water_and_energy_like_the_scheme_without_aerosols():
    """On a state of the run (30 min): column water to 1e-8, and moist enthalpy
    with constant latent heats (WRF's follow the temperature, so not to
    round-off) as well as microphysics='thompson' on the same state."""
    scm = C.supercooled_column()
    state = C.run(scm, 30)[1]
    ph = scm.sigma_coord.pressure_at_half(state.p_s.data.reshape(1))
    phys = with_prescribed_w(scm.phys_state, scm.forcing, 0.0, state)
    column = lambda x: float(_column_sum(x.reshape(1, -1), ph)[0])   # noqa: E731
    left = {}
    for scheme in (SCHEME, "thompson"):
        out = make_microphysics_physics(MicrophysicsConfig(scheme=scheme), "hydrostatic", DT)(
            state, scm.grid, scm.sigma_coord, phys_state=phys)
        rate = {k: out.tracer_tendencies[k].data for k in ("q_v", *SPECIES)}
        solid = rate["q_i"] + rate["q_s"] + rate["q_g"]
        water = column(sum(rate.values())) + float(out.precip.data.reshape(()))
        held = column(sum(state.tracers[k].data for k in rate))
        heat = column(constants.c_pd * out.dT_dt.data + constants.L_v * rate["q_v"]
                      - constants.L_f * solid) - constants.L_f * float(out.precip_frozen.data.reshape(()))
        gross = column(jnp.abs(constants.L_v * rate["q_v"]) + jnp.abs(constants.L_f * solid))
        left[scheme] = heat / gross
        assert abs(DT * water) < 1e-8 * held, scheme
    print("enthalpy left over latent heat converted:", left)
    assert abs(left[SCHEME]) < 0.05 and abs(left[SCHEME] - left["thompson"]) < 0.005


# ---------------------------------------------------------------------------
# the hydrostatic MPAS lane
# ---------------------------------------------------------------------------

def _global_number(driver, name):
    """Particles of ``name`` in the atmosphere."""
    state = driver.state
    dp = driver.sigma.layer_thickness_dp(state.p_s.data)
    return float(jnp.sum(driver.grid.areaCell[:, None] * dp * state.tracers[name].data)
                 / constants.g)


def test_mpas_lane_starts_transports_and_restarts(tmp_path):
    """Start values, transport that conserves number, the layer source, and a
    restart that carries the aerosols or refuses."""
    top, bottom, rate = 7.0e4, 9.0e4, 30.0
    cfg = _experiment(thompson_aerosol=ThompsonAerosolConfig(
        nwfa_surface_source=0.0, nifa_layer_source=rate,
        nifa_layer_p_top_pa=top, nifa_layer_p_bottom_pa=bottom))
    driver = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    driver.setup()
    state = driver.state
    assert tuple(state.tracers) == moisture_registry_for(SCHEME).names
    p_s = state.p_s.data
    start = TA.initial_aerosol_numbers(
        state.T.data, state.tracers["q_v"].data, state.tracers["q_c"].data,
        driver.sigma.pressure_at_full(p_s), driver.sigma.pressure_at_half(p_s),
        state.phis.data / constants.g)
    for name in ("nwfa", "nifa"):
        assert state.tracers[name].units == "1/kg"
        np.testing.assert_array_equal(state.tracers[name].data, start[name])
    # dry air, so no process touches the numbers; a wind and a pattern to move
    mesh = driver.grid
    wave = 1.0 + 0.5 * jnp.sin(4.0 * mesh.lonCell)[:, None]
    wind = 50.0 * (jnp.cos(mesh.latEdge) * jnp.cos(mesh.angleEdge))[:, None]
    fields = dict(state.tracers)
    fields.update(q_v=fields["q_v"].replace(data=0.1 * fields["q_v"].data),
                  **{k: fields[k].replace(data=wave * fields[k].data) for k in start})
    driver.state = state._replace(
        tracers=fields, u=state.u.replace(data=jnp.broadcast_to(wind, state.u.data.shape)))
    before = {k: _global_number(driver, k) for k in start}
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    saved = sorted((tmp_path / "run").glob("checkpoint_day_*.npz"))[-1]
    with np.load(saved) as f:
        payload = {k: f[k] for k in f.files}
    seconds = int(payload["step"]) * cfg.dycore.dt
    area = float(jnp.sum(driver.grid.areaCell))
    seeded = rate * (bottom - top) / constants.g * area * seconds
    after = {k: _global_number(driver, k) for k in start}
    print("nwfa", after["nwfa"] / before["nwfa"] - 1.0, "nifa",
          (after["nifa"] - before["nifa"]) / seeded - 1.0)
    assert max(float(jnp.max(driver.state.tracers[k].data)) for k in SPECIES) == 0.0
    assert after["nwfa"] == pytest.approx(before["nwfa"], rel=1e-12)
    assert after["nifa"] - before["nifa"] == pytest.approx(seeded, rel=1e-6)
    moved = driver.state.tracers["nwfa"].data - fields["nwfa"].data
    assert float(jnp.max(jnp.abs(moved))) > 1.0e-3 * float(jnp.max(fields["nwfa"].data))

    expected = {k: np.asarray(v.data) for k, v in driver.state.tracers.items()}
    driver.setup()
    driver.load_checkpoint(saved)
    for name, value in expected.items():
        np.testing.assert_array_equal(driver.state.tracers[name].data, value, err_msg=name)
    broken = saved.with_name("broken.npz")
    np.savez(broken, **{k: v for k, v in payload.items() if k != "trc_nifa"})
    with pytest.raises(ValueError, match="nifa leaf and tracer_names disagree"):
        driver.load_checkpoint(broken)
    old = saved.with_name("old.npz")
    payload["tracer_names"] = [n for n in payload["tracer_names"] if n not in start]
    np.savez(old, **{k: v for k, v in payload.items() if k not in ("trc_nwfa", "trc_nifa")})
    with pytest.raises(ValueError, match="no aerosol numbers .'nifa', 'nwfa'."):
        driver.load_checkpoint(old)
