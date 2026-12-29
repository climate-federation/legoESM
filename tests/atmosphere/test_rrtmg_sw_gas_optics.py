"""Shortwave gas absorption of CAM6 (``rrtmgp_gas_tables="rrtmg_sw"``) against CESM 2.1's unchanged RRTMG_SW Fortran.

Fixture (``scripts/validate/oracle/rrtmg_sw/make.py columns``): six columns of the original CAM6's own states with CAM's extra
layer above the top, their optical depths, sun per g-point and fluxes as the Fortran gives them, without and with particles and
two overcast cloud decks (five layers) of random optical properties.
"""
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cloud_optics
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import rrtmg_sw_gas_optics as G  # noqa: N812
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
from legoesm.grids.vertical import CAM6_L32_HYAI, CAM6_L32_HYBI, CAM6_L32_P0

FX = dict(np.load(Path(__file__).parent / "oracle_fixtures" / "rrtmg_sw_gas_optics.npz"))
COLUMNS = ("wet tropical sea", "dry subtropical sea", "high ground in July", "ice sheet", "low sun", "layer on the change of tables")
WIDTH = 0.02
IRRADIANCE = np.array(G._BAND_IRRADIANCE)


def solver(width=WIDTH, clouds=False):
    config = rrtmgp_config_from_experiment(ExperimentConfig(rrtmgp_gas_tables="rrtmg_sw", rrtmgp_overhead_layer=True))
    return RRTMGP.from_legoesm_config(config._replace(include_clouds=clouds, rrtmg_split_width=width, S_0=1361.0))


@pytest.fixture(scope="module")
def tables():
    return solver().optics_lib.gas_optics_sw


def optics(tables, width, stretch=0.0, warmer=0.0, wetter=0.0):
    """Our port on the Fortran's own amounts of air: absorption, Rayleigh (g, column, layer), sun (g, column) in W/m2."""
    pad = lambda a: jnp.pad(jnp.asarray(a), ((0, 0), (1, 1)), mode="edge")[:, None, :]  # noqa: E731
    co2, ch4, _, o2 = FX["gases"]
    ratio = [pad(FX["h2o"]) * jnp.exp(wetter), jnp.asarray(co2), pad(FX["o3"]), jnp.asarray(ch4), jnp.asarray(o2)]
    gas, rayleigh, sun = G.gas_optics_all_gpts(
        tables, pad(100.0 * FX["play"]) * jnp.exp(stretch), pad(FX["tlay"]) + warmer, pad(FX["colmol"] - FX["colh2o"]), ratio, width)
    return gas[:, :, 0, 1:-1], rayleigh[:, :, 0, 1:-1], sun[:, :, 0] * IRRADIANCE[np.asarray(tables.g_point_to_bnd)][:, None]


def gap(got, want):
    """Largest difference per column, relative to the g-point's largest value in it."""
    got, want = np.asarray(got), np.asarray(want)
    scale = np.abs(want).max(-1, keepdims=True) if want.ndim == 3 else np.abs(want)
    d = np.where(scale > 0.0, np.abs(got - want) / np.where(scale > 0.0, scale, 1.0), np.abs(got))
    return d.max(axis=(0, 2)) if want.ndim == 3 else d.max(0)


def test_the_fortrans_values_at_width_zero(tables):
    for got, name in zip(optics(tables, 0.0), ("tau_gas", "tau_rayleigh", "sun")):
        print(name, gap(got, FX[name]))
        assert np.all(gap(got, FX[name]) < 1e-11), name


def fluxes(rad, seed=None, **kw):
    band = np.asarray(rad.optics_lib.gas_optics_sw.g_point_to_bnd)
    share = np.ones(112) if seed is None else np.random.default_rng(seed).uniform(0.1, 1.0, 112)
    share = share * (IRRADIANCE / IRRADIANCE.sum() / np.bincount(band, share))[band]  # any split within a band will do
    x = {k: FX[k] for k in ("tlay", "plev", "q", "o3", "mu", "albedo")}
    T, ph = x["tlay"][:, -2::-1], 100.0 * x["plev"][:, -2::-1]
    out = rad.solve_columns(
        T=jnp.asarray(T), p_full=jnp.asarray(0.5 * (ph[:, 1:] + ph[:, :-1])), p_half=jnp.asarray(ph), sfc_temperature=jnp.asarray(T[:, -1]),
        q_v=jnp.asarray(x["q"][:, -2::-1]), cos_zenith=jnp.asarray(x["mu"]), sfc_albedo_bands=jnp.asarray(x["albedo"]),
        sfc_emissivity=jnp.ones(len(T)), o3_vmr=jnp.asarray(x["o3"][:, -2::-1]), o3_top_vmr=jnp.asarray(x["o3"][:, -1]),
        solar_spectral_fraction=jnp.asarray(share), ghg_vmr_override=dict(zip(("co2", "ch4", "n2o", "o2"), FX["gases"])), **kw)
    return out, ph


def close(got, name, bound):
    """Fluxes from the top down against the Fortran's from the ground up, which also has the face below the extra layer."""
    want = np.concatenate([FX[name][:, :-2], FX[name][:, -1:]], 1)[:, ::-1]
    print(name, "largest difference per column, W/m2", np.abs(np.asarray(got) - want).max(1), "of", want.max(1))
    assert np.all(np.abs(np.asarray(got) - want).max(1) < bound), name


def test_sunlight_is_the_fortrans():
    """Our solver with these tables against the whole of RRTMG_SW, at every face of the 32 layers and above the extra one."""
    for width in (0.0, WIDTH):
        out, _ = fluxes(solver(width))
        close(out.sw_flux_down, "down", 0.012)                                       # ours holds other digits of N_A, M_air
        close(out.sw_flux_up, "up", 0.012)
    other, _ = fluxes(solver(), seed=4)
    np.testing.assert_allclose(other.sw_flux_down, out.sw_flux_down, rtol=1e-12)


def test_the_sun_adds_up(tables):
    """Per band 1 to the tables' digits, also for a column wholly above the change of tables or with its first layer on it."""
    band = np.asarray(tables.g_point_to_bnd)
    first = np.log(FX["play"][0, 0])
    for stretch in (0.0, -np.log(20.0), G._LN_P_SPLIT - first):
        for width in (0.0, WIDTH):
            sun = np.asarray(optics(tables, width, stretch)[2])[:, 0]
            np.testing.assert_allclose(np.bincount(band, sun), IRRADIANCE, rtol=5e-4)
            np.testing.assert_allclose(sun.sum(), IRRADIANCE.sum(), rtol=5e-6)


def test_haze_and_cloud_against_the_fortran(monkeypatch):
    """Air and haze scaled as one mixture, the cloud by its given forward fraction, then added: fluxes and beam at the ground."""
    rad = solver(0.0, clouds=True)
    tau, w, g = np.roll(FX["haze"], 1, axis=1)[..., -2::-1]                          # band 29 first, from the top down
    cloud = np.pad(np.roll(FX["cloud"], 1, axis=1), ((0, 0), (0, 0), (0, 0), (1, 1)))[:, :, :, None, :]
    given = dict(zip(("optical_depth", "ssa", "asymmetry_factor", "forward_fraction"), jnp.asarray(cloud)))
    monkeypatch.setattr(rad.optics_lib, "_cloud_props", lambda band, is_lw, *a, **kw: {k: v[band] * (not is_lw) for k, v in given.items()})
    haze = jnp.moveaxis(jnp.asarray(np.stack([tau, tau * w, tau * w * g])), (2, 3, 0, 1), (0, 1, 2, 3))
    one = jnp.ones((6, 32))
    kw = dict(aerosol_volcanic_moments_sw=haze, cloud_r_eff_liq=1e-5 * one, cloud_path_ice=0.0 * one, cloud_r_eff_ice=3e-5 * one)
    out, _ = fluxes(rad, cloud_path_liq=0.1 * one, **kw)
    clear, _ = fluxes(solver(0.0), aerosol_volcanic_moments_sw=haze)
    close(clear.sw_flux_down, "down_haze_cloud", 0.02)
    close(clear.sw_flux_up, "up_haze_cloud", 0.02)
    close(out.sw_flux_down, "down_all", 0.02)
    close(out.sw_flux_up, "up_all", 0.02)
    print("beam and diffuse at the ground", np.abs(out.sw_flux_down_sfc_bands - FX["ground_all"].T).max(1))
    np.testing.assert_allclose(out.sw_flux_down_sfc_bands, FX["ground_all"].T, atol=0.02)


def test_forward_fraction_of_mixed_phases():
    """CAM's ``tau_w_f``: each phase's own g**2, weighted by its scattering; liquid alone gives g**2."""
    lookup, one = solver(clouds=True).optics_lib.cloud_optics_sw, jnp.ones(1)
    liquid, ice, both = (cloud_optics.compute_optical_properties(
        lookup, a * 0.05 * one, b * 0.02 * one, 1e-5 * one, 3e-5 * one, ibnd=jnp.asarray(9), forward_fraction=True)
        for a, b in ((1, 0), (0, 1), (1, 1)))
    scatters = [x["optical_depth"] * x["ssa"] for x in (liquid, ice)]
    want = sum(s * x["asymmetry_factor"] ** 2 for s, x in zip(scatters, (liquid, ice))) / sum(scatters)
    np.testing.assert_allclose(liquid["forward_fraction"], liquid["asymmetry_factor"] ** 2, rtol=1e-12)
    np.testing.assert_allclose(both["forward_fraction"], want, rtol=1e-12)
    assert np.all(both["forward_fraction"] > both["asymmetry_factor"] ** 2 + 1e-4)


# KNOWN DIFFERENCE at the default width, per column: largest relative difference from the Fortran
GAPS = {"tau_gas": [0.0, 0.0, 0.0, 0.0, 0.0, 0.009926402582], "tau_rayleigh": [0.0, 0.0, 0.0, 0.0, 0.0, 0.01731342605],
        "sun": [0.0001480742557, 0.002874893443, 0.0, 0.0002721542337, 0.0001666450842, 4.837369086e-05]}


def test_known_difference_of_the_smooth_switches(tables):
    """Only a layer within 2 % of 95.6 hPa, or of a pressure at which the sun's reference layer changes, differs."""
    got = {name: gap(x, FX[name]) for x, name in zip(optics(tables, WIDTH), GAPS)}
    print({name: [float(f"{v:.10g}") for v in x] for name, x in got.items()})
    for name in GAPS:
        np.testing.assert_allclose(got[name], GAPS[name], rtol=1e-6, atol=1e-12, err_msg=name)


def test_no_layer_of_cams_grid_lies_on_the_change_of_tables():
    ps = np.linspace(5.0e4, 1.06e5, 200)[:, None]
    half = np.array(CAM6_L32_HYAI) * CAM6_L32_P0 + np.array(CAM6_L32_HYBI) * ps
    distance = np.abs(np.log(0.5 * (half[:, 1:] + half[:, :-1]) / 100.0) - G._LN_P_SPLIT)
    print("closest layer, in ln p:", distance.min())
    assert distance.min() > 2.0 * WIDTH


def test_slopes_through_both_switches(tables):
    """Last column: a layer on the change of tables.  First column, moved: a layer where band 19's reference layer changes."""
    def seen(stretch, warmer, wetter, column):
        gas, rayleigh, sun = optics(tables, WIDTH, stretch, warmer, wetter)
        return jnp.sum(jnp.exp(-gas[:, column] - 100.0 * rayleigh[:, column])) + 100.0 * jnp.sum(sun[:, column] ** 2) / 1361.0 ** 2

    boundary, ln_p = (35.8 - 3.0) / 5.0, np.log(FX["play"][0])
    to_sun_switch = (boundary - ln_p)[np.argmin(np.abs(ln_p - boundary))] + 0.3 * WIDTH
    for column, at in ((5, 0.0), (0, to_sun_switch)):
        f = lambda s, t, q: seen(at + s, t, q, column)  # noqa: B023,E731
        slopes = jax.grad(f, (0, 1, 2))(0.0, 0.0, 0.0)
        print(COLUMNS[column], [float(x) for x in slopes])
        assert np.all(np.isfinite(slopes)) and np.all(np.abs(slopes) > 1e-6)
        check_grads(f, (0.0, 0.0, 0.0), order=1, modes=("rev",), eps=1e-5, rtol=1e-4)
    sun = lambda s, w: optics(tables, w, to_sun_switch + s)[2][30:38, 0]  # noqa: E731   band 19 of the solver's order
    assert np.all(np.asarray(jax.jacfwd(lambda s: sun(s, 0.0))(0.0)) != np.asarray(jax.jacfwd(lambda s: sun(s, WIDTH))(0.0)))


def test_single_precision(tables):
    t32 = dataclasses.replace(tables, **{f.name: getattr(tables, f.name).astype(jnp.float32) for f in dataclasses.fields(tables)
                                         if getattr(getattr(tables, f.name), "dtype", None) == jnp.float64})
    x32 = {k: v.astype(np.float32) for k, v in FX.items()}
    pad = lambda a: jnp.pad(jnp.asarray(a), ((0, 0), (1, 1)), mode="edge")[:, None, :]  # noqa: E731
    co2, ch4, _, o2 = x32["gases"]
    got = G.gas_optics_all_gpts(t32, pad(100 * x32["play"]), pad(x32["tlay"]), pad(x32["colmol"] - x32["colh2o"]),
                                [pad(x32["h2o"]), co2, pad(x32["o3"]), ch4, o2], WIDTH)
    want = optics(tables, WIDTH)
    assert got[0].dtype == got[1].dtype == got[2].dtype == jnp.float32
    assert np.all(gap(got[0][:, :, 0, 1:-1], want[0]) < 2e-3) and np.all(gap(got[1][:, :, 0, 1:-1], want[1]) < 1e-5)
    np.testing.assert_allclose(got[2][:, :, 0] * IRRADIANCE[np.asarray(tables.g_point_to_bnd)][:, None], want[2], rtol=2e-3)


def test_energy_closes_with_clouds_and_haze():
    """112 spectral points through the cloud sampler, per-band haze: what enters less what leaves warms the layers."""
    one = jnp.ones((6, 32))
    haze = jnp.broadcast_to(jnp.array([0.02, 0.018, 0.012])[:, None], (6, 32, 3, 14)).at[:, :20].set(0.0)
    out, ph = fluxes(solver(clouds=True), cloud_path_liq=0.01 * one.at[:, :22].set(0.0), cloud_r_eff_liq=1e-5 * one,
                     cloud_path_ice=0.002 * one.at[:, 18:].set(0.0), cloud_r_eff_ice=3e-5 * one, mcica_cloud_fraction=0.5 * one,
                     mcica_mask_width=0.0, aerosol_volcanic_moments_sw=haze, clear_sky=True)
    clear, _ = fluxes(solver(), aerosol_volcanic_moments_sw=haze)
    np.testing.assert_allclose(out.sw_flux_up_toa_clr, clear.sw_flux_up[:, 0], rtol=1e-12)          # its own cloud-free pass
    net = np.asarray(out.sw_flux_down - out.sw_flux_up)
    warms = np.asarray(out.sw_heating_rate) * constants.c_pd * np.diff(ph, axis=1) / constants.g
    np.testing.assert_allclose(warms.sum(1) + np.asarray(out.sw_absorbed_above_top), net[:, 0] - net[:, -1], rtol=1e-9)
    np.testing.assert_allclose(out.sw_flux_down[:, 0], clear.sw_flux_down[:, 0], rtol=1e-12)
    assert np.all(np.asarray(out.sw_flux_down)[:5, -1] < np.asarray(clear.sw_flux_down)[:5, -1])


def test_unreadable_choices_are_refused():
    with pytest.raises(ValueError, match="rrtmg_split_width"):
        solver(width=0.5)
    with pytest.raises(ValueError, match="Monte Carlo"):
        fluxes(solver(), sw_optical_field_only=True)
    z = jnp.ones((1, 1, 3))
    with pytest.raises(ValueError, match="rrtmg_split_width"):
        solver().optics_lib.with_all_gpts(False, z, z, z, None, sharpness=10.0)
