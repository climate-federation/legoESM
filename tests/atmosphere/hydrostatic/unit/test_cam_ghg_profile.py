"""CAM6 trcmix greenhouse-gas profile (``rrtmgp_ghg_profile: cam_trcmix``).

Oracle = a line-by-line transcription of ``trcmix`` (CESM 2.1/2.2
``src/physics/cam/ghg_data.F90``), kept in loop form here.  fp64.  The verified
JAX translation of CAM (cesm-jax ``ghg_data.trcmix``) is compared on captured
model columns by the column harness (``run_gas_kernels.py``): it must be
imported before any JAX computation, so it cannot share this process.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.radiation.cam_ghg_profile import (  # noqa: E402
    CAM_TRCMIX_GASES, apply_cam_trcmix, cam_trcmix_factor)
from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig  # noqa: E402

W = RRTMGPConfig._field_defaults["ghg_trcmix_width"]    # the smooth default

LATS_DEG = (-90.0, -60.0, -45.0, -20.0, 0.0, 30.0, 45.0, 45.0001, 75.0, 90.0)


def _trcmix_fortran(name, clat, pmid):
    """ghg_data.F90 trcmix, q / trop_mmr, loop form (branches as written)."""
    q = np.empty_like(pmid)
    for i in range(pmid.shape[0]):
        coslat = math.cos(clat[i])
        for k in range(pmid.shape[1]):
            dlat = abs(57.2958 * clat[i])
            if name == "ch4":
                scale = 0.2353 if dlat <= 45.0 else 0.2353 + 0.0225489 * (dlat - 45)
            elif name == "n2o":
                scale = 0.3478 + 0.00116 * dlat if dlat <= 45.0 else 0.4000 + 0.013333 * (dlat - 45)
            elif name == "cfc11":
                scale = 0.7273 + 0.00606 * dlat if dlat <= 45.0 else 1.00 + 0.013333 * (dlat - 45)
            else:
                scale = 0.4000 + 0.00222 * dlat if dlat <= 45.0 else 0.50 + 0.024444 * (dlat - 45)
            ptrop = 250.0e2 - 150.0e2 * coslat ** 2.0
            q[i, k] = 1.0 if pmid[i, k] >= ptrop else (pmid[i, k] / ptrop) ** scale
    return q


def _columns(nlev=32):
    lat = np.radians(np.asarray(LATS_DEG))
    # levels straddle every column's tropopause (100-250 hPa), one exactly on it
    p = np.geomspace(300.0, 1.0e5, nlev)[None, :] * np.linspace(0.97, 1.03, lat.size)[:, None]
    p[:, 20] = 250.0e2 - 150.0e2 * np.cos(lat) ** 2.0
    return lat, p


@pytest.mark.parametrize("gas", CAM_TRCMIX_GASES)
def test_matches_trcmix(gas):
    lat, p = _columns()
    ref = _trcmix_fortran(gas, lat, p)
    got = np.asarray(cam_trcmix_factor(gas, jnp.asarray(lat), jnp.asarray(p), 0.0))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=0.0)
    p_trop = 250.0e2 - 150.0e2 * np.cos(lat) ** 2.0
    assert (got[p >= p_trop[:, None] * (1 + 1e-12)] == 1.0).all() and (got <= 1.0).all() and (got[:, 0] < 0.6).all()


def test_only_the_four_cam_gases_are_profiled_and_unknown_gas_raises():
    lat, p = _columns()
    d = {"co2": 3.4e-4, "ch4": 1.6e-6, "n2o": 3.0e-7, "cfc11": 3.6e-10, "cfc12": 2.9e-10, "cf4": 0.0}
    out = apply_cam_trcmix(d, jnp.asarray(lat), jnp.asarray(p), 0.0)
    assert out["co2"] == d["co2"] and out["cf4"] == 0.0
    for g in CAM_TRCMIX_GASES:
        assert out[g].shape == p.shape
        np.testing.assert_allclose(out[g], d[g] * _trcmix_fortran(g, lat, p), rtol=1e-13)
    with pytest.raises(ValueError, match="gas must be one of"):
        cam_trcmix_factor("co2", jnp.asarray(lat), jnp.asarray(p))


def test_gradient_through_pressure_is_finite_and_nonzero_above_the_tropopause():
    lat, p = _columns()
    lat, sigma = jnp.asarray(lat[:3]), jnp.asarray(p[:3] / 1.0e5)

    def col_sum(ps):   # p = sigma * ps, as in the model
        return jnp.sum(cam_trcmix_factor("ch4", lat, sigma * ps[:, None])[:, :10])
    ps = jnp.full((3,), 1.0e5)
    g = np.asarray(jax.grad(col_sum)(ps))
    assert np.isfinite(g).all() and (g > 0.0).all(), g
    check_grads(col_sum, (ps,), order=2, modes=("rev",), rtol=1e-6)


# RULE 5 at the smooth default: max |rel. gap| to trcmix per (gas, fixture
# column), measured at W = 0.01 (C1 band in p/p_trop), stored per case.
GAPS_AT_DEFAULT = {
    "ch4": [0.001562257313654003, 0.0007171086814508065, 0.00029426613049476913, 0.0002942656768190055, 0.0002942656768190055, 0.0002942656768190055, 0.00029426613049476913, 0.00029426895004147635, 0.0011397723839549068, 0.001562257313654003],
    "n2o": [0.001249981797720956, 0.0007501817177496539, 0.0005001878933016402, 0.0004639324459355665, 0.00043492733706773645, 0.0004784346847446219, 0.0005001878933016402, 0.0005001895601355333, 0.001000113014009596, 0.001249981797720956],
    "cfc11": [0.0019992316863213233, 0.0014998065501772295, 0.0012500002679987077, 0.0010607255302939045, 0.0009092800312187066, 0.0011364396708840596, 0.0012500002679987077, 0.0012500019335822676, 0.0017495503510754906, 0.0019992316863213233],
    "cfc12": [0.001999225891251011, 0.0010834159794805842, 0.000625195926307498, 0.0005556930423508133, 0.0005001876251016224, 0.0005834445950672063, 0.000625195926307498, 0.0006251989818083503, 0.001541425935684848, 0.001999225891251011],
}   # trcmix_gaps-29542245 (1 - (1 - W/8)**scale at p = p_trop)


@pytest.mark.parametrize("gas", CAM_TRCMIX_GASES)
def test_smooth_default_gap_per_case(gas):
    lat, p = _columns()
    ref = _trcmix_fortran(gas, lat, p)
    got = np.asarray(cam_trcmix_factor(gas, jnp.asarray(lat), jnp.asarray(p), W))
    gap = np.max(np.abs(got - ref) / ref, axis=1)
    print(gas, repr(gap.tolist()))
    np.testing.assert_allclose(gap, GAPS_AT_DEFAULT[gas], rtol=1e-6, atol=1e-12)
    assert (got <= ref * (1 + 1e-15)).all()       # never above CAM's factor


def test_gradient_through_the_tropopause_band_at_the_default():
    lat, p = _columns()
    lat, sigma = jnp.asarray(lat[:4]), jnp.asarray(p[:4] / 1.0e5)

    def col_sum(ps):
        return jnp.sum(cam_trcmix_factor("n2o", lat, sigma * ps[:, None], W)[:, 15:25])
    ps = jnp.full((4,), 1.0e5)
    g = np.asarray(jax.grad(col_sum)(ps))
    assert np.isfinite(g).all() and (g > 0.0).all(), g
    check_grads(col_sum, (ps,), order=2, modes=("rev",), rtol=1e-6)


# ---- the solver takes per-level gas profiles ---------------------------------
def _rad_cols(ncol=4, nlev=16):
    p_half = jnp.broadcast_to(jnp.geomspace(300.0, 1.0e5, nlev + 1)[None, :], (ncol, nlev + 1))
    return dict(
        T=jnp.broadcast_to(jnp.linspace(220.0, 295.0, nlev)[None, :], (ncol, nlev)),
        p_full=0.5 * (p_half[:, :-1] + p_half[:, 1:]), p_half=p_half,
        sfc_temperature=jnp.full((ncol,), 298.0), q_v=jnp.full((ncol, nlev), 8e-3),
        cos_zenith=jnp.full((ncol,), 0.7))


GAS = {"ch4": 1.56616e-6, "n2o": 3.0039e-7, "cfc11": 357.76e-12, "cfc12": 286.49e-12}


@pytest.mark.parametrize("overhead", [False, True])
def test_solver_profile_of_ones_equals_scalar_and_decay_raises_olr(overhead):
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    solver = RRTMGP.from_legoesm_config(RRTMGPConfig(include_clouds=False, overhead_layer=overhead))
    kw = _rad_cols()
    lat = jnp.radians(jnp.asarray([0.0, 30.0, 60.0, 85.0]))
    scalar = solver.solve_columns(**kw, ghg_vmr_override=GAS)
    flat = solver.solve_columns(**kw, ghg_vmr_override={
        g: jnp.full(kw["T"].shape, v) for g, v in GAS.items()})
    np.testing.assert_allclose(flat.lw_flux_up, scalar.lw_flux_up, rtol=1e-12)
    np.testing.assert_allclose(flat.sw_flux_down, scalar.sw_flux_down, rtol=1e-12)
    prof = apply_cam_trcmix(GAS, lat, kw["p_full"], W)
    cam = solver.solve_columns(**kw, ghg_vmr_override=prof)
    d_olr = np.asarray(cam.lw_flux_up[:, 0] - scalar.lw_flux_up[:, 0])
    print("OLR change, uniform -> trcmix [W/m2]:", d_olr)
    assert np.isfinite(d_olr).all() and (d_olr > 1e-4).all() and (d_olr < 2.0).all(), d_olr
    chunked = solver.solve_columns_chunked(column_chunk_size=2, **kw, ghg_vmr_override=prof)
    np.testing.assert_allclose(chunked.lw_flux_up, cam.lw_flux_up, rtol=1e-12)


def test_solver_keeps_the_profile_upright():
    """Profiles are top-first: extra CH4 in the LAST (near-surface) layer raises
    the surface's downward longwave, extra CH4 in the first layer hardly does."""
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    solver = RRTMGP.from_legoesm_config(RRTMGPConfig(include_clouds=False))
    kw = _rad_cols()

    def sfc_down(layer):
        ch4 = jnp.full(kw["T"].shape, GAS["ch4"])
        if layer is not None:
            ch4 = ch4.at[:, layer].multiply(100.0)
        out = solver.solve_columns(**kw, ghg_vmr_override={**GAS, "ch4": ch4})
        return np.asarray(out.lw_flux_down[:, -1])
    base = sfc_down(None)
    d_sfc_layer, d_top_layer = sfc_down(-1) - base, sfc_down(0) - base
    print("surface LW down change [W/m2]: last layer", d_sfc_layer, "first layer", d_top_layer)
    assert (d_sfc_layer > 0.01).all() and (d_sfc_layer > 10.0 * np.abs(d_top_layer)).all()


def test_radiation_wrapper_applies_the_profile_only_when_selected():
    from legoesm.atmosphere.physics.radiation import integration
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
    kw = _rad_cols()
    lat = jnp.radians(jnp.asarray([0.0, 30.0, 60.0, 85.0]))

    def olr(profile):
        cfg = RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig(
            include_clouds=False, ghg_profile=profile))
        out = integration._call_radiation_backend(
            cfg, kw["T"], kw["p_full"], kw["p_half"], kw["sfc_temperature"], lat,
            kw["q_v"], jnp.full((4,), 400.0), ghg_vmr_override=GAS)
        return np.asarray(out.lw_flux_up[:, 0])
    d = olr("cam_trcmix") - olr("uniform")
    assert (d > 1e-4).all(), d


def test_validate_strict_and_builder():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
    ok = ExperimentConfig(radiation="rrtmgp", ghg_forcing="external",
                          rrtmgp_ghg_profile="cam_trcmix")
    assert rrtmgp_config_from_experiment(ok).ghg_profile == "cam_trcmix"
    assert rrtmgp_config_from_experiment(ExperimentConfig(radiation="rrtmgp")).ghg_profile == "uniform"
    assert rrtmgp_config_from_experiment(ok).ghg_trcmix_width == W
    assert rrtmgp_config_from_experiment(ok._replace(rrtmgp_ghg_trcmix_width=0.0)).ghg_trcmix_width == 0.0
    for bad in (-1.0, 2.0 + 1e-9, 10.0):
        with pytest.raises(ValueError, match="rrtmgp_ghg_trcmix_width"):
            ok._replace(rrtmgp_ghg_trcmix_width=bad).validate_strict()
    ok._replace(rrtmgp_ghg_trcmix_width=2.0).validate_strict()
    lat, p = _columns()     # at the largest legal width every factor stays in (0, 1]
    f = np.asarray(cam_trcmix_factor("cfc11", jnp.asarray(lat), jnp.asarray(p), 2.0))
    assert np.isfinite(f).all() and (f > 0).all() and (f <= 1).all()

    def errs(**k):
        try:
            ExperimentConfig(**k).validate_strict()
        except ValueError as e:
            return "rrtmgp_ghg_profile" in str(e)
        return False
    assert not errs(radiation="rrtmgp", ghg_forcing="external", rrtmgp_ghg_profile="cam_trcmix")
    assert errs(radiation="rrtmgp", ghg_forcing="external", rrtmgp_ghg_profile="trcmix")
    assert errs(radiation="rrtmgp", ghg_forcing="constant", rrtmgp_ghg_profile="cam_trcmix")
    assert errs(radiation="gray", ghg_forcing="external", rrtmgp_ghg_profile="cam_trcmix")



def test_pipeline_radiation_fn_applies_the_profile_only_when_selected():
    """The driver's own radiation closure (it calls the solver directly)."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import _build_rrtmgp_radiation_fn
    kw = _rad_cols()
    n, nlev = kw["T"].shape
    lat = jnp.radians(jnp.asarray([0.0, 30.0, 60.0, 85.0]))

    def run(profile, gas=GAS):
        fn, _ = _build_rrtmgp_radiation_fn(ExperimentConfig(
            radiation="rrtmgp", ghg_forcing="external", rrtmgp_ghg_profile=profile))
        out = fn(kw["T"], kw["p_full"], kw["p_half"], kw["q_v"], kw["sfc_temperature"],
                 lat, jnp.zeros(n), 180.0, 43200.0, jnp.full((n,), 0.1), jnp.full((n,), 0.98),
                 jnp.full((n, nlev), 1.0e-7), jnp.zeros((n, nlev)), jnp.zeros((0,)),
                 ghg_vmr_override=gas)
        return np.concatenate([np.ravel(np.asarray(x, np.float64))
                               for x in jax.tree_util.tree_leaves(out)])
    uni, cam = run("uniform"), run("cam_trcmix")
    assert np.isfinite(cam).all() and np.abs(cam - uni).max() > 1e-6
    # hand-built profile through the unchanged default path == the switch
    hand = run("uniform", gas=apply_cam_trcmix(GAS, lat, kw["p_full"], W))
    np.testing.assert_allclose(cam, hand, rtol=1e-12, atol=1e-12)


def test_subcolumn_expansion_replicates_the_profiles_like_the_columns():
    from legoesm.atmosphere.physics.clouds.subcolumns import expand_kwargs
    kw = _rad_cols()
    lat = jnp.radians(jnp.asarray([0.0, 30.0, 60.0, 85.0]))
    prof = apply_cam_trcmix({**GAS, "co2": 3.4e-4}, lat, kw["p_full"], W)
    out = expand_kwargs({"T": kw["T"], "p_full": kw["p_full"], "ghg_vmr_override": prof}, 3, 4)
    assert out["ghg_vmr_override"]["co2"] == 3.4e-4
    ref = apply_cam_trcmix(GAS, jnp.tile(lat, 3), out["p_full"], W)
    for g in CAM_TRCMIX_GASES:
        np.testing.assert_array_equal(out["ghg_vmr_override"][g], ref[g])
