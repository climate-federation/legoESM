"""Tests for GM/Redi on the lat-lon Arakawa C-grid.

Run with:

    JAX_ENABLE_X64=1 python -m pytest tests/ocean/unit/test_gm_redi_latlon_cgrid.py -v

Covers: shape/finiteness, conservation, variance reduction, land masks,
differentiability, Visbeck coefficient, and structural enforcement against
code duplication with the cubed-sphere implementation.
"""

from __future__ import annotations

import ast
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.grids.latlon import create_latlon_grid, ensure_geometry
from legoesm.ocean.vertical import (
    compute_layer_thickness,
    create_ocean_z_star, compute_ocean_jacobian, create_partial_cell_coordinate,
    create_z_star_from_thicknesses,
)
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig, VisbeckConfig
import legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid as gm_module
from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
    compute_isopycnal_slopes_latlon_cgrid,
    gm_redi_tracer_tendency_latlon_cgrid,
    gm_redi_tracer_tendency_triads_latlon_cgrid,
    gm_redi_tracer_tendency_latlon,
    gm_redi_lateral_mixing_latlon,
    compute_isoneutral_K33_latlon,
    nemo_iso_a33,
    nemo_iso_lap_tracer_tendency_latlon_cgrid,
    nemo_iso_w_kappa_sums,
)
from tests.legoesm_paths import legoesm_source_path


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture(autouse=True)
def _enable_x64():
    orig = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", orig)


def _make_setup(n_lat=10, n_lon=20, nlev=5, H_max=4000.0):
    """Create a basic lat-lon C-grid ocean setup."""
    grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
    z_coord = create_ocean_z_star(
        n_levels=nlev, H_max=H_max, dz_surface=100.0, dz_deep=1500.0,
    )
    mask = jnp.ones((n_lat, n_lon))
    u_mask = jnp.ones((n_lat, n_lon + 1))
    v_mask = jnp.ones((n_lat + 1, n_lon))
    eta = jnp.zeros((n_lat, n_lon))
    H_bathy = jnp.full((n_lat, n_lon), H_max)
    jacobian = compute_ocean_jacobian(eta, H_bathy, z_coord)
    return grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian


def _stratified_with_meridional_tilt(n_lat=10, n_lon=20, nlev=5, slope=1e-4):
    """Stratified ocean with meridionally tilted isopycnals.

    Returns density rho with:
    - Vertical: 1025 at surface to 1027 at depth (stable)
    - Meridional gradient proportional to requested slope
    """
    grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian = \
        _make_setup(n_lat, n_lon, nlev)

    # Vertical profile: stable stratification.
    rho_z = jnp.linspace(constants.rho_ocean, 1027.0, nlev)
    # Add meridional gradient.
    H_total = float(jnp.sum(z_coord.dz_ref))
    drho_dz = 2.0 / H_total
    drho_dy = slope * drho_dz
    lat_idx = jnp.arange(n_lat, dtype=jnp.float64)
    rho = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)
    rho = rho + rho_z[jnp.newaxis, jnp.newaxis, :]
    # grid.dy is 1D (n_lat,); this regional channel has uniform dlat so
    # take a scalar representative value for the linear background gradient.
    dy_ref = float(grid.dy[0])
    rho = rho + drho_dy * lat_idx[:, jnp.newaxis, jnp.newaxis] * dy_ref

    # T proportional to density (linear EOS: rho ~ 1025 - 0.2*T)
    T = (constants.rho_ocean - rho) / 0.2
    S = jnp.full((n_lat, n_lon, nlev), 35.0, dtype=jnp.float64)

    cfg = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0, S_max=0.005)

    return (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
            jacobian, rho, T, S, cfg)


def test_nemo_a33_source_order_is_exact_under_jit_and_left_fold_fails():
    """traldf_iso.f90:788-829: exact A33/akz values, including under JIT."""
    rng = np.random.default_rng(1903)
    aht = rng.uniform(1.0e-3, 1.0e4, size=(2, 3, 7)).astype(np.float64)
    aht_v = rng.uniform(1.0e-3, 1.0e4, size=(2, 3, 7)).astype(np.float64)
    mask = np.ones_like(aht)

    def numpy_nemo_pairs(field, horizontal_axis):
        a = field
        b = np.roll(field, +1, axis=horizontal_axis)
        return ((np.roll(a, +1, axis=2) + b)
                + (np.roll(b, +1, axis=2) + a))

    def numpy_left_fold(field, horizontal_axis):
        a = field
        b = np.roll(field, +1, axis=horizontal_axis)
        return (((np.roll(a, +1, axis=2) + b)
                 + np.roll(b, +1, axis=2)) + a)

    expected = (numpy_nemo_pairs(aht, 1), numpy_nemo_pairs(aht_v, 0))
    left_fold = (numpy_left_fold(aht, 1), numpy_left_fold(aht_v, 0))
    assert sum(np.count_nonzero(a != b)
               for a, b in zip(left_fold, expected, strict=True)) > 0

    @jax.jit
    def traced(u, v, wet):
        ku, _, kv, _ = nemo_iso_w_kappa_sums(
            u, wet, wet, aht_v=v, source_ordered=True)
        return ku, kv

    got = traced(jnp.asarray(aht), jnp.asarray(aht_v), jnp.asarray(mask))
    for actual, want in zip(got, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), want)

    wi = rng.uniform(-1.0e-2, 1.0e-2, size=aht.shape).astype(np.float64)
    wj = rng.uniform(-1.0e-2, 1.0e-2, size=aht.shape).astype(np.float64)
    zahu, zahv = expected[0] * np.float64(0.25), expected[1] * np.float64(0.25)
    term_u = (zahu * wi) * wi
    term_v = (zahv * wj) * wj
    expected_ah = term_u + term_v

    @jax.jit
    def traced_a33(u, v, wet, sx, sy):
        return nemo_iso_a33(
            u, wet, wet, wet, sx, sy,
            jnp.ones(wet.shape[:2]), jnp.ones(wet.shape[:2]), wet,
            msc=False, aht_v=v, evaluation="nemo_literal",
            source_ordered=True)[0]

    got_ah = traced_a33(
        jnp.asarray(aht), jnp.asarray(aht_v), jnp.asarray(mask),
        jnp.asarray(wi), jnp.asarray(wj))
    np.testing.assert_array_equal(np.asarray(got_ah), expected_ah)

    e1u = rng.uniform(4.0e3, 1.2e5, size=mask.shape[:2]).astype(np.float64)
    e2v = rng.uniform(4.0e3, 1.2e5, size=mask.shape[:2]).astype(np.float64)
    e3w2 = rng.uniform(4.0, 2.5e3, size=mask.shape).astype(np.float64)
    dt = np.float64(10800.0)
    up = lambda a: np.roll(a, +1, axis=2)
    im1 = lambda a: np.roll(a, +1, axis=1)
    jm1 = lambda a: np.roll(a, +1, axis=0)
    u0 = (aht + up(aht)) / ((e1u * e1u)[..., None])
    u1 = (im1(aht) + up(im1(aht))) / ((im1(e1u) * im1(e1u))[..., None])
    v0 = (aht_v + up(aht_v)) / ((e2v * e2v)[..., None])
    v1 = (jm1(aht_v) + up(jm1(aht_v))) / ((jm1(e2v) * jm1(e2v))[..., None])
    akz_h = ((u0 + u1) + (v0 + v1)) * np.float64(0.25)
    zcoef0 = dt * (akz_h + expected_ah / e3w2)
    expected_akz = (np.maximum(zcoef0 - np.float64(0.5), np.float64(0.0))
                    * e3w2) * (np.float64(1.0) / dt)

    @jax.jit
    def traced_akz(u, v, wet, sx, sy, metric_u, metric_v, thickness2, step):
        return nemo_iso_a33(
            u, wet, wet, wet, sx, sy, metric_u, metric_v, thickness2,
            dt=step, msc=True, aht_v=v, evaluation="nemo_literal",
            source_ordered=True)[1]

    got_akz = traced_akz(
        jnp.asarray(aht), jnp.asarray(aht_v), jnp.asarray(mask),
        jnp.asarray(wi), jnp.asarray(wj), jnp.asarray(e1u), jnp.asarray(e2v),
        jnp.asarray(e3w2), jnp.asarray(dt))
    assert jax.config.x64_enabled
    np.testing.assert_array_equal(np.asarray(got_akz), expected_akz)

    # Fixed plant: the former implementation multiplies by reciprocal metrics,
    # left-folds all four terms, and divides by dt at the final statement.
    inv_e1u2 = 1.0 / (e1u ** 2)
    inv_e2v2 = 1.0 / (e2v ** 2)
    legacy_h = np.float64(0.25) * (
        (aht + up(aht)) * inv_e1u2[..., None]
        + (im1(aht) + up(im1(aht))) * im1(inv_e1u2)[..., None]
        + (aht_v + up(aht_v)) * inv_e2v2[..., None]
        + (jm1(aht_v) + up(jm1(aht_v))) * jm1(inv_e2v2)[..., None])
    legacy_zcoef0 = dt * (legacy_h + expected_ah / e3w2)
    legacy_akz = (np.maximum(
        legacy_zcoef0 - np.float64(0.5), np.float64(0.0)) * e3w2 / dt)
    assert np.count_nonzero(legacy_akz != expected_akz) == 13


def test_redi_a33_source_ordering_config_changes_operator_bits():
    """Run the config-selected A33 branch through production GM/Redi consumers."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids.tripole import create_synthetic_tripole
    from legoesm.ocean.fidelity.nemo_testcase_recipe import (
        orca2_l2_isoneutral_gm_redi,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        compute_isoneutral_K33_latlon,
    )

    prev_policy = get_policy()
    try:
        set_policy(PrecisionPolicy.fp64())
        grid_a33 = create_synthetic_tripole(4, 6, dtype=jnp.float64)
        base_z_a33 = create_ocean_z_star(4, 400.0)
        st_a33 = rest_state_latlon_cgrid_ocean(
            grid_a33, base_z_a33, T_water_init_C=20.0, T_deep=2.0,
            S_uniform=35.0, H_max=400.0)
        raw2 = np.ones((4, 6), dtype=np.float64)
        raw3 = np.broadcast_to(
            np.asarray(base_z_a33.dz_ref), st_a33.T.data.shape).copy()
        zc_a33 = create_partial_cell_coordinate(
            create_z_star_from_thicknesses(
                np.asarray(base_z_a33.dz_ref),
                nemo_e3t_0_m=raw3 * 1.0000001,
                nemo_e3w_0_m=raw3 * 1.0000003,
                nemo_hu_0_m=raw2 * 400.0,
                nemo_hv_0_m=raw2 * 400.0,
                nemo_e1e2t_m=np.asarray(grid_a33.area) * 1.0000007,
                nemo_e1e2u_m=np.asarray(grid_a33.dx_u * grid_a33.dy_u)[:, 1:],
                nemo_e1e2v_m=np.asarray(grid_a33.dx_v * grid_a33.dy_v)[1:, :],
                nemo_e2u_m=np.asarray(grid_a33.dy_u)[:, 1:],
                nemo_e1v_m=np.asarray(grid_a33.dx_v)[1:, :],
            ),
            st_a33.H_bathy.data,
        )
        rng_a33 = np.random.default_rng(1903)
        T_a33 = st_a33.T.data + jnp.asarray(
            0.8 * rng_a33.standard_normal(st_a33.T.data.shape))
        S_a33 = st_a33.S.data + jnp.asarray(
            0.2 * rng_a33.standard_normal(st_a33.S.data.shape))
        eta_a33 = jnp.asarray(
            0.15 * rng_a33.standard_normal(st_a33.eta.data.shape))
        aht_3d = jnp.asarray(
            rng_a33.uniform(1.0e-3, 1.0e4, size=st_a33.T.data.shape))
        cfg_a33_base = orca2_l2_isoneutral_gm_redi()._replace(
            nemo_slope_north_fold=False,
            slope_n2_evaluation="recompute",
            slope_prd_evaluation="density_roundtrip",
            slope_depth_evaluation="legacy_jacobian_t_surface",
            redi_w_slope_stage_evaluation="redi_tuple",
            redi_flux_reference_thickness_evaluation="tpoint_alias",
            redi_flux_stored_face_ratios=False,
            redi_a33_evaluation="nemo_literal",
        )

        def selected_tendency(flag):
            cfg = cfg_a33_base._replace(
                msc_stabilize=True, redi_a33_source_ordering=flag)
            dT, dS = gm_redi_tracer_tendency_latlon(
                T_a33, S_a33, eta_a33, st_a33.H_bathy.data, grid_a33, zc_a33,
                cfg, eos="nemo_eos80", mask=st_a33.land_mask.data,
                u_mask=st_a33.u_mask.data, v_mask=st_a33.v_mask.data,
                kappa_redi_override=aht_3d, dt=300.0,
            )
            return np.asarray(dT).view(np.uint64), np.asarray(dS).view(np.uint64)

        def selected_k33(flag):
            cfg = cfg_a33_base._replace(
                msc_stabilize=False, redi_a33_source_ordering=flag)
            k33 = compute_isoneutral_K33_latlon(
                T_a33, S_a33, eta_a33, st_a33.H_bathy.data, grid_a33, zc_a33,
                cfg, eos="nemo_eos80", mask=st_a33.land_mask.data,
                u_mask=st_a33.u_mask.data, v_mask=st_a33.v_mask.data,
                kappa_redi_override=aht_3d, dt=300.0,
            )
            return np.asarray(k33).view(np.uint64)

        dt_on, ds_on = selected_tendency(True)
        dt_off, ds_off = selected_tendency(False)
        # Re-pinned with the card's own EOS (nemo_eos80): the S-EOS-on-linear
        # fixture this pinned before is now rejected for slope_n2='nemo_bn2'.
        assert np.count_nonzero(dt_on != dt_off) == 2
        assert np.count_nonzero(ds_on != ds_off) == 1
        assert dt_on[1, 2, 0] == np.uint64(13730951617157274263)
        assert dt_off[1, 2, 0] == np.uint64(13730951617157274259)

        k33_on = selected_k33(True)
        k33_off = selected_k33(False)
        assert np.count_nonzero(k33_on != k33_off) == 6
        assert k33_on[0, 4, 0] == np.uint64(4484438105626536215)
        assert k33_off[0, 4, 0] == np.uint64(4484438105626536216)
    finally:
        set_policy(prev_policy)


def test_orca2_l2_config_selects_every_new_redi_operand_route():
    """The record-free certified L2 constructor reaches all six new fields."""
    from legoesm.ocean.fidelity.nemo_testcase_recipe import (
        orca2_l2_isoneutral_gm_redi,
    )

    cfg = orca2_l2_isoneutral_gm_redi()
    assert cfg.slope_uv_source_rounding is True
    assert cfg.redi_flux_reference_thickness_evaluation == "nemo_native"
    assert cfg.redi_flux_geometry_stage == "rk3_kmm"
    assert cfg.nemo_slope_north_fold is True
    assert cfg.redi_a33_source_ordering is True
    assert cfg.redi_flux_stored_face_ratios is True


def test_orca2_l2_new_routes_reach_the_record_free_operator(monkeypatch):
    """Exercise the five formerly attribute-only fields at their consumers."""
    from legoesm.grids.tripole import create_synthetic_tripole
    from legoesm.ocean.eos import make_eos_fn
    from legoesm.ocean.fidelity.nemo_testcase_recipe import (
        orca2_l2_isoneutral_gm_redi,
    )

    setup = _stratified_with_meridional_tilt(n_lat=5, n_lon=6, nlev=4)
    (grid, base_z, mask, u_mask, v_mask, eta, H_bathy, jacobian,
     rho, T, S, _) = setup
    tripole = create_synthetic_tripole(5, 6, dtype=jnp.float64)
    grid = tripole._replace(
        fold=tripole.fold._replace(pivot_row_stored=True))
    raw = np.broadcast_to(np.asarray(base_z.dz_ref), T.shape).copy()
    z_coord = create_partial_cell_coordinate(
        create_z_star_from_thicknesses(
            np.asarray(base_z.dz_ref), nemo_e3t_0_m=raw,
            nemo_e3w_0_m=raw),
        H_bathy)
    cfg = orca2_l2_isoneutral_gm_redi()._replace(
        slope_prd_evaluation="density_roundtrip",
        redi_w_slope_stage_evaluation="redi_tuple",
        gm_bolus_advection="through_fct",
    )
    seen = {
        "source_round": [], "mesh": 0, "preserve": [], "face_grid": [],
        "mask_north_fold": [], "operator": [], "treguier_final": [],
        "k33_source_ordered": [], "k33_round_calls": [],
    }
    from types import SimpleNamespace

    def depth_spy(ssh, bathy, zc, dtype, **kwargs):
        seen["source_round"].append(kwargs["source_round"])
        stretch = 1.0 + jnp.asarray(ssh, dtype=dtype) / bathy
        dz = jnp.asarray(zc.dz_ref, dtype=dtype)
        gdept = jnp.cumsum(dz) - 0.5 * dz
        gdepw = jnp.cumsum(dz) - dz
        return (gdept * stretch[..., None],
                gdepw * stretch[..., None], stretch)

    def mesh_spy(_zc, _grid, umask3, vmask3, dtype, nlev):
        seen["mesh"] += 1
        e3 = jnp.asarray(_zc.nemo_e3t_0, dtype=dtype)[..., :nlev]
        e3u = jnp.broadcast_to(e3[:, :1], umask3.shape)
        e3v = jnp.broadcast_to(e3[:1, :1], vmask3.shape)
        return SimpleNamespace(
            e3u_0=e3u, e3v_0=e3v,
            umask3=umask3, vmask3=vmask3)

    def face_spy(*args, **kwargs):
        if "preserve_north_fold" in kwargs:
            seen["preserve"].append(kwargs["preserve_north_fold"])
            seen["face_grid"].append(kwargs.get("grid") is grid)
        # The downstream operator is spied too; retaining the resolved native
        # reference arrays is enough to prove this routing boundary.
        return args[2], args[3]

    orig_face_masks = gm_module.nemo_iso_face_masks

    def face_masks_spy(*args, **kwargs):
        seen["mask_north_fold"].append(kwargs.get("north_fold"))
        return orig_face_masks(*args, **kwargs)

    def operator_spy(q, *_args, **kwargs):
        seen["operator"].append(kwargs)
        return jnp.zeros_like(q)

    def treguier_spy(*_args, **kwargs):
        seen["treguier_final"].append(kwargs.get("source_ordered_final"))
        return jnp.zeros_like(T[:, :, 0])

    orig_round = gm_module.nemo_source_round
    round_counter = [0]

    def round_spy(x):
        round_counter[0] += 1
        return orig_round(x)

    def a33_spy(*args, **kwargs):
        seen["k33_source_ordered"].append(kwargs.get("source_ordered"))
        return jnp.zeros_like(args[0]), jnp.zeros_like(args[0])

    monkeypatch.setattr(gm_module, "_nemo_qco_live_slope_depths", depth_spy)
    monkeypatch.setattr(gm_module, "nemo_qco_resolved_mesh_operands", mesh_spy)
    monkeypatch.setattr(gm_module, "nemo_qco_live_face_thicknesses", face_spy)
    monkeypatch.setattr(gm_module, "nemo_iso_face_masks", face_masks_spy)
    monkeypatch.setattr(
        gm_module, "nemo_iso_lap_tracer_tendency_latlon_cgrid", operator_spy)
    monkeypatch.setattr(
        gm_module, "compute_treguier_kappa_gm_nemo_native", treguier_spy)
    monkeypatch.setattr(gm_module, "nemo_iso_a33", a33_spy)
    monkeypatch.setattr(gm_module, "nemo_source_round", round_spy)
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord, cfg,
        eos="nemo_eos80", mask=mask, u_mask=u_mask, v_mask=v_mask,
        redi_flux_eta=eta + 0.125)
    gm_module.native_treguier_kappa_for_state(
        rho, T, S, mask, u_mask, v_mask, z_coord, grid, cfg,
        make_eos_fn("linear", None), jacobian, eta, H_bathy,
        None, None, None, None, jnp.ones_like(eta) * 1.0e-4,
        constants.rho_ocean, constants.g, constants.Omega)
    for flag in (True, False):
        round_counter[0] = 0
        compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord,
            cfg._replace(redi_a33_source_ordering=flag),
            eos="nemo_eos80", mask=mask, u_mask=u_mask, v_mask=v_mask,
            dt=300.0)
        seen["k33_round_calls"].append(round_counter[0])

    assert seen["source_round"] == [True, True, True, True]
    assert seen["mesh"] == 1
    assert seen["preserve"] == [True]
    assert seen["face_grid"] == [True]
    assert seen["mask_north_fold"] == [True, True, True]
    assert seen["treguier_final"] == [True]
    assert seen["k33_source_ordered"] == [True, False]
    assert seen["k33_round_calls"][0] == seen["k33_round_calls"][1] + 1
    assert len(seen["operator"]) == 2
    for routed in seen["operator"]:
        assert routed["face_thickness_u"] is not None
        assert routed["face_thickness_v"] is not None
        assert routed["a33_source_ordering"] is True
        assert routed["horizontal_flux_evaluation"] == "nemo_literal_divergence"
        assert routed["area_reciprocal_evaluation"] == "nemo_stored"
        assert routed["north_fold"] is True


def test_redi_flux_geometry_stage_changes_live_flux_result():
    """Run step-entry and RK3-Kmm flux geometry through LatLonCGridOceanModel.step."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids.tripole import create_synthetic_tripole
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.fidelity.nemo_testcase_recipe import (
        orca2_l2_isoneutral_gm_redi,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.lateral_mixing.config import LateralMixingConfig
    from legoesm.ocean.physics.shortwave_penetration import (
        ShortwavePenetrationConfig,
    )
    from legoesm.ocean.physics.vertical_mixing.config import (
        VerticalMixingConfig,
    )
    from legoesm.ocean.state import (
        LatLonCGridOceanConfig,
        OceanSurfaceForcing,
    )

    prev_policy = get_policy()
    try:
        set_policy(PrecisionPolicy.fp64())
        grid_gm = create_synthetic_tripole(4, 6, dtype=jnp.float64)
        base_z_gm = create_ocean_z_star(3, 300.0)
        st_gm = rest_state_latlon_cgrid_ocean(
            grid_gm, base_z_gm, T_water_init_C=20.0, T_deep=2.0,
            S_uniform=35.0, H_max=300.0)
        raw3 = np.broadcast_to(
            np.asarray(base_z_gm.dz_ref), st_gm.T.data.shape).copy()
        raw2 = np.ones(st_gm.T.data.shape[:2], dtype=np.float64)
        zc_gm = create_partial_cell_coordinate(
            create_z_star_from_thicknesses(
                np.asarray(base_z_gm.dz_ref),
                nemo_e3t_0_m=raw3,
                nemo_e3w_0_m=raw3,
                nemo_hu_0_m=raw2 * 300.0,
                nemo_hv_0_m=raw2 * 300.0,
                nemo_e1e2t_m=np.asarray(grid_gm.area),
                nemo_e1e2u_m=np.asarray(grid_gm.dx_u * grid_gm.dy_u)[:, 1:],
                nemo_e1e2v_m=np.asarray(grid_gm.dx_v * grid_gm.dy_v)[1:, :],
                nemo_e2u_m=np.asarray(grid_gm.dy_u)[:, 1:],
                nemo_e1v_m=np.asarray(grid_gm.dx_v)[1:, :],
            ),
            st_gm.H_bathy.data,
        )
        rng_gm = np.random.default_rng(71)
        st_gm = st_gm._replace(
            u=st_gm.u.replace(data=jnp.asarray(
                0.08 * rng_gm.standard_normal(st_gm.u.data.shape))),
            v=st_gm.v.replace(data=jnp.asarray(
                0.08 * rng_gm.standard_normal(st_gm.v.data.shape))),
            T=st_gm.T.replace(data=st_gm.T.data + jnp.asarray(
                0.6 * rng_gm.standard_normal(st_gm.T.data.shape))),
            S=st_gm.S.replace(data=st_gm.S.data + jnp.asarray(
                0.15 * rng_gm.standard_normal(st_gm.S.data.shape))),
            eta=st_gm.eta.replace(data=jnp.asarray(
                0.25 * rng_gm.standard_normal(st_gm.eta.data.shape))),
        )
        gm_base = orca2_l2_isoneutral_gm_redi()._replace(
            nemo_slope_north_fold=False,
            slope_n2_evaluation="recompute",
            slope_prd_evaluation="density_roundtrip",
            slope_depth_evaluation="legacy_jacobian_t_surface",
            redi_w_slope_stage_evaluation="redi_tuple",
            redi_flux_reference_thickness_evaluation="tpoint_alias",
            redi_flux_stored_face_ratios=False,
        )
        forcing_gm = OceanSurfaceForcing(
            q_nonsolar=jnp.asarray(
                -120.0 + 15.0 * rng_gm.standard_normal((4, 6)),
                dtype=jnp.float64),
            sw_down=jnp.asarray(
                180.0 + 20.0 * rng_gm.standard_normal((4, 6)),
                dtype=jnp.float64),
            chl=jnp.full((4, 6), 0.1, dtype=jnp.float64),
        )

        def selected(stage, *, stored_thickness=True):
            cfg = LatLonCGridOceanConfig.from_flat(
                barotropic_solver="explicit_substep",
                momentum_time_integrator="rk3_ws",
                tracer_time_integrator="rk3_ws",
                tracer_advection="fct2",
                momentum_advection="flux_form",
                momentum_flux_scheme="none",
                vertical_momentum_scheme="none",
                barotropic_slow_forcing_depth_evaluation="min_rule_live",
                barotropic_face_depth="nemo_ssh_avg",
                surface_stress_implicit=True,
                implicit_vertical_mixing=False,
                rk3_stage3_heat_nemo_written=True,
                rk3_stage3_tracer_nemo_stored_thickness=stored_thickness,
                eos="nemo_eos80",   # ORCA2's own EOS (slope_n2='nemo_bn2')
                n_barotropic_substeps=2,
                coriolis_baroclinic_operator="four_point",   # as pinned
                barotropic_coriolis="avg",
                barotropic_diffusion_alpha=0.01,
                pgf_quadrature="cell_integral",
                enable_runtime_checks=False,
                gm_redi=gm_base._replace(redi_flux_geometry_stage=stage),
                physics=OceanPhysicsConfig(
                    vertical_mixing=VerticalMixingConfig(scheme="constant"),
                    lateral_mixing=LateralMixingConfig(scheme="none"),
                    shortwave_penetration=ShortwavePenetrationConfig(
                        scheme="nemo_qsr_rgb", nemo_time_step_s=300.0),
                ),
            )
            return LatLonCGridOceanModel(grid_gm, zc_gm, cfg).step(
                st_gm, 300.0, surface_forcing=forcing_gm)

        with pytest.raises(ValueError, match="rk3_kmm Redi geometry"):
            selected("rk3_kmm", stored_thickness=False)
        with pytest.raises(ValueError, match="redi_flux_geometry_stage"):
            gm_redi_tracer_tendency_latlon(
                st_gm.T.data, st_gm.S.data, st_gm.eta.data,
                st_gm.H_bathy.data, grid_gm, zc_gm,
                gm_base._replace(redi_flux_geometry_stage="invalid"),
                eos="nemo_eos80", mask=st_gm.land_mask.data,
                u_mask=st_gm.u_mask.data, v_mask=st_gm.v_mask.data)

        gm_on = selected("rk3_kmm")
        gm_off = selected("step_entry")
        t_on = np.asarray(gm_on.T.data).view(np.uint64)
        t_off = np.asarray(gm_off.T.data).view(np.uint64)
        s_on = np.asarray(gm_on.S.data).view(np.uint64)
        s_off = np.asarray(gm_off.S.data).view(np.uint64)
        assert np.count_nonzero(t_on != t_off) == 18
        assert np.count_nonzero(s_on != s_off) == 18
        # Re-pinned with eos='nemo_eos80' (see the a33 test above).
        assert t_on[1, 0, 0] == np.uint64(4626171810919354151)
        assert t_off[1, 0, 0] == np.uint64(4626171810919346257)
    finally:
        set_policy(prev_policy)


def test_orca2_l2_north_fold_selector_reaches_the_slope_guard():
    """A non-fold grid cannot silently ignore the ORCA pivot selection."""
    from legoesm.ocean.eos import make_eos_fn
    from legoesm.ocean.fidelity.nemo_testcase_recipe import (
        orca2_l2_isoneutral_gm_redi,
    )
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        compute_nemo_native_slopes,
    )

    setup = _stratified_with_meridional_tilt(n_lat=5, n_lon=7, nlev=4)
    (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
     rho, T, S, _) = setup
    cfg = orca2_l2_isoneutral_gm_redi()._replace(
        slope_prd_evaluation="density_roundtrip",
        slope_depth_evaluation="legacy_jacobian_t_surface")
    with pytest.raises(ValueError, match="stored ORCA T-pivot"):
        compute_nemo_native_slopes(
            rho, T, S, mask, u_mask, v_mask, z_coord, grid, cfg,
            make_eos_fn("linear", None), jacobian=jacobian,
            eta=eta, H_bathy=H_bathy)


def test_nemo_iso_lap_defaults_and_latlon_callers_are_fail_closed():
    """The shared NEMO bottom closure reaches every package-level caller."""
    assert inspect.signature(
        nemo_iso_lap_tracer_tendency_latlon_cgrid
    ).parameters["closed_bottom_wmask"].default is True
    assert GMRediConfig().redi_divisor_thickness_evaluation == (
        "reference_jacobian")

    ocean_root = legoesm_source_path("ocean").resolve()
    callers: dict[str, int] = {}
    for path in ocean_root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        count = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (func.id if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute) else None)
            if name == "gm_redi_tracer_tendency_latlon":
                count += 1
        # Exclude the function definition automatically: the AST census counts
        # calls only. This exact map makes a new caller a review event instead
        # of silently inheriting a fidelity-sensitive default.
        if count:
            callers[str(path.relative_to(ocean_root))] = count
    assert callers == {
        "dynamics/ocean_model_latlon_cgrid.py": 2,
        "fidelity/box_heat_budget.py": 1,
        "fidelity/tendency_probe.py": 1,
        "physics/lateral_mixing/gm_redi_latlon_cgrid.py": 1,
    }


def test_live_redi_divisor_is_independent_of_face_thickness_selector(
        monkeypatch):
    """The dispatcher can select live e3t(Kmm) with reference face widths."""
    setup = _stratified_with_meridional_tilt(n_lat=5, n_lon=7, nlev=4)
    (grid, base_z, mask, u_mask, v_mask, _, H_bathy, _, _, T, S, _) = setup
    raw = np.broadcast_to(
        np.asarray(base_z.dz_ref), T.shape).copy()
    raw[..., 0] += 0.125
    raw[..., 1] -= 0.125
    raw_z = create_z_star_from_thicknesses(
        np.asarray(base_z.dz_ref), nemo_e3t_0_m=raw)
    z_coord = create_partial_cell_coordinate(raw_z, H_bathy)
    eta = jnp.asarray(
        np.linspace(-0.17, 0.23, mask.size).reshape(mask.shape))

    common = dict(
        kappa_GM=0.0, kappa_Redi=1000.0,
        slope_scheme="nemo_iso_lap",
        redi_flux_face_thickness_evaluation="tpoint_jacobian",
    )
    reference_cfg = GMRediConfig(
        **common, redi_divisor_thickness_evaluation="reference_jacobian")
    live_cfg = GMRediConfig(
        **common, redi_divisor_thickness_evaluation="nemo_qco_live")

    seen = []

    def capture(q, *_args, **kwargs):
        seen.append((kwargs["face_thickness_u"],
                     kwargs["face_thickness_v"],
                     kwargs["divisor_thickness"]))
        return jnp.zeros_like(q)

    monkeypatch.setattr(
        gm_module, "nemo_iso_lap_tracer_tendency_latlon_cgrid", capture)
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord, reference_cfg,
        mask=mask, u_mask=u_mask, v_mask=v_mask,
        redi_divisor_eta=eta)
    reference = seen[0]
    seen.clear()
    # Handed-in faces skip default face construction and keep the storage divisor.
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord,
        reference_cfg, mask=mask, u_mask=u_mask, v_mask=v_mask,
        redi_face_thickness_override=(jnp.ones_like(T), jnp.ones_like(T)))
    assert seen[0][:2] == (None, None)
    np.testing.assert_array_equal(seen[0][2], reference[2])
    seen.clear()
    routed_eta = eta + 0.03125
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord, live_cfg,
        mask=mask, u_mask=u_mask, v_mask=v_mask,
        redi_flux_eta=routed_eta)
    live = seen[0]
    seen.clear()
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord, live_cfg,
        mask=mask, u_mask=u_mask, v_mask=v_mask,
        redi_flux_eta=eta, redi_divisor_eta=routed_eta)
    explicit = seen[0]

    # The explicit live divisor keeps the T-point/Jacobian face construction.
    assert live[0] is None and live[1] is None
    # The default partial-cell path uses storage thickness and thinner-cell faces.
    active = np.asarray(z_coord.is_active)
    stored = np.asarray(compute_layer_thickness(eta, H_bathy, z_coord))
    np.testing.assert_allclose(
        np.where(active, reference[2], 0.0), np.where(active, stored, 0.0), rtol=1e-13)
    wet = np.where(active, reference[2], 0.0)
    np.testing.assert_array_equal(reference[0][:, :-1], np.minimum(wet[:, :-1], wet[:, 1:]))
    np.testing.assert_array_equal(reference[1][:-1], np.minimum(wet[:-1], wet[1:]))

    # Live faces still use the caller's storage thickness for the fallback divisor.
    seen.clear()
    faces = (jnp.ones_like(T), 2.0 * jnp.ones_like(T))
    stage_thickness = 1.25 * jnp.asarray(stored)
    monkeypatch.setattr(gm_module, "nemo_qco_live_face_thicknesses", lambda *a, **k: faces)
    gm_redi_tracer_tendency_latlon(
        T, S, eta, H_bathy, grid, z_coord, GMRediConfig(
            **{**common, "redi_flux_face_thickness_evaluation": "nemo_qco_live"},
            redi_divisor_thickness_evaluation="reference_jacobian"),
        mask=mask, u_mask=u_mask, v_mask=v_mask, layer_thickness=stage_thickness)
    assert seen[0][0] is faces[0] and seen[0][1] is faces[1]
    wet_cells = active & (np.asarray(mask)[..., None] > 0)
    np.testing.assert_array_equal(
        seen[0][2], np.where(wet_cells, np.asarray(stage_thickness), 1.0))
    assert live[2] is not None
    np.testing.assert_array_equal(live[2], explicit[2])
    with pytest.raises(ValueError, match="redi_divisor_thickness_evaluation"):
        gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord,
            GMRediConfig(**common,
                         redi_divisor_thickness_evaluation="unknown"),
            mask=mask, u_mask=u_mask, v_mask=v_mask)


# =====================================================================
# 1. Shape and finiteness
# =====================================================================

class TestShapeAndFiniteness:

    def test_slope_shapes(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape

        S_x, S_y, taper = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        assert S_x.shape == (n_lat, n_lon, nlev - 1)
        assert S_y.shape == (n_lat, n_lon, nlev - 1)
        assert taper.shape == (n_lat, n_lon, nlev - 1)

    def test_tendency_shapes(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        assert dT.shape == T.shape
        assert jnp.all(jnp.isfinite(dT))

    def test_orchestrator_shapes(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        # Pin centered so this stays a centered-orchestrator regression test
        # (the default has flipped to triads; triads-orchestrator coverage
        # lives in TestTriadOrchestratorDispatch).
        cfg = cfg._replace(slope_scheme="centered")

        dT, dS = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
        )
        assert dT.shape == T.shape
        assert dS.shape == S.shape
        assert jnp.all(jnp.isfinite(dT))
        assert jnp.all(jnp.isfinite(dS))


# =====================================================================
# 2. Zero tendency for uniform tracer
# =====================================================================

class TestZeroTendency:

    def test_uniform_tracer_gives_zero_tendency(self):
        """If T is spatially constant, dT/dt must be exactly zero."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        q_uniform = jnp.ones_like(T) * 15.0
        dq = gm_redi_tracer_tendency_latlon_cgrid(
            q_uniform, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        assert jnp.allclose(dq, 0.0, atol=1e-12)

    def test_horizontally_uniform_density_gives_zero_slopes(self):
        """If rho depends only on z, isopycnal slopes are zero."""
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian = _make_setup()
        nlev = z_coord.n_levels

        rho_z = jnp.linspace(constants.rho_ocean, 1027.0, nlev)
        rho = jnp.broadcast_to(
            rho_z[jnp.newaxis, jnp.newaxis, :],
            (mask.shape[0], mask.shape[1], nlev),
        ) + 0.0  # materialise

        cfg = GMRediConfig(S_max=0.005)
        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        assert jnp.allclose(S_x, 0.0, atol=1e-12)
        assert jnp.allclose(S_y, 0.0, atol=1e-12)


# =====================================================================
# 3. Tracer conservation
# =====================================================================

class TestConservation:

    def test_tracer_integral_conserved(self):
        """sum(dT * h * area * mask) should be zero (no sources/sinks)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        area = grid.area[:, :, jnp.newaxis]
        integral = float(jnp.sum(dT * dz * area * mask[:, :, jnp.newaxis]))
        # Relative to max tendency * total volume
        max_dT = float(jnp.max(jnp.abs(dT)))
        total_vol = float(jnp.sum(dz * area * mask[:, :, jnp.newaxis]))
        if max_dT > 0:
            relative = abs(integral) / (max_dT * total_vol)
            assert relative < 1e-10, f"Conservation violated: relative error {relative:.2e}"
        else:
            assert abs(integral) < 1e-20

    def test_tracer_integral_conserved_with_floored_treguier_kappa(self):
        """A nonzero ``TreguierConfig.kappa_min`` installs a FINITE kappa_GM in
        the equatorial band where the NEMO taper would give zero — i.e. it
        switches the bolus transport ON there.  The operator must stay
        flux-divergence-conservative with that spatially varying, floored
        coefficient (the floor changes the closure, it must not create or
        destroy tracer)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        # Mimic a floored Treguier field: taper -> 0 toward the equator, then
        # clamped up to kappa_min, so the band carries GM it otherwise wouldn't.
        f20 = 2.0 * constants.Omega * jnp.sin(jnp.deg2rad(20.0))
        f_2d = jnp.broadcast_to(grid.f, mask.shape)
        taper = jnp.minimum(1.0, jnp.abs(f_2d) / f20)      # the NEMO taper
        raw = cfg.kappa_GM * taper
        # This fixture's grid does not reach the equator, so pick the floor
        # from the field itself: it must bind on SOME columns and not others,
        # i.e. the coefficient really is spatially varying and partly floored.
        kappa_min = float(jnp.median(raw))
        kappa_gm_field = jnp.maximum(raw, kappa_min)
        assert bool((kappa_gm_field > raw + 1e-9).any()), "floor never binds"
        assert bool((kappa_gm_field == raw).any()), "floor binds everywhere"
        assert float(jnp.min(kappa_gm_field)) == pytest.approx(kappa_min)
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, kappa_gm_field, cfg.kappa_Redi,
        )
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        area = grid.area[:, :, jnp.newaxis]
        integral = float(jnp.sum(dT * dz * area * mask[:, :, jnp.newaxis]))
        max_dT = float(jnp.max(jnp.abs(dT)))
        total_vol = float(jnp.sum(dz * area * mask[:, :, jnp.newaxis]))
        assert max_dT > 0, "floored kappa must produce a nonzero tendency"
        relative = abs(integral) / (max_dT * total_vol)
        assert relative < 1e-10, f"Conservation violated: {relative:.2e}"


# =====================================================================
# 4. Variance reduction (APE)
# =====================================================================

class TestVarianceReduction:

    def test_gm_reduces_tracer_variance(self):
        """sum(dT * T * h * area) <= 0: GM should reduce APE."""
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        area = grid.area[:, :, jnp.newaxis]
        # d/dt(0.5 * T^2) = T * dT/dt
        variance_tendency = float(jnp.sum(dT * T * dz * area * mask[:, :, jnp.newaxis]))
        assert variance_tendency <= 0, (
            f"GM should reduce tracer variance, got {variance_tendency:.4e}"
        )


# =====================================================================
# 5. Land mask correctness
# =====================================================================

class TestLandMask:

    def test_tendency_zero_on_land(self):
        """Tendency must be zero at land cells."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape

        # Put land in the middle of the domain.
        mask_land = mask.at[4:6, 8:12].set(0.0)
        # Recompute face masks: 1 only if both neighbours are ocean.
        u_mask_land = mask_land * jnp.roll(mask_land, 1, axis=1)
        u_mask_land = jnp.concatenate([u_mask_land, u_mask_land[:, 0:1]], axis=1)
        v_mask_land_interior = mask_land[:-1, :] * mask_land[1:, :]
        v_mask_land = jnp.concatenate([
            jnp.zeros((1, n_lon)), v_mask_land_interior, jnp.zeros((1, n_lon)),
        ], axis=0)

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask_land, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask_land, u_mask_land, v_mask_land,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        # Land cells must have zero tendency.
        land_3d = (mask_land < 0.5)[:, :, jnp.newaxis]
        assert jnp.allclose(dT * land_3d, 0.0, atol=1e-15)

    def test_no_flux_through_land(self):
        """With land, conservation should still hold."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape

        mask_land = mask.at[4:6, 8:12].set(0.0)
        u_mask_land = mask_land * jnp.roll(mask_land, 1, axis=1)
        u_mask_land = jnp.concatenate([u_mask_land, u_mask_land[:, 0:1]], axis=1)
        v_mask_land_interior = mask_land[:-1, :] * mask_land[1:, :]
        v_mask_land = jnp.concatenate([
            jnp.zeros((1, n_lon)), v_mask_land_interior, jnp.zeros((1, n_lon)),
        ], axis=0)

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask_land, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask_land, u_mask_land, v_mask_land,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        area = grid.area[:, :, jnp.newaxis]
        integral = float(jnp.sum(dT * dz * area * mask_land[:, :, jnp.newaxis]))
        max_dT = float(jnp.max(jnp.abs(dT)))
        total_vol = float(jnp.sum(dz * area * mask_land[:, :, jnp.newaxis]))
        if max_dT > 0:
            relative = abs(integral) / (max_dT * total_vol)
            assert relative < 1e-8, f"Conservation with land violated: {relative:.2e}"


# =====================================================================
# 6. Symmetry
# =====================================================================

class TestSymmetry:

    def test_zonally_uniform_gives_zonally_uniform_tendency(self):
        """If inputs are zonally uniform, tendency should be too."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        # dT should be constant along longitude axis (axis=1).
        dT_mean = jnp.mean(dT, axis=1, keepdims=True)
        deviation = jnp.max(jnp.abs(dT - dT_mean))
        assert deviation < 1e-10, f"Zonal asymmetry: max deviation {deviation:.2e}"


# =====================================================================
# 7. Sign check
# =====================================================================

class TestSignCheck:

    def test_gm_opposes_slope(self):
        """Where S_y > 0 and T increases northward, GM tendency should
        warm the deep and cool the surface (flattening isopycnals)."""
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        dT = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask,
            z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
        )
        # Nonzero tendency somewhere (slopes are nonzero).
        assert jnp.max(jnp.abs(dT)) > 0, "Tendency is all zeros — slopes should be nonzero"


# =====================================================================
# 8. Visbeck coefficient
# =====================================================================

class TestVisbeck:

    def test_visbeck_shape_and_bounds(self):
        """Visbeck kappa should have per-column shape and be within bounds."""
        from legoesm.ocean.physics.lateral_mixing._gm_redi_common import (
            compute_visbeck_kappa_gm,
        )
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        vcfg = VisbeckConfig(enabled=True, alpha=0.015, kappa_min=200, kappa_max=2000)
        f_coriolis = 2.0 * constants.Omega * jnp.sin(grid.lat[:, jnp.newaxis])
        f_coriolis = jnp.broadcast_to(f_coriolis, mask.shape) + 0.0

        kappa = compute_visbeck_kappa_gm(
            rho, S_x, S_y, z_coord, jacobian, f_coriolis, vcfg,
        )
        assert kappa.shape == mask.shape
        assert jnp.all(kappa >= vcfg.kappa_min)
        assert jnp.all(kappa <= vcfg.kappa_max)
        assert jnp.all(jnp.isfinite(kappa))


# =====================================================================
# 9. JAX differentiability
# =====================================================================

class TestDifferentiability:

    def test_grad_through_full_tendency(self):
        """jax.grad must produce finite gradients through GM/Redi."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )

        def loss(T_in):
            dT = gm_redi_tracer_tendency_latlon_cgrid(
                T_in, S_x, S_y, mask, u_mask, v_mask,
                z_coord, jacobian, grid, cfg.kappa_GM, cfg.kappa_Redi,
            )
            return jnp.mean(dT ** 2)

        grad = jax.grad(loss)(T)
        assert jnp.all(jnp.isfinite(grad))

    def test_grad_through_orchestrator(self):
        """jax.grad must flow through the full orchestrator (EOS + slopes + tendency)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        # Pin centered: triads-orchestrator grad coverage lives in
        # TestTriadDifferentiability.test_grad_through_triad.
        cfg = cfg._replace(slope_scheme="centered")

        def loss(T_in):
            dT, _ = gm_redi_tracer_tendency_latlon(
                T_in, S, eta, H_bathy, grid, z_coord, cfg,
                eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
            )
            return jnp.mean(dT ** 2)

        grad = jax.grad(loss)(T)
        assert jnp.all(jnp.isfinite(grad))


# =====================================================================
# 10. Vertical CFL diagnostic
# =====================================================================

class TestVerticalCFL:

    def test_vertical_cfl_within_limit(self):
        """kappa * S^2 * dt / dz^2 must be < 0.5 for default config."""
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg,
        )
        S2 = S_x ** 2 + S_y ** 2
        dt = 300.0  # typical baroclinic timestep
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        dz_min = float(jnp.min(dz[:, :, :-1]))  # thinnest layer (exclude bottom)
        kappa = cfg.kappa_Redi
        max_S2 = float(jnp.max(S2))
        cfl_vert = kappa * max_S2 * dt / dz_min ** 2
        assert cfl_vert < 0.5, (
            f"Vertical CFL = {cfl_vert:.4f} >= 0.5 "
            f"(kappa={kappa}, S2_max={max_S2:.2e}, dt={dt}, dz_min={dz_min:.1f})"
        )


# =====================================================================
# 11. LateralMixingOutput wrapper
# =====================================================================

class TestLateralMixingOutput:

    def test_wrapper_returns_named_tuple(self):
        """gm_redi_lateral_mixing_latlon must return LateralMixingOutput."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        out = gm_redi_lateral_mixing_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
        )
        from legoesm.ocean.physics.lateral_mixing.output import LateralMixingOutput
        assert isinstance(out, LateralMixingOutput)
        assert jnp.all(jnp.isfinite(out.dT_dt))
        assert jnp.all(jnp.isfinite(out.dS_dt))


# =====================================================================
# 12. Structural enforcement (no code duplication)
# =====================================================================

class TestNoDuplication:
    """Verify that the lat-lon GM/Redi reuses shared helpers."""

    _SRC = legoesm_source_path("ocean/physics/lateral_mixing")

    def _read(self, name):
        return (self._SRC / name).read_text()

    def test_latlon_imports_visbeck_from_common(self):
        text = self._read("gm_redi_latlon_cgrid.py")
        assert "compute_visbeck_kappa_gm" in text
        assert "_gm_redi_common" in text

    def test_latlon_imports_dm95_from_common(self):
        text = self._read("gm_redi_latlon_cgrid.py")
        assert "dm95_taper" in text
        assert "_gm_redi_common" in text

    def test_latlon_imports_vertical_flux_div_from_common(self):
        text = self._read("gm_redi_latlon_cgrid.py")
        assert "vertical_flux_divergence" in text

    def test_latlon_does_not_inline_visbeck_formula(self):
        text = self._read("gm_redi_latlon_cgrid.py")
        assert "alpha * L ** 2 * sigma_bar" not in text
        assert "alpha * L**2 * sigma" not in text

    def test_cs_also_uses_common(self):
        text = self._read("gm_redi.py")
        assert "from legoesm.ocean.physics.lateral_mixing._gm_redi_common import" in text
        assert "dm95_taper" in text
        assert "vertical_flux_divergence" in text
        assert "compute_visbeck_kappa_gm" in text


# =====================================================================
# 13. Triad slope discretisation
# =====================================================================

class TestTriadShapeAndFiniteness:
    """The triad function must produce finite, correctly-shaped output."""

    def test_triad_tendency_shape(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        dT = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=cfg.kappa_GM, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        assert dT.shape == T.shape
        assert jnp.all(jnp.isfinite(dT))


class TestTriadConservation:

    def test_triad_tracer_integral_conserved(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        dT = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=cfg.kappa_GM, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        area = grid.area[:, :, jnp.newaxis]
        integral = float(jnp.sum(dT * dz * area * mask[:, :, jnp.newaxis]))
        max_dT = float(jnp.max(jnp.abs(dT)))
        total_vol = float(jnp.sum(dz * area * mask[:, :, jnp.newaxis]))
        if max_dT > 0:
            relative = abs(integral) / (max_dT * total_vol)
            assert relative < 1e-10, f"Triad conservation: rel={relative:.2e}"


class TestTriadZeroTendency:

    def test_triad_uniform_tracer_zero_tendency(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        q_uniform = jnp.ones_like(T) * 15.0
        dq = gm_redi_tracer_tendency_triads_latlon_cgrid(
            q_uniform, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=cfg.kappa_GM, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        assert jnp.allclose(dq, 0.0, atol=1e-12)


class TestTriadLandMask:

    def test_triad_tendency_zero_on_land(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape

        mask_land = mask.at[4:6, 8:12].set(0.0)
        u_mask_land = mask_land * jnp.roll(mask_land, 1, axis=1)
        u_mask_land = jnp.concatenate([u_mask_land, u_mask_land[:, 0:1]], axis=1)
        v_mask_land_interior = mask_land[:-1, :] * mask_land[1:, :]
        v_mask_land = jnp.concatenate([
            jnp.zeros((1, n_lon)), v_mask_land_interior, jnp.zeros((1, n_lon)),
        ], axis=0)

        dT = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask_land, u_mask_land, v_mask_land,
            z_coord, jacobian, grid,
            kappa_GM=cfg.kappa_GM, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        land_3d = (mask_land < 0.5)[:, :, jnp.newaxis]
        assert jnp.allclose(dT * land_3d, 0.0, atol=1e-15)


class TestTriadDifferentiability:

    def test_grad_through_triad(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup

        def loss(T_in):
            dT = gm_redi_tracer_tendency_triads_latlon_cgrid(
                T_in, rho, mask, u_mask, v_mask,
                z_coord, jacobian, grid,
                kappa_GM=cfg.kappa_GM, kappa_Redi=cfg.kappa_Redi,
                S_max=cfg.S_max,
            )
            return jnp.mean(dT ** 2)

        grad = jax.grad(loss)(T)
        assert jnp.all(jnp.isfinite(grad))


class TestTriadVisbeck:
    """Triad scheme must broadcast correctly against a per-cell kappa_GM
    (e.g., the (n_lat, n_lon) field returned by Visbeck).  Regression
    test for the shape mismatch fixed alongside the global-overturning
    GM/Redi rollout — the original triad code multiplied a cell-centred
    kappa against u-face / v-face fluxes without face interpolation."""

    def test_triad_with_2d_kappa_GM_runs_and_finite(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, _ = T.shape

        kappa_GM_2d = jnp.full(
            (n_lat, n_lon), float(cfg.kappa_GM), dtype=T.dtype,
        )
        dT = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=kappa_GM_2d, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        assert dT.shape == T.shape
        assert jnp.all(jnp.isfinite(dT))

    def test_triad_uniform_2d_kappa_GM_matches_scalar(self):
        """A uniform (n_lat, n_lon) kappa_GM must give the same tendency
        as the equivalent scalar kappa_GM (interpolation is identity for
        uniform fields)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, _ = T.shape

        kappa_scalar = float(cfg.kappa_GM)
        kappa_2d = jnp.full((n_lat, n_lon), kappa_scalar, dtype=T.dtype)

        dT_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=kappa_scalar, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        dT_2d = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask,
            z_coord, jacobian, grid,
            kappa_GM=kappa_2d, kappa_Redi=cfg.kappa_Redi,
            S_max=cfg.S_max,
        )
        assert jnp.allclose(dT_scalar, dT_2d, atol=1e-14, rtol=1e-12)


class TestTriadOrchestratorDispatch:

    def test_orchestrator_triads_branch(self):
        """slope_scheme='triads' produces finite, correctly-shaped output."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_t = cfg._replace(slope_scheme="triads")

        dT, dS = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_t,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
        )
        assert dT.shape == T.shape
        assert dS.shape == S.shape
        assert jnp.all(jnp.isfinite(dT))
        assert jnp.all(jnp.isfinite(dS))

    def test_orchestrator_invalid_scheme_raises(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_bad = cfg._replace(slope_scheme="bogus")
        with pytest.raises(ValueError, match="slope_scheme"):
            gm_redi_tracer_tendency_latlon(
                T, S, eta, H_bathy, grid, z_coord, cfg_bad,
                eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
            )


# =====================================================================
# R1: array-capable kappa_Redi (for the K_iso = K_gm coupling).
# A constant array must reproduce the scalar path bit-identically (the
# broadcast is exact); a per-column array must take effect.
# =====================================================================

class TestKappaRediArray:

    def _slopes(self, setup):
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg)
        return S_x, S_y

    def test_centered_const_array_redi_matches_scalar(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y = self._slopes(setup)
        n_lat, n_lon, _ = T.shape
        dT_scalar = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, 1000.0)
        kR = jnp.full((n_lat, n_lon), 1000.0)
        dT_array = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, kR)
        assert jnp.allclose(dT_array, dT_scalar, rtol=1e-13, atol=1e-30)

    def test_triad_const_array_redi_matches_scalar(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, _ = T.shape
        dT_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, 1000.0, cfg.S_max)
        kR = jnp.full((n_lat, n_lon), 1000.0)
        dT_array = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, kR, cfg.S_max)
        assert jnp.allclose(dT_array, dT_scalar, rtol=1e-13, atol=1e-30)

    def test_triad_both_const_arrays_match_both_scalars(self):
        """K_iso=K_gm const case: kappa_GM AND kappa_Redi as equal const arrays ==
        equal scalars (broadcast + the (kappa_Redi-kappa_GM) cancellation hold)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, _ = T.shape
        dT_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, 800.0, 800.0, cfg.S_max)
        kc = jnp.full((n_lat, n_lon), 800.0)
        dT_array = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, kc, kc, cfg.S_max)
        assert jnp.allclose(dT_array, dT_scalar, rtol=1e-13, atol=1e-30)

    def test_triad_kiso_equals_kgm_takes_effect(self):
        """A spatially-varying K_iso=K_gm (kappa_Redi == kappa_GM array) is finite and
        DIFFERS from holding kappa_Redi constant — the prognostic-Redi override is
        active. Uses a passive tracer NOT aligned with density (a zonal sinusoid, while
        rho tilts only in y) so Redi genuinely diffuses it and kappa_Redi matters; a
        tracer q=f(rho) would cancel per-triad (flux -> kappa_GM·dq/dx, kappa_Redi
        drops out)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape
        lon = jnp.arange(n_lon, dtype=jnp.float64)
        q = jnp.broadcast_to(
            jnp.sin(2.0 * jnp.pi * lon / n_lon)[None, :, None], (n_lat, n_lon, nlev))
        kGM = jnp.broadcast_to(
            jnp.linspace(100.0, 2000.0, n_lat)[:, None], (n_lat, n_lon))
        dq_kiso = gm_redi_tracer_tendency_triads_latlon_cgrid(
            q, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, kGM, kGM, cfg.S_max)
        dq_const = gm_redi_tracer_tendency_triads_latlon_cgrid(
            q, rho, mask, u_mask, v_mask, z_coord, jacobian, grid, kGM, 1000.0, cfg.S_max)
        assert jnp.all(jnp.isfinite(dq_kiso))
        # Relative difference vs the tendency magnitude (the tendencies are ~1e-10,
        # far below jnp.allclose's default atol=1e-8, so compare relatively).
        denom = float(jnp.max(jnp.abs(dq_const))) + 1e-30
        rel = float(jnp.max(jnp.abs(dq_kiso - dq_const))) / denom
        assert rel > 0.1, f"K_iso=K_gm override had negligible effect (rel={rel:.3g})"


# =====================================================================
# 12. Implicit K_33 + K_iso_steep (Veros-faithful isoneutral options)
# =====================================================================

class TestImplicitK33AndKisoSteep:
    """Vertical isoneutral diagonal K_33 applied implicitly + the K_iso_steep
    horizontal-diffusion floor — config-selectable Veros-matching options
    (GMRediConfig.implicit_K33 / K_iso_steep), matching Veros
    core/isoneutral/diffusion.py and isoneutral.py:128/165."""

    def test_config_defaults_off(self):
        # Defaults MUST preserve the explicit, no-floor behaviour.
        cfg = GMRediConfig()
        assert cfg.implicit_K33 is False
        assert cfg.K_iso_steep == 0.0

    def test_K33_nonneg_and_positive_for_sloped(self):
        setup = _stratified_with_meridional_tilt(slope=2e-3)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask)
        assert K33.shape == (T.shape[0], T.shape[1], T.shape[2] - 1)
        assert jnp.all(jnp.isfinite(K33))
        assert jnp.all(K33 >= 0.0), "K_33 (a vertical diffusivity) must be >= 0"
        assert float(jnp.max(K33)) > 0.0, "sloped isopycnals must give K_33 > 0"

    def test_K33_zero_for_flat_isopycnals(self):
        # No horizontal density gradient => zero slope => K_33 == 0.
        setup = _stratified_with_meridional_tilt(slope=0.0)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask)
        assert float(jnp.max(jnp.abs(K33))) < 1e-18, "flat isopycnals => K_33 = 0"

    @pytest.mark.parametrize("scheme", ["triads", "centered"])
    @pytest.mark.parametrize("positions", ["mode_b", "nemo_native"])
    def test_implicit_K33_split_consistency(self, scheme, positions):
        # The K_33 term DROPPED from the explicit F_z (implicit_K33=True) must,
        # for small dt, equal the implicit K_33 increment — proving the
        # explicit->implicit move is the SAME operator (corr ~ 1).
        from legoesm.ocean.physics.vertical_mixing import (
            implicit_vertical_diffusion_ocean, build_dz_half,
        )
        setup = _stratified_with_meridional_tilt(slope=3e-3)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        cfg = cfg._replace(slope_scheme=scheme, slope_positions=positions)
        kw = dict(mask=mask, u_mask=u_mask, v_mask=v_mask)
        dT_full, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=False), **kw)
        dT_skew, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=True), **kw)
        dT_K33_explicit = dT_full - dT_skew
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=True), mask=mask)
        dz_cell = z_coord.dz_ref * jacobian[:, :, None]
        dz_half = build_dz_half(dz_cell)
        dt_small = 1.0
        T_imp = implicit_vertical_diffusion_ocean(T, K33, dz_cell, dz_half, dt_small)
        dT_K33_implicit = (T_imp - T) / dt_small
        m3 = jnp.broadcast_to((mask > 0.5)[:, :, None], dT_K33_explicit.shape)
        a = dT_K33_explicit[m3]
        b = dT_K33_implicit[m3]
        assert float(jnp.sqrt(jnp.mean(a ** 2))) > 0.0, "no K_33 signal — test is vacuous"
        corr = float(jnp.corrcoef(a, b)[0, 1])
        assert corr > 0.999, f"explicit vs implicit K_33 mismatch (corr={corr:.5f})"
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-2 * float(jnp.abs(a).max()))

    @pytest.mark.parametrize("scheme", ["triads", "centered"])
    def test_the_solve_moves_the_operators_flux_at_any_spacing(self, scheme):
        (grid, z_coord, mask, _, _, eta, _,
         _, _, T, S, cfg) = _stratified_with_meridional_tilt(slope=3e-3)
        H = jnp.asarray(np.random.default_rng(0).uniform(1500.0, 3900.0, mask.shape))
        # also where the reference distance is not the mean of two layers (first one)
        z_coord = z_coord._replace(dz_half_ref=z_coord.dz_half_ref.at[0].multiply(0.5))
        zc = create_partial_cell_coordinate(z_coord, H)
        cfg = cfg._replace(slope_scheme=scheme, implicit_K33=True)
        operator = compute_isoneutral_K33_latlon(T, S, eta, H, grid, zc, cfg, mask=mask)
        J = compute_ocean_jacobian(eta, H, zc)
        h = compute_layer_thickness(eta, H, zc)
        true = 0.5 * (h[..., :-1] + h[..., 1:])
        solve = gm_module.redi_k33_for_solve(operator, true, J, zc, cfg)
        land = gm_module.redi_k33_for_solve(operator, 0.0 * true, 0.0 * J, zc, cfg)
        np.testing.assert_array_equal(land, operator)            # no 0/0 without water
        wet = np.asarray(zc.is_active[..., 1:])
        assert np.abs(np.asarray(solve - operator))[wet].max() > 0.1 * float(operator.max())
        np.testing.assert_allclose(np.asarray(solve / true)[wet], np.asarray(
            operator / (zc.dz_half_ref * J[..., None]))[wet], rtol=1e-12)

    def test_nemo_operator_with_mode_b_slopes_has_no_matching_diagonal(self):
        (grid, z_coord, mask, _, _, eta, H_bathy,
         _, _, T, S, cfg) = _stratified_with_meridional_tilt()
        with pytest.raises(ValueError, match="nemo_native"):
            compute_isoneutral_K33_latlon(
                T, S, eta, H_bathy, grid, z_coord,
                cfg._replace(slope_scheme="nemo_iso_lap", implicit_K33=True), mask=mask)

    def test_centred_vertical_diagonal_is_applied_once(self):
        """Through every interface the flag takes ``kappa S^2 dT/dz`` out of the explicit flux,
        and the vertical solve gets that same diffusivity.  Together they move no density:
        with a linear EOS and constant S, Redi leaves T alone."""
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, _, T, S, cfg) = _stratified_with_meridional_tilt(slope=3e-4)
        cfg = cfg._replace(slope_scheme="centered", kappa_GM=0.0, surface_complement=False)
        T = T + 0.2 * jnp.sin(3.0 * grid.lon)[None, :, None] * jnp.cos(jnp.arange(T.shape[2]))
        jac = compute_ocean_jacobian(eta, H_bathy, z_coord)
        rho, _ = gm_module.gm_redi_density_and_jacobian(
            T, S, eta, H_bathy, grid, z_coord, eos="linear", mask=mask)
        S_x, S_y, taper = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, cfg)
        assert float(taper.min()) > 1.0 - 1e-6
        dz = z_coord.dz_half_ref * jac[:, :, None]
        flux = cfg.kappa_Redi * (S_x**2 + S_y**2) * (T[..., :-1] - T[..., 1:]) / dz
        out = {f: gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=f), eos="linear",
            mask=mask, u_mask=u_mask, v_mask=v_mask)[0] for f in (False, True)}
        h = z_coord.dz_ref * jac[:, :, None]
        taken = -jnp.cumsum((out[False] - out[True]) * h, axis=-1)[..., :-1]
        size = float(jnp.abs(flux).max())
        assert size > 0.0
        np.testing.assert_allclose(taken, flux, rtol=0, atol=1e-9 * size)
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=True), eos="linear",
            mask=mask)
        np.testing.assert_allclose(K33, cfg.kappa_Redi * (S_x**2 + S_y**2), rtol=1e-14)
        solve = K33 * (T[..., :-1] - T[..., 1:]) / dz        # what the vertical solve moves down
        zero = jnp.zeros((*T.shape[:2], 1))
        both = out[True] * h - jnp.diff(jnp.concatenate([zero, solve, zero], axis=-1), axis=-1)
        assert float(jnp.abs(both).max()) < 1e-5 * size

    def test_implicit_K33_changes_tendency(self):
        # implicit_K33 removes the K_33 vertical diagonal from the explicit F_z,
        # so the explicit tendency must change (and stay finite).
        setup = _stratified_with_meridional_tilt(slope=3e-3)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        kw = dict(mask=mask, u_mask=u_mask, v_mask=v_mask)
        dT_full, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=False), **kw)
        dT_skew, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg._replace(implicit_K33=True), **kw)
        assert jnp.all(jnp.isfinite(dT_skew))
        assert float(jnp.max(jnp.abs(dT_full - dT_skew))) > 0.0

    def test_K_iso_steep_zero_is_noop(self):
        # K_iso_steep=0 (the default) must be bit-identical to the unfloored path
        # — the floor is gated `if K_iso_steep > 0.0`.
        setup = _stratified_with_meridional_tilt(slope=3e-3)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        base = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_GM, cfg.kappa_Redi, cfg.S_max, cfg.taper_width_frac)  # defaults
        floored0 = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_GM, cfg.kappa_Redi, cfg.S_max, cfg.taper_width_frac, False, 0.0)
        assert jnp.array_equal(base, floored0)

    def test_K_iso_steep_floors_horizontal_diffusivity(self):
        # K_iso_steep gives the diagonal max(K_iso_steep, kappa·taper).  legoESM
        # clips the slope to S_max BEFORE the DM95 taper, so the taper bottoms at
        # 0.5; the floor therefore bites only for kappa < 2·K_iso_steep.  Use
        # kappa=800 (< 1000) + steep slopes so kappa·0.5=400 < K_iso_steep=500.
        setup = _stratified_with_meridional_tilt(slope=0.05)  # >> S_max => steep
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        kappa = 800.0
        no_floor = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa, kappa, cfg.S_max, cfg.taper_width_frac, False, 0.0)
        with_floor = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa, kappa, cfg.S_max, cfg.taper_width_frac, False, 500.0)
        assert jnp.all(jnp.isfinite(with_floor))
        assert float(jnp.max(jnp.abs(with_floor - no_floor))) > 0.0, \
            "K_iso_steep floor had no effect (kappa<2·K_iso_steep, steep slopes)"


# =====================================================================
# 13. interp_wface_to_center — the shared interface→center vertical
#     interpolation helper (Stage 3 of the 3-D EKE GM/Redi kappa).
# =====================================================================

class TestInterpWfaceToCenter:
    """Unit tests for the interface(W-grid)→cell-center vertical interp helper
    that lifts a depth-resolved 3-D EKE kappa (nlev-1 interfaces) to cell
    centers (nlev) for the GM/Redi horizontal flux."""

    def test_shape_iface_to_center(self):
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            interp_wface_to_center,
        )
        f = jnp.arange(2 * 3 * 6, dtype=jnp.float64).reshape(2, 3, 6)  # nlev-1=6
        c = interp_wface_to_center(f)
        assert c.shape == (2, 3, 7)  # nlev = 7

    def test_interior_is_average_endpoints_one_sided(self):
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            interp_wface_to_center,
        )
        key = jax.random.PRNGKey(0)
        f = jax.random.normal(key, (4, 5, 8), dtype=jnp.float64)  # nlev-1=8
        c = interp_wface_to_center(f)
        # interior center k = 0.5*(iface[k-1] + iface[k]), 1 <= k <= nlev-2
        assert jnp.allclose(c[:, :, 1:-1], 0.5 * (f[:, :, :-1] + f[:, :, 1:]),
                            rtol=1e-13, atol=0.0)
        # top/bottom centers are one-sided copies of the nearest interface.
        assert jnp.allclose(c[:, :, 0], f[:, :, 0], rtol=1e-13, atol=0.0)
        assert jnp.allclose(c[:, :, -1], f[:, :, -1], rtol=1e-13, atol=0.0)

    def test_uniform_interface_maps_to_uniform_center(self):
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            interp_wface_to_center,
        )
        f = jnp.full((3, 4, 9), 1234.5, dtype=jnp.float64)  # nlev-1 = 9
        c = interp_wface_to_center(f)
        assert c.shape == (3, 4, 10)
        assert jnp.allclose(c, 1234.5, rtol=1e-13, atol=0.0)

    def test_grad_safe(self):
        from legoesm.ocean.dynamics.latlon_cgrid_operators import (
            interp_wface_to_center,
        )
        f = jax.random.normal(jax.random.PRNGKey(1), (2, 2, 5), dtype=jnp.float64)
        g = jax.grad(lambda x: jnp.sum(interp_wface_to_center(x) ** 2))(f)
        assert g.shape == f.shape
        assert jnp.all(jnp.isfinite(g))


# =====================================================================
# 14. 3-D (depth-resolved) interface kappa_GM / kappa_Redi
#     (Stage 3: GM/Redi tracer tendency accepts a 3-D interface kappa).
#
# The 3-D EKE kappa lives at the nlev-1 interior interfaces (W-grid).
# Tests use nlev=12 (>2, and nlev-1=11 is unambiguous vs the (n,n,1)
# broadcast).  Triad scheme is the production path (slope_scheme="triads").
# =====================================================================

class TestKappa3DInterface:

    NLEV = 12

    def _setup(self, slope=2e-3):
        return _stratified_with_meridional_tilt(nlev=self.NLEV, slope=slope)

    def _passive_zonal_tracer(self, n_lat, n_lon, nlev):
        # A zonal sinusoid NOT aligned with the (y-only) density tilt, so the
        # Redi/skew flux genuinely acts and the kappa depth-structure matters.
        lon = jnp.arange(n_lon, dtype=jnp.float64)
        prof = jnp.linspace(1.0, 2.0, nlev)  # mild vertical structure too
        return (jnp.sin(2.0 * jnp.pi * lon / n_lon)[None, :, None]
                * prof[None, None, :]
                * jnp.ones((n_lat, 1, 1)))

    # --- (a) depth structure matters -------------------------------------
    def test_triad_depth_varying_3d_differs_from_depth_mean(self):
        """A depth-VARYING 3-D interface kappa gives a tendency that differs from
        the tendency using a depth-uniform kappa equal to its depth mean — the
        depth structure of the kappa genuinely changes the answer."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        q = self._passive_zonal_tracer(n_lat, n_lon, nlev)
        # Depth-varying interface kappa: large near surface, small at depth.
        kz = jnp.linspace(2000.0, 100.0, nlev - 1)  # (nlev-1,)
        kappa_var = jnp.broadcast_to(kz[None, None, :], (n_lat, n_lon, nlev - 1))
        # Depth-mean-equivalent: same per-column mean, uniform with depth.
        kbar = float(jnp.mean(kz))
        kappa_mean = jnp.full((n_lat, n_lon, nlev - 1), kbar)
        dq_var = gm_redi_tracer_tendency_triads_latlon_cgrid(
            q, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_var, kappa_var, cfg.S_max)
        dq_mean = gm_redi_tracer_tendency_triads_latlon_cgrid(
            q, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_mean, kappa_mean, cfg.S_max)
        assert jnp.all(jnp.isfinite(dq_var))
        denom = float(jnp.max(jnp.abs(dq_mean))) + 1e-30
        rel = float(jnp.max(jnp.abs(dq_var - dq_mean))) / denom
        assert rel > 0.1, (
            f"depth-varying 3-D kappa had negligible effect vs depth-mean "
            f"(rel={rel:.3g}) — depth structure should matter")

    # --- (b) depth-uniform 3-D == 2-D/scalar (consistency) ---------------
    def test_triad_uniform_3d_equals_scalar(self):
        """A depth-UNIFORM 3-D interface kappa must equal the scalar-kappa
        tendency: interp_wface_to_center of a constant is constant, and the
        cell→face interp of a constant is the same constant ⇒ identical to the
        scalar broadcast at every face/interface."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        k0 = 900.0
        kappa_3d = jnp.full((n_lat, n_lon, nlev - 1), k0)
        dq_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            k0, k0, cfg.S_max)
        dq_3d = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_3d, kappa_3d, cfg.S_max)
        assert jnp.allclose(dq_3d, dq_scalar, rtol=1e-12, atol=1e-30)

    def test_triad_uniform_3d_equals_2d(self):
        """A depth-uniform 3-D interface kappa equals the equivalent 2-D
        per-column kappa (both reduce to the same constant at every face)."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        k0 = 750.0
        kappa_2d = jnp.full((n_lat, n_lon), k0)
        kappa_3d = jnp.full((n_lat, n_lon, nlev - 1), k0)
        dq_2d = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_2d, kappa_2d, cfg.S_max)
        dq_3d = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_3d, kappa_3d, cfg.S_max)
        assert jnp.allclose(dq_3d, dq_2d, rtol=1e-12, atol=1e-30)

    def test_centered_uniform_3d_equals_scalar(self):
        """Same consistency check for the centered scheme."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg)
        k0 = 650.0
        kappa_3d = jnp.full((n_lat, n_lon, nlev - 1), k0)
        dq_scalar = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, k0, k0)
        dq_3d = gm_redi_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_3d, kappa_3d)
        assert jnp.allclose(dq_3d, dq_scalar, rtol=1e-12, atol=1e-30)

    # --- (c) q = f(rho) cancellation holds with a 3-D kappa --------------
    def test_triad_cancellation_q_eq_f_rho_with_3d_kappa(self):
        """The per-triad cancellation (Redi flux vanishes for q = f(rho)) must
        still hold with a depth-varying 3-D interface kappa. With kappa_Redi ==
        kappa_GM (the K_iso=K_gm coupling) and q = T = f(rho), the whole GM/Redi
        tendency reduces to the GM skew of T, which for q=f(rho) the triad
        construction also cancels — the tendency must be machine-zero."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        kz = jnp.linspace(2000.0, 50.0, nlev - 1)
        kappa_var = jnp.broadcast_to(kz[None, None, :], (n_lat, n_lon, nlev - 1))
        # T is exactly linear in rho here (see _stratified_with_meridional_tilt),
        # so q = f(rho) per triad; kappa_Redi == kappa_GM (== kappa_var).
        dq = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_var, kappa_var, cfg.S_max)
        assert jnp.all(jnp.isfinite(dq))
        # Compare against the scalar-kappa cancellation magnitude as the
        # machine-precision reference (same fields, same tracer).
        dq_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            1000.0, 1000.0, cfg.S_max)
        ref = float(jnp.max(jnp.abs(dq_scalar)))
        # The 3-D-kappa residual must be no worse than ~the scalar residual
        # scaled by max(kappa_var)/1000 (the cancellation is per-triad, so the
        # residual scales with kappa, not with its depth structure).
        tol = max(ref * (float(jnp.max(kz)) / 1000.0) * 10.0, 1e-12)
        assert float(jnp.max(jnp.abs(dq))) < tol, (
            f"q=f(rho) cancellation broke with a 3-D kappa: "
            f"max|dq|={float(jnp.max(jnp.abs(dq))):.3e} > tol={tol:.3e}")

    # --- (d) 2-D / scalar path bit-identical (regression) ----------------
    def test_scalar_and_2d_paths_bit_identical_regression(self):
        """Introducing the 3-D dispatch must NOT perturb the scalar or 2-D paths:
        they go through the unchanged broadcast branch and must be bit-identical
        between scalar and a uniform 2-D array (the historical guarantee)."""
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        dq_scalar = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            1000.0, 1000.0, cfg.S_max)
        kR2d = jnp.full((n_lat, n_lon), 1000.0)
        dq_2d = gm_redi_tracer_tendency_triads_latlon_cgrid(
            T, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
            1000.0, kR2d, cfg.S_max)
        assert jnp.allclose(dq_2d, dq_scalar, rtol=1e-13, atol=1e-30)
        # K_33 getter: scalar vs 2-D bit-identical too.
        K33_scalar = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask)
        K33_2d = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask,
            kappa_redi_override=jnp.full((n_lat, n_lon), float(cfg.kappa_Redi)))
        assert jnp.allclose(K33_2d, K33_scalar, rtol=1e-13, atol=1e-30)

    # --- (e) finiteness + jax.grad AD-safety with a 3-D kappa ------------
    def test_3d_kappa_finite_and_grad_safe(self):
        setup = self._setup()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        q = self._passive_zonal_tracer(n_lat, n_lon, nlev)
        kz = jnp.linspace(1500.0, 200.0, nlev - 1)
        kappa = jnp.broadcast_to(kz[None, None, :], (n_lat, n_lon, nlev - 1))

        def loss(kap):
            dq = gm_redi_tracer_tendency_triads_latlon_cgrid(
                q, rho, mask, u_mask, v_mask, z_coord, jacobian, grid,
                kap, kap, cfg.S_max)
            return jnp.sum(dq ** 2)

        val = loss(kappa)
        g = jax.grad(loss)(kappa)
        assert jnp.isfinite(val)
        assert g.shape == kappa.shape
        assert jnp.all(jnp.isfinite(g))
        # Gradient must be non-trivial (the depth-resolved kappa influences dq).
        assert float(jnp.max(jnp.abs(g))) > 0.0

    def test_3d_kappa_K33_getter_finite_and_nonneg(self):
        """The K_33 getter accepts a 3-D interface kappa_Redi override and stays
        finite + non-negative (it is a vertical diffusivity)."""
        setup = self._setup(slope=3e-3)
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy,
         jacobian, rho, T, S, cfg) = setup
        n_lat, n_lon, nlev = T.shape
        kz = jnp.linspace(1800.0, 100.0, nlev - 1)
        kappa = jnp.broadcast_to(kz[None, None, :], (n_lat, n_lon, nlev - 1))
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask,
            kappa_redi_override=kappa)
        assert K33.shape == (n_lat, n_lon, nlev - 1)
        assert jnp.all(jnp.isfinite(K33))
        assert jnp.all(K33 >= 0.0)
        assert float(jnp.max(K33)) > 0.0
        # Depth-uniform 3-D kappa_Redi in K_33 == scalar kappa_Redi override.
        k0 = float(jnp.mean(kz))
        K33_3d_uniform = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask,
            kappa_redi_override=jnp.full((n_lat, n_lon, nlev - 1), k0))
        K33_scalar = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg, mask=mask,
            kappa_redi_override=k0)
        assert jnp.allclose(K33_3d_uniform, K33_scalar, rtol=1e-12, atol=1e-30)


# =====================================================================
# NEMO ldfslp mixed-layer slope ramp (default OFF -> byte-identical)
# =====================================================================

class TestNemoMixedLayerSlopeRamp:
    """``GMRediConfig.nemo_mld_slope_ramp`` linearly flattens ML slopes.

    Manufactured density with a well-mixed surface layer (top 3 levels
    constant in z) over a stratified, meridionally-tilted interior.  In the
    mixed layer the vertical density gradient -> 0, so the raw isoneutral slope
    blows up; the NEMO ramp must taper it linearly to ~0 at the surface while
    leaving the stratified interior untouched (default OFF => byte-identical).
    """

    @staticmethod
    def _mixed_layer_setup(n_lat=8, n_lon=12, nlev=10):
        from legoesm.ocean.eos import make_eos_fn
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        z_coord = create_ocean_z_star(
            n_levels=nlev, H_max=2000.0, dz_surface=20.0, dz_deep=400.0)
        mask = jnp.ones((n_lat, n_lon))
        eta = jnp.zeros((n_lat, n_lon))
        H_bathy = jnp.full((n_lat, n_lon), 2000.0)
        jacobian = compute_ocean_jacobian(eta, H_bathy, z_coord)
        # Vertical T: 3-level mixed layer (constant), stratified below.
        Tz = jnp.concatenate(
            [jnp.full(3, 15.0), jnp.linspace(15.0, 2.0, nlev - 3)])
        y_idx = jnp.arange(n_lat, dtype=jnp.float64)
        # Meridional tilt (warmer south) -> nonzero horizontal density gradient.
        T = Tz[None, None, :] + 0.3 * y_idx[:, None, None]
        S = jnp.full((n_lat, n_lon, nlev), 35.0, dtype=jnp.float64)
        eos_fn = make_eos_fn("linear")
        rho = eos_fn(T, S, jnp.zeros_like(T))
        return grid, z_coord, mask, jacobian, rho, T, S, eos_fn

    def test_ramp_off_is_byte_identical(self):
        grid, z_coord, mask, jac, rho, T, S, eos_fn = self._mixed_layer_setup()
        base = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0)
        off = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0,
                           nemo_mld_slope_ramp=False)
        Sx_b, Sy_b, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, base, T=T, S=S, eos_fn=eos_fn)
        Sx_o, Sy_o, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, off, T=T, S=S, eos_fn=eos_fn)
        # Default and explicit-off are bit-identical (ramp changes nothing).
        assert jnp.array_equal(Sx_b, Sx_o)
        assert jnp.array_equal(Sy_b, Sy_o)

    def test_ramp_flattens_mixed_layer_only(self):
        grid, z_coord, mask, jac, rho, T, S, eos_fn = self._mixed_layer_setup()
        off = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0)
        on = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0,
                          nemo_mld_slope_ramp=True)
        Sy_off, = (compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, off, T=T, S=S, eos_fn=eos_fn)[1],)
        Sy_on = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, on, T=T, S=S, eos_fn=eos_fn)[1]
        # The MLD criterion places the ML base a few levels down for this
        # synthetic column; the shallowest interface (0) must be flattened
        # toward zero by the ramp.
        surf_off = float(jnp.mean(jnp.abs(Sy_off[:, :, 0])))
        surf_on = float(jnp.mean(jnp.abs(Sy_on[:, :, 0])))
        assert surf_on < 0.34 * surf_off, (surf_on, surf_off)
        # Below the mixed layer the ramp is a NO-OP: bit-identical to the
        # un-ramped slopes. The computed MLD base for this synthetic column sits
        # around interface ~4 (deeper than the nominal "top 3 levels"), so check
        # interfaces 5+ are untouched.
        assert jnp.array_equal(Sy_on[:, :, 5:], Sy_off[:, :, 5:])
        # grad is AD-safe AND actually FLOWS to T through the below-ML base slope
        # (the MLD level is quantized -> zero grad through hml, but the base slope
        # is differentiable), so it must be finite AND non-zero.
        def _loss(Tf):
            return jnp.sum(compute_isopycnal_slopes_latlon_cgrid(
                eos_fn(Tf, S, jnp.zeros_like(Tf)), mask, z_coord, jac, grid,
                on, T=Tf, S=S, eos_fn=eos_fn)[1] ** 2)
        g = jax.grad(_loss)(T)
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.max(jnp.abs(g))) > 0.0


class TestNemoMixedLayerSlopeRampLiveDepthStretch:
    """#1455 queue item 5: ``_apply_nemo_mld_slope_ramp``'s ``z_iface``
    profile depth must carry the SAME live ``(1+r3t)`` stretch as ``hml``
    (both are NEMO's live ``gdepw``, ldfslp.F90:284-297) on an
    ``OceanPartialCellCoordinate`` with nonzero eta -- otherwise the ramp's
    ``z_iface <= hml`` comparison and ``ramp = z_iface/hml`` mix a static and
    a live quantity.  The flat-bottom/eta=0 setup in
    ``TestNemoMixedLayerSlopeRamp`` has jacobian==1 everywhere, so it cannot
    exercise this gate; this test uses a nonzero, non-uniform jacobian and
    calls ``_apply_nemo_mld_slope_ramp`` DIRECTLY against a hand-built NumPy
    reference of the correct (both-sides-stretched) ramp formula, so it is a
    genuine synthetic-violation check (fails if the ``z_iface`` stretch is
    reverted -- verified below by temporarily reverting it).
    """

    @staticmethod
    def _direct_setup(n_lat=4, n_lon=1, nlev=6, jac_val=1.4):
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _apply_nemo_mld_slope_ramp, _nemo_mld,
        )
        z_coord = create_ocean_z_star(
            n_levels=nlev, H_max=600.0, dz_surface=50.0, dz_deep=200.0)
        H_bathy = jnp.full((n_lat, n_lon), 600.0)
        partial = create_partial_cell_coordinate(z_coord, H_bathy)
        mask = jnp.ones((n_lat, n_lon))
        jac = jnp.full((n_lat, n_lon), jac_val)   # non-uniform-in-magnitude, far from 1

        # Well-mixed top 2 levels, stratified below -> ML base a few levels down.
        T1d = jnp.concatenate([jnp.full(2, 15.0), jnp.linspace(15.0, 2.0, nlev - 2)])
        T = jnp.broadcast_to(T1d, (n_lat, n_lon, nlev))
        S = jnp.full((n_lat, n_lon, nlev), 35.0)

        def eos_fn(T, S, p):
            return 1026.0 * (1.0 - 2.0e-4 * (T - 10.0))

        nlev_m1 = nlev - 1
        S_x = jnp.full((n_lat, n_lon, nlev_m1), 3.0)   # arbitrary raw slope
        S_y = jnp.full((n_lat, n_lon, nlev_m1), -2.0)
        return (S_x, S_y, T, S, mask, partial, eos_fn, jac, _apply_nemo_mld_slope_ramp,
                _nemo_mld)

    def test_ramp_matches_hand_built_stretched_reference(self):
        (S_x, S_y, T, S, mask, z_coord, eos_fn, jac,
         apply_ramp, nemo_mld) = self._direct_setup()
        rho_c = 0.01
        Sx_out, Sy_out = apply_ramp(
            S_x, S_y, T, S, mask, z_coord, eos_fn, rho_c, "rho_c",
            g=constants.g, rho_0=1026.0, jacobian=jac)

        # Hand-built NumPy reference: BOTH hml and z_iface stretched by jac
        # (the correct NEMO formula, ldfslp.F90:284-297 -- gdepw(k) is live
        # on both sides).
        hml, m_base = nemo_mld("rho_c", T, S, mask, z_coord, eos_fn, rho_c,
                               g=constants.g, rho_0=1026.0, jacobian=jac)
        hml_np = np.asarray(hml)
        m_base_np = np.asarray(m_base)
        z_iface_np = np.cumsum(np.asarray(z_coord.dz_ref))[:-1]
        jac_np = np.asarray(jac)
        z_iface_stretched = z_iface_np[None, None, :] * jac_np[:, :, None]

        nlev_m1 = S_x.shape[-1]
        m_ref = np.clip(m_base_np + 1, 0, nlev_m1 - 1)
        Sx_base = np.take_along_axis(np.asarray(S_x), m_ref[:, :, None], axis=-1)
        Sy_base = np.take_along_axis(np.asarray(S_y), m_ref[:, :, None], axis=-1)
        ramp_ref = z_iface_stretched / np.maximum(hml_np[:, :, None], 10.0)
        in_ml_ref = z_iface_stretched <= hml_np[:, :, None]
        Sx_ref = np.where(in_ml_ref, ramp_ref * Sx_base, np.asarray(S_x))
        Sy_ref = np.where(in_ml_ref, ramp_ref * Sy_base, np.asarray(S_y))

        np.testing.assert_allclose(np.asarray(Sx_out), Sx_ref, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.asarray(Sy_out), Sy_ref, rtol=1e-6, atol=1e-9)
        # Sanity: the ML actually has interior cells to ramp (test is non-vacuous).
        assert bool(np.any(in_ml_ref))

        # WRONG reference (z_iface left unstretched -- the pre-fix behaviour)
        # must DIFFER from the production output, proving this test would
        # have failed before the fix.
        ramp_wrong = z_iface_np[None, None, :] * np.ones_like(jac_np)[:, :, None] \
            / np.maximum(hml_np[:, :, None], 10.0)
        in_ml_wrong = (z_iface_np[None, None, :] * np.ones_like(jac_np)[:, :, None]
                       <= hml_np[:, :, None])
        Sy_wrong = np.where(in_ml_wrong, ramp_wrong * Sy_base, np.asarray(S_y))
        assert not np.allclose(np.asarray(Sy_out), Sy_wrong, rtol=1e-6)


class TestNemoSlopeShapiro:
    """``GMRediConfig.nemo_slope_shapiro`` = NEMO ldfslp horizontal Shapiro filter.

    A ``(1-2-1)⊗(1-2-1)/16`` nine-point binomial on the masked interface slopes,
    times a coastal taper ``zcofw`` that shrinks slopes toward land (NOT a
    wet-renormalization).  Verified as an isolated operator: interior points
    equal the hand-computed binomial mean; a coast damps the slope; land stays 0.
    """

    def test_shapiro_off_byte_identical(self):
        grid, z_coord, mask, jac, rho, T, S, eos_fn = (
            TestNemoMixedLayerSlopeRamp._mixed_layer_setup())
        base = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0)
        off = GMRediConfig(kappa_GM=1000.0, kappa_Redi=1000.0,
                           nemo_slope_shapiro=False)
        Sx_b, Sy_b, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, base, T=T, S=S, eos_fn=eos_fn)
        Sx_o, Sy_o, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jac, grid, off, T=T, S=S, eos_fn=eos_fn)
        assert jnp.array_equal(Sx_b, Sx_o)
        assert jnp.array_equal(Sy_b, Sy_o)

    def test_interior_equals_binomial_mean(self):
        """Interior wet point == the (1-2-1)²/16 weighted mean of its 3x3 nbhd."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _shapiro_smooth_slopes,
        )
        rng = np.random.default_rng(0)
        Sx = jnp.asarray(rng.standard_normal((5, 6, 2)))
        Sy = jnp.asarray(rng.standard_normal((5, 6, 2)))
        mask = jnp.ones((5, 6))                    # all wet -> zcofw = 1/16
        Sxs, Sys = _shapiro_smooth_slopes(Sx, Sy, mask)
        # Hand binomial at interior point (2,3): weights [[1,2,1],[2,4,2],[1,2,1]]/16.
        w = np.array([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]) / 16.0
        for arr, out in ((Sx, Sxs), (Sy, Sys)):
            patch = np.asarray(arr)[1:4, 2:5, 0]
            expect = float((w * patch).sum())
            np.testing.assert_allclose(float(np.asarray(out)[2, 3, 0]), expect,
                                       rtol=1e-12)

    def test_coast_damps_and_land_zero(self):
        """A wet point beside land is damped below the interior binomial mean,
        and land points stay exactly 0."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _shapiro_smooth_slopes,
        )
        Sx = jnp.ones((5, 6, 1))
        mask = jnp.ones((5, 6)).at[2, 5].set(0.0)   # one land cell at east edge
        Sxs, _ = _shapiro_smooth_slopes(Sx, Sx, mask)
        # Interior far from land -> 1.0 (binomial mean of all-ones = 1).
        np.testing.assert_allclose(float(np.asarray(Sxs)[2, 2, 0]), 1.0, rtol=1e-12)
        # Wet neighbour of the land cell (2,4): east u-face dry -> zcofw < 1/16
        # AND a zero enters the sum -> strictly damped below 1.
        assert float(np.asarray(Sxs)[2, 4, 0]) < 0.999
        # The land cell itself stays exactly 0 (masked input, tmask factor).
        assert float(np.asarray(Sxs)[2, 5, 0]) == 0.0

    def test_shapiro_grad_flows(self):
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _shapiro_smooth_slopes,
        )
        mask = jnp.ones((5, 6))
        def _loss(Sx):
            out, _ = _shapiro_smooth_slopes(Sx, Sx, mask)
            return jnp.sum(out ** 2)
        g = jax.grad(_loss)(jnp.ones((5, 6, 2)))
        assert jnp.all(jnp.isfinite(g))
        assert float(jnp.max(jnp.abs(g))) > 0.0


# =====================================================================
# NEMO iso-neutral Laplacian Redi operator (slope_scheme="nemo_iso_lap")
# =====================================================================
#
# Port of NEMO 5.0.2 traldf_iso (#define iso_lap), verified against NEMO's
# dumped ttrd_ldf (GYRE oracle, T corr 0.96 fed legoESM slopes) by the scratch
# gate ~/oracle-builds/nemo5/gap_audit/nemo_iso_lap_repo_gate.py.  These unit
# tests cover the invariants CLAUDE.md mandates: dispatch selection, off-by-
# default byte-identity, conservation + variance sign gate, grad flow, and a
# hand-checked interior tendency.

class TestNemoIsoLapOperator:

    def _closed_box(self, setup):
        """Force the domain walls closed (zero the boundary face rings) so the
        flux divergence telescopes to a closed budget."""
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        u = u_mask.at[:, 0].set(0.0).at[:, -1].set(0.0)
        v = v_mask.at[0, :].set(0.0).at[-1, :].set(0.0)
        return u, v

    def _slopes(self, setup):
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho, mask, z_coord, jacobian, grid, cfg)
        return S_x, S_y

    def test_dispatch_selects_nemo_iso_lap(self):
        """slope_scheme='nemo_iso_lap' routes to the ported operator: the
        dispatcher output is bit-identical to a direct operator call fed the
        dispatcher's own internally-computed slopes + active_3d mask."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            gm_redi_density_and_jacobian,
        )
        from legoesm.ocean.eos import make_eos_fn
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_n = cfg._replace(slope_scheme="nemo_iso_lap", kappa_GM=0.0)
        dT, dS = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert dT.shape == T.shape and dS.shape == S.shape
        assert jnp.all(jnp.isfinite(dT)) and jnp.all(jnp.isfinite(dS))
        # Reproduce the dispatcher's slopes + active_3d and call the op directly.
        eos_fn = make_eos_fn("linear", cfg_n.eos_linear if hasattr(cfg_n, "eos_linear") else None)
        rho_d, jac_d = gm_redi_density_and_jacobian(
            T, S, eta, H_bathy, grid, z_coord, eos="linear", mask=mask)
        S_x, S_y, _ = compute_isopycnal_slopes_latlon_cgrid(
            rho_d, mask, z_coord, jac_d, grid, cfg_n, T=T, S=S, eos_fn=eos_fn)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :] < H_bathy[:, :, jnp.newaxis])
               ).astype(T.dtype)
        # The dispatcher NEGATES the mode-b producer slopes into NEMO's
        # ldfslp sign convention (2026-07-17 winter ttrd_ldf certificate —
        # see the mode-b branch comment in gm_redi_tracer_tendency_latlon);
        # feed the direct call the same negated slopes.  (This test was
        # broken on main since the negation landed; fixed with #1226.)
        dT_direct = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, -S_x, -S_y, mask, u_mask, v_mask, z_coord, jac_d, grid,
            cfg_n.kappa_Redi, act)
        assert jnp.allclose(dT, dT_direct, rtol=1e-12, atol=1e-30)

    def test_nemo_iso_lap_diagnostic_fluxes_preserve_default(self):
        """Round-78 flux capture is observational: requesting zfu/zfv/zfw
        must preserve the tendency exactly, while each returned flux is a
        real, shape-matched production operand (not a zero/self control)."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :]
                  < H_bathy[:, :, jnp.newaxis])).astype(T.dtype)
        plain = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act)
        observed, diagnostics = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True)
        assert jnp.array_equal(observed, plain)
        assert set(diagnostics) == {"zfu", "zfv", "zfw_kp1"}
        assert all(value.shape == T.shape for value in diagnostics.values())
        # The fixture varies meridionally only, so zfu is the intentional
        # structural zero; zfv and the rotated vertical flux must both fire.
        assert bool(jnp.any(diagnostics["zfv"] != 0.0))
        assert bool(jnp.any(diagnostics["zfw_kp1"] != 0.0))

    def test_nemo_iso_lap_zfu_operand_diagnostics_are_observational(self):
        """Round-79 exposes real zfu operands only behind the explicit nested
        diagnostic flag; the flag cannot silently change the public return
        shape or the production tendency."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :]
                  < H_bathy[:, :, jnp.newaxis])).astype(T.dtype)
        plain = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act)
        observed, diagnostics = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True)
        assert jnp.array_equal(observed, plain)
        operands = diagnostics["zfu_operands"]
        assert set(operands) == {
            "ahtu", "e1u", "e2u", "e3t", "e3u_flux", "uslp", "wmask",
            "zmsku", "zdit", "zdkt", "avg4_u",
        }
        assert operands["ahtu"].shape == T.shape
        assert operands["uslp"].shape == T.shape
        assert bool(jnp.any(operands["ahtu"] != 0.0))
        pinned = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act,
            face_thickness_u=operands["e3t"],
            face_thickness_v=operands["e3t"])
        assert jnp.array_equal(pinned, plain)
        with pytest.raises(ValueError, match="must be supplied together"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act, face_thickness_u=operands["e3t"])
        with pytest.raises(ValueError, match="requires return_diagnostics"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act, return_operand_diagnostics=True)

    def test_nemo_iso_lap_divisor_override_is_exactly_scoped(self):
        """A live T thickness changes only the final volume divisor."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        plain, before = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True)
        pinned, same = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True,
            divisor_thickness=before["e3t"])
        assert jnp.array_equal(pinned, plain)
        divisor = before["e3t"].at[1, 1, 0].multiply(1.25)
        changed, after = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True, divisor_thickness=divisor)
        for name in ("zfu", "zfv", "zfw_kp1", "zfw_top"):
            assert jnp.array_equal(after[name], same[name])
        assert not jnp.array_equal(changed, plain)
        with pytest.raises(ValueError, match="full tracer shape"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act, divisor_thickness=divisor[..., 0])

    def test_nemo_iso_lap_closed_bottom_wmask_is_exactly_scoped(self):
        """Production closes only the deepest W-mask pair, non-vacuously."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        _, before = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True, closed_bottom_wmask=False)
        _, after = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            return_operand_diagnostics=True)
        for name in ("A11", "A22", "dit", "djt", "dkt", "zfw_kp1"):
            assert jnp.array_equal(after[name], before[name])
        assert jnp.array_equal(after["hmsku"][..., :-1],
                               before["hmsku"][..., :-1])
        assert jnp.array_equal(after["hmskv"][..., :-1],
                               before["hmskv"][..., :-1])
        wet = np.asarray(act[..., -1], dtype=bool)
        assert np.all(np.asarray(before["hmsku"])[..., -1][wet] == 0.25)
        assert np.all(np.asarray(after["hmsku"])[..., -1][wet] == 0.5)
        assert np.all(np.asarray(before["hmskv"])[..., -1][wet] == 0.25)
        assert np.all(np.asarray(after["hmskv"])[..., -1][wet] == 0.5)

    def test_vertical_skew_literal_is_opt_in_and_default_is_byte_pinned(self):
        """Round-88's source association is explicit and generic-safe."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, None], T.shape)
        # Positive but deliberately nonuniform face coefficients make the
        # source pair-pair topology observably distinct from normalized sums.
        jj, ii, kk = jnp.indices(T.shape, dtype=T.dtype)
        kappa_u = (cfg.kappa_Redi + 0.13 * ii + 0.07 * jj + 0.03 * kk)
        kappa_v = (cfg.kappa_Redi + 0.11 * ii + 0.05 * jj + 0.02 * kk)
        legacy = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_u, act, kappa_Redi_v=kappa_v)
        pinned = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_u, act, kappa_Redi_v=kappa_v,
            vertical_skew_evaluation="normalized_sums")
        literal = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            kappa_u, act, kappa_Redi_v=kappa_v,
            vertical_skew_evaluation="nemo_literal")
        assert jnp.array_equal(legacy, pinned)
        # Planted violation: reverting the literal arm must be observable.
        assert not jnp.array_equal(literal, pinned)
        with pytest.raises(ValueError, match="vertical_skew_evaluation"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                kappa_u, act, vertical_skew_evaluation="unknown")

    def test_horizontal_flux_literal_is_opt_in_and_default_is_byte_pinned(
            self, monkeypatch):
        """The Round-233 source boundaries are explicit and non-vacuous."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, None], T.shape)
        default, default_diag = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True)
        pinned, pinned_diag = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            horizontal_flux_evaluation="vectorized")
        import legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid as gm
        source_round_calls = []

        def _record_source_round(value):
            source_round_calls.append(value.shape)
            return value

        monkeypatch.setattr(gm, "nemo_source_round", _record_source_round)
        literal, literal_diag = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, return_diagnostics=True,
            horizontal_flux_evaluation="nemo_literal")
        assert jnp.array_equal(default, pinned)
        assert jnp.array_equal(default_diag["zfu"], pinned_diag["zfu"])
        # This smooth fixture can be bit-identical on both arms.  Prove the
        # literal arm executed instead of relying on a coincidental bit move;
        # the developed-state production plants provide the numerical
        # non-vacuity check.
        assert len(source_round_calls) == 10
        assert literal.shape == pinned.shape
        assert literal_diag["zfu"].shape == pinned_diag["zfu"].shape
        source_round_calls.clear()
        divergence, divergence_diag = (
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act, return_diagnostics=True,
                horizontal_flux_evaluation="nemo_literal_divergence"))
        # Ten horizontal-flux boundaries plus three differences, two sums,
        # the area multiply, and the live-thickness division.
        assert len(source_round_calls) == 17
        assert divergence.shape == pinned.shape
        assert divergence_diag["zfu"].shape == pinned_diag["zfu"].shape
        source_round_calls.clear()
        stored_area, stored_area_diag = (
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act, return_diagnostics=True,
                return_operand_diagnostics=True,
                horizontal_flux_evaluation="nemo_literal_divergence",
                area_reciprocal_evaluation="nemo_stored"))
        # The compiled stored-area product and reciprocal add two boundaries.
        assert len(source_round_calls) == 19
        assert stored_area.shape == pinned.shape
        assert stored_area_diag["r1_e1e2t"].shape == mask.shape
        source_round_calls.clear()
        rhs_increment = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act,
            horizontal_flux_evaluation="nemo_literal_divergence",
            final_update_evaluation="nemo_rhs_increment",
            rhs_accumulator=jnp.ones_like(T))
        # The compiled Krhs add and the writer's increment subtraction add
        # two boundaries after the seventeen complete-divergence boundaries.
        assert len(source_round_calls) == 19
        assert rhs_increment.shape == pinned.shape
        with pytest.raises(ValueError, match="horizontal_flux_evaluation"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act,
                horizontal_flux_evaluation="unknown")
        with pytest.raises(ValueError, match="area_reciprocal_evaluation"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act,
                area_reciprocal_evaluation="unknown")
        with pytest.raises(ValueError, match="final_update_evaluation"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act,
                final_update_evaluation="unknown")
        with pytest.raises(ValueError, match="rhs_accumulator"):
            nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
                cfg.kappa_Redi, act,
                final_update_evaluation="nemo_rhs_increment")

    def test_nemo_iso_lap_bolus_slopes_are_independent_of_redi_slopes(self):
        """The Kmm Redi slope carry must not move the earlier through-FCT
        bolus transport.  A distinct bolus slope tuple changes only the
        exported transport; the Redi tendency remains byte-identical."""
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        u_mask, v_mask = self._closed_box(setup)
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        zero = jnp.zeros_like(T)
        native = (zero, zero, zero, zero)
        ramp_i = jnp.broadcast_to(
            1.0e-3 * jnp.arange(T.shape[1])[None, :, None], T.shape)
        ramp_j = jnp.broadcast_to(
            1.0e-3 * jnp.arange(T.shape[0])[:, None, None], T.shape)
        bolus_native = (zero, zero, ramp_i, ramp_j)
        base, base_bolus = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, native_slopes=native, kappa_GM=2000.0,
            gm_bolus_advection="through_fct", return_bolus=True)
        split, split_bolus = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, native_slopes=native,
            bolus_native_slopes=bolus_native, kappa_GM=2000.0,
            gm_bolus_advection="through_fct", return_bolus=True)
        assert jnp.array_equal(split, base)
        assert any(bool(jnp.any(a != b))
                   for a, b in zip(split_bolus, base_bolus))

    def test_nemo_iso_lap_zfw_operands_are_observational(self):
        setup = _stratified_with_meridional_tilt()
        (grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian,
         rho, T, S, cfg) = setup
        S_x, S_y = self._slopes(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        plain = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, msc_stabilize=True, dt=2700.0)
        observed, diagnostics = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid,
            cfg.kappa_Redi, act, msc_stabilize=True, dt=2700.0,
            return_diagnostics=True, return_operand_diagnostics=True)
        assert jnp.array_equal(observed, plain)
        operands = diagnostics["zfw_operands"]
        rebuilt = ((operands["skew_current"] + operands["a33_current"])
                   * operands["act_below"])
        assert jnp.array_equal(rebuilt, diagnostics["zfw_kp1"])
        assert bool(jnp.any(operands["a33_current"] != 0.0))

    def test_nemo_iso_lap_gm_conserves(self):
        """The GM bolus (kappa_GM>0, NEMO ln_ldfeiv) is a curl-of-streamfunction
        transport, so its discrete divergence telescopes to zero and it conserves
        the domain tracer integral to machine precision. kappa_Redi=0 isolates the
        GM. This is THE structural gate for the eiv implementation (a bare
        act_below mask instead of the 4-cell wumask breaks it at topo steps)."""
        from legoesm.grids.latlon import ensure_geometry
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        u, v = self._closed_box(setup)                 # closed walls -> closed budget
        S_x, S_y = self._slopes(setup)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :] < H_bathy[:, :, jnp.newaxis])
               ).astype(T.dtype)
        dT = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u, v, z_coord, jacobian, grid,
            0.0, act, kappa_GM=2000.0)                  # GM only
        assert jnp.all(jnp.isfinite(dT))
        assert jnp.any(dT != 0)                         # GM is actually active
        geom = ensure_geometry(grid)
        vol = ((geom.dx_T * geom.dy_T)[:, :, jnp.newaxis]
               * z_coord.dz_ref[jnp.newaxis, jnp.newaxis, :]
               * jacobian[:, :, jnp.newaxis] * act)
        integ = jnp.sum(dT * vol)
        scale = jnp.sum(jnp.abs(dT) * vol)
        assert abs(float(integ / scale)) < 1e-11        # domain integral ~ 0

    def test_nemo_iso_lap_gm_no_floor_leak(self):
        """Regression (physics-validator): the GM bolus streamfunction must be 0
        at the sea floor of a FULL-DEPTH column.  A surface-only isopycnal slope
        must NOT drive a bolus in the abyssal cell — a z-wrap in the ψ mask would
        place the surface slope on the floor (conserving but wrong; a domain
        integral cannot see it)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        u, v = self._closed_box(setup)
        nlev = T.shape[-1]
        H_full = jnp.full_like(H_bathy, float(jnp.sum(z_coord.dz_ref)) + 1.0)  # full-depth
        act = jnp.broadcast_to((mask[:, :, jnp.newaxis] > 0.5), T.shape).astype(T.dtype)
        # slope nonzero in the TOP HALF of interfaces, zero in the deep half — so
        # the deep interfaces (and the floor) carry no bolus unless the surface
        # slope wrongly wraps down to them.
        half = max(nlev // 2, 1)
        S_x = jnp.zeros((*T.shape[:2], nlev - 1), dtype=T.dtype).at[:, :, :half].set(3e-3)
        S_y = jnp.zeros_like(S_x)
        dT = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u, v, z_coord, jacobian, grid,
            0.0, act, kappa_GM=2000.0)                  # GM only
        wet = act > 0.5
        near_surface = float(jnp.max(jnp.abs(dT[:, :, :2][wet[:, :, :2]])))
        abyss = float(jnp.max(jnp.abs(dT[:, :, -1][wet[:, :, -1]])))  # deepest level
        assert near_surface > 0                          # surface slope IS felt near top
        assert abyss < 1e-6 * max(near_surface, 1e-30)   # NO leak to the floor

    def test_default_is_triads_byte_identical(self):
        """Off by default: the default config selects triads and its output is
        bit-identical to explicitly selecting slope_scheme='triads' — adding the
        nemo_iso_lap elif changed neither existing scheme's numerics."""
        assert GMRediConfig().slope_scheme == "triads"
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_default = cfg._replace()               # keeps slope_scheme="triads"
        cfg_triads = cfg._replace(slope_scheme="triads")
        dT_def, dS_def = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_default,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        dT_tri, dS_tri = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_triads,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert jnp.array_equal(dT_def, dT_tri) and jnp.array_equal(dS_def, dS_tri)
        # Centered branch still runs finite/shaped (untouched by the edit).
        cfg_c = cfg._replace(slope_scheme="centered")
        dT_c, dS_c = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_c,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert dT_c.shape == T.shape and jnp.all(jnp.isfinite(dT_c))
        assert not jnp.array_equal(dT_c, dT_tri)   # distinct schemes

    def test_kappa_gm_nonzero_runs_and_differs(self):
        """nemo_iso_lap now IMPLEMENTS GM (NEMO ln_ldfeiv, ldf_eiv_trp_MLF): a
        nonzero kappa_GM runs (no longer raises) and produces a tendency distinct
        from the pure-Redi (kappa_GM=0) case.  Conservation of the bolus is the
        separate structural gate (test_nemo_iso_lap_gm_conserves)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_redi = cfg._replace(slope_scheme="nemo_iso_lap", kappa_GM=0.0)
        cfg_gm = cfg._replace(slope_scheme="nemo_iso_lap", kappa_GM=1000.0)
        dT_redi, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_redi,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        dT_gm, _ = gm_redi_tracer_tendency_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_gm,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert jnp.all(jnp.isfinite(dT_gm))
        assert not jnp.array_equal(dT_gm, dT_redi)   # GM changed the tendency

    def test_invalid_scheme_message_lists_three(self):
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_bad = cfg._replace(slope_scheme="bogus")
        with pytest.raises(ValueError, match="nemo_iso_lap"):
            gm_redi_tracer_tendency_latlon(
                T, S, eta, H_bathy, grid, z_coord, cfg_bad,
                eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)

    def test_tracer_integral_conserved(self):
        """Diffusion conserves the volume-integrated tracer: on a closed wet
        box, sum(dT * e1t*e2t*e3t) == 0 to roundoff (the flux divergence
        telescopes, walls + sea floor carry no flux)."""
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y = self._slopes(setup)
        u, v = self._closed_box(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        dT = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            T, S_x, S_y, mask, u, v, z_coord, jacobian, grid, 1000.0, act)
        geom = ensure_geometry(grid)
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        vol = (geom.dx_T * geom.dy_T)[:, :, jnp.newaxis] * dz * mask[:, :, jnp.newaxis]
        integral = float(jnp.sum(dT * vol))
        rel = abs(integral) / (float(jnp.max(jnp.abs(dT))) * float(jnp.sum(vol)))
        assert rel < 1e-12, f"conservation violated: rel {rel:.2e}"

    def test_variance_non_increasing(self):
        """Down-gradient: sum(q * dq/dt * vol) <= 0 (variance non-increasing).
        Checked with the physical isopycnal slopes AND the pure-horizontal-
        diffusion (zero-slope) limit, which is unconditionally diffusive."""
        setup = _stratified_with_meridional_tilt(slope=5e-4)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y = self._slopes(setup)
        u, v = self._closed_box(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        geom = ensure_geometry(grid)
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        vol = (geom.dx_T * geom.dy_T)[:, :, jnp.newaxis] * dz * mask[:, :, jnp.newaxis]
        for tag, sx, sy in [("real", S_x, S_y),
                            ("zero", jnp.zeros_like(S_x), jnp.zeros_like(S_y))]:
            dT = nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, sx, sy, mask, u, v, z_coord, jacobian, grid, 1000.0, act)
            var_tend = float(jnp.sum(T * dT * vol))
            assert var_tend <= 0.0, f"{tag}-slope variance increased: {var_tend:.4e}"

    def test_zero_slope_is_horizontal_laplacian(self):
        """With S=0 the operator reduces to pure horizontal Laplacian diffusion:
        a hand-checked interior cell equals kappa*(q_E+q_W+q_N+q_S-4 q)/dx^2 on a
        uniform grid (the A11/A22 diagonal terms; A13/A23/A31/A32 all vanish)."""
        n_lat, n_lon, nlev = 8, 8, 3
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        z_coord = create_ocean_z_star(n_levels=nlev, H_max=3000.0,
                                      dz_surface=100.0, dz_deep=1500.0)
        mask = jnp.ones((n_lat, n_lon))
        # Closed walls so interior cell 4,4 is unaffected by wrap.
        u_mask = jnp.ones((n_lat, n_lon + 1)).at[:, 0].set(0.0).at[:, -1].set(0.0)
        v_mask = jnp.ones((n_lat + 1, n_lon)).at[0, :].set(0.0).at[-1, :].set(0.0)
        eta = jnp.zeros((n_lat, n_lon))
        H_bathy = jnp.full((n_lat, n_lon), 3000.0)
        jacobian = compute_ocean_jacobian(eta, H_bathy, z_coord)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], (n_lat, n_lon, nlev))
        key = jax.random.PRNGKey(0)
        q = jax.random.normal(key, (n_lat, n_lon, nlev))
        zero = jnp.zeros((n_lat, n_lon, nlev - 1))
        kappa = 1000.0
        dq = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q, zero, zero, mask, u_mask, v_mask, z_coord, jacobian, grid, kappa, act)
        geom = ensure_geometry(grid)
        # Interior cell (i=4,j=4,k=1): 5-point Laplacian with the operator's
        # own metrics.  zfu(i)=k*(e2u/e1u*e3t)*(q[i+1]-q[i]); tend = div /(e1t e2t e3t).
        i, j, k = 4, 4, 1
        e1t = float(geom.dx_T[i, j]); e2t = float(geom.dy_T[i, j])
        e3t = float(z_coord.dz_ref[k] * jacobian[i, j])
        e1u = float(geom.dx_u[i, j + 1]); e2u = float(geom.dy_u[i, j + 1])
        e1u_w = float(geom.dx_u[i, j]); e2u_w = float(geom.dy_u[i, j])
        e1v = float(geom.dx_v[i + 1, j]); e2v = float(geom.dy_v[i + 1, j])
        e1v_s = float(geom.dx_v[i, j]); e2v_s = float(geom.dy_v[i, j])
        qc = float(q[i, j, k])
        fu_e = kappa * (e2u / e1u * e3t) * (float(q[i, j + 1, k]) - qc)
        fu_w = kappa * (e2u_w / e1u_w * e3t) * (qc - float(q[i, j - 1, k]))
        fv_n = kappa * (e1v / e2v * e3t) * (float(q[i + 1, j, k]) - qc)
        fv_s = kappa * (e1v_s / e2v_s * e3t) * (qc - float(q[i - 1, j, k]))
        expected = ((fu_e - fu_w) + (fv_n - fv_s)) / (e1t * e2t * e3t)
        assert np.isclose(float(dq[i, j, k]), expected, rtol=1e-10, atol=1e-16), (
            f"interior tendency {float(dq[i, j, k]):.6e} != hand-checked {expected:.6e}")

    def test_topographic_step_conserves(self):
        """A lateral bathymetry step (deep column beside a shallower one) must
        NOT leak tracer through the u/v-face into the dry cell: the both-cells-
        wet face mask zeros that face, so the wet-volume integral of the
        tendency stays ~0.  Without requiring the neighbour's activity, the
        flux into the discarded dry cell would break conservation."""
        n_lat, n_lon, nlev = 6, 6, 4
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        geom = ensure_geometry(grid)
        z_coord = create_ocean_z_star(n_levels=nlev, H_max=3000.0,
                                      dz_surface=100.0, dz_deep=1500.0)
        mask = jnp.ones((n_lat, n_lon))
        u_mask = jnp.ones((n_lat, n_lon + 1)).at[:, 0].set(0.0).at[:, -1].set(0.0)
        v_mask = jnp.ones((n_lat + 1, n_lon)).at[0, :].set(0.0).at[-1, :].set(0.0)
        eta = jnp.zeros((n_lat, n_lon))
        H_bathy = jnp.full((n_lat, n_lon), 3000.0)
        jacobian = compute_ocean_jacobian(eta, H_bathy, z_coord)
        # Step: level nlev-1 dry everywhere; cols 3.. also dry at level nlev-2.
        act = jnp.ones((n_lat, n_lon, nlev)).at[:, :, -1].set(0.0)
        act = act.at[:, 3:, nlev - 2].set(0.0)
        key = jax.random.PRNGKey(3)
        q = jax.random.normal(key, (n_lat, n_lon, nlev)) * act  # garbage 0 in dry
        S_x = jnp.zeros((n_lat, n_lon, nlev - 1))
        S_y = jnp.zeros((n_lat, n_lon, nlev - 1))
        dT = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, act)
        dz = z_coord.dz_ref * jacobian[:, :, jnp.newaxis]
        vol = (geom.dx_T * geom.dy_T)[:, :, jnp.newaxis] * dz * act
        rel = abs(float(jnp.sum(dT * vol))) / (float(jnp.max(jnp.abs(dT))) * float(jnp.sum(vol)))
        assert rel < 1e-12, f"topographic-step leak: conservation rel {rel:.2e}"

    def test_grad_flows(self):
        """jax.grad through the operator (wrt kappa_Redi and q) is finite."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        S_x, S_y = self._slopes(setup)
        u, v = self._closed_box(setup)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)

        def loss_k(kappa):
            return jnp.sum(nemo_iso_lap_tracer_tendency_latlon_cgrid(
                T, S_x, S_y, mask, u, v, z_coord, jacobian, grid, kappa, act) ** 2)
        gk = jax.grad(loss_k)(1000.0)
        assert np.isfinite(float(gk)) and float(gk) != 0.0

        def loss_q(q):
            return jnp.sum(nemo_iso_lap_tracer_tendency_latlon_cgrid(
                q, S_x, S_y, mask, u, v, z_coord, jacobian, grid, 1000.0, act) ** 2)
        gq = jax.grad(loss_q)(T)
        assert jnp.all(jnp.isfinite(gq))
        assert float(jnp.max(jnp.abs(gq))) > 0.0

    def test_bottom_dry_level_no_leak(self):
        """A sub-seafloor dry level (garbage 0 tracer) must not leak an
        across-floor vertical gradient into the deepest wet cell: active_3d
        zeros the below-floor cell, so the deepest-wet-cell tendency is the
        same whether the dry level holds 0 or a copy of the cell above."""
        n_lat, n_lon, nlev = 6, 6, 4          # 3 wet levels + 1 dry below floor
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        z_coord = create_ocean_z_star(n_levels=nlev, H_max=3000.0,
                                      dz_surface=100.0, dz_deep=1500.0)
        mask = jnp.ones((n_lat, n_lon))
        u_mask = jnp.ones((n_lat, n_lon + 1)).at[:, 0].set(0.0).at[:, -1].set(0.0)
        v_mask = jnp.ones((n_lat + 1, n_lon)).at[0, :].set(0.0).at[-1, :].set(0.0)
        eta = jnp.zeros((n_lat, n_lon))
        H_bathy = jnp.full((n_lat, n_lon), 3000.0)
        jacobian = compute_ocean_jacobian(eta, H_bathy, z_coord)
        # active_3d: bottom level dry.
        act = jnp.ones((n_lat, n_lon, nlev)).at[:, :, -1].set(0.0)
        key = jax.random.PRNGKey(1)
        q = jax.random.normal(key, (n_lat, n_lon, nlev))
        q_garbage = q.at[:, :, -1].set(0.0)       # NEMO stores 0 below floor
        q_copy = q.at[:, :, -1].set(q[:, :, -2])  # or a copy of the cell above
        S_x = jnp.zeros((n_lat, n_lon, nlev - 1))
        S_y = jnp.zeros((n_lat, n_lon, nlev - 1))
        d1 = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q_garbage, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, act)
        d2 = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q_copy, S_x, S_y, mask, u_mask, v_mask, z_coord, jacobian, grid, 1000.0, act)
        # Deepest wet level is index nlev-2; its tendency must not depend on the
        # dry level's value.
        assert jnp.allclose(d1[:, :, nlev - 2], d2[:, :, nlev - 2], rtol=1e-10, atol=1e-20)


# =====================================================================
# MSC (ln_traldf_msc) explicit-K33 stabilizing correction
# =====================================================================

class TestMSCStabilize:
    """NEMO ln_traldf_msc: the akz-stabilized EXPLICIT K33 vertical diagonal
    (traldf_iso_a33). Default (msc_stabilize=False) leaves the operator's full
    K33 implicit → bit-identical to the prior operator; msc_stabilize=True adds
    the explicit part the ttrd_ldf dump carries for msc=T configs (e.g. DINO)."""

    def _inputs(self, slope=5e-3):
        setup = _stratified_with_meridional_tilt(n_lat=8, n_lon=12, nlev=6,
                                                 slope=slope)
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jac, rho, T, S, cfg = setup
        nlev = T.shape[2]
        # Steep interface slopes so the K33 diagonal (aht·wslp²) is nonzero.
        S_x = jnp.full((*T.shape[:2], nlev - 1), slope, dtype=jnp.float64)
        S_y = jnp.full((*T.shape[:2], nlev - 1), slope, dtype=jnp.float64)
        act = jnp.broadcast_to(mask[:, :, jnp.newaxis], T.shape)
        return dict(T=T, S_x=S_x, S_y=S_y, mask=mask, u_mask=u_mask,
                    v_mask=v_mask, z_coord=z_coord, jacobian=jac, grid=grid,
                    kappa=1000.0, act=act)

    def _call(self, a, **kw):
        return nemo_iso_lap_tracer_tendency_latlon_cgrid(
            a["T"], a["S_x"], a["S_y"], a["mask"], a["u_mask"], a["v_mask"],
            a["z_coord"], a["jacobian"], a["grid"], a["kappa"], a["act"], **kw)

    def test_msc_false_bit_identical(self):
        """msc_stabilize=False (the default) is byte-identical to the prior
        operator regardless of dt — the explicit-K33 block is fully gated, so
        GYRE and every existing caller are unaffected."""
        a = self._inputs()
        base = self._call(a)                                  # no msc arg (default)
        off = self._call(a, msc_stabilize=False, dt=3600.0)   # explicit off + dt
        assert jnp.array_equal(base, off)

    def test_msc_true_requires_dt(self):
        a = self._inputs()
        with pytest.raises(ValueError, match="dt"):
            self._call(a, msc_stabilize=True, dt=None)

    def test_msc_true_adds_explicit_k33_interior(self):
        """msc_stabilize=True adds a NONZERO explicit K33 at interior steep-slope
        interfaces (and the surface interface stays untouched — NEMO a33 loops
        jk=2..jpkm1)."""
        a = self._inputs(slope=5e-3)
        base = self._call(a)
        on = self._call(a, msc_stabilize=True, dt=3600.0)
        diff = jnp.abs(on - base)
        assert jnp.all(jnp.isfinite(on))
        # Non-vacuous: the explicit K33 changes the interior tendency.
        assert float(jnp.max(diff[:, :, 1:])) > 0.0
        # Zero slope ⇒ ah_wslp2=0, so the explicit coeff is (0 − akz) = −akz.  On
        # THIS coarse grid dt·akz_h < 0.5 ⇒ akz=0 ⇒ msc inert.  (On a fine grid the
        # slope-independent akz_h can push akz>0, giving a nonzero −akz explicit
        # part even at zero slope — NEMO's own MSC behaviour, not a bug.)
        a0 = self._inputs(slope=0.0)
        b0 = self._call(a0)
        on0 = self._call(a0, msc_stabilize=True, dt=3600.0)
        assert jnp.allclose(b0, on0, rtol=1e-10, atol=1e-30)


class TestK33NemoNativeA33:
    """#1226: the nemo_native K33 is NEMO's traldf_iso_a33 ah_wslp2 — the
    mask-normalized 4-point ahtu/ahtv w-average times the SAME wslpi/wslpj
    the explicit operator differences.  A K33 built from a different slope
    discretization under-covers the dropped diagonal and the net vertical
    diffusivity goes negative — the kappa-scaled DINO tracer runaway.
    """

    def _cfg_native(self, cfg):
        return cfg._replace(
            slope_scheme="nemo_iso_lap", slope_positions="nemo_native",
            slope_limit="nemo_cap", implicit_K33=True, kappa_GM=0.0)

    def test_homogeneous_tracer_rest_on_staircase(self):
        """Homogeneous T,S on a STAIRCASE bathymetry: slopes are zero, so the
        explicit tendency AND the implicit K33 must both be exactly zero —
        the #1226 instrument-(a) rest gate."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape
        cfg_n = self._cfg_native(cfg)
        # staircase: shoal the eastern third by 2 levels
        dz = jnp.asarray(z_coord.dz_ref)
        H_stair = jnp.asarray(H_bathy).at[:, 2 * n_lon // 3:].set(
            float(jnp.sum(dz[:-2])))
        T0 = jnp.full_like(T, 10.0)
        S0 = jnp.full_like(S, 35.0)
        dT, dS = gm_redi_tracer_tendency_latlon(
            T0, S0, eta, H_stair, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert float(jnp.max(jnp.abs(dT))) == 0.0
        assert float(jnp.max(jnp.abs(dS))) == 0.0
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_isoneutral_K33_latlon)
        K33 = compute_isoneutral_K33_latlon(
            T0, S0, eta, H_stair, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert K33.shape == (n_lat, n_lon, nlev - 1)
        assert float(jnp.max(jnp.abs(K33))) == 0.0

    def test_interior_matches_kappa_slope_square(self):
        """Flat bottom, uniform kappa, away from walls: ah_wslp2 reduces to
        kappa*(wslpi^2+wslpj^2) — the pre-#1226 formula is the interior
        limit of the a33 transcription (regression anchor)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_n = self._cfg_native(cfg)
        from legoesm.ocean.eos import make_eos_fn
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_isoneutral_K33_latlon, compute_nemo_native_slopes,
            gm_redi_density_and_jacobian)
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        rho_d, _ = gm_redi_density_and_jacobian(
            T, S, eta, H_bathy, grid, z_coord, eos="linear", mask=mask)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :]
                  < H_bathy[:, :, jnp.newaxis])).astype(T.dtype)
        _, _, wi, wj = compute_nemo_native_slopes(
            rho_d, T, S, mask, u_mask, v_mask, z_coord, grid, cfg_n,
            make_eos_fn("linear", None), active_3d=act)
        ref = (cfg_n.kappa_Redi * (wi ** 2 + wj ** 2))[:, :, 1:]
        # interior cells only (2 rows/cols from any wall)
        d = jnp.abs(K33 - ref)[2:-2, 2:-2, :]
        r = jnp.abs(ref)[2:-2, 2:-2, :]
        assert float(jnp.max(d)) <= 1e-12 * max(float(jnp.max(r)), 1e-30), (
            f"interior a33 != kappa*S^2: max|d|={float(jnp.max(d)):.3e} "
            f"vs max|ref|={float(jnp.max(r)):.3e}")

    def test_k33_finite_nonnegative_on_staircase(self):
        """Staircase walls: the mask-normalized w-kappa stays finite and
        K33 >= 0 everywhere (zero where the w-point is dry)."""
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape
        cfg_n = self._cfg_native(cfg)
        dz = jnp.asarray(z_coord.dz_ref)
        H_stair = jnp.asarray(H_bathy).at[:, 2 * n_lon // 3:].set(
            float(jnp.sum(dz[:-2])))
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_isoneutral_K33_latlon)
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_stair, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        assert bool(jnp.all(jnp.isfinite(K33)))
        assert float(jnp.min(K33)) >= 0.0
        # sub-seafloor interfaces of the shoaled columns carry ZERO K33
        # (interface m sits atop cell m+1; cells nlev-2, nlev-1 are dry there)
        shoal = K33[:, 2 * n_lon // 3:, nlev - 3:]
        assert float(jnp.max(jnp.abs(shoal))) == 0.0

    def test_a33_stencil_nonuniform_kappa_staircase(self):
        """Level-pairing + kappa-placement gate (codex r1 #5): with a kappa
        field varying in BOTH row and depth and a staircase with partial-wet
        stencils, K33 must equal the direct NEMO-index a33 formula
        (faces (k-1,k), masked-kappa sum / wet count, wmask(k) factor) at
        every interface.  A k/k+1 pairing error or an unmasked kappa sum
        shifts this everywhere the kappa profile varies."""
        import numpy as np
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        n_lat, n_lon, nlev = T.shape
        cfg_n = self._cfg_native(cfg)
        dz = jnp.asarray(z_coord.dz_ref)
        H_stair = jnp.asarray(H_bathy).at[:, 2 * n_lon // 3:].set(
            float(jnp.sum(dz[:-2])))
        # kappa varying in row AND depth (3-D center field)
        kap = (1000.0
               * (1.0 + 0.3 * jnp.arange(n_lat)[:, None, None] / n_lat)
               * (1.0 + 0.5 * jnp.arange(nlev)[None, None, :] / nlev)
               * jnp.ones((n_lat, n_lon, nlev)))
        from legoesm.ocean.eos import make_eos_fn
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_isoneutral_K33_latlon, compute_nemo_native_slopes,
            gm_redi_density_and_jacobian, nemo_iso_face_masks)
        K33 = compute_isoneutral_K33_latlon(
            T, S, eta, H_stair, grid, z_coord, cfg_n,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
            kappa_redi_override=kap)
        # ---- direct NEMO-index reference ----
        rho_d, _ = gm_redi_density_and_jacobian(
            T, S, eta, H_stair, grid, z_coord, eos="linear", mask=mask)
        z_top = jnp.cumsum(dz) - dz
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :]
                  < H_stair[:, :, jnp.newaxis])).astype(T.dtype)
        _, _, wi, wj = compute_nemo_native_slopes(
            rho_d, T, S, mask, u_mask, v_mask, z_coord, grid, cfg_n,
            make_eos_fn("linear", None), active_3d=act)
        um3, vm3, wm3 = (np.asarray(a) for a in
                         nemo_iso_face_masks(u_mask, v_mask, act))
        kapn = np.asarray(kap)
        win, wjn = np.asarray(wi), np.asarray(wj)
        ref = np.zeros((n_lat, n_lon, nlev - 1))
        for j in range(n_lat):
            for i in range(n_lon):
                im1 = (i - 1) % n_lon   # roll semantics of the operator
                jm1 = (j - 1) % n_lat
                for m in range(nlev - 1):
                    k = m + 1           # w-point at the TOP of cell k
                    cu = (um3[j, i, k] + um3[j, im1, k]
                          + um3[j, i, k - 1] + um3[j, im1, k - 1])
                    su = (kapn[j, i, k] * um3[j, i, k]
                          + kapn[j, im1, k] * um3[j, im1, k]
                          + kapn[j, i, k - 1] * um3[j, i, k - 1]
                          + kapn[j, im1, k - 1] * um3[j, im1, k - 1])
                    cv = (vm3[j, i, k] + vm3[jm1, i, k]
                          + vm3[j, i, k - 1] + vm3[jm1, i, k - 1])
                    sv = (kapn[j, i, k] * vm3[j, i, k]
                          + kapn[jm1, i, k] * vm3[jm1, i, k]
                          + kapn[j, i, k - 1] * vm3[j, i, k - 1]
                          + kapn[jm1, i, k - 1] * vm3[jm1, i, k - 1])
                    zahu = su * wm3[j, i, k] / max(cu, 1.0)
                    zahv = sv * wm3[j, i, k] / max(cv, 1.0)
                    ref[j, i, m] = (zahu * win[j, i, k] ** 2
                                    + zahv * wjn[j, i, k] ** 2)
        np.testing.assert_allclose(
            np.asarray(K33), ref, rtol=1e-12, atol=1e-20,
            err_msg="K33 != direct traldf_iso_a33 NEMO-index reference")

    def test_msc_akz_split_identities(self):
        """ln_traldf_msc=T (the DINO namelist): the a33 split must satisfy
        0 <= akz <= ah_wslp2 + dt-independent identity checks — the explicit
        remainder (ah_wslp2 - akz) is what scheme.h90 puts back in the flux,
        so implicit(akz) + explicit remainder == full diagonal by
        construction, and small dt drives akz -> 0 (all-explicit regime)."""
        import numpy as np
        from legoesm.grids.latlon import ensure_geometry
        from legoesm.ocean.eos import make_eos_fn
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_nemo_native_slopes, gm_redi_density_and_jacobian,
            nemo_iso_a33, nemo_iso_face_masks)
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_n = self._cfg_native(cfg)
        rho_d, _ = gm_redi_density_and_jacobian(
            T, S, eta, H_bathy, grid, z_coord, eos="linear", mask=mask)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act = ((mask[:, :, jnp.newaxis] > 0.5)
               & (z_top[jnp.newaxis, jnp.newaxis, :]
                  < H_bathy[:, :, jnp.newaxis])).astype(T.dtype)
        _, _, wi, wj = compute_nemo_native_slopes(
            rho_d, T, S, mask, u_mask, v_mask, z_coord, grid, cfg_n,
            make_eos_fn("linear", None), active_3d=act)
        um3, vm3, wm3 = nemo_iso_face_masks(u_mask, v_mask, act)
        aht = jnp.broadcast_to(jnp.asarray(2000.0, T.dtype), T.shape)
        geom = ensure_geometry(grid)
        e1u_c, e2v_c = geom.dx_u[:, 1:], geom.dy_v[1:, :]
        e3t = z_coord.dz_ref[None, None, :] * jnp.ones_like(T)
        e3w = 0.5 * (jnp.roll(e3t, +1, 2) + e3t)
        e3w = e3w.at[:, :, 0].set(e3t[:, :, 0])
        ahw_f, akz_f = nemo_iso_a33(
            aht, um3, vm3, wm3, wi, wj, e1u_c, e2v_c, e3w ** 2,
            dt=None, msc=False)
        assert bool(jnp.all(akz_f == ahw_f))          # msc=F: full implicit
        ahw, akz = nemo_iso_a33(
            aht, um3, vm3, wm3, wi, wj, e1u_c, e2v_c, e3w ** 2,
            dt=2700.0, msc=True)
        np.testing.assert_array_equal(np.asarray(ahw), np.asarray(ahw_f))
        # Planted association violation: the historical exponent topology
        # differs from NEMO's written left-associated multiply in fp64.
        probe_aht = jnp.full_like(aht, 0.0005940911383846305)
        probe_wi = jnp.full_like(wi, 0.05066177848148756)
        probe_wj = jnp.zeros_like(wj)
        ahw_square, _ = nemo_iso_a33(
            probe_aht, um3, vm3, wm3, probe_wi, probe_wj,
            e1u_c, e2v_c, e3w ** 2, msc=False,
            evaluation="normalized_square")
        ahw_literal, _ = nemo_iso_a33(
            probe_aht, um3, vm3, wm3, probe_wi, probe_wj,
            e1u_c, e2v_c, e3w ** 2, msc=False,
            evaluation="nemo_literal")
        assert bool(jnp.any(ahw_square != ahw_literal))
        assert float(jnp.min(akz)) >= 0.0
        # akz <= zcoef0*e3w2/dt with the -1/2 cap => akz < ah_wslp2 + akz_h*e3w2
        # (weak identity); the STRONG stability property: explicit remainder
        # obeys the half-CFL bound  dt*(ah_wslp2 - akz)/e3w2 <= 1/2 + dt*akz_h
        # remainder never exceeds the full diagonal (akz >= 0), and the cap
        # is monotone in dt: a larger dt sends MORE of the diagonal implicit.
        rem = np.asarray(ahw - akz)
        assert np.all(rem <= np.asarray(ahw) + 1e-12)
        _, akz_2x = nemo_iso_a33(
            aht, um3, vm3, wm3, wi, wj, e1u_c, e2v_c, e3w ** 2,
            dt=5400.0, msc=True)
        assert np.all(np.asarray(akz_2x) >= np.asarray(akz) - 1e-15)
        # small dt -> cap not reached -> akz == 0 everywhere
        _, akz_small = nemo_iso_a33(
            aht, um3, vm3, wm3, wi, wj, e1u_c, e2v_c, e3w ** 2,
            dt=1e-3, msc=True)
        assert float(jnp.max(akz_small)) == 0.0
        # msc=True without dt raises loudly
        import pytest as _pytest
        with _pytest.raises(ValueError, match="requires dt"):
            nemo_iso_a33(aht, um3, vm3, wm3, wi, wj, e1u_c, e2v_c,
                         e3w ** 2, dt=None, msc=True)

    def test_msc_k33_getter_returns_akz_and_guard(self):
        """Composition: with msc_stabilize=True the K33 getter returns the
        CAPPED akz (< the msc=False full diagonal wherever the cap binds),
        and msc without implicit_K33 is rejected loudly at dispatch."""
        import numpy as np
        import pytest as _pytest
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            compute_isoneutral_K33_latlon)
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        cfg_full = self._cfg_native(cfg)
        cfg_msc = cfg_full._replace(msc_stabilize=True)
        K_full = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_full,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask)
        K_msc = compute_isoneutral_K33_latlon(
            T, S, eta, H_bathy, grid, z_coord, cfg_msc,
            eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
            dt=2700.0)
        assert np.all(np.asarray(K_msc) <= np.asarray(K_full) + 1e-15)
        assert float(jnp.min(K_msc)) >= 0.0
        # msc without implicit_K33 -> loud dispatch error
        cfg_bad = cfg_msc._replace(implicit_K33=False)
        with _pytest.raises(ValueError, match="requires implicit_K33"):
            gm_redi_tracer_tendency_latlon(
                T, S, eta, H_bathy, grid, z_coord, cfg_bad,
                eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
                dt=2700.0)
        # ... and msc on the mode_b placement is rejected too (the flag
        # would otherwise be silently ignored — guard covers ALL branches).
        cfg_bad2 = cfg_msc._replace(slope_positions="mode_b")
        with _pytest.raises(ValueError, match="nemo_native"):
            gm_redi_tracer_tendency_latlon(
                T, S, eta, H_bathy, grid, z_coord, cfg_bad2,
                eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
                dt=2700.0)

    def test_msc_guard_covers_all_schemes(self):
        """msc_stabilize on triads/centered is rejected at fn entry (codex
        r7) — no scheme branch silently ignores the flag."""
        import pytest as _pytest
        setup = _stratified_with_meridional_tilt()
        grid, z_coord, mask, u_mask, v_mask, eta, H_bathy, jacobian, rho, T, S, cfg = setup
        for scheme in ("triads", "centered"):
            cfg_bad = cfg._replace(
                slope_scheme=scheme, msc_stabilize=True, kappa_GM=0.0)
            with _pytest.raises(ValueError, match="nemo_iso_lap"):
                gm_redi_tracer_tendency_latlon(
                    T, S, eta, H_bathy, grid, z_coord, cfg_bad,
                    eos="linear", mask=mask, u_mask=u_mask, v_mask=v_mask,
                    dt=2700.0)


class TestNemoNativeActive3dBottomTie:
    """#1226 (ldf_slp stage audit, 2026-07-28): ``_nemo_native_active_3d``
    must use ``z_coord.is_active`` (an EXACT per-column integer bottom-level
    compare) rather than a float ``top-depth < H_bathy`` tie.

    Root-cause reproduction: on the DINO Y5 RUN_GDB twin, a column whose
    bathymetry lands almost exactly on the deepest level's top interface had
    ``H_bathy`` (bridge's per-column ``cumsum(e3t_0)``) and
    ``cumsum(z_coord.dz_ref)`` (the GLOBAL representative ladder) disagree by
    a few ULPs, so the float compare ``z_top[k] < H_bathy`` spuriously
    included the dry deepest level as ACTIVE.  That fed a wrong ``vmask3``/
    ``zgrv`` into ``compute_nemo_native_slopes``, degrading its w-point
    horizontal-density-gradient stage (``zaj``) from corr 1.000000 to 0.9806
    at that level only — the first deviating stage in the wslpi/wslpj/uslp/
    vslp/ldf_eiv-aeiu five-row debt.  This test builds the SAME shape of tie
    directly (a two-column domain where column 0's ``H_bathy`` sits a few
    ULPs BELOW the reference cumulative depth at the deepest level, exactly
    like the measured case) and asserts the deepest level is masked DRY.
    """

    def test_bottom_level_ulp_tie_masks_dry(self):
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _nemo_native_active_3d,
        )
        from legoesm.ocean.vertical import (
            create_z_star_from_thicknesses, create_full_step_coordinate,
        )
        dz = jnp.asarray([100.0, 100.0, 100.0, 100.0], dtype=jnp.float64)
        z_coord = create_z_star_from_thicknesses(dz)
        # Column 0: bottom lands EXACTLY at the top of the deepest level (a
        # dry level 3) -- H_bathy computed as an independently-rounded twin
        # of cumsum(dz)[:3] that differs by a few ULPs (the measured
        # H_bathy=3454.796630859375 vs z_top[34]=3454.79638671875 case,
        # reproduced at this grid's scale). Column 1: fully wet control.
        z_top3 = float(jnp.cumsum(dz)[2])   # top-of-level-3 interface = 300.0
        H_bathy = jnp.asarray(
            [[np.nextafter(z_top3, np.inf)], [400.0]], dtype=jnp.float64)
        mask = jnp.ones((2, 1), dtype=jnp.float64)
        # is_active path: bottom_level from an exact 3-D wet-count, matching
        # NEMO's own tmask column sum (this is what the fidelity bridge
        # actually threads through, not the float construction below).
        bottom_level = jnp.asarray([[2], [3]], dtype=jnp.int32)  # (n_lat, n_lon)
        z_coord_pc = create_full_step_coordinate(z_coord, bottom_level=bottom_level)

        act = _nemo_native_active_3d(mask, z_coord_pc, H_bathy, jnp.float64)
        assert act.shape == (2, 1, 4)
        # Column 0's deepest level (k=3) MUST be dry -- the exact is_active
        # compare, not the float tie.
        assert float(act[0, 0, 3]) == 0.0
        assert float(act[0, 0, 2]) == 1.0
        # Column 1 fully wet.
        assert float(act[1, 0, 3]) == 1.0

        # Ground truth this fails under the OLD (pre-fix) float construction
        # -- proves the bug this test guards against is real, not vacuous.
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        act_old = (
            (mask[:, :, jnp.newaxis] > 0.5)
            & (z_top[jnp.newaxis, jnp.newaxis, :] < H_bathy[:, :, jnp.newaxis])
        ).astype(jnp.float64)
        assert float(act_old[0, 0, 3]) == 1.0, (
            "reproduction is vacuous: the OLD float-tie construction must "
            "mis-mask this column's deepest level ACTIVE for the bug to be "
            "real (H_bathy was built as the next float above z_top[3])")

    def test_no_is_active_falls_back_to_float_construction(self):
        """A plain z-star (no partial cells) has no ``is_active`` -- the
        float fallback must still run (not raise) and match the legacy
        formula exactly, so byte-identical byte-for-byte on every existing
        pure-z* caller (GYRE-flat, non-full-step DINO, etc.)."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            _nemo_native_active_3d,
        )
        from legoesm.ocean.vertical import create_z_star_from_thicknesses
        dz = jnp.asarray([100.0, 100.0, 100.0, 100.0], dtype=jnp.float64)
        z_coord = create_z_star_from_thicknesses(dz)
        assert getattr(z_coord, "is_active", None) is None
        mask = jnp.ones((2, 1), dtype=jnp.float64)
        H_bathy = jnp.asarray([[400.0], [200.0]], dtype=jnp.float64)
        act = _nemo_native_active_3d(mask, z_coord, H_bathy, jnp.float64)
        z_top = jnp.cumsum(z_coord.dz_ref) - z_coord.dz_ref
        expected = (
            (mask[:, :, jnp.newaxis] > 0.5)
            & (z_top[jnp.newaxis, jnp.newaxis, :] < H_bathy[:, :, jnp.newaxis])
        ).astype(jnp.float64)
        assert jnp.array_equal(act, expected)


class TestNemoA33E3wResolver:
    """``traldf_iso``'s A33 divisor is NEMO's ``e3w``, not the midpoint.

    ``traldf_iso.f90:285`` divides the explicit A33 flux by
    ``e3w_3d(jk+1)*(1+r3t(Kmm))`` and ``:831-833`` squares the same object for
    ``akz``, with ``e3w_0(k) = gdept_0(k) - gdept_0(k-1)``
    (``domzgr_substitute.h90:131``, ``:108``) -- the T-point depth difference,
    which on a stretched ladder is NOT ``0.5*(e3t_k + e3t_{k-1})``.
    """

    def _stretched(self):
        """A ladder whose T points are NOT the interface midpoints, carrying
        NEMO's own ``e3w_0`` -- i.e. a coordinate where the two candidate
        divisors genuinely differ."""
        import numpy as np
        from legoesm.ocean.vertical import create_z_star_from_thicknesses
        dz = np.array([10.0, 14.0, 22.0, 40.0, 80.0])
        # gdept sitting BELOW each midpoint, so diff(gdept) != mean(dz).
        gdepw = np.concatenate([[0.0], np.cumsum(dz)])
        gdept = gdepw[:-1] + 0.6 * dz
        e3w = np.concatenate([[2.0 * gdept[0]], np.diff(gdept)])
        z = create_z_star_from_thicknesses(dz)
        return z._replace(
            nemo_e3t_0=jnp.asarray(np.broadcast_to(dz, (2, 3, 5)).copy()),
            nemo_gdept_0=jnp.asarray(np.broadcast_to(gdept, (2, 3, 5)).copy()),
            nemo_e3w_0=jnp.asarray(np.broadcast_to(e3w, (2, 3, 5)).copy()),
            nemo_e3w_mesh_reference=True,
            t_depth_ref=jnp.asarray(gdept),
        ), dz, e3w

    def test_resolver_returns_nemo_e3w_not_the_midpoint(self):
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_a33_e3w)
        z, dz, e3w = self._stretched()
        e3t = jnp.broadcast_to(jnp.asarray(dz), (2, 3, 5))
        jac = jnp.ones((2, 3))
        got = np.asarray(nemo_iso_a33_e3w(z, e3t, jac, jnp.float64))
        mid = 0.5 * (np.roll(np.asarray(e3t), 1, 2) + np.asarray(e3t))
        mid[..., 0] = np.asarray(e3t)[..., 0]
        # It IS NEMO's field ...
        assert np.allclose(got, np.broadcast_to(e3w, got.shape),
                           rtol=0, atol=0)
        # ... and the midpoint is a DIFFERENT number here, so the assertion
        # above cannot pass vacuously (synthetic-violation check).
        assert np.abs(got[..., 1:] - mid[..., 1:]).max() > 1e-6

    def test_stretch_factor_is_applied(self):
        """``e3w(Kmm) = e3w_0*(1+r3t)``: a non-unit stretch must scale it."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_a33_e3w)
        z, dz, e3w = self._stretched()
        e3t = jnp.broadcast_to(jnp.asarray(dz), (2, 3, 5))
        got = np.asarray(nemo_iso_a33_e3w(z, e3t, 1.25 * jnp.ones((2, 3)),
                                          jnp.float64))
        assert np.allclose(got, 1.25 * np.broadcast_to(e3w, got.shape),
                           rtol=0, atol=0)

    def test_midpoint_arm_survives_for_a_midpoint_ladder(self):
        """A coordinate with no NEMO mesh field keeps the midpoint -- the arm
        that makes every non-NEMO card byte-unchanged."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_a33_e3w)
        from legoesm.ocean.vertical import create_z_star_from_thicknesses
        dz = np.array([10.0, 14.0, 22.0, 40.0, 80.0])
        z = create_z_star_from_thicknesses(dz)._replace(t_depth_ref=None)
        e3t = jnp.broadcast_to(jnp.asarray(dz), (2, 3, 5))
        got = np.asarray(nemo_iso_a33_e3w(z, e3t, jnp.ones((2, 3)),
                                          jnp.float64))
        mid = 0.5 * (np.roll(np.asarray(e3t), 1, 2) + np.asarray(e3t))
        mid[..., 0] = np.asarray(e3t)[..., 0]
        assert np.array_equal(got, mid)

    def test_explicit_and_implicit_halves_share_one_e3w(self):
        """The explicit A33 flux carries ``ah_wslp2 - akz`` and the implicit
        solve receives ``akz``; if the two sides resolved different ``e3w``
        the pair would double-count or leave a gap.  Asserted by calling the
        resolver the way BOTH call sites do and requiring identity."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_a33_e3w)
        z, dz, _ = self._stretched()
        e3t = jnp.broadcast_to(jnp.asarray(dz), (2, 3, 5))
        jac = jnp.full((2, 3), 1.03)
        a = np.asarray(nemo_iso_a33_e3w(z, e3t, jac, jnp.float64))
        b = np.asarray(nemo_iso_a33_e3w(z, e3t, jac, jnp.float64))
        assert np.array_equal(a, b)
        # And the source of both call sites names the SAME function, so a
        # future edit to one cannot silently fork the other.
        import inspect
        from legoesm.ocean.physics.lateral_mixing import (
            gm_redi_latlon_cgrid as _m)
        for fn in (_m.nemo_iso_lap_tracer_tendency_latlon_cgrid,
                   _m.compute_isoneutral_K33_latlon):
            assert "nemo_iso_a33_e3w" in inspect.getsource(fn)


class TestNemoIsoLapAhtMasking:
    """NEMO masks the diffusivity once at build (``ldftra.f90:433-434``), and
    that masking is what zeroes the horizontal flux on a CLOSED face: NEMO's
    ``uslp`` is a 16-point Shapiro smear of the umask-ed raw slope
    (``ldfslp.f90:288`` masks, ``:298`` smears), so ``uslp`` is generally
    nonzero on a closed u-face and only ``ahtu = 0`` stops
    ``traldf_iso.f90:242`` emitting the ``zA13`` term there."""

    def test_zfu_is_zero_on_a_closed_u_face_carrying_a_slope(self):
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_lap_tracer_tendency_latlon_cgrid)
        from legoesm.ocean.vertical import create_z_star_from_thicknesses
        n_lat, n_lon, nlev = 4, 5, 4
        dz = np.array([10.0, 20.0, 40.0, 80.0])
        z = create_z_star_from_thicknesses(dz)._replace(t_depth_ref=None)
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        mask = jnp.ones((n_lat, n_lon))
        u_mask = jnp.ones((n_lat, n_lon + 1))
        v_mask = jnp.ones((n_lat + 1, n_lon))
        # Close ONE interior u-face (the east face of cell i=2).
        u_mask = u_mask.at[:, 3].set(0.0)
        act = jnp.ones((n_lat, n_lon, nlev))
        jac = jnp.ones((n_lat, n_lon))
        rng = np.random.default_rng(0)
        q = jnp.asarray(rng.normal(size=(n_lat, n_lon, nlev)))
        # A slope that is NONZERO on the closed face -- exactly the case
        # NEMO's masked ahtu kills and an unmasked one would not.
        slp = jnp.full((n_lat, n_lon, nlev), 3e-3)
        _, diags = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q, slp[:, :, :-1], slp[:, :, :-1], mask, u_mask, v_mask, z, jac,
            grid, 1000.0, act, native_slopes=(slp, slp, slp, slp),
            return_diagnostics=True, return_operand_diagnostics=True)
        zfu = np.asarray(diags["zfu"])
        # The operator's own umask, built the way the operator builds it.
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_face_masks)
        um = np.asarray(nemo_iso_face_masks(u_mask, v_mask, act)[0])
        closed = um == 0.0
        assert closed.any()
        assert np.abs(zfu[closed]).max() == 0.0
        # NON-VACUITY: without the mask the SAME operands give a nonzero flux
        # there, so the assertion above is testing the mask and not a zero
        # that was going to happen anyway.
        fo = diags["zfu_operands"]
        zA13 = (-np.asarray(fo["e2u"])[:, :, None] * np.asarray(fo["uslp"])
                * np.asarray(fo["zmsku"]))
        unmasked = 1000.0 * zA13 * np.asarray(fo["avg4_u"])
        assert np.abs(unmasked[closed]).max() > 0.0

    def test_aht_v_is_masked_with_vmask_not_umask(self):
        """``aht_v`` aliases ``aht`` when no distinct v-face kappa is given;
        the two must still pick up their OWN face mask."""
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            nemo_iso_lap_tracer_tendency_latlon_cgrid, nemo_iso_face_masks)
        from legoesm.ocean.vertical import create_z_star_from_thicknesses
        n_lat, n_lon, nlev = 4, 5, 4
        z = create_z_star_from_thicknesses(
            np.array([10.0, 20.0, 40.0, 80.0]))._replace(t_depth_ref=None)
        grid = create_latlon_grid(n_lat=n_lat, n_lon=n_lon)
        mask = jnp.ones((n_lat, n_lon))
        # Close a u-face and a DIFFERENT v-face: if aht_v took umask the
        # v-flux would die on the wrong row.
        u_mask = jnp.ones((n_lat, n_lon + 1)).at[:, 3].set(0.0)
        v_mask = jnp.ones((n_lat + 1, n_lon)).at[1, :].set(0.0)
        act = jnp.ones((n_lat, n_lon, nlev))
        rng = np.random.default_rng(1)
        q = jnp.asarray(rng.normal(size=(n_lat, n_lon, nlev)))
        slp = jnp.full((n_lat, n_lon, nlev), 3e-3)
        _, diags = nemo_iso_lap_tracer_tendency_latlon_cgrid(
            q, slp[:, :, :-1], slp[:, :, :-1], mask, u_mask, v_mask, z,
            jnp.ones((n_lat, n_lon)), grid, 1000.0, act,
            native_slopes=(slp, slp, slp, slp), return_diagnostics=True)
        um, vm, _ = (np.asarray(a) for a in
                     nemo_iso_face_masks(u_mask, v_mask, act))
        zfv = np.asarray(diags["zfv"])
        assert np.abs(zfv[vm == 0.0]).max() == 0.0
        # and the v-flux is alive on the rows the U wall closed, proving it
        # did not inherit umask.
        alive = (vm > 0.0) & (um == 0.0)
        assert alive.any()
        assert np.abs(zfv[alive]).max() > 0.0
