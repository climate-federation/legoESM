"""Parity, conservation, AD/FD, and fast-path tests for Ocean Cubed-Sphere and MPAS optimizations."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.fv3_duo_stepper import (
    DuoSWBoundary,
    build_dry_refill_plan,
    full_acoustic_step_sixface,
    refill_dry_surface,
)
from legoesm.core.operators_voronoi import (
    apply_edge_weights,
    centred_coriolis,
    centred_coriolis_delta,
    centred_coriolis_linear,
    coriolis_pair_weights,
    coriolis_pair_weights_2d,
    divergence_cell,
    gradient_edge,
)
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.fv3_duo_halos import exchange_agrid_scalar_halos, ext_scalar_sixface
from legoesm.grids.mpas_fill import (
    apply_land_fill_mpas,
    fill_land_cells_mpas,
    land_fill_band_size,
    prepare_land_fill_mpas,
)
from legoesm.ocean.dynamics._flux_limiters import resolve_tvd_limiter
from legoesm.ocean.dynamics.advection_mpas import tvd_tracer_to_edges
from legoesm.ocean.dynamics.barotropic import fill_land_cells
from legoesm.ocean.dynamics.barotropic_duo import (
    _depth_mean_with_ref,
    _divergence_damping_ke_loss_pre,
    divergence_damping_ke_loss,
)
from legoesm.ocean.dynamics.barotropic_implicit_mpas import barotropic_implicit_mpas
from legoesm.ocean.dynamics.barotropic_mpas import barotropic_substeps_mpas
from legoesm.ocean.dynamics.ocean_model import OceanModel
from legoesm.ocean.dynamics.ocean_model_mpas import (
    MPASOceanModel,
    _centred_coriolis_mpas_3d,
)
from legoesm.ocean.init import rest_state_ocean
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.state import OceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness,
    create_ocean_z_star,
    create_partial_cell_coordinate,
)
from scripts.matrix.conservation_probes import _run_policy, probe_mesh


@pytest.fixture(scope="module", autouse=True)
def _scoped_fp64_policy():
    prev_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    with _run_policy("fp64"):
        try:
            yield
        finally:
            jax.config.update("jax_enable_x64", prev_x64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cs_setup(n: int = 8, nlev: int = 4, coastal: bool = True, partial_cells: bool = False):
    grid = create_cubed_sphere(n, gnomonic="ed")
    H_raw = 3000.0 + 900.0 * jnp.sin(grid.lat) * jnp.cos(grid.lon)
    wet = jnp.where((grid.lat > -0.4) & (grid.lat < 0.7), 1.0, 0.0) if coastal else jnp.ones_like(grid.lat)
    z_base = create_ocean_z_star(nlev, H_max=4000.0)
    z = create_partial_cell_coordinate(z_base, H_raw) if partial_cells else z_base
    st = rest_state_ocean(grid, z, H_max=4000.0)
    rng = np.random.default_rng(101 + int(coastal) + 2 * int(partial_cells))
    st = st._replace(
        u=st.u.replace(data=jnp.asarray(rng.normal(0.0, 0.08, st.u.data.shape)) * wet[..., None]),
        v=st.v.replace(data=jnp.asarray(rng.normal(0.0, 0.08, st.v.data.shape)) * wet[..., None]),
        T=st.T.replace(data=st.T.data + jnp.asarray(rng.normal(0.0, 0.3, st.T.data.shape)) * wet[..., None]),
        S=st.S.replace(data=st.S.data + jnp.asarray(rng.normal(0.0, 0.1, st.S.data.shape)) * wet[..., None]),
        eta=st.eta.replace(data=jnp.asarray(rng.normal(0.0, 0.15, st.eta.data.shape)) * wet),
        H_bathy=st.H_bathy.replace(data=H_raw * wet),
        land_mask=st.land_mask.replace(data=wet),
    )
    cfg = OceanConfig(barotropic_staggering="fv3_duo", use_conservation_fixer=False, n_barotropic_substeps=4)
    model = OceanModel(grid, z, cfg)
    return grid, z, cfg, model, st


def _make_mpas_setup(nlev: int = 5, coastal: bool = True, partial_cells: bool = False):
    mesh = probe_mesh(3)
    wet = jnp.where(mesh.latCell > -0.35, 1.0, 0.0) if coastal else jnp.ones((mesh.nCells,), dtype=jnp.float64)
    H_raw = 2500.0 + 1200.0 * jnp.cos(mesh.latCell) * jnp.cos(mesh.lonCell)
    z_base = create_ocean_z_star(nlev, H_max=4000.0)
    z = create_partial_cell_coordinate(z_base, H_raw) if partial_cells else z_base
    st = rest_state_mpas_ocean(mesh, z, H_max=4000.0)
    rng = np.random.default_rng(202 + int(coastal) + 2 * int(partial_cells))
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    em = wet[c1] * wet[c2]
    st = st._replace(
        u=st.u.replace(data=jnp.asarray(rng.normal(0.0, 0.08, st.u.data.shape)) * em[:, None]),
        T=st.T.replace(data=st.T.data + jnp.asarray(rng.normal(0.0, 0.3, st.T.data.shape)) * wet[:, None]),
        S=st.S.replace(data=st.S.data + jnp.asarray(rng.normal(0.0, 0.1, st.S.data.shape)) * wet[:, None]),
        eta=st.eta.replace(data=jnp.asarray(rng.normal(0.0, 0.15, st.eta.data.shape)) * wet),
        H_bathy=st.H_bathy.replace(data=H_raw * wet),
        land_mask=st.land_mask.replace(data=wet),
    )
    return mesh, z, st


# ---------------------------------------------------------------------------
# 1. Cubed-Sphere DuoSWBoundary 6-field API, dry-surface refill plan, boolean wet6
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coastal", [True, False])
def test_refill_dry_surface_plan_parity_boolean_and_ad(coastal):
    """DuoSWBoundary 6-field contract + build_dry_refill_plan (float & bool wet6) + AD."""
    grid, z, cfg, model, st = _make_cs_setup(n=8, nlev=4, coastal=coastal)
    core = model._duo_baro
    wet = st.land_mask.data
    H = st.H_bathy.data
    eta = st.eta.data
    bnd = core.boundary(core.lego_to_duo(wet), core.lego_to_duo(-cfg.g * H))

    # 6-field DuoSWBoundary contract: exact 6-way positional construction & unpacking
    assert len(bnd) == 6
    hs6, wet6, cx, cy, du, dv = bnd
    bnd_rebuilt = DuoSWBoundary(hs6, wet6, cx, cy, du, dv)
    assert bnd_rebuilt._fields == ("hs6", "wet6", "cmask_x", "cmask_y", "dmask_u", "dmask_v")

    delp0 = core.pad(cfg.g * core.lego_to_duo(jnp.where(wet > 0.5, H + eta, 1000.0)))

    # Independent scatter-add oracle
    def _scatter_oracle(d, bnd_in):
        w = bnd_in.wet6 > 0.5
        f = jnp.where(w, bnd_in.hs6 + d, 0.0)
        m = w.astype(d.dtype)
        filled = w
        for _ in range(4):
            fx = exchange_agrid_scalar_halos(f * m, core.tab)
            mx = exchange_agrid_scalar_halos(m, core.tab)
            sf = jnp.zeros_like(fx)
            sm = jnp.zeros_like(mx)
            sf = sf.at[:, 1:-1, :].add(fx[:, :-2, :] + fx[:, 2:, :])
            sf = sf.at[:, :, 1:-1].add(fx[:, :, :-2] + fx[:, :, 2:])
            sm = sm.at[:, 1:-1, :].add(mx[:, :-2, :] + mx[:, 2:, :])
            sm = sm.at[:, :, 1:-1].add(mx[:, :, :-2] + mx[:, :, 2:])
            new = (~filled) & (sm > 0.0)
            f = jnp.where(new, sf / jnp.maximum(sm, 1.0), f)
            m = jnp.where(new, 1.0, m)
            filled = filled | new
        return jnp.where(filled & ~w, f - bnd_in.hs6, d)

    ref = _scatter_oracle(delp0, bnd)
    plan_f = build_dry_refill_plan(bnd.wet6, core.tab)
    out_plan = refill_dry_surface(delp0, bnd, core.tab, dry_refill_plan=plan_f)
    out_no_plan = refill_dry_surface(delp0, bnd, core.tab)
    np.testing.assert_array_equal(np.asarray(out_plan), np.asarray(ref))
    np.testing.assert_array_equal(np.asarray(out_no_plan), np.asarray(ref))

    # Boolean wet6 with dry cells having >= 2 wet neighbours (checks count_dtype != bool)
    if coastal:
        # Ensure at least one dry cell has >= 2 wet neighbours by punching a 1-cell island
        wet_bool = bnd.wet6 > 0.5
        wet_bool = wet_bool.at[0, core.ng + 3, core.ng + 3].set(False)
        wet_bool = wet_bool.at[0, core.ng + 2, core.ng + 3].set(True)
        wet_bool = wet_bool.at[0, core.ng + 4, core.ng + 3].set(True)
        wet_bool = wet_bool.at[0, core.ng + 3, core.ng + 2].set(True)
        bnd_bool = DuoSWBoundary(hs6, wet_bool, cx, cy, du, dv)
        plan_bool = build_dry_refill_plan(wet_bool, core.tab)
        assert float(plan_bool[0][0][0, core.ng + 3, core.ng + 3]) >= 3.0
        ref_bool = _scatter_oracle(delp0, bnd_bool)
        out_bool = refill_dry_surface(delp0, bnd_bool, core.tab, dry_refill_plan=plan_bool)
        np.testing.assert_array_equal(np.asarray(out_bool), np.asarray(ref_bool))
        # Planted defect control: skipping refill alters dry cells
        assert float(jnp.max(jnp.abs(delp0 - ref))) > 1e2

    # AD vs central FD (normalize by 1e4 Pa so float64 FD has ~12 digits)
    rng = np.random.default_rng(11)
    direction = jnp.asarray(rng.standard_normal(delp0.shape))
    loss = lambda d: jnp.sum((refill_dry_surface(d, bnd, core.tab, dry_refill_plan=plan_f) * 1e-4) ** 2)
    g_ad = jax.grad(loss)(delp0)
    eps = 1e-2
    fd = (float(loss(delp0 + eps * direction)) - float(loss(delp0 - eps * direction))) / (2 * eps)
    ad = float(jnp.sum(g_ad * direction))
    np.testing.assert_allclose(ad, fd, rtol=1e-7, atol=1e-8)


# ---------------------------------------------------------------------------
# 2. Cubed-Sphere shallow-water unit_pt fast path & atmospheric default contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coastal", [True, False])
@pytest.mark.parametrize("entry_ascalar", [True, False])
def test_fv3duo_unit_pt_parity_and_default_atmos_contract(coastal, entry_ascalar):
    """unit_pt=True matches unit_pt=False on unit pt; default (omitted) preserves varying pt & grad."""
    grid, z, cfg, model, st = _make_cs_setup(n=8, nlev=4, coastal=coastal)
    core = model._duo_baro
    wet = st.land_mask.data
    H_pos = jnp.where(wet > 0.5, st.H_bathy.data, 3000.0)
    eta = st.eta.data
    bnd = core.boundary(core.lego_to_duo(wet), core.lego_to_duo(-cfg.g * H_pos))
    delp0 = core.pad(cfg.g * core.lego_to_duo(H_pos + eta))
    if not entry_ascalar:
        delp0 = ext_scalar_sixface(delp0, core.tab, "A")
    rng = np.random.default_rng(33)
    u0 = jnp.asarray(rng.normal(0.0, 0.2, (6, core.m, core.m + 1))) * bnd.dmask_u
    v0 = jnp.asarray(rng.normal(0.0, 0.2, (6, core.m + 1, core.m))) * bnd.dmask_v
    s0 = {"delp": delp0, "pt": jnp.ones_like(delp0), "u": u0, "v": v0}

    o_ref = full_acoustic_step_sixface(
        core.ctx, s0, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=entry_ascalar, boundary=bnd, batched=True,
        return_divergence_damping=True, return_mass_flux=True, unit_pt=False,
    )
    o_opt = full_acoustic_step_sixface(
        core.ctx, s0, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=entry_ascalar, boundary=bnd, batched=True,
        return_divergence_damping=True, return_mass_flux=True, unit_pt=True,
    )
    for k in ("delp", "pt", "u", "v", "mfx", "mfy", "divg_du", "divg_dv"):
        np.testing.assert_allclose(np.asarray(o_opt[k]), np.asarray(o_ref[k]), rtol=1e-13, atol=1e-13)

    # Default atmospheric API (unit_pt omitted) with spatially varying positive pt
    pt_var_win = 280.0 + 25.0 * jnp.cos(core.lego_to_duo(grid.lat)) * jnp.sin(core.lego_to_duo(grid.lon))
    pt_var = ext_scalar_sixface(core.pad(pt_var_win), core.tab, "A")
    s_var = {"delp": delp0, "pt": pt_var, "u": u0, "v": v0}
    o_def = full_acoustic_step_sixface(
        core.ctx, s_var, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=entry_ascalar, boundary=bnd, batched=True,
    )
    o_exp_false = full_acoustic_step_sixface(
        core.ctx, s_var, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=entry_ascalar, boundary=bnd, batched=True, unit_pt=False,
    )
    for k in ("delp", "pt", "u", "v"):
        np.testing.assert_array_equal(np.asarray(o_def[k]), np.asarray(o_exp_false[k]))

    # Planted defect: forcing unit_pt=True on spatially varying pt disagrees strongly
    o_wrong = full_acoustic_step_sixface(
        core.ctx, s_var, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=entry_ascalar, boundary=bnd, batched=True, unit_pt=True,
    )
    assert float(jnp.max(jnp.abs(o_wrong["u"] - o_def["u"]))) > 1e-5
    assert float(jnp.max(jnp.abs(o_wrong["pt"] - o_def["pt"]))) > 1e-4

    # Default atmospheric gradient w.r.t. pt + unit_pt AD parity (tested on both entry_ascalar modes)
    if coastal:
        def _pt_loss(pt_in, **kw):
            o = full_acoustic_step_sixface(
                core.ctx, {"delp": delp0, "pt": pt_in, "u": u0, "v": v0},
                20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
                entry_ascalar=entry_ascalar, boundary=bnd, batched=True, **kw,
            )
            return jnp.sum(o["pt"] ** 2) + jnp.sum(o["u"] ** 2) + jnp.sum(o["v"] ** 2)

        g_pt_def = jax.jit(jax.grad(_pt_loss))(pt_var)
        g_pt_false = jax.jit(jax.grad(lambda p: _pt_loss(p, unit_pt=False)))(pt_var)
        np.testing.assert_allclose(np.asarray(g_pt_def), np.asarray(g_pt_false), rtol=1e-13, atol=1e-11)
        assert float(jnp.max(jnp.abs(g_pt_def))) > 1.0

        def _loss(unit_pt_flag):
            def fn(d, u, v):
                o = full_acoustic_step_sixface(
                    core.ctx, {"delp": d, "pt": jnp.ones_like(d), "u": u, "v": v},
                    20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
                    entry_ascalar=entry_ascalar, boundary=bnd, batched=True,
                    return_divergence_damping=True, return_mass_flux=True,
                    unit_pt=unit_pt_flag,
                )
                return jnp.sum(o["delp"] ** 2) + jnp.sum(o["u"] ** 2) + jnp.sum(o["v"] ** 2)
            return fn

        g_ref = jax.jit(jax.grad(_loss(False), argnums=(0, 1, 2)))(delp0, u0, v0)
        g_opt = jax.jit(jax.grad(_loss(True), argnums=(0, 1, 2)))(delp0, u0, v0)
        for gr, go in zip(g_ref, g_opt):
            np.testing.assert_allclose(np.asarray(go), np.asarray(gr), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 3. Cubed-Sphere 2-D algebraic divergence_damping_ke_loss (primal/JVP/VJP) + stacked fill
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("partial_cells", [False, True])
def test_cs_2d_divergence_damping_ke_loss_jvp_vjp_and_stacked_fill(partial_cells):
    """Exact 2-D algebraic KE loss matches 3-D oracle in primal, JVP, and VJP w.r.t. all inputs + wet."""
    grid, z, cfg, model, st = _make_cs_setup(n=8, nlev=5, coastal=True, partial_cells=partial_cells)
    core = model._duo_baro
    wet_orig = st.land_mask.data
    H = st.H_bathy.data
    eta0 = st.eta.data
    H_pos = jnp.where(wet_orig > 0.5, H, 3000.0)
    bnd = core.boundary(core.lego_to_duo(wet_orig), core.lego_to_duo(-cfg.g * H_pos))
    delp0 = core.pad(cfg.g * core.lego_to_duo(H_pos + eta0))
    _, _, ue0, vn0, _, _, _, _, _, _, _, _ = _depth_mean_with_ref(st, grid, z, cfg, core)
    u0, v0 = core.lift(ue0, vn0)
    s0 = {"delp": delp0, "pt": jnp.ones_like(delp0), "u": u0 * bnd.dmask_u, "v": v0 * bnd.dmask_v}
    out = full_acoustic_step_sixface(
        core.ctx, s0, 20.0, d_ext=core.d_ext, sw_cfg=core.sw_cfg,
        entry_ascalar=True, boundary=bnd, batched=True,
        return_divergence_damping=True, return_mass_flux=True, unit_pt=True,
    )

    # Stacked 4-D fill_land_cells(stack([H, eta, wet])) == 3 separate fill_land_cells calls
    f_stack = fill_land_cells(jnp.stack([H, eta0, wet_orig], axis=-1), wet_orig, grid, n_passes=4)
    np.testing.assert_array_equal(np.asarray(f_stack[..., 0]), np.asarray(fill_land_cells(H, wet_orig, grid, n_passes=4)))
    np.testing.assert_array_equal(np.asarray(f_stack[..., 1]), np.asarray(fill_land_cells(eta0, wet_orig, grid, n_passes=4)))
    np.testing.assert_array_equal(np.asarray(f_stack[..., 2]), np.asarray(fill_land_cells(wet_orig, wet_orig, grid, n_passes=4)))

    # Use fractional coastal wet values too so wet**3 primal + VJP parity is strictly tested
    wet_frac = jnp.where(wet_orig > 0.5, 0.85, 0.15)
    args = (st.u.data, st.v.data, out["u"], out["v"], out["divg_du"], out["divg_dv"], out["delp"], wet_frac)

    def _oracle_3d(u3, v3, u_d, v_d, ddu, ddv, delp_d, w):
        st_w = st._replace(u=st.u.replace(data=u3), v=st.v.replace(data=v3), land_mask=st.land_mask.replace(data=w))
        _, _, ue, vn, ca, sa, _, _, H_, _, _, _ = _depth_mean_with_ref(st_w, grid, z, cfg, core)
        ua, va = core.to_geo(u_d, v_d)
        ub, vb = core.to_geo(u_d - ddu, v_d - ddv)
        def winds(e, n):
            de, dn = core.duo_to_lego(e - ue), core.duo_to_lego(n - vn)
            return ((u3 + ((ca * de + sa * dn) * w)[..., None]) * w[..., None],
                    (v3 + ((-sa * de + ca * dn) * w)[..., None]) * w[..., None])
        u_a, v_a = winds(ua, va)
        u_b, v_b = winds(ub, vb)
        eta_o = (core.duo_to_lego(core.window(delp_d)) / cfg.g - H_) * w
        h = compute_layer_thickness(eta_o, H_, z, min_water_column_m=cfg.min_water_column_m)
        return 0.5 * jnp.sum(h * ((u_b - u_a) * (u_b + u_a) + (v_b - v_a) * (v_b + v_a)), axis=-1) * w

    def _opt_2d(u3, v3, u_d, v_d, ddu, ddv, delp_d, w):
        st_w = st._replace(u=st.u.replace(data=u3), v=st.v.replace(data=v3), land_mask=st.land_mask.replace(data=w))
        o_w = {"u": u_d, "v": v_d, "divg_du": ddu, "divg_dv": ddv, "delp": delp_d}
        return divergence_damping_ke_loss(core, st_w, o_w, grid, z, cfg)

    # Primal parity (fractional wet)
    y_ref = _oracle_3d(*args)
    y_opt = _opt_2d(*args)
    np.testing.assert_allclose(np.asarray(y_opt), np.asarray(y_ref), rtol=1e-13, atol=1e-14)

    # JVP parity w.r.t. all 8 inputs (including wet!)
    rng = np.random.default_rng(17)
    tangents = tuple(jnp.asarray(rng.standard_normal(a.shape)) * 1e-2 for a in args)
    _, dy_ref = jax.jvp(_oracle_3d, args, tangents)
    _, dy_opt = jax.jvp(_opt_2d, args, tangents)
    np.testing.assert_allclose(np.asarray(dy_opt), np.asarray(dy_ref), rtol=1e-12, atol=1e-13)

    # VJP parity w.r.t. all 8 inputs (including wet!)
    cot = jnp.asarray(rng.standard_normal(y_ref.shape))
    _, vjp_ref = jax.vjp(_oracle_3d, *args)
    _, vjp_opt = jax.vjp(_opt_2d, *args)
    for g_r, g_o in zip(vjp_ref(cot), vjp_opt(cot)):
        np.testing.assert_allclose(np.asarray(g_o), np.asarray(g_r), rtol=1e-12, atol=1e-13)

    # Planted stop_gradient defect on (ref_Hu, ref_Hv): breaks d(loss)/d(u, v)
    def _opt_stopped(u3, v3):
        st_w = st._replace(u=st.u.replace(data=u3), v=st.v.replace(data=v3), land_mask=st.land_mask.replace(data=wet_frac))
        _, _, ue, vn, ca, sa, w, _, H_, rH, rHu, rHv = _depth_mean_with_ref(st_w, grid, z, cfg, core)
        pre = (ue, vn, ca, sa, w, H_, rH, jax.lax.stop_gradient(rHu), jax.lax.stop_gradient(rHv))
        return jnp.sum(cot * _divergence_damping_ke_loss_pre(core, out, z, cfg, pre))

    g_stop_u, _ = jax.grad(_opt_stopped, argnums=(0, 1))(st.u.data, st.v.data)
    g_true_u = vjp_ref(cot)[0]
    assert float(jnp.max(jnp.abs(g_stop_u - g_true_u))) > 1e-4


# ---------------------------------------------------------------------------
# 4. MPAS apply_edge_weights: independent -1-skipping oracle, CPU + GPU branch, fp32/fp64, VJP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("ndim", [1, 2])
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_apply_edge_weights_independent_oracle_and_vjp(monkeypatch, dtype, ndim, backend):
    """apply_edge_weights matches explicit edgesOnEdge == -1 skipping oracle across backends, dtypes & VJP."""
    mesh = probe_mesh(3)
    rng = np.random.default_rng(61 + ndim)
    eoe = np.asarray(mesh.edgesOnEdge)
    # Confirm mesh actually has irregular -1 padded slots
    assert np.any(eoe < 0)

    n_e = mesh.nEdges
    nlev = 5
    w_shape = (eoe.shape[0], n_e) if ndim == 1 else (eoe.shape[0], n_e, nlev)
    u_shape = (n_e,) if ndim == 1 else (n_e, nlev)
    valid = (eoe >= 0) if ndim == 1 else (eoe >= 0)[..., None]
    w_raw = rng.normal(0.0, 0.3, w_shape)
    weights = jnp.asarray(np.where(valid, w_raw, 0.0), dtype=dtype)
    u_edge = jnp.asarray(rng.normal(0.0, 1.0, u_shape), dtype=dtype)

    def _oracle(w, u):
        acc = jnp.zeros_like(u)
        for k in range(eoe.shape[0]):
            e_k = mesh.edgesOnEdge[k]
            ok = e_k >= 0
            e_safe = jnp.maximum(e_k, 0)
            term = w[k] * u[e_safe]
            acc = acc + jnp.where(ok if ndim == 1 else ok[:, None], term, jnp.asarray(0.0, dtype=dtype))
        return acc

    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    y_ref = _oracle(weights, u_edge)
    y_got = apply_edge_weights(weights, u_edge, mesh)
    tol = 1e-6 if dtype == jnp.float32 else 1e-14
    np.testing.assert_allclose(np.asarray(y_got), np.asarray(y_ref), rtol=tol, atol=tol)

    # VJP parity w.r.t. (weights on valid slots, u_edge on all slots)
    # Note: apply_edge_weights assumes unused (-1) slots carry constant zero weight
    # (enforced upstream by coriolis_pair_weights*), so dL/dw is checked on valid slots.
    cot = jnp.asarray(rng.normal(0.0, 1.0, u_shape), dtype=dtype)
    _, vjp_ref = jax.vjp(_oracle, weights, u_edge)
    _, vjp_got = jax.vjp(lambda w, u: apply_edge_weights(w, u, mesh), weights, u_edge)
    gw_ref, gu_ref = vjp_ref(cot)
    gw_got, gu_got = vjp_got(cot)
    valid_full = np.broadcast_to(valid, w_shape)
    np.testing.assert_allclose(np.asarray(gw_got)[valid_full], np.asarray(gw_ref)[valid_full], rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(gu_got), np.asarray(gu_ref), rtol=tol, atol=tol)

    # Planted defect: nonzero weight in a padded (-1) slot breaks parity with the -1-skipping oracle
    w_poison = jnp.asarray(np.where(valid, w_raw, 1.5), dtype=dtype)
    y_poison = apply_edge_weights(w_poison, u_edge, mesh)
    assert float(jnp.max(jnp.abs(y_poison - y_ref))) > 1e-2


# ---------------------------------------------------------------------------
# 5. MPAS 2-D Coriolis weights, centred_coriolis_linear (2-ring refresh, guard, 3-D), folded 3-D
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_centred_coriolis_linear_2ring_ghost_refresh_and_guards(dtype):
    """centred_coriolis_linear matches global centred_coriolis under 2-ring partitioned ghost corruption."""
    mesh, z, st = _make_mpas_setup(nlev=4, coastal=True, partial_cells=False)
    eoe = np.asarray(mesh.edgesOnEdge)
    n_e = mesh.nEdges
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    wet = st.land_mask.data
    em = (wet[c1] * wet[c2]).astype(dtype)
    H_cell = jnp.maximum(st.eta.data + st.H_bathy.data, 1.0)
    H_e = (0.5 * (H_cell[c1] + H_cell[c2])).astype(dtype)
    w_2d = coriolis_pair_weights_2d(H_e, mesh)

    rng = np.random.default_rng(73)
    u_old = (jnp.asarray(rng.normal(0.0, 0.2, (n_e,)), dtype=dtype)) * em
    u_star = u_old + (jnp.asarray(rng.normal(0.0, 0.05, (n_e,)), dtype=dtype)) * em
    dt = 600.0

    # Global unpartitioned reference
    u_global = centred_coriolis(u_star, u_old, dt, lambda q: apply_edge_weights(w_2d, q, mesh), em)

    # Synthetic 2-rank partition of edges with exact 2-ring halos
    owned_a = np.asarray(mesh.latEdge) >= 0.0
    owned_b = ~owned_a

    def _expand_ring(mask_in):
        out = mask_in.copy()
        idx = np.nonzero(mask_in)[0]
        nbrs = eoe[:, idx]
        out[nbrs[nbrs >= 0]] = True
        return out

    halo2_a = _expand_ring(_expand_ring(owned_a))
    halo2_b = _expand_ring(_expand_ring(owned_b))
    owned_a_j = jnp.asarray(owned_a)
    owned_b_j = jnp.asarray(owned_b)
    halo2_a_j = jnp.asarray(halo2_a)
    halo2_b_j = jnp.asarray(halo2_b)

    # Poison entries outside each rank's 2-ring halo with huge sentinels
    poison = jnp.asarray(1e6, dtype=dtype)
    half_dt = jnp.asarray(0.5, dtype=dtype) * jnp.asarray(dt, dtype=dtype)
    pairs = 6 if dtype == jnp.float64 else 4
    true_states = []
    xg = u_star
    for _ in range(pairs):
        for _ in range(2):
            xg = (u_star + half_dt * apply_edge_weights(w_2d, u_old + xg, mesh)) * em
        true_states.append(xg)

    tol = 1e-6 if dtype == jnp.float32 else 1e-13
    # Verify BOTH rank A and rank B reproduce global solution on their owned edges under 2-ring refresh
    for owned_np, owned_j, halo2_j in ((owned_a, owned_a_j, halo2_a_j), (owned_b, owned_b_j, halo2_b_j)):
        u_old_r = jnp.where(halo2_j, u_old, poison)
        u_star_r = jnp.where(halo2_j, u_star, poison)
        refresh_idx = [0]

        def _refresh_rank(x_local, _oj=owned_j, _hj=halo2_j, _idx=refresh_idx):
            k = _idx[0]
            _idx[0] += 1
            merged = jnp.where(_oj, x_local, true_states[k])
            return (jnp.where(_hj, merged, poison),)

        u_r_refreshed = centred_coriolis_linear(
            u_star_r, u_old_r, dt, w_2d, em, mesh, refresh_edges=_refresh_rank,
        )
        assert refresh_idx[0] == pairs - 1
        np.testing.assert_allclose(
            np.asarray(u_r_refreshed[owned_np]), np.asarray(u_global[owned_np]), rtol=tol, atol=tol,
        )

        # Planted defect: omitting refresh lets poisoned outside-2-ring entries leak into owned edges
        u_r_unrefreshed = centred_coriolis_linear(
            u_star_r, u_old_r, dt, w_2d, em, mesh, refresh_edges=None,
        )
        assert float(jnp.max(jnp.abs(u_r_unrefreshed[owned_np] - u_global[owned_np]))) > 1e-4

    # 2-ring poisoned-halo refresh for projected 3-D centred_coriolis_delta on BOTH ranks A and B
    u_old_2d = jnp.stack([u_old, 0.35 * u_old - 0.15 * jnp.roll(u_old, 1)], axis=-1) * em[:, None]
    u_star_2d = jnp.stack([u_star, 0.35 * u_star - 0.15 * jnp.roll(u_star, 1)], axis=-1) * em[:, None]
    w_z2 = jnp.asarray([0.4, 0.6], dtype=dtype)[None, :]
    to_mean_2d = w_z2 * em[:, None]
    proj_2d = lambda v: v - jnp.sum(v * to_mean_2d, axis=1, keepdims=True)
    # Independent unfolded global iterates for shear-projected Coriolis
    u_global_2d = centred_coriolis(
        u_star_2d, u_old_2d, dt,
        lambda q: apply_edge_weights(w_2d[..., None], proj_2d(q), mesh),
        em[:, None],
    )
    true_deltas_2d = []
    xg2 = u_star_2d
    for _ in range(pairs):
        for _ in range(2):
            xg2 = (u_star_2d + half_dt * apply_edge_weights(w_2d[..., None], proj_2d(u_old_2d + xg2), mesh)) * em[:, None]
        true_deltas_2d.append(xg2 - u_star_2d * em[:, None])

    s_old_2d = proj_2d(u_old_2d)
    s_star_2d = proj_2d(u_star_2d)
    # Vertically nonuniform poison so proj_2d retains a large nonzero shear component
    poison_2d = jnp.asarray([1e6, -1e6], dtype=dtype)[None, :]
    for owned_np, owned_j, halo2_j in ((owned_a, owned_a_j, halo2_a_j), (owned_b, owned_b_j, halo2_b_j)):
        s_old_r = jnp.where(halo2_j[:, None], s_old_2d, poison_2d)
        s_star_r = jnp.where(halo2_j[:, None], s_star_2d, poison_2d)
        refresh_idx_d = [0]

        def _refresh_delta(d_local, _oj=owned_j[:, None], _hj=halo2_j[:, None], _idx=refresh_idx_d):
            k = _idx[0]
            _idx[0] += 1
            merged = jnp.where(_oj, d_local, true_deltas_2d[k])
            return (jnp.where(_hj, merged, poison_2d),)

        d_r_refreshed = centred_coriolis_delta(
            s_star_r, s_old_r, dt, w_2d, em[:, None], mesh,
            proj=proj_2d, refresh_edges=_refresh_delta,
        )
        assert refresh_idx_d[0] == pairs - 1
        u_delta_r = u_star_2d * em[:, None] + d_r_refreshed
        np.testing.assert_allclose(
            np.asarray(u_delta_r[owned_np]), np.asarray(u_global_2d[owned_np]), rtol=tol, atol=tol,
        )
        # Planted defect: omitting refresh on centred_coriolis_delta lets nonuniform shear poison leak into owned edges
        d_r_unrefreshed = centred_coriolis_delta(
            s_star_r, s_old_r, dt, w_2d, em[:, None], mesh,
            proj=proj_2d, refresh_edges=None,
        )
        u_delta_bad = u_star_2d * em[:, None] + d_r_unrefreshed
        assert float(jnp.max(jnp.abs(u_delta_bad[owned_np] - u_global_2d[owned_np]))) > 1e-4

    # All 4 velocity/mask rank combinations: 1-D & 2-D velocity x (nEdges,) & (nEdges, 1) mask
    u2d_ref = centred_coriolis(
        u_star_2d, u_old_2d, dt, lambda q: apply_edge_weights(w_2d[..., None], q, mesh), em[:, None],
    )
    for mask_arg in (em, em[:, None]):
        u1d_lin = centred_coriolis_linear(u_star, u_old, dt, w_2d, mask_arg, mesh)
        assert u1d_lin.shape == u_star.shape
        np.testing.assert_allclose(np.asarray(u1d_lin), np.asarray(u_global), rtol=tol, atol=tol)
        for w_arg in (w_2d, w_2d[..., None]):
            u2d_lin = centred_coriolis_linear(u_star_2d, u_old_2d, dt, w_arg, mask_arg, mesh)
            assert u2d_lin.shape == u_star_2d.shape
            np.testing.assert_allclose(np.asarray(u2d_lin), np.asarray(u2d_ref), rtol=tol, atol=tol)
            d2d = centred_coriolis_delta(u_star_2d, u_old_2d, dt, w_arg, mask_arg, mesh)
            assert d2d.shape == u_star_2d.shape
            np.testing.assert_allclose(
                np.asarray(u_star_2d * em[:, None] + d2d), np.asarray(u2d_ref), rtol=tol, atol=tol,
            )

    # Validation guard: level-dependent edge_mask (nEdges, nlev > 1) must raise ValueError
    with pytest.raises(ValueError, match="level-independent edge_mask"):
        centred_coriolis_linear(u_star_2d, u_old_2d, dt, w_2d[..., None], jnp.ones_like(u_star_2d), mesh)
    with pytest.raises(ValueError, match="level-independent edge_mask"):
        centred_coriolis_delta(u_star_2d, u_old_2d, dt, w_2d[..., None], jnp.ones_like(u_star_2d), mesh)


@pytest.mark.parametrize("partial_cells", [False, True])
def test_mpas_coriolis_2d_and_folded_3d_parity_and_ad(partial_cells):
    """2-D pure-z* Coriolis weights + folded shear-only 3-D Coriolis match 3-D oracle & fp32 tiny-layer."""
    mesh, z, st = _make_mpas_setup(nlev=5, coastal=True, partial_cells=partial_cells)
    cfg = MPASOceanConfig(use_conservation_fixer=False)
    dt = 600.0
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    wet = st.land_mask.data
    em = (wet[c1] * wet[c2])[:, None]
    h_k = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    rng = np.random.default_rng(55)
    u_star = st.u.data + jnp.asarray(rng.normal(0.0, 0.02, st.u.data.shape)) * em

    if not partial_cells:
        h_e = 0.5 * (h_k[c1] + h_k[c2])
        H_cell = jnp.maximum(st.eta.data + st.H_bathy.data, cfg.min_water_column_m)
        H_e_2d = 0.5 * (H_cell[c1] + H_cell[c2])
        w_ref = coriolis_pair_weights(h_e, mesh, min_rule=False, depth_sum=True)
        w_2d = coriolis_pair_weights_2d(H_e_2d, mesh)
        np.testing.assert_allclose(np.asarray(w_2d), np.asarray(w_ref), rtol=1e-13, atol=1e-15)

    # Independent unbatched 3-D oracle for _centred_coriolis_mpas_3d
    from legoesm.ocean.dynamics.mpas_partial_cell_helpers import min_cell_to_edge
    h_e_o = min_cell_to_edge(h_k, mesh) if partial_cells else 0.5 * (h_k[c1] + h_k[c2])
    H_e_o = jnp.maximum(jnp.sum(h_e_o, axis=1, keepdims=True), cfg.min_water_column_m)
    to_mean = h_e_o / H_e_o * em
    ds_o = coriolis_pair_weights(h_e_o, mesh, min_rule=partial_cells, depth_sum=True)
    if partial_cells:
        w3_o = coriolis_pair_weights(h_e_o, mesh, min_rule=True)
        force_o = lambda u: apply_edge_weights(w3_o, u, mesh) - apply_edge_weights(ds_o, jnp.sum(u * to_mean, axis=1), mesh)[:, None]
    else:
        force_o = lambda u: apply_edge_weights(ds_o[..., None], u - jnp.sum(u * to_mean, axis=1, keepdims=True), mesh)
    u_ref = centred_coriolis(u_star * em, st.u.data * em, dt, force_o, em)

    u_opt, ds_opt = _centred_coriolis_mpas_3d(
        u_star, st.u.data, dt, mesh, z, cfg, wet, st.eta.data, st.H_bathy.data,
        return_depth_sum=True,
    )
    np.testing.assert_allclose(np.asarray(u_opt), np.asarray(u_ref), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(ds_opt), np.asarray(ds_o), rtol=1e-13, atol=1e-15)

    # Planted defect: single-pass Euler must fail parity
    u_bad = (u_star + dt * force_o(st.u.data)) * em
    assert float(jnp.max(jnp.abs(u_bad - u_ref))) > 1e-5

    # AD vs central FD
    loss = lambda u_in: jnp.sum(_centred_coriolis_mpas_3d(u_in, st.u.data, dt, mesh, z, cfg, wet, st.eta.data, st.H_bathy.data) ** 2)
    g = jax.grad(loss)(u_star)
    d = jnp.asarray(rng.standard_normal(u_star.shape)) * em
    eps = 1e-6
    fd = (float(loss(u_star + eps * d)) - float(loss(u_star - eps * d))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(g * d)), fd, rtol=1e-6, atol=1e-8)

    # Mask VJP parity vs unfolded oracle on binary AND fractional masks at dt=0 and dt=600
    cot_u = jnp.asarray(rng.standard_normal(u_star.shape))
    for w_in in (wet, jnp.where(wet > 0.5, 0.8, 0.2)):
        for dt_m in (0.0, dt):
            def _orig_mask(wm, _dt=dt_m):
                em_m = (wm[c1] * wm[c2])[:, None]
                tm_m = h_e_o / H_e_o * em_m
                if partial_cells:
                    f_m = lambda u: apply_edge_weights(w3_o, u, mesh) - apply_edge_weights(ds_o, jnp.sum(u * tm_m, axis=1), mesh)[:, None]
                else:
                    f_m = lambda u: apply_edge_weights(ds_o[..., None], u - jnp.sum(u * tm_m, axis=1, keepdims=True), mesh)
                return jnp.sum(cot_u * centred_coriolis(u_star * em_m, st.u.data * em_m, _dt, f_m, em_m))

            def _opt_mask(wm, _dt=dt_m):
                return jnp.sum(cot_u * _centred_coriolis_mpas_3d(
                    u_star, st.u.data, _dt, mesh, z, cfg, wm, st.eta.data, st.H_bathy.data,
                ))

            gm_ref = jax.grad(_orig_mask)(w_in)
            gm_opt = jax.grad(_opt_mask)(w_in)
            np.testing.assert_allclose(np.asarray(gm_opt), np.asarray(gm_ref), rtol=1e-12, atol=1e-12)

    # fp32 unequal-layer [1.0, 1e-8] preservation at BOTH dt=0 AND weak nonzero dt=1e-4
    if not partial_cells:
        mesh32 = jax.tree_util.tree_map(
            lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
            mesh,
        )
        with _run_policy("fp32"):
            z2 = create_ocean_z_star(2, H_max=4000.0)
            wet32 = wet.astype(jnp.float32)
            em32 = (wet32[c1] * wet32[c2])[:, None]
            eta32 = st.eta.data.astype(jnp.float32)
            H32 = st.H_bathy.data.astype(jnp.float32)
            u_tiny = jnp.stack([
                jnp.ones((mesh.nEdges,), jnp.float32),
                jnp.full((mesh.nEdges,), 1e-8, jnp.float32),
            ], axis=-1) * em32

            # Zero-forcing: exact preservation in float32
            u_out_0 = _centred_coriolis_mpas_3d(u_tiny, u_tiny, 0.0, mesh32, z2, cfg, wet32, eta32, H32)
            assert u_out_0.dtype == jnp.float32
            np.testing.assert_array_equal(np.asarray(u_out_0), np.asarray(u_tiny))

            # Weak nonzero forcing (dt=1e-4): increment ~5e-10 on layer 1 (~1e-8) matches unfolded fp32 oracle
            dt_weak = 1e-4
            h_k32 = compute_layer_thickness(eta32, H32, z2, min_water_column_m=cfg.min_water_column_m)
            h_e32 = 0.5 * (h_k32[c1] + h_k32[c2])
            H_e32 = jnp.maximum(jnp.sum(h_e32, axis=1, keepdims=True), cfg.min_water_column_m)
            tm32 = h_e32 / H_e32 * em32
            ds32 = coriolis_pair_weights(h_e32, mesh32, min_rule=False, depth_sum=True)
            f32_o = lambda u: apply_edge_weights(ds32[..., None], u - jnp.sum(u * tm32, axis=1, keepdims=True), mesh32)
            u_ref_weak = centred_coriolis(u_tiny * em32, u_tiny * em32, dt_weak, f32_o, em32)
            u_opt_weak = _centred_coriolis_mpas_3d(u_tiny, u_tiny, dt_weak, mesh32, z2, cfg, wet32, eta32, H32)
            assert u_opt_weak.dtype == jnp.float32
            # Verify the tiny layer genuinely moved by ~5e-10 and matches the unfolded oracle tightly
            assert float(jnp.max(jnp.abs(u_opt_weak[:, 1] - u_tiny[:, 1]))) > 1e-10
            np.testing.assert_allclose(np.asarray(u_opt_weak[:, 1]), np.asarray(u_ref_weak[:, 1]), rtol=1e-5, atol=1e-12)
            # Planted defect: computing (x_p - u_star_p) in fp32 rounds away the ~5e-10 increment on shear ~ -0.5!
            u_p32 = u_tiny - jnp.sum(u_tiny * tm32, axis=1, keepdims=True)
            x_p32 = centred_coriolis_linear(u_p32, u_p32, dt_weak, ds32, em32, mesh32)
            u_bad_sub = (u_tiny + (x_p32 - u_p32)) * em32
            assert float(jnp.max(jnp.abs(u_bad_sub[:, 1] - u_ref_weak[:, 1]))) > 1e-10


# ---------------------------------------------------------------------------
# 6. MPAS precomputed land fill (JIT PyTree, JVP/VJP, band_capacity, edge cases)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("coastal", [True, False])
def test_mpas_land_fill_plan_jit_ad_and_edge_cases(coastal):
    """prepare/apply_land_fill_mpas are JIT/PyTree-safe, match scalar oracle in primal/JVP/VJP & edge cases."""
    mesh, z, st = _make_mpas_setup(nlev=4, coastal=coastal)
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    wet = st.land_mask.data

    # Separate jax.jit calls verify plan contains only valid JAX array leaves (no raw dtype leaf)
    jit_prep = jax.jit(prepare_land_fill_mpas, static_argnames=("n_iter",))
    jit_apply = jax.jit(apply_land_fill_mpas)
    plan = jit_prep(wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)

    # 1-D (eta) & 2-D (T)
    eta_ref = fill_land_cells_mpas(st.eta.data, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
    eta_opt = jit_apply(st.eta.data, plan)
    np.testing.assert_array_equal(np.asarray(eta_opt), np.asarray(eta_ref))

    T_ref = fill_land_cells_mpas(st.T.data, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
    T_opt = jit_apply(st.T.data, plan)
    np.testing.assert_array_equal(np.asarray(T_opt), np.asarray(T_ref))

    # JVP & VJP parity (1-D and 2-D)
    rng = np.random.default_rng(91)
    for arr in (st.eta.data, st.T.data):
        t = jnp.asarray(rng.standard_normal(arr.shape))
        cot = jnp.asarray(rng.standard_normal(arr.shape))
        f_ref = lambda x: fill_land_cells_mpas(x, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
        f_opt = lambda x: apply_land_fill_mpas(x, plan)
        _, dy_ref = jax.jvp(f_ref, (arr,), (t,))
        _, dy_opt = jax.jvp(f_opt, (arr,), (t,))
        np.testing.assert_allclose(np.asarray(dy_opt), np.asarray(dy_ref), rtol=1e-13, atol=1e-14)
        _, vjp_ref = jax.vjp(f_ref, arr)
        _, vjp_opt = jax.vjp(f_opt, arr)
        np.testing.assert_allclose(np.asarray(vjp_opt(cot)[0]), np.asarray(vjp_ref(cot)[0]), rtol=1e-13, atol=1e-14)

    # 3-D stacked (T, S) with band_capacity=None, fit, and overflow
    S_ref = fill_land_cells_mpas(st.S.data, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
    TS = jnp.stack([st.T.data, st.S.data], axis=-1)
    bsize = land_fill_band_size(wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
    for cap in (None, bsize + 5, max(1, bsize - 5)):
        TS_opt = fill_land_cells_mpas(TS, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3, band_capacity=cap)
        np.testing.assert_array_equal(np.asarray(TS_opt[..., 0]), np.asarray(T_ref))
        np.testing.assert_array_equal(np.asarray(TS_opt[..., 1]), np.asarray(S_ref))

    # Edge cases: n_iter=0, all-land, wide dry region (>3 hops unchanged)
    plan0 = jit_prep(wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=0)
    np.testing.assert_array_equal(np.asarray(jit_apply(st.eta.data, plan0)), np.asarray(st.eta.data))

    all_land = jnp.zeros_like(wet)
    plan_land = jit_prep(all_land, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell, n_iter=3)
    np.testing.assert_array_equal(np.asarray(jit_apply(st.eta.data, plan_land)), np.asarray(st.eta.data))

    if coastal:
        # Deep south pole cells are >3 hops from lat > -0.35 ocean and must remain unchanged
        sentinel = jnp.where(wet < 0.5, -999.0, st.eta.data)
        filled_s = jit_apply(sentinel, plan)
        assert bool(jnp.any(filled_s == -999.0))
        assert float(jnp.max(jnp.abs(st.T.data - T_ref))) > 1e-1


# ---------------------------------------------------------------------------
# 7. MPAS single-limiter batched TVD tracer reconstruction (primal, JVP, VJP)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", ["tvd", "superbee"])
@pytest.mark.parametrize("partial_cells", [False, True])
def test_mpas_tvd_single_limiter_and_batched_jvp_vjp(scheme, partial_cells):
    """Single-limiter & batched (T, S) tvd_tracer_to_edges matches 2-sided oracle in primal/JVP/VJP."""
    from legoesm.core.flux_limiters import grad_safe_ratio, ratio_grad_floor
    from legoesm.grids.voronoi import compute_upup_cells

    mesh, z, st = _make_mpas_setup(nlev=5, coastal=True, partial_cells=partial_cells)
    upup_pos, upup_neg = compute_upup_cells(mesh)
    limiter_fn = resolve_tvd_limiter(scheme)
    rng = np.random.default_rng(77)
    mass_flux = jnp.asarray(rng.normal(0.0, 10.0, st.u.data.shape))
    # Inject exact zero mass_flux on a slice of edges
    mass_flux = mass_flux.at[::13, :].set(0.0)
    # Inject flat-gradient regions on T and S
    T_in = st.T.data.at[:15, 0].set(12.5)
    S_in = st.S.data.at[:15, 0].set(34.5)
    active = z.is_active.astype(T_in.dtype) if partial_cells else st.land_mask.data[:, None]

    def _oracle_2sided(tr):
        eps = 1e-30
        c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
        tr1, tr2 = tr[c1], tr[c2]
        t_grad = ratio_grad_floor(tr.dtype)
        up_p = jnp.where(active[upup_pos] > 0.5, tr[upup_pos], tr1)
        dp = tr2 - tr1
        rp = grad_safe_ratio(tr1 - up_p, jnp.where(jnp.abs(dp) > eps, dp, eps), jnp.abs(dp) > t_grad)
        fp = tr1 + 0.5 * limiter_fn(rp) * dp
        up_n = jnp.where(active[upup_neg] > 0.5, tr[upup_neg], tr2)
        dn = tr1 - tr2
        rn = grad_safe_ratio(tr2 - up_n, jnp.where(jnp.abs(dn) > eps, dn, eps), jnp.abs(dn) > t_grad)
        fn = tr2 + 0.5 * limiter_fn(rn) * dn
        return jnp.where(mass_flux > 0, fp, fn)

    T_ref = _oracle_2sided(T_in)
    S_ref = _oracle_2sided(S_in)
    TS_in = jnp.stack([T_in, S_in], axis=-1)
    TS_opt = tvd_tracer_to_edges(TS_in, mass_flux, mesh, upup_pos, upup_neg, cell_active=active, limiter_fn=limiter_fn)
    np.testing.assert_array_equal(np.asarray(TS_opt[..., 0]), np.asarray(T_ref))
    np.testing.assert_array_equal(np.asarray(TS_opt[..., 1]), np.asarray(S_ref))

    # JVP & VJP on 2-channel batched (T, S) with distinct cotangents vs separate 2-sided oracles
    dT = jnp.asarray(rng.standard_normal(T_in.shape))
    dS = jnp.asarray(rng.standard_normal(S_in.shape))
    cT = jnp.asarray(rng.standard_normal(T_ref.shape))
    cS = jnp.asarray(rng.standard_normal(S_ref.shape)) * 2.7
    f_batched = lambda ts: tvd_tracer_to_edges(ts, mass_flux, mesh, upup_pos, upup_neg, cell_active=active, limiter_fn=limiter_fn)

    _, dTS_opt = jax.jvp(f_batched, (TS_in,), (jnp.stack([dT, dS], axis=-1),))
    _, dT_ref = jax.jvp(_oracle_2sided, (T_in,), (dT,))
    _, dS_ref = jax.jvp(_oracle_2sided, (S_in,), (dS,))
    np.testing.assert_allclose(np.asarray(dTS_opt[..., 0]), np.asarray(dT_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dTS_opt[..., 1]), np.asarray(dS_ref), rtol=1e-13, atol=1e-13)

    _, vjp_b = jax.vjp(f_batched, TS_in)
    _, vjp_T = jax.vjp(_oracle_2sided, T_in)
    _, vjp_S = jax.vjp(_oracle_2sided, S_in)
    gTS_opt = vjp_b(jnp.stack([cT, cS], axis=-1))[0]
    np.testing.assert_allclose(np.asarray(gTS_opt[..., 0]), np.asarray(vjp_T(cT)[0]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gTS_opt[..., 1]), np.asarray(vjp_S(cS)[0]), rtol=1e-13, atol=1e-13)

    # Central FD on smooth field
    T_sm = jnp.asarray(10.0 + rng.normal(0.0, 2.0, T_in.shape))
    loss_sm = lambda t: jnp.sum(tvd_tracer_to_edges(t, mass_flux, mesh, upup_pos, upup_neg, cell_active=active, limiter_fn=limiter_fn) ** 2)
    g_sm = jax.grad(loss_sm)(T_sm)
    eps = 1e-6
    fd = (float(loss_sm(T_sm + eps * dT)) - float(loss_sm(T_sm - eps * dT))) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(g_sm * dT)), fd, rtol=1e-5, atol=1e-7)


# ---------------------------------------------------------------------------
# 8. MPAS barotropic explicit & implicit solver oracle parity
# ---------------------------------------------------------------------------

def test_mpas_barotropic_explicit_and_implicit_oracle_parity():
    """Explicit (precomputed fill + 2-D weights) and implicit (merged div + linear Coriolis) match oracles."""
    mesh, z, st = _make_mpas_setup(nlev=5, coastal=True, partial_cells=False)
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    wet = st.land_mask.data
    em = wet[c1] * wet[c2]
    cfg_expl = MPASOceanConfig(use_conservation_fixer=False, barotropic_solver="explicit_substep", n_barotropic_substeps=6)
    h_k = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg_expl.min_water_column_m)
    h_e = 0.5 * (h_k[c1] + h_k[c2])
    w_3d_ref = coriolis_pair_weights(h_e, mesh, min_rule=False, depth_sum=True)

    # Explicit: default optimized path vs explicit 3-D weights + band_capacity path
    eta_e_opt, u_e_opt, Hu_e_opt = barotropic_substeps_mpas(st, mesh, z, cfg_expl, 40.0, 6)
    cfg_expl_band = cfg_expl._replace(land_fill_band_capacity=mesh.nCells)
    eta_e_ref, u_e_ref, Hu_e_ref = barotropic_substeps_mpas(st, mesh, z, cfg_expl_band, 40.0, 6, coriolis_weights=w_3d_ref)
    np.testing.assert_allclose(np.asarray(eta_e_opt), np.asarray(eta_e_ref), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(u_e_opt), np.asarray(u_e_ref), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(Hu_e_opt), np.asarray(Hu_e_ref), rtol=1e-13, atol=1e-12)

    # Implicit: compare merged single-divergence RHS + centred_coriolis_linear vs independent 2-divergence RHS + centred_coriolis
    cfg_impl = MPASOceanConfig(use_conservation_fixer=False, barotropic_solver="implicit_cn")
    eta_i_opt, u_i_opt, Hu_i_opt = barotropic_implicit_mpas(st, mesh, z, cfg_impl, 600.0)
    eta_i_w3, u_i_w3, Hu_i_w3 = barotropic_implicit_mpas(st, mesh, z, cfg_impl, 600.0, coriolis_weights=w_3d_ref)
    np.testing.assert_allclose(np.asarray(eta_i_opt), np.asarray(eta_i_w3), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(u_i_opt), np.asarray(u_i_w3), rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(np.asarray(Hu_i_opt), np.asarray(Hu_i_w3), rtol=1e-13, atol=1e-12)

    # Verify the PRODUCTION implicit solution eta_i_opt satisfies the independent unmerged 2-divergence
    # Helmholtz equation: (I - coeff * div(H_e * grad(fill(.)))) eta_i_opt == rhs_two_div!
    H_cell = jnp.maximum(st.eta.data + st.H_bathy.data, cfg_impl.min_water_column_m)
    H_e = 0.5 * (H_cell[c1] + H_cell[c2])
    u_bar = jnp.sum(st.u.data * h_e, axis=1) / jnp.maximum(jnp.sum(h_e, axis=1), cfg_impl.min_water_column_m) * em
    eta_f = fill_land_cells_mpas(st.eta.data, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell)
    grad_eta = gradient_edge(eta_f, mesh)
    dt = 600.0
    th_u, th_e = cfg_impl.barotropic_implicit_theta_pgf, cfg_impl.barotropic_implicit_theta_eta
    u_pred_ref = centred_coriolis((u_bar - dt * cfg_impl.g * grad_eta) * em, u_bar, dt, lambda u: apply_edge_weights(w_3d_ref, u, mesh), em)
    u_avg = ((1.0 - th_e) * u_bar + th_e * u_pred_ref) * em
    coeff = dt * dt * th_u * th_e * cfg_impl.g
    div_hu = divergence_cell(H_e * u_avg * em, mesh) * wet
    div_ge = divergence_cell(H_e * grad_eta * em, mesh) * wet
    rhs_two_div = (st.eta.data - dt * div_hu - coeff * div_ge) * wet

    # Production Helmholtz LHS (I - coeff * div(H_e * grad(fill(.)))) eta_new == rhs_two_div
    eta_sol_f = fill_land_cells_mpas(eta_i_opt, wet, c1, c2, mesh.edgesOnCell, mesh.nEdgesOnCell)
    lhs_prod = (eta_i_opt - coeff * divergence_cell(H_e * gradient_edge(eta_sol_f, mesh) * em, mesh) * wet) * wet
    rel_res = float(jnp.linalg.norm(lhs_prod - rhs_two_div) / jnp.linalg.norm(rhs_two_div))
    assert rel_res < 1e-8, f"Production implicit solution failed unmerged 2-div Helmholtz residual: {rel_res}"

    # Planted sign defect on coeff * div(H_e * grad_eta): must strongly fail residual check
    rhs_wrong_sign = (st.eta.data - dt * div_hu + coeff * div_ge) * wet
    rel_res_wrong = float(jnp.linalg.norm(lhs_prod - rhs_wrong_sign) / jnp.linalg.norm(rhs_two_div))
    assert rel_res_wrong > 1e-2


# ---------------------------------------------------------------------------
# 9. End-to-end conservation & AD vs FD (Cubed-Sphere & MPAS)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("partial_cells", [False, True])
def test_cs_full_step_conservation_and_ad(partial_cells):
    """End-to-end OceanModel.step conserves volume/heat/salt (fixers OFF) and AD matches FD."""
    grid, z, cfg, model, st = _make_cs_setup(n=8, nlev=4, coastal=True, partial_cells=partial_cells)
    out = model.step(st, 120.0)
    wet = st.land_mask.data
    area = grid.area * wet
    h0 = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    h1 = compute_layer_thickness(out.eta.data, out.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    vol0 = float(jnp.sum(jnp.sum(h0, axis=-1) * area))
    vol1 = float(jnp.sum(jnp.sum(h1, axis=-1) * area))
    salt0 = float(jnp.sum(jnp.sum(h0 * st.S.data, axis=-1) * area))
    salt1 = float(jnp.sum(jnp.sum(h1 * out.S.data, axis=-1) * area))
    assert abs(vol1 - vol0) / abs(vol0) < 1e-12
    assert abs(salt1 - salt0) / abs(salt0) < 1e-12

    # RULE 0 total-energy closure (Young 2010 Boussinesq E = M + rho_0 c_sw (T + heat_residual))
    from scripts.matrix.conservation_probes import _ocean_diags_fn, _ocean_total_energy_fn
    e_fn = _ocean_total_energy_fn(cfg, z, grid_type="cubed_sphere", grid=grid)
    diags = _ocean_diags_fn(st, z, grid.area, e_fn, cfg.rho_0)
    _, (E0, _, _) = diags(st)
    _, (E1, _, _) = diags(out)
    assert abs(float(E1) - float(E0)) / abs(float(E0)) < 1e-10

    if not partial_cells:
        rng = np.random.default_rng(44)
        @jax.jit
        def loss(T_in, eta_in):
            o = model.step(st._replace(T=st.T.replace(data=T_in), eta=st.eta.replace(data=eta_in)), 120.0)
            return jnp.sum(o.T.data ** 2) + jnp.sum(o.eta.data ** 2) + jnp.sum(o.u.data ** 2)
        gT, gE = jax.jit(jax.grad(loss, argnums=(0, 1)))(st.T.data, st.eta.data)
        assert bool(jnp.all(jnp.isfinite(gT))) and bool(jnp.all(jnp.isfinite(gE)))
        dT = jnp.asarray(rng.standard_normal(st.T.data.shape)) * wet[..., None]
        dE = jnp.asarray(rng.standard_normal(st.eta.data.shape)) * wet
        eps = 1e-6
        fd = (float(loss(st.T.data + eps * dT, st.eta.data + eps * dE))
              - float(loss(st.T.data - eps * dT, st.eta.data - eps * dE))) / (2 * eps)
        ad = float(jnp.sum(gT * dT) + jnp.sum(gE * dE))
        np.testing.assert_allclose(ad, fd, rtol=1e-4, atol=1e-7)


def test_mpas_batched_step9_divergence_limiter_mixing_and_upwind(monkeypatch):
    """Independently verify Step 9 packed 4-channel (T,S,T_cen_diff,S_cen_diff) identity, constant-S, varying-S & upwind."""
    import legoesm.ocean.dynamics.ocean_model_mpas as om_mpas

    mesh, z, st_var = _make_mpas_setup(nlev=4, coastal=True, partial_cells=False)
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    wet = st_var.land_mask.data
    wet_bool = np.asarray(wet) > 0.5
    # Constant-S state verifies ch1==35*mass_flux, ch3==0, and catches T/S channel swaps;
    # spatially varying-S state verifies nonzero ch3 and catches salinity-only mixing omission.
    st_const_s = st_var._replace(S=st_var.S.replace(data=jnp.full_like(st_var.S.data, 35.0) * wet[:, None]))

    for adv in ("tvd", "upwind"):
        # Disable intervening implicit/explicit tracer mixing so the stacked land fill captured
        # before advection equals the exact (T_pre, S_pre) entering Step 9.
        cfg_fh = MPASOceanConfig(
            use_conservation_fixer=False,
            barotropic_solver="implicit_cn",
            implicit_vertical_mixing=False,
            K_v=0.0,
            K_h=0.0,
            frictional_heating=True,
            tracer_advection=adv,
        )
        orig_fill = om_mpas.fill_land_cells_mpas
        orig_div3d = om_mpas.divergence_cell_3d

        for mode, st in (("const_S", st_const_s), ("varying_S", st_var)):
            m_fh = MPASOceanModel(mesh, z, cfg_fh)
            pre_ts = []
            mass_flux_cap = []
            packed_cap = []

            def _spy_fill(field, *args, _pre=pre_ts, **kwargs):
                out = orig_fill(field, *args, **kwargs)
                if field.ndim == 3 and field.shape[-1] == 2:
                    _pre.append(out)
                return out

            def _spy_div3d(flux, m, _mf=mass_flux_cap, _pk=packed_cap):
                out = orig_div3d(flux, m)
                if flux.shape[1] == 4:
                    _mf.append(flux)
                elif flux.shape[1] == 4 * 4:
                    _pk.append((flux, out))
                return out

            monkeypatch.setattr(om_mpas, "fill_land_cells_mpas", _spy_fill)
            monkeypatch.setattr(om_mpas, "divergence_cell_3d", _spy_div3d)
            out_fh = m_fh._step_impl(st, 240.0)
            monkeypatch.setattr(om_mpas, "fill_land_cells_mpas", orig_fill)
            monkeypatch.setattr(om_mpas, "divergence_cell_3d", orig_div3d)

            assert len(pre_ts) >= 1 and len(mass_flux_cap) >= 1 and len(packed_cap) == 1
            T_pre, S_pre = pre_ts[-1][..., 0], pre_ts[-1][..., 1]
            mass_flux = mass_flux_cap[-1]
            packed_flux, packed_div = packed_cap[0]
            flux_4 = packed_flux.reshape(mesh.nEdges, 4, 4)
            div_4 = packed_div.reshape(mesh.nCells, 4, 4)

            # Independently build all 4 reference fluxes from (T_pre, S_pre, mass_flux)
            if adv == "tvd":
                lim = resolve_tvd_limiter("tvd")
                T_edge_ref = tvd_tracer_to_edges(
                    T_pre, mass_flux, mesh, m_fh._upup_pos, m_fh._upup_neg,
                    cell_active=wet[:, None], limiter_fn=lim,
                )
                S_edge_ref = tvd_tracer_to_edges(
                    S_pre, mass_flux, mesh, m_fh._upup_pos, m_fh._upup_neg,
                    cell_active=wet[:, None], limiter_fn=lim,
                )
            else:
                T_edge_ref = jnp.where(mass_flux > 0, T_pre[c1], T_pre[c2])
                S_edge_ref = jnp.where(mass_flux > 0, S_pre[c1], S_pre[c2])

            f_refs = [
                mass_flux * T_edge_ref,
                mass_flux * S_edge_ref,
                mass_flux * (0.5 * (T_pre[c1] + T_pre[c2]) - T_edge_ref),
                mass_flux * (0.5 * (S_pre[c1] + S_pre[c2]) - S_edge_ref),
            ]
            for ch, f_ref in enumerate(f_refs):
                np.testing.assert_allclose(np.asarray(flux_4[..., ch]), np.asarray(f_ref), rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(
                    np.asarray(div_4[..., ch]), np.asarray(orig_div3d(f_ref, mesh)), rtol=1e-13, atol=1e-13,
                )

            # Algebraic centred-flux identities: ch0 + ch2 == centred T flux; ch1 + ch3 == centred S flux
            np.testing.assert_allclose(
                np.asarray(flux_4[..., 0] + flux_4[..., 2]),
                np.asarray(mass_flux * 0.5 * (T_pre[c1] + T_pre[c2])), rtol=1e-13, atol=1e-13,
            )
            np.testing.assert_allclose(
                np.asarray(flux_4[..., 1] + flux_4[..., 3]),
                np.asarray(mass_flux * 0.5 * (S_pre[c1] + S_pre[c2])), rtol=1e-13, atol=1e-13,
            )
            assert float(jnp.max(jnp.abs(flux_4[..., 2]))) > 1e-4

            if mode == "const_S":
                np.testing.assert_allclose(np.asarray(flux_4[..., 1]), np.asarray(35.0 * mass_flux), rtol=1e-13, atol=1e-13)
                assert float(jnp.max(jnp.abs(flux_4[..., 3]))) < 1e-12
                np.testing.assert_allclose(np.asarray(out_fh.S.data)[wet_bool], 35.0, rtol=1e-12, atol=1e-12)

                # Planted production defect 1: swapping T and S channels (0 <-> 1) destroys constant S = 35
                def _swap_ts_div3d(flux, m):
                    out = orig_div3d(flux, m)
                    if flux.shape[1] == 4 * 4:
                        d4 = out.reshape(mesh.nCells, 4, 4)
                        d4 = jnp.stack([d4[..., 1], d4[..., 0], d4[..., 2], d4[..., 3]], axis=-1)
                        return d4.reshape(out.shape)
                    return out

                monkeypatch.setattr(om_mpas, "divergence_cell_3d", _swap_ts_div3d)
                out_swap = MPASOceanModel(mesh, z, cfg_fh)._step_impl(st, 240.0)
                assert float(jnp.max(jnp.abs(np.asarray(out_swap.S.data)[wet_bool] - 35.0))) > 1e-3
                monkeypatch.setattr(om_mpas, "divergence_cell_3d", orig_div3d)
            else:
                # Spatially varying S: channel 3 (S_cen_diff) is genuinely nonzero
                assert float(jnp.max(jnp.abs(flux_4[..., 3]))) > 1e-5

                # Planted production defect 2: zeroing ONLY the salinity limiter-mixing channel (ch 3)
                # alters frictional heating and therefore changes out.T locally
                def _zero_s_mix_div3d(flux, m):
                    out = orig_div3d(flux, m)
                    if flux.shape[1] == 4 * 4:
                        d4 = out.reshape(mesh.nCells, 4, 4).at[..., 3].set(0.0)
                        return d4.reshape(out.shape)
                    return out

                monkeypatch.setattr(om_mpas, "divergence_cell_3d", _zero_s_mix_div3d)
                out_no_smix = MPASOceanModel(mesh, z, cfg_fh)._step_impl(st, 240.0)
                assert float(jnp.max(jnp.abs(out_fh.T.data - out_no_smix.T.data))) > 1e-11

                # Planted production defect 3: zeroing temperature limiter-mixing channel (ch 2) alters out.T
                def _zero_t_mix_div3d(flux, m):
                    out = orig_div3d(flux, m)
                    if flux.shape[1] == 4 * 4:
                        d4 = out.reshape(mesh.nCells, 4, 4).at[..., 2].set(0.0)
                        return d4.reshape(out.shape)
                    return out

                monkeypatch.setattr(om_mpas, "divergence_cell_3d", _zero_t_mix_div3d)
                out_no_tmix = MPASOceanModel(mesh, z, cfg_fh)._step_impl(st, 240.0)
                assert float(jnp.max(jnp.abs(out_fh.T.data - out_no_tmix.T.data))) > 1e-10
                monkeypatch.setattr(om_mpas, "divergence_cell_3d", orig_div3d)


@pytest.mark.parametrize("solver", ["explicit_substep", "implicit_cn"])
@pytest.mark.parametrize("frictional_heating", [True, False])
@pytest.mark.parametrize("partial_cells", [False, True])
def test_mpas_full_step_conservation_and_ad(solver, frictional_heating, partial_cells):
    """End-to-end MPASOceanModel.step conserves volume/salt (fixers OFF), handles heating & AD."""
    mesh, z, st = _make_mpas_setup(nlev=4, coastal=True, partial_cells=partial_cells)
    cfg = MPASOceanConfig(
        use_conservation_fixer=False,
        barotropic_solver=solver,
        n_barotropic_substeps=6,
        implicit_vertical_mixing=True,
        frictional_heating=frictional_heating,
    )
    model = MPASOceanModel(mesh, z, cfg)
    out = model.step(st, 240.0)
    wet = st.land_mask.data
    area = mesh.areaCell * wet
    h0 = compute_layer_thickness(st.eta.data, st.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    h1 = compute_layer_thickness(out.eta.data, out.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    vol0 = float(jnp.sum(jnp.sum(h0, axis=-1) * area))
    vol1 = float(jnp.sum(jnp.sum(h1, axis=-1) * area))
    heat0 = float(jnp.sum(jnp.sum(h0 * st.T.data, axis=-1) * area))
    heat1 = float(jnp.sum(jnp.sum(h1 * out.T.data, axis=-1) * area))
    salt0 = float(jnp.sum(jnp.sum(h0 * st.S.data, axis=-1) * area))
    salt1 = float(jnp.sum(jnp.sum(h1 * out.S.data, axis=-1) * area))
    assert abs(vol1 - vol0) / abs(vol0) < 1e-11
    if not frictional_heating:
        assert abs(heat1 - heat0) / abs(heat0) < 1e-11
    else:
        # RULE 0 total-energy closure (Young 2010 Boussinesq E = M + rho_0 c_sw (T + heat_residual))
        from scripts.matrix.conservation_probes import _ocean_diags_fn, _ocean_total_energy_fn
        e_fn = _ocean_total_energy_fn(cfg, z, grid_type="mpas", grid=mesh)
        diags = _ocean_diags_fn(st, z, mesh.areaCell, e_fn, cfg.rho_0)
        _, (E0, _, _) = diags(st)
        _, (E1, _, _) = diags(out)
        assert abs(float(E1) - float(E0)) / abs(float(E0)) < 5e-10
    assert abs(salt1 - salt0) / abs(salt0) < 1e-11

    if not partial_cells and frictional_heating:
        rng = np.random.default_rng(88)
        @jax.jit
        def loss(T_in, eta_in):
            o = model.step(st._replace(T=st.T.replace(data=T_in), eta=st.eta.replace(data=eta_in)), 240.0)
            return jnp.sum(o.T.data ** 2) + jnp.sum(o.eta.data ** 2) + jnp.sum(o.u.data ** 2)
        gT, gE = jax.jit(jax.grad(loss, argnums=(0, 1)))(st.T.data, st.eta.data)
        assert bool(jnp.all(jnp.isfinite(gT))) and bool(jnp.all(jnp.isfinite(gE)))
        dT = jnp.asarray(rng.standard_normal(st.T.data.shape)) * wet[:, None]
        dE = jnp.asarray(rng.standard_normal(st.eta.data.shape)) * wet
        eps = 1e-6
        fd = (float(loss(st.T.data + eps * dT, st.eta.data + eps * dE))
              - float(loss(st.T.data - eps * dT, st.eta.data - eps * dE))) / (2 * eps)
        ad = float(jnp.sum(gT * dT) + jnp.sum(gE * dE))
        np.testing.assert_allclose(ad, fd, rtol=1e-4, atol=1e-7)


# ---------------------------------------------------------------------------
# 10. GPU fp32 cuSPARSE dispatch spy, legacy parity, column sums, remainders & VJP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("partial_cells", [False, True])
def test_mpas_gpu_fp32_cusparse_spy_and_parity(monkeypatch, partial_cells):
    """On GPU fp32, MPASOceanModel.step dispatches u & (T,S) through cuSPARSE gtsv2 and matches Thomas."""
    if jax.default_backend() != "gpu":
        pytest.skip("GPU cuSPARSE dispatch test requires GPU backend")

    monkeypatch.delenv("LEGOESM_TRIDIAG", raising=False)
    from legoesm.ocean import tracer_remainder

    mesh64, z64, st64 = _make_mpas_setup(nlev=5, coastal=True, partial_cells=partial_cells)
    mesh32 = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        mesh64,
    )
    st32 = tracer_remainder.seeded(jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x,
        st64,
    ))
    with _run_policy("fp32"):
        z_base32 = create_ocean_z_star(5, H_max=4000.0)
        z32 = create_partial_cell_coordinate(z_base32, st32.H_bathy.data) if partial_cells else z_base32
        cfg = MPASOceanConfig(
            use_conservation_fixer=False,
            barotropic_solver="implicit_cn",
            implicit_vertical_mixing=True,
        )
        model = MPASOceanModel(mesh32, z32, cfg)

        calls = []
        orig_tridiag = jax.lax.linalg.tridiagonal_solve
        def spy_tridiag(*args, **kwargs):
            calls.append(tuple(args[0].shape))
            return orig_tridiag(*args, **kwargs)

        monkeypatch.setattr(jax.lax.linalg, "tridiagonal_solve", spy_tridiag)
        out_fast = model.step(st32, 300.0)
        fast_calls = list(calls)

        # Clear spy before legacy run and confirm legacy path never invokes tridiagonal_solve
        calls.clear()
        monkeypatch.setenv("LEGOESM_TRIDIAG", "legacy")
        model_ref = MPASOceanModel(mesh32, z32, cfg)
        out_ref = model_ref.step(st32, 300.0)
        assert len(calls) == 0, f"Legacy tridiag unexpectedly invoked tridiagonal_solve: {calls}"

        # Verify expected GPU cuSPARSE shapes for BOTH (T, S) pair and u
        assert (2 * mesh32.nCells, 5) in fast_calls, f"Missing (T,S) cuSPARSE call in {fast_calls}"
        assert (mesh32.nEdges, 5) in fast_calls, f"Missing u cuSPARSE call in {fast_calls}"

        # Full-step field & remainder sanity between cuSPARSE and legacy Thomas
        np.testing.assert_allclose(np.asarray(out_fast.T.data), np.asarray(out_ref.T.data), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_fast.S.data), np.asarray(out_ref.S.data), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_fast.u.data), np.asarray(out_ref.u.data), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(out_fast.eta.data), np.asarray(out_ref.eta.data), rtol=1e-5, atol=1e-5)
        T_lo_f, S_lo_f = tracer_remainder.remainders(out_fast)
        T_lo_r, S_lo_r = tracer_remainder.remainders(out_ref)
        assert T_lo_f is not None and S_lo_f is not None and T_lo_r is not None and S_lo_r is not None
        assert float(jnp.max(jnp.abs(T_lo_f))) > 1e-7
        assert float(jnp.max(jnp.abs(S_lo_f))) > 1e-7

        # Direct zero-boundary-flux column conservation & low-word Knuth compensation on GPU fp32 cuSPARSE
        from legoesm.ocean.dynamics.mpas_partial_cell_helpers import min_cell_to_edge
        from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
            implicit_vertical_change_pair,
            implicit_vertical_solve_gpu_f32_batch,
        )
        monkeypatch.delenv("LEGOESM_TRIDIAG", raising=False)
        c1, c2 = mesh32.cellsOnEdge[0], mesh32.cellsOnEdge[1]
        h0 = compute_layer_thickness(st32.eta.data, st32.H_bathy.data, z32, min_water_column_m=cfg.min_water_column_m)
        h0_safe = jnp.where(h0 > 0, h0, jnp.float32(1.0))
        dz_h0 = jnp.maximum(0.5 * (h0[:, :-1] + h0[:, 1:]), jnp.float32(1e-3))
        if_act_c = (h0[:, :-1] > 0) & (h0[:, 1:] > 0)
        # Strong diffusivity (K_v = 1.0, A_v = 1.0) so vertical exchange is large on every wet column
        K_v = jnp.where(if_act_c, jnp.float32(1.0), jnp.float32(0.0)) * st32.land_mask.data[:, None]
        dT_v, dS_v = implicit_vertical_change_pair(st32.T.data, st32.S.data, K_v, h0_safe, dz_h0, 300.0)

        # Low-word compensated precision test: tracer_remainder.add on cuSPARSE (dT_v, dS_v)
        # must preserve float64(q + q_lo_old + dq) to 1e-12; zeroed, halved, or sign-flipped low words FAIL.
        for q0, dq_v, lo_seed in (
            (st32.T.data, dT_v, jnp.full_like(st32.T.data, 1.25e-7)),
            (st32.S.data, dS_v, jnp.full_like(st32.S.data, -2.5e-7)),
        ):
            q_hi, q_lo = tracer_remainder.add(q0, dq_v, lo_seed)
            exact_64 = q0.astype(jnp.float64) + lo_seed.astype(jnp.float64) + dq_v.astype(jnp.float64)
            recon_64 = q_hi.astype(jnp.float64) + q_lo.astype(jnp.float64)
            np.testing.assert_allclose(np.asarray(recon_64), np.asarray(exact_64), rtol=1e-12, atol=1e-12)
            # Planted low-word defects must all fail the same acceptance threshold (> 1e-7 >> 1e-12)
            assert float(jnp.max(jnp.abs(q_hi.astype(jnp.float64) - exact_64))) > 1e-7
            assert float(jnp.max(jnp.abs((q_hi.astype(jnp.float64) - q_lo.astype(jnp.float64)) - exact_64))) > 1e-7
            assert float(jnp.max(jnp.abs((q_hi.astype(jnp.float64) + 0.5 * q_lo.astype(jnp.float64)) - exact_64))) > 5e-8

        # Per-column exchange-normalized conservation in fp64 for T, S, and u + planted unbalanced interface defect.
        # Derive column/edge eligibility purely from inputs (wet mask + active interfaces + nonzero vertical gradient)
        # so suppressed solver output cannot silently drop a column from the check.
        h0_64 = h0.astype(jnp.float64)
        wet_c_np = np.asarray(st32.land_mask.data) > 0.5
        if_act_c_np = np.asarray(if_act_c)
        for q0, dq_v in ((st32.T.data, dT_v), (st32.S.data, dS_v)):
            q0_diff = np.abs(np.diff(np.asarray(q0), axis=-1)) * if_act_c_np
            eligible_cols = wet_c_np & (np.max(q0_diff, axis=-1) > 1e-3)
            assert int(np.sum(eligible_cols)) > 10
            dq_64 = dq_v.astype(jnp.float64)
            col_res = np.asarray(jnp.abs(jnp.sum(h0_64 * dq_64, axis=-1)))
            col_exch = np.asarray(jnp.sum(h0_64 * jnp.abs(dq_64), axis=-1))
            assert np.all(np.isfinite(col_exch[eligible_cols])) and float(np.min(col_exch[eligible_cols])) > 1e-4
            rel_err = col_res[eligible_cols] / col_exch[eligible_cols]
            assert float(np.max(rel_err)) < 5e-5
            # Planted unbalanced interface flux (drop 10% of top-layer exchange) fails per-column check
            dq_bad = dq_64.at[:, 0].set(dq_64[:, 0] * 0.9)
            rel_bad = np.asarray(jnp.abs(jnp.sum(h0_64 * dq_bad, axis=-1)))[eligible_cols] / col_exch[eligible_cols]
            assert float(np.max(rel_bad)) > 1e-2

        he0 = min_cell_to_edge(h0, mesh32) if partial_cells else 0.5 * (h0[c1] + h0[c2])
        he0_safe = jnp.where(he0 > 0, he0, jnp.float32(1.0))
        dze0 = jnp.maximum(0.5 * (he0[:, :-1] + he0[:, 1:]), jnp.float32(1e-3))
        if_act_e = (he0[:, :-1] > 0) & (he0[:, 1:] > 0)
        em32 = (st32.land_mask.data[c1] * st32.land_mask.data[c2])[:, None]
        A_v = jnp.where(if_act_e, jnp.float32(1.0), jnp.float32(0.0)) * em32
        (u_vmix,) = implicit_vertical_solve_gpu_f32_batch([
            (st32.u.data, A_v, he0_safe, dze0, 300.0, jnp.asarray(0.0, dtype=jnp.float32), False),
        ])
        du_64 = (u_vmix - st32.u.data).astype(jnp.float64)
        he0_64 = he0.astype(jnp.float64)
        u_diff_in = np.abs(np.diff(np.asarray(st32.u.data), axis=-1)) * np.asarray(if_act_e)
        eligible_edges = (np.asarray(em32[:, 0]) > 0.5) & (np.max(u_diff_in, axis=-1) > 1e-3)
        assert int(np.sum(eligible_edges)) > 10
        u_res = np.asarray(jnp.abs(jnp.sum(he0_64 * du_64, axis=-1)))
        u_exch = np.asarray(jnp.sum(he0_64 * jnp.abs(du_64), axis=-1))
        assert np.all(np.isfinite(u_exch[eligible_edges])) and float(np.min(u_exch[eligible_edges])) > 1e-4
        assert float(np.max(u_res[eligible_edges] / u_exch[eligible_edges])) < 2e-4
        du_bad = du_64.at[:, 0].set(du_64[:, 0] * 0.9)
        u_bad = np.asarray(jnp.abs(jnp.sum(he0_64 * du_bad, axis=-1)))[eligible_edges] / u_exch[eligible_edges]
        assert float(np.max(u_bad)) > 1e-2

        # Column-integral parity for h*T, h*S, h*u across full step
        h_f = compute_layer_thickness(out_fast.eta.data, out_fast.H_bathy.data, z32, min_water_column_m=cfg.min_water_column_m)
        h_r = compute_layer_thickness(out_ref.eta.data, out_ref.H_bathy.data, z32, min_water_column_m=cfg.min_water_column_m)
        np.testing.assert_allclose(np.asarray(jnp.sum(h_f * out_fast.T.data, axis=-1)), np.asarray(jnp.sum(h_r * out_ref.T.data, axis=-1)), rtol=1e-5, atol=1e-3)
        np.testing.assert_allclose(np.asarray(jnp.sum(h_f * out_fast.S.data, axis=-1)), np.asarray(jnp.sum(h_r * out_ref.S.data, axis=-1)), rtol=1e-5, atol=1e-3)
        he_f = min_cell_to_edge(h_f, mesh32) if partial_cells else 0.5 * (h_f[c1] + h_f[c2])
        he_r = min_cell_to_edge(h_r, mesh32) if partial_cells else 0.5 * (h_r[c1] + h_r[c2])
        np.testing.assert_allclose(np.asarray(jnp.sum(he_f * out_fast.u.data, axis=-1)), np.asarray(jnp.sum(he_r * out_ref.u.data, axis=-1)), rtol=1e-5, atol=1e-3)

        # VJP parity between cuSPARSE fast path and legacy Thomas
        monkeypatch.delenv("LEGOESM_TRIDIAG", raising=False)
        def _loss(m, u_in, T_in):
            o = m.step(st32._replace(u=st32.u.replace(data=u_in), T=st32.T.replace(data=T_in)), 300.0)
            return jnp.sum(o.u.data ** 2) + jnp.sum(o.T.data ** 2)
        gu_f, gT_f = jax.grad(lambda u, t: _loss(model, u, t), argnums=(0, 1))(st32.u.data, st32.T.data)
        monkeypatch.setenv("LEGOESM_TRIDIAG", "legacy")
        gu_r, gT_r = jax.grad(lambda u, t: _loss(model_ref, u, t), argnums=(0, 1))(st32.u.data, st32.T.data)
        for g in (gu_f, gT_f, gu_r, gT_r):
            assert bool(jnp.all(jnp.isfinite(g))), "Nonfinite gradient in GPU fp32 vertical-mixing VJP"
        np.testing.assert_allclose(np.asarray(gu_f), np.asarray(gu_r), rtol=1e-4, atol=1e-4, equal_nan=False)
        np.testing.assert_allclose(np.asarray(gT_f), np.asarray(gT_r), rtol=1e-4, atol=1e-4, equal_nan=False)
