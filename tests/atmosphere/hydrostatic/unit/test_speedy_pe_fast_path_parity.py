"""Parity, precision, tracer-safety, and AD tests for SPEEDY dycore fast paths.

Pins every algebraic/batching optimization in ``speedy_pe.py`` against its
independent un-fused reference:

1. Grouped per-degree ``speedy_implicit_terms`` vs gathered ``Ainv[ls]`` einsum
   (primal + ``jax.grad``, ``complex64`` RHS dtype preservation, genuinely
   complex precomputed ``Ainv``, and ``ops.ms=None`` fallback).
2. Fused ``speedy_explicit_tendencies`` vs an independent unfused reference
   (``uv_from_vordiv_3d``, ``sh_synthesis_3d``, ``spectral_gradient_3d``,
   ``vordiv_from_uv_3d``, ``sh_analysis_3d``, ``sh_analysis``) in both fp64
   and fp32.
3. ``speedy_explicit_tendencies(..., return_nl_integrals=True)`` reusing
   ``state_nl`` winds/``p_s``/``dphis_dlon`` matches standalone ``integrals``
   and ``mountain_torque`` over nonzero topography with non-negligible torque.
4. Full-step budget closure (mass, energy, torque-adjusted angular momentum)
   and ``jax.grad`` parity through ``speedy_startup`` and
   ``speedy_leapfrog_step`` with ``closes_budgets=True`` and ``False``.
5. ``SpeedyPrimitiveEquationModel._ensure_ainv`` under ``jax.eval_shape`` /
   ``jax.jit`` (literal and traced ``dt``) never leaks tracers, and invalidates
   cached inverses when ``dt`` changes after ``reset()``.
6. Batched ``_with_mass`` with distinct nonzero-degree ``lnps`` perturbations
   and fused ``_add_physics`` with nonzero wind/temperature/mass increments
   match independent single-field references.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import (
    sh_analysis,
    sh_analysis_3d,
    sh_synthesis,
    sh_synthesis_3d,
    spectral_gradient_3d,
    uv_from_vordiv_3d,
    vordiv_from_uv_3d,
)


@pytest.fixture(autouse=True)
def _fp64_policy():
    orig_pol = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(orig_pol)


def _with_topography_and_nonzonal_lnps(state, grid, grav):
    """Attach nonzero topography and a correlated nonzonal ln(ps) wave so
    mountain torque is genuinely nonzero."""
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    phis_hat = sh_analysis(
        grid, jnp.asarray(grav * 2000.0 * np.cos(lat) ** 2 * np.sin(2 * lon)),
    ).astype(state.phis_hat.data.dtype)
    dlnps = sh_analysis(
        grid, jnp.asarray(0.03 * np.cos(lat) ** 2 * np.cos(2 * lon)),
    ).astype(state.lnps_hat.data.dtype)
    return state._replace(
        phis_hat=state.phis_hat.replace(data=phis_hat),
        lnps_hat=state.lnps_hat.replace(data=state.lnps_hat.data + dlnps),
    )


def _unfused_speedy_explicit_tendencies(state_nl, state_lin, grid, ops, cfg):
    """Independent unfused reference matching the pre-optimization algebra."""
    rgas, akap = cfg.rgas, cfg.akap
    dhs, tref = ops.dhs, ops.tref
    vor_h, div_h, T_h = (
        state_nl.vor_hat.data,
        state_nl.div_hat.data,
        state_nl.T_hat.data,
    )
    u_cos, v_cos = uv_from_vordiv_3d(grid, vor_h, div_h)
    cos3 = grid.cos_lat[:, None, None]
    u, v = u_cos / cos3, v_cos / cos3
    vor = sh_synthesis_3d(grid, vor_h)
    div = sh_synthesis_3d(grid, div_h)
    T = sh_synthesis_3d(grid, T_h)
    absvor = vor + grid.f[..., None]
    px3, py3 = spectral_gradient_3d(grid, state_nl.lnps_hat.data[:, jnp.newaxis])
    px, py = px3[..., 0], py3[..., 0]
    umean = jnp.sum(u * dhs, -1)
    vmean = jnp.sum(v * dhs, -1)
    dmean = jnp.sum(div * dhs, -1)
    psdt_g = -umean * px - vmean * py
    puv = (u - umean[..., None]) * px[..., None] + (v - vmean[..., None]) * py[..., None]
    sigdt, sigm = sp.speedy_sigma_dot(dhs, puv, div, dmean)
    Tp = T - tref
    utend = (
        v * absvor
        - Tp * rgas * px[..., None]
        - sp._layer_sum(sp._half_level_terms(sigdt, u), dhs)
    )
    vtend = (
        -u * absvor
        - Tp * rgas * py[..., None]
        - sp._layer_sum(sp._half_level_terms(sigdt, v), dhs)
    )
    temp = (
        sp._half_level_terms(sigdt, Tp)
        + sp._half_level_terms(sigm, jnp.broadcast_to(tref, Tp.shape))
    )
    fsgr = akap / (2.0 * ops.fsg)
    ttend = (
        Tp * div
        - sp._layer_sum(temp, dhs)
        + fsgr * Tp * (sigdt[..., 1:] + sigdt[..., :-1])
        + fsgr * tref * (sigm[..., 1:] + sigm[..., :-1])
        + akap * (T * puv - Tp * dmean[..., None])
    )
    vordt, divdt = vordiv_from_uv_3d(grid, utend, vtend)
    divdt = divdt - grid.lap[:, None] * sh_analysis_3d(grid, 0.5 * (u * u + v * v))
    _, flux_div = vordiv_from_uv_3d(grid, -u * Tp, -v * Tp)
    tdt = flux_div + sh_analysis_3d(grid, ttend)
    psdt = sh_analysis(grid, psdt_g)
    div_l = state_lin.div_hat.data
    psdt = psdt - jnp.einsum("nk,k->n", div_l, dhs)
    if cfg.speedy_mean_lnps_invariant:
        psdt = jnp.where(ops.ls == 0, 0.0, psdt)
    tdt = tdt + sp.speedy_linear_T_tendency(div_l, (dhs, ops.fsg, tref, akap))
    phi = sp.speedy_geopotential(
        state_lin.T_hat.data, state_lin.phis_hat.data, ops, cfg, zonal=ops.zonal,
    )
    divdt = divdt - grid.lap[:, None] * (
        phi + rgas * tref * state_lin.lnps_hat.data[:, None]
    )
    return sp._Tend(vordt, divdt, tdt, psdt)


def test_speedy_implicit_grouped_matches_gathered_and_preserves_dtypes():
    grid = sp.create_speedy_grid(21)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    ops = sp.speedy_operators(grid, sigma, cfg)
    dt = 2400.0
    Ainv = sp.speedy_implicit_matrices(ops, cfg, 2.0 * dt)

    rng = np.random.default_rng(17)
    divdt = jnp.asarray(
        1e-9 * (rng.standard_normal((grid.n_sh, 8)) + 1j * rng.standard_normal((grid.n_sh, 8))),
        dtype=jnp.complex128,
    )
    tdt = jnp.asarray(
        1e-5 * (rng.standard_normal((grid.n_sh, 8)) + 1j * rng.standard_normal((grid.n_sh, 8))),
        dtype=jnp.complex128,
    )
    psdt = jnp.asarray(
        1e-7 * (rng.standard_normal((grid.n_sh,)) + 1j * rng.standard_normal((grid.n_sh,))),
        dtype=jnp.complex128,
    )

    # Independent gathered reference (ops.ms=None uses gathered einsum directly).
    ops_ref = ops._replace(ms=None)
    got = sp.speedy_implicit_terms(divdt, tdt, psdt, ops, cfg, 2.0 * dt, Ainv=Ainv)
    ref = sp.speedy_implicit_terms(divdt, tdt, psdt, ops_ref, cfg, 2.0 * dt, Ainv=Ainv)
    for g, r in zip(got, ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-16)

    # Exact AD parity
    def obj(d, t, p, op):
        dn, tn, pn = sp.speedy_implicit_terms(d, t, p, op, cfg, 2.0 * dt, Ainv=Ainv)
        return (
            jnp.sum(jnp.abs(dn) ** 2)
            + jnp.sum(jnp.abs(tn) ** 2)
            + jnp.sum(jnp.abs(pn) ** 2)
        )

    g_fast = jax.grad(obj, argnums=(0, 1, 2))(divdt, tdt, psdt, ops)
    g_ref = jax.grad(obj, argnums=(0, 1, 2))(divdt, tdt, psdt, ops_ref)
    for gf, gr in zip(g_fast, g_ref):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-12, atol=1e-16)

    # complex64 RHS with float64 Ainv must preserve complex64 (matches gathered path).
    d64_c = divdt.astype(jnp.complex64)
    out_c64 = sp._solve_speedy_grouped(Ainv, d64_c, ops.ls, ops.ms)
    ref_c64 = sp._solve_speedy_grouped(Ainv, d64_c, ops.ls, None)
    assert out_c64.dtype == jnp.complex64
    np.testing.assert_allclose(np.asarray(out_c64), np.asarray(ref_c64), rtol=1e-6, atol=1e-14)

    # Genuinely complex precomputed Ainv must match independent gathered einsum.
    Ainv_cplx = Ainv.astype(jnp.complex128) * (1.0 + 0.25j)
    out_ca = sp._solve_speedy_grouped(Ainv_cplx, divdt, ops.ls, ops.ms)
    ref_ca = jnp.einsum("nik,nk->ni", Ainv_cplx[ops.ls], divdt)
    np.testing.assert_allclose(np.asarray(out_ca), np.asarray(ref_ca), rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize("use_fp32", [False, True])
def test_speedy_explicit_fused_matches_unfused_reference(use_fp32):
    if use_fp32:
        set_policy(PrecisionPolicy.fp32())
    grid = sp.create_speedy_grid(21)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    ops = sp.speedy_operators(grid, sigma, cfg)
    state_nl = _with_topography_and_nonzonal_lnps(
        baroclinic_wave_init_spectral(grid, sigma), grid, cfg.grav,
    )
    state_lin = state_nl._replace(
        vor_hat=state_nl.vor_hat.replace(data=state_nl.vor_hat.data * 0.98),
        T_hat=state_nl.T_hat.replace(data=state_nl.T_hat.data * 0.999),
    )

    got = sp.speedy_explicit_tendencies(state_nl, state_lin, grid, ops, cfg)
    ref = _unfused_speedy_explicit_tendencies(state_nl, state_lin, grid, ops, cfg)
    rtol = 1e-5 if use_fp32 else 1e-13
    atol = 1e-10 if use_fp32 else 1e-16
    for g, r in zip(got, ref):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=rtol, atol=atol)


def test_speedy_explicit_nl_integrals_match_standalone_over_topography():
    grid = sp.create_speedy_grid(21)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    ops = sp.speedy_operators(grid, sigma, cfg)
    state = _with_topography_and_nonzonal_lnps(
        baroclinic_wave_init_spectral(grid, sigma), grid, cfg.grav,
    )

    tend_only = sp.speedy_explicit_tendencies(state, state, grid, ops, cfg)
    tend_with, nl_info = sp.speedy_explicit_tendencies(
        state, state, grid, ops, cfg, return_nl_integrals=True,
    )
    assert nl_info is not None
    for a, b in zip(tend_only, tend_with):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-15)

    tots_got, (ps_got, dphis_got) = nl_info
    tots_ref = pe.integrals(state, grid, sigma, cfg.rgas / cfg.akap)
    for g, r in zip(tots_got, tots_ref):
        np.testing.assert_allclose(float(g), float(r), rtol=1e-13, atol=1e-12)

    tq_got = pe.mountain_torque(state.phis_hat.data, ps_got, grid, dphis_dlon=dphis_got)
    tq_ref = pe.mountain_torque(state.phis_hat.data, sp._surface_pressure(state, grid), grid)
    # Nonzero topography + correlated nonzonal ps must yield a genuinely nonzero torque.
    assert abs(float(tq_ref)) > 1e18
    np.testing.assert_allclose(float(tq_got), float(tq_ref), rtol=1e-13, atol=1e-6)


def test_speedy_full_step_budget_closure_and_ad_parity():
    """Verify mass, energy, torque-adjusted angular momentum, and jax.grad
    through startup + leapfrog with closes_budgets=True over topography."""
    grid = sp.create_speedy_grid(15)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig(conserve_energy_and_momentum=True)
    ops = sp.speedy_operators(grid, sigma, cfg)
    ops_ref = ops._replace(ms=None)
    state = _with_topography_and_nonzonal_lnps(
        baroclinic_wave_init_spectral(grid, sigma), grid, cfg.grav,
    )
    dt = 1800.0
    c_p = cfg.rgas / cfg.akap

    # Startup + leapfrog budget closure check against standalone integrals & torque.
    carry1 = sp.speedy_startup(state, grid, sigma, ops, cfg, dt)
    carry2 = sp.speedy_leapfrog_step(carry1, grid, sigma, ops, cfg, dt)

    M0, E0, L0 = pe.integrals(state, grid, sigma, c_p)
    M1, E1, L1 = pe.integrals(carry1.curr, grid, sigma, c_p)
    M2, E2, L2 = pe.integrals(carry2.curr, grid, sigma, c_p)
    np.testing.assert_allclose(float(M1), float(M0), rtol=1e-13, atol=1e-10)
    np.testing.assert_allclose(float(M2), float(M0), rtol=1e-13, atol=1e-10)
    np.testing.assert_allclose(float(E1), float(E0), rtol=1e-13, atol=1e-8)
    np.testing.assert_allclose(float(E2), float(E0), rtol=1e-13, atol=1e-8)
    # Angular momentum must change by exactly dt * trapezoidal mountain torque
    # (independently computed from the uncorrected startup / pre-filter leapfrog endpoints).
    t_half = sp.speedy_step_tendency(state, state, grid, ops, cfg, 0.5 * dt)
    half = sp._advance(state, t_half, 0.5 * dt)
    (half,) = sp._with_mass(pe.quadrature_mass(state.lnps_hat.data, grid), grid, half)
    x1_uncorr = sp._advance(state, sp.speedy_step_tendency(half, state, grid, ops, cfg, dt), dt)
    tq0 = pe.mountain_torque(state.phis_hat.data, sp._surface_pressure(state, grid), grid)
    tq1_u = pe.mountain_torque(state.phis_hat.data, sp._surface_pressure(x1_uncorr, grid), grid)
    dL1_expected = 0.5 * dt * (tq0 + tq1_u)
    assert abs(float(dL1_expected)) > 1e20
    np.testing.assert_allclose(float(L1 - L0), float(dL1_expected), rtol=1e-12, atol=1e-8)

    t_lf = sp.speedy_step_tendency(carry1.curr, carry1.prev, grid, ops, cfg, 2.0 * dt)
    arrived = sp._advance(carry1.prev, t_lf, 2.0 * dt)
    tq1 = pe.mountain_torque(state.phis_hat.data, sp._surface_pressure(carry1.curr, grid), grid)
    tq2_a = pe.mountain_torque(state.phis_hat.data, sp._surface_pressure(arrived, grid), grid)
    dL2_expected = 0.5 * dt * (tq1 + tq2_a)
    assert abs(float(dL2_expected)) > 1e20
    np.testing.assert_allclose(float(L2 - L1), float(dL2_expected), rtol=1e-12, atol=1e-8)

    # Grouped + precomputed Ainv must match ops_ref AND independent finite differences
    # (for both budgets-enabled and budgets-disabled rollouts).
    ainv_h = sp.speedy_implicit_matrices(ops, cfg, 0.5 * dt)
    ainv_f = sp.speedy_implicit_matrices(ops, cfg, dt)
    ainv_2 = sp.speedy_implicit_matrices(ops, cfg, 2.0 * dt)

    def rollout_loss(T_data, use_fast, cfg_run):
        st = state._replace(T_hat=state.T_hat.replace(data=T_data))
        op = ops if use_fast else ops_ref
        ah, af, a2 = (ainv_h, ainv_f, ainv_2) if use_fast else (None, None, None)
        c1 = sp.speedy_startup(st, grid, sigma, op, cfg_run, dt, Ainv_half=ah, Ainv_full=af)
        c2 = sp.speedy_leapfrog_step(c1, grid, sigma, op, cfg_run, dt, Ainv=a2)
        return (
            jnp.sum(jnp.abs(c2.curr.vor_hat.data) ** 2)
            + 1e-6 * jnp.sum(jnp.abs(c2.curr.T_hat.data) ** 2)
            + jnp.sum(jnp.abs(c2.curr.lnps_hat.data) ** 2)
        )

    rng = np.random.default_rng(7)
    d_real = jnp.asarray(rng.standard_normal(state.T_hat.data.shape), dtype=jnp.float64)
    eps = 1e-3
    for cfg_run in (cfg, sp.SpeedyDycoreConfig(conserve_energy_and_momentum=False)):
        l_fast, g_fast = jax.value_and_grad(rollout_loss)(state.T_hat.data, True, cfg_run)
        l_ref, g_ref = jax.value_and_grad(rollout_loss)(state.T_hat.data, False, cfg_run)
        assert np.isfinite(float(l_fast))
        assert np.all(np.isfinite(np.asarray(g_fast)))
        np.testing.assert_allclose(float(l_fast), float(l_ref), rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(np.asarray(g_fast), np.asarray(g_ref), rtol=1e-11, atol=1e-16)
        # Independent central finite-difference directional derivative check.
        # For JAX's real scalar f(z) with real perturbation dz: df = Re(<conj(g_jax), dz>) = sum(Re(g_jax) * dz).
        l_plus = float(rollout_loss(state.T_hat.data + eps * d_real, True, cfg_run))
        l_minus = float(rollout_loss(state.T_hat.data - eps * d_real, True, cfg_run))
        fd_dir = (l_plus - l_minus) / (2.0 * eps)
        ad_dir = float(jnp.sum(jnp.real(g_fast) * d_real))
        assert abs(fd_dir) > 1e-8
        np.testing.assert_allclose(ad_dir, fd_dir, rtol=1e-5, atol=1e-12)


def test_speedy_ensure_ainv_no_tracer_leak_under_eval_shape_and_dt_change():
    grid = sp.create_speedy_grid(15)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    model = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    state = baroclinic_wave_init_spectral(grid, sigma)

    # Cold cache touched inside jax.eval_shape (both literal and traced dt) and
    # jax.jit with traced dt must never store tracers or raise ConcretizationTypeError.
    jax.eval_shape(lambda s: model._ensure_ainv(1800.0), state)
    assert model._ainv_dt is None
    jax.eval_shape(model._ensure_ainv, jax.ShapeDtypeStruct((), jnp.float64))
    assert model._ainv_dt is None
    a_half_j, a_full_j, a_2dt_j = jax.jit(model._ensure_ainv)(jnp.asarray(1800.0))
    assert model._ainv_dt is None
    assert all(jnp.all(jnp.isfinite(x)) for x in (a_half_j, a_full_j, a_2dt_j))

    # Subsequent eager step + leapfrog + reset + new dt must invalidate stale inverses.
    s1 = model.step(state, 1800.0)
    s2 = model.step(s1, 1800.0)
    assert model._ainv_dt == 1800.0
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(s2))

    model.reset()
    s3 = model.step(state, 1200.0)
    s4 = model.step(s3, 1200.0)
    assert model._ainv_dt == 1200.0
    for cached, factor in (
        (model._ainv_half, 0.5),
        (model._ainv_full, 1.0),
        (model._ainv_2dt, 2.0),
    ):
        fresh = sp.speedy_implicit_matrices(model.ops, cfg, factor * 1200.0)
        np.testing.assert_allclose(np.asarray(cached), np.asarray(fresh), rtol=1e-14, atol=1e-16)
    fresh_model = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    r3 = fresh_model.step(state, 1200.0)
    r4 = fresh_model.step(r3, 1200.0)
    for got, ref in zip(jax.tree.leaves(s4), jax.tree.leaves(r4)):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=1e-15)


def test_speedy_batched_with_mass_matches_single():
    grid = sp.create_speedy_grid(15)
    sigma = sp.speedy_sigma_coordinate(8)
    s0 = baroclinic_wave_init_spectral(grid, sigma)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    dlnps = sh_analysis(grid, jnp.asarray(0.08 * np.cos(lat) ** 2 * np.cos(2 * lon)))
    s1 = s0._replace(lnps_hat=s0.lnps_hat.replace(data=s0.lnps_hat.data + dlnps))
    target = pe.quadrature_mass(s0.lnps_hat.data, grid) * 1.005

    (r0,) = sp._with_mass(target, grid, s0)
    (r1,) = sp._with_mass(target, grid, s1)
    # Distinct nonzero-degree spectral shapes must yield distinct l=0 shifts.
    assert abs(complex(r0.lnps_hat.data[0] - r1.lnps_hat.data[0])) > 1e-4

    b0, b1 = sp._with_mass(target, grid, s0, s1)
    np.testing.assert_allclose(np.asarray(b0.lnps_hat.data), np.asarray(r0.lnps_hat.data), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(b1.lnps_hat.data), np.asarray(r1.lnps_hat.data), rtol=1e-13, atol=1e-13)


def test_speedy_add_physics_matches_unfused_reference():
    """Verify fused _add_physics matches independent synthesis/analysis for
    nonzero wind, temperature, and surface-pressure increments."""
    grid = sp.create_speedy_grid(15)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig()
    ops = sp.speedy_operators(grid, sigma, cfg)
    seen = _with_topography_and_nonzonal_lnps(
        baroclinic_wave_init_spectral(grid, sigma), grid, cfg.grav,
    )
    qv0 = jnp.full((grid.n_lat, grid.n_lon, sigma.n_levels), 0.012, dtype=jnp.float64)
    seen = seen._replace(tracers={"q_v": qv0})
    dt = 1800.0
    # Construct nonzero spectral physics tendencies for vor, div, T, lnps, and q_v.
    dqv = jnp.full_like(qv0, 1.5e-7)
    ph = seen._replace(
        vor_hat=seen.vor_hat.replace(data=1e-4 * seen.vor_hat.data),
        div_hat=seen.div_hat.replace(data=1e-4 * seen.vor_hat.data),
        T_hat=seen.T_hat.replace(data=1e-5 * seen.T_hat.data),
        lnps_hat=seen.lnps_hat.replace(data=1e-5 * seen.lnps_hat.data),
        tracers={"q_v": dqv},
    )
    ps0 = sp._surface_pressure(seen, grid)
    ps_new = ps0 * (1.0 + 0.015 * jnp.cos(grid.lat2d) ** 2 * jnp.sin(grid.lon2d))

    (got,) = sp._add_physics(ph, seen, ps_new, grid, ops, cfg, dt, seen)

    # Independent unfused reference (including ph_lnps_g tracer dilution).
    dps = ((ps0 - ps_new) / ps_new)[..., None]
    u_cos, v_cos = uv_from_vordiv_3d(grid, ph.vor_hat.data, ph.div_hat.data)
    cos3 = grid.cos_lat[:, None, None]
    d_vor, d_div = vordiv_from_uv_3d(grid, (u_cos / cos3) * dps, (v_cos / cos3) * dps)
    T_g = sh_synthesis_3d(grid, ph.T_hat.data)
    T_hat = ph.T_hat.data + sh_analysis_3d(grid, T_g * dps)
    a = grid.grid_area[..., None]
    miss = jnp.sum(
        a * (ps0[..., None] * T_g - ps_new[..., None] * sh_synthesis_3d(grid, T_hat)),
        axis=(0, 1),
    )
    T_hat = T_hat.at[0].add(
        (miss / jnp.sum(a * ps_new[..., None]) * jnp.sqrt(4.0 * jnp.pi)).astype(T_hat.dtype)
    )
    ph_lnps_ref = sh_synthesis(grid, ph.lnps_hat.data)
    local_ref = 1.0 + dt * ph_lnps_ref[..., None]
    qv_ref = (qv0 * local_ref + dt * dqv) / (local_ref + dt * dqv)
    np.testing.assert_allclose(
        np.asarray(got.vor_hat.data),
        np.asarray(seen.vor_hat.data + dt * (ph.vor_hat.data + d_vor)),
        rtol=1e-13,
        atol=1e-16,
    )
    np.testing.assert_allclose(
        np.asarray(got.div_hat.data),
        np.asarray(seen.div_hat.data + dt * (ph.div_hat.data + d_div)),
        rtol=1e-13,
        atol=1e-16,
    )
    np.testing.assert_allclose(
        np.asarray(got.T_hat.data),
        np.asarray(seen.T_hat.data + dt * T_hat),
        rtol=1e-13,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(got.tracers["q_v"]),
        np.asarray(qv_ref),
        rtol=1e-13,
        atol=1e-15,
    )


def test_speedy_startup_and_leapfrog_with_budgets_disabled():
    grid = sp.create_speedy_grid(15)
    sigma = sp.speedy_sigma_coordinate(8)
    cfg = sp.SpeedyDycoreConfig(conserve_energy_and_momentum=False)
    ops = sp.speedy_operators(grid, sigma, cfg)
    state = baroclinic_wave_init_spectral(grid, sigma)
    dt = 1800.0
    carry = sp.speedy_startup(state, grid, sigma, ops, cfg, dt)
    carry2 = sp.speedy_leapfrog_step(carry, grid, sigma, ops, cfg, dt)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(carry2.curr))
    # Also verify SpeedyPrimitiveEquationModel.step() with closes_budgets=False.
    model = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    s1 = model.step(state, dt)
    s2 = model.step(s1, dt)
    for got, ref in zip(jax.tree.leaves(s2), jax.tree.leaves(carry2.curr)):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-13, atol=1e-15)
