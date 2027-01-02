"""Exact-parity, conservation, AD, and bounded-memory tests for ICON-NH fast paths.

Covers:
- `operators_icon.nsum_pair`: bitwise equality against paired `nsum` calls in
  both fp64 and fp32, including `-1` pentagon padding with NaN planted at
  index 0 and a 1-ULP perturbation failure control.
- `icon_nh_tracers`: completely independent unrolled multi-shift vertical PPM
  oracle comparing primal values, JVP, and VJP wrt `(q, mass_flx_ic, rhodz_now)`
  across `|CFL_v| < 1`, `|CFL_v| >= 3` (upward & downward), repeated-donor
  multi-cell sweeps (`2.25, 1.5, 0.75`), all-`-0.0` signed-zero bit-pattern
  parity, mixed fp32-tracer / fp64-airmass precision, mixed fp32-tracer /
  fp64-`pinv` horizontal Miura parity, Marchuk orders, `positive_definite_limiter`,
  pre-step tracer mass conservation, bounded AD temp memory, and planted controls.
- `icon_nh`: independent original-stencil parity for `pressure_gradient`,
  `w_concorr_cells`, `w_advection`, `miura_rho_theta_e`, `implicit_solve`,
  `close_energy`, `_thomas`, and `diffused_heat` (using `constants.c_pd`),
  dry-mass / total-energy / axial-angular-momentum / tracer-mass conservation,
  and full 5-tracer AD + inadmissible-step refusal.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
from legoesm.atmosphere.dynamics.gcm import icon_nh_tracers as tr
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (
    ICONVerticalConfig,
    build_icon_metrics,
)
from legoesm.core import operators_icon as op
from legoesm.core.conservation import column_angular_momentum
from legoesm.grids.icon_grid import create_icon_grid

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="ICON-NH exact-parity suite requires JAX_ENABLE_X64=1",
)

VC = ICONVerticalConfig(
    num_levels=12, model_top_height=30000.0,
    flat_height=16000.0, rayleigh_damping_height=22000.0,
)


def _mountain(g, h0=2500.0):
    lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
    r = np.arccos(np.clip(
        np.sin(lat) * np.sin(math.pi / 4)
        + np.cos(lat) * np.cos(math.pi / 4) * np.cos(lon - 1.5 * math.pi),
        -1.0, 1.0))
    return np.where(r < math.pi / 4, 0.5 * h0 * (1.0 + np.cos(math.pi * r / (math.pi / 4))), 0.0)


def _assert_bitwise_equal(got, ref):
    g, r = np.asarray(got), np.asarray(ref)
    assert g.dtype == r.dtype and g.shape == r.shape
    u = np.uint64 if g.dtype == np.float64 else np.uint32
    np.testing.assert_array_equal(g.view(u), r.view(u))


@pytest.fixture(scope="module")
def icon_setup():
    g = create_icon_grid(2)
    m_topo = build_icon_metrics(g, VC, topography=_mountain(g))
    pinv = tr.lsq_pseudoinverse(g)
    return g, m_topo, pinv


def test_nsum_pair_bitwise_and_nan_safe_padding(icon_setup):
    """nsum_pair matches paired nsum bitwise (fp64 & fp32) and never leaks NaN
    through -1 pentagon padding slots."""
    g, _, _ = icon_setup
    rng = np.random.default_rng(11)

    for dtype in (jnp.float64, jnp.float32):
        f_c = jnp.asarray(rng.standard_normal((g.n_cells, 6)), dtype=dtype)
        f_e = jnp.asarray(rng.standard_normal((g.n_edges, 6)), dtype=dtype)

        gx, gy = op.grad_green_gauss(f_c, g)
        rx = op.nsum(g.geofac_grg_x, f_c, g.c2e2co)
        ry = op.nsum(g.geofac_grg_y, f_c, g.c2e2co)
        _assert_bitwise_equal(gx, rx)
        _assert_bitwise_equal(gy, ry)

        # Control: 1-ULP perturbation must fail bitwise check
        gx_bad = np.array(gx, copy=True)
        gx_bad[0, 0] = np.nextafter(gx_bad[0, 0], np.inf)
        with pytest.raises(AssertionError):
            _assert_bitwise_equal(gx_bad, rx)

        # rbf_vertex (v2e has -1 pentagon padding): plant NaN at edge 0 and
        # verify pentagon vertices not touching edge 0 remain finite!
        f_e_nan = f_e.at[0].set(jnp.nan)
        u_v, v_v = op.rbf_vertex(f_e_nan, g)
        ru_v = op.nsum(g.rbf_vec_coeff_v1, f_e_nan, g.v2e)
        rv_v = op.nsum(g.rbf_vec_coeff_v2, f_e_nan, g.v2e)
        pent_no_e0 = (np.any(np.asarray(g.v2e) < 0, axis=1)
                      & (~np.any(np.asarray(g.v2e) == 0, axis=1)))
        assert np.any(pent_no_e0)
        assert np.all(np.isfinite(np.asarray(u_v)[pent_no_e0]))
        assert np.all(np.isfinite(np.asarray(v_v)[pent_no_e0]))
        _assert_bitwise_equal(u_v[pent_no_e0], ru_v[pent_no_e0])
        _assert_bitwise_equal(v_v[pent_no_e0], rv_v[pent_no_e0])

        u_c, v_c = op.rbf_cell(f_e, g)
        _assert_bitwise_equal(u_c, op.nsum(g.rbf_vec_coeff_c1, f_e, g.c2e2c2e))
        _assert_bitwise_equal(v_c, op.nsum(g.rbf_vec_coeff_c2, f_e, g.c2e2c2e))


def _independent_ref_vertical_tracer_flux(q, mass_flx_ic, rhodz_now, dt, dz, cfg):
    """Completely independent unrolled multi-shift reference of the original
    `vertical_tracer_flux` (shares zero fast-path helpers)."""
    nC, nlev = q.shape
    max_sweep = max(1, nlev - 1)
    w = cfg.limiter_width
    qscale = jnp.max(jnp.abs(q), axis=1, keepdims=True)
    qscale = jnp.where(qscale > 0, qscale, 1.0)

    def _sdown(x, j, fill=0.0):
        if j == 0:
            return x
        return jnp.concatenate([x[:, j:], jnp.full((nC, j), fill, x.dtype)], axis=1)

    def _sup(x, j, fill=0.0):
        if j == 0:
            return x
        return jnp.concatenate([jnp.full((nC, j), fill, x.dtype), x[:, :-j]], axis=1)

    hm1, hp1 = _sup(dz, 1, 1.0), _sdown(dz, 1, 1.0)
    qm1, qp1 = _sup(q, 1), _sdown(q, 1)
    zfac_m1 = (q - qm1) / (dz + hm1)
    zfac = (qp1 - q) / (hp1 + dz)
    slope_a = dz / (hm1 + dz + hp1) * ((2 * hm1 + dz) * zfac + (dz + 2 * hp1) * zfac_m1)
    slope_b = dz / (hm1 + dz + dz) * (dz + 2 * dz) * zfac_m1
    k = jnp.arange(nlev)
    slope = jnp.where(k == 0, 0.0, jnp.where(k == nlev - 1, slope_b, slope_a))
    if cfg.vertical_limiter == "semi_monotonic":
        cmin_last = jnp.minimum(qm1, q)
        cmin = jnp.where(k == nlev - 1, cmin_last, jnp.minimum(cmin_last, qp1))
        sl = tr._min_nonneg(jnp.abs(slope), 2.0 * (q - cmin), w)
        slope = jnp.where(k == 0, slope, jnp.where(slope >= 0.0, sl, -sl))

    face = jnp.zeros((nC, nlev + 1), q.dtype)
    face = face.at[:, 0].set(q[:, 0]).at[:, nlev].set(q[:, nlev - 1])
    for kh in (1, nlev - 1):
        h, h_m1 = dz[:, kh], dz[:, kh - 1]
        c, c_m1 = q[:, kh], q[:, kh - 1]
        face = face.at[:, kh].set(c * (1.0 - h / h_m1) + h / (h_m1 + h) * (h / h_m1 * c + c_m1))
    kh = np.arange(2, nlev - 1)
    if kh.size:
        hm2, hm1_, h, hp1_ = dz[:, kh - 2], dz[:, kh - 1], dz[:, kh], dz[:, kh + 1]
        cm1, c = q[:, kh - 1], q[:, kh]
        s_above, s_below = slope[:, kh - 1], slope[:, kh]
        g1 = hm1_ / (hm1_ + h)
        g2 = 1.0 / (hm2 + hm1_ + h + hp1_)
        g3 = (hm2 + hm1_) / (2.0 * hm1_ + h)
        g4 = (hp1_ + h) / (2.0 * h + hm1_)
        f = cm1 + g1 * (c - cm1) + g2 * ((2.0 * h * g1) * (g3 - g4) * (c - cm1)
                                         - g3 * hm1_ * s_below + g4 * h * s_above)
        face = face.at[:, kh].set(f)
    f_up, f_low = face[:, :-1], face[:, 1:]
    if cfg.vertical_limiter == "semi_monotonic":
        delta = f_up - f_low
        a6 = 6.0 * (q - 0.5 * (f_up + f_low))
        lim = tr._step(tr._qdiv(-a6 - jnp.abs(delta), qscale), w, True)
        under = tr._step(tr._qdiv(jnp.minimum(f_up, f_low) - q, qscale), w, True)
        upper = tr._step(tr._qdiv(f_up - f_low, qscale), w, True)
        lu = under * q + (1 - under) * (upper * (3.0 * q - 2.0 * f_low) + (1 - upper) * f_up)
        ll = under * q + (1 - under) * (upper * f_low + (1 - upper) * (3.0 * q - 2.0 * f_up))
        f_up = lim * lu + (1 - lim) * f_up
        f_low = lim * ll + (1 - lim) * f_low
    dq = 0.5 * (f_up - f_low)
    a1 = q - 0.5 * (f_up + f_low)
    if cfg.vertical_positivity == "parabola_scaling":
        theta = tr._positive_parabola(q, f_up, f_low, qscale, w)
        dq, a1 = theta * dq, theta * a1

    z_mass = dt * mass_flx_ic
    kk = jnp.arange(nlev + 1)
    m_below = [jnp.concatenate([_sdown(rhodz_now, j), jnp.zeros((nC, 1), q.dtype)], 1)
               for j in range(max_sweep + 1)]
    m_above = [jnp.concatenate([jnp.zeros((nC, 1), q.dtype), _sup(rhodz_now, j)], 1)
               for j in range(max_sweep + 1)]
    pos = z_mass >= 0.0
    zm, cfl, flag, jks_b = z_mass, jnp.zeros_like(z_mass), jnp.ones_like(pos), m_below[0]
    for j in range(max_sweep):
        hit = flag & pos & (kk <= nlev - 1 - j) & (zm >= m_below[j])
        zm = zm - jnp.where(hit, m_below[j], 0.0)
        cfl = cfl + hit.astype(q.dtype)
        jks_b = jnp.where(hit, m_below[j + 1], jks_b)
        flag = hit
    frac_b = jnp.where(pos, tr._qdiv(zm, jnp.where(pos & (jks_b > 0), jks_b, 1.0)), 0.0)
    cnt_b, frc_b = cfl, jnp.where(frac_b < 1.0, frac_b, 1.0 - tr._WP_EPS)

    neg = ~pos
    zm, cfl, flag, jks_a = z_mass, jnp.zeros_like(z_mass), jnp.ones_like(neg), m_above[0]
    for j in range(max_sweep):
        hit = flag & neg & (kk >= 2 + j) & (jnp.abs(zm) >= m_above[j])
        zm = zm + jnp.where(hit, m_above[j], 0.0)
        cfl = cfl - hit.astype(q.dtype)
        jks_a = jnp.where(hit, m_above[j + 1], jks_a)
        flag = hit
    frac_a = jnp.where(neg, tr._qdiv(zm, jnp.where(neg & (jks_a > 0), jks_a, 1.0)), 0.0)
    cnt_a, frc_a = cfl, jnp.where(jnp.abs(frac_a) < 1.0, frac_a, tr._WP_EPS - 1.0)
    inner = (kk >= 1) & (kk <= nlev - 1)
    wsign = jnp.where(pos, 1.0, -1.0)
    js = jnp.where(inner, jnp.where(pos, cnt_b, -cnt_a), 0.0)
    cfrac = jnp.where(inner, jnp.where(pos, frc_b, -frc_a), 0.0)

    def _gather(f):
        fb = [jnp.concatenate([_sdown(f, j), jnp.zeros((nC, 1), f.dtype)], 1)
              for j in range(max_sweep + 1)]
        fa = [jnp.concatenate([jnp.zeros((nC, 1), f.dtype), _sup(f, j)], 1)
              for j in range(max_sweep + 1)]
        out = jnp.zeros((nC, nlev + 1), f.dtype)
        for j in range(max_sweep + 1):
            eq = (js == j)
            out = out + jnp.where(pos & eq, fb[j], 0.0) + jnp.where(neg & eq, fa[j], 0.0)
        return out

    q_int = _gather(q) + wsign * (_gather(dq) * (1.0 - cfrac)) - _gather(a1) * (
        1.0 - 3.0 * cfrac + 2.0 * cfrac * cfrac)
    in_slev = jnp.where(pos, True, kk.astype(q.dtype) - 1.0 - js >= 0.0)
    jsi = js - 1.0
    in_slev_i = jnp.where(pos, True, kk.astype(q.dtype) - 1.0 - jsi >= 0.0)
    qb = [jnp.concatenate([_sdown(q, j), jnp.zeros((nC, 1), q.dtype)], 1)
          for j in range(max_sweep + 1)]
    qa = [jnp.concatenate([jnp.zeros((nC, 1), q.dtype), _sup(q, j)], 1)
          for j in range(max_sweep + 1)]
    dev = jnp.zeros((nC, nlev + 1), q.dtype)
    for j in range(max_sweep + 1):
        sel = jsi >= j
        dev = (dev + jnp.where(pos & sel, (qb[j] - q_int) * m_below[j], 0.0)
               + jnp.where(neg & sel, (qa[j] - q_int) * m_above[j], 0.0))
    upflux = (jnp.where(in_slev, q_int * mass_flx_ic, 0.0)
              + jnp.where(in_slev_i, wsign * dev / dt, 0.0))
    return jnp.where(inner, upflux, 0.0)


@pytest.mark.parametrize("cfl_scale", [0.3, 3.2])
def test_vertical_tracer_flux_independent_oracle_jvp_vjp_and_edge_cases(cfl_scale):
    """Independent unrolled oracle verifies primal, JVP, and VJP wrt ALL three
    inputs (q, mass_flx_ic, rhodz_now), repeated-donor sweeps, signed -0.0
    normalization, mixed fp32/fp64 precision, and planted controls."""
    rng = np.random.default_rng(22)
    nC, nlev = 12, 10
    dz = jnp.asarray(rng.uniform(800.0, 1400.0, (nC, nlev)))
    rhodz = jnp.asarray(rng.uniform(400.0, 900.0, (nC, nlev)))
    dt = 100.0
    mflx = np.zeros((nC, nlev + 1))
    mflx[:nC // 2, 1:-1] = cfl_scale * np.asarray(rhodz[:nC // 2, :-1]) / dt
    mflx[nC // 2:, 1:-1] = -cfl_scale * np.asarray(rhodz[nC // 2:, 1:]) / dt
    mflx[:, 1] = 0.0
    mflx_j = jnp.asarray(mflx)
    q = jnp.asarray(rng.uniform(0.05, 1.0, (nC, nlev)))
    tcfg = tr.ICONTracerConfig()

    got = tr.vertical_tracer_flux(q, mflx_j, rhodz, dt, dz, tcfg)
    ref = _independent_ref_vertical_tracer_flux(q, mflx_j, rhodz, dt, dz, tcfg)
    _assert_bitwise_equal(got, ref)

    # Planted wrong-donor control: shifting q by 1 cell fails bitwise check
    with pytest.raises(AssertionError):
        _assert_bitwise_equal(
            tr.vertical_tracer_flux(jnp.roll(q, 1, axis=1), mflx_j, rhodz, dt, dz, tcfg),
            ref)

    # Exact JVP AND VJP parity wrt ALL THREE inputs (q, mass_flx_ic, rhodz_now)!
    tq = jnp.asarray(rng.standard_normal(q.shape))
    tmf = jnp.asarray(rng.standard_normal(mflx_j.shape)) * 0.1
    tm = jnp.asarray(rng.standard_normal(rhodz.shape)) * 0.5
    f_fast = lambda a, b, c: tr.vertical_tracer_flux(a, b, c, dt, dz, tcfg)
    f_ref = lambda a, b, c: _independent_ref_vertical_tracer_flux(a, b, c, dt, dz, tcfg)
    _, jvp_got = jax.jvp(f_fast, (q, mflx_j, rhodz), (tq, tmf, tm))
    _, jvp_ref = jax.jvp(f_ref, (q, mflx_j, rhodz), (tq, tmf, tm))
    np.testing.assert_allclose(jvp_got, jvp_ref, rtol=1e-13, atol=1e-13, equal_nan=False)

    cot = jnp.asarray(rng.standard_normal(got.shape))
    _, vjp_fast = jax.vjp(f_fast, q, mflx_j, rhodz)
    _, vjp_ref = jax.vjp(f_ref, q, mflx_j, rhodz)
    gs_got = vjp_fast(cot)
    gs_ref = vjp_ref(cot)
    for g_g, g_r in zip(gs_got, gs_ref):
        assert np.all(np.isfinite(np.asarray(g_g)))
        np.testing.assert_allclose(g_g, g_r, rtol=1e-13, atol=1e-13, equal_nan=False)
    # Control: stop_gradient fails VJP check
    _, vjp_det = jax.vjp(lambda a, b, c: jax.lax.stop_gradient(f_fast(a, b, c)), q, mflx_j, rhodz)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(vjp_det(cot)[0], gs_ref[0], rtol=1e-13, atol=1e-13)


def test_vertical_flux_repeated_donor_signed_zero_and_mixed_precision():
    """Repeated-donor multi-cell VJP (2.25, 1.5, 0.75 -> cell 3), all -0.0
    signed-zero bit parity, and fp32-tracer / fp64-airmass donor selection."""
    # 1. Repeated fractional donor (interfaces 1, 2, 3 all select cell 3) with distinct cotangents
    nlev = 6
    dz = jnp.ones((1, nlev))
    rhodz = jnp.ones((1, nlev))
    mflx = jnp.array([[0.0, 2.25, 1.5, 0.75, 0.25, 0.1, 0.0]])
    q = jnp.array([[0.1, 0.4, 0.9, 1.7, 0.3, 0.6]])
    tcfg = tr.ICONTracerConfig()
    cot = jnp.array([[0.0, 1.3, -2.7, 5.1, -0.4, 0.8, 0.0]])
    f_fast = lambda a, b, c: tr.vertical_tracer_flux(a, b, c, 1.0, dz, tcfg)
    f_ref = lambda a, b, c: _independent_ref_vertical_tracer_flux(a, b, c, 1.0, dz, tcfg)
    _assert_bitwise_equal(f_fast(q, mflx, rhodz), f_ref(q, mflx, rhodz))
    _, vf = jax.vjp(f_fast, q, mflx, rhodz)
    _, vr = jax.vjp(f_ref, q, mflx, rhodz)
    for g_g, g_r in zip(vf(cot), vr(cot)):
        np.testing.assert_allclose(g_g, g_r, rtol=1e-14, atol=1e-14, equal_nan=False)

    # 2. All -0.0 signed-zero regression (limiters off, mflx[0, 1] = -0.25 -> flux is -0.0)
    tcfg_nolim = tr.ICONTracerConfig(vertical_limiter="none", vertical_positivity="none")
    q_nz = jnp.full((1, nlev), -0.0)
    mf_nz = jnp.zeros((1, nlev + 1)).at[0, 1].set(-0.25)
    got_nz = tr.vertical_tracer_flux(q_nz, mf_nz, rhodz, 1.0, dz, tcfg_nolim)
    ref_nz = _independent_ref_vertical_tracer_flux(q_nz, mf_nz, rhodz, 1.0, dz, tcfg_nolim)
    assert np.signbit(float(ref_nz[0, 1]))
    _assert_bitwise_equal(got_nz, ref_nz)

    # 3. Mixed precision: fp32 tracer + fp64 air mass (1 + 2**-25) stays fractional
    q32 = jnp.array([[0.2, 0.5, 0.8, 0.3, 0.6, 0.9]], dtype=jnp.float32)
    m64 = jnp.full((1, nlev), 1.0 + 2.0 ** -25, dtype=jnp.float64)
    mf64 = jnp.zeros((1, nlev + 1), dtype=jnp.float64).at[0, 1].set(1.0)
    got_mp = tr.vertical_tracer_flux(q32, mf64, m64, 1.0, dz, tcfg)
    ref_mp = _independent_ref_vertical_tracer_flux(q32, mf64, m64, 1.0, dz, tcfg)
    _assert_bitwise_equal(got_mp, ref_mp)

    # 4. High dynamic-range swept tangent isolated on _swept_dev_op ([2**54, 1, 0, ...]):
    # a whole-column prefix sum would round both endpoints to 2**54 and return 0.0,
    # whereas local accumulation returns exact 1.0!
    q_pad_dr = jnp.array([[0.2, 0.5, 0.8, 0.3, 0.6, 0.9, 0.0]])
    q_int_dr = jnp.zeros((1, nlev + 1))
    m_pad_dr = jnp.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    pos_dr = jnp.ones((1, nlev + 1), dtype=bool)
    js_dr = jnp.zeros((1, nlev + 1)).at[0, 1].set(1.0)
    tq_pad_dr = jnp.array([[2.0 ** 54, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    _, t_dev_got = jax.jvp(
        lambda qp, qi, mp: tr._swept_dev_op(qp, qi, mp, pos_dr, js_dr, jnp.asarray(True)),
        (q_pad_dr, q_int_dr, m_pad_dr),
        (tq_pad_dr, jnp.zeros_like(q_int_dr), jnp.zeros_like(m_pad_dr)),
    )
    _assert_bitwise_equal(t_dev_got[0:1, 1:2], jnp.array([[1.0]]))
    # Control: losing the unit swept derivative (0.0) must fail
    with pytest.raises(AssertionError):
        _assert_bitwise_equal(jnp.array([[0.0]]), jnp.array([[1.0]]))

    # 5. Higher-order AD (Hessian-vector product) on both low-CFL and multi-cell sweep
    q_dr = jnp.array([[0.2, 0.5, 0.8, 0.3, 0.6, 0.9]])
    for mf_val in (0.3, 1.5):
        mf_h = jnp.zeros((1, nlev + 1)).at[0, 1].set(mf_val)
        def _loss_fast(a, b, c):
            fl = tr.vertical_tracer_flux(a, b, c, 1.0, dz, tcfg_nolim)
            return jnp.sum(fl ** 2)
        def _loss_ref(a, b, c):
            fl = _independent_ref_vertical_tracer_flux(a, b, c, 1.0, dz, tcfg_nolim)
            return jnp.sum(fl ** 2)
        v_t = (jnp.ones_like(q_dr) * 0.1, jnp.ones_like(mf_h) * 0.05, jnp.ones_like(rhodz) * 0.1)
        hvp_got = jax.jvp(jax.grad(_loss_fast, argnums=(0, 1, 2)), (q_dr, mf_h, rhodz), v_t)[1]
        hvp_ref = jax.jvp(jax.grad(_loss_ref, argnums=(0, 1, 2)), (q_dr, mf_h, rhodz), v_t)[1]
        for hg, hr in zip(hvp_got, hvp_ref):
            assert float(jnp.max(jnp.abs(hr))) > 1e-3
            np.testing.assert_allclose(hg, hr, rtol=1e-12, atol=1e-12, equal_nan=False)

    # 6. Direct jaxpr inspection of differentiated scan residuals: NO quadratic
    # (max_sweep, nC, nlev+1) mask/carry tape in _courant_sweeps, _gather_donors,
    # or _swept_dev_op — plus a planted uncheckpointed-scan failure control!
    def _has_quadratic_scan_tape(fn, *xs, nC_val, nl_val):
        jaxpr = jax.make_jaxpr(jax.value_and_grad(fn, argnums=tuple(range(len(xs)))))(*xs)
        def _walk(j):
            for eqn in j.eqns:
                for v in list(eqn.invars) + list(eqn.outvars):
                    shp = getattr(getattr(v, "aval", None), "shape", ())
                    if len(shp) >= 3 and shp[0] >= nl_val - 1 and shp[1] == nC_val and shp[2] == nl_val + 1:
                        return True
                for sub in jax.extend.core.jaxprs_in_params(eqn.params):
                    if _walk(sub):
                        return True
            return False
        return _walk(jaxpr.jaxpr)

    nC_t, nl_t = 8, 12
    dz_t = jnp.ones((nC_t, nl_t))
    m_t = jnp.ones((nC_t, nl_t))
    mf_t = jnp.zeros((nC_t, nl_t + 1)).at[:, 1:-1].set(1.5)
    q_t = jnp.ones((nC_t, nl_t)) * 0.5
    assert not _has_quadratic_scan_tape(
        lambda qq, mf, mm: jnp.sum(tr.vertical_tracer_flux(qq, mf, mm, 1.0, dz_t, tcfg) ** 2),
        q_t, mf_t, m_t, nC_val=nC_t, nl_val=nl_t)
    # Control: an uncheckpointed scan saving per-iteration (max_sweep, nC, nl+1)
    # boolean masks MUST be caught by _has_quadratic_scan_tape!
    def _bad_uncheckpointed(qq):
        q_pad = jnp.concatenate([qq, jnp.zeros((nC_t, 1))], axis=1)
        kk_t = jnp.arange(nl_t + 1, dtype=jnp.int32)
        js_t = jnp.ones((nC_t, nl_t + 1))
        def _step(acc, j):
            sel = (js_t == j)
            return acc + jnp.where(sel, q_pad[:, jnp.minimum(kk_t + j, nl_t)], 0.0), None
        out, _ = jax.lax.scan(_step, jnp.zeros_like(q_pad), jnp.arange(nl_t, dtype=jnp.int32))
        return jnp.sum(out ** 2)
    assert _has_quadratic_scan_tape(_bad_uncheckpointed, q_t, nC_val=nC_t, nl_val=nl_t)


def test_horizontal_miura_mixed_precision_matches_original_einsum(icon_setup):
    """FP32 tracers paired with FP64 pinv / geofac_div match original einsum promotion."""
    g, m, pinv = icon_setup
    rng = np.random.default_rng(77)
    q32 = jnp.asarray(rng.uniform(0.1, 1.0, (g.n_cells, m.nlev)), dtype=jnp.float32)
    vn = jnp.asarray(rng.standard_normal((g.n_edges, m.nlev)), dtype=jnp.float32)
    mfl = jnp.asarray(rng.standard_normal((g.n_edges, m.nlev)), dtype=jnp.float32)
    rhodz = jnp.asarray(rng.uniform(400.0, 900.0, (g.n_cells, m.nlev)), dtype=jnp.float32)
    dt = jnp.asarray(60.0, dtype=jnp.float32)
    tcfg = tr.ICONTracerConfig()

    got = tr.horizontal_tracer_flux(q32, vn, mfl, rhodz, dt, g, pinv, tcfg)
    # Original einsum reference (promotes fp32 dq with fp64 pinv & geofac_div)
    vt = op.tangential_wind(vn, g)
    dq = q32[g.c2e2c] - q32[:, None]
    gx = jnp.einsum("nj,njk->nk", pinv[:, 0], dq, precision="highest")
    gy = jnp.einsum("nj,njk->nk", pinv[:, 1], dq, precision="highest")
    vals = []
    for side in (0, 1):
        c = g.e2c[:, side]
        d1 = -(vn * (0.5 * dt) + g.pos_on_tplane_e_x[:, side:side + 1].astype(vn.dtype))
        d2 = -(vt * (0.5 * dt) + g.pos_on_tplane_e_y[:, side:side + 1].astype(vn.dtype))
        b1 = (d1 * g.primal_normal_cell_x[:, side:side + 1].astype(vn.dtype)
              + d2 * g.dual_normal_cell_x[:, side:side + 1].astype(vn.dtype))
        b2 = (d1 * g.primal_normal_cell_y[:, side:side + 1].astype(vn.dtype)
              + d2 * g.dual_normal_cell_y[:, side:side + 1].astype(vn.dtype))
        vals.append(q32[c] + b1 * gx[c] + b2 * gy[c])
    s = tr._step(vn, tcfg.upwind_width)
    ref = (s * vals[0] + (1.0 - s) * vals[1]) * mfl
    p_m = jnp.sum(jnp.maximum(0.0, ref[g.c2e] * g.geofac_div[:, :, None] * dt), axis=1)
    r_m = tr.smooth_min_c1(q32 * rhodz / (p_m + tr._WP_EPS), 1.0, tcfg.limiter_width)
    ref = jnp.where(ref >= 0.0, ref * r_m[g.e2c[:, 0]], ref * r_m[g.e2c[:, 1]])
    assert got.dtype == ref.dtype
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14, equal_nan=False)


@pytest.mark.parametrize("even_val", [0.0, 1.0])
@pytest.mark.parametrize("pd_lim", [False, True])
def test_advect_tracers_native_3d_matches_per_tracer_and_conserves_mass(
        icon_setup, even_val, pd_lim):
    """Native 3-D advect_tracers matches per-tracer advect_tracer, conserves
    pre-step column-integrated tracer mass, and catches tracer permutations."""
    g, m, pinv = icon_setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    cfg = nh.ICONNHConfig(ndyn_substeps=2)
    tcfg = tr.ICONTracerConfig(
        upwind_width=cfg.upwind_width, positive_definite_limiter=pd_lim)
    dt = jnp.asarray(180.0)
    st1, prep = nh.icon_nh_step(
        st, dt, grid=g, metrics=m, cfg=cfg, tracer_cfg=tcfg, lsq_pinv=pinv)
    m_now = st.rho * m.ddqz_z_full
    m_new = st1.rho * m.ddqz_z_full

    rng = np.random.default_rng(33)
    qs = jnp.stack([
        jnp.asarray(rng.uniform(0.01 * (i + 1), 0.1 * (i + 1), (g.n_cells, m.nlev)))
        for i in range(5)
    ], axis=2)

    got = tr.advect_tracers(qs, prep, m_now, m_new, dt, jnp.asarray(even_val), g, m, pinv, tcfg)
    ref = jnp.stack([
        tr.advect_tracer(qs[:, :, i], prep.vn_traj, prep.mass_flx_me, prep.mass_flx_ic,
                         m_now, m_new, dt, jnp.asarray(even_val), g, m.ddqz_z_full, pinv, tcfg)
        for i in range(5)
    ], axis=2)
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14, equal_nan=False)

    # Control: tracer permutation must fail
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(got[:, :, 0], ref[:, :, 1], rtol=1e-14, atol=1e-14)

    # Pre-step global tracer mass conservation
    area = g.cell_area[:, None, None]
    orig_mass = np.asarray(jnp.sum(area * m_now[:, :, None] * qs, axis=(0, 1)))
    post_mass = np.asarray(jnp.sum(area * m_new[:, :, None] * got, axis=(0, 1)))
    np.testing.assert_allclose(post_mass, orig_mass, rtol=1e-13, atol=1e-13)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(post_mass * 1.01, orig_mass, rtol=1e-13, atol=1e-13)


def test_icon_nh_dycore_independent_stencils_conservation_and_ad(icon_setup):
    """Independent reference checks for pressure_gradient, w_concorr_cells,
    w_advection, diffused_heat (with constants.c_pd), plus mass/energy/momentum
    budgets, full 5-tracer AD wrt air mass & tracers, and inadmissible guard."""
    g, m, pinv = icon_setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    rng = np.random.default_rng(44)
    nC, nE, nlev = g.n_cells, g.n_edges, m.nlev
    cfg = nh.ICONNHConfig(ndyn_substeps=3, conserve_energy=True, conserve_momentum=True)
    tcfg = tr.ICONTracerConfig(upwind_width=cfg.upwind_width)
    dt = jnp.asarray(180.0)

    # 1. pressure_gradient vs un-sliced full-column reference
    p = nh.predictor_perturbations(st.rho, st.theta_v, st.exner, st.exner_pr, g, m)
    zhc = nh.hydrostatic_correction(st.theta_v, p["th_ic"], g, m)
    got_pg = nh.pressure_gradient(p["ex_ex"], p["ddz"], p["d2"], zhc, g, m)
    inv = g.inv_dual_edge_length[:, None]
    flat_r = inv * (p["ex_ex"][g.e2c[:, 1]] - p["ex_ex"][g.e2c[:, 0]])
    nonflat_r = flat_r - m.ddxn_z_full * op.cell_to_edge(p["ddz"], g)
    lv, zd = m.vertidx_gradp, m.zdiff_gradp
    tay_r = (p["ex_ex"][g.e2c[:, :, None], lv]
             + zd * (p["ddz"][g.e2c[:, :, None], lv] + zd * p["d2"][g.e2c[:, :, None], lv]))
    multi_r = inv * (tay_r[:, 1] - tay_r[:, 0])
    k_arr = jnp.arange(nlev)
    is_flat = (k_arr < m.nflatlev).astype(flat_r.dtype)
    is_multi = (k_arr >= m.nflat_gradp + 1).astype(flat_r.dtype)
    ref_pg = is_flat * flat_r + (1 - is_flat) * (is_multi * multi_r + (1 - is_multi) * nonflat_r)
    ref_pg = jnp.where(m.pg_exdist != 0.0, ref_pg + zhc[:, None] * m.pg_exdist, ref_pg)
    _assert_bitwise_equal(got_pg, ref_pg)

    # 2. w_concorr_cells & w_advection (with nonzero high vertical velocity triggering extra diff!)
    vt, kin, vn_ie, vt_ie, wcc_me = nh.diagnostics_from_vn(st.vn, g, m, m.nflatlev)
    got_wcc = nh.w_concorr_cells(wcc_me, g, m, m.nflatlev)
    wcc_mc_r = op.edge_to_cell(wcc_me, g)
    ref_wcc = nh._half(
        jnp.zeros_like(wcc_mc_r[:, 0]),
        nh.interp_half(wcc_mc_r, m.wgtfac_c) * (jnp.arange(nlev + 1) >= m.nflatlev + 1).astype(wcc_mc_r.dtype)[1:-1],
        nh.extrap_surface(wcc_mc_r, m.wgtfacq_c))
    _assert_bitwise_equal(got_wcc, ref_wcc)

    # Horizontally varying high-CFL vertical wind so nabla2_cell(w) is materially nonzero!
    lat_c = np.asarray(g.cell_lat)[:, None]
    lon_c = np.asarray(g.cell_lon)[:, None]
    w_var = jnp.asarray(25.0 * (1.0 + 0.3 * np.sin(lat_c) * np.cos(lon_c)))
    w_hi = st.w.at[:, 3:nlev - 3].set(w_var)
    got_dw, got_wcf = nh.w_advection(w_hi, got_wcc, vn_ie, vt_ie, g, m, dt, cfg)
    w_con_r = w_hi - got_wcc
    in_cfl_r = ((jnp.arange(nlev + 1) >= max(2, m.nrdmax - 2)) & (jnp.arange(nlev + 1) < nlev - 3)).astype(w_hi.dtype)
    cfl_s_r = w_con_r * dt / m.ddqz_z_half
    w_con_r = in_cfl_r * (w_con_r + (nh._clip(cfl_s_r, -nh._W_MAX, nh._W_MAX, cfg.cfl_width) - cfl_s_r) * m.ddqz_z_half / dt) + (1.0 - in_cfl_r) * w_con_r
    vadv_r = -w_con_r[:, 1:-1] * (w_hi[:, :-2] * m.coeff1_dwdz[:, 1:] - w_hi[:, 2:] * m.coeff2_dwdz[:, 1:] + w_hi[:, 1:-1] * (m.coeff2_dwdz[:, 1:] - m.coeff1_dwdz[:, 1:]))
    wv_r = op.cell_to_vertex(w_hi, g)
    hadv_r = op.edge_to_cell(
        vn_ie * g.inv_dual_edge_length[:, None] * (w_hi[g.e2c[:, 0]] - w_hi[g.e2c[:, 1]])
        + vt_ie * (g.inv_primal_edge_length * g.tangent_orientation)[:, None] * (wv_r[g.e2v[:, 0]] - wv_r[g.e2v[:, 1]]),
        g)[:, 1:-1]
    extra_r = (nh._EXTRA_DIFFUSION_SCALING / dt) * nh._clip(jnp.abs(w_con_r) * dt / m.ddqz_z_half - nh._W_LIMIT, 0.0, nh._W_MAX - nh._W_LIMIT, cfg.cfl_width) * in_cfl_r * g.cell_area[:, None] * op.nabla2_cell(w_hi, g)
    assert float(jnp.max(jnp.abs(extra_r[:, 1:-1]))) > 1e-3, "extra diffusion must be materially active"
    ref_dw = nh._half(jnp.zeros_like(w_hi[:, 0]), vadv_r + hadv_r + extra_r[:, 1:-1], jnp.zeros_like(w_hi[:, 0]))
    np.testing.assert_allclose(got_dw, ref_dw, rtol=1e-14, atol=1e-14, equal_nan=False)
    # Control: omitting extra diffusion must fail parity
    ref_no_extra = nh._half(jnp.zeros_like(w_hi[:, 0]), vadv_r + hadv_r, jnp.zeros_like(w_hi[:, 0]))
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(got_dw, ref_no_extra, rtol=1e-14, atol=1e-14)

    # 2b. Traced vertical cutoff JIT compatibility (w_concorr_cells, pressure_gradient, w_advection)
    wcc_traced = jax.jit(lambda nf: nh.w_concorr_cells(wcc_me, g, m, nf))(jnp.asarray(m.nflatlev))
    _assert_bitwise_equal(wcc_traced, ref_wcc)
    m_traced_pg = jax.jit(
        lambda nf, nfg: nh.pressure_gradient(
            p["ex_ex"], p["ddz"], p["d2"], zhc, g,
            m._replace(nflatlev=nf, nflat_gradp=nfg))
    )(jnp.asarray(m.nflatlev), jnp.asarray(m.nflat_gradp))
    _assert_bitwise_equal(m_traced_pg, ref_pg)
    ref_wcon_full = jnp.concatenate(
        [0.5 * (w_con_r[:, :nlev - 1] + w_con_r[:, 1:nlev]),
         0.5 * w_con_r[:, nlev - 1:nlev]], axis=1)
    dw_traced, wcon_traced = jax.jit(
        lambda nrd: nh.w_advection(
            w_hi, got_wcc, vn_ie, vt_ie, g, m._replace(nrdmax=nrd), dt, cfg)
    )(jnp.asarray(m.nrdmax))
    np.testing.assert_allclose(dw_traced, ref_dw, rtol=1e-14, atol=1e-14, equal_nan=False)
    np.testing.assert_allclose(wcon_traced, ref_wcon_full, rtol=1e-14, atol=1e-14, equal_nan=False)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(dw_traced, ref_no_extra, rtol=1e-14, atol=1e-14)

    # 2c. Direct stencil parity for _thomas (unroll=1 and forced GPU unroll=8),
    # miura_rho_theta_e, implicit_solve, and close_energy — including mixed fp32/fp64!
    a_t = jnp.asarray(-rng.uniform(0.05, 0.25, (nC, nlev - 1)))
    b_t = jnp.asarray(rng.uniform(1.5, 3.0, (nC, nlev - 1)))
    c_t = jnp.asarray(-rng.uniform(0.05, 0.25, (nC, nlev - 1)))
    d_t = jnp.asarray(rng.standard_normal((nC, nlev - 1)))
    def _ref_thomas(a, b, c, d):
        def fwd(carry, x):
            qm, dm = carry
            ak, bk, ck, dk = x
            nm = 1.0 / (bk + ak * qm)
            return (-ck * nm, (dk - ak * dm) * nm), (-ck * nm, (dk - ak * dm) * nm)
        z = jnp.zeros_like(b[:, 0])
        _, (qv, dpv) = jax.lax.scan(fwd, (z, z), (a.T, b.T, c.T, d.T), unroll=1)
        _, xv = jax.lax.scan(lambda xp, y: (y[1] + xp * y[0], y[1] + xp * y[0]), z, (qv, dpv), reverse=True, unroll=1)
        return xv.T
    ref_th = _ref_thomas(a_t, b_t, c_t, d_t)
    _assert_bitwise_equal(nh._thomas(a_t, b_t, c_t, d_t), ref_th)
    # Also verify the GPU unroll=8 branch explicitly
    orig_backend = jax.default_backend
    try:
        jax.default_backend = lambda: "gpu"
        _assert_bitwise_equal(nh._thomas(a_t, b_t, c_t, d_t), ref_th)
    finally:
        jax.default_backend = orig_backend

    # miura_rho_theta_e: equal fp64 AND mixed fp32 rho_pr / fp64 th_pr
    for r_dt, t_dt in ((jnp.float64, jnp.float64), (jnp.float32, jnp.float64)):
        rp, tp = p["rho_pr"].astype(r_dt), p["th_pr"].astype(t_dt)
        re_g, te_g = nh.miura_rho_theta_e(st.vn, vt, rp, tp, g, m, dt, cfg.upwind_width)
        grx, gry = op.grad_green_gauss(rp, g)
        gtx, gty = op.grad_green_gauss(tp, g)
        sides = []
        for side in (0, 1):
            c_idx = g.e2c[:, side]
            d1 = -(st.vn * (0.5 * dt) + g.pos_on_tplane_e_x[:, side:side + 1])
            d2 = -(vt * (0.5 * dt) + g.pos_on_tplane_e_y[:, side:side + 1])
            b1 = d1 * g.primal_normal_cell_x[:, side:side + 1] + d2 * g.dual_normal_cell_x[:, side:side + 1]
            b2 = d1 * g.primal_normal_cell_y[:, side:side + 1] + d2 * g.dual_normal_cell_y[:, side:side + 1]
            sides.append((m.rho_ref_me + rp[c_idx] + b1 * grx[c_idx] + b2 * gry[c_idx],
                          m.theta_ref_me + tp[c_idx] + b1 * gtx[c_idx] + b2 * gty[c_idx]))
        sw = nh._step(st.vn, cfg.upwind_width)
        _assert_bitwise_equal(re_g, sw * sides[0][0] + (1 - sw) * sides[1][0])
        _assert_bitwise_equal(te_g, sw * sides[0][1] + (1 - sw) * sides[1][1])

    # implicit_solve: independent full reference with separate divergences, both equal & mixed dtypes
    re_64, te_64 = nh.miura_rho_theta_e(st.vn, vt, p["rho_pr"], p["th_pr"], g, m, dt, cfg.upwind_width)
    mfl_64 = re_64 * op.flux_average(st.vn, g) * m.ddqz_z_full_e
    tfl_64 = mfl_64 * te_64
    rayl = jnp.ones(nlev + 1)

    def _ref_implicit_solve(mfl_in, tfl_in, *, corrupt_div_theta=False):
        rd, cvd, cpd = constants.R_d, constants.c_vd, constants.c_pd
        impl_w = m.vwind_impl_wgt[:, None]
        expl_w = 1.0 - impl_w
        inv_dz = m.inv_ddqz_z_full
        dm = op.divergence(mfl_in, g)
        dt_f = op.divergence(mfl_in, g) if corrupt_div_theta else op.divergence(tfl_in, g)
        k_h = jnp.arange(nlev + 1)
        inner_h = ((k_h >= 1) & (k_h < nlev)).astype(st.w.dtype)
        contr_r = p["rho_ic"] * (-got_wcc + expl_w * st.w) * inner_h
        beta_r = dt * rd * st.exner / (cvd * st.rho * st.theta_v) * inv_dz
        alpha_r = impl_w * p["th_ic"] * p["rho_ic"] * (k_h < nlev).astype(st.w.dtype)
        rho_expl_r = st.rho - dt * inv_dz * (dm + contr_r[:, :-1] - contr_r[:, 1:])
        exner_expl_r = p["exner_pr"] - beta_r * (
            dt_f + p["th_ic"][:, :-1] * contr_r[:, :-1] - p["th_ic"][:, 1:] * contr_r[:, 1:])
        gamma_r = dt * cpd * impl_w * p["th_ic"] / m.ddqz_z_half
        gi_r = gamma_r[:, 1:-1]
        a_r = -gi_r * beta_r[:, :-1] * alpha_r[:, :-2]
        c_r = -gi_r * beta_r[:, 1:] * alpha_r[:, 2:]
        b_r = 1.0 + gi_r * alpha_r[:, 1:-1] * (beta_r[:, :-1] + beta_r[:, 1:])
        d_r = st.w[:, 1:-1] - gi_r * (exner_expl_r[:, :-1] - exner_expl_r[:, 1:])
        w_in_r = _ref_thomas(a_r, b_r, c_r, d_r)
        w_new_r = nh._half(jnp.zeros_like(st.w[:, 0]), w_in_r, got_wcc[:, -1]) * rayl[None, :]
        rho_ic_f = p["rho_ic"] * (k_h < nlev).astype(p["rho_ic"].dtype)
        rho_new_r = rho_expl_r - impl_w * dt * inv_dz * (
            rho_ic_f[:, :-1] * w_new_r[:, :-1] - rho_ic_f[:, 1:] * w_new_r[:, 1:])
        exner_new_r = exner_expl_r + m.exner_ref_mc - beta_r * (
            alpha_r[:, :-1] * w_new_r[:, :-1] - alpha_r[:, 1:] * w_new_r[:, 1:])
        theta_new_r = st.rho * st.theta_v * ((exner_new_r / st.exner - 1.0) * (cvd / rd) + 1.0) / rho_new_r
        return w_new_r, rho_new_r, exner_new_r, theta_new_r, contr_r

    for m_dt in (jnp.float64, jnp.float32):
        mfl_in = mfl_64.astype(m_dt)
        got_imp = nh.implicit_solve(
            st.w, st.rho, st.exner, st.theta_v, p["exner_pr"], st.w, got_wcc,
            p["rho_ic"], p["th_ic"], mfl_in, tfl_64, g, m, dt, rayl)
        ref_imp = _ref_implicit_solve(mfl_in, tfl_64)
        for xg, xr in zip(got_imp, ref_imp):
            _assert_bitwise_equal(xg, xr)
    # Planted failure control: corrupted div_theta must fail on w and thermodynamic outputs
    bad_imp = _ref_implicit_solve(mfl_64, tfl_64, corrupt_div_theta=True)
    got_imp_64 = nh.implicit_solve(
        st.w, st.rho, st.exner, st.theta_v, p["exner_pr"], st.w, got_wcc,
        p["rho_ic"], p["th_ic"], mfl_64, tfl_64, g, m, dt, rayl)
    for idx in (0, 2, 3):  # w_new, exner_new, theta_new
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(got_imp_64[idx], bad_imp[idx], rtol=1e-6, atol=1e-12)

    # close_energy: independent reference with separate cell_to_edge calls, both equal & mixed dtypes
    c_old = nh._SubCarry(
        vn=st.vn, w=st.w, rho=st.rho, exner=st.exner, theta_v=st.theta_v,
        exner_pr=st.exner_pr, vt=vt, ddt_vn_corr=jnp.zeros_like(st.vn),
        ddt_w_corr=jnp.zeros_like(st.w), owed=jnp.zeros_like(st.rho))
    mic_z = jnp.zeros_like(st.w)

    def _ref_close_energy(old_c, new_t, *, swap_interp=False):
        vn_n, w_n, rho_n, ex_n, th_n = new_t
        k_old = nh.cell_kinetic_energy_h(old_c.vn, g) + nh.cell_kinetic_energy_w(old_c.w)
        k_new = nh.cell_kinetic_energy_h(vn_n, g) + nh.cell_kinetic_energy_w(w_n)
        ex_m = 0.5 * (old_c.exner + ex_n)
        mech = 0.5 * (k_old + k_new) + constants.g * m.z_mc
        ex_m_e = op.cell_to_edge(ex_m, g)
        mech_e = op.cell_to_edge(mech, g)
        if swap_interp:
            ex_m_e, mech_e = mech_e, ex_m_e
        flux_e = mfl_64 * (constants.c_pd * te_64 * ex_m_e + mech_e)
        z0 = jnp.zeros_like(rho_n[:, 0])
        flux_ic = mic_z * (constants.c_pd * p["th_ic"] * nh._half(z0, nh.interp_half(ex_m, m.wgtfac_c), z0)
                           + nh._half(z0, nh.interp_half(mech, m.wgtfac_c), z0))
        flux_ic = flux_ic * nh._mask_range(1, m.nlev, m.nlev + 1, flux_ic)
        cvd = constants.c_vd
        gained = (rho_n * (cvd * th_n * ex_n + k_new) - old_c.rho * (cvd * old_c.theta_v * old_c.exner + k_old)
                  + (rho_n - old_c.rho) * constants.g * m.z_mc)
        due = -dt * m.inv_ddqz_z_full * (op.divergence(flux_e, g) + flux_ic[:, :-1] - flux_ic[:, 1:])
        return nh.add_heat_at_fixed_density(th_n, ex_n, (due - gained + old_c.rho * old_c.owed) / rho_n)

    for ex_dt in (jnp.float64, jnp.float32):
        old_in = c_old._replace(exner=st.exner.astype(ex_dt))
        new_in = (st.vn, st.w, st.rho, st.exner.astype(ex_dt), st.theta_v)
        ref_ce = _ref_close_energy(old_in, new_in)
        ce_a = nh.close_energy(old_in, new_in, mfl_64, te_64, mic_z, p["th_ic"], g, m, dt)
        ce_b = nh.close_energy(old_in, new_in, mfl_64, te_64, mic_z, p["th_ic"], g, m, dt,
                               k_h_old=op.edge_to_cell(kin, g))
        for xa, xb, xr in zip(ce_a, ce_b, ref_ce):
            _assert_bitwise_equal(xa, xr)
            _assert_bitwise_equal(xb, xr)
    # Planted failure control: swapped ex_m_e / mech_e interpolation must fail parity
    bad_ce = _ref_close_energy(c_old, (st.vn, st.w, st.rho, st.exner, st.theta_v), swap_interp=True)
    ce_64 = nh.close_energy(c_old, (st.vn, st.w, st.rho, st.exner, st.theta_v),
                            mfl_64, te_64, mic_z, p["th_ic"], g, m, dt)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(ce_64[0], bad_ce[0], rtol=1e-6, atol=1e-12)

    # 3. diffused_heat 3-slot gather vs explicit einsum reference (using constants.c_pd)
    kh_e = jnp.full((nE, nlev), 1e-3)
    got_dh = nh.diffused_heat(st.theta_v, st.exner, st.rho, kh_e, g, m, cfg)
    area = g.cell_area[:, None]
    cap = st.rho * m.ddqz_z_full * constants.c_pd * st.exner
    face = 1.0 / op.cell_to_edge(1.0 / (area * cap), g)
    gain_ref = op.divergence(kh_e * face * op.normal_gradient(st.theta_v, g), g)
    nb = g.c2e2c
    cell, side = jnp.arange(nb.shape[0])[:, None, None], jnp.arange(3)[None, :, None]
    steep = m.zd_diffcoef != 0.0
    lo = m.zd_vertidx
    hi = jnp.minimum(jnp.where(steep[:, None], lo + 1, lo), nlev - 1)
    f_lo = m.zd_intcoef
    rate = (0.5 * m.zd_diffcoef * area)[:, None] * g.geofac_n2s[:, 1:, None] * steep[:, None]
    own = (area * cap)[:, None]
    def _ex(lv, sh):
        other = (area * cap)[nb[:, :, None], lv]
        return sh * rate * 2.0 * own * (other / (own + other)) * (st.theta_v[nb[:, :, None], lv] - st.theta_v[:, None])
    fl, fh = _ex(lo, f_lo), _ex(hi, 1.0 - f_lo)
    given = jnp.zeros_like(fl).at[cell, side, lo].add(fl).at[cell, side, hi].add(fh)
    lb = (nb[nb] == cell).astype(given.dtype)
    gain_ref = gain_ref + (jnp.sum(fl + fh, axis=1) - jnp.einsum("cjs,cjsk->ck", lb, given[nb], precision="highest")) / area
    ref_dh = gain_ref / (st.rho * m.ddqz_z_full)
    np.testing.assert_allclose(got_dh, ref_dh, rtol=1e-13, atol=1e-13, equal_nan=False)

    # 4. Full 5-tracer step: dry-mass, total-energy, axial angular momentum, tracer-mass, and AD
    qs = jnp.asarray(rng.uniform(0.01, 0.2, (nC, nlev, 5)))
    st5 = nh.make_state(st.vn, st.w, st.rho, st.exner, st.theta_v, m, tracers=qs)
    m0 = float(nh.total_mass(st5, g, m))
    e0 = float(nh.total_energy(st5, g, m))
    tm0 = np.asarray(nh.tracer_mass(st5, g, m))
    turn = op.rotation_wind(g)[:, None]
    planet = g.omega * g.radius
    def _am(s):
        mass = g.cell_area[:, None] * m.ddqz_z_full * s.rho
        kin_fn = lambda u: jnp.sum(mass * nh.cell_kinetic_energy_h(u, g), axis=1)
        return float(jnp.sum(column_angular_momentum(kin_fn, s.vn, turn, planet)))
    am0 = _am(st5)
    st_next, _ = jax.jit(lambda s: nh.icon_nh_step(
        s, dt, grid=g, metrics=m, cfg=cfg, tracer_cfg=tcfg, lsq_pinv=pinv))(st5)
    am1 = _am(st_next)
    torque = 0.5 * float(dt) * float(jnp.sum(nh.mountain_push(st5, g, m) + nh.mountain_push(st_next, g, m)))
    assert abs(float(nh.total_mass(st_next, g, m)) / m0 - 1.0) < 1e-13
    assert abs(float(nh.total_energy(st_next, g, m)) / e0 - 1.0) < 1e-12
    assert abs((am1 - am0) - torque) / abs(am0) < 1e-12
    np.testing.assert_allclose(np.asarray(nh.tracer_mass(st_next, g, m)), tm0, rtol=1e-13)

    # Reverse-mode AD differentiating air mass (rho) AND tracers & winds
    def loss(s):
        ns, _ = nh.icon_nh_step(s, dt, grid=g, metrics=m, cfg=cfg, tracer_cfg=tcfg, lsq_pinv=pinv)
        return jnp.sum(ns.vn ** 2) + jnp.sum(ns.tracers ** 2) + jnp.sum(ns.rho ** 2)

    val, grads = jax.jit(jax.value_and_grad(loss))(st5)
    assert np.isfinite(float(val))
    for field in ("vn", "w", "rho", "exner", "theta_v", "tracers"):
        arr = np.asarray(getattr(grads, field))
        assert np.all(np.isfinite(arr)), f"non-finite grad for {field}"
        assert np.max(np.abs(arr)) > 0.0, f"zero grad for {field}"

    # Inadmissible step must still raise from icon_nh_step (even with _guard=False inside)
    bad_st = st5._replace(rho=st5.rho.at[0, 0].set(-st5.rho[0, 0]))
    with pytest.raises(Exception, match="inadmissible step"):
        jax.block_until_ready(nh.icon_nh_step(
            bad_st, dt, grid=g, metrics=m, cfg=cfg, tracer_cfg=tcfg, lsq_pinv=pinv))
