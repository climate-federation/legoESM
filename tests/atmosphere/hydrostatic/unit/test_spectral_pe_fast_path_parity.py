"""Parity, conservation, and AD tests for the spectral dycore fast paths.

Pins every algebraic/batching optimization introduced to speed up the spectral
dycore against its un-fused reference to round-off (fp64):

1. ``sh_analysis_multi_3d`` vs standalone ``sh_analysis*_3d`` (GEMM on/off,
   chunked, and ``jax.grad``).
2. ``si_correction`` with precomputed grouped-by-n ``si_matrices_inv`` vs the
   dense ``linalg.solve`` reference (forward + leapfrog predictors + AD).
3. ``_layer_sums_from_ps_hat`` vs full 3D ``_layer_sums`` (sigma + hybrid).
4. ``mountain_torque`` vs ``spectral_gradient_3d`` reference.
5. Fully-JITted ``leapfrog_si`` step: conservation of mass/energy/momentum
   plus dynamic ``target_mass`` updates via ``set_target_mass``.
6. Batched multi-tracer ``spectral_pe_tendencies``: conservation + ``jax.grad``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import (
    create_gaussian_grid,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_dmu_3d,
    sh_analysis_multi_3d,
    sh_analysis_oc2_3d,
    sh_analysis_oc2_dmu_3d,
    sh_synthesis,
    sh_synthesis_3d,
    sh_synthesis_H_3d,
    sh_synthesis_uv_and_scalars_3d,
    spectral_gradient_3d,
)
from legoesm.grids.vertical import (
    create_hybrid_coordinate,
    create_sigma_coordinate,
)
from legoesm.timestepping.semi_implicit import precompute_si_matrices, si_correction


@pytest.fixture(autouse=True)
def _fp64_policy():
    orig_pol = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(orig_pol)


@pytest.mark.parametrize("sh_gemm", ["1", "0"])
@pytest.mark.parametrize("chunk", ["0", "3"])
def test_sh_analysis_multi_3d_matches_standalone(monkeypatch, sh_gemm, chunk):
    monkeypatch.setenv("LEGOESM_SH_GEMM", sh_gemm)
    monkeypatch.setenv("LEGOESM_SH_CHUNK_SIZE", chunk)
    grid = create_gaussian_grid(15)
    rng = np.random.default_rng(7)
    plain = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 5)))
    oc2 = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 4)))
    both = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 6)))
    dmu = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 3)))

    p_got, o_got, (bo_got, bd_got), d_got = sh_analysis_multi_3d(
        grid, plain=plain, oc2=oc2, oc2_dmu=both, dmu=dmu,
    )
    p_ref = sh_analysis_3d(grid, plain)
    o_ref = sh_analysis_oc2_3d(grid, oc2)
    bo_ref, bd_ref = sh_analysis_oc2_dmu_3d(grid, both)
    d_ref = sh_analysis_dmu_3d(grid, dmu)

    for got, ref in (
        (p_got, p_ref), (o_got, o_ref), (bo_got, bo_ref),
        (bd_got, bd_ref), (d_got, d_ref),
    ):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-12)


def test_sh_analysis_multi_3d_grad_matches_standalone(monkeypatch):
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    grid = create_gaussian_grid(12)
    rng = np.random.default_rng(11)
    a = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 3)))
    b = jnp.asarray(rng.standard_normal((grid.n_lat, grid.n_lon, 2)))

    def loss_multi(x, y):
        p, _, (bo, bd), _ = sh_analysis_multi_3d(grid, plain=x, oc2_dmu=y)
        return jnp.sum(jnp.abs(p) ** 2) + jnp.sum(jnp.abs(bo) ** 2) + jnp.sum(jnp.abs(bd) ** 2)

    def loss_ref(x, y):
        p = sh_analysis_3d(grid, x)
        bo, bd = sh_analysis_oc2_dmu_3d(grid, y)
        return jnp.sum(jnp.abs(p) ** 2) + jnp.sum(jnp.abs(bo) ** 2) + jnp.sum(jnp.abs(bd) ** 2)

    g_multi = jax.grad(loss_multi, argnums=(0, 1))(a, b)
    g_ref = jax.grad(loss_ref, argnums=(0, 1))(a, b)
    for gm, gr in zip(g_multi, g_ref):
        np.testing.assert_allclose(np.asarray(gm), np.asarray(gr), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("predictor", ["forward", "leapfrog"])
def test_si_correction_grouped_inv_matches_solve_and_grad(predictor):
    grid = create_gaussian_grid(21)
    sigma = create_sigma_coordinate(8)
    dt = 1200.0
    si_data = precompute_si_matrices(grid, sigma, T_ref=300.0, alpha=0.5, dt=dt)
    assert si_data.si_matrices_inv is not None

    base = baroclinic_wave_init_spectral(grid, sigma)
    rng = np.random.default_rng(19)
    pert_div = jnp.asarray(
        1e-6 * (rng.standard_normal(base.div_hat.data.shape)
                + 1j * rng.standard_normal(base.div_hat.data.shape))
    )
    state_exp = base._replace(div_hat=base.div_hat.replace(data=base.div_hat.data + pert_div))

    # Independent dense gathered linalg.solve reference (original algorithm).
    def si_reference(st_exp):
        alpha = si_data.alpha
        matrices = si_data.si_matrices[grid.ls]
        I_nlev = jnp.eye(matrices.shape[-1], dtype=matrices.dtype)
        M_D_old = jnp.einsum(
            "...ij,...j->...i", matrices - I_nlev, base.div_hat.data,
            precision="highest",
        )
        if predictor == "forward":
            rhs = st_exp.div_hat.data - ((1.0 - alpha) / alpha) * M_D_old
        else:
            rhs = st_exp.div_hat.data + M_D_old
        div_corr = jnp.linalg.solve(matrices, rhs[..., None]).squeeze(-1)
        delta_div = (
            div_corr - base.div_hat.data
            if predictor == "forward"
            else div_corr - st_exp.div_hat.data
        )
        T_corr = st_exp.T_hat.data - alpha * dt * jnp.matmul(
            delta_div, si_data.tau.T, precision="highest",
        )
        lnps_corr = st_exp.lnps_hat.data - alpha * dt * jnp.sum(
            delta_div * si_data.dsigma[None, :], axis=-1,
        ) / si_data.sigma_range
        return div_corr, T_corr, lnps_corr

    out_fast = si_correction(state_exp, base, si_data, grid, dt, predictor=predictor)
    ref_div, ref_T, ref_lnps = si_reference(state_exp)
    for got, ref in (
        (out_fast.div_hat.data, ref_div),
        (out_fast.T_hat.data, ref_T),
        (out_fast.lnps_hat.data, ref_lnps),
    ):
        np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-13)

    # Exact AD parity against the independent gathered linalg.solve reference
    def obj_fast(div_arr):
        st = state_exp._replace(div_hat=state_exp.div_hat.replace(data=div_arr))
        res = si_correction(st, base, si_data, grid, dt, predictor=predictor)
        return (
            jnp.sum(jnp.abs(res.div_hat.data) ** 2)
            + jnp.sum(jnp.abs(res.T_hat.data) ** 2)
            + jnp.sum(jnp.abs(res.lnps_hat.data) ** 2)
        )

    def obj_ref(div_arr):
        st = state_exp._replace(div_hat=state_exp.div_hat.replace(data=div_arr))
        d_c, t_c, p_c = si_reference(st)
        return (
            jnp.sum(jnp.abs(d_c) ** 2)
            + jnp.sum(jnp.abs(t_c) ** 2)
            + jnp.sum(jnp.abs(p_c) ** 2)
        )

    g_fast = jax.grad(obj_fast)(state_exp.div_hat.data)
    g_ref = jax.grad(obj_ref)(state_exp.div_hat.data)
    np.testing.assert_allclose(np.asarray(g_fast), np.asarray(g_ref), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("coord_kind", ["sigma", "hybrid"])
def test_layer_sums_from_ps_hat_matches_full_3d(coord_kind):
    grid = create_gaussian_grid(21)
    if coord_kind == "sigma":
        coord = create_sigma_coordinate(8)
    else:
        s = np.linspace(0.01, 1.0, 9)
        A_half = 0.3 * s * (1.0 - s) + 0.01 * (1.0 - s)
        B_half = s - A_half
        B_half[0] = 0.0
        B_half[-1] = 1.0
        A_half[-1] = 0.0
        coord = create_hybrid_coordinate(8, jnp.asarray(A_half), jnp.asarray(B_half))
    rng = np.random.default_rng(23)
    p_s = jnp.asarray(1.0e5 * (1.0 + 0.05 * rng.standard_normal((grid.n_lat, grid.n_lon))))
    x_hat = jnp.asarray(
        rng.standard_normal((grid.n_sh, 8)) + 1j * rng.standard_normal((grid.n_sh, 8))
    )
    w = grid.grid_area[..., None] * coord.layer_thickness_dp(p_s)
    ps_hat = sh_analysis(grid, p_s)

    got = pe._layer_sums_from_ps_hat(x_hat, ps_hat, coord, grid)
    ref = pe._layer_sums(x_hat, w, grid)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-12, atol=1e-10)


def test_mountain_torque_matches_spectral_gradient_3d():
    grid = create_gaussian_grid(21)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    phis_hat = sh_analysis(grid, jnp.asarray(constants.g * 2000.0 * np.cos(lat) ** 2 * np.sin(2 * lon)))
    p_s = jnp.asarray(1.0e5 * (1.0 + 0.03 * np.cos(lat) * np.cos(2 * lon)))

    got = pe.mountain_torque(phis_hat, p_s, grid)
    slope = spectral_gradient_3d(grid, phis_hat[:, None])[0][..., 0]
    ref = -grid.radius * jnp.sum(grid.grid_area * grid.cos_lat[:, None] * p_s * slope)
    assert abs(float(ref)) > 1e20
    np.testing.assert_allclose(float(got), float(ref), rtol=1e-13, atol=1e-12)


def test_leapfrog_si_jitted_conserves_and_honors_target_mass():
    grid = create_gaussian_grid(21)
    sigma = create_sigma_coordinate(8)
    start = baroclinic_wave_init_spectral(grid, sigma)
    cfg = pe.SpectralPEConfig(
        hyperdiff_coeff=2e17,
        semi_implicit=True,
        time_integrator="leapfrog_si",
        implicit_hyperdiff=True,
        spectral_filter_strength=0.01,
        dealiasing_fraction=2.0 / 3.0,
    )
    model = pe.SpectralPrimitiveEquationModel(grid, sigma, cfg)
    s = start
    for _ in range(6):
        s = model.step(s, 1200.0)
    m0, e0, spin0 = pe.integrals(start, grid, sigma)
    m1, e1, spin1 = pe.integrals(s, grid, sigma)
    assert abs(float(m1 / m0) - 1.0) < 1e-13
    assert abs(float(e1 / e0) - 1.0) < 1e-13
    p_s = jnp.exp(sh_synthesis(grid, start.lnps_hat.data))
    arm = float(jnp.sum(grid.grid_area * grid.radius * grid.cos_lat[:, None] * p_s))
    assert abs(float(spin1 - spin0)) / arm < 1e-10

    # Anchored mass target must remain dynamic (traced), not baked at trace time:
    # compile Euler startup (s1), compile leapfrog body (s2), then mutate the
    # target twice with identical shape/dtype and verify the compiled body honors it.
    cfg_m = cfg._replace(fix_mass=True, anchor_mass_to_initial=True)
    m_model = pe.SpectralPrimitiveEquationModel(grid, sigma, cfg_m)
    m_init = float(m_model.compute_mass(start))
    s1 = m_model.step(start, 1200.0)
    s2 = m_model.step(s1, 1200.0)
    np.testing.assert_allclose(float(m_model.compute_mass(s2)), m_init, rtol=1e-12)
    target_a = m_init * 1.001
    m_model.set_target_mass(jnp.asarray(target_a, dtype=jnp.float64))
    s3 = m_model.step(s2, 1200.0)
    np.testing.assert_allclose(float(m_model.compute_mass(s3)), target_a, rtol=1e-12)
    target_b = m_init * 0.998
    m_model.set_target_mass(jnp.asarray(target_b, dtype=jnp.float64))
    s4 = m_model.step(s3, 1200.0)
    np.testing.assert_allclose(float(m_model.compute_mass(s4)), target_b, rtol=1e-12)


def test_batched_multi_tracer_tendencies_conserve_and_differentiate():
    grid = create_gaussian_grid(21)
    sigma = create_sigma_coordinate(8)
    base = baroclinic_wave_init_spectral(grid, sigma)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    sig = np.asarray(sigma.sigma_full)[None, None, :]
    cfg = pe.SpectralPEConfig(hyperdiff_coeff=2e17)

    # 1. Passive tracers: batched 3-tracer run must match 3 independent single-tracer
    # runs (detects any channel offset/swap bug) AND satisfy global mass-rate conservation.
    passive = {
        "tr_a": Field(
            data=jnp.asarray(0.01 * np.cos(lat)[:, :, None] ** 2 * sig ** 2),
            name="tr_a", dims=("lat", "lon", "level"), units="kg/kg",
        ),
        "tr_b": Field(
            data=jnp.asarray(1e-4 * (1.0 + 0.3 * np.sin(2 * lon))[:, :, None] * sig),
            name="tr_b", dims=("lat", "lon", "level"), units="kg/kg",
        ),
        "tr_c": Field(
            data=jnp.asarray(5e-5 * (1.0 + 0.2 * np.cos(3 * lon))[:, :, None] * (1.0 - 0.5 * sig)),
            name="tr_c", dims=("lat", "lon", "level"), units="kg/kg",
        ),
    }
    tend_batch = pe.spectral_pe_tendencies(base._replace(tracers=passive), grid, sigma, cfg)
    p_s = jnp.exp(sh_synthesis(grid, base.lnps_hat.data))
    dlnps_eff = sh_synthesis(grid, tend_batch.lnps_hat.data)
    dp = sigma.layer_thickness_dp(p_s)
    ddp = (p_s * dlnps_eff)[..., None] * sigma.dsigma
    area = grid.grid_area[..., None]
    for name, field in passive.items():
        tend_single = pe.spectral_pe_tendencies(
            base._replace(tracers={name: field}), grid, sigma, cfg,
        )
        np.testing.assert_allclose(
            np.asarray(tend_batch.tracers[name].data),
            np.asarray(tend_single.tracers[name].data),
            rtol=1e-12, atol=1e-16,
        )
        q = field.data
        dq = tend_batch.tracers[name].data
        mass_rate = float(jnp.sum(area * (dp * dq + q * ddp)))
        scale = float(jnp.sum(area * dp * jnp.abs(q))) / 1800.0
        assert abs(mass_rate) <= 1e-12 * scale

    # 2. Moist tracers + AD
    tracers = {
        "q_v": passive["tr_a"].replace(name="q_v"),
        "q_c": passive["tr_b"].replace(name="q_c"),
        "q_r": passive["tr_c"].replace(name="q_r"),
    }
    state = base._replace(tracers=tracers)
    tend = pe.spectral_pe_tendencies(state, grid, sigma, cfg)
    for k in tracers:
        assert jnp.all(jnp.isfinite(tend.tracers[k].data))

    def loss(qv_arr):
        st = state._replace(tracers={**tracers, "q_v": tracers["q_v"].replace(data=qv_arr)})
        t = pe.spectral_pe_tendencies(st, grid, sigma, cfg)
        return (
            jnp.sum(t.tracers["q_v"].data ** 2)
            + jnp.sum(jnp.abs(t.vor_hat.data) ** 2)
            + jnp.sum(jnp.abs(t.div_hat.data) ** 2)
            + jnp.sum(jnp.abs(t.T_hat.data) ** 2)
        )

    g = jax.grad(loss)(tracers["q_v"].data)
    assert jnp.all(jnp.isfinite(g)) and float(jnp.max(jnp.abs(g))) > 0.0


@pytest.mark.parametrize("coord_kind", ["sigma", "hybrid"])
def test_without_sources_parseval_matches_uv_synthesis_and_grad(coord_kind):
    grid = create_gaussian_grid(21)
    if coord_kind == "sigma":
        coord = create_sigma_coordinate(8)
    else:
        s = np.linspace(0.01, 1.0, 9)
        A_half = 0.3 * s * (1.0 - s) + 0.01 * (1.0 - s)
        B_half = s - A_half
        B_half[0] = 0.0
        B_half[-1] = 1.0
        A_half[-1] = 0.0
        coord = create_hybrid_coordinate(8, jnp.asarray(A_half), jnp.asarray(B_half))
    state = baroclinic_wave_init_spectral(grid, coord)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    phis_hat = sh_analysis(
        grid, jnp.asarray(constants.g * 1500.0 * np.cos(lat) ** 2 * np.sin(2 * lon)),
    )
    state = state._replace(phis_hat=state.phis_hat.replace(data=phis_hat))

    from legoesm.grids.gaussian import sh_synthesis_3d, uv_from_vordiv_3d
    u_cos, v_cos = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    T = sh_synthesis_3d(grid, state.T_hat.data)
    p_s = jnp.exp(sh_synthesis(grid, state.lnps_hat.data))
    phis = sh_synthesis(grid, state.phis_hat.data)
    dphis_dlon = sh_synthesis(grid, (1j * grid.ms) * state.phis_hat.data)

    rng = np.random.default_rng(41)
    dvor = jnp.asarray(1e-10 * (rng.standard_normal(state.vor_hat.data.shape)
                                + 1j * rng.standard_normal(state.vor_hat.data.shape)))
    ddiv = jnp.asarray(1e-10 * (rng.standard_normal(state.div_hat.data.shape)
                                + 1j * rng.standard_normal(state.div_hat.data.shape)))
    dT = jnp.asarray(1e-5 * (rng.standard_normal(state.T_hat.data.shape)
                             + 1j * rng.standard_normal(state.T_hat.data.shape)))
    dlnps = jnp.asarray(1e-7 * (rng.standard_normal(state.lnps_hat.data.shape)
                                + 1j * rng.standard_normal(state.lnps_hat.data.shape)))
    dlnps_grid = sh_synthesis(grid, dlnps)

    dp = coord.layer_thickness_dp(p_s)
    ps_hat_arr, _, (both_oc2, both_dmu), ps_cos2_dmu = sh_analysis_multi_3d(
        grid,
        plain=p_s[..., None],
        oc2_dmu=jnp.concatenate([dp * u_cos, dp * v_cos], axis=-1),
        dmu=(p_s * (grid.cos_lat[:, None] ** 2))[..., None],
    )
    nlev = 8
    wp = (both_oc2[:, :nlev], both_dmu[:, :nlev],
          both_oc2[:, nlev:], both_dmu[:, nlev:],
          ps_cos2_dmu[:, 0])

    got_vor, got_T = pe._without_sources(
        state, dvor, ddiv, dT, dlnps, u_cos, v_cos, T, p_s, grid, coord,
        phis=phis, dphis_dlon=dphis_dlon, ps_hat=ps_hat_arr[:, 0],
        dlnps_grid=dlnps_grid, wind_parseval=wp,
    )
    ref_vor, ref_T = pe._without_sources(
        state, dvor, ddiv, dT, dlnps, u_cos, v_cos, T, p_s, grid, coord,
        phis=phis, dphis_dlon=dphis_dlon, ps_hat=ps_hat_arr[:, 0],
        dlnps_grid=dlnps_grid, wind_parseval=None,
    )
    np.testing.assert_allclose(np.asarray(got_vor), np.asarray(ref_vor), rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(np.asarray(got_T), np.asarray(ref_T), rtol=1e-12, atol=1e-14)

    # Full AD parity rebuilding the cached spectra inside the differentiated fn.
    def obj(vor_h, div_h, lnps_h, dv, dd, use_parseval):
        u_c, v_c = uv_from_vordiv_3d(grid, vor_h, div_h)
        ps = jnp.exp(sh_synthesis(grid, lnps_h))
        dp_l = coord.layer_thickness_dp(ps)
        ps_h_arr, _, (b_oc2, b_dmu), ps_c2_dmu = sh_analysis_multi_3d(
            grid,
            plain=ps[..., None],
            oc2_dmu=jnp.concatenate([dp_l * u_c, dp_l * v_c], axis=-1),
            dmu=(ps * (grid.cos_lat[:, None] ** 2))[..., None],
        )
        wp_l = (
            (b_oc2[:, :nlev], b_dmu[:, :nlev],
             b_oc2[:, nlev:], b_dmu[:, nlev:], ps_c2_dmu[:, 0])
            if use_parseval else None
        )
        out_v, out_t = pe._without_sources(
            state, dv, dd, dT, dlnps, u_c, v_c, T, ps, grid, coord,
            phis=phis, dphis_dlon=dphis_dlon, ps_hat=ps_h_arr[:, 0],
            dlnps_grid=dlnps_grid, wind_parseval=wp_l,
        )
        return jnp.sum(jnp.abs(out_v) ** 2) + jnp.sum(jnp.abs(out_t) ** 2)

    args = (state.vor_hat.data, state.div_hat.data, state.lnps_hat.data, dvor, ddiv)
    g_fast = jax.grad(lambda *a: obj(*a, True), argnums=(0, 1, 2, 3, 4))(*args)
    g_ref = jax.grad(lambda *a: obj(*a, False), argnums=(0, 1, 2, 3, 4))(*args)
    for gf, gr in zip(g_fast, g_ref):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-11, atol=1e-14)


def test_mixed_precision_sh_analysis_and_fp32_conservation_paths():
    set_policy(PrecisionPolicy.fp32())
    grid32 = create_gaussian_grid(15, run_dtype=jnp.float32)
    sigma32 = create_sigma_coordinate(6)
    rng = np.random.default_rng(77)

    # 1. Mixed-dtype sh_analysis_multi_3d must NOT promote fp32 dynamical fields.
    plain32 = jnp.asarray(rng.standard_normal((grid32.n_lat, grid32.n_lon, 3)), dtype=jnp.float32)
    oc2_64 = jnp.asarray(rng.standard_normal((grid32.n_lat, grid32.n_lon, 2)), dtype=jnp.float64)
    p_hat, o_hat, _, _ = sh_analysis_multi_3d(grid32, plain=plain32, oc2=oc2_64)
    assert p_hat.dtype == jnp.complex64
    assert o_hat.dtype == jnp.complex128

    # 2. Mixed-precision tracers (fp32 + fp64 together on fp32 dynamics):
    # dynamical tendencies stay complex64 AND the fp32 tracer stays float32
    # while the fp64 tracer stays float64.
    st32 = baroclinic_wave_init_spectral(grid32, sigma32)
    st32 = jax.tree.map(
        lambda x: x.astype(jnp.complex64) if jnp.iscomplexobj(x) else x, st32,
    )
    tr_mix = {
        "q_32": Field(
            data=jnp.full((grid32.n_lat, grid32.n_lon, 6), 2e-3, dtype=jnp.float32),
            name="q_32", dims=("lat", "lon", "level"), units="kg/kg",
        ),
        "q_64": Field(
            data=jnp.full((grid32.n_lat, grid32.n_lon, 6), 1e-3, dtype=jnp.float64),
            name="q_64", dims=("lat", "lon", "level"), units="kg/kg",
        ),
    }
    t_dry = pe.spectral_pe_tendencies(st32, grid32, sigma32, pe.SpectralPEConfig())
    t_tr = pe.spectral_pe_tendencies(
        st32._replace(tracers=tr_mix), grid32, sigma32, pe.SpectralPEConfig(),
    )
    assert t_tr.vor_hat.data.dtype == t_dry.vor_hat.data.dtype == jnp.complex64
    assert t_tr.T_hat.data.dtype == t_dry.T_hat.data.dtype == jnp.complex64
    assert t_tr.tracers["q_32"].data.dtype == jnp.float32
    assert t_tr.tracers["q_64"].data.dtype == jnp.float64

    # 2b. Real-valued nonzero m=1 terrain spectrum must produce nonzero mountain_torque.
    idx_11 = int(np.where((np.asarray(grid32.ls) == 1) & (np.asarray(grid32.ms) == 1))[0][0])
    phis_real = jnp.zeros((grid32.n_sh,), dtype=jnp.float64).at[idx_11].set(5000.0)
    lat32, lon32 = np.asarray(grid32.lat2d), np.asarray(grid32.lon2d)
    ps_var = jnp.asarray(1e5 * (1.0 + 0.05 * np.cos(lat32) * np.sin(lon32)), dtype=jnp.float64)
    tq_real = pe.mountain_torque(phis_real, ps_var, grid32)
    tq_cplx = pe.mountain_torque(phis_real.astype(jnp.complex128), ps_var, grid32)
    assert abs(float(tq_real)) > 1e19
    np.testing.assert_allclose(float(tq_real), float(tq_cplx), rtol=1e-13, atol=1e-12)

    # 3. _without_mass_source_and_grid matches synthesis of returned out_hat in fp32.
    dlnps32 = jnp.asarray(
        1e-6 * (rng.standard_normal(st32.lnps_hat.data.shape)
                + 1j * rng.standard_normal(st32.lnps_hat.data.shape)),
        dtype=jnp.complex64,
    )
    out_hat, out_grid = pe._without_mass_source_and_grid(
        st32.lnps_hat.data, dlnps32, grid32,
    )
    ref_grid = sh_synthesis(grid32, out_hat)
    assert out_grid.dtype == ref_grid.dtype
    np.testing.assert_allclose(np.asarray(out_grid), np.asarray(ref_grid), rtol=1e-6, atol=1e-11)

    # 4. fp32 return_damping_loss with filter_lnps=True, heating=False keeps
    # fp64 accumulator precision (energy preserved to fp32 storage precision).
    sf32 = jnp.exp(-0.05 * (grid32.ls / grid32.n_max) ** 4).astype(jnp.float32)
    st32_damped = pe.apply_spectral_filter_to_state(st32, sf32, filter_lnps=True)
    out_d = pe.return_damping_loss(st32, st32_damped, grid32, sigma32, heating=False)
    from legoesm.grids.gaussian import sh_synthesis_3d
    T0 = sh_synthesis_3d(grid32, st32.T_hat.data).astype(jnp.float64)
    T1 = sh_synthesis_3d(grid32, out_d.T_hat.data).astype(jnp.float64)
    w0 = grid32.grid_area[..., None].astype(jnp.float64) * pe.layer_mass(st32, grid32, sigma32).astype(jnp.float64)
    w1 = grid32.grid_area[..., None].astype(jnp.float64) * pe.layer_mass(out_d, grid32, sigma32).astype(jnp.float64)
    e0 = float(jnp.sum(w0 * T0))
    e1 = float(jnp.sum(w1 * T1))
    assert abs(e1 - e0) / abs(e0) < 1e-6


@pytest.mark.parametrize("filter_lnps", [False, True])
def test_return_damping_loss_integrals_and_batched_sums_parity(filter_lnps):
    grid = create_gaussian_grid(21)
    sigma = create_sigma_coordinate(8)
    s0 = baroclinic_wave_init_spectral(grid, sigma)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    phis_hat = sh_analysis(
        grid, jnp.asarray(constants.g * 1200.0 * np.cos(lat) ** 2 * np.sin(2 * lon)),
    )
    s0 = s0._replace(phis_hat=s0.phis_hat.replace(data=phis_hat))
    sf = jnp.exp(-0.05 * (grid.ls / grid.n_max) ** 4)
    s1 = pe.apply_spectral_filter_to_state(s0, sf, filter_lnps=filter_lnps)

    out, tots = pe.return_damping_loss(
        s0, s1, grid, sigma, heating=True, return_integrals=True,
    )
    tots_ref = pe.integrals(out, grid, sigma)
    for got, ref in zip(tots, tots_ref):
        np.testing.assert_allclose(float(got), float(ref), rtol=1e-13, atol=1e-12)

    # _sums_batch & _with_integrals_batch parity
    batch_sums = pe._sums_batch((s0, s1), grid, sigma)
    for st, bs in zip((s0, s1), batch_sums):
        ref_s = pe._sums(st, grid, sigma, constants.c_pd)
        for g, r in zip(bs, ref_s):
            np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-13, atol=1e-12)

    t0, t1 = batch_sums[0][:3], batch_sums[1][:3]
    out_b = pe._with_integrals_batch((s1, s0), (t0, t1), grid, sigma)
    out_r = (
        pe.with_integrals(s1, t0, grid, sigma),
        pe.with_integrals(s0, t1, grid, sigma),
    )
    for ob, or_ in zip(out_b, out_r):
        for name in ("vor_hat", "div_hat", "T_hat", "lnps_hat"):
            np.testing.assert_allclose(
                np.asarray(getattr(ob, name).data),
                np.asarray(getattr(or_, name).data),
                rtol=1e-13, atol=1e-13,
            )


@pytest.mark.parametrize("sh_gemm", ["1", "0"])
@pytest.mark.parametrize("chunk", ["0", "3"])
def test_sh_synthesis_uv_and_scalars_3d_matches_standalone_and_grad(monkeypatch, sh_gemm, chunk):
    monkeypatch.setenv("LEGOESM_SH_GEMM", sh_gemm)
    monkeypatch.setenv("LEGOESM_SH_CHUNK_SIZE", chunk)
    grid = create_gaussian_grid(15)
    rng = np.random.default_rng(53)
    vor = jnp.asarray(rng.standard_normal((grid.n_sh, 4)) + 1j * rng.standard_normal((grid.n_sh, 4)))
    div = jnp.asarray(rng.standard_normal((grid.n_sh, 4)) + 1j * rng.standard_normal((grid.n_sh, 4)))
    sp = jnp.asarray(rng.standard_normal((grid.n_sh, 5)) + 1j * rng.standard_normal((grid.n_sh, 5)))
    sh = jnp.asarray(rng.standard_normal((grid.n_sh, 2)) + 1j * rng.standard_normal((grid.n_sh, 2)))

    u_got, v_got, sp_got, sh_got = sh_synthesis_uv_and_scalars_3d(
        grid, vor, div, scalars_pnm=sp, scalars_hnm=sh,
    )
    a = grid.radius
    psi = grid.ilap[:, None] * vor
    chi = grid.ilap[:, None] * div
    im = (1j * grid.ms)[:, None]
    u_ref = sh_synthesis_H_3d(grid, psi) / a + sh_synthesis_3d(grid, im * chi) / a
    v_ref = sh_synthesis_3d(grid, im * psi) / a - sh_synthesis_H_3d(grid, chi) / a
    sp_ref = sh_synthesis_3d(grid, sp)
    sh_ref = sh_synthesis_H_3d(grid, sh)

    for g, r in ((u_got, u_ref), (v_got, v_ref), (sp_got, sp_ref), (sh_got, sh_ref)):
        np.testing.assert_allclose(np.asarray(g), np.asarray(r), rtol=1e-12, atol=1e-12)

    if sh_gemm == "1" and chunk == "0":
        def loss_fast(vo, di, s_p, s_h):
            uc, vc, pg, hg = sh_synthesis_uv_and_scalars_3d(
                grid, vo, di, scalars_pnm=s_p, scalars_hnm=s_h,
            )
            return jnp.sum(uc ** 2) + jnp.sum(vc ** 2) + jnp.sum(pg ** 2) + jnp.sum(hg ** 2)

        def loss_ref(vo, di, s_p, s_h):
            ps = grid.ilap[:, None] * vo
            ch = grid.ilap[:, None] * di
            uc = sh_synthesis_H_3d(grid, ps) / a + sh_synthesis_3d(grid, im * ch) / a
            vc = sh_synthesis_3d(grid, im * ps) / a - sh_synthesis_H_3d(grid, ch) / a
            return (
                jnp.sum(uc ** 2) + jnp.sum(vc ** 2)
                + jnp.sum(sh_synthesis_3d(grid, s_p) ** 2)
                + jnp.sum(sh_synthesis_H_3d(grid, s_h) ** 2)
            )

        g_fast = jax.grad(loss_fast, argnums=(0, 1, 2, 3))(vor, div, sp, sh)
        g_ref = jax.grad(loss_ref, argnums=(0, 1, 2, 3))(vor, div, sp, sh)
        for gf, gr in zip(g_fast, g_ref):
            np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-11, atol=1e-11)


def test_sh_synthesis_uv_mixed_precision_and_real_coefficients():
    from legoesm.grids.gaussian import uv_from_vordiv_3d
    grid = create_gaussian_grid(15)
    rng = np.random.default_rng(83)
    # 1. Mixed-precision (complex64, complex128) wind pair must NOT recurse.
    vor64 = jnp.asarray(
        rng.standard_normal((grid.n_sh, 3)) + 1j * rng.standard_normal((grid.n_sh, 3)),
        dtype=jnp.complex64,
    )
    div128 = jnp.asarray(
        rng.standard_normal((grid.n_sh, 3)) + 1j * rng.standard_normal((grid.n_sh, 3)),
        dtype=jnp.complex128,
    )
    u_got, v_got = uv_from_vordiv_3d(grid, vor64, div128)
    u_ref, v_ref = uv_from_vordiv_3d(grid, vor64.astype(jnp.complex128), div128)
    assert u_got.dtype == jnp.float64 and v_got.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(u_got), np.asarray(u_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(v_got), np.asarray(v_ref), rtol=1e-13, atol=1e-13)

    # 1b. Two complex64 wind spectra on an fp64 grid must preserve fp64 ilap promotion.
    div64 = div128.astype(jnp.complex64)
    u_c64, v_c64 = uv_from_vordiv_3d(grid, vor64, div64)
    u_ref64 = (
        sh_synthesis_H_3d(grid, grid.ilap[:, None] * vor64) / grid.radius
        + sh_synthesis_3d(grid, (1j * grid.ms)[:, None] * (grid.ilap[:, None] * div64)) / grid.radius
    )
    v_ref64 = (
        sh_synthesis_3d(grid, (1j * grid.ms)[:, None] * (grid.ilap[:, None] * vor64)) / grid.radius
        - sh_synthesis_H_3d(grid, grid.ilap[:, None] * div64) / grid.radius
    )
    assert u_c64.dtype == jnp.float64 and v_c64.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(u_c64), np.asarray(u_ref64), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(v_c64), np.asarray(v_ref64), rtol=1e-11, atol=1e-11)

    # 2. Real-valued nonzero m=1 divergence coefficient must produce nonzero dchi/dlon in u_cos.
    div_real = jnp.zeros((grid.n_sh, 2), dtype=jnp.float64)
    idx_11 = int(np.where((np.asarray(grid.ls) == 1) & (np.asarray(grid.ms) == 1))[0][0])
    div_real = div_real.at[idx_11, :].set(1.0)
    vor_real = jnp.zeros_like(div_real)
    u_r, v_r = uv_from_vordiv_3d(grid, vor_real, div_real)
    u_c, v_c = uv_from_vordiv_3d(
        grid, vor_real.astype(jnp.complex128), div_real.astype(jnp.complex128),
    )
    assert float(jnp.max(jnp.abs(u_r))) > 1.0
    np.testing.assert_allclose(np.asarray(u_r), np.asarray(u_c), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(v_r), np.asarray(v_c), rtol=1e-13, atol=1e-13)

    # 3. Low-precision (fp32) passive tracer on fp64 dynamical state matches standalone advection.
    sigma = create_sigma_coordinate(4)
    st64 = baroclinic_wave_init_spectral(grid, sigma)
    lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    q32 = jnp.asarray(
        1e-3 * (1.0 + 0.01 * np.sin(2 * lon) * np.cos(lat))[:, :, None]
        * np.ones((1, 1, 4)),
        dtype=jnp.float32,
    )
    st_tr = st64._replace(tracers={
        "q_low": Field(data=q32, name="q_low", dims=("lat", "lon", "level"), units="kg/kg"),
    })
    t_got = pe.spectral_pe_tendencies(st_tr, grid, sigma, pe.SpectralPEConfig())
    assert jnp.all(jnp.isfinite(t_got.tracers["q_low"].data))
    # Verify promoted precision prevented underflow/cancellation error vs fp64 tracer
    st_tr64 = st64._replace(tracers={
        "q_low": Field(
            data=q32.astype(jnp.float64), name="q_low",
            dims=("lat", "lon", "level"), units="kg/kg",
        ),
    })
    t_ref = pe.spectral_pe_tendencies(st_tr64, grid, sigma, pe.SpectralPEConfig())
    np.testing.assert_allclose(
        np.asarray(t_got.tracers["q_low"].data),
        np.asarray(t_ref.tracers["q_low"].data),
        rtol=1e-6, atol=1e-14,
    )



