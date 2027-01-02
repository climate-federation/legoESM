"""Exact-parity, AD, conservation, and fallback tests for LES/CRM plane fast paths."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.compressible_euler import CompressibleEulerConfig
from legoesm.atmosphere.dynamics.les import (
    compressible_euler_plane as cep,
    plane_fd_advection as pfa,
    plane_operators as pops,
    pseudo_incompressible_plane as pip,
    pseudo_incompressible_poisson as ppois,
    spectral_les_plane as sles,
    spectral_plane as spl,
)
from legoesm.core.spectral_plane_ops import to_phys, to_spec
from legoesm.grids.plane import create_plane_grid
from legoesm.grids.vertical import create_height_coordinate


def _assert_close(got, ref, *, rtol=1e-12, atol=1e-12, label=""):
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(ref),
        rtol=rtol, atol=atol, equal_nan=False, err_msg=label,
    )


def _make_cep_case(ny=8, nx=8, nz=6, n_tr=4, seed=13):
    rng = np.random.default_rng(seed)
    grid = create_plane_grid(nx=nx, ny=ny, nlev=nz, dx=1000.0, dy=1000.0)
    hc = create_height_coordinate(nz, H=12000.0)
    tm = cep.make_flat_plane_terrain_metric(grid, hc)
    st0 = cep.make_rest_state(grid, hc)
    st = st0._replace(
        u=st0.u.replace(data=jnp.asarray(rng.normal(0.0, 2.0, (ny, nx, nz)))),
        v=st0.v.replace(data=jnp.asarray(rng.normal(0.0, 2.0, (ny, nx, nz)))),
        w=st0.w.replace(
            data=jnp.asarray(rng.normal(0.0, 0.2, (ny, nx, nz + 1))).at[..., (0, -1)].set(0.0),
        ),
        theta_prime=st0.theta_prime.replace(data=jnp.asarray(rng.normal(0.0, 0.4, (ny, nx, nz)))),
        rho_prime=st0.rho_prime.replace(data=jnp.asarray(rng.normal(0.0, 1e-3, (ny, nx, nz)))),
        tracers=st0.tracers.replace(
            data=jnp.asarray(rng.uniform(1e-5, 5e-3, (ny, nx, nz, n_tr))),
        ),
    )
    return grid, hc, tm, st


def test_cep_vlast_operators_and_variable_k_diffusion_parity():
    """Verify direct vlast operators, _variable_K_diffusion_vlast, and batched
    tracer diffusion match unbatched references and satisfy conservation/dissipation."""
    grid, hc, tm, st = _make_cep_case()
    u, v, th, tr = st.u.data, st.v.data, st.theta_prime.data, st.tracers.data
    rng = np.random.default_rng(21)
    K = jnp.asarray(rng.uniform(0.5, 5.0, u.shape))

    # Bitwise parity vs moveaxis + plane_operators
    for fn, op3 in (
        (cep.grad_x_vlast, pops.grad_x_3d),
        (cep.grad_y_vlast, pops.grad_y_3d),
        (cep.laplacian_vlast, pops.laplacian_3d),
    ):
        ref = jnp.moveaxis(op3(jnp.moveaxis(th, -1, 0), grid), 0, -1)
        np.testing.assert_array_equal(np.asarray(fn(th, grid)), np.asarray(ref))
    for fn, op3 in (
        (cep.divergence_vlast, pops.divergence_3d),
        (cep.curl_vlast, pops.curl_3d),
    ):
        ref = jnp.moveaxis(
            op3(jnp.moveaxis(u, -1, 0), jnp.moveaxis(v, -1, 0), grid), 0, -1,
        )
        np.testing.assert_array_equal(np.asarray(fn(u, v, grid)), np.asarray(ref))

    # Shape validation still raises ValueError on mismatched dims
    with pytest.raises(ValueError):
        cep.grad_x_vlast(th[:, :, 0], grid)
    with pytest.raises(ValueError):
        cep.divergence_vlast(u, v[:-1], grid)

    # Independent unbatched variable-K diffusion oracle
    def _ref_vark(f, k):
        kxp = 0.5 * (k + jnp.roll(k, -1, axis=1))
        kxm = 0.5 * (k + jnp.roll(k, 1, axis=1))
        kyp = 0.5 * (k + jnp.roll(k, -1, axis=0))
        kym = 0.5 * (k + jnp.roll(k, 1, axis=0))
        fxp = kxp * (jnp.roll(f, -1, axis=1) - f)
        fxm = kxm * (f - jnp.roll(f, 1, axis=1))
        fyp = kyp * (jnp.roll(f, -1, axis=0) - f)
        fym = kym * (f - jnp.roll(f, 1, axis=0))
        tend = (fxp - fxm) / (grid.dx ** 2) + (fyp - fym) / (grid.dy ** 2)
        lx = fxm * (f - jnp.roll(f, 1, axis=1))
        ly = fym * (f - jnp.roll(f, 1, axis=0))
        lost = 0.5 * (
            (lx + jnp.roll(lx, -1, axis=1)) / (grid.dx ** 2)
            + (ly + jnp.roll(ly, -1, axis=0)) / (grid.dy ** 2)
        )
        return tend, lost

    t_got, l_got = cep._variable_K_diffusion_vlast(u, K, grid, return_dissipation=True)
    t_ref, l_ref = _ref_vark(u, K)
    _assert_close(t_got, t_ref, rtol=1e-14, atol=1e-14, label="varK tend")
    _assert_close(l_got, l_ref, rtol=1e-14, atol=1e-14, label="varK lost")
    # Conservation & dissipation identities
    assert abs(float(jnp.sum(t_got))) < 1e-13 * float(jnp.sum(jnp.abs(t_got)))
    _assert_close(jnp.sum(u * t_got), -jnp.sum(l_got), rtol=1e-13, atol=1e-13, label="varK energy")

    # Batched 4D tracer diffusion matches per-slot reference and rejects bad layouts
    tr_got = cep._variable_K_diffusion_vlast_tracers(tr, K, grid)
    tr_ref = jnp.stack([_ref_vark(tr[..., k], K)[0] for k in range(tr.shape[-1])], axis=-1)
    _assert_close(tr_got, tr_ref, rtol=1e-14, atol=1e-14, label="varK tracers")
    with pytest.raises(ValueError, match="K_yxz shape"):
        cep._variable_K_diffusion_vlast_tracers(tr, K[..., :1], grid)
    with pytest.raises(ValueError, match="K_yxz shape"):
        cep._variable_K_diffusion_vlast_tracers(tr[..., 0], K, grid)


def test_cep_moist_buoyancy_and_fori_acoustic_parity_and_ad():
    """Verify batched moisture_buoyancy_w_half and lax.fori_loop plane_acoustic_substeps
    match unbatched/unrolled references across primal, JVP, VJP, HVP, and planted defect."""
    grid, hc, tm, st = _make_cep_case()
    tr, th = st.tracers.data, st.theta_prime.data

    # 1. Moisture buoyancy parity (fast stacked mean vs per-field mean)
    b_fast = cep.moisture_buoyancy_w_half(tr, th, hc, cep._fast_hmean)
    b_ref = cep.moisture_buoyancy_w_half(
        tr, th, hc, lambda f: jnp.mean(f, axis=(0, 1), keepdims=True),
    )
    _assert_close(b_fast, b_ref, rtol=1e-14, atol=1e-14, label="moist buoyancy")

    # Zero-moisture must give identically 0.0
    b_zero = cep.moisture_buoyancy_w_half(jnp.zeros_like(tr), th, hc, cep._fast_hmean)
    np.testing.assert_array_equal(np.asarray(b_zero), np.zeros_like(np.asarray(b_zero)))

    # Mixed-dtype fallback (fp32 tracers + fp64 theta_prime)
    b_mix = cep.moisture_buoyancy_w_half(tr.astype(jnp.float32), th, hc, cep._fast_hmean)
    b_mix_ref = cep.moisture_buoyancy_w_half(
        tr.astype(jnp.float32), th, hc, lambda f: jnp.mean(f, axis=(0, 1), keepdims=True),
    )
    _assert_close(b_mix, b_mix_ref, rtol=1e-13, atol=1e-13, label="moist buoyancy mixed")

    # Exercise the non-CPU optimization_barrier branch of _fast_hmean even on CPU CI
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cep.jax, "default_backend", lambda: "gpu")
        _f_bar = lambda t, p: cep.moisture_buoyancy_w_half(t, p, hc, cep._fast_hmean)  # noqa: E731
        assert "optimization_barrier" in str(jax.make_jaxpr(_f_bar)(tr, th))
        b_bar = jax.jit(_f_bar)(tr, th)
    _assert_close(b_bar, b_ref, rtol=1e-13, atol=1e-13, label="moist buoyancy gpu barrier")

    # Independent Python-unrolled acoustic oracle preserving the original frozen
    # SI tridiagonal bands and pi_last damping history across substeps.
    def _unrolled_acoustic_oracle(
        state_in, dt_s, n_sub, hc_in, tm_in, cfg_in, g_in, *,
        eval_state=None, return_mass_flux=False,
    ):
        from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
            acoustic_column_kernel,
            compute_exner_perturbation,
            flux_form_si_bands,
            interface_mean,
            semi_implicit_acoustic_column_kernel,
        )
        from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
        import functools

        g_acc = cfg_in.g
        J = tm_in.jacobian
        beta = cfg_in.acoustic_off_centering
        horizontal = getattr(cfg_in, "substep_horizontal_acoustic", False)
        van_leer = getattr(cfg_in, "acoustic_theta_advection", "centered") == "van_leer"
        c_p = cep._c_pd_constant()
        dz = hc_in.dz
        theta_0, rho_0 = hc_in.theta_ref, hc_in.rho_ref
        u_o, v_o, w_o, th_o, rho_o = (
            f.data for f in (
                state_in.u, state_in.v, state_in.w,
                state_in.theta_prime, state_in.rho_prime,
            )
        )
        implicit = cfg_in.semi_implicit_acoustic
        if implicit:
            kern = functools.partial(
                semi_implicit_acoustic_column_kernel,
                precomputed_tridiag=flux_form_si_bands(
                    *sanitize_theta_rho(theta_0 + th_o, rho_0 + rho_o),
                    hc_in, J, dt_s, g_acc, cfg_in.implicit_buoyancy,
                ),
                si_w_vertical_filter_nu=float(getattr(cfg_in, "si_w_vertical_filter_nu", 0.0)),
            )
        else:
            kern = acoustic_column_kernel
        ev = state_in if eval_state is None else eval_state
        w_force = cep._acoustic_moist_buoyancy_w(ev, hc_in, cfg_in)
        if horizontal:
            scheme = getattr(cfg_in, "horizontal_advection_scheme", "upwind1")
            th_e, rho_e = ev.theta_prime.data, ev.rho_prime.data
            ex_e = hc_in.exner_ref + compute_exner_perturbation(rho_e, th_e, hc_in)
            th_x, th_y = (
                cep._theta_faces(th_e, theta_0, rho_0 + rho_e, ex_e, ax)
                for ax in (1, 0)
            )
            dv_x, dv_y = (cep._theta_departures(th_e, ax, scheme) for ax in (1, 0))
        pi_last = None
        sums = [jnp.zeros_like(u_o)] * 4
        for _ in range(int(n_sub)):
            pi_p = compute_exner_perturbation(rho_o, th_o, hc_in)
            exner = hc_in.exner_ref + pi_p
            pi_damp = None if beta == 0.0 or pi_last is None else beta * (pi_p - pi_last)
            div, gain = 0.0, 0.0
            theta, rho = theta_0 + th_o, rho_0 + rho_o
            heat = 0.0
            if horizontal:
                rho_s = sanitize_theta_rho(theta, rho)[1]
                rho_x = cep.interp_cell_to_xface_vlast(rho_s, g_in)
                rho_y = cep.interp_cell_to_yface_vlast(rho_s, g_in)
                dpi_x = cep.grad_x_vlast(pi_p, g_in)
                dpi_y = cep.grad_y_vlast(pi_p, g_in)
                du = -c_p * (theta_0 + th_x) * dpi_x
                dv = -c_p * (theta_0 + th_y) * dpi_y
                dp_dpi = c_p * rho_s * theta
                px = -dpi_x * cep.interp_cell_to_xface_vlast(dp_dpi, g_in) * (1.0 + cep._chord_excess(exner, 1))
                py = -dpi_y * cep.interp_cell_to_yface_vlast(dp_dpi, g_in) * (1.0 + cep._chord_excess(exner, 0))
                dx_d = dy_d = 0.0
                if pi_damp is not None:
                    dx_d = -cep.grad_x_vlast(dp_dpi * pi_damp, g_in)
                    dy_d = -cep.grad_y_vlast(dp_dpi * pi_damp, g_in)
                    px, py = px + dx_d, py + dy_d
                    dx_d, dy_d = dx_d / rho_x, dy_d / rho_y
                    du, dv = du + dx_d, dv + dy_d
                u_o, v_o = u_o + dt_s * du, v_o + dt_s * dv
                fx, fy = rho_x * u_o, rho_y * v_o
                div_f = cep.divergence_vlast(fx, fy, g_in)
                div = div + div_f
                gain = th_o * div_f - cep.divergence_vlast(fx * th_x, fy * th_y, g_in)
                if scheme != "centered":
                    gain = gain + cep._enthalpy_flux_gain(
                        cep._upwind_flux(fx, dv_x), cep._upwind_flux(fy, dv_y), exner, g_in,
                    )
                lx = 0.5 * dt_s * rho_x * du * du - fx * dx_d
                ly = 0.5 * dt_s * rho_y * dv * dv - fy * dy_d
                heat = dt_s * (cep.interp_xface_to_cell_vlast(lx, g_in) + cep.interp_yface_to_cell_vlast(ly, g_in))
                if return_mass_flux:
                    sums = [a + dt_s * b for a, b in zip(sums, (fx, fy, px, py))]
            if implicit:
                moved_rt = dt_s * (gain - div * theta)
                rho_o = rho_o - dt_s * div
                th_o = th_o + dt_s * (gain / (rho_0 + rho_o))
                div, gain = 0.0, 0.0
                theta, rho = theta_0 + th_o, rho_0 + rho_o
            if w_force is not None:
                w_o = (w_o + dt_s * w_force).at[..., 0].set(0.0).at[..., -1].set(0.0)
            w_slow = w_o
            ed = {} if pi_damp is None or implicit else {"pi_damp": pi_damp}
            w_o, rho_w, rho_n, lost = kern(w_o, th_o, rho_o, hc_in, J, dt_s, 0.0, g_acc, flux_form=True, **ed)
            rho_n = rho_n - dt_s * div
            gain = gain + cep._vertical_flux_transport(theta, rho_w[..., 1:-1], dz) / J[..., None]
            if w_force is not None:
                lost = lost + 0.5 * dt_s * (interface_mean(rho, dz) * (w_o - w_slow)[..., 1:-1] * w_force[..., 1:-1])
            heat = heat + cep._interface_to_full(lost, hc_in)
            if van_leer:
                dep = rho_w[..., 1:-1] * (
                    cep.tracer_vertical_face_value(theta[..., None], rho_w[..., None], "van_leer")[..., 1:-1, 0]
                    - 0.5 * (theta[..., :-1] + theta[..., 1:])
                )
                ent = jnp.pad(dep * 0.5 * (exner[..., :-1] + exner[..., 1:]), ((0, 0),) * (w_o.ndim - 1) + ((1, 1),))
                gain = gain + (ent[..., 1:] - ent[..., :-1]) / (exner * dz * J[..., None])
            drt = (rho_n - rho_o) * theta + dt_s * gain
            total, old_less_new = (moved_rt + drt, moved_rt - drt) if implicit else (drt, drt)
            heat = heat - cep._internal_energy_curvature(total * old_less_new, rho * theta, exner)
            th_o = th_o + (dt_s * gain + heat / (c_p * exner)) / (rho_0 + rho_n)
            rho_o, pi_last = rho_n, pi_p
        out_o = state_in._replace(
            u=state_in.u.replace(data=u_o), v=state_in.v.replace(data=v_o),
            w=state_in.w.replace(data=w_o), theta_prime=state_in.theta_prime.replace(data=th_o),
            rho_prime=state_in.rho_prime.replace(data=rho_o),
        )
        return (out_o, tuple(sums)) if return_mass_flux else out_o

    # 2. plane_acoustic_substeps (n_substeps=0, 4; explicit & SI; beta=0 & 0.1;
    #    return_mass_flux=True & False) vs independent unrolled oracle + JVP/VJP/HVP.
    for semi_impl in (False, True):
        cfg = CompressibleEulerConfig(
            n_acoustic_substeps=4,
            substep_horizontal_acoustic=True,
            semi_implicit_acoustic=semi_impl,
            acoustic_off_centering=0.0,
            horizontal_advection_scheme="van_leer",
            vertical_tracer_advection="van_leer",
            smagorinsky_cs=0.18,
            sgs_vertical_diffusion=True,
            hyperdiff_coeff=1e3,
            hyperdiff_w_coeff=1e3,
            sponge_coeff=0.01,
            sponge_w_only=True,
            moist_buoyancy=True,
            fix_mass=False,
        )
        # n_substeps=0 is exact no-op
        out0, sums0 = cep.plane_acoustic_substeps(
            st, 0.25, 0, hc, tm, cfg, grid, return_mass_flux=True,
        )
        np.testing.assert_array_equal(np.asarray(out0.u.data), np.asarray(st.u.data))
        assert all(float(jnp.max(jnp.abs(x))) == 0.0 for x in sums0)

        for beta_val in (0.0, 0.1):
            cfg_b = cfg._replace(acoustic_off_centering=beta_val)
            for ret_mf in (True, False):
                got_res = jax.jit(
                    lambda s, _c=cfg_b, _r=ret_mf: cep.plane_acoustic_substeps(
                        s, 0.25, 4, hc, tm, _c, grid, eval_state=st, return_mass_flux=_r,
                    )
                )(st)
                ref_res = _unrolled_acoustic_oracle(
                    st, 0.25, 4, hc, tm, cfg_b, grid, eval_state=st, return_mass_flux=ret_mf,
                )
                got_st, got_s = got_res if ret_mf else (got_res, ())
                ref_st, ref_s = ref_res if ret_mf else (ref_res, ())
                for name in ("u", "v", "w", "theta_prime", "rho_prime"):
                    _assert_close(
                        getattr(got_st, name).data, getattr(ref_st, name).data,
                        rtol=1e-13, atol=1e-13,
                        label=f"fori vs unrolled si={semi_impl} beta={beta_val} mf={ret_mf} {name}",
                    )
                for a, b in zip(got_s, ref_s):
                    _assert_close(a, b, rtol=1e-13, atol=1e-13, label="fori sums vs unrolled")

        # Direct plane_acoustic_substeps AD (JVP, VJP, and forward-over-reverse HVP)
        # with beta=0.1 active inside fori_loop vs unrolled oracle!
        cfg_b = cfg._replace(acoustic_off_centering=0.1)

        def _ac_loss_fast(u_in, th_in, rho_in, n_sub=4):
            s_in = st._replace(
                u=st.u.replace(data=u_in),
                theta_prime=st.theta_prime.replace(data=th_in),
                rho_prime=st.rho_prime.replace(data=rho_in),
            )
            out_a, sums_a = cep.plane_acoustic_substeps(
                s_in, 0.25, n_sub, hc, tm, cfg_b, grid, eval_state=s_in, return_mass_flux=True,
            )
            return (
                jnp.sum(out_a.u.data ** 2)
                + jnp.sum(out_a.theta_prime.data ** 2)
                + jnp.sum(out_a.rho_prime.data ** 2)
                + jnp.sum(sums_a[0] ** 2)
            )

        def _ac_loss_ref(u_in, th_in, rho_in, n_sub=4):
            s_in = st._replace(
                u=st.u.replace(data=u_in),
                theta_prime=st.theta_prime.replace(data=th_in),
                rho_prime=st.rho_prime.replace(data=rho_in),
            )
            out_a, sums_a = _unrolled_acoustic_oracle(
                s_in, 0.25, n_sub, hc, tm, cfg_b, grid, eval_state=s_in, return_mass_flux=True,
            )
            return (
                jnp.sum(out_a.u.data ** 2)
                + jnp.sum(out_a.theta_prime.data ** 2)
                + jnp.sum(out_a.rho_prime.data ** 2)
                + jnp.sum(sums_a[0] ** 2)
            )

        prim = (st.u.data, st.theta_prime.data, st.rho_prime.data)
        rng = np.random.default_rng(99)
        tang = tuple(jnp.asarray(rng.standard_normal(x.shape)) for x in prim)
        val_f, g_f = jax.jit(jax.value_and_grad(_ac_loss_fast, argnums=(0, 1, 2)))(*prim)
        val_r, g_r = jax.jit(jax.value_and_grad(_ac_loss_ref, argnums=(0, 1, 2)))(*prim)
        _assert_close(val_f, val_r, rtol=1e-12, atol=1e-12, label=f"ac primal si={semi_impl}")
        for gf, gr in zip(g_f, g_r):
            _assert_close(gf, gr, rtol=1e-11, atol=1e-11, label=f"ac VJP si={semi_impl}")
        _, jvp_f = jax.jit(lambda p, t: jax.jvp(_ac_loss_fast, p, t))(prim, tang)
        vjp_dir = sum(float(jnp.sum(g * t)) for g, t in zip(g_f, tang))
        _assert_close(jvp_f, vjp_dir, rtol=1e-11, atol=1e-11, label=f"cep acoustic JVP==VJP si={semi_impl}")
        # Forward-over-reverse HVP parity against unrolled oracle (n_sub=2 still exercises
        # peeled substep 0 + fori_loop(1, 2) with use_pi_last=True and beta=0.1)
        _loss_f2 = lambda u_i, th_i, rho_i: _ac_loss_fast(u_i, th_i, rho_i, n_sub=2)
        _loss_r2 = lambda u_i, th_i, rho_i: _ac_loss_ref(u_i, th_i, rho_i, n_sub=2)
        _, hvp_f = jax.jit(lambda p, t: jax.jvp(jax.grad(_loss_f2, argnums=(0, 1, 2)), p, t))(prim, tang)
        _, hvp_r = jax.jit(lambda p, t: jax.jvp(jax.grad(_loss_r2, argnums=(0, 1, 2)), p, t))(prim, tang)
        for hf, hr in zip(hvp_f, hvp_r):
            _assert_close(hf, hr, rtol=1e-10, atol=1e-10, label=f"cep acoustic HVP si={semi_impl}")

        # Dry-mass and tracer-mass conservation over 1 full model step (fixers off)
        model = cep.PlaneCompressibleEulerModel(grid, hc, tm, cfg_b)
        out1 = model.step(st, 1.0)
        m0 = cep.compute_dry_mass_plane(st, grid, hc, tm)
        m1 = cep.compute_dry_mass_plane(out1, grid, hc, tm)
        assert abs(float(m1 - m0)) / float(m0) < 1e-13
        rho0 = cep.plane_total_density(st, hc)[..., None] * hc.dz[None, None, :, None]
        rho1 = cep.plane_total_density(out1, hc)[..., None] * hc.dz[None, None, :, None]
        tm0 = jnp.sum(rho0 * st.tracers.data, axis=(0, 1, 2))
        tm1 = jnp.sum(rho1 * out1.tracers.data, axis=(0, 1, 2))
        _assert_close(tm1, tm0, rtol=1e-13, atol=1e-13, label=f"cep tracer mass si={semi_impl}")

    # 3. Mixed-precision carry safety (fp64 u + fp32 v/w/theta'/rho' + fp32 grid/hc)
    # under JIT with n_substeps=4 must NOT fail fori_loop dtype checking and must
    # match the unrolled oracle!
    g32 = create_plane_grid(nx=8, ny=8, nlev=6, dx=1000.0, dy=1000.0, dtype=jnp.float32)
    hc32 = jax.tree.map(lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array) else x, hc)
    tm32 = cep.make_flat_plane_terrain_metric(g32, hc32)
    st32 = jax.tree.map(lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array) else x, st)
    st_mix_u64 = st32._replace(u=st32.u.replace(data=st.u.data))  # fp64 u on fp32 state
    cfg_mix = CompressibleEulerConfig(
        n_acoustic_substeps=4, substep_horizontal_acoustic=True,
        semi_implicit_acoustic=False, acoustic_off_centering=0.1,
        moist_buoyancy=False, fix_mass=False,
    )
    got_mix, _ = jax.jit(
        lambda s: cep.plane_acoustic_substeps(
            s, 0.25, 4, hc32, tm32, cfg_mix, g32, return_mass_flux=True,
        )
    )(st_mix_u64)
    ref_mix, _ = jax.jit(
        lambda s: _unrolled_acoustic_oracle(
            s, 0.25, 4, hc32, tm32, cfg_mix, g32, return_mass_flux=True,
        )
    )(st_mix_u64)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        _assert_close(
            getattr(got_mix, name).data, getattr(ref_mix, name).data,
            rtol=1e-5, atol=1e-5, label=f"mixed-u64-on-fp32 {name}",
        )

    # 3b. Pure fp32 state + strong np.float64 damping coefficient beta: substep 0
    # never touches beta, so substep 1 promotes u/v to fp64; guard must detect
    # strong scalar beta and fall back cleanly under JIT!
    cfg_beta64 = cfg_mix._replace(acoustic_off_centering=np.float64(0.1))
    got_b64, _ = jax.jit(
        lambda s: cep.plane_acoustic_substeps(
            s, 0.25, 4, hc32, tm32, cfg_beta64, g32, return_mass_flux=True,
        )
    )(st32)
    ref_b64, _ = jax.jit(
        lambda s: _unrolled_acoustic_oracle(
            s, 0.25, 4, hc32, tm32, cfg_beta64, g32, return_mass_flux=True,
        )
    )(st32)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        _assert_close(
            getattr(got_b64, name).data, getattr(ref_b64, name).data,
            rtol=1e-5, atol=1e-5, label=f"fp32-state-beta64 {name}",
        )

    # 3c. Weak-typed dynamic Python float dt_s on fp32 state MUST preserve fori_loop (scan)
    jaxpr_fp32_weak = jax.make_jaxpr(
        lambda s, dt_arg: cep.plane_acoustic_substeps(
            s, dt_arg, 4, hc32, tm32, cfg_mix, g32, return_mass_flux=False,
        )
    )(st32, 0.25)
    assert any(eqn.primitive.name == "scan" for eqn in jaxpr_fp32_weak.jaxpr.eqns), (
        "fp32 state with dynamic weak-typed Python float dt_s should keep lax.fori_loop"
    )

    # 3d. Vertical-only acoustic substeps (substep_horizontal_acoustic=False, grid=None)
    # and centered horizontal advection scheme (dev_x=(0.0, 0.0)) both work under JIT
    cfg_vert = cfg_mix._replace(substep_horizontal_acoustic=False, semi_implicit_acoustic=True)
    got_v = jax.jit(
        lambda s: cep.plane_acoustic_substeps(s, 0.25, 4, hc, tm, cfg_vert, None)
    )(st)
    ref_v = _unrolled_acoustic_oracle(st, 0.25, 4, hc, tm, cfg_vert, None)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        _assert_close(
            getattr(got_v, name).data, getattr(ref_v, name).data,
            rtol=1e-13, atol=1e-13, label=f"vertical-only grid=None {name}",
        )

    cfg_cent = cfg_mix._replace(horizontal_advection_scheme="centered")
    got_c = jax.jit(
        lambda s: cep.plane_acoustic_substeps(s, 0.25, 4, hc, tm, cfg_cent, grid)
    )(st)
    ref_c = _unrolled_acoustic_oracle(st, 0.25, 4, hc, tm, cfg_cent, grid)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        _assert_close(
            getattr(got_c, name).data, getattr(ref_c, name).data,
            rtol=1e-13, atol=1e-13, label=f"centered scheme {name}",
        )

    # 4. Complete dry vs zero-water step exact bitwise equivalence + end-to-end fp32 step
    cfg_dry = CompressibleEulerConfig(
        n_acoustic_substeps=4, substep_horizontal_acoustic=True,
        semi_implicit_acoustic=True, moist_buoyancy=False, fix_mass=False,
    )
    cfg_moist = cfg_dry._replace(moist_buoyancy=True)
    st_0tr = st._replace(tracers=st.tracers.replace(data=jnp.zeros((8, 8, 6, 0))))
    st_zero_w = st._replace(tracers=st.tracers.replace(data=jnp.zeros_like(st.tracers.data)))
    out_dry = cep.PlaneCompressibleEulerModel(grid, hc, tm, cfg_dry).step(st_0tr, 1.0)
    out_zw = cep.PlaneCompressibleEulerModel(grid, hc, tm, cfg_moist).step(st_zero_w, 1.0)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out_dry, name).data),
            np.asarray(getattr(out_zw, name).data),
        )
    # Full fp32 step stays fp32 and finite
    out32 = cep.PlaneCompressibleEulerModel(g32, hc32, tm32, cfg_moist).step(st32, 1.0)
    for name in ("u", "v", "w", "theta_prime", "rho_prime", "tracers"):
        arr32 = getattr(out32, name).data
        assert arr32.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(arr32)))

    # Planted defect control: flipping sign of moisture buoyancy breaks step parity
    cfg_ctrl = CompressibleEulerConfig(
        n_acoustic_substeps=4, substep_horizontal_acoustic=True,
        semi_implicit_acoustic=True, moist_buoyancy=True, fix_mass=False,
    )
    m_ctrl = cep.PlaneCompressibleEulerModel(grid, hc, tm, cfg_ctrl)
    ref_out = m_ctrl.step(st, 1.0)
    orig_mb = cep.moisture_buoyancy_w_half
    try:
        cep.moisture_buoyancy_w_half = lambda *a, **kw: -orig_mb(*a, **kw)
        m_bad = cep.PlaneCompressibleEulerModel(grid, hc, tm, cfg_ctrl)
        bad_out = m_bad.step(st, 1.0)
    finally:
        cep.moisture_buoyancy_w_half = orig_mb
    with pytest.raises(AssertionError):
        _assert_close(bad_out.w.data, ref_out.w.data, rtol=1e-6, atol=1e-6)


def test_spectral_plane_batched_transforms_and_fused_filter_parity():
    """Verify SpectralPlaneCompressibleEulerModel batched to_physical/to_spectral
    and fused hyperdiff+dealias match independent per-field transforms (primal + AD)."""
    grid, hc, tm, st = _make_cep_case()
    cfg = CompressibleEulerConfig(
        n_acoustic_substeps=4, substep_horizontal_acoustic=True,
        semi_implicit_acoustic=True, moist_buoyancy=True, fix_mass=False,
    )
    for use_hd, use_da in ((True, True), (True, False), (False, True), (False, False)):
        scfg = spl.SpectralPlaneConfig(
            use_spectral_hyperdiff=use_hd,
            apply_dealias=use_da,
            spectral_hyperdiff_coeff=1e4,
        )
        m = spl.SpectralPlaneCompressibleEulerModel(grid, hc, tm, cfg, scfg)
        st_spec = spl.spec_state_from_physical(st)

        # Compare batched to_physical vs independent per-field to_phys
        phys_b = m.to_physical(st_spec)
        _assert_close(phys_b.u.data, to_phys(st_spec.u_hat.data, grid.nx, grid.ny), label="to_phys u")
        _assert_close(phys_b.w.data, to_phys(st_spec.w_hat.data, grid.nx, grid.ny), label="to_phys w")
        _assert_close(phys_b.tracers.data, to_phys(st_spec.tracers_hat.data, grid.nx, grid.ny), label="to_phys tr")

        # Compare fused step vs manual unbatched to_phys -> fd.step -> to_spec -> hd -> da
        got = jax.jit(lambda s: m.step(s, 1.0))(st_spec)
        def _ref_step(s):
            p = m.to_physical(s)
            pn = m._fd_model.step(p, dt=1.0)
            r = spl.spec_state_from_physical(pn)
            if use_hd:
                r = m._apply_spectral_hyperdiff(r, 1.0)
            if use_da:
                r = m._apply_dealias(r)
            return r
        ref = jax.jit(_ref_step)(st_spec)
        for name in ("u_hat", "v_hat", "w_hat", "theta_prime_hat", "rho_prime_hat", "tracers_hat"):
            _assert_close(
                getattr(got, name).data, getattr(ref, name).data,
                rtol=1e-12, atol=1e-12, label=f"spl hd={use_hd} da={use_da} {name}",
            )

    # Mixed-dtype fallback in to_physical and _to_spectral_filtered
    m_hd = spl.SpectralPlaneCompressibleEulerModel(
        grid, hc, tm, cfg, spl.SpectralPlaneConfig(use_spectral_hyperdiff=True, apply_dealias=True),
    )
    st_mix = spl.spec_state_from_physical(st)
    st_mix = st_mix._replace(
        tracers_hat=st_mix.tracers_hat.replace(data=st_mix.tracers_hat.data.astype(jnp.complex64)),
    )
    p_mix = m_hd.to_physical(st_mix)
    assert p_mix.tracers.data.dtype == jnp.float32
    assert p_mix.u.data.dtype == jnp.float64
    s_mix_nofilt = m_hd.to_spectral(p_mix)
    assert s_mix_nofilt.tracers_hat.data.dtype == jnp.complex64
    assert s_mix_nofilt.u_hat.data.dtype == jnp.complex128
    s_mix = m_hd._to_spectral_filtered(p_mix, m_hd._axis.dealias_mask)
    _assert_close(
        s_mix.tracers_hat.data,
        m_hd._apply_dealias(s_mix_nofilt).tracers_hat.data,
        rtol=1e-13, atol=1e-13, label="mixed filtered tracers_hat",
    )

    # Empty tracers (n_tr=0) round trip through batched to_physical / to_spectral / step
    st_0tr = st._replace(tracers=st.tracers.replace(data=jnp.zeros((8, 8, 6, 0))))
    st_spec0 = spl.spec_state_from_physical(st_0tr)
    p0 = m_hd.to_physical(st_spec0)
    assert p0.tracers.data.shape == (8, 8, 6, 0)
    s0_out = jax.jit(lambda s: m_hd.step(s, 1.0))(st_spec0)
    assert s0_out.tracers_hat.data.shape == st_spec0.tracers_hat.data.shape

    # Subclass override of to_spectral must still be invoked during filtered steps
    calls = []

    class _SubModel(spl.SpectralPlaneCompressibleEulerModel):
        def to_spectral(self, phys_state):
            calls.append("to_spectral")
            return super().to_spectral(phys_state)

    m_sub = _SubModel(
        grid, hc, tm, cfg,
        spl.SpectralPlaneConfig(use_spectral_hyperdiff=True, apply_dealias=True),
    )
    out_sub = jax.jit(lambda s: m_sub.step(s, 1.0))(st_spec0)
    assert calls == ["to_spectral"]
    _assert_close(out_sub.u_hat.data, s0_out.u_hat.data, rtol=1e-12, atol=1e-12, label="subclass to_spectral")

    # Forward/reverse AD + HVP through SpectralPlaneCompressibleEulerModel transforms + filter
    # compared against an independent per-field unbatched reference (+ planted derivative defect control)
    filt_mul = m_hd._axis.dealias_mask / (1.0 + 1e4 * m_hd._axis.k2 ** 2)

    def _spl_loss_fast(u_h_r, th_h_r):
        s_in = st_spec0._replace(
            u_hat=st_spec0.u_hat.replace(data=u_h_r + 0j),
            theta_prime_hat=st_spec0.theta_prime_hat.replace(data=th_h_r + 0j),
        )
        p_s = m_hd.to_physical(s_in)
        s_s = m_hd._to_spectral_filtered(p_s, filt_mul)
        return jnp.sum(jnp.abs(s_s.u_hat.data) ** 2) + jnp.sum(jnp.abs(s_s.theta_prime_hat.data) ** 2)

    def _spl_loss_ref(u_h_r, th_h_r):
        u_p = to_phys(u_h_r + 0j, 8, 8)
        th_p = to_phys(th_h_r + 0j, 8, 8)
        u_s = to_spec(u_p) * filt_mul[..., None]
        th_s = to_spec(th_p) * filt_mul[..., None]
        return jnp.sum(jnp.abs(u_s) ** 2) + jnp.sum(jnp.abs(th_s) ** 2)

    def _spl_loss_defect(u_h_r, th_h_r):
        u_p = to_phys(u_h_r + 0j, 8, 8)
        th_p = to_phys(jax.lax.stop_gradient(th_h_r) + 0j, 8, 8)
        u_s = to_spec(u_p) * filt_mul[..., None]
        th_s = to_spec(th_p) * filt_mul[..., None]
        return jnp.sum(jnp.abs(u_s) ** 2) + jnp.sum(jnp.abs(th_s) ** 2)

    u_r0 = jnp.real(st_spec0.u_hat.data)
    th_r0 = jnp.real(st_spec0.theta_prime_hat.data)
    rng = np.random.default_rng(77)
    tu_r = jnp.asarray(rng.standard_normal(u_r0.shape))
    tth_r = jnp.asarray(rng.standard_normal(th_r0.shape))
    _, (gu_s, gth_s) = jax.jit(jax.value_and_grad(_spl_loss_fast, argnums=(0, 1)))(u_r0, th_r0)
    _, (gu_r, gth_r) = jax.jit(jax.value_and_grad(_spl_loss_ref, argnums=(0, 1)))(u_r0, th_r0)
    _assert_close(gu_s, gu_r, rtol=1e-11, atol=1e-11, label="spl VJP u vs unbatched")
    _assert_close(gth_s, gth_r, rtol=1e-11, atol=1e-11, label="spl VJP th vs unbatched")
    _, jvp_s = jax.jit(lambda p, t: jax.jvp(_spl_loss_fast, p, t))((u_r0, th_r0), (tu_r, tth_r))
    _assert_close(jvp_s, jnp.sum(gu_s * tu_r) + jnp.sum(gth_s * tth_r), rtol=1e-11, atol=1e-11, label="spl JVP==VJP")
    _, (hvp_u, hvp_th) = jax.jit(
        lambda p, t: jax.jvp(jax.grad(_spl_loss_fast, argnums=(0, 1)), p, t)
    )((u_r0, th_r0), (tu_r, tth_r))
    _, (hvp_u_r, hvp_th_r) = jax.jit(
        lambda p, t: jax.jvp(jax.grad(_spl_loss_ref, argnums=(0, 1)), p, t)
    )((u_r0, th_r0), (tu_r, tth_r))
    _assert_close(hvp_u, hvp_u_r, rtol=1e-11, atol=1e-11, label="spl HVP u vs unbatched")
    _assert_close(hvp_th, hvp_th_r, rtol=1e-11, atol=1e-11, label="spl HVP th vs unbatched")
    # Planted derivative defect control: stop_gradient must fail the HVP parity check
    _, (_, hvp_th_bad) = jax.jit(
        lambda p, t: jax.jvp(jax.grad(_spl_loss_defect, argnums=(0, 1)), p, t)
    )((u_r0, th_r0), (tu_r, tth_r))
    assert float(jnp.max(jnp.abs(hvp_th_bad - hvp_th_r))) > 1e-4

    # End-to-end fp32 SpectralPlaneCompressibleEulerModel step stays complex64 & finite
    g32 = create_plane_grid(nx=8, ny=8, nlev=6, dx=1000.0, dy=1000.0, dtype=jnp.float32)
    hc32 = jax.tree.map(lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array) else x, hc)
    tm32 = cep.make_flat_plane_terrain_metric(g32, hc32)
    m_hd32 = spl.SpectralPlaneCompressibleEulerModel(
        g32, hc32, tm32, cfg,
        spl.SpectralPlaneConfig(use_spectral_hyperdiff=True, apply_dealias=True),
    )
    st_spec32 = jax.tree.map(
        lambda x: x.astype(jnp.complex64 if jnp.iscomplexobj(x) else jnp.float32)
        if isinstance(x, jax.Array) else x,
        st_spec0,
    )
    out_sp32 = jax.jit(lambda s: m_hd32.step(s, 1.0))(st_spec32)
    for name in ("u_hat", "v_hat", "w_hat", "theta_prime_hat", "rho_prime_hat"):
        arr = getattr(out_sp32, name).data
        assert arr.dtype == jnp.complex64 and bool(jnp.all(jnp.isfinite(arr)))


def test_pseudo_incompressible_fast_paths_parity_and_ad():
    """Verify precomputed Poisson BiCGSTAB, shared divergence/gradients in tendencies,
    and warm-start threading in pseudo_incompressible_plane.step (primal + AD)."""
    ny, nx, nz = 12, 12, 8
    cfg = pip.PseudoIncompressibleConfig(
        nx=nx, ny=ny, nz=nz, Lx=nx * 100.0, Ly=ny * 100.0, Lz=nz * 100.0,
        scheme="weno5", momentum_scheme="weno5",
        n_tracers=3, moist=True, sgs="smagorinsky", surface="flux",
        sfc_theta_flux=0.05, f_cor=1e-4, ug=4.0,
        poisson_tol=1e-11, poisson_atol=1e-13, poisson_maxiter=400,
    )
    g = pip.make_grid(cfg, dtype=jnp.float64)
    rng = np.random.default_rng(7)
    u = jnp.asarray(rng.normal(0.0, 1.0, (ny, nx, nz)))
    v = jnp.asarray(rng.normal(0.0, 1.0, (ny, nx, nz)))
    w = jnp.asarray(rng.normal(0.0, 0.1, (ny, nx, nz + 1))).at[..., (0, -1)].set(0.0)
    th = 300.0 + jnp.asarray(rng.normal(0.0, 0.5, (ny, nx, nz)))
    tr = jnp.asarray(rng.uniform(1e-5, 5e-3, (ny, nx, nz, 3)))

    # 1. plane_fd_advection with shared div_u/u_face/v_face matches uncached bitwise
    for scheme in ("upwind", "van_leer", "weno5", "central"):
        for vaf in (False, True):
            div_u = pfa.divergence_centre(u, v, w, g.dx, g.dy, g.dz, vel_at_faces=vaf)
            au_f, av_f, aw_f = pfa.advect_momentum(
                u, v, w, g.dx, g.dy, g.dz, scheme, vel_at_faces=vaf, div_u=div_u,
            )
            au_r = pfa.advect_scalar(u, u, v, w, g.dx, g.dy, g.dz, scheme, vel_at_faces=vaf)
            av_r = pfa.advect_scalar(v, u, v, w, g.dx, g.dy, g.dz, scheme, vel_at_faces=vaf)
            aw_r = pfa._centre_to_face_z(
                pfa.advect_scalar(pfa._face_to_centre_z(w), u, v, w, g.dx, g.dy, g.dz, scheme, vel_at_faces=vaf)
            )
            np.testing.assert_array_equal(np.asarray(au_f), np.asarray(au_r))
            np.testing.assert_array_equal(np.asarray(av_f), np.asarray(av_r))
            np.testing.assert_array_equal(np.asarray(aw_f), np.asarray(aw_r))

    # 2. Poisson precomputed-coeff solve matches uncached laplace_pi residual & AD
    c = pip._rtt(th, tr, g)
    rhs = pip._rho_weighted_divergence(u, v, w, g)
    sol, _ = ppois.solve_pressure(rhs, c, g.dx, g.dy, g.dz, tol=1e-11, atol=1e-13, maxiter=400)
    res = ppois.laplace_pi(sol, c, g.dx, g.dy, g.dz) - (rhs - jnp.mean(rhs))
    assert float(jnp.linalg.norm(res)) / float(jnp.linalg.norm(rhs - jnp.mean(rhs))) < 1e-9
    # Mixed-precision spacing (fp32 dx on fp64 field) AND fp32 c on fp64 pressure must preserve fp64 precision
    dx32 = jnp.float32(g.dx)
    lap_mix = ppois.laplace_pi(sol, c, dx32, g.dy, g.dz, cp=1.0)
    cx_ind = 0.5 * (c + jnp.roll(c, -1, axis=1))
    fx_ind = cx_ind * (jnp.roll(sol, -1, axis=1) - sol) / float(dx32)
    lap_x_ind = (fx_ind - jnp.roll(fx_ind, 1, axis=1)) / float(dx32)
    cy_ind = 0.5 * (c + jnp.roll(c, -1, axis=0))
    fy_ind = cy_ind * (jnp.roll(sol, -1, axis=0) - sol) / g.dy
    lap_y_ind = (fy_ind - jnp.roll(fy_ind, 1, axis=0)) / g.dy
    cz_ind = 0.5 * (c[..., :-1] + c[..., 1:])
    fz_ind = jnp.pad(cz_ind * (sol[..., 1:] - sol[..., :-1]) / g.dz, [(0, 0), (0, 0), (1, 1)])
    lap_z_ind = (fz_ind[..., 1:] - fz_ind[..., :-1]) / g.dz
    _assert_close(lap_mix, lap_x_ind + lap_y_ind + lap_z_ind, rtol=1e-12, atol=1e-12, label="poisson fp32 dx precision")

    c32 = c.astype(jnp.float32)
    lap_c32 = ppois.laplace_pi(sol, c32, g.dx, g.dy, g.dz, cp=1.0)
    c32_64 = c32.astype(jnp.float64)
    cx32 = 0.5 * (c32_64 + jnp.roll(c32_64, -1, axis=1))
    fx32 = cx32 * (jnp.roll(sol, -1, axis=1) - sol) / g.dx
    lx32 = (fx32 - jnp.roll(fx32, 1, axis=1)) / g.dx
    cy32 = 0.5 * (c32_64 + jnp.roll(c32_64, -1, axis=0))
    fy32 = cy32 * (jnp.roll(sol, -1, axis=0) - sol) / g.dy
    ly32 = (fy32 - jnp.roll(fy32, 1, axis=0)) / g.dy
    cz32 = 0.5 * (c32_64[..., :-1] + c32_64[..., 1:])
    fz32 = jnp.pad(cz32 * (sol[..., 1:] - sol[..., :-1]) / g.dz, [(0, 0), (0, 0), (1, 1)])
    lz32 = (fz32[..., 1:] - fz32[..., :-1]) / g.dz
    _assert_close(lap_c32, lx32 + ly32 + lz32, rtol=1e-12, atol=1e-12, label="poisson fp32 c on fp64 pi")

    # 3. Full multi-step trajectory parity against independent uncached 5-projection
    #    RK3 oracle using raw ppois.laplace_pi / poisson_diag + bicgstab AND
    #    uncached tendencies (no shared div_u/uc/vc/grads/nu_t)!
    def _uncached_tendencies_oracle(u_, v_, w_, th_, tr_):
        au = pfa.advect_scalar(u_, u_, v_, w_, g.dx, g.dy, g.dz, g.cfg.momentum_scheme, vel_at_faces=True)
        av = pfa.advect_scalar(v_, u_, v_, w_, g.dx, g.dy, g.dz, g.cfg.momentum_scheme, vel_at_faces=True)
        aw = pfa._centre_to_face_z(
            pfa.advect_scalar(pfa._face_to_centre_z(w_), u_, v_, w_, g.dx, g.dy, g.dz, g.cfg.momentum_scheme, vel_at_faces=True)
        )
        aw = aw + pip.buoyancy_faces(th_, tr_, g)
        ath = pfa.advect_scalar(th_, u_, v_, w_, g.dx, g.dy, g.dz, g.cfg.scheme, vel_at_faces=True)
        atr = jax.vmap(
            lambda q: pfa.advect_scalar(q, u_, v_, w_, g.dx, g.dy, g.dz, g.cfg.scheme, vel_at_faces=True),
            in_axes=-1, out_axes=-1,
        )(tr_)
        # Uncached SGS, surface, and large-scale forcing (recompute uc/vc/grads/nu_t independently)
        uc_, vc_, wc_ = pip._centre_velocities(u_, v_, w_)
        nu_t_ = pip.eddy_viscosity(uc_, vc_, wc_, g)  # grads=None
        sfc_flux_, cd_surf_ = pip._surface_state(u_, v_, th_, g, None)  # uc=None, vc=None
        Fu_, Fv_, Fw_, Fth_, _ = pip._sgs_force(
            u_, v_, w_, th_, g, sfc_flux_, cd_surf_,
        )  # nu_t=None, centre_vel=None, grads=None
        au = au + Fu_; av = av + Fv_; aw = aw + Fw_; ath = ath + Fth_
        atr = atr + pip._tracer_sgs(tr_, nu_t_, g, g.cfg.sfc_qv_flux)
        Lu_, Lv_, Lth_, Ltr_ = pip._large_scale_forcing(u_, v_, th_, tr_, g, None)  # uc=None, vc=None
        au = au + Lu_; av = av + Lv_; ath = ath + Lth_
        if Ltr_ is not None:
            atr = atr + Ltr_
        aw = aw.at[..., 0].set(0.0).at[..., -1].set(0.0)
        return au, av, aw, ath, atr

    # Direct cached-vs-uncached tendency check (bitwise identical)
    t_fast = pip.tendencies(u, v, w, th, tr, g)
    t_unc = _uncached_tendencies_oracle(u, v, w, th, tr)
    for idx, name in enumerate(("au", "av", "aw", "ath", "atr")):
        np.testing.assert_array_equal(np.asarray(t_fast[idx]), np.asarray(t_unc[idx]), err_msg=f"pip tend {name}")

    def _uncached_project_oracle(u_i, v_i, w_i, th_i, tr_i, pi_p, dt_i):
        cp = constants.c_pd
        c_i = pip._rtt(th_i, tr_i, g)
        rhs_i = pip._rho_weighted_divergence(u_i, v_i, w_i, g) / dt_i
        rhs_c = rhs_i - jnp.mean(rhs_i)
        inv_d = 1.0 / ppois.poisson_diag(c_i, g.dx, g.dy, g.dz, cp=cp)
        tol, atol = pip.precision_floored_poisson_tols(g.cfg, rhs_i.dtype)
        pi_s, _ = jax.scipy.sparse.linalg.bicgstab(
            lambda p: ppois.laplace_pi(p, c_i, g.dx, g.dy, g.dz, cp=cp),
            rhs_c, x0=pi_p, tol=tol, atol=atol, maxiter=g.cfg.poisson_maxiter,
            M=lambda r: inv_d * r,
        )
        pi_s = pi_s - jnp.mean(pi_s)
        th_r = pip._theta_rho(th_i, tr_i, g.cfg, g.option_slots)
        u_n = u_i - dt_i * cp * 0.5 * (th_r + jnp.roll(th_r, -1, axis=1)) * (jnp.roll(pi_s, -1, axis=1) - pi_s) / g.dx
        v_n = v_i - dt_i * cp * 0.5 * (th_r + jnp.roll(th_r, -1, axis=0)) * (jnp.roll(pi_s, -1, axis=0) - pi_s) / g.dy
        rtt_z = 0.5 * (c_i[..., :-1] + c_i[..., 1:])
        rt0 = g.rho0_theta0[None, None, :]
        rt0_z = 0.5 * (rt0[..., :-1] + rt0[..., 1:])
        w_corr = jnp.pad((cp * rtt_z / rt0_z) * (pi_s[..., 1:] - pi_s[..., :-1]) / g.dz, [(0, 0), (0, 0), (1, 1)])
        w_n = (w_i - dt_i * w_corr).at[..., (0, -1)].set(0.0)
        return u_n, v_n, w_n, pi_s

    _uncached_tend_jit = jax.jit(_uncached_tendencies_oracle)
    _uncached_proj_jit = jax.jit(_uncached_project_oracle)

    def _uncached_step_oracle(s_in, dt_i):
        def _ep(u_, v_, w_, th_, tr_, pi_):
            au, av, aw, ath, atr = _uncached_tend_jit(u_, v_, w_, th_, tr_)
            un, vn, wn, pi_n = _uncached_proj_jit(
                u_ + dt_i * au, v_ + dt_i * av,
                (w_ + dt_i * aw).at[..., (0, -1)].set(0.0),
                th_, tr_, pi_, dt_i,
            )
            return un, vn, wn, th_ + dt_i * ath, tr_ + dt_i * atr, pi_n
        u1, v1, w1, th1, tr1, pi1 = _ep(s_in.u, s_in.v, s_in.w, s_in.theta, s_in.tracers, s_in.pi_prev)
        eu, ev, ew, eth, etr, _ = _ep(u1, v1, w1, th1, tr1, pi1)
        u2, v2, w2, pi2 = _uncached_proj_jit(
            s_in.u + 0.25 * (eu - s_in.u), s_in.v + 0.25 * (ev - s_in.v),
            (s_in.w + 0.25 * (ew - s_in.w)).at[..., (0, -1)].set(0.0),
            s_in.theta + 0.25 * (eth - s_in.theta), s_in.tracers + 0.25 * (etr - s_in.tracers),
            pi1, dt_i,
        )
        th2 = s_in.theta + 0.25 * (eth - s_in.theta)
        tr2 = s_in.tracers + 0.25 * (etr - s_in.tracers)
        eu, ev, ew, eth, etr, _ = _ep(u2, v2, w2, th2, tr2, pi2)
        b = 2.0 / 3.0
        th3 = s_in.theta + b * (eth - s_in.theta)
        tr3 = s_in.tracers + b * (etr - s_in.tracers)
        u3, v3, w3, pi3 = _uncached_proj_jit(
            s_in.u + b * (eu - s_in.u), s_in.v + b * (ev - s_in.v),
            (s_in.w + b * (ew - s_in.w)).at[..., (0, -1)].set(0.0),
            th3, tr3, pi2, dt_i,
        )
        return pip.PseudoIncompressibleState(u=u3, v=v3, w=w3, theta=th3, pi_prev=pi3, tracers=tr3)

    u0, v0, w0, pi0 = pip.project(u, v, w, th, tr, jnp.zeros((ny, nx, nz)), 0.5, g)
    st0 = pip.PseudoIncompressibleState(u=u0, v=v0, w=w0, theta=th, pi_prev=pi0, tracers=tr)
    f_fast = jax.jit(lambda s: pip.step(s, g, 0.5))
    st_f = f_fast(f_fast(st0))
    st_r = _uncached_step_oracle(_uncached_step_oracle(st0, 0.5), 0.5)
    for name in ("u", "v", "w", "theta", "tracers"):
        _assert_close(
            getattr(st_f, name), getattr(st_r, name),
            rtol=1e-7, atol=1e-7, label=f"pip 2-step vs uncached oracle {name}",
        )
    div2 = float(jnp.linalg.norm(pip._rho_weighted_divergence(st_f.u, st_f.v, st_f.w, g)))
    assert div2 < 1e-8, f"post-step rho-weighted divergence too large: {div2}"
    # pi_prev is the active Stage-3 Euler pressure (non-trivial warm start, not ~0 blend residual)
    assert float(jnp.linalg.norm(st_f.pi_prev)) > 1e-8

    # 3b. Production-tolerance check (poisson_tol=1e-6, atol=1e-9, maxiter=80):
    # verify Krylov-bounded agreement vs old warm-start schedule and low post-step divergence
    g_prod = pip.make_grid(cfg._replace(poisson_tol=1e-6, poisson_atol=1e-9, poisson_maxiter=80), dtype=jnp.float64)
    f_prod = jax.jit(lambda s: pip.step(s, g_prod, 0.5))
    st_p2 = f_prod(f_prod(st0))
    div_prod = float(jnp.linalg.norm(pip._rho_weighted_divergence(st_p2.u, st_p2.v, st_p2.w, g_prod)))
    assert div_prod < 1e-4, f"production-tol post-step divergence too large: {div_prod}"
    for name in ("u", "v", "w", "tracers"):
        _assert_close(
            getattr(st_p2, name), getattr(st_r, name),
            rtol=1e-4, atol=1e-4, label=f"pip prod-tol vs tight oracle {name}",
        )
    _assert_close(
        st_p2.theta - 300.0, st_r.theta - 300.0,
        rtol=1e-4, atol=1e-4, label="pip prod-tol vs tight oracle theta-300",
    )

    # End-to-end fp32 pseudo-incompressible step stays finite and divergence-free
    g32 = pip.make_grid(cfg._replace(poisson_tol=1e-5, poisson_atol=1e-6), dtype=jnp.float32)
    st32 = jax.tree.map(lambda x: x.astype(jnp.float32), st0)
    st32_out = jax.jit(lambda s: pip.step(s, g32, 0.5))(st32)
    for name in ("u", "v", "w", "theta", "tracers", "pi_prev"):
        arr = getattr(st32_out, name)
        assert arr.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(arr)))
    div32 = float(jnp.linalg.norm(pip._rho_weighted_divergence(st32_out.u, st32_out.v, st32_out.w, g32)))
    assert div32 < 1e-2, f"fp32 post-step divergence too large: {div32}"

    # AD JVP == VJP == finite-difference + HVP consistency through full step
    def _pip_loss(th_in):
        out = pip.step(st0._replace(theta=th_in), g, 0.5)
        return jnp.sum(out.u ** 2) + jnp.sum((out.theta - 300.0) ** 2)

    val, g_th = jax.jit(jax.value_and_grad(_pip_loss))(st0.theta)
    assert np.isfinite(float(val)) and bool(jnp.all(jnp.isfinite(g_th)))
    t_th = jnp.asarray(rng.standard_normal(st0.theta.shape))
    t_th = t_th / jnp.linalg.norm(t_th)
    vjp_dir = float(jnp.sum(g_th * t_th))
    assert abs(vjp_dir) > 1e-2, "PIP gradient must be non-trivial"
    _, jvp_val = jax.jit(lambda p, t: jax.jvp(_pip_loss, (p,), (t,)))(st0.theta, t_th)
    _assert_close(jvp_val, vjp_dir, rtol=1e-7, atol=1e-7, label="pip JVP==VJP")
    # Directional central finite difference rules out dropped/stopped gradients
    eps_fd = 1e-6
    fd_dir = (float(jax.jit(_pip_loss)(st0.theta + eps_fd * t_th))
              - float(jax.jit(_pip_loss)(st0.theta - eps_fd * t_th))) / (2.0 * eps_fd)
    _assert_close(vjp_dir, fd_dir, rtol=1e-4, atol=1e-4, label="pip VJP==FD")
    # Forward-over-reverse HVP through preconditioned Poisson projection on UNPROJECTED
    # (u, v, w) using norm-relative comparison calibrated to O(u^2/300^2) scale (+ same-metric defect control)
    def _pip_proj_loss(th_in):
        u_p, v_p, w_p, _ = pip.project(u, v, w, th_in, tr, jnp.zeros((ny, nx, nz)), 0.5, g)
        return jnp.sum(u_p ** 2) + jnp.sum(v_p ** 2) + jnp.sum(w_p ** 2)

    def _pip_proj_loss_defect(th_in):
        u_p, v_p, w_p, _ = pip.project(u, v, w, jax.lax.stop_gradient(th_in), tr, jnp.zeros((ny, nx, nz)), 0.5, g)
        return jnp.sum(u_p ** 2) + jnp.sum(v_p ** 2) + jnp.sum(w_p ** 2)

    eps_h = 0.1  # K: resolves O(1/300^2) pressure-projection Hessian cleanly above Krylov tolerance
    _, hvp_pip = jax.jit(lambda p, t: jax.jvp(jax.grad(_pip_proj_loss), (p,), (t,)))(th, t_th)
    g_p = jax.jit(jax.grad(_pip_proj_loss))(th + eps_h * t_th)
    g_m = jax.jit(jax.grad(_pip_proj_loss))(th - eps_h * t_th)
    hvp_fd = (g_p - g_m) / (2.0 * eps_h)
    fd_norm = float(jnp.linalg.norm(hvp_fd))
    assert fd_norm > 1e-7, f"PIP projection HVP reference unexpectedly zero: {fd_norm}"
    rel_hvp = lambda h: float(jnp.linalg.norm(h - hvp_fd)) / fd_norm  # noqa: E731
    assert rel_hvp(hvp_pip) < 1e-3, f"PIP HVP rel err too large: {rel_hvp(hvp_pip)}"
    _, hvp_bad = jax.jit(lambda p, t: jax.jvp(jax.grad(_pip_proj_loss_defect), (p,), (t,)))(th, t_th)
    assert rel_hvp(hvp_bad) > 0.5, f"Planted defect was not rejected: {rel_hvp(hvp_bad)}"


def test_spectral_les_plane_batched_fft_parity_and_ad():
    """Verify batched FFTs, shared strain, shared monotone precomputations, and
    batched _filt_state in spectral_les_plane match unbatched references (primal + AD)."""
    ny, nx, nz = 12, 12, 8
    rng = np.random.default_rng(31)
    u = jnp.asarray(rng.normal(0.0, 2.0, (ny, nx, nz)))
    v = jnp.asarray(rng.normal(0.0, 2.0, (ny, nx, nz)))
    w = jnp.asarray(rng.normal(0.0, 0.2, (ny, nx, nz + 1))).at[..., (0, -1)].set(0.0)
    th = 300.0 + jnp.asarray(rng.normal(0.0, 0.5, (ny, nx, nz)))
    tr = jnp.asarray(rng.uniform(1e-5, 5e-3, (ny, nx, nz, 4)))

    cfg = sles.SpectralLESConfig(
        nx=nx, ny=ny, nz=nz, Lx=nx * 50.0, Ly=ny * 50.0, Lz=nz * 50.0,
        buoyancy=True, dealias=True, time_scheme="rk3",
        monotone_scalars=True, scalar_advection="weno5",
        n_tracers=4, moist=True, sgs_buoyancy=True,
    )
    g = sles.make_grid(cfg, dtype=jnp.float64)

    # 1. Independent unbatched FFT reference for horizontal_velocity_gradients, grad_h, div_h
    hg_got = sles.horizontal_velocity_gradients(u, v, w, g)
    _assert_close(hg_got["dudx"], sles.ddx(u, g), label="hg dudx")
    _assert_close(hg_got["dudy"], sles.ddy(u, g), label="hg dudy")
    _assert_close(hg_got["dvdx"], sles.ddx(v, g), label="hg dvdx")
    _assert_close(hg_got["dvdy"], sles.ddy(v, g), label="hg dvdy")
    _assert_close(hg_got["dwdx_f"], sles.ddx(w, g), label="hg dwdx_f")
    _assert_close(hg_got["dwdy_f"], sles.ddy(w, g), label="hg dwdy_f")
    _assert_close(sles.div_h(u, v, g), sles.ddx(u, g) + sles.ddy(v, g), label="div_h")

    # 2. Advection (3/2 dealias) vs unbatched _pad_to_fine / _truncate_from_fine
    Cu_g, Cv_g, Cw_g = sles.advection(u, v, w, g, hg_got)
    omz = hg_got["dvdx"] - hg_got["dudy"]
    dudz_f = jnp.pad(sles.ddz_c2f(u, g.dz), ((0, 0), (0, 0), (1, 1)), mode="edge")
    dvdz_f = jnp.pad(sles.ddz_c2f(v, g.dz), ((0, 0), (0, 0), (1, 1)), mode="edge")
    omx = dvdz_f - hg_got["dwdy_f"]
    omy = hg_got["dwdx_f"] - dudz_f
    uF, vF, wF = sles._pad_to_fine(u, g), sles._pad_to_fine(v, g), sles._pad_to_fine(w, g)
    omzF, omxF, omyF = sles._pad_to_fine(omz, g), sles._pad_to_fine(omx, g), sles._pad_to_fine(omy, g)
    Cu_r = sles._truncate_from_fine(omzF * vF + sles.f2c(wF * omyF), ny, nx, g)
    Cv_r = sles._truncate_from_fine(-omzF * uF - sles.f2c(wF * omxF), ny, nx, g)
    ufF = jnp.pad(sles.c2f(uF), ((0, 0), (0, 0), (1, 1)))
    vfF = jnp.pad(sles.c2f(vF), ((0, 0), (0, 0), (1, 1)))
    Cw_r = sles._truncate_from_fine(vfF * omxF - ufF * omyF, ny, nx, g)
    _assert_close(Cu_g, Cu_r, label="advection Cu")
    _assert_close(Cv_g, Cv_r, label="advection Cv")
    _assert_close(Cw_g, Cw_r, label="advection Cw")

    # 3. Projection drives discrete spectral divergence to machine zero
    un, vn, wn = sles.project(u, v, w, 0.5, g)
    div_post = sles.ddx(un, g) + sles.ddy(vn, g) + sles.ddz_f2c(wn, g.dz)
    assert float(jnp.max(jnp.abs(div_post))) < 1e-12

    # 4. Vreman eddy_viscosity skips _strain and matches _vreman_nu_t directly
    g_vr = sles.make_grid(cfg._replace(sgs_model="vreman"), dtype=jnp.float64)
    _assert_close(
        sles.eddy_viscosity(u, v, w, g_vr, hg_got),
        sles._vreman_nu_t(u, v, w, g_vr, hg_got),
        label="vreman nu_t",
    )

    # 5. _filt_state matches per-field _apply_filter (including filter_monotone_qv and dry)
    for mono, ftr, fqv in ((False, False, False), (True, False, False), (True, False, True), (True, True, False)):
        g_f = sles.make_grid(
            cfg._replace(monotone_scalars=mono, filter_monotone_scalars=ftr, filter_monotone_qv=fqv),
            dtype=jnp.float64,
        )
        uf, vf, wf, thf, trf = sles._filt_state(u, v, w, th, tr, g_f)
        _assert_close(uf, sles._apply_filter(u, g_f), label="filt u")
        _assert_close(vf, sles._apply_filter(v, g_f), label="filt v")
        _assert_close(
            wf, sles._apply_filter(w, g_f).at[..., 0].set(0.0).at[..., -1].set(0.0),
            label="filt w",
        )
        _assert_close(thf, sles._apply_filter(th, g_f), label="filt th")
        if (not mono) or ftr:
            for k in range(tr.shape[-1]):
                _assert_close(trf[..., k], sles._apply_filter(tr[..., k], g_f), label=f"filt tr[{k}]")
        elif fqv:
            _assert_close(trf[..., 0], sles._apply_filter(tr[..., 0], g_f), label="filt qv")
            np.testing.assert_array_equal(np.asarray(trf[..., 1:]), np.asarray(tr[..., 1:]))
        else:
            np.testing.assert_array_equal(np.asarray(trf), np.asarray(tr))

    # 5b. _filt_state with dry (tr=None) and empty tracers (n_tr=0)
    uf0, vf0, wf0, thf0, trf_none = sles._filt_state(u, v, w, th, None, g)
    assert trf_none is None
    _assert_close(uf0, sles._apply_filter(u, g), label="filt dry u")
    empty_tr = jnp.zeros((ny, nx, nz, 0), dtype=jnp.float64)
    uf1, vf1, wf1, thf1, trf_empty = sles._filt_state(u, v, w, th, empty_tr, g)
    assert trf_empty.shape == (ny, nx, nz, 0)
    _assert_close(thf1, sles._apply_filter(th, g), label="filt empty-tr th")

    # 5c. Non-monotone spectral scalar_rhs (3/2-dealiased) vs independent per-field pad/truncate
    #     oracle, including AB2 dry spectral end-to-end step (fp64 + fp32 + AD)!
    cfg_spec_dry = sles.SpectralLESConfig(
        nx=nx, ny=ny, nz=nz, Lx=nx * 50.0, Ly=ny * 50.0, Lz=nz * 50.0,
        buoyancy=True, dealias=True, time_scheme="ab2",
        monotone_scalars=False, n_tracers=0, moist=False, sgs_buoyancy=True,
    )
    g_sd = sles.make_grid(cfg_spec_dry, dtype=jnp.float64)
    nu_t_sd = sles.eddy_viscosity(u, v, w, g_sd, hg_got)
    srhs_got = jax.jit(lambda a, b, c, t, n: sles.scalar_rhs(t, a, b, c, n, g_sd, 0.05))(u, v, w, th, nu_t_sd)
    # Independent per-field unbatched 3/2-dealias reference for scalar_rhs
    dthdx_r, dthdy_r = sles.ddx(th, g_sd), sles.ddy(th, g_sd)
    dthdz_r = jnp.pad(sles.ddz_c2f(th, g_sd.dz), ((0, 0), (0, 0), (1, 1)))
    adv_r = sles._truncate_from_fine(
        sles._pad_to_fine(u, g_sd) * sles._pad_to_fine(dthdx_r, g_sd)
        + sles._pad_to_fine(v, g_sd) * sles._pad_to_fine(dthdy_r, g_sd)
        + sles.f2c(sles._pad_to_fine(w, g_sd) * sles._pad_to_fine(dthdz_r, g_sd)),
        ny, nx, g_sd,
    )
    Kh_r = nu_t_sd / g_sd.cfg.pr_sgs
    Hsgs_r = sles.ddx(Kh_r * dthdx_r, g_sd) + sles.ddy(Kh_r * dthdy_r, g_sd)
    z0_r = jnp.zeros_like(th[..., :1])
    flux_r = jnp.concatenate([-0.05 + z0_r, sles.c2f(Kh_r) * sles.ddz_c2f(th, g_sd.dz), z0_r], axis=-1)
    srhs_ref = -adv_r + Hsgs_r + sles.ddz_f2c(flux_r, g_sd.dz)
    _assert_close(srhs_got, srhs_ref, rtol=1e-12, atol=1e-12, label="sles spectral scalar_rhs")

    # Explicitly exercise the packed non-CPU accelerator paths vs unpacked CPU reference
    # regardless of whether tests run on CPU or GPU
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sles.jax, "default_backend", lambda: "gpu")
        srhs_acc = jax.jit(lambda a, b, c, t, n: sles.scalar_rhs(t, a, b, c, n, g_sd, 0.05))(u, v, w, th, nu_t_sd)
        _assert_close(srhs_acc, srhs_ref, rtol=1e-12, atol=1e-12, label="sles spectral scalar_rhs (accel)")
        Cu_a, Cv_a, Cw_a = jax.jit(lambda a, b, c: sles.advection(a, b, c, g, sles.horizontal_velocity_gradients(a, b, c, g)))(u, v, w)
        _assert_close(Cu_a, Cu_r, rtol=1e-12, atol=1e-12, label="advection Cu (accel)")
        _assert_close(Cv_a, Cv_r, rtol=1e-12, atol=1e-12, label="advection Cv (accel)")
        _assert_close(Cw_a, Cw_r, rtol=1e-12, atol=1e-12, label="advection Cw (accel)")
        Fu_a, Fv_a, Fw_a, us_a = jax.jit(lambda a, b, c, n: sles.sgs_and_wall(a, b, c, n, g_sd, (5.0, 0.0)))(u, v, w, nu_t_sd)
        uf_a, vf_a, wf_a, thf_a, _ = jax.jit(lambda a, b, c, t: sles._filt_state(a, b, c, t, None, g_sd))(u, v, w, th)
        # Also exercise packed tracer and q_v-only _filt_state accelerator branches on CPU CI
        for mono_a, ftr_a, fqv_a in ((False, False, False), (True, False, True), (True, True, False)):
            g_fa = sles.make_grid(
                cfg._replace(monotone_scalars=mono_a, filter_monotone_scalars=ftr_a, filter_monotone_qv=fqv_a),
                dtype=jnp.float64,
            )
            uf_t, vf_t, wf_t, thf_t, trf_t = jax.jit(
                lambda a, b, c, t, q, _g=g_fa: sles._filt_state(a, b, c, t, q, _g)
            )(u, v, w, th, tr)
            _assert_close(uf_t, sles._apply_filter(u, g_fa), rtol=1e-12, atol=1e-12, label=f"filt accel u {mono_a}/{ftr_a}/{fqv_a}")
            if (not mono_a) or ftr_a:
                for k in range(tr.shape[-1]):
                    _assert_close(trf_t[..., k], sles._apply_filter(tr[..., k], g_fa), rtol=1e-12, atol=1e-12, label=f"filt accel tr[{k}]")
            elif fqv_a:
                _assert_close(trf_t[..., 0], sles._apply_filter(tr[..., 0], g_fa), rtol=1e-12, atol=1e-12, label="filt accel qv")
                np.testing.assert_array_equal(np.asarray(trf_t[..., 1:]), np.asarray(tr[..., 1:]))
        mp.setattr(sles.jax, "default_backend", lambda: "cpu")
        Fu_c, Fv_c, Fw_c, us_c = jax.jit(lambda a, b, c, n: sles.sgs_and_wall(a, b, c, n, g_sd, (5.0, 0.0)))(u, v, w, nu_t_sd)
    for got_f, ref_f, nm in ((Fu_a, Fu_c, "Fu"), (Fv_a, Fv_c, "Fv"), (Fw_a, Fw_c, "Fw"), (us_a, us_c, "u*")):
        _assert_close(got_f, ref_f, rtol=1e-12, atol=1e-12, label=f"sgs_and_wall {nm} (accel)")
    _assert_close(uf_a, sles._apply_filter(u, g_sd), rtol=1e-12, atol=1e-12, label="_filt_state u (accel)")
    _assert_close(thf_a, sles._apply_filter(th, g_sd), rtol=1e-12, atol=1e-12, label="_filt_state th (accel)")

    # End-to-end AB2 dry spectral step (fp64 + fp32 + AD JVP==VJP)
    st_sd = sles.SpectralLESState(
        u=u, v=v, w=w,
        rhs_u_prev=jnp.zeros_like(u), rhs_v_prev=jnp.zeros_like(v), rhs_w_prev=jnp.zeros_like(w),
        theta=th, rhs_theta_prev=jnp.zeros_like(th),
        tracers=None, rhs_tracers_prev=None,
    )
    out_sd, _ = jax.jit(lambda s: sles.step(s, g_sd, 0.5, (5.0, 0.0), 1e-4, sfc_theta_flux=0.05))(st_sd)
    assert bool(jnp.all(jnp.isfinite(out_sd.theta))) and bool(jnp.all(jnp.isfinite(out_sd.u)))

    def _sles_ab2_loss(u_in, th_in):
        out, _ = sles.step(st_sd._replace(u=u_in, theta=th_in), g_sd, 0.5, (5.0, 0.0), 1e-4, sfc_theta_flux=0.05)
        return jnp.sum(out.u ** 2) + jnp.sum((out.theta - 300.0) ** 2)

    val_ab2, (gu_ab2, gth_ab2) = jax.jit(jax.value_and_grad(_sles_ab2_loss, argnums=(0, 1)))(u, th)
    assert np.isfinite(float(val_ab2)) and bool(jnp.all(jnp.isfinite(gu_ab2))) and bool(jnp.all(jnp.isfinite(gth_ab2)))
    tu_ab2 = jnp.asarray(rng.standard_normal(u.shape))
    tth_ab2 = jnp.asarray(rng.standard_normal(th.shape))
    _, jvp_ab2 = jax.jit(lambda p, t: jax.jvp(_sles_ab2_loss, p, t))((u, th), (tu_ab2, tth_ab2))
    _assert_close(jvp_ab2, jnp.sum(gu_ab2 * tu_ab2) + jnp.sum(gth_ab2 * tth_ab2), rtol=1e-11, atol=1e-11, label="sles AB2 dry spectral JVP==VJP")

    g_sd32 = sles.make_grid(cfg_spec_dry, dtype=jnp.float32)
    st_sd32 = jax.tree.map(lambda x: x.astype(jnp.float32) if x is not None else None, st_sd)
    out_sd32, _ = jax.jit(lambda s: sles.step(s, g_sd32, 0.5, (5.0, 0.0), 1e-4, sfc_theta_flux=0.05))(st_sd32)
    for name in ("u", "v", "w", "theta"):
        arr = getattr(out_sd32, name)
        assert arr.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(arr)))

    # 5d. End-to-end fp32 spectral_les_plane step (RK3 moist van_leer)
    cfg_32 = sles.SpectralLESConfig(
        nx=nx, ny=ny, nz=nz, Lx=nx * 50.0, Ly=ny * 50.0, Lz=nz * 50.0,
        buoyancy=True, dealias=True, time_scheme="rk3",
        monotone_scalars=True, scalar_advection="van_leer",
        n_tracers=4, moist=True, sgs_buoyancy=True,
    )
    g_32 = sles.make_grid(cfg_32, dtype=jnp.float32)
    st_32 = sles.SpectralLESState(
        u=u.astype(jnp.float32), v=v.astype(jnp.float32), w=w.astype(jnp.float32),
        rhs_u_prev=jnp.zeros_like(u, dtype=jnp.float32),
        rhs_v_prev=jnp.zeros_like(v, dtype=jnp.float32),
        rhs_w_prev=jnp.zeros_like(w, dtype=jnp.float32),
        theta=th.astype(jnp.float32), rhs_theta_prev=jnp.zeros_like(th, dtype=jnp.float32),
        tracers=tr.astype(jnp.float32), rhs_tracers_prev=jnp.zeros_like(tr, dtype=jnp.float32),
    )
    out_32, _ = jax.jit(lambda s: sles.step(s, g_32, 0.5, (5.0, 0.0), 1e-4, sfc_theta_flux=0.05))(st_32)
    for name in ("u", "v", "w", "theta", "tracers"):
        arr = getattr(out_32, name)
        assert arr.dtype == jnp.float32 and bool(jnp.all(jnp.isfinite(arr)))

    # 6. Full step AD (JVP == VJP) for RK3 moist monotone
    st_s = sles.SpectralLESState(
        u=u, v=v, w=w,
        rhs_u_prev=jnp.zeros_like(u), rhs_v_prev=jnp.zeros_like(v), rhs_w_prev=jnp.zeros_like(w),
        theta=th, rhs_theta_prev=jnp.zeros_like(th),
        tracers=tr, rhs_tracers_prev=jnp.zeros_like(tr),
    )

    def _sles_loss(u_in, th_in):
        out, _ = sles.step(st_s._replace(u=u_in, theta=th_in), g, 0.5, (5.0, 0.0), 1e-4, sfc_theta_flux=0.05)
        return jnp.sum(out.u ** 2) + jnp.sum((out.theta - 300.0) ** 2) + jnp.sum(out.tracers ** 2)

    val, (gu, gth) = jax.jit(jax.value_and_grad(_sles_loss, argnums=(0, 1)))(u, th)
    assert np.isfinite(float(val)) and bool(jnp.all(jnp.isfinite(gu))) and bool(jnp.all(jnp.isfinite(gth)))
    tu = jnp.asarray(rng.standard_normal(u.shape))
    tth = jnp.asarray(rng.standard_normal(th.shape))
    tu = tu / jnp.linalg.norm(tu)
    tth = tth / jnp.linalg.norm(tth)
    vjp_sles = float(jnp.sum(gu * tu) + jnp.sum(gth * tth))
    assert abs(vjp_sles) > 1e-2, "SLES gradient must be non-trivial"
    _, jvp_v = jax.jit(lambda p, t: jax.jvp(_sles_loss, p, t))((u, th), (tu, tth))
    _assert_close(jvp_v, vjp_sles, rtol=1e-10, atol=1e-10, label="sles JVP==VJP")
    # Directional central finite difference rules out dropped/stopped gradients
    eps_fd_s = 1e-4
    f_sles = jax.jit(_sles_loss)
    fd_sles = (float(f_sles(u + eps_fd_s * tu, th + eps_fd_s * tth))
               - float(f_sles(u - eps_fd_s * tu, th - eps_fd_s * tth))) / (2.0 * eps_fd_s)
    _assert_close(vjp_sles, fd_sles, rtol=1e-5, atol=1e-5, label="sles VJP==FD")
    # Forward-over-reverse HVP through AB2 dry spectral step vs FD of grad
    eps_s = 1e-6
    tu_ab = tu_ab2 / jnp.linalg.norm(tu_ab2)
    tth_ab = tth_ab2 / jnp.linalg.norm(tth_ab2)
    _, (h_u_ab, h_th_ab) = jax.jit(
        lambda p, t: jax.jvp(jax.grad(_sles_ab2_loss, argnums=(0, 1)), p, t)
    )((u, th), (tu_ab, tth_ab))
    g_ab_p = jax.jit(jax.grad(_sles_ab2_loss, argnums=(0, 1)))(u + eps_s * tu_ab, th + eps_s * tth_ab)
    g_ab_m = jax.jit(jax.grad(_sles_ab2_loss, argnums=(0, 1)))(u - eps_s * tu_ab, th - eps_s * tth_ab)
    _assert_close(h_u_ab, (g_ab_p[0] - g_ab_m[0]) / (2.0 * eps_s), rtol=1e-4, atol=1e-4, label="sles AB2 HVP u==FD")
    _assert_close(h_th_ab, (g_ab_p[1] - g_ab_m[1]) / (2.0 * eps_s), rtol=1e-4, atol=1e-4, label="sles AB2 HVP th==FD")
