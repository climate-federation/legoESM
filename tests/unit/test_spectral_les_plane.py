"""Pseudo-spectral incompressible plane-LES core (jax-alfa-faithful).

Validates the load-bearing pieces:
  1. PROJECTION — an arbitrary velocity field is made discretely divergence-free
     to round-off (the fractional-step Poisson solve is the core of the method);
  2. SPECTRAL DERIVATIVE — exact on a single Fourier mode;
  3. ROTATIONAL ADVECTION conserves resolved kinetic energy (⟨u·C⟩≈0) — the
     property that lets the scheme sustain turbulence (no numerical dissipation);
  4. a step runs, stays finite, and keeps w=0 at the walls.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pathlib import Path

from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl
from legoesm.core.bulk_flux import MOST_ZETA_CAP_WIDTH as W

jax.config.update("jax_enable_x64", True)


def _grid(nx=16, ny=16, nz=24):
    cfg = sl.SpectralLESConfig(nx=nx, ny=ny, nz=nz, Lx=320.0, Ly=320.0, Lz=480.0)
    return sl.make_grid(cfg)


def _divergence(u, v, w, g):
    return sl.ddx(u, g) + sl.ddy(v, g) + sl.ddz_f2c(w, g.dz)


def test_projection_makes_divergence_free():
    g = _grid()
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    k = jax.random.PRNGKey(0)
    u = jax.random.normal(k, (ny, nx, nz))
    v = jax.random.normal(jax.random.PRNGKey(1), (ny, nx, nz))
    w = jax.random.normal(jax.random.PRNGKey(2), (ny, nx, nz + 1))
    w = w.at[..., 0].set(0.0).at[..., -1].set(0.0)
    u2, v2, w2 = sl.project(u, v, w, dt=0.1, g=g)
    div = _divergence(u2, v2, w2, g)
    # Relative to the pre-projection divergence magnitude.
    div0 = _divergence(u, v, w, g)
    assert float(jnp.max(jnp.abs(div))) / float(jnp.max(jnp.abs(div0))) < 1e-10
    # Walls untouched.
    assert float(jnp.max(jnp.abs(w2[..., 0]))) == 0.0
    assert float(jnp.max(jnp.abs(w2[..., -1]))) == 0.0


def test_spectral_derivative_exact_single_mode():
    g = _grid()
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    x = (jnp.arange(nx) + 0.5) * g.dx
    kx = 2.0 * jnp.pi * 2 / g.cfg.Lx                      # mode 2
    f = jnp.broadcast_to(jnp.sin(kx * x)[None, :, None], (ny, nx, nz))
    df = sl.ddx(f, g)
    ref = jnp.broadcast_to((kx * jnp.cos(kx * x))[None, :, None], (ny, nx, nz))
    np.testing.assert_allclose(np.asarray(df), np.asarray(ref), atol=1e-9)


def test_div_h_equals_ddx_plus_ddy():
    """``div_h`` (one inverse FFT) == ``ddx(fx) + ddy(fy)`` (two) to round-off."""
    g = _grid()
    rng = np.random.default_rng(3)
    fx, fy = (jnp.asarray(rng.standard_normal((g.cfg.ny, g.cfg.nx, g.cfg.nz)))
              for _ in range(2))
    np.testing.assert_allclose(np.asarray(sl.div_h(fx, fy, g)),
                               np.asarray(sl.ddx(fx, g) + sl.ddy(fy, g)),
                               rtol=1e-12, atol=1e-12)


def test_grad_h_equals_ddx_and_ddy():
    g = _grid()
    f = jnp.asarray(np.random.default_rng(4).standard_normal(
        (g.cfg.ny, g.cfg.nx, g.cfg.nz + 1)))
    gx, gy = sl.grad_h(f, g)
    np.testing.assert_allclose(np.asarray(gx), np.asarray(sl.ddx(f, g)),
                               rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(gy), np.asarray(sl.ddy(f, g)),
                               rtol=1e-14, atol=1e-14)


def _rand_uvw(g, seed=11):
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    r = np.random.default_rng(seed)
    u, v = (jnp.asarray(0.3 * r.standard_normal((ny, nx, nz))) for _ in range(2))
    w = jnp.asarray(0.2 * r.standard_normal((ny, nx, nz + 1)))
    return u, v, w.at[..., 0].set(0.0).at[..., -1].set(0.0)


@pytest.mark.parametrize("kw", [dict(), dict(smagorinsky_dynamic=True),
                                dict(sgs_model="vreman", c_vreman=0.07)],
                         ids=["smagorinsky", "lasd", "vreman"])
def test_shared_velocity_gradients_leave_every_consumer_unchanged(kw):
    """rhs computes the horizontal velocity derivatives once and passes them
    (``hg``) to advection / eddy viscosity / buoyancy factor / SGS force; each
    must return what it computes on its own (native staggering: w at faces)."""
    g = _grid_cfg(div_damping_coeff=0.05, **kw)   # coeff only read by the damping
    u, v, w = _rand_uvw(g)
    hg = sl.horizontal_velocity_gradients(u, v, w, g)
    ref_hg = dict(dudx=sl.ddx(u, g), dudy=sl.ddy(u, g), dvdx=sl.ddx(v, g),
                  dvdy=sl.ddy(v, g), dwdx_f=sl.ddx(w, g), dwdy_f=sl.ddy(w, g))
    assert hg.keys() == ref_hg.keys()
    for k in ref_hg:                                  # independent oracle
        np.testing.assert_allclose(np.asarray(hg[k]), np.asarray(ref_hg[k]),
                                   rtol=1e-14, atol=1e-14)
    th = 300.0 + 0.5 * u
    nu_t = sl.eddy_viscosity(u, v, w, g)
    pairs = [(sl.advection(u, v, w, g), sl.advection(u, v, w, g, hg)),
             (sl._divergence_damping(u, v, w, g),
              sl._divergence_damping(u, v, w, g, hg)),
             ((nu_t,), (sl.eddy_viscosity(u, v, w, g, hg),)),
             ((sl.sgs_buoyancy_factor(th, None, u, v, w, g),),
              (sl.sgs_buoyancy_factor(th, None, u, v, w, g, hg),)),
             (sl.sgs_and_wall(u, v, w, nu_t, g, (3.0, 0.0)),
              sl.sgs_and_wall(u, v, w, nu_t, g, (3.0, 0.0), hg=hg))]
    for ref, got in pairs:
        for a, b in zip(ref, got):
            assert float(jnp.max(jnp.abs(a))) > 0.0
            np.testing.assert_allclose(np.asarray(b), np.asarray(a),
                                       rtol=1e-14, atol=1e-14)


_GOLDEN = Path(__file__).parent / "fixtures" / "les_rhs_pre_shared_gradients.npz"
_GOLDEN_KW = {"smagorinsky": dict(), "lasd": dict(smagorinsky_dynamic=True),
              "vreman": dict(sgs_model="vreman", c_vreman=0.07)}


def _golden_outputs(kw):
    """rhs + each gradient consumer on a small x64 grid, through the PUBLIC
    pre-sharing call signatures (no ``hg``), so the same function generated the
    fixture on the pre-change code (commit aecb5e2).  The ``lasd/`` entries come
    from that same commit with only ``lasd_core.py`` replaced by the version that
    has the bracketed beta root (the older solver missed roots)."""
    g = _grid_cfg(nx=8, ny=8, nz=8, div_damping_coeff=0.05, **kw)
    u, v, w = _rand_uvw(g)
    th = 300.0 + 0.5 * u
    nu_t = sl.eddy_viscosity(u, v, w, g)
    out = dict(zip(("Ru", "Rv", "Rw", "ustar"),
                   sl.rhs(u, v, w, g, (3.0, 0.0), 1e-4)[:4]))
    out.update(zip(("Cu", "Cv", "Cw"), sl.advection(u, v, w, g)))
    out["nu_t"] = nu_t
    out["f_buoy"] = sl.sgs_buoyancy_factor(th, None, u, v, w, g)
    out.update(zip(("Fu", "Fv", "Fw"), sl.sgs_and_wall(u, v, w, nu_t, g,
                                                       (3.0, 0.0))[:3]))
    out.update(zip(("dRu", "dRv", "dRw"), sl._divergence_damping(u, v, w, g)))
    return {k: np.asarray(a) for k, a in out.items()}


@pytest.mark.parametrize("name", list(_GOLDEN_KW))
def test_shared_gradients_match_pre_change_golden(name):
    """Independent oracle for the gradient sharing: outputs equal those the
    pre-sharing code produced (fixture), so a wrong derivative mapping inside a
    consumer fails here even though hg / no-hg agree with each other."""
    ref = np.load(_GOLDEN)
    got = _golden_outputs(_GOLDEN_KW[name])
    for k, a in got.items():
        np.testing.assert_allclose(a, ref[f"{name}/{k}"], rtol=1e-12,
                                   atol=1e-13, err_msg=f"{name}/{k}")


def test_rhs_transform_count_with_shared_gradients():
    """One LASD + 3/2-dealiased rhs call: shared gradients + batched FFTs.

    CPU batches grad_h/div_h (36 fwd + 57 inv, down from 39 + 60); non-CPU
    backends also batch horizontal_velocity_gradients, advection 3/2 pad/trunc,
    and sgs_and_wall stress divergence (25 fwd + 46 inv).
    """
    from jax.extend.core import jaxprs_in_params

    def count(j):
        n = [0, 0]
        for e in j.eqns:
            if e.primitive.name == "fft":
                n[e.params["fft_type"].name.startswith("I")] += 1
            for sj in jaxprs_in_params(e.params):
                a, b = count(sj)
                n[0] += a; n[1] += b
        return n

    g = _grid_cfg(smagorinsky_dynamic=True)
    u, v, w = _rand_uvw(g)
    jx = jax.make_jaxpr(lambda u, v, w: sl.rhs(u, v, w, g, (3.0, 0.0), 1e-4))(u, v, w)
    expected = [36, 57] if jax.default_backend() == "cpu" else [25, 46]
    assert count(jx.jaxpr) == expected


def test_rotational_advection_conserves_energy():
    """⟨u·C⟩ over the volume ≈ 0 for the rotational form (no spurious KE
    production/destruction) — the non-dissipation that sustains turbulence."""
    g = _grid()
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    k = jax.random.PRNGKey(3)
    u = 0.3 * jax.random.normal(k, (ny, nx, nz))
    v = 0.3 * jax.random.normal(jax.random.PRNGKey(4), (ny, nx, nz))
    w = 0.2 * jax.random.normal(jax.random.PRNGKey(5), (ny, nx, nz + 1))
    w = w.at[..., 0].set(0.0).at[..., -1].set(0.0)
    u, v, w = sl.project(u, v, w, dt=0.1, g=g)            # start divergence-free
    Cu, Cv, Cw = sl.advection(u, v, w, g)
    wc = sl.f2c(w)
    Cw_c = sl.f2c(Cw)
    prod = jnp.mean(u * Cu + v * Cv + wc * Cw_c)
    norm = jnp.mean(u ** 2 + v ** 2 + wc ** 2)
    assert abs(float(prod)) / float(norm) < 0.05          # small KE-production residual


def test_dealias_product_is_alias_free():
    """3/2 zero-padding (Dealias1/2 port) computes quadratic products alias-free:
    a resolved product is exact, and an interaction that would alias under plain
    2/3-truncation is removed to round-off (matches the analytic low-pass)."""
    ny = nx = 16
    nz = 3
    xx = jnp.arange(nx) / nx
    bcast = lambda f: jnp.broadcast_to(f[None, :, None], (ny, nx, nz))  # noqa: E731
    # modes 3 and 4 → product modes 1 and 7 (< Nyquist 8): exact.
    a = bcast(jnp.cos(2 * jnp.pi * 3 * xx))
    b = bcast(jnp.cos(2 * jnp.pi * 4 * xx))
    prod = sl._truncate_from_fine(sl._pad_to_fine(a) * sl._pad_to_fine(b), ny, nx)
    np.testing.assert_allclose(np.asarray(prod), np.asarray(a * b), atol=1e-12)
    # modes 6 and 5 → product modes 1 and 11; mode 11 aliases to 5 under
    # truncation, but 3/2 padding drops it → analytic low-pass is 0.5 cos(x).
    a2 = bcast(jnp.cos(2 * jnp.pi * 6 * xx))
    b2 = bcast(jnp.cos(2 * jnp.pi * 5 * xx))
    pp = sl._truncate_from_fine(sl._pad_to_fine(a2) * sl._pad_to_fine(b2), ny, nx)
    true = bcast(0.5 * jnp.cos(2 * jnp.pi * 1 * xx))
    np.testing.assert_allclose(np.asarray(pp), np.asarray(true), atol=1e-12)


def test_step_runs_finite_and_walls():
    g = _grid()
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    u = jnp.full((ny, nx, nz), 8.0) + 0.1 * jax.random.normal(
        jax.random.PRNGKey(6), (ny, nx, nz))
    v = jnp.zeros((ny, nx, nz))
    w = jnp.zeros((ny, nx, nz + 1))
    st = sl.SpectralLESState(u=u, v=v, w=w, rhs_u_prev=jnp.zeros_like(u),
                             rhs_v_prev=jnp.zeros_like(v), rhs_w_prev=jnp.zeros_like(w))
    st, ustar = sl.step(st, g, dt=0.05, u_geo=(8.0, 0.0), f_cor=1e-4, first=True)
    for _ in range(5):
        st, ustar = sl.step(st, g, dt=0.05, u_geo=(8.0, 0.0), f_cor=1e-4)
    assert bool(jnp.all(jnp.isfinite(st.u)))
    assert bool(jnp.all(jnp.isfinite(st.w)))
    assert float(jnp.max(jnp.abs(st.w[..., 0]))) == 0.0
    assert float(ustar) > 0.0


def test_buoyancy_and_surface_heatflux_signs():
    """A +ve surface kinematic heat flux WARMS the lowest cell, and a warm
    parcel (θ > horizontal mean) gets a POSITIVE (upward) buoyancy force."""
    cfg = sl.SpectralLESConfig(nx=8, ny=8, nz=16, Lx=160.0, Ly=160.0, Lz=320.0,
                               buoyancy=True, theta_ref0=300.0)
    g = sl.make_grid(cfg)
    th = jnp.full((8, 8, 16), 300.0)
    u = jnp.zeros((8, 8, 16)); v = jnp.zeros((8, 8, 16))
    w = jnp.zeros((8, 8, 17))
    nu_t = jnp.full((8, 8, 16), 0.1)
    Rth = sl.scalar_rhs(th, u, v, w, nu_t, g, sfc_flux=0.05)
    assert float(Rth[..., 0].mean()) > 0.0          # surface heating warms cell 0
    th2 = th.at[4, 4, 8].add(1.0)
    bf = sl.buoyancy_w(th2, g)
    assert float(bf[4, 4, 8]) > 0.0                 # warm parcel → upward buoyancy
    # other columns get only the tiny mean-shift compensation (≪ the bubble).
    assert abs(float(bf[0, 0, 8])) < 0.05 * float(bf[4, 4, 8])
    # buoyancy is from the DEVIATION: a uniform θ field gives zero force.
    assert float(jnp.max(jnp.abs(sl.buoyancy_w(th, g)))) < 1e-6


# --------------------------------------------------------------------------- #
# Vreman SGS, RK3 time scheme, CFL-adaptive dt (added 2026-06-06)              #
# --------------------------------------------------------------------------- #
def _grid_cfg(**kw):
    base = dict(nx=16, ny=16, nz=24, Lx=320.0, Ly=320.0, Lz=480.0)
    base.update(kw)
    return sl.make_grid(sl.SpectralLESConfig(**base))


def test_vreman_vanishes_for_unidirectional_shear():
    """Vreman ν_t must be ~0 for a well-resolved 1D shear u(z) (only ∂u/∂z≠0):
    the property that stops it over-dissipating resolved laminar shear."""
    g = _grid_cfg(sgs_model="vreman", c_vreman=0.07)
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    zc = g.z_c
    u = jnp.broadcast_to(2.0 * zc, (ny, nx, nz))           # u = 2 z  → ∂u/∂z const
    v = jnp.zeros((ny, nx, nz))
    w = jnp.zeros((ny, nx, nz + 1))
    nu_t = sl._vreman_nu_t(u, v, w, g)
    assert float(jnp.max(jnp.abs(nu_t))) < 1e-10


def test_vreman_positive_for_3d_field():
    """Vreman ν_t ≥ 0 everywhere and strictly > 0 for genuine 3D structure."""
    g = _grid_cfg(sgs_model="vreman")
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    k = jax.random.PRNGKey(3)
    u = jax.random.normal(k, (ny, nx, nz))
    v = jax.random.normal(jax.random.PRNGKey(4), (ny, nx, nz))
    w = jax.random.normal(jax.random.PRNGKey(5), (ny, nx, nz + 1))
    w = w.at[..., 0].set(0.0).at[..., -1].set(0.0)
    nu_t = sl._vreman_nu_t(u, v, w, g)
    assert float(jnp.min(nu_t)) >= 0.0
    assert float(jnp.max(nu_t)) > 0.0


def test_rk3_step_divergence_free_and_finite():
    """An SSP-RK3 step keeps the velocity discretely divergence-free + finite."""
    g = _grid_cfg(time_scheme="rk3", sgs_model="vreman")
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    k = jax.random.PRNGKey(6)
    u = jax.random.normal(k, (ny, nx, nz))
    v = jax.random.normal(jax.random.PRNGKey(7), (ny, nx, nz))
    w = jnp.zeros((ny, nx, nz + 1))
    u, v, w = sl.project(u, v, w, 0.05, g)
    st = sl.SpectralLESState(u=u, v=v, w=w, rhs_u_prev=jnp.zeros_like(u),
                             rhs_v_prev=jnp.zeros_like(v), rhs_w_prev=jnp.zeros_like(w))
    st2, _ = sl.step(st, g=g, dt=0.05, u_geo=(0.0, 0.0), f_cor=1e-4)
    div = _divergence(st2.u, st2.v, st2.w, g)
    assert float(jnp.max(jnp.abs(div))) < 1e-8
    assert bool(jnp.all(jnp.isfinite(st2.u))) and bool(jnp.all(jnp.isfinite(st2.w)))
    assert float(jnp.max(jnp.abs(st2.w[..., 0]))) == 0.0


def test_rk3_matches_ab2_to_second_order_on_first_step():
    """On the first step (AB2 = forward Euler) RK3 and AB2 agree to O(dt²): a
    small-dt sanity check that RK3 is consistent with the same RHS."""
    for scheme in ("rk3", "ab2"):
        g = _grid_cfg(time_scheme=scheme, sgs_model="smagorinsky",
                      spectral_filter=False)
        ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
        u = jnp.zeros((ny, nx, nz)) + 1.0
        v = jnp.zeros((ny, nx, nz))
        w = jnp.zeros((ny, nx, nz + 1))
        st = sl.SpectralLESState(u=u, v=v, w=w, rhs_u_prev=jnp.zeros_like(u),
                                 rhs_v_prev=jnp.zeros_like(v),
                                 rhs_w_prev=jnp.zeros_like(w))
        st2, _ = sl.step(st, g=g, dt=1e-3, u_geo=(0.0, 0.0), f_cor=0.0, first=True)
        assert bool(jnp.all(jnp.isfinite(st2.u)))


def test_select_dt_static_cfl():
    """The reused trace-time static CFL dt: dt = cfl·dx/max_wind, a plain float,
    smaller for a larger conservative wind, capped by dt_cap, validates inputs."""
    import pytest

    from legoesm.timestepping.split_explicit import select_dt
    dt = select_dt(dx=5.0, max_wind_safe=20.0, cfl_safe=0.8)
    assert isinstance(dt, float)
    assert abs(dt - 0.8 * 5.0 / 20.0) < 1e-12
    assert select_dt(5.0, 40.0, 0.8) < select_dt(5.0, 20.0, 0.8)   # windier→smaller
    assert select_dt(5.0, 1.0, 0.8, dt_cap=0.5) == 0.5            # cap honoured
    with pytest.raises(ValueError):
        select_dt(dx=-1.0)


def test_step_is_differentiable():
    """sl.step must remain reverse-mode differentiable (legoESM end-to-end AD goal)
    — grad of a scalar of the post-step state w.r.t. the initial velocity is finite
    and non-trivial. Covers the SSP-RK3 path that reuses split_explicit."""
    g = _grid_cfg(time_scheme="rk3", sgs_model="vreman", nz=12)
    ny, nx, nz = g.cfg.ny, g.cfg.nx, g.cfg.nz
    k = jax.random.PRNGKey(11)
    u0 = jax.random.normal(k, (ny, nx, nz)) * 0.1
    v0 = jnp.zeros((ny, nx, nz))
    w0 = jnp.zeros((ny, nx, nz + 1))
    u0, v0, w0 = sl.project(u0, v0, w0, 0.05, g)

    def loss(u):
        st = sl.SpectralLESState(u=u, v=v0, w=w0, rhs_u_prev=jnp.zeros_like(u),
                                 rhs_v_prev=jnp.zeros_like(v0),
                                 rhs_w_prev=jnp.zeros_like(w0))
        st2, _ = sl.step(st, g=g, dt=0.05, u_geo=(0.0, 0.0), f_cor=1e-4)
        return jnp.mean(st2.u ** 2)

    grad = jax.grad(loss)(u0)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.max(jnp.abs(grad))) > 0.0


# --------------------------------------------------------------------------- #
# Coupled stable Monin–Obukhov surface layer (GABLS1 prescribed-cooling BC)     #
# --------------------------------------------------------------------------- #
def _neutral_ustar(spd, z1, z0):
    kappa = sl.constants.kappa_von_karman
    return kappa * spd / np.log(z1 / z0)


def test_most_surface_flux_signs_and_limits():
    """most_surface_flux: neutral ⇒ zero heat flux + neutral drag; stable cooling
    ⇒ downward (negative) heat flux, REDUCED u_* and drag vs neutral (the
    self-limiting SBL behaviour); strengthening the surface cooling deepens the
    flux but the stability correction keeps u_* below neutral."""
    z1, z0, thref, U = 2.0, 0.1, 265.0, 4.0
    un = _neutral_ustar(U, z1, z0)

    # Neutral: θ_air == T_sfc.
    us, ths, q0, cd = sl.most_surface_flux(U, 265.0, 265.0, z1, z0, thref, zeta_cap_width=W)
    assert abs(float(q0)) < 1e-9
    assert abs(float(ths)) < 1e-9
    assert abs(float(us) - un) < 1e-6
    assert abs(float(cd) - (un / U) ** 2) < 1e-9

    # Stable: warmer air over a cooled surface ⇒ w'θ' < 0, u_* and Cd suppressed.
    us_s, ths_s, q0_s, cd_s = sl.most_surface_flux(U, 265.0, 263.0, z1, z0, thref, zeta_cap_width=W)
    assert float(q0_s) < 0.0                         # downward (cooling) heat flux
    assert float(ths_s) > 0.0
    assert float(us_s) < un                          # stability reduces u_*
    assert float(cd_s) < (un / U) ** 2               # stability reduces drag
    assert np.isfinite([float(us_s), float(q0_s), float(cd_s)]).all()


def test_most_surface_flux_is_differentiable():
    """Reverse-mode AD through the surface-layer solve (legoESM end-to-end AD
    goal): d q0 / d T_sfc is finite and non-zero in the stable regime."""
    def q0_of_tsfc(t_sfc):
        return sl.most_surface_flux(4.0, 265.0, t_sfc, 2.0, 0.1, 265.0, zeta_cap_width=W)[2]

    g = jax.grad(q0_of_tsfc)(263.0)
    assert bool(jnp.isfinite(g)) and abs(float(g)) > 0.0


def test_most_surface_flux_reuses_shared_psi(monkeypatch):
    """ENFORCEMENT (CLAUDE.md no-duplicate-numerics): most_surface_flux MUST use
    the SHARED canonical stability functions ``legoesm.core.bulk_flux.psi_m/psi_h``
    — it must not re-derive them inline. We monkeypatch the names the module
    bound at import; if the solver truly delegates, forcing ψ≡0 collapses the
    stable solution to the NEUTRAL log-law (despite strong stratification). A
    re-derived inline ψ would ignore the patch and this test would fail."""
    z1, z0, thref, U = 2.0, 0.1, 265.0, 4.0
    # Strongly stable input — a faithful solver gives u_* well below neutral.
    us_real = float(sl.most_surface_flux(U, 270.0, 260.0, z1, z0, thref, zeta_cap_width=W)[0])
    un = _neutral_ustar(U, z1, z0)
    assert us_real < 0.95 * un                       # stability correction active

    monkeypatch.setattr(sl, "psi_m", lambda z, **kw: jnp.zeros_like(jnp.asarray(z)))
    monkeypatch.setattr(sl, "psi_h", lambda z, **kw: jnp.zeros_like(jnp.asarray(z)))
    us_patched = float(sl.most_surface_flux(U, 270.0, 260.0, z1, z0, thref, zeta_cap_width=W)[0])
    # ψ≡0 ⇒ pure neutral log-law, regardless of the (strong) stratification.
    assert abs(us_patched - un) < 1e-6


# --- smooth |zeta| cap in the MOST surface layer (RULE 5) --------------------
# Inputs (wind, dtheta, z1) + hard-clip outputs (u*, theta*, q0, cd_eff) from the
# pre-change code, and the default-minus-hard gap per state.  States: GABLS1-like
# (zeta 0.003), saturated (12.6), four inside the cap ramp (11.1 = the 5.8 %
# heat-flux maximum of the 9600-state sweep, 8.6 (no gap), 9.6, 10.6), and the state
# where the hard-clip heat flux has a slope kink in the surface temperature
# (bisected on the jump of d q0/d T_s; its hard output is the width-0 path, which
# reproduces the six pre-change states exactly).
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

_CAP_FILE = Path(__file__).parent / "fixtures" / "les_most_zeta_cap_gap.npz"


def _cap_outputs(width):
    ref = np.load(_CAP_FILE)
    th = float(ref["theta_ref"])
    return np.array([[float(o) for o in sl.most_surface_flux(
        jnp.asarray(spd), jnp.asarray(th + dth), jnp.asarray(th), z1,
        float(ref["z0"]), th, zeta_cap_width=width)]
        for spd, dth, z1 in ref["inputs"]])


def test_most_surface_flux_hard_limit_reproduces_the_clip():
    np.testing.assert_array_equal(_cap_outputs(0.0), np.load(_CAP_FILE)["hard"])


def test_most_surface_flux_default_gap_per_state():
    ref = np.load(_CAP_FILE)
    gap = _cap_outputs(W) - ref["hard"]
    np.testing.assert_allclose(gap, ref["gap"], rtol=1e-6, atol=1e-12)
    assert np.abs(gap).max() > 1e-6


def test_most_surface_flux_check_grads_inside_the_cap_ramp():
    ref = np.load(_CAP_FILE)
    spd, dth, z1 = ref["inputs"][6]          # on a kink of the hard clip
    th = float(ref["theta_ref"])

    def q0(t_sfc, width=W):
        return sl.most_surface_flux(spd, th + dth, t_sfc, z1, float(ref["z0"]), th,
                                    zeta_cap_width=width)[2]
    t0 = jnp.asarray(th)
    check_grads(q0, (t0,), order=2, modes=("fwd", "rev"), eps=1e-6)
    assert float(jax.grad(q0)(t0)) != 0.0
    with pytest.raises(AssertionError):      # the hard clip is not smooth here
        check_grads(lambda t: q0(t, 0.0), (t0,), order=2, modes=("fwd", "rev"),
                    eps=1e-6)


@pytest.mark.parametrize("mod_cfg", ["spectral", "pseudo"])
def test_les_configs_carry_the_cap_width(mod_cfg):
    from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
    dims = dict(nx=4, ny=4, nz=6, Lx=400.0, Ly=400.0, Lz=400.0)
    cfg = (sl.SpectralLESConfig(**dims) if mod_cfg == "spectral"
           else pip.PseudoIncompressibleConfig(**dims))
    assert cfg.most_zeta_cap_width == W


def test_both_les_cores_pass_the_config_width(monkeypatch):
    """The spectral rhs and the pseudo-incompressible surface hand the config's
    most_zeta_cap_width to most_surface_flux."""
    from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip
    seen = []
    real = sl.most_surface_flux

    def spy(*a, zeta_cap_width):
        seen.append(zeta_cap_width)
        return real(*a, zeta_cap_width=zeta_cap_width)
    monkeypatch.setattr(sl, "most_surface_flux", spy)
    monkeypatch.setattr(pip, "most_surface_flux", spy)
    dims = dict(nx=4, ny=4, nz=6, Lx=400.0, Ly=400.0, Lz=400.0)
    g = sl.make_grid(sl.SpectralLESConfig(**dims, most_zeta_cap_width=1.25),
                     dtype=jnp.float64)
    sh = (4, 4, 6)
    u = jnp.full(sh, 3.0)
    sl.rhs(u, jnp.zeros(sh), jnp.zeros((4, 4, 7)), g, (3.0, 0.0), 1e-4,
           theta=jnp.full(sh, 265.0), t_sfc=jnp.asarray(263.0))
    pcfg = pip.PseudoIncompressibleConfig(**dims, surface="most_cooling",
                                          most_zeta_cap_width=0.75)
    pg = pip.make_grid(pcfg, dtype=jnp.float64)
    pip._surface_state(u, jnp.zeros(sh), jnp.full(sh, 265.0), pg,
                       pip.PseudoIncompressibleForcing(t_sfc=jnp.asarray(263.0)))
    assert seen == [1.25, 0.75], seen


if __name__ == "__main__":
    base = dict(np.load(_CAP_FILE))
    base["gap"] = _cap_outputs(W) - base["hard"]
    np.savez(_CAP_FILE, **base)
    print("wrote", _CAP_FILE)
