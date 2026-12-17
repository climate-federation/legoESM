"""ICON AES TMX column port (turbulence/icon_tmx.py) vs the compiled ICON oracle.

The bitwise run is a subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'``, x64 and the glibc ``pow`` hook (banked fixtures
of .physics-validator/icon_oracle/aes_tmx, RULES.md); the mutant control (the
repo's normalised Thomas order in place of ICON's tdma) must differ.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_graupel_constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402
from legoesm.timestepping.tridiagonal import thomas_solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_tmx"
FIX = PV / "banked"
N_ARRAYS = 462


def _compare(*flags):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *flags],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


def _bank(case):
    z = np.load(FIX / f"{case}.npz")
    return (lambda k: jnp.asarray(z["in_" + k])), z


def test_constants_are_icons():
    c = icon_aes_graupel_constants()
    assert tmx._GRAV == constants.g_icon and tmx._CPD == constants.c_pd
    assert tmx._RD == c["rd"] and tmx._CVD == c["cvd"]          # same cvd as the internal_energy it adds to
    assert tmx._RD_O_CPD == constants.R_d_icon / constants.c_pd and tmx._P0REF == constants.p0ref_icon


@pytest.mark.parametrize("libm", [True, False])
def test_icon_tmx_oracle_bitwise(libm):
    """Every routine output on all banked fixtures, bitwise at the hard limit (eager), with
    the glibc pow hook and with XLA's own pow."""
    out = _compare(*(["--libm"] if libm else []))
    line = f"RESULT port-vs-oracle (hard, libm={libm}, mutant=False): {N_ARRAYS} arrays, {N_ARRAYS} BITWISE, 0 differ"
    assert line in out, out[-4000:]


def test_icon_tmx_mutant_control_differs():
    """The compare can fail: ICON's tdma order replaced by the repo's normalised Thomas
    changes the implicit-solve outputs."""
    out = _compare("--libm", "--mutant")
    line = [x for x in out.splitlines() if x.startswith("RESULT")][-1]
    assert "mutant=True" in line and " 0 differ" not in line, line
    assert "default/diffuse_1: DIFF" in out and "default/vdiff_ta_new: DIFF" in out, out[-4000:]


def test_nan_signed_zero_cases_reach_the_call_sites():
    """V27 fixtures are not vacuous.  Louis column 10 (NaN N2): km_ic NaN, and km_c NaN
    through MAX(km_min, NaN).  Classic, where gfortran emitted MAX(0, x) as (x > 0) ? x : 0
    (RULES.md T2): column 11 (x = NaN) gives 0, column 12 (x = -0) gives +0; the
    source-order rule (a > b) ? a : b would give NaN and -0.  Classic column 13 (NaN
    area): MIN(max_turb_scale, NaN) = NaN reaches km_ic.  Louis column 14 (area 0, N2 = 0):
    q = NaN, 1 - Ri rPr = 1, mixing length 0: MAX(1, NaN) = NaN gives km_ic NaN, not 0."""
    louis, classic = (np.load(FIX / f"{c}.npz")["out_km_ic"] for c in ("nan_signed_zero", "nan_signed_zero_classic"))
    louis_c = np.load(FIX / "nan_signed_zero.npz")["out_km_c"]
    assert np.isnan(louis[10]).any() and np.isnan(louis_c[10]).any()
    assert (classic[11][20:22] == 0.0).all() and not np.signbit(classic[11][20:22]).any()
    z = classic[12][3:8]
    assert (z == 0.0).all() and not np.signbit(z).any()
    assert np.isnan(classic[13]).all()
    assert np.isnan(louis[14][10:13]).all()


# site -> an array that must differ when only that site's operands are swapped; None = no
# input can tell the two orders apart (RULES.md T2): MAX(eps, mp) differs only for mp = NaN,
# which also multiplies the root (0.5 mp f), and eps > 0 rules out a signed-zero tie.
SITE_WITNESS = {
    "classic_max0": "nan_signed_zero_classic/km_ic",
    "louis_eps": None,
    "louis_min1": "nan_signed_zero/km_ic",
    "louis_max": "nan_signed_zero/km_ic",
    "mixlen_min": "nan_signed_zero_classic/km_ic",
    "km_floor": "nan_signed_zero/km_c",
}


@pytest.mark.parametrize("site", sorted(SITE_WITNESS))
def test_icon_tmx_swapped_site_control(site):
    """V27 / codex round 4: one call site's operands swapped at a time."""
    out = _compare("--libm", "--swap-site", site)
    line = [x for x in out.splitlines() if x.startswith("RESULT")][-1]
    if SITE_WITNESS[site] is None:
        assert " 0 differ" in line, line
    else:
        assert f"{SITE_WITNESS[site]}: DIFF" in out, out[-4000:]


def test_minmax_rule_matches_compiled_gfortran():
    """RULES.md T2: the port's MAX / MIN (icon_switches *_gf10) against gfortran 10.2 -O0 on
    NaN, +-0 and +-inf operands in both orders, bitwise (probe_minmax.npz)."""
    z = np.load(FIX / "probe_minmax.npz")
    a, b = jnp.asarray(z["a"]), jnp.asarray(z["b"])
    assert tmx.fmax is fmax_gf10 and tmx.fmin is fmin_gf10
    for name, f in (("max", fmax_gf10), ("min", fmin_gf10)):
        got = np.asarray(f(a, b))
        bad = ~(got.view(np.uint64) == z[name].view(np.uint64))
        assert not bad.any(), (name, z["a"][bad], z["b"][bad], got[bad], z[name][bad])


def test_icon_tdma_order_solves_the_system():
    rng = np.random.default_rng(0)
    n = 12
    a, c = -rng.uniform(0.1, 1.0, (3, n)), -rng.uniform(0.1, 1.0, (3, n))
    a[:, 0], c[:, -1] = 0.0, 0.0
    b = 2.5 - a - c
    d = rng.normal(size=(3, n))
    x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, d)), operation_order="icon_tdma"))
    for i in range(3):
        m = np.diag(b[i]) + np.diag(a[i, 1:], -1) + np.diag(c[i, :-1], 1)
        np.testing.assert_allclose(m @ x[i], d[i], rtol=1e-12, atol=1e-12)
    one = thomas_solve(*(jnp.asarray(v[:, :1]) for v in (a, b, c, d)), operation_order="icon_tdma")
    np.testing.assert_array_equal(np.asarray(one), d[:, :1] / b[:, :1])
    # codex round 7: a singleton diagonal broadcast over n rows solves the n-row system
    bs = np.full((3, 1), 3.0)
    xs = np.asarray(thomas_solve(*map(jnp.asarray, (a, bs, c, d)), operation_order="icon_tdma"))
    assert xs.shape == (3, n)
    for i in range(3):
        m = np.diag(np.full(n, 3.0)) + np.diag(a[i, 1:], -1) + np.diag(c[i, :-1], 1)
        np.testing.assert_allclose(m @ xs[i], d[i], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("bad", [dict(solver_type=3), dict(energy_type=0), dict(limiter_rel_width=-0.1),
                                 dict(limiter_rel_width=2.0), dict(positive_part_rel_width=1.0 + 1e-12)])
def test_validate_config_raises(bad):
    with pytest.raises(ValueError):
        tmx.validate_config(tmx.IconTmxConfig(**bad))
    with pytest.raises(ValueError):
        tmx.surface_energy_flux(3, 1.0, 1.0, 1.0)


def test_kernels_reject_out_of_range_widths():
    """codex round 9: the public kernels validate their static config themselves."""
    km = jnp.ones((2, 5))
    with pytest.raises(ValueError):
        tmx.eddy_viscosity_to_cell(tmx.IconTmxConfig(limiter_rel_width=3.0), km)
    with pytest.raises(ValueError):     # the constant-viscosity branch too (codex round 10)
        tmx.eddy_viscosity_tmx(tmx.IconTmxConfig(use_km_const=True, positive_part_rel_width=2.0),
                               km, km, km, km, jnp.ones(2), jnp.zeros(2), jnp.zeros(2))


def test_mixing_length_gradient_at_zero_smag_constant():
    """codex round 9: at smag_constant = 0 the surface level is 0/0 (kept, as ICON); the
    gradient w.r.t. smag_constant through the interior levels stays finite."""
    j, _ = _bank("default")
    f = lambda c: tmx.mixing_length_sq(j("dz_ic"), j("geopot_agl_ic"), j("area"), c, 300.0)[:, 1:-1].sum()  # noqa: E731
    assert np.isnan(np.asarray(tmx.mixing_length_sq(j("dz_ic"), j("geopot_agl_ic"), j("area"), 0.0, 300.0))[:, -1]).all()
    assert np.isfinite(float(jax.grad(f)(0.0)))


def test_validate_config_width_bounds_inclusive():
    """V33: the C1 bounds themselves are legal where the band edge only touches the cusp."""
    tmx.validate_config(tmx.IconTmxConfig(limiter_rel_width=2.0 - 1e-12, positive_part_rel_width=1.0))


def _kh_default(j, z):
    """kh_ic of the smooth default closure on a banked case."""
    _, kh = tmx.eddy_viscosity_tmx(tmx.IconTmxConfig(), j("mech_prod"), j("bruvais_in"), jnp.asarray(z["out_rho_ic"]),
                                   jnp.asarray(z["out_mix_len_sq"]), jnp.asarray(z["out_louis_factor"]),
                                   j("fract_land"), j("fract_ice"))
    return kh


@pytest.mark.parametrize("solver_type", [1, 2])
def test_vdiff_tracer_conserves_column_mass(solver_type):
    """sum(mair (new - old)) = -sfc_flx dt with the smooth default closure: diffusion
    moves mass, the surface flux is the only source."""
    j, z = _bank("default")
    kh = _kh_default(j, z)
    dt = float(z["in_dtime"])
    for co2 in (False, True):
        _, new = tmx.vdiff_tracer(solver_type, dt, j("mair"), j("inv_dz_ic"), kh, j("evapotrans"), j("qv"), co2_sign=co2)
        dm = np.asarray(jnp.sum(j("mair") * (new - j("qv")), axis=1))
        src = (1.0 if co2 else -1.0) * np.asarray(j("evapotrans")) * dt
        np.testing.assert_allclose(dm, src, rtol=1e-9, atol=1e-12 * float(np.sum(z["in_mair"] * z["in_qv"], 1).max()))


@pytest.mark.parametrize("solver_type", [1, 2])
@pytest.mark.parametrize("energy_type", [1, 2])
def test_vdiff_temperature_conserves_column_energy(solver_type, energy_type):
    """With unchanged moisture, sum(mair (E(T_new) - E(T))) = -flux_x dt: the energy
    variable is diffused conservatively and the surface energy flux is its only source."""
    j, z = _bank("default")
    kh = _kh_default(j, z)
    cfg = tmx.IconTmxConfig(solver_type=solver_type, energy_type=energy_type)
    dt = float(z["in_dtime"])
    ghf = jnp.asarray(z["out_ghf"])
    q = [j(k) for k in ("qr", "qs", "qg", "qv", "qc", "qi")]
    _, new_ta = tmx.vdiff_temperature(cfg, dt, j("mair"), j("inv_dz_ic"), kh, ghf, j("shfl"), j("ufts"), j("ufvs"),
                                      *q, *q[3:], j("temp"))
    e0 = tmx.temp_to_energy(energy_type, j("temp"), ghf, *q)
    e1 = tmx.temp_to_energy(energy_type, new_ta, ghf, *q)
    de = np.asarray(jnp.sum(j("mair") * (e1 - e0), axis=1))
    flux = np.asarray(tmx.surface_energy_flux(energy_type, j("shfl"), j("ufts"), j("ufvs")))
    scale = float(np.sum(np.asarray(j("mair") * jnp.abs(e0)), axis=1).max())
    np.testing.assert_allclose(de, -flux * dt, rtol=0.0, atol=1e-12 * scale)
    assert np.abs(flux * dt).min() > 1e3 * 1e-12 * scale          # the check resolves the flux


def test_rest_state_gradients_are_finite():
    """Zero shear (mp = 0) with stable, neutral and unstable N2: km and its JVP/VJP stay
    finite at the default and at the hard limit (vote V19)."""
    j, z = _bank("default")
    n2 = jnp.stack([jnp.full(41, v) for v in (1e-4, 0.0, -1e-4)])
    rho_ic, mls = jnp.asarray(z["out_rho_ic"][:3]), jnp.asarray(z["out_mix_len_sq"][:3])
    lf = jnp.asarray(z["out_louis_factor"][:3])
    for cfg in (tmx.IconTmxConfig(), tmx.IconTmxConfig(**tmx.ICON_TMX_HARD_LIMIT),
                tmx.IconTmxConfig(use_louis=False), tmx.IconTmxConfig(use_louis=False, **tmx.ICON_TMX_HARD_LIMIT)):
        def f(mp, n2):
            km, _ = tmx.eddy_viscosity_tmx(cfg, mp, n2, rho_ic, mls, lf, j("fract_land")[:3], j("fract_ice")[:3])
            return tmx.eddy_viscosity_to_cell(cfg, km)
        mp0 = jnp.zeros((3, 41))
        out, vjp = jax.vjp(f, mp0, n2)
        g = vjp(jnp.ones_like(out))
        _, t = jax.jvp(f, (mp0, n2), (jnp.ones_like(mp0), jnp.ones_like(n2)))
        assert all(np.isfinite(np.asarray(x)).all() for x in (out, *g, t)), cfg


def test_louis_smooth_float32_gradient_matches_float64():
    """V30: the smooth default's Louis term differentiates in float32 to 1e-3 of the float64
    derivative for realistic shear (ICON's form loses a factor ~2 at mp = 1e-10)."""
    cfg = tmx.IconTmxConfig()
    sw = tmx._switches(cfg)
    rpr = tmx.rturb_prandtl(cfg)

    def grads(dtype, mp, n2):
        f = lambda m, n: tmx.stability_term_louis(sw, m, n, rpr, cfg.louis_constant_b,  # noqa: E731
                                                  jnp.asarray(3.0, dtype), cfg.ri_abs_width)
        m, n = jnp.asarray(mp, dtype), jnp.asarray(n2, dtype)
        out, vjp = jax.vjp(f, m, n)
        _, t = jax.jvp(f, (m, n), (jnp.ones_like(m), jnp.zeros_like(n)))
        return np.asarray(vjp(jnp.ones_like(out))[0], np.float64), np.asarray(t, np.float64)
    mp = np.array([[1e-10, 1e-8, 1e-6, 1e-4]] * 2)
    n2 = np.array([[-1e-4] * 4, [1e-6] * 4])
    (v32, t32), (v64, t64) = grads(jnp.float32, mp, n2), grads(jnp.float64, mp, n2)
    np.testing.assert_allclose(t64, v64, rtol=1e-9)
    np.testing.assert_allclose(v32, v64, rtol=1e-3)
    np.testing.assert_allclose(t32, t64, rtol=1e-3)


def test_switches_max_is_positively_homogeneous():
    """V30 rests on max_rel(c a, c b) = c max_rel(a, b) for c > 0 (relative band)."""
    sw = tmx._switches(tmx.IconTmxConfig())
    a = jnp.linspace(-2.0, 2.0, 801)
    b = jnp.full_like(a, 0.3)
    for c in (1e-12, 0.5, 7.0):
        np.testing.assert_allclose(np.asarray(sw.max(c * a, c * b)), c * np.asarray(sw.max(a, b)), rtol=1e-13, atol=0)


def test_energy_budget_dissipation_factor():
    """V31: heating = f * (kinetic energy the diffusion removed) + canopy melt; the rest,
    (1 - f) of it, leaves the budget as in ICON.  Banked default (f = 1) and km_const_scaled (f = 0.6)."""
    for case in ("default", "km_const_scaled"):
        j, z = _bank(case)
        f = float(z["set_dissipation_factor"])
        dt = float(z["in_dtime"])
        tend0 = jnp.asarray(np.random.default_rng(1).normal(0.0, 1e-4, z["in_temp"].shape))
        heat, dke, tend, new_ta = tmx.update_energy_tendencies(dt, f, j("mair"), j("cvair"), j("q_snocpymlt"),
                                                               j("u"), j("u_new"), j("v"), j("v_new"), j("temp"),
                                                               tend0)
        # the diagnosed heat is what the temperature update deposits: cvair dT/dt = heating
        np.testing.assert_allclose(z["in_cvair"] * (np.asarray(tend) - np.asarray(tend0)), np.asarray(heat),
                                   rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(np.asarray(new_ta), z["in_temp"] + np.asarray(tend) * dt, rtol=1e-14)
        ke_loss = (0.5 * z["in_mair"] * (z["in_u"] ** 2 - z["in_u_new"] ** 2 + z["in_v"] ** 2
                                         - z["in_v_new"] ** 2)).sum(axis=1) / dt
        col = np.asarray(heat).sum(axis=1)
        np.testing.assert_allclose(col, f * ke_loss - z["in_q_snocpymlt"], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(ke_loss - np.asarray(dke).sum(axis=1), (1.0 - f) * ke_loss, rtol=1e-9, atol=1e-9)
    assert f == 0.6


def test_energy_heating_with_moisture_changed_cv():
    """codex rounds 10-12 (V35): ICON converts the heat with cvair, a snapshot taken before
    two-moment microphysics (get_cvair, mo_aes_phy_main), independent of the moisture here; measured
    as an internal-energy increment at the diffused moisture it is heating * mair * cv_new / cvair."""
    from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import internal_energy
    j, z = _bank("default")
    c = icon_aes_graupel_constants()

    def cv(qv, qc, qi):
        ql, qs = qc + z["in_qr"], qi + z["in_qs"] + z["in_qg"]
        return c["cvd"] * (1.0 - qv - ql - qs) + c["cvv"] * qv + c["clw"] * ql + c["ci"] * qs

    cvair = z["in_cvair"]                  # independent draw, mair * U(700, 730)
    cv_new = cv(z["in_qv_new"], z["in_qc_new"], z["in_qi_new"])
    dt = float(z["in_dtime"])
    heat, _, _, new_ta = tmx.update_energy_tendencies(
        dt, 1.0, j("mair"), jnp.asarray(cvair), j("q_snocpymlt"), j("u"), j("u_new"),
        j("v"), j("v_new"), j("temp"), jnp.zeros_like(j("temp")))
    e = lambda t: internal_energy(c, t, z["in_qv_new"], z["in_qc_new"] + z["in_qr"],  # noqa: E731
                                  z["in_qi_new"] + z["in_qs"] + z["in_qg"], 1.0, 1.0)
    du = z["in_mair"] * (np.asarray(e(new_ta)) - np.asarray(e(z["in_temp"]))) / dt
    np.testing.assert_allclose(du, np.asarray(heat) * z["in_mair"] * cv_new / cvair, rtol=1e-7, atol=1e-9)
    assert not np.allclose(du, np.asarray(heat), rtol=1e-8, atol=0)   # cv did change


def test_louis_zero_shear_float32_derivatives_are_finite():
    """codex round 2: Ri = 2 N2 / MAX(1e-28, mp) must not form 1/1e-28**2 (overflow in
    float32) in its derivative; zero and tiny shear, stable / neutral / unstable N2."""
    cfg = tmx.IconTmxConfig()
    sw = tmx._switches(cfg)
    mp = jnp.asarray([[0.0, 0.0, 0.0, 1e-30, 1e-6]], dtype=jnp.float32)
    n2 = jnp.asarray([[1e-4, 0.0, -1e-4, 1e-4, -1e-4]], dtype=jnp.float32)
    f = lambda m, n: tmx.stability_term_louis(sw, m, n, tmx.rturb_prandtl(cfg), cfg.louis_constant_b,  # noqa: E731
                                              jnp.float32(3.0), cfg.ri_abs_width)
    out, vjp = jax.vjp(f, mp, n2)
    _, t = jax.jvp(f, (mp, n2), (jnp.ones_like(mp), jnp.ones_like(n2)))
    assert out.dtype == jnp.float32
    assert all(np.isfinite(np.asarray(x)).all() for x in (out, *vjp(jnp.ones_like(out)), t))


def test_default_jit_parity():
    z = np.load(FIX / "default.npz")
    j = lambda k: jnp.asarray(z["in_" + k])  # noqa: E731
    cfg = tmx.IconTmxConfig()
    args = (j("mech_prod"), j("bruvais_in"), jnp.asarray(z["out_rho_ic"]), jnp.asarray(z["out_mix_len_sq"]),
            jnp.asarray(z["out_louis_factor"]), j("fract_land"), j("fract_ice"))
    eager = tmx.eddy_viscosity_tmx(cfg, *args)
    jitted = jax.jit(lambda *a: tmx.eddy_viscosity_tmx(cfg, *a))(*args)
    for e, k in zip(eager, jitted):
        np.testing.assert_allclose(np.asarray(e), np.asarray(k), rtol=1e-13, atol=0.0)


def test_compare_port_smooth_mode_refuses_matched_non_finite():
    """codex round 11: matching NaN / inf on both sides is a bitwise match only in hard mode."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tmx_compare_port", PV / "port" / "compare_port.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    o = np.array([[1.0, np.nan], [np.inf, 2.0]])
    assert cp.column_gap(o, o.copy(), require_finite=False) is None
    assert cp.column_gap(o, o.copy(), require_finite=True) == [np.inf, np.inf]
    assert cp.column_gap(o[:1, :1], o[:1, :1].copy(), require_finite=True) is None


@pytest.mark.parametrize("flags", [[], ["--mutant"], ["--widths", "default"]])
def test_compare_port_fails_on_non_finite_in_finite_fixture(tmp_path, flags):
    """V36, codex round 13 (behavioural): a NaN in a finite fixture's banked output fails the
    compare in every mode, including the --mutant control whose mismatches are otherwise allowed."""
    z = dict(np.load(FIX / "default.npz"))
    z["out_km_c"] = z["out_km_c"].copy()
    z["out_km_c"][0, 0] = np.nan
    np.savez(tmp_path / "default.npz", **z)
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(tmp_path), *flags],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 1 and "RESULT NON-FINITE GAP" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
