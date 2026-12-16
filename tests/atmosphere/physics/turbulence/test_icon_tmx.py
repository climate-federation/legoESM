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
    area): MIN(max_turb_scale, NaN) = NaN reaches km_ic."""
    louis, classic = (np.load(FIX / f"{c}.npz")["out_km_ic"] for c in ("nan_signed_zero", "nan_signed_zero_classic"))
    louis_c = np.load(FIX / "nan_signed_zero.npz")["out_km_c"]
    assert np.isnan(louis[10]).any() and np.isnan(louis_c[10]).any()
    assert (classic[11][20:22] == 0.0).all() and not np.signbit(classic[11][20:22]).any()
    z = classic[12][3:8]
    assert (z == 0.0).all() and not np.signbit(z).any()
    assert np.isnan(classic[13]).all()


# site -> an array that must differ when only that site's operands are swapped; None = no
# input can tell the two orders apart (RULES.md T2): MAX(eps, mp) with mp = NaN also
# multiplies the root by NaN, and MAX(1 - Ri rPr, q) has a NaN operand only when both are.
SITE_WITNESS = {
    "classic_max0": "nan_signed_zero_classic/km_ic",
    "louis_eps": None,
    "louis_min1": "nan_signed_zero/km_ic",
    "louis_max": None,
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


@pytest.mark.parametrize("bad", [dict(solver_type=3), dict(energy_type=0), dict(limiter_rel_width=-0.1)])
def test_validate_config_raises(bad):
    with pytest.raises(ValueError):
        tmx.validate_config(tmx.IconTmxConfig(**bad))
    with pytest.raises(ValueError):
        tmx.surface_energy_flux(3, 1.0, 1.0, 1.0)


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


def test_louis_float32_gradient_window_is_pinned():
    """V29 KNOWN LIMITATION: in float32 the Louis term's derivative overflows just above the
    1e-28 floor (dRi/dmp = -2 N2 / mp**2) and is finite again from mp ~ 1e-19 up."""
    cfg = tmx.IconTmxConfig()
    sw = tmx._switches(cfg)
    f = lambda m, n: tmx.stability_term_louis(sw, m, n, tmx.rturb_prandtl(cfg), cfg.louis_constant_b,  # noqa: E731
                                              jnp.float32(3.0), cfg.ri_abs_width)
    n2 = jnp.full((1, 4), -1e-4, dtype=jnp.float32)
    mp = jnp.asarray([[2e-28, 1e-19, 1e-10, 1e-4]], dtype=jnp.float32)
    _, t = jax.jvp(f, (mp, n2), (jnp.ones_like(mp), jnp.zeros_like(n2)))
    t = np.asarray(t)
    assert not np.isfinite(t[0, 0]) and np.isfinite(t[0, 1:]).all(), t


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
