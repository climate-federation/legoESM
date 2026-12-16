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
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402
from legoesm.timestepping.tridiagonal import thomas_solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_tmx"
FIX = PV / "banked"
N_ARRAYS = 294


def _compare(*flags):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm", *flags],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


def test_constants_are_icons():
    c = icon_aes_graupel_constants()
    assert tmx._GRAV == constants.g_icon and tmx._CPD == constants.c_pd
    assert tmx._RD == c["rd"] and tmx._CVD == c["cvd"]          # same cvd as the internal_energy it adds to
    assert tmx._RD_O_CPD == constants.R_d_icon / constants.c_pd and tmx._P0REF == constants.p0ref_icon


def test_icon_tmx_oracle_bitwise():
    """Every routine output on all banked fixtures, bitwise at the hard limit."""
    out = _compare()
    assert f"RESULT port-vs-oracle (hard, libm=True, mutant=False): {N_ARRAYS} arrays, {N_ARRAYS} BITWISE, 0 differ" \
        in out, out[-4000:]


def test_icon_tmx_mutant_control_differs():
    """The compare can fail: ICON's tdma order replaced by the repo's normalised Thomas."""
    out = _compare("--mutant")
    line = [x for x in out.splitlines() if x.startswith("RESULT")][-1]
    assert "mutant=True" in line and " 0 differ" not in line, line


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


@pytest.mark.parametrize("solver_type", [1, 2])
def test_vdiff_tracer_conserves_column_mass(solver_type):
    """sum(mair (new - old)) = -sfc_flx dt: diffusion moves mass, the surface flux is the only source."""
    z = np.load(FIX / "default.npz")
    j = lambda k: jnp.asarray(z["in_" + k])  # noqa: E731
    kh = jnp.asarray(z["out_kh_ic"])
    dt = float(z["in_dtime"])
    for co2 in (False, True):
        _, new = tmx.vdiff_tracer(solver_type, dt, j("mair"), j("inv_dz_ic"), kh, j("evapotrans"), j("qv"), co2_sign=co2)
        dm = np.asarray(jnp.sum(j("mair") * (new - j("qv")), axis=1))
        src = (1.0 if co2 else -1.0) * np.asarray(j("evapotrans")) * dt
        np.testing.assert_allclose(dm, src, rtol=1e-9, atol=1e-12 * float(np.sum(z["in_mair"] * z["in_qv"], 1).max()))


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
