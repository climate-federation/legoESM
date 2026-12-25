"""ICON's hail and radar diagnostics (mo_opt_nwp_diagnostics), hard form, vs the compiled oracle.

Fixtures, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_opt_diag_hail_radar/RULES.md``.  The bitwise
runs are subprocesses with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc's exp, log
and tanh.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_hail_radar_diagnostics as hrd  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_graupel import IconGraupelConfig  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_opt_diag_hail_radar"
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
           JAX_PLATFORMS="cpu")
HAIL = tables.PARTICLES["hail"]


def _compare(*extra, env=ENV):
    """Exit status, {what: verdict} of the RESULT lines, and the end of the output."""
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked" / "fixtures"), *extra],
                       capture_output=True, text=True, env=env)
    verdicts = dict(ln[len("RESULT "):].split(": ", 1) for ln in r.stdout.splitlines() if ln.startswith("RESULT "))
    return r.returncode, verdicts, r.stdout[-4000:] + r.stderr[-4000:]


# ------------------------------------------------------------------------------------------ against compiled ICON
def test_oracle_bitwise():
    """Every banked array, eager and under jit; also: no echo above kstart_moist."""
    status, v, tail = _compare()
    assert status == 0, tail
    assert v["port-vs-oracle (hard form, mutant='')"] == (
        "28 files, 126 calls, arrays bitwise: eager 152/152, jit 152/152 -> ALL BITWISE"), tail


def test_oracle_with_jax_functions():
    """The module as a user calls it: XLA's own exp and log and default XLA flags."""
    status, v, tail = _compare("--native", env={k: x for k, x in ENV.items() if k != "XLA_FLAGS"})
    assert status == 0, tail
    assert v["native exp / log vs oracle"].endswith("-> WITHIN 1e-12"), tail


def test_every_planted_change_is_noticed():
    status, v, tail = _compare("--sweep")
    assert status == 0, tail
    assert v["mutant control, unchanged source, eager"] == "BITWISE", tail
    assert v["mutants"] == "54/54 caught; not caught: none", tail


@pytest.mark.parametrize("mutant, files", [("tcond_strict", {"g1_tcond_literal"}), ("echo_strict", {"g1_echo_ties"})])
def test_the_comparison_fails_where_the_port_is_changed(mutant, files):
    """Only these files hold a value exactly at the threshold: they fail, all others stay bitwise."""
    status, v, tail = _compare("--mutant", mutant)
    assert status == 4, tail
    assert v.pop(f"port-vs-oracle (hard form, mutant={mutant!r})").endswith("NOT ALL BITWISE"), tail
    assert {k.split()[0] for k, s in v.items() if s.startswith("DIFF")} == files, tail
    assert len(v) == 28 and all(s.startswith(("DIFF", "BITWISE")) for s in v.values()), tail


# ------------------------------------------------------------------------------------------ closed forms
def test_column_water_of_a_uniform_column():
    """Vapour counts from kstart, condensates from kstart_moist; 5 levels of 100 kg/m^2 of air."""
    one = jnp.ones((2, 5))
    args = dict(rho=0.5 * one, dz=200.0 * one, qv=0.01 * one, condensates=[1e-3 * one, 2e-3 * one])
    np.testing.assert_allclose(hrd.icon_compute_field_twater(**args), 5 * 1.3, rtol=1e-13)
    np.testing.assert_allclose(hrd.icon_compute_field_twater(**args, kstart=1, kstart_moist=3), 4 * 1.0 + 2 * 0.3, rtol=1e-13)


def test_condensate_colder_than_minus_10_degC():
    one = jnp.ones((1, 4))
    temp = jnp.array([[230.0, 260.0, 264.0, 280.0]])
    total, cold = hrd.icon_compute_field_tcond_max(rho=one, dz=100.0 * one, temp=temp, qc=1e-3 * one, qr=1e-3 * one, qh=2e-3 * one,
                                                   tcond_max=jnp.array([1.0]), tcond10_max=jnp.array([0.9]))
    np.testing.assert_allclose(total, 1.6, rtol=1e-13)
    assert cold[0] == 0.9                            # 0.8 colder than -10 degC: the stored value stays


def test_echo_top_half_way_between_two_levels():
    """Z^0.66666 of 1 and 3 around a threshold of 2: half way in height and in the logarithm of the pressure."""
    p = 1.0 / 0.66666
    z = jnp.array([[0.0, 1.0, 3.0**p, 0.0], [0.0] * 4])
    dbz = (10.0 * math.log10(2.0**p),)
    height, pres = jnp.array([[9e3, 6e3, 4e3, 1e3]] * 2), jnp.array([[3e4, 4e4, 9e4, 9.5e4]] * 2)
    missing = jnp.full((2, 1), -999.0)
    for echo_top, x, middle in ((hrd.icon_compute_field_echotopinm, height, 5e3), (hrd.icon_compute_field_echotop, pres, 6e4)):
        got = echo_top(z, x, missing, dbz)
        assert got.shape == (2, 1)
        np.testing.assert_allclose(got[0], middle, rtol=1e-12)
        assert got[1, 0] == -999.0                   # no echo: the stored value stays
    # stored values: the higher echo top wins
    np.testing.assert_array_equal(hrd.icon_compute_field_echotop(z, pres, jnp.full((2, 1), 5e4), dbz), 5e4)
    np.testing.assert_array_equal(hrd.icon_compute_field_echotopinm(z, height, jnp.full((2, 1), 7e3), dbz), 7e3)


def test_kinetic_energy_flux_is_the_integral_over_the_mass_distribution():
    """1/2 int x (a x^b + A)^3 N(x) dx with N(x) = c x^nu exp(-l x^mu), integrated numerically in log x."""
    q, n, u, v, w = 2.0e-3, 5.0, 12.0, 16.0, -10.0
    nu, mu, a, b = (HAIL[k] for k in ("nu", "mu", "a_vel", "b_vel"))
    log_x = np.linspace(math.log(1e-16), math.log(1.0), 40001)
    x = np.exp(log_x)

    def moment(lam, k):
        return np.trapezoid(x ** (nu + k + 1.0) * np.exp(-lam * x**mu), log_x)      # dx = x dlog x

    lam = (math.gamma((nu + 2.0) / mu) / math.gamma((nu + 1.0) / mu) * n / q) ** mu
    np.testing.assert_allclose(moment(lam, 1) / moment(lam, 0), q / n, rtol=1e-6)
    for wind, extra in ((False, 0.0), (True, 0.2 * 20.0 + 0.2 * 10.0)):
        integrand = 0.5 * x * (a * x**b + extra) ** 3 * x**nu * np.exp(-lam * x**mu) * x
        want = n / moment(lam, 0) * np.trapezoid(integrand, log_x)
        one = jnp.ones((1, 6))
        got = hrd.icon_compute_field_kef_2mom_surf(HAIL, q_hail=q * one, n_hail=n * one, u=u * one, v=v * one, w=w * jnp.ones((1, 7)),
                                                   config=hrd.IconHailRadarConfig(lwindeffect=wind))
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_hail_diameters():
    """a_geo x^b_geo on the lowest level; the largest one is 1.6 times it, or 0 below any of the three thresholds."""
    q, n = jnp.array([[0.0, 1e-3]] * 4), jnp.array([[0.0, 1.0]] * 4)
    want = HAIL["a_geo"] * 1e-3 ** HAIL["b_geo"]
    np.testing.assert_allclose(hrd.icon_compute_field_dmhail_2mom_surf(HAIL, q, n), want, rtol=1e-12)
    np.testing.assert_allclose(hrd.icon_compute_field_dmean_2mom(HAIL, q, n, kstart_moist=1), [[0.0, want]] * 4, rtol=1e-12)
    largest = hrd.icon_compute_field_demaxhail_2mom_surf(
        HAIL, q_hail=q, n_hail=n, rho=jnp.array([[1.0, 1.0], [1.0, 0.01], [1.0, 1.0], [1.0, 1.0]]),
        hail_gsp_rate=jnp.array([1e-2, 1e-2, 1e-4, 1e-2]), kef_hail_s=jnp.array([1.0, 1.0, 1.0, 0.1]))
    np.testing.assert_allclose(largest, [1.6 * want, 0.0, 0.0, 0.0], rtol=1e-12)


# ------------------------------------------------------------------------------------------ what ICON stops on
def _one_moment(gscp):
    x = jnp.full((2, 3), 1e-3)
    fields = dict(t=x + 280.0, rho=x + 1.0, q_cloud=x, q_rain=x, q_ice=x, q_snow=x, q_graupel=x)
    return hrd.icon_dbz3d_lin_constants(gscp, IconGraupelConfig()), dict(inwp_gscp=gscp, **fields)


def _two_moment(gscp):
    x = jnp.full((2, 3), 1e-3)
    species = ("cloud", "rain", "ice", "snow", "graupel", "hail")
    fields = {f"q_{s}": x for s in species} | {f"n_{s}": 1e6 * x for s in species}
    return hrd.icon_dbz3d_lin_constants(gscp, tables.COEFFICIENTS), dict(inwp_gscp=gscp, t=x + 280.0, rho=x + 1.0, luse_mu_dm_rain=False, **fields)


@pytest.mark.parametrize("gscp", [0, 9])
def test_unknown_microphysics_scheme_raises(gscp):
    with pytest.raises(ValueError, match="not available for this microphysics scheme"):
        hrd.icon_dbz3d_lin_constants(gscp, IconGraupelConfig())
    c, args = _one_moment(1)
    with pytest.raises(ValueError, match="not available for this microphysics scheme"):
        hrd.icon_compute_field_dbz3d_lin(c, **{**args, "inwp_gscp": gscp})


def test_missing_inputs_of_the_reflectivity_raise():
    """The kernels below would take a constant droplet mass, or leave the liquid out, without a word."""
    c, args = _one_moment(1)
    number = jnp.full(2, 1e8)
    with pytest.raises(ValueError, match="cloud_num"):
        hrd.icon_compute_field_dbz3d_lin(c, **args, icpl_aero_gscp=1)
    with pytest.raises(ValueError, match="acdnc"):
        hrd.icon_compute_field_dbz3d_lin(c, **args, icpl_aero_gscp=2, cloud_num=number)
    c, args = _two_moment(7)
    with pytest.raises(ValueError, match="ql_hail"):
        hrd.icon_compute_field_dbz3d_lin(c, **args, ql_graupel=args["q_graupel"])


@pytest.mark.parametrize("case", [_one_moment(2), _two_moment(4)], ids=["one-moment", "two-moment"])
def test_no_echo_above_kstart_moist(case):
    c, args = case
    everywhere = hrd.icon_compute_field_dbz3d_lin(c, **args)
    below = hrd.icon_compute_field_dbz3d_lin(c, **args, kstart_moist=2)
    assert (everywhere > 0.0).all()
    np.testing.assert_array_equal(below, everywhere.at[:, :2].set(0.0))


def test_other_wrong_arguments_raise():
    x = jnp.ones((1, 4))
    with pytest.raises(ValueError, match="at least one of tcond_max and tcond10_max"):
        hrd.icon_compute_field_tcond_max(rho=x, dz=x, temp=x, qc=x, qr=x)
    for echo_top in (hrd.icon_compute_field_echotop, hrd.icon_compute_field_echotopinm):
        with pytest.raises(ValueError, match="1 stored echo tops for 2 thresholds"):
            echo_top(x, x, jnp.full((1, 1), -999.0), (18.0, 20.0))
