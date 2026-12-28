"""ICON NWP radar reflectivity port (mo_opt_nwp_reflectivity), hard form, vs the compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/nwp_radar_reflectivity/banked/fixtures`` (gfortran 10.2
-O0, ICON's literal kinds; coverage and UNCOVERED lines in RULES.md there).  The bitwise run is a
subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc
exp / log / tanh.  The full mutant sweep is ``port/compare_port.py --sweep``.
"""
import math
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_radar_reflectivity as irr  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_graupel import IconGraupelConfig  # noqa: E402

PV = (Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle"
      / "nwp_radar_reflectivity")
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
           JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


HARD = irr.IconRadarReflectivityConfig(**irr.ICON_RADAR_REFLECTIVITY_HARD_LIMIT)


def _compare(*extra, env=ENV):
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"),
                        str(PV / "banked" / "fixtures"), *extra],
                       capture_output=True, text=True, env=env, timeout=1800)
    verdicts = dict(ln[len("RESULT "):].split(": ", 1) for ln in r.stdout.splitlines()
                    if ln.startswith("RESULT "))
    return r, verdicts, r.stdout[-4000:] + r.stderr[-4000:]


def test_oracle_bitwise():
    """Every banked number: coefficients, mu-D relation, reflectivity on the cells ICON computes."""
    r, v, tail = _compare()
    assert r.returncode == 0, tail
    assert v["port-vs-oracle (hard form, mutant='')"] == (
        "57 files, 81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE"), tail


def test_oracle_with_jax_functions():
    """The module as a user calls it: XLA's own exp / log / tanh and default XLA flags."""
    r, v, tail = _compare("--native", env={k: x for k, x in ENV.items() if k != "XLA_FLAGS"})
    assert r.returncode == 0, tail
    verdict = v["native exp / log / tanh vs oracle"]
    assert verdict.startswith("20646 cells") and verdict.endswith("-> WITHIN 1e-12"), tail


@pytest.mark.parametrize("mutant, differ", [
    # only the edge files hold cells with exactly this value (T = T_melt; cloud water = threshold)
    ("melt_1mom", {"g1m0_edges", "g1m0_edges_low_threshold", "g1m0_aer2_3d_edges", "g1m5_edges",
                   "g2m0_edges", "g2m5_edges", "g3m0_edges", "t4_edges", "t4x_edges", "t7_edges"}),
    ("rain_in_cloud", {"t4_edges", "t4x_edges", "t7_edges"}),
])
def test_one_changed_comparison_is_caught(mutant, differ):
    """Control: the same comparison fails, in exactly these files, when ``<`` becomes ``<=`` (or
    ``>`` becomes ``>=``) at one place of the port."""
    r, v, tail = _compare("--mutant", mutant)
    assert r.returncode == 4, tail
    assert v.pop(f"port-vs-oracle (hard form, mutant={mutant!r})").endswith("NOT ALL BITWISE"), tail
    assert {n for n, s in v.items() if s.startswith("DIFF")} == differ, tail
    assert {n for n, s in v.items() if s.startswith("BITWISE")} == set(v) - differ, tail


def test_default_arguments_are_what_icons_caller_passes():
    """The scalars the compiled library reported, and the threshold of compute_field_dbz3d_lin."""
    with np.load(PV / "banked" / "fixtures" / "t4_params.npz") as f:
        caller = dict(zip(("rho_w", "rho_ice", "k_w", "k_ice", "t_melt"), f["in_c"].tolist()),
                      q_crit_radar=1e-8)
    one = partial(irr.icon_dbz_1mom_constants, IconGraupelConfig(), igscp=2)
    two = partial(irr.icon_dbz_2mom_constants, tables.COEFFICIENTS)
    assert one() == one(**caller) and two() == two(**caller)
    for k, x in caller.items():
        for f in (one, two):
            assert f() != f(**{**caller, k: 1.01 * x}), k


def _one(shape=(2, 3), **over):
    z = jnp.zeros(shape)
    a = dict(t=z + 260.0, rho=z + 1.0, q_cloud=z, q_rain=z, q_ice=z, q_snow=z)
    return {**a, **over}


def test_marshall_palmer_rain():
    """Rain with ICON's N0 = 8e6 m^-4 and mu = 0: Z = 720 N0 (pi rho_w N0 / q)^(-7/4) [m^6/m^3]."""
    q = jnp.array([[1e-3, 1e-5, 1e-9]])                     # the last one is below the threshold
    c = irr.icon_dbz_1mom_constants(IconGraupelConfig(), igscp=1)
    z = irr.icon_compute_field_dbz_1mom(c, **_one((1, 3), q_rain=q))
    n0 = 8.0e6
    want = [720.0 * n0 * (math.pi * 1000.0 * n0 / v) ** -1.75 * 1e18 for v in (1e-3, 1e-5)]
    np.testing.assert_allclose(z[0], [*want, 0.0], rtol=1e-12)
    assert 43.0 < 10.0 * math.log10(float(z[0, 0])) < 43.2  # dBZ of heavy rain


@pytest.mark.parametrize("t, factor", [(260.0, (1000.0 / 916.7) ** 2 * 0.176 / 0.93), (280.0, 1.0)])
def test_two_moment_ice_counts_as_water_from_the_melting_point(t, factor):
    """Graupel of one mean mass x: Z = moment_gamma (6 / (pi rho_w))^2 q x times the ice factor."""
    f = jnp.ones((1, 2))
    a = _two(t=t * f, rho=0.5 * f, q_graupel=2e-3 * f, n_graupel=2e3 * f)   # x = 1e-6 kg
    c = irr.icon_dbz_2mom_constants(tables.COEFFICIENTS)
    z = irr.icon_compute_field_dbz_2mom(c, **a, luse_mu_dm_rain=True)
    m2 = tables.moment_gamma(tables.PARTICLES["graupel"], 2)
    want = m2 * (6.0 / (math.pi * 1000.0)) ** 2 * 1e-3 * 1e-6 * factor * 1e18
    np.testing.assert_allclose(z, np.full((1, 2), want), rtol=1e-12)


def _two(shape=(1, 2), **over):
    names = ("cloud", "rain", "ice", "snow", "graupel", "hail")
    z = jnp.zeros(shape)
    return {**{f"{v}_{s}": z for s in names for v in "qn"}, "t": z + 260.0, "rho": z + 1.0, **over}


@pytest.mark.parametrize("config", [HARD, irr.IconRadarReflectivityConfig()], ids=["hard", "default"])
def test_dry_cell_stays_dry_when_the_mu_d_factor_is_infinite(config):
    """rain_cmu0 = rain_cmu1 = 0, rain_cmu4 = -1 (a legal namelist) gives mu = -1 and a division by
    zero in the mu-D factor; ICON never evaluates it below the rain threshold.  No banked fixture has
    this shape, so the bitwise comparison does not see the mask of the rain term that the hard form
    needs here; the default is protected twice, by that mask and by the guard of the denominator."""
    tuned = dict(rain_coeffs_cmu0=0.0, rain_coeffs_cmu1=0.0, rain_coeffs_cmu4=-1.0)
    c = irr.icon_dbz_2mom_constants(tables.COEFFICIENTS | tuned)
    z = irr.icon_compute_field_dbz_2mom(c, **_two(), luse_mu_dm_rain=True, config=config)
    np.testing.assert_array_equal(z, 0.0)


def test_droplet_number_selection_and_broadcast():
    """[ncol, nlev] arrays with a [ncol] surface number; igscpaer = 2 takes the 3-D number; the
    1e7 floor; Z of cloud water goes as 1 / number."""
    c = irr.icon_dbz_1mom_constants(IconGraupelConfig(), igscp=1)
    a = _one(q_cloud=jnp.full((2, 3), 1e-3), config=HARD)
    n3 = jnp.array([[1e8, 2e8, 4e8], [1e6, 1e7, 2e7]])
    surface = irr.icon_compute_field_dbz_1mom(c, **a, n_cloud_s=n3[:, 0], n_cloud=n3)
    np.testing.assert_allclose(surface[0] / surface[1], 0.1, rtol=1e-14)     # 1e7 / 1e8
    full = irr.icon_compute_field_dbz_1mom(c, **a, n_cloud_s=n3[:, 0], n_cloud=n3, igscpaer=2)
    np.testing.assert_allclose(full * jnp.maximum(n3, 1e7), full[0, 0] * 1e8, rtol=1e-14)


def test_unsupported_scheme_and_missing_graupel_raise():
    """ICON's two CALL finish arms."""
    for igscp in (0, 4, 9):
        with pytest.raises(ValueError, match="not implemented for DBZ calculation"):
            irr.icon_dbz_1mom_constants(IconGraupelConfig(), igscp=igscp)
    c = irr.icon_dbz_1mom_constants(IconGraupelConfig(), igscp=2)
    with pytest.raises(ValueError, match="q_graupel needed for inwp_gscp = 2"):
        irr.icon_compute_field_dbz_1mom(c, **_one())
    z = irr.icon_compute_field_dbz_1mom(c, **_one(q_graupel=jnp.full((2, 3), 1e-3)))
    assert (z > 0.0).all()
    # inwp_gscp 1 and 3 have no graupel arm: ICON ignores the argument
    c1 = irr.icon_dbz_1mom_constants(IconGraupelConfig(), igscp=1)
    z = irr.icon_compute_field_dbz_1mom(c1, **_one(q_graupel=jnp.full((2, 3), 1e-3)))
    assert (z == 0.0).all()
