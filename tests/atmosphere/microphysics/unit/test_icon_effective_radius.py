"""ICON NWP effective radius port (mo_reff_main) vs the compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/effective_radius/banked/fixtures`` (inputs
before / outputs after the oracle call, built without -fdefault-real-8 like ICON; gcov
coverage and the UNCOVERED arms in port/RULES.md).  The bitwise run is a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc
exp / log / pow hooks; it also checks the static coefficients against the oracle's
t_reff_calc readback and that the port raises where ICON returns failure (e_* fixtures).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from legoesm import constants

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_effective_radius as ire  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "effective_radius"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
           JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


def _compare(*extra):
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm", *extra],
                          capture_output=True, text=True, env=ENV, timeout=1800)


def test_icon_effective_radius_oracle_bitwise():
    """Every banked fixture, every OUT/INOUT array and coefficient, bitwise at the hard limit."""
    r = _compare()
    line = f"RESULT port-vs-oracle (hard, libm=True, mutant=''): {len(META)} fixtures, ALL BITWISE"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_single_precision_literal_mutant_is_caught():
    """Control: combine_reff's 5e-5 as a double (ICON's is single precision) must not pass."""
    r = _compare("--mutant", "qcrit")
    assert r.returncode == 4 and "NOT ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_fixtures_cover_every_routine_and_option():
    assert {m["kind"] for m in META.values()} == {"reff", "combine", "set_max"}
    ok = [m["opt"] for n, m in META.items() if m["kind"] == "reff" and not n.startswith("e_")]
    assert {o["microph_param"] for o in ok} == {1, 2, 3, 100, 101}
    assert {o["hydrometeor"] for o in ok} == {0, 1, 2, 3, 4}
    assert {o["grid_scope"] for o in ok} == {0, 1, 2}
    assert {o.get("reff_param", 0) for o in ok} == {0, 1, 11}
    assert {o.get("dsd_type", 0) for o in ok} == {0, 1, 2}
    assert {o.get("ncn_param") for o in ok} >= {0, 1, 4, 101, 102}
    assert {o.get("irad_aero", 0) for o in ok if o.get("icpl_aero_ice")} == {6, 7}
    assert any(o.get("gscp3") for o in ok) and any(not o.get("gscp3") for o in ok)
    for k in ("x_min", "x_max", "r_min", "r_max", "reff_fac", "mu", "nu"):
        assert any(k in o for o in ok), k
    # every fixture with a computation has mapped and unmapped cells
    for n, m in META.items():
        if m["kind"] == "reff" and not n.startswith("e_"):
            mask = np.load(FIX / f"{n}.npz")["out_mask"]
            assert 0 < mask.sum() < mask.size, n
    assert sum(n.startswith("e_") for n in META) >= 7


def _z():
    return jnp.ones((2, 3)) * 1e-5


@pytest.mark.parametrize("args, kw", [
    ((5, 0, 2), {}), ((0, 3, 2), {}), ((0, 0, 0), {}), ((0, 0, 4), {}), ((0, 0, 9), {}),
    ((0, 0, 2), dict(dsd_type=3)), ((0, 0, 2), dict(ncn_param=10)), ((0, 0, 2), dict(reff_param=2)),
    ((2, 0, 101), {}), ((0, 2, 2), {}), ((0, 0, 100), dict(dsd_type=2, mu=3.0)),
    ((0, 0, 2), dict(ncn_param=5)), ((2, 0, 100), dict(ncn_param=1)),
])
def test_init_raises_where_icon_fails_or_the_option_is_not_ported(args, kw):
    with pytest.raises(ValueError):
        ire.icon_init_reff_calc(*args, **kw)


def test_calculate_ncn_raises_on_unknown_aerosol_coupling_and_missing_fields():
    calc = ire.icon_init_reff_calc(1, 0, 2, ncn_param=1)
    c = ire.icon_reff_constants(calc)
    z = _z()
    with pytest.raises(ValueError, match="irad_aero"):
        ire.icon_calculate_ncn(calc, c, z > 0, q=z, rho=z, t=z + 250.0, icpl_aero_ice=1, irad_aero=5)
    calc = ire.icon_init_reff_calc(0, 0, 100, ncn_param=101)
    with pytest.raises(ValueError, match="3-D"):
        ire.icon_calculate_ncn(calc, ire.icon_reff_constants(calc), z > 0, q=z)
    with pytest.raises(ValueError, match="qtot"):
        ire.icon_reff_mapping(calc, z, z)


def test_unmapped_cells_keep_reff_and_zero_ncn():
    """ICON zeroes the whole ncn array and leaves reff untouched outside the mapping."""
    for n, m in META.items():
        if m["kind"] != "reff" or n.startswith("e_"):
            continue
        z = np.load(FIX / f"{n}.npz")
        off = z["out_mask"] == 0.0
        assert np.all(z["out_ncn"][off] == 0.0), n
        np.testing.assert_array_equal(z["out_reff"].reshape(off.shape)[off],
                                      z["in_reff"].reshape(off.shape)[off], err_msg=n)


def _column_case():
    """Two columns x 6 levels with liquid, ice, sub-threshold and capped cells."""
    t = jnp.array([[220.0, 240.0, 255.0, 265.0, 280.0, 290.0]] * 2)
    p = jnp.array([[2.0e4, 3.5e4, 5.0e4, 6.5e4, 8.0e4, 9.5e4]] * 2)
    dp = jnp.full_like(t, 1.5e4)
    q_v = jnp.full_like(t, 2.0e-3)
    qc = jnp.array([[0.0, 0.0, 2e-5, 3e-4, 1e-3, 5e-7], [0.0, 1e-7, 4e-6, 2e-3, 3e-3, 0.0]])
    qi = jnp.array([[5e-6, 2e-5, 1e-4, 1e-6, 0.0, 0.0], [3e-3, 4e-7, 6e-5, 0.0, 0.0, 0.0]])
    return t, p, q_v, dp, qc, qi


@pytest.mark.parametrize("hard", [True, False])
def test_cloud_properties_option_is_the_port(hard):
    """CloudConfig r_eff_scheme='icon_nwp' (what amip_production_icon_reff.yaml selects)
    hands RRTMGP exactly icon_nwp_cloud_reff's radii on the scheme's radiative condensate
    and cloud fraction; 'repo' is unchanged and an unknown scheme raises."""
    from legoesm.atmosphere.physics._shared import compute_rho
    from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    t, p, q_v, dp, qc, qi = _column_case()
    # A clean-air grid-mean droplet number [1/m3]: the 2e-3 / 3e-3 kg/kg cells then exceed
    # ICON's 30 um liquid cap.  (ICON's Fu ice radius stops at 38 um, its x_max, so the
    # 99 um ice cap cannot bind.)
    n_c = jnp.full_like(t, 5.0e6)
    kw = dict(q_cloud=qc, q_ice=qi, n_cloud=n_c)
    base = compute_cloud_properties(t, p, q_v, dp, build_cloud_config("resolved"), **kw)
    icon = compute_cloud_properties(t, p, q_v, dp, build_cloud_config(
        "resolved", r_eff_scheme="icon_nwp", icon_reff_hard_limit=hard), **kw)
    cc = build_cloud_config("resolved")
    fac = constants.rho_ice / cc.rho_cloud_ice       # vote WR14
    want = ire.icon_nwp_cloud_reff(t, compute_rho(t, p, q_v), qc, qi, base.cloud_fraction,
                                   base.r_eff_liq, base.r_eff_ice, n_cloud=n_c,
                                   ice_radius_factor=fac,
                                   widths=ire.ICON_REFF_HARD_LIMIT if hard else None)
    icon_only = ire.icon_nwp_cloud_reff(t, compute_rho(t, p, q_v), qc, qi, base.cloud_fraction,
                                        base.r_eff_liq, base.r_eff_ice, n_cloud=n_c,
                                        widths=ire.ICON_REFF_HARD_LIMIT)
    np.testing.assert_array_equal(icon.r_eff_liq, want[0])
    np.testing.assert_array_equal(icon.r_eff_ice, want[1])
    # ice ICON computes is restated in the optics' bulk-density convention, so the RRTMGP
    # table (read at 2 r rho_cloud_ice / rho_ice) sees ICON's diameter; cells ICON does not
    # compute (q_i <= 1e-6) keep the repo radius exactly (vote WR14)
    mapped, unmapped = np.asarray(qi > 1.1e-6), np.asarray(qi < 0.9e-6)   # outside the presence band
    assert mapped.any() and unmapped.any()
    np.testing.assert_array_equal(np.asarray(icon.r_eff_ice)[unmapped], np.asarray(base.r_eff_ice)[unmapped])
    if hard:
        np.testing.assert_allclose(np.asarray(icon.r_eff_ice)[mapped] * cc.rho_cloud_ice / constants.rho_ice,
                                   np.asarray(icon_only[1])[mapped], rtol=1e-15)
    np.testing.assert_array_equal(icon.cloud_fraction, base.cloud_fraction)
    assert np.any(np.asarray(icon.r_eff_liq) != np.asarray(base.r_eff_liq))
    assert float(jnp.max(icon.r_eff_liq)) <= ire.ICON_REFF_MAX_QC * (1 + 1e-12)
    capped = np.asarray(want[2]) < 1.0
    assert capped.any() and np.all(np.asarray(icon.lwp)[capped] < np.asarray(base.lwp)[capped])
    np.testing.assert_array_equal(icon.lwp, base.lwp * want[2])
    np.testing.assert_array_equal(icon.iwp, base.iwp * want[3])
    with pytest.raises(ValueError, match="r_eff_scheme"):
        compute_cloud_properties(t, p, q_v, dp, build_cloud_config("resolved", r_eff_scheme="bogus"),
                                 q_cloud=qc, q_ice=qi)


def test_cloud_properties_option_gradient_is_finite():
    """d(sum of radii and paths)/d(qc, qi) through the wired option at the default widths."""
    from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    t, p, q_v, dp, qc, qi = _column_case()
    cc = build_cloud_config("resolved", r_eff_scheme="icon_nwp")

    def loss(qc, qi):
        o = compute_cloud_properties(t, p, q_v, dp, cc, q_cloud=qc, q_ice=qi)
        return jnp.sum(o.r_eff_liq + o.r_eff_ice) * 1e4 + jnp.sum(o.lwp + o.iwp)
    g = jax.grad(loss, argnums=(0, 1))(qc, qi)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert any(np.abs(np.asarray(x)).max() > 0.0 for x in g)


def test_cloud_properties_option_traces_the_ice_density():
    """rho_cloud_ice is a tunable: the WR14 radius factor must trace (jit and grad)."""
    from legoesm.atmosphere.physics.clouds.cloud_fraction import compute_cloud_properties
    from legoesm.atmosphere.physics.clouds.config import build_cloud_config
    t, p, q_v, dp, qc, qi = _column_case()
    cc = build_cloud_config("resolved", r_eff_scheme="icon_nwp")

    def r_ice(rho_i):
        o = compute_cloud_properties(t, p, q_v, dp, cc._replace(rho_cloud_ice=rho_i),
                                     q_cloud=qc, q_ice=qi)
        return jnp.sum(o.r_eff_ice) * 1e4
    g = jax.jit(jax.grad(r_ice))(jnp.asarray(cc.rho_cloud_ice))
    assert np.isfinite(float(g)) and float(g) < 0.0     # r_ICON rho_ice / rho_cloud_ice

