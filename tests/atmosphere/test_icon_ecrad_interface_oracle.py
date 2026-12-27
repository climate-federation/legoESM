"""ICON's ecRad interface kernels (mo_nwp_ecrad_utilities, mo_nwp_ecrad_prep_aerosol) vs the compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/nwp_ecrad_interface_kernels/banked`` (ICON's own code, gfortran 10.2 -O0;
coverage and the UNCOVERED list in RULES.md there).  The bitwise run is a subprocess with fixed XLA flags and glibc
exp / log / tanh / cos / pow hooks (the configuration of the other ICON ports).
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

from legoesm.atmosphere.physics.radiation import icon_ecrad_interface as iei  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "nwp_ecrad_interface_kernels"
BANK = PV / "banked"
CFG = iei.IconEcradInterfaceConfig()


def _compare(*args):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), "--libm", *args],
                          capture_output=True, text=True, env=env, timeout=1800)


def test_every_banked_output_is_bitwise():
    """23 cases; the script refuses a bank that does not hold exactly the cases of fixtures.py."""
    r = _compare()
    n = 23
    last = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT port-vs-oracle")]
    assert r.returncode == 0 and last and last[0].startswith(f"RESULT port-vs-oracle: {n} cases") \
        and last[0].endswith("ALL BITWISE"), r.stdout[-4000:] + r.stderr[-4000:]


def test_one_changed_operation_per_kernel_is_caught():
    r = _compare("--all-mutants")
    assert r.returncode == 0 and "RESULT mutants: ALL CAUGHT" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_config_defaults_are_icons():
    """Against the values the oracle read back from ICON's namelist source lines (``default`` case)."""
    z = np.load(BANK / "default.npz")
    for f, v in CFG._asdict().items():
        if f not in iei.ICON_ECRAD_INTERFACE_HARD_LIMIT:                   # the smoothing widths are the port's own
            assert v == z[f"set_{f}"], f
    c = iei.icon_ecrad_interface_constants()
    assert c["vpp_ch4"] == tuple(z["set_vpp_ch4"]) and c["vpp_n2o"] == tuple(z["set_vpp_n2o"])
    assert iei.ICON_FACT_REFFC == z["set_fact_reffc"] and iei.ICON_CLC_MIN == z["set_clc_min"]


@pytest.mark.parametrize("field", [f for f in CFG._fields if f.startswith("irad_")])
def test_unknown_gas_selector_raises(field):
    with pytest.raises(ValueError, match=field):
        iei.ecrad_gas_units(CFG._replace(**{field: 99}))


def test_missing_gas_inputs_raise():
    p = jnp.full((1, 3), 5.0e4)
    c = iei.icon_ecrad_interface_constants()
    with pytest.raises(ValueError, match="qv"):
        iei.ecrad_set_gas(CFG, c, pres=p)
    with pytest.raises(ValueError, match=r"ext\[co2\]"):
        iei.ecrad_set_gas(CFG._replace(irad_co2=-1), c, pres=p, qv=p)
    with pytest.raises(ValueError, match=r"ghg_mmr\[ch4\]"):
        iei.ecrad_set_gas(CFG._replace(irad_ch4=4), c, pres=p, qv=p, ghg_mmr={"co2": 1e-3})


def _clouds(**kw):
    a = jnp.full((1, 2), 0.5)
    base = dict(qc=a * 1e-4, qi=a * 1e-5, clc=a, temp=a * 540.0, pres=a * 1.6e5, lat=jnp.zeros(1))
    return iei.ecrad_set_clouds(CFG, iei.icon_ecrad_interface_constants(), **dict(base, **kw))


OWN = dict(acdnc=jnp.full((1, 2), 1.0e8), fr_land=jnp.zeros(1), fr_glac=jnp.zeros(1))


@pytest.mark.parametrize("kw, match", [
    (dict(icpl_reff=3), "icpl_reff"),
    (dict(), "acdnc"),
    (dict(OWN, qc=None), "qc"),
    (dict(icpl_reff=1, reff_liq=jnp.full((1, 2), 1e-5), reff_frz=jnp.full((1, 2), 1e-5), qi=None), "qi"),
    (dict(icpl_reff=1), "reff_liq"),
    (dict(icpl_reff=1, reff_liq=jnp.full((1, 2), 1e-5)), "reff_frz"),
    (dict(OWN, use_general_cloud_optics=True, hyd_list=(1, 2, 6)), "hydrometeor index"),
    (dict(icpl_reff=2, use_general_cloud_optics=True, hyd_list=(3,)), "qr"),
])
def test_missing_or_unknown_cloud_inputs_raise(kw, match):
    with pytest.raises(ValueError, match=match):
        _clouds(**kw)


def test_branches_the_oracle_cannot_reach():
    """Static branches unreachable in ICON (UNCOVERED in RULES.md): a list without cloud ice, without cloud water
    (then the droplet inputs are not read) or with a repeated type (ICON keeps the last index, :483-493), LW or SW off."""
    plain = _clouds(**OWN)
    for i, one, kw in ((0, iei.ECRAD_IQC, OWN), (1, iei.ECRAD_IQI, {})):
        alone = _clouds(**kw, use_general_cloud_optics=True, hyd_list=(one,))
        for k in ("mixing_ratio", "effective_radius"):
            assert len(alone[k]) == 1
            np.testing.assert_array_equal(alone[k][0], plain[k][i])
    twice = _clouds(**OWN, use_general_cloud_optics=True, hyd_list=(iei.ECRAD_IQC, iei.ECRAD_IQI, iei.ECRAD_IQC))
    assert twice["mixing_ratio"][0] is None and twice["effective_radius"][0] is None
    np.testing.assert_array_equal(twice["effective_radius"][2], plain["effective_radius"][0])
    zaeq = [jnp.full((1, 2), 0.1)] * 5
    tables = [jnp.full((3, 5), v) for v in (0.2, 0.5, 0.7)]
    both = iei.nwp_ecrad_prep_aerosol_tegen(zaeq, *tables, n_bands_lw=1, n_bands_sw=2)
    for off, gone in (("do_lw", "_lw"), ("do_sw", "_sw")):
        out = iei.nwp_ecrad_prep_aerosol_tegen(zaeq, *tables, n_bands_lw=1, n_bands_sw=2, **{off: False})
        for k, v in both.items():
            if k.endswith(gone):
                assert out[k] is None
            else:
                np.testing.assert_array_equal(out[k], v)
