"""ICON NWP cloud cover port (cldcov_koe, cover_cosmo, cloud_cover_simple) vs the
compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/cloud_cover/banked/fixtures`` (inputs before /
outputs after the oracle call; gcov coverage and the UNCOVERED arms in RULES.md).  The
bitwise run is a subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`` and glibc exp / log / pow hooks (the ICON graupel
ports' configuration).
"""
import json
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
from legoesm.atmosphere.physics.clouds import icon_cloud_cover as icc  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "cloud_cover"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())


def test_icon_cloud_cover_oracle_bitwise():
    """Every banked fixture, every OUT/INOUT array, bitwise at the hard limit."""
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       capture_output=True, text=True, env=env, timeout=1800)
    line = f"RESULT port-vs-oracle (hard, libm=True, mutant=''): {len(META)} fixtures, ALL BITWISE"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_fixtures_cover_every_routine_and_switch():
    assert {m["kind"] for m in META.values()} == {"koe", "cosmo", "simple"}
    koe = [m for m in META.values() if m["kind"] == "koe"]
    base = META["koe_base"]["opts"]
    seen = set()
    for m in koe:
        seen |= set(m["config"]) | {k for k, v in m["opts"].items() if v != base[k]}
    for k in ("lsgs_cond", "l_addsnow", "icpl_turb_clc", "itype_icecloud_diag", "loutput_strato",
              "loutput_qnx", "tune_sc_eis", "tune_cu_alfa", "itype_satpres", "reinit", "linit", "kidia",
              "tune_tau_shallow"):
        assert k in seen, k
    assert {m["opts"]["inwp_cldcover"] for m in META.values() if m["kind"] == "simple"} == {0, 5}
    default = icc.IconCloudCoverConfig()
    for name, m in META.items():          # every variant really changes what it names
        for k, v in m.get("config", {}).items():
            assert v != getattr(default, k), (name, k)
    taus = META["koe_tau"]["config"]
    assert len({taus["tune_tau_shallow"], taus["tune_tau_mid"], taus["tune_tau_deep"]}) == 3
    # each convection type (ktype 1, 2, 3) has detraining cells whose oracle cover changes
    zt, zb = np.load(FIX / "koe_tau.npz"), np.load(FIX / "koe_base.npz")
    for kt in (1, 2, 3):
        cols = zt["in_ktype"] == kt
        active = cols[:, None] & (zt["in_pmfude_rate"] > 0.0)
        assert active.any(), kt
        assert np.any(zt["out_cc_tot"][active] != zb["out_cc_tot"][active]), kt


def test_constants_are_icons():
    """ICON's rv / cpd / tmelt are the repo's; rd / alv / grav are ICON's own."""
    c = icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig())
    assert (c["rv"], c["tmelt"]) == (constants.R_v, constants.T_freeze)
    assert c["grav"] == 9.80665 and c["lvocv"] == 2.5008e6 / (constants.c_pd - 287.04)
    assert c["rdv"] == 287.04 / constants.R_v
    assert (c["c3les"], c["c4les"]) == (17.269, 35.86)
    assert icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig(itype_satpres=2))["c4ies"] == -0.7


def test_config_update_is_cldcov_koe_init():
    """first_init: the new config whole; re-init: only the three EPS-perturbed fields."""
    a = icc.IconCloudCoverConfig()
    b = a._replace(tune_box_liq=0.07, tune_box_liq_asy=2.0, tune_thicklayfac=0.004, tune_sgsclifac=-1.0,
                   tune_box_ice=0.2)
    assert icc.icon_koe_config_update(a, b, True) == b
    r = icc.icon_koe_config_update(a, b, False)
    assert (r.tune_box_liq, r.tune_box_liq_asy, r.tune_thicklayfac) == (0.07, 2.0, 0.004)
    assert r._replace(**{k: getattr(a, k) for k in icc.KOE_REINIT_FIELDS}) == a


@pytest.mark.parametrize("bad", [dict(icpl_turb_clc=3), dict(itype_icecloud_diag=0), dict(itype_satpres=3),
                                 dict(tune_cu_alfa=0.5, tune_cu_cdnc=50e6)])
def test_unknown_switch_raises(bad):
    with pytest.raises(ValueError):
        icc.icon_cloud_cover_constants(icc.IconCloudCoverConfig(**bad))


def test_simple_unknown_case_raises():
    z = jnp.zeros((2, 3))
    cfg = icc.IconCloudCoverConfig()
    with pytest.raises(ValueError, match="inwp_cldcover"):
        icc.icon_cloud_cover_simple(1, z, z, z, z, z, icc.icon_cloud_cover_constants(cfg), cfg)


def test_cover_cosmo_zeroes_clc_con_outside_the_range():
    """ICON zeroes the whole clc_con first (vote W6): outside the subdomain it is 0,
    every other INOUT array keeps the caller's sentinel there."""
    z = np.load(FIX / "cosmo_subdomain.npz")
    m = META["cosmo_subdomain"]["opts"]
    assert np.all(z["in_clc_con"] != 0.0)
    out = z["out_clc_con"]
    sel = np.zeros(out.shape, bool)
    sel[m["istartrad"] - 1:m["iendparrad"], m["kstart"] - 1:] = True
    assert np.all(out[~sel] == 0.0)
    for k in ("clc_sgs", "zwv", "zclc", "zclwc", "zciwc"):
        np.testing.assert_array_equal(z[f"out_{k}"][~sel], z[f"in_{k}"][~sel])
