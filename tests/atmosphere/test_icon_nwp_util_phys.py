"""ICON NWP physics utilities (atmosphere/physics/icon_nwp_util_phys.py) vs the compiled ICON oracle.

The bitwise runs are subprocesses with fixed XLA flags, x64 and glibc ``exp`` / ``log`` hooks on the
fixtures banked in .physics-validator/icon_oracle/nwp_util_phys (RULES.md).
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics import icon_nwp_util_phys as nup  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_util_phys"
FIX = PV / "banked"
N_ARRAYS, N_COMPARED = 205, 32             # arrays, files with a ported routine


def _load(relpath):
    spec = importlib.util.spec_from_file_location(f"nwp_util_phys_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load("port/compare_port.py")


def _compare(*flags):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *flags],
                       capture_output=True, text=True, env=env, timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


@pytest.mark.parametrize("jit", [False, True])
def test_hard_limit_is_icon_bitwise(jit):
    out = _compare(*(["--jit"] if jit else []))
    line = f"jit={jit}: {N_ARRAYS} arrays of {N_COMPARED} files, {N_ARRAYS} BITWISE, 0 differ"
    assert f"RESULT port-vs-oracle hard, {line}" in out, out[-4000:]


def test_mutants_are_caught():
    """The comparison can fail: seven single changes of the port, each noticed by exactly the files that see it."""
    out = _compare("--mutants")
    assert "RESULT mutants 7 of 7 caught in exactly the expected files" in out, out[-4000:]


def test_replaced_routines_differ_only_by_the_gas_constant():
    """``virtual_temp`` and ``vap_pres`` are not ported (votes V8.2, V8.3): the repo helpers differ from ICON by
    R_d 287.05 against 287.04 only, i.e. at most 2.9e-4 K and 3.5e-5 relative on the banked fixtures."""
    d = {}
    for name in ("virtual_temp", "humidity"):
        d.update(cp.replaced(name, *cp.load(FIX / f"{name}.npz")))
    tv = [v[0] for k, v in d.items() if k.startswith("virtual_temp")]
    np.testing.assert_allclose(tv, [2.898616e-04] * 5, rtol=1e-5)
    np.testing.assert_allclose(d["vap_pres [Pa]"][1], 3.483713e-05, rtol=1e-5)


@pytest.mark.parametrize("call", [
    lambda: nup.nwp_dyn_gust(nup.IconNwpUtilPhysConfig(itune_gust_diag=0), *[jnp.ones(2)] * 9),
    lambda: nup.nwp_dyn_gust(nup.IconNwpUtilPhysConfig(itune_gust_diag=5), *[jnp.ones(2)] * 9),
    lambda: nup.rel_hum(nup.IconNwpUtilPhysConfig(itype_satpres=3), *[jnp.ones(2)] * 3),
    lambda: nup.set_qn(nup.IconNwpUtilPhysConfig(), "qng", jnp.ones(2)),
    lambda: nup.calc_ustar(nup.IconNwpUtilPhysConfig(limiter_rel_width=-0.1), *[jnp.ones(2)] * 3),
    lambda: nup.inversion_height_index(*[jnp.ones((2, 5)), jnp.ones(2)], *[jnp.ones((2, 5))] * 3, jktop=3),
])
def test_unknown_settings_raise(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("change", [
    dict(inwp_gscp=10), dict(inwp_gscp=-2), dict(inwp_gscp=3), dict(l2moment=True), dict(inwp_gscp=8, iqbin=(4,)),
    dict(inwp_gscp=8, iqbin=(4,) * 132),
    dict(inwp_gscp=3, iqni=4, ininact=4), dict(lart=True, lart_conv=True, nconv_tracer=1)])
def test_phytend_setup_raises(change):
    """An unknown scheme number; number tracers, bins, the crystal mass or ART arrays that are needed but missing."""
    ok = nup.IconPhytendSetup(inwp_gscp=1, inwp_convection=1, ldetrain_conv_prec=False, l2moment=False,
                              lcalc_acc_avg=True, iqm_max=4)
    q = jnp.ones((2, 4, 5))
    args = (q, 0.0 * q, q[..., 0], q[..., 0], 600.0, jnp.ones(2), jnp.ones(2), nup.IconConvPrecip(*[jnp.ones(2)] * 6))
    nup.tracer_add_phytend(nup.IconNwpUtilPhysConfig(), ok, *args)
    with pytest.raises(ValueError, match="inwp_gscp|ART"):
        nup.tracer_add_phytend(nup.IconNwpUtilPhysConfig(), ok._replace(**change), *args)


@pytest.mark.parametrize("change", [dict(inwp_gscp=9), dict(inwp_gscp=-1), dict(inwp_gscp=0),
                                    dict(lart=True, lart_conv=True)])
def test_settings_icon_allows_take_the_plain_path(change):
    """ICON's namelist allows inwp_gscp -1..9 (mo_nwp_phy_nml.f90:478); 9 (Kessler), 0 and -1 run the one-moment
    path.  ART on with no convective ART tracer runs its loop zero times."""
    fx, st, _ = cp.load(FIX / "phytend_gscp1.npz")
    _, a = cp.phytend_args(fx, st)
    a = {k: v for k, v in a.items() if not k.startswith("conv_tracer")}
    setup = cp.setup_of(st)
    ref, got = (nup.tracer_add_phytend(cp.HARD, s, **a) for s in (setup, setup._replace(**change)))
    for x, y in zip(jax.tree.leaves(ref), jax.tree.leaves(got), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_levels_above_k_start_keep_their_input():
    fx, st, _ = cp.load(FIX / "phytend_gscp2_kstart5_noacc.npz")
    c, out = cp.run_phytend(cp.HARD, fx, st)
    k0 = int(st["kstart_moist"]) - 1
    assert k0 == 4
    same = np.asarray(out["tracer"]) == fx["tracer"][c]
    assert same[:, :k0].all() and not same[:, k0:].all()
