"""ICON TKESV turbulence closure (turbulence/icon_tkesv.py) against the compiled ICON routines.

Hard form: every constant, every direct call of the small routines and every call of init_turb_tkesv /
turb_tkesv banked in .physics-validator/icon_oracle/nwp_tkesv/banked must be reproduced byte for byte.  The
comparison needs glibc's exp / log / pow and fixed XLA flags, so it runs in a subprocess (port/compare_port.py).
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.turbulence import icon_tkesv as tk
from legoesm.timestepping.tridiagonal import thomas_solve

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_tkesv"
CALLS = json.loads((PV / "banked" / "meta.json").read_text())
N_ARRAYS = 439          # constants, arrays of the small routines, outputs of the 22 calls


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                       env=env, capture_output=True, text=True, timeout=900)
    return r, [x for x in r.stdout.splitlines() if x.startswith("RESULT")]


@pytest.fixture(scope="module")
def full():
    return _compare()


@pytest.mark.parametrize("group", ["consts", "kernel", *(f"case {k}" for k in CALLS)])
def test_hard_form_is_bitwise(full, group):
    r, lines = full
    assert f"RESULT {group}: BITWISE" in lines, r.stdout[-3000:] + r.stderr[-3000:]


def test_hard_form_covers_the_whole_bank(full):
    r, lines = full
    assert lines[-1].endswith(f": {N_ARRAYS}/{N_ARRAYS} arrays, ALL BITWISE"), lines[-1:]
    assert r.returncode == 0


# (planted change, group of the bank it is compared on): one site of every ported routine
MUTANTS = [("t1_exponent", "consts"), ("dqsat_two_divisions", "kernel"), ("cloud_tail", "kernel"),
           ("stabfun_order", "kernel"), ("matrix_order", "kernel"), ("neumann_order", "kernel"),
           ("t8_last_row", "kernel"), ("qstab_term", "kernel"), ("minimum_order", "sweep_smooth"),
           ("minimum_order_ramp", "sweep_tkred"), ("step_filter", "step_02"), ("init_filter", "init")]


@pytest.mark.parametrize("mutant, group", MUTANTS)
def test_one_changed_operation_is_caught(mutant, group):
    r, lines = _compare("--mutant", mutant, "--only", group)
    assert r.returncode == 4, r.stdout[-3000:] + r.stderr[-3000:]
    assert "NOT BITWISE" in lines[-1] and f"mutant={mutant}, SUBSET {group}" in lines[-1]


def _compare_module():
    spec = importlib.util.spec_from_file_location("tkesv_compare_port", PV / "port" / "compare_port.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_comparison_sees_single_bits():
    """signed zeros and subnormal numbers count; a wrong shape, dtype or unset element stops the run"""
    cp = _compare_module()
    x = np.array([[1.0, 0.0, 2.0]])
    for changed in ([[1.0, -0.0, 2.0]], [[1.0, 5.0e-324, 2.0]], [[1.0, 0.0, np.nextafter(2.0, 3.0)]]):
        t = cp.Tally()
        t.check("x", "same", x, x.copy())
        assert not t.bad
        t.check("x", "changed", x, np.array(changed))
        assert list(t.bad) == ["x/changed"]
    unset = x.copy()
    unset.view(np.uint64)[0, 1] = cp.SENTINEL_BITS
    for oracle, port in ((x, x[:, :2]), (x, x.astype(np.float32)), (unset, x)):
        with pytest.raises(SystemExit):
            cp.Tally().check("x", "bad", oracle, port)


def test_icon_tkesv_operation_order_solves_the_system():
    rng = np.random.default_rng(0)
    n = 12
    a, c = -rng.uniform(0.1, 1.0, (40, n)), -rng.uniform(0.1, 1.0, (40, n))
    a[:, 0], c[:, -1] = 0.0, 0.0
    b, d = 1.0 - a - c, rng.normal(size=(40, n))
    x, x_tdma = (np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, d)), operation_order=o))
                 for o in ("icon_tkesv", "icon_tdma"))
    for i in range(40):
        m = np.diag(b[i]) + np.diag(a[i, 1:], -1) + np.diag(c[i, :-1], 1)
        np.testing.assert_allclose(m @ x[i], d[i], rtol=1e-12, atol=1e-12)
    assert (x[:, -1] != x_tdma[:, -1]).any()                     # the last row divides, "icon_tdma" multiplies
    np.testing.assert_allclose(x, x_tdma, rtol=1e-12)


def _bank_step():
    z = np.load(PV / "banked" / "step_01.npz")
    return dict({k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_")}, dt=60.0, ltmpcor=True)


def test_unknown_options_raise():
    with pytest.raises(ValueError, match="itype_satpres"):
        tk.closure(tk.IconTkesvConfig(itype_satpres=3))
    a = _bank_step()
    ke = a["t"].shape[1]
    with pytest.raises(ValueError, match="kstart_moist"):        # ICON would read an unset element (:4859)
        tk.turb_tkesv(tk.IconTkesvConfig(), kstart_moist=ke, **a)
    with pytest.raises(TypeError, match="hdiv"):                 # ICON stops without its "optional" inputs (:831)
        tk.turb_tkesv(tk.IconTkesvConfig(), kstart_moist=6, **{k: v for k, v in a.items() if k != "hdiv"})
    x = jnp.ones((2, 6))
    args = (1, 60.0, jnp.arange(6.0)[::-1] * x, x, x[:, 2:], 0.0, 0.0, x[:, 1:], x, x[:, 0], x[:, 0])
    with pytest.raises(ValueError, match="grid"):
        tk.coef_tridiag(*args, grid=3, low_bc_type="Neumann")
    with pytest.raises(ValueError, match="low_bc_type"):
        tk.coef_tridiag(*args, grid=1, low_bc_type="neumann")
