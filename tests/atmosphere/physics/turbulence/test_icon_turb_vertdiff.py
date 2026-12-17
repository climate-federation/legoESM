"""ICON vertdiff port (icon_turb_vertdiff) vs the compiled ICON oracle (gfortran 10.2 -O0)
on the five banked vertdiff calls in ``.physics-validator/icon_oracle/turbdiff/banked``
(subprocess ``compare_port.py --libm --routine vertdiff``, as test_icon_turb_diffusion),
plus its differentiability: the ported path has no switch on traced state (module
docstring), so there is no RULE 5 width and the gradient is checked at the default
config (order 2, the turbdiff smooth test's tolerances)."""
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
from jax.test_util import check_grads  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"
_spec = importlib.util.spec_from_file_location("turb_smooth_gaps", PV / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

# raw banked inputs: the ICON-undefined sentinels (rhon top level, zvari(:,1,0)) stay in,
# and the gradient test checks they never reach a value or a derivative (vote BB3)
CALL_LIST = [(c, a) for c, _, a in sg.vertdiff_calls(PV / "banked")]
CALLS = {c["file"]: (c, a) for c, a in CALL_LIST}
SENTINEL = {"rhon": (slice(None), 0), "zvari": (slice(None), 0, 0)}
STATE = ("u", "v", "t", "qv", "qc", "tkvm", "tkvh", "tvm", "tvh", "t_g", "qv_s", "ps",
         "shfl_s", "qvfl_s", "rhoh", "epr")
CHECK = {"order": 2, "eps": 1e-7, "atol": 1e-6, "rtol": 1e-3}   # as the turbdiff tests


def _compare(*extra):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(PV / "banked"),
                        "--libm", "--routine", "vertdiff", *extra],
                       env=env, capture_output=True, text=True, timeout=1200)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_bank_holds_the_five_calls_with_sentinels_only_where_icon_leaves_them():
    assert [c["file"] for c, _ in CALL_LIST] == [f"{i:02d}_vertdiff.npz"
                                                 for i in (3, 6, 9, 12, 15)]   # BB1, CC1
    for _, a in CALLS.values():
        for k, v in a.items():
            bad = ~jnp.isfinite(v)
            if k in SENTINEL:
                assert bool(bad[SENTINEL[k]].all()), k
                bad = bad.at[SENTINEL[k]].set(False)
            assert not bool(bad.any()), k


def test_vertdiff_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT vertdiff: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


def test_wrong_vertdiff_is_caught():
    r, result = _compare("--mutant", "impl_s")
    assert len(result) == 1 and result[0].startswith("RESULT vertdiff: DIFFER"), \
        r.stdout + r.stderr
    assert r.returncode == 10


@pytest.mark.parametrize("kstart_cloud", [0, 41])
def test_kstart_cloud_outside_the_column_raises(kstart_cloud):
    c, a = CALLS["06_vertdiff.npz"]
    with pytest.raises(ValueError, match="kstart_cloud"):
        sg.vert_fn(it.IconTurbConfig(), dict(c, kstart_cloud=kstart_cloud))(a)


def masked(out):
    """Outputs with the sentinel slots (passed through from the inputs) set to 0."""
    return {k: v.at[SENTINEL[k]].set(0.0) if k in SENTINEL else v for k, v in out.items()}


def _relative_fn(name):
    """Every output (flattened, normalised per array by its max) as a function of
    relative perturbations ``x (1 + u)`` of the state inputs."""
    c, a = CALLS[name]
    run = sg.vert_fn(it.IconTurbConfig(), c)
    ref = masked(run(a)._asdict())
    norm = {k: 1.0 / max(float(np.abs(v).max()), 1e-300) for k, v in ref.items()}

    def f(*us):
        out = masked(run(dict(a, **{k: a[k] * (1.0 + u) for k, u in zip(STATE, us)}))._asdict())
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in sorted(norm)])
    return f, tuple(jnp.zeros_like(a[k]) for k in STATE)


def test_gradients_at_the_default():
    f, us = _relative_fn("06_vertdiff.npz")
    assert np.isfinite(np.asarray(f(*us))).all()
    check_grads(f, us, **CHECK)
    g = jax.jit(jax.grad(lambda *v: f(*v).sum(), argnums=tuple(range(len(us)))))(*us)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert all(float(jnp.abs(x).max()) > 0.0 for x in g), \
        [k for k, x in zip(STATE, g) if float(jnp.abs(x).max()) == 0.0]


def test_eager_vs_jit_parity():
    c, a = CALLS["06_vertdiff.npz"]
    run = sg.vert_fn(it.IconTurbConfig(), c)
    jit_out = masked(jax.jit(run)(a)._asdict())
    with jax.disable_jit():
        eager = masked(run(a)._asdict())
    for k, v in jit_out.items():
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(v), rtol=1e-9,
                                   atol=1e-12 * float(jnp.abs(v).max()), err_msg=k)


def test_flux_condition_prep_needs_two_levels_below_the_top():
    z = jnp.ones((1, 5))   # ke = 4: k_tp = 2 is the last legal flux-condition top (BB4)
    it.prep_impl_vert_diff(z, z, z[0], k_tp=2, lsflucond=True)
    with pytest.raises(ValueError, match="k_tp <= ke - 2"):
        it.prep_impl_vert_diff(z, z, z[0], k_tp=3, lsflucond=True)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_traced_transition_index_uses_oracle_weight_precision(dtype):
    from legoesm.atmosphere.physics.turbulence.icon_turb_utilities import (
        IconTurbConfig, implicit_weights,
    )

    cfg = IconTurbConfig(impl_t=jnp.asarray(0.07, dtype), impl_s=jnp.asarray(0.95, dtype))
    levels = 8
    transition = 2
    traced = jax.jit(lambda k: implicit_weights(cfg, levels, k))(transition)
    expected = implicit_weights(cfg, levels, transition)
    assert traced.dtype == expected.dtype
    np.testing.assert_allclose(traced, expected, rtol=np.finfo(expected.dtype).eps, atol=0.)
