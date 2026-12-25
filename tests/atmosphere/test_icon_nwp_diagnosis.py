"""ICON NWP column diagnostics (atmosphere/physics/icon_nwp_diagnosis.py) vs the compiled ICON oracle, hard form.

The bitwise runs are subprocesses with fixed XLA flags, x64 and glibc ``exp`` / ``log`` / ``cos`` hooks on the calls banked in
.physics-validator/icon_oracle/nwp_diagnosis_column (RULES.md).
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

from legoesm.atmosphere.physics import icon_nwp_diagnosis as nd  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_diagnosis_column"
FIX = PV / "banked" / "fixtures"
N_CALLS, N_ARRAYS = 52, 613


def _load(relpath):
    """A script of this scheme under a name no other scheme uses."""
    spec = importlib.util.spec_from_file_location(f"nwp_diagnosis_column_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load("port/compare_port.py")

# largest difference repository - ICON on the banked inputs (compare_port.py --replaced)
REPLACED = {f"maximum_random_overlap {call} {cover} [1]": 1.0e-7 for call in ("overlap1_base", "overlap1_edges") for cover in cp.COVERS} | {
    "cum_cloud_cover_exp_ran moist_nocalib clct [1]": 6.408409e-2, "column_mass_integral moist_base vapour, relative": 0.0}


def _compare(*flags):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *flags], capture_output=True, text=True, env=env,
                       timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return r.stdout


@pytest.mark.parametrize("jit", [False, True])
def test_hard_limit_is_icon_bitwise(jit):
    out = _compare(*(["--jit"] if jit else []))
    assert f"RESULT port-vs-oracle hard, jit={jit}: {N_ARRAYS} arrays of {N_CALLS} calls, {N_ARRAYS} BITWISE, 0 differ" in out, out[-4000:]


def test_mutants_are_caught():
    """The comparison can fail: each single change of the port's source is noticed by exactly the calls listed for it."""
    n = len(cp.MUTANTS)
    out = _compare("--mutants")
    assert f"RESULT mutants {n} of {n} caught in exactly the expected calls" in out, out[-4000:]


def test_repository_overlap_functions_against_icon():
    """The dead maximum-random arm of ICON is not ported: the repository function is within 2e-6 of it (vote R5).  The other two
    numbers record why ICON's overlap loop and column sum are ported."""
    got = dict(line.removeprefix("replaced: ").rsplit(": ", 1) for line in _compare("--replaced").splitlines() if line.startswith("replaced: "))
    got = {k: float(v) for k, v in got.items()}
    assert got.keys() == REPLACED.keys()
    np.testing.assert_allclose([got[k] for k in REPLACED], list(REPLACED.values()), rtol=1e-6, atol=1e-12)
    assert max(v for k, v in got.items() if k.startswith("maximum_random_overlap")) <= 2.0e-6


def _gusts(gust, x, y, **kw):
    return nd.filtered_gusts(nd.IconNwpDiagnosisConfig(gust=gust), nd.IconGustState(x, x, x, 40.0 * x), 2.0 * x, 3.0 * x, 4.0 * x, y, y, x, x, x,
                             dt=60.0, **kw)


@pytest.mark.parametrize("name, good, bad, call", [
    ("itype_hzerocl", 3, 0, lambda v, x, y, z: nd.freezing_level(nd.IconNwpDiagnosisConfig(itype_hzerocl=v), y, y, z)),
    ("itype_hzerocl", 2, 4, lambda v, x, y, z: nd.freezing_level(nd.IconNwpDiagnosisConfig(itype_hzerocl=v), y, y, z)),
    ("itype_satpres", 2, 3, lambda v, x, y, z: nd.dry_convection_top(nd.IconNwpDiagnosisConfig(itype_satpres=v), y, y, y, y, y, z, x,
                                                                     ih_clch=1, ih_clcm=2)),
    ("kstart_moist", 4, 5, lambda v, x, y, z: nd.freezing_level(nd.IconNwpDiagnosisConfig(), y, y, z, kstart_moist=v)),
    ("kstart_moist", 1, 0, lambda v, x, y, z: nd.boundary_layer_height(nd.IconNwpDiagnosisConfig(), y, y, y, y, x, kstart_moist=v)),
    ("kstart_moist", 5, 0, lambda v, x, y, z: nd.cloud_cover(nd.IconNwpDiagnosisConfig(), y, y, x, x[:1], x, x, x, x, kstart_moist=v)),
    ("first_level", 5, 0, lambda v, x, y, z: nd.column_integral(y, y, v)),
    ("ih_clcm", 2, 0, lambda v, x, y, z: nd.dry_convection_top(nd.IconNwpDiagnosisConfig(), y, y, y, y, y, z, x, ih_clch=1, ih_clcm=v)),
    ("itune_gust_diag", 4, 1, lambda v, x, y, z: _gusts(nd.IconNwpUtilPhysConfig(itune_gust_diag=v), x, y, p_sim_time=60.0)),
])
def test_unknown_settings_raise(name, good, bad, call):
    """The same call works with a known setting, so the error is about the setting."""
    a = jnp.ones(2), jnp.ones((2, 5)), jnp.ones((2, 6))
    call(good, *a)
    with pytest.raises(ValueError, match=name):
        call(bad, *a)


def test_starting_step_keeps_the_gust():
    """ICON's starting step sets the averages and does not touch the gust (:985-1004); the bank cannot show it, its gust is undefined there."""
    x = jnp.ones(2)
    out = _gusts(nd.IconNwpUtilPhysConfig(itune_gust_diag=4), x, jnp.ones((2, 5)), p_sim_time=0.0, start=True)
    assert [v.tolist() for v in out] == [[2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [40.0, 40.0]]


def test_level_indices_of_columns_without_convection_do_not_matter():
    """ICON reads ``mbas_con`` and ``mtop_con`` only where the convection scheme ran.  Columns 1-3 would be a deep cloud and NaN."""
    z = 1000.0 * jnp.arange(5.0, -1.0, -1.0)[None, :] * jnp.ones((4, 1))
    out = nd.convective_heights(z, 10.0 * z, jnp.array([1, 0, 0, 0]), jnp.array([5, 0, -7, 99]), jnp.array([2, 2, -7, 99]))
    assert [v.tolist() for v in out] == [[1000.0] + [-500.0] * 3, [4000.0] + [-500.0] * 3, [10000.0] + [-500.0] * 3, [40000.0] + [-500.0] * 3]


def test_statistics_need_their_fields():
    """A field that a switch needs and the caller forgot is an error, not a silent gap in the output."""
    m, arrays, ref = cp.load(FIX)["stat_avg"]
    out = cp.port_outputs(m, arrays)
    assert out.keys() == ref.keys()
    with pytest.raises(KeyError, match="lhfl_s"):
        cp.port_outputs(m, {k: v for k, v in arrays.items() if k != "lhfl_s"})


def test_the_statistics_read_the_gust_of_the_same_step():
    """The chained call checks ICON's order: with the gust of the previous step the extreme gust would differ from ICON's."""
    _, arrays, ref = cp.load(FIX)["chain_1_statistics"]
    previous = np.maximum(arrays["gust10"], arrays["dyn_gust"] + arrays["con_gust"])
    assert (previous != ref["gust10"]).any()
    np.testing.assert_array_equal(np.maximum(arrays["gust10"], ref["dyn_gust"] + arrays["con_gust"]), ref["gust10"])


@pytest.mark.parametrize("call", ["moist_nest", "output_edges_hzerocl3", "gusts_3_t480", "gstke_3_t180", "stat_avg_all", "stat_acc_all"])
def test_single_precision_stays_single(call):
    """float32 fields under x64 give float32 results (no constant or index promotes them)."""
    m, arrays, _ = cp.load(FIX)[call]
    single = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in arrays.items()}
    out = cp.port_outputs({**m, **{k: np.float32(m[k]) for k in ("dt", "p_sim_time")}}, single, wrap=lambda f: lambda a: jax.eval_shape(f, a))
    assert {k: v.dtype for k, v in out.items()} == dict.fromkeys(out, jnp.float32)
