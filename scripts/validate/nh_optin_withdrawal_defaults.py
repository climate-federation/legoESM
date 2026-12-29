"""Verify #2888's default paths against a specified pre-withdrawal revision.

Reuses the original review comparison and existing test fixtures; not a skill
or long-run fidelity test. Run on CPU with JAX_ENABLE_X64=1 through SLURM.
Each state leaf must be finite and identical in shape, dtype and raw bytes.
API-restoration and nonzero-output mutation controls must fail their checks.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as mp
from legoesm.atmosphere.dynamics.gcm import spectral_nh as sn
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid


def load_module(name, path, revision=None):
    """Load a separate module so before/after JAX pytree types stay distinct."""
    source = (subprocess.check_output(["git", "show", f"{revision}:{path}"], text=True)
              if revision else Path(path).read_text())
    module = types.ModuleType(name)
    module.__file__ = str(Path(path).resolve())
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def identical(a, b):
    aa, bb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(aa) == len(bb)
    for x, y in zip(aa, bb):
        x, y = np.asarray(x), np.asarray(y)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        assert x.shape == y.shape and x.dtype == y.dtype
        assert x.tobytes() == y.tobytes()


def must_fail(check):
    try:
        check()
    except AssertionError:
        return
    raise AssertionError("planted violation was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    args = parser.parse_args()
    assert jax.config.jax_enable_x64
    assert jax.default_backend() == "cpu"
    set_policy(PrecisionPolicy.fp64())
    baseline = subprocess.check_output(
        ["git", "rev-parse", args.baseline_ref], text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(dict(head=head, baseline=baseline, backend=jax.default_backend(),
               x64=jax.config.jax_enable_x64, precision="fp64",
               platforms=os.environ.get("JAX_PLATFORMS")), flush=True)
    prefix = "packages/atmosphere/legoesm/atmosphere/dynamics/gcm/"
    oldsn = load_module(sn.__name__ + "_baseline", prefix + "spectral_nh.py", baseline)
    oldmp = load_module(mp.__name__ + "_baseline", prefix + "compressible_euler_mpas.py", baseline)
    sponge_tests = load_module("withdrawal_sponge_tests", "tests/core/test_sponge.py")
    filter_tests = load_module("withdrawal_filter_tests", "tests/unit/test_shared_spectral_filter.py")
    for target, attr, value, check in (
        (sn, "SpectralNHConfig", oldsn.SpectralNHConfig, sponge_tests.test_nh_mpas_have_no_sponge_shape_knob),
        (mp, "MPASCompressibleEulerConfig", oldmp.MPASCompressibleEulerConfig, sponge_tests.test_nh_mpas_have_no_sponge_shape_knob),
        (sn, "SpectralNHConfig", oldsn.SpectralNHConfig, filter_tests.test_spectral_nh_has_no_filter_knob),
        (sn.SpectralCompressibleEulerModel, "_apply_spectral_filter",
         oldsn.SpectralCompressibleEulerModel._apply_spectral_filter, filter_tests.test_spectral_nh_has_no_filter_knob),
    ):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(target, attr, value, raising=False)
            must_fail(check)
        print("API-restoration control rejected:", attr, flush=True)
    helper = load_module("withdrawal_baseline_fixture", "tests/unit/test_shared_spectral_filter.py", baseline)
    grid = create_gaussian_grid(10)
    fixture, state = helper._nh(grid)
    new = sn.SpectralCompressibleEulerModel(grid, fixture.height_coord, fixture.terrain_metric, sn.SpectralNHConfig())
    old = oldsn.SpectralCompressibleEulerModel(grid, fixture.height_coord, fixture.terrain_metric, oldsn.SpectralNHConfig())
    assert float(jnp.max(jnp.abs(state.w_hat.data))) > 0
    identical(sn.spectral_nh_slow_tendencies(state, grid, new.height_coord, new.terrain_metric, new.config),
              oldsn.spectral_nh_slow_tendencies(oldsn.SpectralNHState(*state), grid, old.height_coord, old.terrain_metric, old.config))
    print("Byte-identical, finite: NH default tendencies, active sponge", flush=True)
    for path in ("jit", "cpu_placement", "on_cpu"):
        identical(helper._step(new, state, path), helper._step(old, oldsn.SpectralNHState(*state), path))
        print("Byte-identical, finite: NH default step", path, flush=True)
    fixture = load_module("withdrawal_mpas_fixture", "tests/unit/test_mpas_ce_shared_dissipation.py")
    mesh, hc, tm, state = fixture.setup.__wrapped__()
    state = state._replace(w=state.w.replace(data=jnp.pad(
        jnp.full((mesh.nCells, hc.n_levels - 1), 0.01), ((0, 0), (1, 1)))))
    new = mp.MPASCompressibleEulerModel(mesh, hc, tm, mp.MPASCompressibleEulerConfig())
    old = oldmp.MPASCompressibleEulerModel(mesh, hc, tm, oldmp.MPASCompressibleEulerConfig())
    identical(mp.mpas_compressible_euler_slow_tendencies(state, mesh, hc, tm, new.config,
                                                         theta_coefs=new._theta_coefs),
              oldmp.mpas_compressible_euler_slow_tendencies(state, mesh, hc, tm, old.config))
    print("Byte-identical, finite: MPAS default tendencies, active sponge", flush=True)
    result = new.step(state, 2.0)
    identical(result, old.step(state, 2.0))
    print("Byte-identical, finite: MPAS default step", flush=True)
    assert float(jnp.max(jnp.abs(result.u.data))) > 0
    must_fail(lambda: identical(result, result._replace(u=result.u.replace(data=2 * result.u.data))))
    print("Nonzero output mutation rejected; verification complete", flush=True)


if __name__ == "__main__":
    main()
