"""Capture gate fingerprint records and raw-array hashes, without changing inputs.

Run under an explicit fp64 policy on a compute node. Optional --source loads a
saved conservation_probes.py under its original module name for a controlled
before/after comparison. Its companion ICON probe must be beside that source.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import scipy


def capture(cp, names):
    """Return per-probe records plus copies of every fingerprinted array.

    Also hash every state array at each evolving() observation, covering the
    initial state and both sides of every step. Instrumentation is restored on
    return, including errors. No digest or array value is substituted.
    """
    canonical, digest = cp._canonical, cp.config_digest
    defaults, integrate = cp._defaults_fingerprint, cp.integrate
    arrays, records = {}, {}
    current = {}
    name = ""

    def canon(x, _depth=0):
        if isinstance(x, (np.ndarray, jax.Array)):
            arrays[f"{name}/{len(arrays)}"] = np.asarray(x).copy()
        return canonical(x, _depth)

    def dig(x):
        current.setdefault("digests", []).append(repr(canonical(x)))
        return digest(x)

    def defs(fns):
        r = defaults(fns)
        current.setdefault("defaults", []).extend(r)
        return r

    def integration(*args, **kwargs):
        evolving = kwargs["evolving"]
        observations = current.setdefault("states", [])

        def observe(state):
            leaves = {}
            for path, leaf in jax.tree_util.tree_leaves_with_path(state):
                if isinstance(leaf, (jax.Array, np.ndarray)):
                    a = np.asarray(leaf)
                    leaves[jax.tree_util.keystr(path)] = (
                        a.shape, a.dtype.str,
                        hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
            observations.append(leaves)
            return evolving(state)
        return integrate(*args, **{**kwargs, "evolving": observe})

    cp._canonical, cp.config_digest = canon, dig
    cp._defaults_fingerprint, cp.integrate = defs, integration
    try:
        for name in names:
            current = records[name] = {}
            result = cp.run_probe(name)
            current["result"] = result.as_dict()
            print(name, result, flush=True)
    finally:
        cp._canonical, cp.config_digest = canonical, digest
        cp._defaults_fingerprint, cp.integrate = defaults, integrate
    return records, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    import scripts.matrix.conservation_probes as cp
    if args.source:
        spec = importlib.util.spec_from_file_location(cp.__name__, args.source)
        cp = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cp
        spec.loader.exec_module(cp)
    records, arrays = capture(cp, args.only or list(cp.PROBES))
    metadata = {
        "python": sys.version, "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "jax": jax.__version__,
                     "scipy": scipy.__version__},
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "probe_source_sha256": hashlib.sha256(Path(cp.__file__).read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "env": {k: os.environ.get(k) for k in (
            "NPY_DISABLE_CPU_FEATURES", "XLA_FLAGS", "OPENBLAS_CORETYPE",
            "LEGOESM_MESH_CACHE_DISABLE", "JAX_ENABLE_X64")},
        "probes": records,
    }
    args.prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=1))
    np.savez(str(args.prefix) + ".npz", **arrays)


if __name__ == "__main__":
    main()
