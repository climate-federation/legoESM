"""Count the distinct results one small reduction gives over fresh launches.

Issue #2867: XLA's fusion autotuner times two emitters for a reduction fusion
and keeps the faster; their summation orders differ, so identical launches on
one GPU return one of two last-bit results.  Each launch is a fresh
subprocess (a fresh compile, so a fresh autotuning pick) that sums a fixed
fp64 (rows, cols) array along its rows and prints a SHA-256 prefix of the
result; the parent prints how many distinct prefixes it saw.

    python scripts/validate/gpu_launch_repeatability.py --launches 8
    python scripts/validate/gpu_launch_repeatability.py --launches 8 \\
        --xla-flags=--xla_gpu_experimental_enable_fusion_autotuner=true

``--xla-flags`` replaces XLA_FLAGS in the children; without it the children
get the GPU flags legoESM sets at start-up (``NVIDIA_GPU_XLA_FLAGS``).
The persistent compilation cache is off in the children, and a launch that
did not run on a GPU is an error.
Exit 0 = one distinct result over all launches, 1 = more than one.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

_CHILD = """
import hashlib, sys
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_enable_compilation_cache", False)  # every launch compiles
rows, cols = int(sys.argv[1]), int(sys.argv[2])
x = jnp.asarray(np.random.default_rng(0).random((rows, cols)))
y = np.asarray(jax.jit(lambda a: jnp.sum(a, axis=1))(x))
print("RESULT", hashlib.sha256(y.tobytes()).hexdigest()[:16], jax.devices()[0].platform)
"""


def default_flags() -> str:
    from legoesm.runtime.backend import NVIDIA_GPU_XLA_FLAGS
    return " ".join(f"--{k}={v}" for k, v in NVIDIA_GPU_XLA_FLAGS.items())


def run(launches: int, rows: int, cols: int, xla_flags: str) -> list[str]:
    env = dict(os.environ, XLA_FLAGS=xla_flags)
    out = []
    for _ in range(launches):
        p = subprocess.run([sys.executable, "-c", _CHILD, str(rows), str(cols)],
                           env=env, capture_output=True, text=True)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT")]
        if p.returncode != 0 or not line:
            raise SystemExit(f"launch failed (exit {p.returncode}):\n{p.stderr[-2000:]}")
        out.append(line[0])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--launches", type=int, default=8)
    ap.add_argument("--rows", type=int, default=10242)
    ap.add_argument("--cols", type=int, default=16)
    ap.add_argument("--xla-flags", default=None)
    a = ap.parse_args(argv)
    if a.launches < 2:
        raise SystemExit("--launches must be >= 2 to compare anything")
    flags = default_flags() if a.xla_flags is None else a.xla_flags
    results = run(a.launches, a.rows, a.cols, flags)
    if not all(r.endswith(" gpu") for r in results):
        raise SystemExit("not every launch ran on a GPU; the measurement needs one")
    distinct = sorted(set(results))
    print(f"XLA_FLAGS={flags!r}")
    for r in distinct:
        print(f"{results.count(r)}/{len(results)} launches: {r}")
    print(f"{len(distinct)} distinct result(s) over {len(results)} launches")
    return 0 if len(distinct) == 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
