"""The port against the compiled ICON library on columns that are NOT in the bank.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python probe_fresh_columns.py LIBORACLE.so LIBTRACE.so

The bank's two random recipes (``fixtures.py``) with other seeds, and the free_random columns with a NaN pressure on the
lowest level, which reaches the ELSE of ``IF (k_ml < nlev)`` in cal_cape_cin (:2812; no fixture does).  The libraries are
those the oracle job builds (``scripts/cluster/icon_physics/build_run_cape_parcel_oracle.sbatch``).  Exit 4 on a difference.
"""
import pathlib
import sys

import compare_port as port
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import fixtures  # noqa: E402
import run_oracle  # noqa: E402

SEEDS = (101, 202, 303)


def make(recipe, icon, seed):
    """``fixtures.make`` with every generator seeded by ``seed`` instead of the recipe's own number."""
    original = np.random.default_rng
    np.random.default_rng = lambda _: original(seed)
    try:
        return fixtures.make(recipe, icon)
    finally:
        np.random.default_rng = original


def columns(icon):
    """``name, inputs`` of the fresh cases."""
    for seed in SEEDS:
        for recipe in ("free_random", "soundings"):
            yield f"{recipe} seed {seed}", make(recipe, icon, seed)
    fx = make("free_random", icon, SEEDS[0])
    fx["prs"][:, -1] = np.nan
    yield "free_random, NaN pressure on the lowest level", fx


def main(lib, trace):
    port.use_libm()
    n = n_bad = 0
    for name, fx in columns(run_oracle.Icon(lib)):
        out, tr = run_oracle.run_case(run_oracle.Icon(trace, fx["itype"]).lib, fx, trace=True)
        plain, _ = run_oracle.run_case(run_oracle.Icon(lib, fx["itype"]).lib, fx)
        assert all(run_oracle.same(out[k], plain[k]) for k in plain)
        ref = {**out, **{f"tr_{k}": v for k, v in tr.items()}}
        got = port.port_arrays(fx, jit=True)
        assert got.keys() == ref.keys()
        wrong = {k: same for k in sorted(ref) if not (same := port.bitwise(got[k], ref[k])).all()}
        n, n_bad = n + len(ref), n_bad + len(wrong)
        for k, same in wrong.items():
            print(f"  {k}: {port.describe(k, got[k], ref[k], same, fx['label'])}")
        print(f"{name}: {len(ref) - len(wrong)} of {len(ref)} arrays BITWISE ({len(fx['label'])} columns; ICON has an LCL in "
              f"{np.sum(ref['lcl_ml'] > -900)} and mixed-layer CAPE in {np.sum(ref['cape_ml'] > 0)})", flush=True)
    print(f"RESULT fresh columns: {n} arrays, {n - n_bad} BITWISE, {n_bad} differ")
    raise SystemExit(port.MISMATCH_EXIT if n_bad else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
