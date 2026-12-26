"""The port at its hard limit against compiled ICON on inputs that are not in the bank: the cases of fixtures.py with other
random numbers.

    LD_LIBRARY_PATH=/burg/opt/gcc-10.2.0/lib64 JAX_ENABLE_X64=1 \
        XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python fresh_columns.py LIBORACLE_SO [DRAWS]

LIBORACLE_SO: the ``oracle`` build of build_run_nlte_oracle.sbatch.  Bitwise as in compare_port.py.  Control: one value
of ICON's result moved by one unit in the last place (an index by 1) must be seen in every array.  Exit status 0 only if
every array is bitwise equal and every moved one is seen.
"""
import importlib.util
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(library, draws=5):
    cp, oracle = script("nlte_compare_port", HERE / "compare_port.py"), script("nlte_run_oracle", HERE.parent / "run_oracle.py")
    draws = int(draws)
    if draws < 1:
        raise SystemExit("DRAWS must be at least 1")
    print(f"provenance: {library} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r}")
    lib, port = oracle.load(library), cp.load_port()
    constants = oracle.constants(lib)
    good = total = rows = seen = 0
    for draw in range(1, draws + 1):
        oracle.fixtures.seed = lambda name, draw=draw: np.random.default_rng([*map(ord, name), draw])      # the bank: without draw
        for name in cp.CASES[1:]:
            z = oracle.complete(lib, name, oracle.fixtures.make(name, constants))
            icon, got = oracle.run_case(lib, name, z), cp.run(port, name, z)
            rows += len(next(iter(icon.values())))
            for k, ref in icon.items():
                d = cp.different(got[k], ref)
                same = d is not None and not d.any()
                good, total = good + same, total + 1
                if not same:
                    print(f"  DIFF draw {draw} {name}/{k}: {'shape or type' if d is None else int(d.sum())} of {ref.size}")
                moved = ref.copy()
                at = np.flatnonzero(np.isfinite(ref))[-1]
                moved.flat[at] = np.nextafter(ref.flat[at], np.inf) if ref.dtype.kind == "f" else ref.flat[at] + 1
                seen += int(cp.different(got[k], moved).sum() == 1)
    print(f"RESULT fresh inputs: {draws} draws of {len(cp.CASES) - 1} cases, {rows} rows, {good}/{total} arrays bitwise; "
          f"control: {seen}/{total} moved arrays seen")
    return 0 if good == seen == total else 4


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
