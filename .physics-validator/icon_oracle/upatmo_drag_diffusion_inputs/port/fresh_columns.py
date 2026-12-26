"""The port's hard form against the compiled ICON library on columns that are NOT in the bank (vote D3 in RULES.md).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python fresh_columns.py LIB OFFSET [OFFSET ...] [--planted]

LIB: liboracle.so of the oracle job (build_run_upatmo_drag_oracle.sbatch; its hash is in banked/manifest.txt), so this cannot run
from the repository alone.  The cases of fixtures.py and the composed step are made again with OFFSET added to every random seed; a
case whose inputs do not change is left out and named.  Edge values (heights, latitudes and winds of ``iondrag_edges``, the ends of
the short-wave ramp, ...) stay as in the bank.  The comparison is that of compare_port.py: bytes, no tolerance.
--planted: control, one operation of the port is changed and the comparison must see it.
Exit status 0 = every array bitwise (with --planted: a difference is seen), 4 = not."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cp, ro = load("upatmo_drag_compare_port", HERE / "compare_port.py"), load("upatmo_drag_run_oracle", HERE.parent / "run_oracle.py")
PLANTED = "vapour: product order"


def fresh_calls(oracle, bank):
    """``(call, results of the port, results of ICON)``; prints the cases it leaves out"""
    same = []
    for name, entry, kw, calls in ro.fx.cases(oracle.info):
        old = next(iter(bank.calls(name)))[1]
        if all(np.array_equal(old[k], v) for k, v in kw.items() if np.ndim(v)):
            same.append(name)
            continue
        for label, over in (calls or {"": {}}).items():
            full = {**kw, **over}
            if entry == "iondrag" and full["solvar_type"] not in cp.ACTIVITY or entry == "exner" and not (full["use_temp"] or full["use_qx"]):
                continue                                                     # no result: compare_port.py
            yield f"{name} {label}", cp.run(entry, full), cp.expected(entry, full, oracle.call(entry, **full))
    print(f"  left out, the same as in the bank: {same}")
    icon = ro.run_chain(oracle)
    yield "chain", cp.run_chain({k[3:]: v for k, v in icon.items() if k.startswith("in_")}), {
        k[4:]: v for k, v in icon.items() if k.startswith("out_") and k != "out_setup_sclrlw"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib", type=Path)
    ap.add_argument("offsets", type=int, nargs="+")
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    if 0 in a.offsets:
        raise SystemExit("offset 0 is the bank")
    vars(cp.up).update({hook: cp.glibc_hook(f, 1) for hook, f in cp.HOOKS.items()})
    if a.planted:
        cp.plant(PLANTED)
    oracle, bank, rng, total, bad = ro.Oracle(a.lib), cp.Bank(HERE.parent / "banked" / "fixtures"), np.random.default_rng, 0, 0
    for offset in a.offsets:
        np.random.default_rng = lambda seed, offset=offset: rng(seed + offset)
        n = values = 0
        for call, got, icon in fresh_calls(oracle, bank):
            if set(got) != set(icon):
                raise SystemExit(f"{call}: results {sorted(got)} against {sorted(icon)}")
            for k, x in icon.items():
                n, values = n + 1, values + x.size
                if d := cp.difference(got[k], x):
                    bad += 1
                    print(f"  seeds + {offset}, {call} {k}: {d}")
        total += n
        print(f"RESULT seeds + {offset}: {n} arrays, {values} values")
    print(f"RESULT fresh columns{f', planted change {PLANTED!r}' if a.planted else ''}: {total - bad} of {total} arrays bitwise")
    return 0 if (bad > 0) == a.planted else cp.MISMATCH_EXIT


if __name__ == "__main__":
    sys.exit(main())
