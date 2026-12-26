"""What compiled ICON gives when subnormal numbers are flushed to zero, as XLA's CPU backend does (rule T8).

    python ftz_control.py LIBORACLE BANK_DIR WORK_DIR [--write]

Runs every sequence fixture through the compiled ICON library twice, each time in a fresh process: in the normal
mode (control: every array must equal the bank) and with the processor's flush-to-zero and
denormals-are-zero bits set.  The values that change are written as WORK_DIR/ftz/<case>.npz: ``<array>_index``
(flat index into the array, complex numbers as pairs) and ``<array>_bits``.  Without --write the result must
equal BANK_DIR/ftz.  x86-64 with glibc only.  No JAX.
"""
import argparse
import ctypes
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("stoch_pattern_run_oracle", pathlib.Path(__file__).parents[1] / "run_oracle.py")
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)

_FTZ_DAZ = (1 << 15) | (1 << 6)


def flush_mode_on():
    libm, env = ctypes.CDLL("libm.so.6"), (ctypes.c_uint32 * 8)()     # fenv_t: 28 bytes x87, then MXCSR
    assert libm.fegetenv(env) == 0
    env[7] |= _FTZ_DAZ
    assert libm.fesetenv(env) == 0


def flushes():
    """(results flushed, operands read as zero), measured."""
    return (bool(np.float32(2.0e-38) * np.float32(0.1) == 0.0), bool(np.float32(1.0e-39) * np.float32(1.0e10) == 0.0))


def bits(a):
    a = np.ascontiguousarray(a)
    a = a.view(a.real.dtype) if a.dtype.kind == "c" else a
    return a.reshape(-1).view(np.dtype(f"u{a.dtype.itemsize}"))


def main():
    if sys.argv[1] == "case":                                  # case LIB OUTDIR NAME MODE
        if sys.argv[5] == "ftz":
            flush_mode_on()
        assert flushes() == ((sys.argv[5] == "ftz"),) * 2, "the processor mode was not set"
        oracle.case_mode(*sys.argv[2:5])
        return 0
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib")
    ap.add_argument("bank", type=pathlib.Path)
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--write", action="store_true", help="only produce the corrections, compare with nothing banked")
    a = ap.parse_args()
    for d in ("ieee", "flushed", "ftz"):
        (a.work / d).mkdir(parents=True, exist_ok=True)
        assert not any((a.work / d).iterdir()), f"{a.work / d} is not empty"
    total = moved = 0
    for name in oracle.fixtures.SEQUENCES:
        for mode, d in (("ieee", "ieee"), ("ftz", "flushed")):
            subprocess.run([sys.executable, __file__, "case", a.lib, str(a.work / d), name, mode], check=True, stdout=subprocess.DEVNULL)
        bank, ieee, ftz = (np.load(d / f"{name}.npz") for d in (a.bank, a.work / "ieee", a.work / "flushed"))
        assert bank.files == ieee.files == ftz.files, name
        corrections = {}
        for key in bank.files:
            assert (bank[key].dtype, bank[key].shape) == (ftz[key].dtype, ftz[key].shape), (name, key)
            if bank[key].dtype.kind == "U":
                assert (bank[key] == ftz[key]).all(), (name, key)
                continue
            b, i, f = bits(bank[key]), bits(ieee[key]), bits(ftz[key])
            moved += int((b != i).sum())
            at = np.flatnonzero(i != f)
            if at.size:
                assert key.startswith("out_"), (name, key)
                corrections[f"{key}_index"], corrections[f"{key}_bits"] = at, f[at]
                total += at.size
                was = parts_as_float(ieee[key])[at]
                print(f"FTZ {name}/{key}: {at.size} of {f.size} values change, largest |ICON value| {np.abs(was).max():.3e}, "
                      f"{int((parts_as_float(ftz[key])[at] == 0.0).sum())} become 0")
        if corrections:
            np.savez_compressed(a.work / "ftz" / f"{name}.npz", **corrections)
    ok = moved == 0
    if not a.write:
        mine, banked = ({p.name: p for p in (d / "ftz").glob("*.npz")} for d in (a.work, a.bank))
        same = mine.keys() == banked.keys() and all(
            (x := np.load(mine[n])).files == (y := np.load(banked[n])).files and all(np.array_equal(x[k], y[k]) for k in x.files)
            for n in mine)
        ok = ok and same
        print(f"banked corrections reproduced: {same}")
    print(f"RESULT ftz_control: {len(oracle.fixtures.SEQUENCES)} sequences, normal mode vs bank {moved} values differ, "
          f"flush mode changes {total} values: {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


def parts_as_float(a):
    a = np.ascontiguousarray(a)
    return (a.view(a.real.dtype) if a.dtype.kind == "c" else a).reshape(-1)


if __name__ == "__main__":
    raise SystemExit(main())
