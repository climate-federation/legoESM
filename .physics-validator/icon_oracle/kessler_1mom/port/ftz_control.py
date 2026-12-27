"""Localize real-input R16 differences with the same compiled ICON library.

Run with the bitwise XLA flags from compare_port.py. This x86-64 CPU control
replays the banked real input under the host IEEE mode and under XLA's
flush-to-zero/denormals-are-zero mode. It leaves the bank and strict comparator
untouched. The temporary C helper is built in the nominated build directory.
"""
import argparse
import ctypes
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from compare_port import COEF_NAMES, ORACLE, OUT_KEYS, bits, glibc_exp_hook, port, read_case, run_port

Oracle = ORACLE["Oracle"]

_CASE = "icon_input_kessler_1"
_FTZ_DAZ = (1 << 15) | (1 << 6)  # MXCSR flush-to-zero and denormals-are-zero bits.
_MXCSR_SOURCE = """\
#include <xmmintrin.h>
unsigned read_mxcsr(void) { return _mm_getcsr(); }
void write_mxcsr(unsigned mode) { _mm_setcsr(mode); }
"""


def _mismatches(a, b):
    return {key: np.count_nonzero(a[key].view(np.uint64) != b[key].view(np.uint64))
            for key in OUT_KEYS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir", type=Path)
    parser.add_argument("oracle_lib", type=Path)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if platform.machine() != "x86_64":
        parser.error("this MXCSR control requires x86-64")
    args.build_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.fixture_dir / "meta.json").read_text())[_CASE]
    inputs, banked, banked_coefs = read_case(args.fixture_dir, _CASE, meta)

    with tempfile.TemporaryDirectory(dir=args.build_dir) as temp:
        src = Path(temp) / "mxcsr.c"
        so = src.with_suffix(".so")
        src.write_text(_MXCSR_SOURCE)
        subprocess.run(["/usr/bin/gcc", "-O0", "-fPIC", "-shared", str(src), "-o", str(so)],
                       env=dict(os.environ, TMPDIR=temp), check=True)
        control = ctypes.CDLL(str(so))
        control.read_mxcsr.restype = ctypes.c_uint
        control.write_mxcsr.argtypes = [ctypes.c_uint]
        control.write_mxcsr.restype = None

        oracle = Oracle(args.oracle_lib.resolve())
        original = control.read_mxcsr()
        try:
            control.write_mxcsr(original & ~_FTZ_DAZ)
            coefs_ieee = oracle.init(**meta["init"])
            ieee = oracle.run(inputs, meta["opts"])
            control.write_mxcsr(original | _FTZ_DAZ)
            coefs_flushed = oracle.init(**meta["init"])
            flushed = oracle.run(inputs, meta["opts"])
        finally:
            control.write_mxcsr(original)

    port._exp = glibc_exp_hook()
    coefs_port, actual = run_port(inputs, meta)
    for coefs in (coefs_ieee, coefs_flushed, coefs_port):
        np.testing.assert_array_equal(bits([coefs[k] for k in COEF_NAMES]), bits(banked_coefs))
    ieee_bank = sum(_mismatches(ieee, banked).values())
    changed = sum(_mismatches(ieee, flushed).values())
    ftz_counts = _mismatches(flushed, actual)
    exact = sum(count == 0 for count in ftz_counts.values())
    print(f"RESULT FTZ control {_CASE}: IEEE oracle vs bank {ieee_bank} differing values, "
          f"changing oracle FP mode changes {changed} values, "
          f"FTZ oracle vs XLA {exact}/{len(OUT_KEYS)} arrays bitwise")
    failed = ieee_bank != 0 or changed == 0 or exact != len(OUT_KEYS)
    if args.write and not failed:
        correction = {}
        for key in OUT_KEYS:
            orig = np.ascontiguousarray(ieee[key]).view(np.uint64).ravel()
            new = np.ascontiguousarray(flushed[key]).view(np.uint64).ravel()
            idx = np.flatnonzero(orig != new)
            correction[f"{key}_index"] = idx
            correction[f"{key}_bits"] = new[idx]
        np.savez_compressed(args.write, **correction)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
