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

from compare_port import ORACLE, OUT_KEYS, glibc_exp_hook, ig, run_port

_CASE = "icon_input_cloudice_2"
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
    args = parser.parse_args()
    if platform.machine() != "x86_64":
        parser.error("this MXCSR control requires x86-64")
    args.build_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.fixture_dir / "meta.json").read_text())[_CASE]
    with np.load(args.fixture_dir / f"{_CASE}.npz") as fixture:
        inputs = {key[3:]: fixture[key] for key in fixture.files if key.startswith("in_")}
        banked = {key: fixture[f"out_{key}"] for key in OUT_KEYS}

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

        oracle = ORACLE["Oracle"](args.oracle_lib.resolve())
        original = control.read_mxcsr()
        try:
            control.write_mxcsr(original & ~_FTZ_DAZ)
            coefs_ieee = oracle.init(**meta["init"])
            _, ieee = oracle.cloudice(inputs, meta["opts"])
            control.write_mxcsr(original | _FTZ_DAZ)
            coefs_flushed = oracle.init(**meta["init"])
            _, flushed = oracle.cloudice(inputs, meta["opts"])
        finally:
            control.write_mxcsr(original)

    ig._exp = glibc_exp_hook()
    coefs_port, port = run_port(inputs, meta["init"], meta["opts"])
    names = ORACLE["COEF_NAMES"]
    ref_bits = np.array([coefs_ieee[key] for key in names], dtype=np.float64).view(np.uint64)
    for coefs in (coefs_flushed, coefs_port):
        bits = np.array([coefs[key] for key in names], dtype=np.float64).view(np.uint64)
        np.testing.assert_array_equal(bits, ref_bits)
    ieee_bank = sum(_mismatches(ieee, banked).values())
    changed = sum(_mismatches(ieee, flushed).values())
    ftz_counts = _mismatches(flushed, port)
    exact = sum(count == 0 for count in ftz_counts.values())
    print(f"RESULT FTZ control {_CASE}: IEEE oracle vs bank {ieee_bank} differing values, "
          f"changing oracle FP mode changes {changed} values, "
          f"FTZ oracle vs XLA {exact}/{len(OUT_KEYS)} arrays bitwise")
    return int(ieee_bank != 0 or changed == 0 or exact != len(OUT_KEYS))


if __name__ == "__main__":
    raise SystemExit(main())
