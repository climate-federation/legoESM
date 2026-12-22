"""ForTress ctypes binding to compiled ICON kessler_run."""
import ctypes as C
from pathlib import Path
import runpy

import numpy as np

STAGE1 = runpy.run_path(str(Path(__file__).resolve().parents[1] / "cloudice_1mom" / "oracle.py"))
INPUTS = ("dz", "p", "rho")
STATE = ("t", "qv", "qc", "qr")
OUT_KEYS = (*STATE, "prr_gsp", "qrsflux", *(f"ddt_tend_{k}" for k in STATE))
ARRAYS = ("dz", "t", "p", "rho", *OUT_KEYS[1:])
COEF_NAMES = ("zconst", "zvz0r0", "c1es", "c3les", "c4les")
DRIVER_INIT = dict(STAGE1["DRIVER_INIT"], igscp=9)


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        ci, cd = C.c_int, C.c_double
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
        self.lib.oracle_init.argtypes = [ci, ci] + [cd] * 8 + [ci]
        self.lib.oracle_init.restype = ci
        self.lib.oracle_coefficients.argtypes = [array]
        self.lib.oracle_coefficients.restype = None
        self.lib.oracle_kessler.argtypes = [ci] * 6 + [cd] * 2 + [ci] * 4 + [array] * len(ARRAYS)
        self.lib.oracle_kessler.restype = None

    init = STAGE1["Oracle"].init

    def run(self, arrays, opts):
        buf = {k: np.array(arrays[k], dtype=np.float64, order="F", copy=True) for k in ARRAYS}
        ncol, nlev = buf["t"].shape
        for key, value in buf.items():
            assert value.shape == ((ncol,) if key == "prr_gsp" else (ncol, nlev)), key
        self.lib.oracle_kessler(
            ncol, nlev, *(int(opts[k]) for k in STAGE1["G_INT_OPTS"]),
            opts["zdt"], opts["qc0"], *(int(opts[k]) for k in STAGE1["G_FLAG_OPTS"]),
            *(buf[k] for k in ARRAYS),
        )
        for k in INPUTS:
            np.testing.assert_array_equal(bits(buf[k]), bits(arrays[k]), err_msg=k)
        return {k: buf[k] for k in OUT_KEYS}


def driver_arrays(path):
    arrays = STAGE1["driver_arrays"](STAGE1["read_driver_input"](path))
    return {k: arrays[k] for k in ARRAYS}


def driver_opts(ncol):
    opts = STAGE1["driver_opts"]("cloudice_3.nc", ncol)
    return {k: v for k, v in opts.items() if k not in ("qi0", "ithermo_water")}
