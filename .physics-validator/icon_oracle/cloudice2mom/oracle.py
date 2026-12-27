"""ctypes bridge to ICON cloudice2mom_run and its standalone driver inputs."""
import ctypes as C
from pathlib import Path
import runpy

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
STAGE1 = runpy.run_path(str(HERE.parent / "cloudice_1mom" / "oracle.py"))
G_ARRAYS = list(STAGE1["G_ARRAYS"])
index = G_ARRAYS.index("zninc")
G_ARRAYS[index:index + 1] = ["qni", "ninact", "w", "tropicsmask"]
OUT_KEYS = [k for k in G_ARRAYS if k not in ("dz", "p", "rho", "tropicsmask")]
ICE_COEFS = ("sc_delta_q", "sc_theta_q", "sc_delta_n", "sc_theta_n", "ice_a_vel", "ice_b_vel", "ice_s_vel")
COEF_NAMES = tuple(STAGE1["COEF_NAMES"]) + ICE_COEFS
DRIVER_INIT = dict(STAGE1["DRIVER_INIT"], igscp=3)


class Oracle(STAGE1["Oracle"]):
    def __init__(self, libpath):
        super().__init__(libpath)
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
        self.lib.oracle_cloudice2mom.argtypes = [C.c_int] * 6 + [C.c_double] * 3 + [C.c_int] * 5 + [array] * len(G_ARRAYS)
        self.lib.oracle_cloudice2mom.restype = None
        self.lib.oracle_ice_coefficients.argtypes = [array]
        self.lib.oracle_ice_coefficients.restype = None

    def run(self, arrays, opts):
        buf = {k: np.array(arrays[k], dtype=np.float64, order="F", copy=True) for k in G_ARRAYS}
        ncol, nlev = buf["t"].shape
        self.lib.oracle_cloudice2mom(
            ncol, nlev, *[int(opts[k]) for k in STAGE1["G_INT_OPTS"]],
            *[float(opts[k]) for k in STAGE1["G_REAL_OPTS"]],
            *[int(opts[k]) for k in STAGE1["G_FLAG_OPTS"]], int(opts["ithermo_water"]),
            *[buf[k] for k in G_ARRAYS],
        )
        coefs = np.empty(len(COEF_NAMES))
        self.lib.oracle_coefficients(coefs[:len(STAGE1["COEF_NAMES"])])
        self.lib.oracle_ice_coefficients(coefs[len(STAGE1["COEF_NAMES"]):])
        return buf, coefs


def driver_arrays(path):
    arrays = STAGE1["driver_arrays"](STAGE1["read_driver_input"](path))
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        w = np.asarray(ds["wa"][STAGE1["DRIVER_ITIME"] - 1], dtype=np.float64).T
    ncol, nlev = arrays["t"].shape
    # Driver reads the first nlev entries of wa directly, without interpolation.
    return dict({k: v for k, v in arrays.items() if k != "zninc"},
                qni=arrays["zninc"], ninact=np.zeros((ncol, nlev)),
                w=w[:, :nlev], tropicsmask=np.ones(ncol))


def driver_opts(ncol):
    return STAGE1["driver_opts"]("cloudice_2.nc", ncol)
