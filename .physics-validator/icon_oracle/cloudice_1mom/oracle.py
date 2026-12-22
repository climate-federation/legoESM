"""ctypes binding to the compiled ICON cloudice oracle (liboracle_*.so) + ICON driver replica.

Every call works on fresh Fortran-ordered COPIES of the caller's arrays, so the
INTENT(IN) inputs are captured unchanged and OUT/INOUT values are read back
after the call (ForTress oracle protocol, CLAUDE.md RULE 6).
"""
import ctypes as C

import numpy as np

COEF_NAMES = ["ccsrim", "ccsagg", "ccsdep", "ccsvel", "ccsvxp", "ccslam", "ccslxp", "ccswxp",
              "ccsaxp", "ccsdxp", "ccshi1", "ccdvtp", "ccidep", "zconst", "zcev0", "zbev0",
              "zcevxp", "zbevxp", "zvzxp", "zvz0r0", "zn0r", "zar", "zceff_min", "v0snow", "zcsg",
              "zvz0i", "icesedi_exp", "rain_n0_factor", "mu_rain", "zxiconv", "ageo_snow",
              "lvariable_rain_n0", "c1es", "c3les", "c3ies", "c4les", "c4ies"]

# Output order of the corresponding BIND(C) wrappers.
GETTERS = {
    "get_cloud_number": ("cloud_num",),
    "get_mean_crystal_mass": ("zxiconv",),
    "get_mean_snowdrift_mass": ("zxidrift",),
    "get_params_for_reff_coefficients": (
        "zami", "zmi0", "zmimax", "zn0r", "mu_rain", "ageo_snow", "zbms", "zmsmin"),
    "get_params_for_reff_coefficients_gscp3": ("zami", "zmi0"),
    "get_params_for_ncn_calculation": ("isnow_n0temp", "ageo_snow", "zn0s1", "zn0s2", "znimax", "mma", "mmb"),
    "get_params_for_dbz_calculation": (
        "isnow_n0temp", "zami", "mu_rain", "zams_ci", "zams_gr", "zbms", "znimax", "zthn", "mma", "mmb", "zcnue"),
    "get_terminal_fall_velocity_ice": ("zvz0i",),
    "get_snow_temperature": ("isnow_n0temp",),
    "set_terminal_fall_velocity_ice": ("zvz0i",),
}
SETTER_VELOCITY = 0.875

# cloudice_run argument roles (ICON microphysics_1mom_schemes.f90)
G_IN_2D = ["dz", "p", "rho"]
G_INOUT_2D = ["t", "qv", "qc", "qi", "qr", "qs", "zninc", "qrsflux",
              "ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs"]
G_INOUT_1D = ["qnc", "prr_gsp", "prs_gsp", "pri_gsp"]
G_ARRAYS = G_IN_2D[:1] + ["t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qnc",
                          "zninc", "prr_gsp", "prs_gsp", "pri_gsp", "qrsflux",
                          "ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi",
                          "ddt_tend_qr", "ddt_tend_qs"]  # C argument order after the scalars
G_INT_OPTS = ["ivstart", "ivend", "kstart", "idbg"]
G_REAL_OPTS = ["zdt", "qi0", "qc0"]
G_FLAG_OPTS = ["l_cv", "ldass_lhn", "ldiag_ttend", "ldiag_qtend"]

# ICON standalone driver settings (test/microphysics_1mom_schemes/microphysics_1mom_driver.f90)
DRIVER_INIT = dict(igscp=1, itype_satpres=1, tune_zceff_min=0.01, tune_v0snow=-1.0, tune_zcsg=0.5,
                   tune_zvz0i=1.25, tune_mu_rain=0.0, tune_dice_conv=100e-6,
                   tune_icesedi_exp=0.30, tune_rain_n0_factor=1.0, lvariable_rain_n0=0)
DRIVER_DT, DRIVER_QNC, DRIVER_ITIME = 30.0, 100.0, 230
DRIVER_CASES = {  # out_file -> options, as in cloudice_with_all_options()
    "cloudice_1.nc": dict(ldiag_ttend=0, ldiag_qtend=0, ldass_lhn=0, idbg=5),
    "cloudice_2.nc": dict(ldiag_ttend=1, ldiag_qtend=1, ldass_lhn=0, idbg=5),
    "cloudice_3.nc": dict(ldiag_ttend=1, ldiag_qtend=1, ldass_lhn=1, idbg=100),
}

_D = C.c_double
_I = C.c_int
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")


class Oracle:
    def __init__(self, libpath, traced=False):
        self.lib = C.CDLL(str(libpath))
        self.lib.oracle_init.restype = _I
        self.lib.oracle_init.argtypes = [_I, _I] + [_D] * 8 + [_I]
        self.lib.oracle_coefficients.argtypes = [_P]
        self.lib.oracle_cloudice.restype = None
        self.lib.oracle_cloudice.argtypes = ([_I] * 6 + [_D] * 3 + [_I] * 5 + [_P] * len(G_ARRAYS))
        self.traced = traced
        if traced:
            self.lib.trc_reset.argtypes = [_I, _I, _I]
            self.lib.trc_dims.argtypes = [np.ctypeslib.ndpointer(dtype=np.int32)]
            d = np.zeros(4, np.int32)
            self.lib.trc_dims(d)
            self.max_chain, self.max_arm, self.max_stage, self.max_var = (int(x) for x in d)

    def init(self, igscp, itype_satpres, tune_zceff_min, tune_v0snow, tune_zcsg, tune_zvz0i,
             tune_mu_rain, tune_dice_conv, tune_icesedi_exp, tune_rain_n0_factor, lvariable_rain_n0):
        rc = self.lib.oracle_init(igscp, itype_satpres, tune_zceff_min, tune_v0snow, tune_zcsg,
                                  tune_zvz0i, tune_mu_rain, tune_dice_conv, tune_icesedi_exp,
                                  tune_rain_n0_factor, int(lvariable_rain_n0))
        if rc != 0:
            raise RuntimeError(f"oracle_init returned {rc}")
        c = np.zeros(len(COEF_NAMES), order="F")
        self.lib.oracle_coefficients(c)
        return dict(zip(COEF_NAMES, c))

    def reset_trace(self, nvec, ke, cellwise=True):
        """Clear trace counters/maps; call BEFORE init() so gscp_set_coefficients chains count."""
        self.lib.trc_reset(nvec, ke, int(cellwise))
        self._dims = (nvec, ke) if cellwise else (0, 0)

    def cloudice(self, arrays, opts):
        """arrays: dict of (nvec, ke) / (nvec,) float64; opts: G_*_OPTS + ithermo_water.

        Returns (inputs_copy, outputs) -- outputs hold every OUT/INOUT array after the call.
        """
        nvec, ke = arrays["t"].shape
        buf = {k: np.array(arrays[k], dtype=np.float64, order="F", copy=True) for k in G_ARRAYS}
        for k in G_IN_2D + G_INOUT_2D:
            assert buf[k].shape == (nvec, ke), k
        for k in G_INOUT_1D:
            assert buf[k].shape == (nvec,), k
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_cloudice(nvec, ke, *[int(opts[k]) for k in G_INT_OPTS],
                                *[float(opts[k]) for k in G_REAL_OPTS],
                                *[int(opts[k]) for k in G_FLAG_OPTS], int(opts["ithermo_water"]),
                                *[buf[k] for k in G_ARRAYS])
        for k in G_IN_2D:  # INTENT(IN) must be untouched
            assert np.array_equal(buf[k], before[k], equal_nan=True), f"INTENT(IN) {k} modified"
        return before, {k: buf[k] for k in G_INOUT_2D + G_INOUT_1D}

    def getter_values(self):
        """Read each public getter and verify the setter through a subsequent getter."""
        result = {}
        for routine, keys in GETTERS.items():
            f = getattr(self.lib, f"oracle_{routine}")
            f.restype = None
            if routine.startswith("set_"):
                velocity = np.array([SETTER_VELOCITY], dtype=np.float64)
                f.argtypes = [_P]
                f(velocity)
                readback = np.zeros_like(velocity)
                self.lib.oracle_get_terminal_fall_velocity_ice(readback)
                result[routine] = readback
                continue
            out = [np.zeros(10 if k in ("mma", "mmb") else 1,
                            dtype=np.int32 if k == "isnow_n0temp" else np.float64) for k in keys]
            f.argtypes = [np.ctypeslib.ndpointer(dtype=a.dtype, flags="F_CONTIGUOUS") for a in out]
            f(*out)
            result[routine] = np.concatenate(out)
        return result

    def trace(self):
        nvec, ke = self._dims
        counts = np.zeros((self.max_arm, self.max_chain), np.int64, order="F")
        amap = np.zeros((self.max_chain, nvec, ke), np.int32, order="F")
        snaps = np.zeros((self.max_var, self.max_stage, nvec, ke), np.float64, order="F")
        f = self.lib.trc_get
        f.argtypes = [np.ctypeslib.ndpointer(dtype=np.int64, flags="F_CONTIGUOUS"),
                      np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS"), _P]
        f(counts, amap, snaps)
        return counts, amap, snaps


def calc_dz(z):
    """Replica of microphysics_1mom_driver.f90 calc_dz (same operation order)."""
    ncells, nlev = z.shape
    zh = np.empty((ncells, nlev + 1))
    dz = np.empty((ncells, nlev))
    zh[:, nlev] = (3.0 * z[:, nlev - 1] - z[:, nlev - 2]) * 0.5
    for k in range(nlev - 1, -1, -1):
        zh[:, k] = 2.0 * z[:, k] - zh[:, k + 1]
        dz[:, k] = -zh[:, k + 1] + zh[:, k]
    return dz


def read_driver_input(path, itime=DRIVER_ITIME):
    """Replica of microphysics_1mom_driver.f90 read_fields -> dict of (ncells, nlev) float64."""
    import netCDF4

    names = dict(z="zg", t="ta", p="pfull", rho="rho", qv="hus", qc="clw", qi="cli", qr="qr",
                 qs="qs")  # wa (half levels) is read by the driver but unused by cloudice
    out = {}
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        nlev, ncells = len(ds.dimensions["height"]), len(ds.dimensions["ncells"])
        for k, v in names.items():
            var = ds.variables[v]
            # Fortran start=[1,1,itime] on (ncells,height,time) == C index [itime-1] on (time,height,ncells);
            # zg is read without start (first record if it has a time axis).
            assert var.dimensions[-2:] == ("height", "ncells"), (v, var.dimensions)
            a = var[itime - 1] if (k != "z" and var.ndim == 3) else (var[0] if var.ndim == 3 else var[:])
            out[k] = np.asarray(a, dtype=np.float64).T.copy(order="F")
            assert out[k].shape == (ncells, nlev)
    return out


def driver_arrays(fields, qnc=DRIVER_QNC):
    """Inputs exactly as microphysics_1mom_driver_interface allocates them for cloudice."""
    n, nlev = fields["t"].shape
    z2 = np.zeros((n, nlev), order="F")
    a = {k: fields[k] for k in ("t", "p", "rho", "qv", "qc", "qi", "qr", "qs")}
    a.update(dz=calc_dz(fields["z"]), qnc=np.full(n, qnc),
             zninc=np.full((n, nlev), qnc), prr_gsp=np.zeros(n), prs_gsp=np.zeros(n),
             pri_gsp=np.zeros(n), qrsflux=z2.copy())
    for k in ("ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs"):
        a[k] = z2.copy()
    return a


def driver_opts(case, nvec):
    o = dict(ivstart=1, ivend=nvec, kstart=1, zdt=DRIVER_DT, qi0=0.0, qc0=0.0, l_cv=1,
             ithermo_water=1)
    o.update(DRIVER_CASES[case])
    return o
