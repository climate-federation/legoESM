"""ctypes binding to the compiled ICON effective-radius oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES of the caller's arrays; INTENT(IN)
inputs are checked unchanged after the call, OUT/INOUT values read back (ForTress
oracle protocol, CLAUDE.md RULE 6).  Range arguments are ICON's 1-based inclusive
indices."""
import ctypes as C

import numpy as np

_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")

# oracle_reff iopt(20) / ropt(7) order (oracle_wrapper.f90)
ROPT = ["reff_fac", "x_min", "x_max", "mu", "nu", "r_max", "r_min"]
REFF_IN = ["q", "qtot", "ncn3d", "ncn2d", "rho", "t", "z_ifc", "cams5", "cams6", "aer_dust",
           "clc", "fr_gl", "fr_land"]
REFF_INOUT = ["mask", "ncn", "reff"]
COEF = ["reff_coeff1", "reff_coeff2", "reff_coeff3", "reff_coeff4", "ncn_coeff1", "ncn_coeff2",
        "ncn_coeff3", "x_min", "x_max", "r_min", "r_max", "mu", "nu", "reff_fac"]
ICOEF = ["hydrometeor", "microph_param", "reff_param", "dsd_type", "ncn_param", "grid_scope",
         "ncn_param_incloud"]
GRAUPEL_INIT = dict(tune_zceff_min=0.01, tune_v0snow=-1.0, tune_zcsg=0.5, tune_zvz0i=1.25,
                    tune_mu_rain=0.0, tune_dice_conv=100e-6, tune_icesedi_exp=0.30,
                    tune_rain_n0_factor=1.0, lvariable_rain_n0=0)


def _f(a, integer=False):
    return np.array(a, dtype=np.int32 if integer else np.float64, order="F", copy=True)


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        self.lib.oracle_init.restype = _I
        self.lib.oracle_init.argtypes = [_I] + [_D] * 8 + [_I]
        self.lib.oracle_reff.restype = None
        self.lib.oracle_reff.argtypes = [_I] * 5 + [_PI, _PD, _PI] + [_PD] * 16 + [_PD, _PI, _PI]
        self.lib.oracle_combine.restype = None
        self.lib.oracle_combine.argtypes = [_I] * 6 + [_PD] * 5
        self.lib.oracle_set_max.restype = None
        self.lib.oracle_set_max.argtypes = [_I] * 6 + [_PD, _PD, _D]

    def init(self, igscp, g):
        """``microphysics_1mom_init`` with the tuning values ``g`` (GRAUPEL_INIT keys)."""
        rc = self.lib.oracle_init(igscp, g["tune_zceff_min"], g["tune_v0snow"], g["tune_zcsg"],
                                  g["tune_zvz0i"], g["tune_mu_rain"], g["tune_dice_conv"],
                                  g["tune_icesedi_exp"], g["tune_rain_n0_factor"],
                                  int(g["lvariable_rain_n0"]))
        if rc != 0:
            raise RuntimeError(f"oracle_init returned {rc}")

    def reff(self, arrays, opt, rng_opts):
        """opt: init_reff_calc options (hydrometeor, grid_scope, microph_param, has_qtot,
        has_ncn3d, has_ncn2d, optional ncn_param, dsd_type, reff_param and ROPT reals,
        gscp3, icpl_aero_ice, irad_aero); rng_opts: is_, ie, k_start (1-based)."""
        klon, klev = arrays["rho"].shape
        iopt = [opt["hydrometeor"], opt["grid_scope"], opt["microph_param"],
                int(opt.get("has_qtot", False)), int(opt.get("has_ncn3d", False)),
                int(opt.get("has_ncn2d", False))]
        for k in ("ncn_param", "dsd_type", "reff_param"):
            iopt += [int(k in opt), int(opt.get(k, 0))]
        iopt += [int(k in opt) for k in ROPT] + [int(opt.get("gscp3", False))]
        io = _f(iopt, True)
        ro = _f([float(opt.get(k, 0.0)) for k in ROPT])
        ia = _f([opt.get("icpl_aero_ice", 0), opt.get("irad_aero", 0)], True)
        shp = dict(q=(klon, klev, 1), qtot=(klon, klev, 1), ncn3d=(klon, klev, 1),
                   ncn2d=(klon, 1), reff=(klon, klev, 1))
        buf = {k: _f(np.reshape(arrays[k], shp.get(k, np.shape(arrays[k])), order="C"))
               for k in REFF_IN + REFF_INOUT}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        consts = [io.tobytes(), ro.tobytes(), ia.tobytes()]
        coef, icoef, rc = np.zeros(14, order="F"), np.zeros(7, np.int32, order="F"), np.zeros(4, np.int32, order="F")
        self.lib.oracle_reff(klon, klev, rng_opts["is_"], rng_opts["ie"], rng_opts["k_start"], io, ro, ia,
                             *[buf[k] for k in REFF_IN + REFF_INOUT], coef, icoef, rc)
        for k in REFF_IN:
            assert buf[k].tobytes() == before[k].tobytes(), f"INTENT(IN) {k} modified"
        assert [io.tobytes(), ro.tobytes(), ia.tobytes()] == consts, "INTENT(IN) options modified"
        out = {k: buf[k].reshape(np.shape(arrays[k])) for k in REFF_INOUT}
        out.update(coef=coef, icoef=icoef.astype(np.int32), rc=rc.astype(np.int32))
        return {k: v.reshape(np.shape(arrays[k])) for k, v in before.items()}, out

    def combine(self, arrays, r):
        klon, klev = arrays["q1"].shape
        buf = {k: _f(arrays[k]) for k in ("q1", "reff1", "q2", "reff2", "clc")}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_combine(klon, klev, r["k_start"], r["k_end"], r["is_"], r["ie"],
                                buf["q1"], buf["reff1"], buf["q2"], buf["reff2"], buf["clc"])
        for k in ("q2", "reff2"):
            assert buf[k].tobytes() == before[k].tobytes(), f"INTENT(IN) {k} modified"
        return before, {k: buf[k] for k in ("q1", "reff1", "clc")}

    def set_max(self, arrays, r, reff_max):
        klon, klev = arrays["q"].shape
        buf = {k: _f(arrays[k]) for k in ("q", "reff")}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_set_max(klon, klev, r["k_start"], r["k_end"], r["is_"], r["ie"],
                                buf["q"], buf["reff"], reff_max)
        return before, dict(buf)
