"""ctypes binding to the compiled ICON COSMO turbulence oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES of the caller's arrays; INTENT(IN)
arrays are checked unchanged after the call and the INOUT/OUT values are returned
(ForTress oracle protocol, CLAUDE.md RULE 6).
"""
import ctypes as C

import numpy as np

_D, _I = C.c_double, C.c_int
SENTINEL_BITS = np.uint64(0x7FF8DEADBEEF0001)  # quiet NaN with a payload no computation yields
SENTINEL = SENTINEL_BITS.view(np.float64)
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")

# argument order after the scalars, as in oracle_wrapper.f90; (name, kind) with kind
# "in" (checked unchanged), "io" (returned), "out" (ICON INTENT(OUT): filled with SENTINEL
# before the call, returned; a SENTINEL left in the output is an element ICON leaves
# undefined, a don't-care for the port) and "ii" (integer, in; turbtran's l_lake/l_sice
# become LOGICAL temporaries in the wrapper, so their INTENT(IN) rests on the compiler)
TRAN = [("l_pat", "in"), ("l_hori", "in"), ("hhl", "in"), ("fr_land", "in"), ("l_lake", "ii"),
        ("l_sice", "ii"), ("rlamh_fac", "in"), ("gz0", "io"), ("z0_waves", "in"), ("sai", "in"),
        ("urb_isa", "in"), ("t_g", "in"), ("qv_s", "in"), ("ps", "in"), ("u", "in"), ("v", "in"),
        ("t", "in"), ("qv", "in"), ("qc", "in"), ("epr", "in"), ("tcm", "out"), ("tch", "out"),
        ("tvm", "io"), ("tvh", "io"), ("tfm", "io"), ("tfh", "io"), ("tfv", "io"), ("tkr", "io"),
        ("tke", "io"), ("tkvm", "io"), ("tkvh", "io"), ("rcld", "io"), ("tketens", "in"),
        ("t_2m", "out"), ("qv_2m", "out"), ("td_2m", "out"), ("rh_2m", "out"), ("u_10m", "out"),
        ("v_10m", "out"), ("shfl_s", "io"), ("qvfl_s", "io"), ("umfl_s", "io"), ("vmfl_s", "io")]
DIFF = [("l_hori", "in"), ("hhl", "in"), ("dp0", "in"), ("gz0", "in"), ("l_pat", "in"),
        ("t_g", "in"), ("qv_s", "in"), ("ps", "in"), ("u", "io"), ("v", "io"), ("w", "in"),
        ("t", "io"), ("qv", "in"), ("qc", "in"), ("prs", "in"), ("rhoh", "io"), ("rhon", "out"),
        ("epr", "io"), ("tvm", "in"), ("tvh", "in"), ("tfm", "io"), ("tfh", "io"), ("tfv", "io"),
        ("tkred_sfc", "in"), ("tkred_sfc_h", "in"), ("tke", "io"), ("tkvm", "io"), ("tkvh", "io"),
        ("tprn", "io"), ("rcld", "io"), ("hdef2", "in"), ("hdiv", "in"), ("dwdx", "in"),
        ("dwdy", "in"), ("trop_mask", "in"), ("innertrop_mask", "in"), ("ut_sso", "in"),
        ("vt_sso", "in"), ("tket_conv", "in"), ("tket_hshr", "out"), ("tketens", "io"),
        ("u_tens", "io"), ("v_tens", "io"), ("t_tens", "io"), ("zvari", "out"),
        ("edr", "out"), ("len_scale", "out")]
VERT = [("hhl", "in"), ("t_g", "in"), ("qv_s", "in"), ("ps", "in"), ("u", "io"), ("v", "io"),
        ("t", "io"), ("qv", "io"), ("qc", "io"), ("prs", "in"), ("rhoh", "in"), ("rhon", "io"),
        ("epr", "in"), ("tvm", "io"), ("tvh", "io"), ("tkvm", "io"), ("tkvh", "io"),
        ("u_tens", "io"), ("v_tens", "io"), ("t_tens", "io"), ("qv_tens", "io"),
        ("qc_tens", "io"), ("shfl_s", "io"), ("qvfl_s", "io"), ("zvari", "io")]


def _argtypes(spec):
    return [_PI if kind == "ii" else _P for _, kind in spec]


# Order of oracle_cfg's vals(5:): IconTurbConfig fields, then selectors the port fixes (V22).
TURB_CFG = ('akt', 'a_heat', 'a_mom', 'd_heat', 'd_mom', 'epsi', 'frcsecu', 'tkesecu', 'stbsecu', 'prfsecu', 'tkesmot', 'vel_min', 'len_min', 'tur_len', 'rlam_heat', 'rat_lam', 'rat_sea', 'rat_glac', 'alpha0', 'alpha0_max', 'alpha0_pert', 'alpha1', 'z0_ice', 'z0m_dia', 'clc_diag', 'q_crit', 'c_scld', 'icldm_tran', 'ilow_def_cond', 'imode_charpar', 'imode_lamdiff', 'imode_suradap', 'imode_tkemini', 'imode_tran', 'imode_trancnf', 'imode_vel_min', 'it_end', 'itype_2m_diag', 'itype_sher', 'itype_wcld', 'imode_stadlim', 'imode_stbcalc', 'imode_nsf_wind', 'rsur_sher', 'rlam_mom', 'ditsmot', 'a_stab', 'lcpfluc', 'lexpcor', 'ltmpcor', 'lfreeslip')
TURB_CFG += tuple(['pat_len', 'a_hshr', 'c_diff', 'tkhmin', 'tkmmin', 'tkhmin_strat', 'tkmmin_strat', 'impl_s', 'impl_t', 'vel_max', 'frcsmot', 'imode_tkesso', 'imode_shshear', 'imode_tkediff', 'imode_tkvmini', 'imode_adshear', 'imode_turb', 'icldm_turb', 'ltkesso', 'ltkecon', 'ltkeshs', 'ltkenst', 'loutshs', 'lcirflx'])  # turbdiff (votes T1, T4)
TURB_CFG += ("imode_frcsmot",)

SMOOTH = [("cur_tend", "io"), ("disc_mom", "in"), ("smotfac", "in")]


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        self.lib.oracle_wp_ok.restype = _I
        if self.lib.oracle_wp_ok() != 1:
            raise RuntimeError("oracle wp is not c_double")
        self.lib.oracle_ndim.restype = _I
        self.ndim = self.lib.oracle_ndim()
        self.lib.oracle_setup.argtypes = [_I, _I]
        self.lib.oracle_cfg.argtypes = [_P]
        self.lib.oracle_forcing_smoothing.argtypes = [_D, _I]
        self.lib.oracle_vert_smooth.argtypes = [_I] * 6 + [_D, _I, _I] + _argtypes(SMOOTH)
        self.lib.oracle_turbtran.argtypes = [_I] * 6 + [_D] + _argtypes(TRAN)
        self.lib.oracle_turbdiff.argtypes = [_I] * 8 + [_D] + _argtypes(DIFF) + [_PI]
        self.lib.oracle_vertdiff.argtypes = [_I] * 7 + [_D] + _argtypes(VERT)
        self.lib.oracle_pure.argtypes = [_I] + [_P] * 5 + [_I] + [_P] * 4

    def setup(self, ke, k1500m):
        self.lib.oracle_setup(ke, k1500m)
        return self.config()

    def config(self):
        v = np.full(4 + len(TURB_CFG), SENTINEL, order="F")
        self.lib.oracle_cfg(v)
        if not np.isfinite(v).all():
            raise RuntimeError("oracle_cfg left a value unset")
        return {"rsur_sher": v[0], "lsflcnd": bool(v[1]), "ilow_def_cond": int(v[2]),
                "z0_ice": v[3], "turb": dict(zip(TURB_CFG, v[4:].tolist()))}

    def forcing_smoothing(self, factor, mode):
        self.lib.oracle_forcing_smoothing(factor, mode)
        return self.config()

    def vert_smooth(self, a, i_st, i_en, k_tp, k_sf, factor, has_mask, use_mask):
        nvec, nlev = a["cur_tend"].shape
        return self._call(self.lib.oracle_vert_smooth,
                          (nvec, nlev, i_st, i_en, k_tp, k_sf, factor, has_mask, use_mask),
                          a, SMOOTH)

    @staticmethod
    def _call(fn, scalars, arrays, spec, extra=()):
        buf = {}
        for k, kind in spec:
            dt = np.int32 if kind == "ii" else np.float64
            buf[k] = np.array(arrays[k], dtype=dt, order="F", copy=True)
            if kind == "out":
                buf[k][...] = SENTINEL
        before = {k: v.copy(order="F") for k, v in buf.items()}
        fn(*scalars, *[buf[k] for k, _ in spec], *extra)
        for k, kind in spec:
            if kind in ("in", "ii") and buf[k].tobytes() != before[k].tobytes():
                raise RuntimeError(f"INTENT(IN) {k} modified")
        return {k: buf[k] for k, kind in spec if kind in ("io", "out")}

    def turbtran(self, a, ivstart, ivend, iini, ltkeinp, igz0inp, dt_tke):
        nvec = a["t_g"].shape[0]
        return self._call(self.lib.oracle_turbtran,
                          (nvec, ivstart, ivend, iini, int(ltkeinp), igz0inp, dt_tke), a, TRAN)

    def turbdiff(self, a, ivstart, ivend, linit, ltkeinp, lrunsso, lruncnv, dt):
        nvec, ke = a["t"].shape
        flags = np.zeros(2, dtype=np.int32, order="F")
        out = self._call(self.lib.oracle_turbdiff,
                         (nvec, ke, ivstart, ivend, int(linit), int(ltkeinp), int(lrunsso),
                          int(lruncnv), dt), a, DIFF, extra=(flags,))
        out["ldoexpcor"], out["ldocirflx"] = int(flags[0]), int(flags[1])
        return out

    def vertdiff(self, a, ivstart, ivend, kstart_cloud, ldoexpcor, ldocirflx, dt):
        nvec, ke = a["t"].shape
        return self._call(self.lib.oracle_vertdiff,
                          (nvec, ke, ivstart, ivend, kstart_cloud, ldoexpcor, ldocirflx, dt),
                          a, VERT)

    def pure(self, val1, val2, dep1, dep2, pres, temp):
        """turb_utilities' public PURE helpers, elementwise: zbnd_val, zexner, zpsat_w"""
        args = [np.array(x, dtype=np.float64, order="F", copy=True) for x in (val1, val2, dep1, dep2, pres, temp)]
        nb, n = args[0].size, args[4].size
        if {a.size for a in args[:4]} != {nb} or args[5].size != n:
            raise ValueError("zbnd_val inputs, and pres/temp, must each share one length")
        bnd, exner, psat = (np.full(m, SENTINEL, order="F") for m in (nb, n, n))
        self.lib.oracle_pure(nb, *args[:4], bnd, n, *args[4:], exner, psat)
        return {"zbnd_val": bnd, "zexner": exner, "zpsat_w": psat}
