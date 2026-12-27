"""ctypes binding to the compiled ICON cloud-cover oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES of the caller's arrays; INTENT(IN)
inputs are checked unchanged after the call, OUT/INOUT values read back (ForTress
oracle protocol, CLAUDE.md RULE 6)."""
import ctypes as C

import numpy as np

_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")

# oracle_koe cfg(22) order (oracle_wrapper.f90)
KOE_CFG = ["tune_box_liq", "tune_box_liq_asy", "tune_thicklayfac", "tune_sgsclifac", "allow_overcast",
           "tune_sc_eis", "tune_sc_invmin", "tune_sc_invmax", "tune_box_ice", "tune_cu_alfa",
           "tune_cu_cdnc", "tune_tau_shallow", "tune_tau_mid", "tune_tau_deep", "tune_box_liq_sfc_fac",
           "zcldlim", "box_liq_sv", "thicklayfac_sv", "box_liq_asy_sv"]
KOE_ICFG = ["lsgs_cond", "l_addsnow", "icpl_turb_clc", "itype_icecloud_diag", "loutput_strato",
            "loutput_qnx"]
KOE_IN = ["tt", "pp", "pgeo", "deltaz", "rho", "rcld", "cloud_num", "ktype", "fac_ccqc", "pmfude_rate",
          "plu", "pcore", "peis", "rhoc_tend", "kcinv", "tfac", "qv", "qc", "qi", "qs", "qni"]
KOE_INOUT = ["qc_sgs", "ttend_clcov", "cc_tot", "qv_tot", "qc_tot", "qi_tot", "qx_conv", "lstrato"]
KOE_INT = {"ktype", "kcinv", "lstrato"}
COSMO_IN = ["t", "ps", "pp", "pgeo", "qv", "qc", "qi", "rcld", "t_g", "llandmask", "ldcum", "kcbot", "kctop"]
COSMO_INOUT = ["clc_sgs", "clc_con", "zwv", "zclc", "zclwc", "zciwc"]
COSMO_INT = {"llandmask", "ldcum", "kcbot", "kctop"}
SIMPLE_IN = ["qv", "qc", "qi"]
SIMPLE_INOUT = ["cc_tot", "qv_tot", "qc_tot", "qi_tot"]


def _f(a, integer=False):
    return np.array(a, dtype=np.int32 if integer else np.float64, order="F", copy=True)


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        self.lib.oracle_wp_ok.restype = _I
        if self.lib.oracle_wp_ok() != 1:
            raise RuntimeError("oracle wp is not c_double")
        self.lib.oracle_satpres.restype = _I
        self.lib.oracle_satpres.argtypes = [_I]
        self.lib.oracle_koe.restype = None
        self.lib.oracle_koe.argtypes = ([_I] * 7 + [_D, _PD, _PI]
                                        + [_PI if k in KOE_INT else _PD for k in KOE_IN + KOE_INOUT])
        self.lib.oracle_cover_cosmo.restype = None
        self.lib.oracle_cover_cosmo.argtypes = ([_I] * 5 + [_PI if k in COSMO_INT else _PD for k in COSMO_IN]
                                                + [_D, _D] + [_PD] * len(COSMO_INOUT))
        self.lib.oracle_cloud_cover_simple.restype = None
        self.lib.oracle_cloud_cover_simple.argtypes = [_I] * 6 + [_D] + [_PD] * 7

    def satpres(self, itype):
        if self.lib.oracle_satpres(itype) != 0:
            raise RuntimeError(f"init_satpres_coeffs({itype}) failed")

    def _run(self, fn, scal_head, names_in, names_inout, ints, arrays, scal_mid=()):
        buf = {k: _f(arrays[k], k in ints) for k in names_in + names_inout}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        fn(*scal_head, *[buf[k] for k in names_in], *scal_mid, *[buf[k] for k in names_inout])
        for k in names_in:
            assert buf[k].tobytes() == before[k].tobytes(), f"INTENT(IN) {k} modified"
        return before, {k: buf[k] for k in names_inout}

    def koe(self, arrays, cfg, opts, reinit_values=(0.0, 0.0, 0.0)):
        """cfg: IconCloudCoverConfig; opts: kidia, kfdia, kstart (1-based), linit, reinit, dtime."""
        self.satpres(cfg.itype_satpres)
        klon, klev = arrays["tt"].shape
        cv = _f([getattr(cfg, k) for k in KOE_CFG] + list(reinit_values))
        ic = _f([int(getattr(cfg, k)) for k in KOE_ICFG], True)
        cv0, ic0 = cv.tobytes(), ic.tobytes()
        buf = {k: _f(arrays[k], k in KOE_INT) for k in KOE_IN + KOE_INOUT}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_koe(klon, klev, opts["kidia"], opts["kfdia"], opts["kstart"], opts["linit"],
                            opts["reinit"], opts["dtime"], cv, ic, *[buf[k] for k in KOE_IN + KOE_INOUT])
        for k in KOE_IN:
            assert buf[k].tobytes() == before[k].tobytes(), f"INTENT(IN) {k} modified"
        assert cv.tobytes() == cv0 and ic.tobytes() == ic0, "INTENT(IN) cfg / icfg modified"
        return before, {k: buf[k] for k in KOE_INOUT}

    def cover_cosmo(self, arrays, opts, clc_diag=0.5, q_crit=1.6):
        self.satpres(opts["itype_satpres"])
        ie, ke = arrays["t"].shape
        return self._run(self.lib.oracle_cover_cosmo,
                         (ie, ke, opts["istartrad"], opts["iendparrad"], opts["kstart"]),
                         COSMO_IN, COSMO_INOUT, COSMO_INT, arrays, scal_mid=(clc_diag, q_crit))

    def simple(self, arrays, opts, zcldlim):
        n, L = arrays["qc"].shape
        return self._run(self.lib.oracle_cloud_cover_simple,
                         (n, L, opts["inwp_cldcover"], opts["kidia"], opts["kfdia"], opts["kstart"], zcldlim),
                         SIMPLE_IN, SIMPLE_INOUT, set(), arrays)
