"""ctypes binding to the compiled ICON AES muphys graupel oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES of the caller's arrays: the
INTENT(IN) inputs are captured unchanged and the OUT/INOUT values are read back
after the call (ForTress oracle protocol, CLAUDE.md RULE 6).
"""
import ctypes as C

import numpy as np

_D, _I = C.c_double, C.c_int
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")

# mo_aes_graupel.f90 graupel_run argument roles (C argument order after the scalars)
G_IN_2D = ["dz", "p", "rho"]
G_INOUT_2D = ["t", "qv", "qc", "qi", "qr", "qs", "qg", "pflx"]
G_IN_1D = ["qnc"]
G_INOUT_1D = ["prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp", "pre_gsp"]
G_ARRAYS = ["dz", "t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qg", "qnc",
            "prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp", "pflx", "pre_gsp"]
S_ARRAYS = ["te", "qve", "qce", "qre", "qti", "rho"]
M_IN = ["dz", "rho", "pf", "ta", "qv", "qc", "qi", "qr", "qs", "qg"]
M_OUT_2D = ["tend_ta", "tend_qv", "tend_qc", "tend_qi", "tend_qr", "tend_qs", "tend_qg"]
M_OUT_1D = ["pr_rain", "pr_ice", "pr_snow", "pr_grpl", "pr_eflx"]

AES_CLOUD_NUM = 50.0e6   # mo_cloud_mig.f90:21 cloud_num, the qnc cloud_mig passes


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        self.lib.oracle_wp_ok.restype = _I
        if self.lib.oracle_wp_ok() != 1:
            raise RuntimeError("oracle wp is not c_double")
        self.lib.oracle_graupel.restype = None
        self.lib.oracle_graupel.argtypes = [_I] * 5 + [_D] * 2 + [_P] * len(G_ARRAYS)
        self.lib.oracle_satad.argtypes = [_I] * 6 + [_P] * len(S_ARRAYS)
        self.lib.oracle_cloud_mig.argtypes = ([_I] * 4 + [_D] * 2 + [_P] * len(M_IN)
                                              + [_P] * (len(M_OUT_2D) + len(M_OUT_1D)))

    @staticmethod
    def _copy(arrays, names):
        return {k: np.array(arrays[k], dtype=np.float64, order="F", copy=True) for k in names}

    def graupel(self, arrays, ivstart, ivend, kstart, dt, cia):
        """arrays: G_ARRAYS, (nvec, ke) / (nvec,); 1-based ivstart/ivend/kstart as ICON.
        Returns (inputs_copy, outputs)."""
        nvec, ke = arrays["t"].shape
        buf = self._copy(arrays, G_ARRAYS)
        for k in G_IN_2D + G_INOUT_2D:
            assert buf[k].shape == (nvec, ke), k
        for k in G_IN_1D + G_INOUT_1D:
            assert buf[k].shape == (nvec,), k
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_graupel(nvec, ke, ivstart, ivend, kstart, dt, cia, *[buf[k] for k in G_ARRAYS])
        for k in G_IN_2D + G_IN_1D:
            assert np.array_equal(buf[k], before[k], equal_nan=True), f"INTENT(IN) {k} modified"
        return before, {k: buf[k] for k in G_INOUT_2D + G_INOUT_1D}

    def satad(self, arrays, ilo, iup, klo, kup):
        nvec, ke = arrays["te"].shape
        buf = self._copy(arrays, S_ARRAYS)
        self.lib.oracle_satad(nvec, ke, ilo, iup, klo, kup, *[buf[k] for k in S_ARRAYS])
        return {k: buf[k] for k in ("te", "qve", "qce")}

    def cloud_mig(self, arrays, jcs, jce, pdtime, cia):
        nvec, ke = arrays["ta"].shape
        buf = self._copy(arrays, M_IN)
        before = {k: v.copy(order="F") for k, v in buf.items()}
        out = {k: np.zeros((nvec, ke), order="F") for k in M_OUT_2D}
        out.update({k: np.zeros(nvec, order="F") for k in M_OUT_1D})
        self.lib.oracle_cloud_mig(nvec, ke, jcs, jce, pdtime, cia, *[buf[k] for k in M_IN],
                                  *[out[k] for k in M_OUT_2D + M_OUT_1D])
        for k in M_IN:
            assert np.array_equal(buf[k], before[k], equal_nan=True), f"INTENT(IN) {k} modified"
        return out

    def thermo(self, name, *arrays, nout=1):
        """Apply one of the elementwise AES thermodynamic oracle entry points."""
        shape = arrays[0].shape
        buf = [np.array(a, dtype=np.float64, order="F", copy=True) for a in arrays]
        for a in buf:
            assert a.shape == shape
        out = [np.empty(shape, order="F") for _ in range(nout)]
        fn = getattr(self.lib, f"oracle_{name}")
        fn.argtypes = [_I] + [_P] * (len(buf) + nout)
        fn.restype = None
        fn(buf[0].size, *buf, *out)
        for original, received in zip(arrays, buf):
            assert np.array_equal(original, received, equal_nan=True), f"INTENT(IN) modified by {name}"
        return out[0] if nout == 1 else tuple(out)
