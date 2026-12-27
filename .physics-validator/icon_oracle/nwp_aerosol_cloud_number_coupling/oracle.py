"""ctypes binding to the compiled ICON aerosol / cloud-droplet-number oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES of the caller's arrays; INTENT(IN) inputs are
checked unchanged after the call, INOUT buffers are read back (ForTress oracle protocol,
CLAUDE.md RULE 6).  Index arguments are ICON's 1-based inclusive indices.

ENTRIES gives, per oracle_wrapper.f90 entry, the arguments in Fortran order as
``name:kind[:shape]``: kind ``i`` / ``d`` = integer / double by value, ``in`` / ``ini`` = double /
integer array the routine must not change, ``io`` / ``ioi`` = array read back after the call.
``shape`` is checked against the scalar arguments before the call (a wrong shape would be a
memory overrun, not an error)."""
import ctypes as C

import numpy as np

ENTRIES = {
    "info": "info:ioi:3",
    "lookupcreate": "nn4:ioi:4 x1:io:3 x2:io:5 x3:io:8 x4:io:11 d4:io:8 tab4:io:3,5,8,11 "
                    "nn2:ioi:2 y1:io:8 y2:io:11 d2:io:4 tab2:io:8,11",
    "create2d": "lsigs:d r2:d nn2:ioi:2 y1:io:8 y2:io:11 d2:io:4 tab2:io:8,11",
    "interp4d": "n:i r2:in:n lsigs:in:n ncn:in:n wcb:in:n nccn:io:n",
    "interp2d": "n:i mode:i lsigs:d r2:d ncn:in:n wcb:in:n nccn:io:n",
    "specccn_simple": "ie:i istart:i iend:i ncn:in:ie cloud_num:io:ie",
    "specccn_cams": "ie:i ke:i istart:i iend:i kend:i ncn:in:ie,ke,11 w:in:ie,ke+1 qc:in:ie,ke "
                    "rho:in:ie,ke hhl:in:ie,ke+1 qnc:io:ie,ke cloud_num:io:ie",
    "ncn_tegen": "ie:i ke:i istart:i iend:i kstart:i kend:i hhl:in:ie,ke+1 aer_ss:in:ie aer_so4:in:ie "
                 "aer_org:in:ie aer_dust:in:ie ncn:io:ie,ke",
    "cdnc": "ie:i nlev:i istart:i iend:i pres_sfc:in:ie pres:in:ie,nlev acdnc:io:ie,nlev "
            "cloud_num:io:ie kc_inv:ini:ie eis:in:ie tune_sc_eis:d",
    "init_cloud_num_cdnc": "icpl_aero_gscp:i icpl_aero_conv:i form:i ie:i ke:i istart:i iend:i kend:i "
                           "w:in:ie,ke+1 qc:in:ie,ke rho:in:ie,ke hhl:in:ie,ke+1 cdnc:io:ie,ke "
                           "cloud_num:io:ie ncn:in:ie,ke,11 aer_ss:in:ie aer_so4:in:ie aer_org:in:ie "
                           "aer_dust:in:ie",
    "update_cloud_num": "ie:i ke:i istart:i iend:i kend:i hhl:in:ie,ke+1 aer_ss:in:ie aer_so4:in:ie "
                        "aer_org:in:ie aer_dust:in:ie cloud_num:io:ie",
    "calc_cloud_num_cdnc": "icpl_aero_gscp:i ie:i ke:i istart:i iend:i kend:i pres_sfc:in:ie pres:in:ie,ke "
                           "w:in:ie,ke+1 qc:in:ie,ke rho:in:ie,ke hhl:in:ie,ke+1 kc_inv:ini:ie eis:in:ie "
                           "tune_sc_eis:d cdnc:io:ie,ke cloud_num:io:ie ncn:in:ie,ke,11",
    "cooper": "n:i t:in:n znin:io:n",
    "demott": "n:i t:in:n aerncn:in:n znin:io:n",
    "dust": "n:i hhl:in:n hhl1:in:n aer_dust:in:n ncn_dust:io:n",
    "inas_dust": "ie:i ke:i istart:i iend:i kstart:i kend:i rho:in:ie,ke ndusta:in:ie,ke ndustb:in:ie,ke "
                 "ndustc:in:ie,ke aod:in:ie ndust:io:ie,ke sdust:io:ie,ke aod_crit:d",
}
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
_CT = {"i": C.c_int, "d": C.c_double, "in": _PD, "io": _PD, "ini": _PI, "ioi": _PI}


class Oracle:
    def __init__(self, libpath):
        self.lib = C.CDLL(str(libpath))
        self.spec = {}
        for name, s in ENTRIES.items():
            self.spec[name] = [(a.split(":") + [None])[:3] for a in s.split()]
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, [_CT[kind] for _, kind, _ in self.spec[name]]
        info = self.call("info", info=np.zeros(3, np.int32))[1]["info"]
        if info.tolist() != [1, 11, 1]:
            raise RuntimeError(f"oracle_info = {info.tolist()}, expected [1, 11, 1] (wp double, n_camsaermr, i4 int)")

    def call(self, name, **kw):
        """Returns (inputs, outputs): every argument as passed in, and the ``io`` arrays after the call."""
        spec = self.spec[name]
        if set(kw) != {a for a, _, _ in spec}:
            raise TypeError(f"{name}: arguments {sorted(kw)} do not match {[a for a, _, _ in spec]}")
        scal = {a: int(kw[a]) for a, kind, _ in spec if kind == "i"}
        args, buf, before = [], {}, {}
        for a, kind, shape in spec:
            if kind in ("i", "d"):
                args.append(int(kw[a]) if kind == "i" else float(kw[a]))
                before[a] = np.asarray(args[-1])
                continue
            buf[a] = np.array(kw[a], dtype=np.int32 if kind.endswith("i") else np.float64, order="F", copy=True)
            want = tuple(eval(d, {}, scal) for d in shape.split(","))  # noqa: S307 (own spec strings)
            if buf[a].shape != want:
                raise ValueError(f"{name}: {a} has shape {buf[a].shape}, the routine declares {want}")
            before[a] = buf[a].copy(order="F")
            args.append(buf[a])
        getattr(self.lib, "oracle_" + name)(*args)
        for a, kind, _ in spec:
            if kind in ("in", "ini") and buf[a].tobytes() != before[a].tobytes():
                raise AssertionError(f"{name}: INTENT(IN) {a} modified")
        return before, {a: buf[a] for a, kind, _ in spec if kind in ("io", "ioi")}
