"""ctypes binding to the compiled ICON Tiedtke-Bechtold oracle (liboracle.so).

Every call works on fresh Fortran-ordered COPIES; INTENT(IN) arrays are checked
unchanged after the call (ForTress protocol, CLAUDE.md RULE 6).
"""
import ctypes as C

import numpy as np

_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")

STATE_R = ["rg", "rd", "rv", "rcpd", "retv", "rkappa", "rlvtt", "rlstt", "rlmlt", "rtt", "r2es",
           "r3les", "r3ies", "r4les", "r4ies", "r5les", "r5ies", "r5alvcp", "r5alscp", "ralvdcp",
           "ralsdcp", "ralfdcp", "rtwat", "rtice", "rticecu", "rtwat_rtice_r", "rtwat_rticecu_r",
           "tau", "mfcfl", "tau0", "rhebc_land", "rhebc_ocean", "rhebc_land_trop",
           "rhebc_ocean_trop", "texc", "qexc", "rcucov", "rcucov_trop", "entrorg", "detrpen",
           "entstpc1", "entstpc2", "rdepths", "eiscrit", "rprcon", "entrdd", "rmfdeps",
           "rmfdeps_ocean", "rmfcmax", "rmfcmin", "rmflic", "rmflia", "rmflmax", "rmfdef",
           "rcpecons", "rtaumel", "entshalp", "ruvper", "tune_grzdc_offset"]
FOE = ["foealfa", "foeewm", "foedem", "foeldcpm", "foealfcu", "foeewmcu", "foedemcu",
       "foeldcpmcu", "foelhmcu", "foedelta", "foeldcp", "foeewl", "foeewi"]

FOE_V = ("foedelta", "foeldcp", "foeles_v", "foeies_v", "foeewm_v", "foeewmcu_v")
LIGHTNING_ARGS = {
    "lpi": ("ktype", "ztu", "zlu", "zkineu", "zmflxs", "zten", "pap", "zdgeoh", "land"),
    "mlpi": ("lpi", "zten", "zqen", "pap", "paph"),
    "lfd": ("ktype", "ztu", "zlu", "kcbot", "zcape", "zmflxs", "zten", "pap", "zdgeoh", "zgeoh", "land"),
}
LIGHTNING_OUT = {"lpi": ("lpi",), "mlpi": ("koi", "mlpi"), "lfd": ("lfd",)}
_INT_LIGHTNING = {"ktype", "kcbot", "land"}

# oracle_cumastrn argument list after the 7 scalars: (name, kind, shape, intent)
# kind i = int32, d = float64; shape c = (klon,), l = (klon,klev), h = (klon,klev+1)
CU_ARGS = [
    ("ildland", "i", "c", "in"), ("ildlake", "i", "c", "in"), ("k950", "i", "c", "in"),
    ("k650", "i", "c", "in"), ("k700", "i", "c", "in"), ("trop_mask", "d", "c", "in"),
    ("mtnmask", "d", "c", "in"), ("pten", "d", "l", "inout"), ("pqen", "d", "l", "inout"),
    ("puen", "d", "l", "in"), ("pven", "d", "l", "in"), ("plitot", "d", "l", "in"),
    ("pvervel", "d", "l", "in"), ("plen", "d", "l", "in"), ("pien", "d", "l", "in"),
    ("shfl_s", "d", "c", "in"), ("qhfl_s", "d", "c", "in"), ("pqhfl", "d", "h", "in"),
    ("pahfs", "d", "h", "in"), ("pap", "d", "l", "in"), ("paph", "d", "h", "in"),
    ("pgeo", "d", "l", "in"), ("pgeoh", "d", "h", "in"), ("zdph", "d", "l", "in"),
    ("zdgeoh", "d", "l", "in"), ("pcloudnum", "d", "c", "in"), ("ptenta", "d", "l", "in"),
    ("ptenqa", "d", "l", "in"), ("ildshcv", "i", "c", "in"), ("fac_entrorg", "d", "c", "in"),
    ("fac_rmfdeps", "d", "c", "in"), ("temp_s", "d", "c", "in"), ("cell_area", "d", "c", "in"),
    ("iseed", "i", "c", "in"),
    ("ptent", "d", "l", "inout"), ("ptenq", "d", "l", "inout"), ("ptenu", "d", "l", "out"),
    ("ptenv", "d", "l", "out"), ("ptenrhoq", "d", "l", "out"), ("ptenrhol", "d", "l", "out"),
    ("ptenrhoi", "d", "l", "out"), ("ptenrhor", "d", "l", "out"), ("ptenrhos", "d", "l", "out"),
    ("ildcum", "i", "c", "out"), ("ktype", "i", "c", "out"), ("kcbot", "i", "c", "out"),
    ("kctop", "i", "c", "out"), ("pmfu", "d", "l", "out"), ("pmfd", "d", "l", "out"),
    ("pmfude_rate", "d", "l", "out"), ("pmfdde_rate", "d", "l", "out"), ("ptu", "d", "l", "out"),
    ("pqu", "d", "l", "out"), ("plu", "d", "l", "out"), ("pcore", "d", "l", "out"),
    ("pmflxr", "d", "h", "out"), ("pmflxs", "d", "h", "out"), ("prain", "d", "c", "out"),
    ("pdtke_con", "d", "h", "out"), ("pcape", "d", "c", "out"), ("pvddraf", "d", "c", "out"),
    ("lpi", "d", "c", "out"), ("mlpi", "d", "c", "out"), ("koi", "d", "c", "out"),
    ("lfd", "d", "c", "out"), ("peis", "d", "c", "out"), ("mf_bulk", "d", "c", "out"),
    ("mf_perturb", "d", "c", "out"), ("mf_num", "d", "c", "out"),
]


class Oracle:
    def __init__(self, libpath):
        L = self.lib = C.CDLL(str(libpath))
        L.oracle_wp_ok.restype = _I
        if L.oracle_wp_ok() != 1:
            raise RuntimeError("oracle wp is not c_double")
        L.oracle_init.argtypes = [_I, _D, _I, _PD, _PD]
        L.oracle_get_state.argtypes = [_PD, _PI]
        L.oracle_foe.argtypes = [_I, _PD, _PD]
        L.oracle_satur.argtypes = [_I] * 4 + [_PD] * 4
        L.oracle_cuadjtq.argtypes = [_I] * 4 + [_PD] * 3 + [_PI]
        L.oracle_cuinin_cubasen.argtypes = ([_I] * 3 + [_PI] * 2 + [_PD] * 2 + [_PD] * 11
                                            + [_PI] * 2 + [_PD] * 12 + [_PD] * 5 + [_PD]
                                            + [_PI] * 5 + [_PD])
        L.oracle_cumastrn.argtypes = ([_I] * 3 + [_D] + [_I] * 3
                                      + [_PI if k == "i" else _PD for _, k, _, _ in CU_ARGS])

    def set_dump(self, path):
        """Stage-dump directory of an instrumented library ('' = off)."""
        b = str(path).encode()
        self.lib.oracle_set_dump.argtypes = [C.c_char_p, C.c_int]
        self.lib.oracle_set_dump(b, len(b))

    def init(self, mode, rsltn, pmean, consts=None):
        c = np.zeros(10, order="F") if consts is None else np.array(consts, np.float64, order="F")
        pm = np.array(pmean, np.float64, order="F")
        self.lib.oracle_init(mode, rsltn, pm.size, pm, c)
        r = np.zeros(64, order="F"); ii = np.zeros(8, np.int32, order="F")
        self.lib.oracle_get_state(r, ii)
        st = dict(zip(STATE_R, r.tolist()))
        st["kcon1"], st["kcon2"] = int(ii[0]), int(ii[1])
        return st

    def foe(self, t):
        t = np.array(t, np.float64, order="F")
        out = np.zeros((t.size, len(FOE)), order="F")
        self.lib.oracle_foe(t.size, t, out)
        return {k: out[:, i].copy() for i, k in enumerate(FOE)}

    def foe_v(self, t):
        t = np.array(t, np.float64, order="F")
        out = np.empty((t.size, len(FOE_V)), order="F")
        self.lib.oracle_foe_v.argtypes = [_I, _PD, _PD]
        self.lib.oracle_foe_v(t.size, t, out)
        return {name: out[:, i].copy() for i, name in enumerate(FOE_V)}

    def lightning(self, stage, inputs):
        n, k = inputs["zten"].shape
        keys = LIGHTNING_ARGS[stage]
        call = getattr(self.lib, f"oracle_{stage}")
        call.argtypes = [_I, _I] + [_PI if key in _INT_LIGHTNING else _PD for key in keys]
        call.argtypes += [_PD] * len(LIGHTNING_OUT[stage])
        args = [np.array(inputs[key], np.int32 if key in _INT_LIGHTNING else np.float64,
                         order="F", copy=True) for key in keys]
        outputs = {key: np.empty(n) for key in LIGHTNING_OUT[stage]}
        call(n, k, *args, *outputs.values())
        for key, a in zip(keys, args):
            assert np.array_equal(a, inputs[key]), f"INTENT(IN) {key} modified"
        return outputs

    def satur(self, p, t, q, ktdia=1, kflag=1):
        p, t, q = (np.array(a, np.float64, order="F") for a in (p, t, q))
        qsat = q.copy(order="F")          # cumastrn pre-fills PQSEN = PQEN (mo_cumaster.f90:607)
        self.lib.oracle_satur(t.shape[0], t.shape[1], ktdia, kflag, p, t, q, qsat)
        return qsat

    def cuadjtq(self, kk, kcall, psp, t, q, flag):
        t, q = np.array(t, np.float64, order="F"), np.array(q, np.float64, order="F")
        psp = np.array(psp, np.float64, order="F")
        fl = np.array(flag, np.int32, order="F")
        self.lib.oracle_cuadjtq(t.shape[0], t.shape[1], kk, kcall, psp, t, q, fl)
        return t, q

    def cuinin_cubasen(self, fx, pqsen):
        """CUININ + CUBASEN with CUMASTRN's initial values (mo_cumaster.f90:620-703)."""
        klon, klev = fx["pten"].shape
        F = lambda a, dt=np.float64: np.array(a, dt, order="F", copy=True)  # noqa: E731
        ins = {k: F(fx[k]) for k in ("mtnmask", "fac_entrorg", "pten", "pqen", "puen", "pven",
                                     "pvervel", "pgeo", "paph", "pgeoh", "pqhfl", "pahfs")}
        ins["pqsen"] = F(pqsen)
        il = {k: F(fx[k], np.int32) for k in ("ildland", "ildlake")}
        z2 = lambda: np.zeros((klon, klev), order="F")  # noqa: E731
        o = {k: z2() for k in ("ptenh", "pqenh", "pqsenh", "ptu0", "pqu0", "ptd", "pqd", "puu0",
                               "pvu0", "pud", "pvd", "plu0", "ptu", "pqu", "plu", "puu", "pvu")}
        o["pwubase"], o["pcape"] = np.zeros(klon, order="F"), np.zeros(klon, order="F")
        i = {"klwmin": np.zeros(klon, np.int32, order="F"),
             "klab0": np.zeros((klon, klev), np.int32, order="F"),
             "klab": np.zeros((klon, klev), np.int32, order="F"),
             "ildcum": np.zeros(klon, np.int32, order="F"), "kcbot": np.zeros(klon, np.int32, order="F"),
             "kctop": np.full(klon, klev, np.int32, order="F"), "kdpl": np.zeros(klon, np.int32, order="F")}
        before = {k: v.copy(order="F") for k, v in ins.items()}
        self.lib.oracle_cuinin_cubasen(
            klon, klev, fx["ktdia"], il["ildland"], il["ildlake"], ins["mtnmask"], ins["fac_entrorg"],
            *[ins[k] for k in ("pten", "pqen", "pqsen", "puen", "pven", "pvervel", "pgeo", "paph",
                               "pgeoh", "pqhfl", "pahfs")],
            i["klwmin"], i["klab0"],
            *[o[k] for k in ("ptenh", "pqenh", "pqsenh", "ptu0", "pqu0", "ptd", "pqd", "puu0",
                             "pvu0", "pud", "pvd", "plu0", "ptu", "pqu", "plu", "puu", "pvu")],
            o["pwubase"], i["klab"], i["ildcum"], i["kcbot"], i["kctop"], i["kdpl"], o["pcape"])
        for k in ins:
            assert np.array_equal(ins[k], before[k]), f"INTENT(IN) {k} modified"
        return {**o, **i}

    def cumastrn(self, fx, ptsphy, l_lpi=False, l_lfd=False, ltke=True, init=None):
        """Arrays labelled 'out' in CU_ARGS (some are persistent Fortran INOUT fields):
        start value from ``fx`` if present, else ``init``, else zeros (vote F4)."""
        klon, klev = fx["pten"].shape
        shp = {"c": (klon,), "l": (klon, klev), "h": (klon, klev + 1)}
        buf = {}
        for name, kind, s, intent in CU_ARGS:
            dt = np.int32 if kind == "i" else np.float64
            if intent != "out":
                buf[name] = np.array(fx[name], dt, order="F", copy=True)
            elif name in fx:
                buf[name] = np.array(fx[name], dt, order="F", copy=True)
            elif init and name in init:
                buf[name] = np.array(init[name], dt, order="F", copy=True)
            else:
                buf[name] = np.zeros(shp[s], dt, order="F")
            assert buf[name].shape == shp[s], name
        before = {k: v.copy(order="F") for k, v in buf.items()}
        self.lib.oracle_cumastrn(klon, klev, fx["ktdia"], ptsphy, int(l_lpi), int(l_lfd), int(ltke),
                                 *[buf[n] for n, *_ in CU_ARGS])
        for name, _, _, intent in CU_ARGS:
            if intent == "in":
                assert np.array_equal(buf[name], before[name], equal_nan=True), f"INTENT(IN) {name} modified"
        return before, {n: buf[n] for n, _, _, it in CU_ARGS if it != "in"}
