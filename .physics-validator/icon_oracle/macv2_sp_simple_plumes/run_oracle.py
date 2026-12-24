"""Run the compiled ICON MACv2-SP simple-plume oracle (RULES.md).

    python run_oracle.py fixtures <liboracle.so> <outdir> <table> <MACv2.0-SP_v1.nc> <rrtmgp-gas-sw-g112.nc>
    python run_oracle.py aborts   <liboracle.so> <out.txt> <MACv2.0-SP_v1.nc>
    python run_oracle.py compare  <dirA> <dirB>              # bitwise, every array of every file
    python run_oracle.py coverage <gcov dir> <scheme json> <out.txt>
    python run_oracle.py sites    <objdump -dr text> <out.txt>

``fixtures`` writes <outdir>/<table>.npz (one process per table, so ICON's lazy NWP setup is
taken): ``par_*`` the parameter table, ``in_*`` the inputs, ``out_*`` what compiled ICON returned.
Array orientation is in RULES.md ("Bank layout").
"""
import ctypes
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures as fx  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NP, NF = fx.NPLUMES, fx.NFEATURES


def ptr(a):
    assert a.flags.f_contiguous and a.dtype == np.float64
    return a.ctypes.data_as(P)


def idate(d):
    return (I * 4)(*d)


def padded(active, fill=np.nan):
    """(ncol, ...) -> Fortran-ordered (nproma, ...); the unused columns hold `fill`."""
    out = np.full((fx.PAD[0] + active.shape[0] + fx.PAD[1],) + active.shape[1:], fill, order="F")
    out[fx.PAD[0]:fx.PAD[0] + active.shape[0]] = active
    return out


def outbuf(*shape):
    return np.full(shape, fx.SENTINEL, order="F")


def check_pad(buf, ncol, what, fill=None):
    """The unused columns of a buffer still hold their prefill."""
    pad = np.concatenate([buf[:fx.PAD[0]].ravel(), buf[fx.PAD[0] + ncol:].ravel()])
    if not (pad == (fx.SENTINEL if fill is None else fill)).all():
        raise SystemExit(f"{what}: ICON wrote outside jcs:jce")


def active(buf, ncol, what):
    """The active columns of an output; the unused columns must be untouched."""
    check_pad(buf, ncol, what)
    return np.ascontiguousarray(buf[fx.PAD[0]:fx.PAD[0] + ncol])


def load(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    info = (I * 6)()
    lib.oracle_info(info)
    if list(info)[:5] != [64, 64, NP, NF, fx.NTIMES]:       # the oracle is the wp = rp = 64 bit build
        raise SystemExit(f"unexpected build: wp bits, rp bits, nplumes, nfeatures, ntimes, nyears = {list(info)}")
    return lib, list(info)


def put_table(lib, table, nyears):
    for k in fx.TABLE_VARS:
        a = np.asfortranarray(table[k], dtype=np.float64)       # Fortran order = the file's data order
        dims = (I * 3)(*(list(a.shape) + [1, 1])[:3])
        lib.oracle_put_var(ctypes.c_char_p(k.encode()), I(len(k)), I(a.ndim), dims, I(a.size), ptr(a))
    lib.oracle_put_dim_years(I(nyears))


class Case:
    """One parameter table on the common geometry: thin calls into the oracle, padding handled."""

    def __init__(self, lib, table, name="real"):
        self.lib = lib
        g = fx.geometry(table, name)
        self.g, self.ncol = g, g["lon"].size
        self.nproma = self.ncol + sum(fx.PAD)
        self.jcs, self.jce = fx.PAD[0] + 1, fx.PAD[0] + self.ncol
        self.pad = {k: padded(v) for k, v in g.items()}
        self.dims = (I(self.nproma), I(fx.NLEV), I(self.jcs), I(self.jce))

    def nwp_time_weight(self, d):
        tw, tb = outbuf(NF, NP), outbuf(NF, NP)
        self.lib.oracle_nwp_time_weight(idate(d), ptr(tw), ptr(tb))
        return np.ascontiguousarray(tw), np.ascontiguousarray(tb)

    def aes_time_weight(self, year_fr):
        tw, tb = outbuf(NF, NP), outbuf(NF, NP)
        self.lib.oracle_aes_time_weight(D(year_fr), ptr(tw), ptr(tb))
        return np.ascontiguousarray(tw), np.ascontiguousarray(tb)

    def nwp_plume(self, tw, tb, with_dn=1, jce=None):
        p = self.pad
        aod, dn = outbuf(self.nproma, fx.NLEV, NP), outbuf(self.nproma)
        dims = self.dims if jce is None else (I(self.nproma), I(fx.NLEV), I(self.jcs), I(jce))
        self.lib.oracle_nwp_plume(*dims, ptr(np.asfortranarray(tw)), ptr(np.asfortranarray(tb)), ptr(p["z"]),
                                  ptr(p["dz"]), ptr(p["oro"]), ptr(p["lon"]), ptr(p["lat"]), I(with_dn),
                                  ptr(aod), ptr(dn))
        check_pad(aod, self.ncol, "nwp_plume aod_550")
        check_pad(dn, self.ncol, "nwp_plume dNovrN")
        return aod, dn

    def nwp_wavelength(self, lam, aod_550_padded):
        o = [outbuf(self.nproma, fx.NLEV) for _ in range(3)]
        self.lib.oracle_nwp_wavelength(*self.dims, D(lam), ptr(aod_550_padded), *map(ptr, o))
        return [active(a, self.ncol, "nwp_wavelength") for a in o]

    def optics(self, bg):
        return [padded(a, fx.SENTINEL) for a in bg]

    def nwp_add(self, d, wv1, wv2, bg):
        p, o = self.pad, self.optics(bg)
        self.lib.oracle_nwp_add(*self.dims, I(wv1.size), idate(d), ptr(p["lon_rad"]), ptr(p["lat_rad"]),
                                ptr(p["zf"]), ptr(p["dz_td"]), ptr(p["oro"]), ptr(wv1), ptr(wv2), *map(ptr, o))
        return [active(a, self.ncol, "nwp_add") for a in o]

    def nwp_cloud_num(self, d_local, d_ref):
        p, fac = self.pad, outbuf(self.nproma)
        self.lib.oracle_nwp_cloud_num(*self.dims, idate(d_ref), idate(d_local), ptr(p["lon_rad"]),
                                      ptr(p["lat_rad"]), ptr(p["zf"]), ptr(p["dz_td"]), ptr(p["oro"]), ptr(fac))
        return active(fac, self.ncol, "nwp_cloud_num")

    def aes_precalc(self, f, lon=None):
        p = self.pad
        self.lib.oracle_aes_precalc(I(self.nproma), I(self.jcs), I(self.jce),
                                    ptr(p["lon"] if lon is None else lon), ptr(p["lat"]), *map(ptr, f))
        for a in f:
            check_pad(a, self.ncol, "aes_precalc f1..f4", fx.AES_F_INIT)

    def aes_profile(self, lam, year_fr, f):
        p = self.pad
        dn, o = outbuf(self.nproma), [outbuf(self.nproma, fx.NLEV) for _ in range(3)]
        self.lib.oracle_aes_profile(*self.dims, D(lam), ptr(p["oro"]), D(year_fr), *map(ptr, f), ptr(p["z"]),
                                    ptr(p["dz"]), ptr(dn), *map(ptr, o))
        return active(dn, self.ncol, "aes_profile"), [active(a, self.ncol, "aes_profile") for a in o]

    def aes_add(self, d, wv1, wv2, bg, f, with_x=1):
        p, o = self.pad, self.optics(bg)
        x, tw, tb = outbuf(self.nproma), outbuf(NF, NP), outbuf(NF, NP)
        self.lib.oracle_aes_add(*self.dims, I(wv1.size), idate(d), ptr(p["lon_rad"]), ptr(p["lat_rad"]),
                                ptr(p["zf"]), ptr(p["dz_td"]), ptr(p["oro"]), ptr(wv1), ptr(wv2), *map(ptr, o),
                                I(with_x), ptr(x), *map(ptr, f), ptr(tw), ptr(tb))
        for a in f:
            check_pad(a, self.ncol, "aes_add f1..f4", fx.AES_F_INIT)
        return ([active(a, self.ncol, "aes_add") for a in o], active(x, self.ncol, "aes_add x_cdnc"),
                np.ascontiguousarray(tw), np.ascontiguousarray(tb))

    def new_f(self):
        return [np.full((self.nproma, NP), fx.AES_F_INIT, order="F") for _ in range(4)]

    def f_active(self, f):
        """Active columns of f1..f4: all written, and nothing written outside jcs:jce."""
        out = []
        for a in f:
            act = a[fx.PAD[0]:fx.PAD[0] + self.ncol]
            pad = np.concatenate([a[:fx.PAD[0]].ravel(), a[fx.PAD[0] + self.ncol:].ravel()])
            if not (pad == fx.AES_F_INIT).all() or (act == fx.AES_F_INIT).any():
                raise SystemExit("AES f1..f4: written outside jcs:jce or an active entry left at its initial value")
            out.append(np.ascontiguousarray(act))
        return out


def same(a, b):
    return all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b, strict=True))


def run_cloud_num(case, name, out, notes):
    pairs = fx.CLOUD_NUM_PAIRS[name]
    out["cloud_num_fac"] = np.stack([case.nwp_cloud_num(loc, ref) for loc, ref in pairs])
    fac = out["cloud_num_fac"]
    notes.append(f"cloud_num_fac min {fac.min():.6g} max {fac.max():.6g}; values at the lower clamp 0.1: "
                 f"{int((fac == 0.1).sum())}, at the upper clamp 3: {int((fac == 3.0).sum())}, of {fac.size}")
    return np.array(pairs, dtype=np.int32)


def run_table(lib, name, table, nyears, host_limits):
    case, out, notes = Case(lib, table, name), {}, []
    ins = {k: v for k, v in case.g.items()}
    ins["nyears"] = np.int32(nyears)
    put_table(lib, table, nyears)
    if name == "clamp":                       # cloud number only; ICON's lazy setup inside cloud_num_scaling_factor
        ins["cloud_num_pairs"] = run_cloud_num(case, name, out, notes)
        tws = [case.nwp_time_weight(d) for d in fx.CLAMP_KERNEL_DATES]
        dns = []
        for tw in tws:
            aod, dn = case.nwp_plume(*tw)
            aod = active(aod, case.ncol, "nwp_plume")          # not banked for this table, but checked
            if not np.isfinite(aod).all() or (aod == fx.SENTINEL).any():
                raise SystemExit("clamp table: non-finite or unwritten aod_550")
            dns.append(active(dn, case.ncol, "nwp_plume dNovrN"))
        out["nwp_dnovrn"] = np.stack(dns)
        ins["kernel_dates"] = np.array(fx.CLAMP_KERNEL_DATES, dtype=np.int32)
        fac, dn = out["cloud_num_fac"][:, 0], out["nwp_dnovrn"][:, 0]       # column 0: centre of plume 1
        # fac[2]: the floor of NWP :773 is the denominator (kernel dNovrN of 1851 over 1e-6), inside the limits
        if not (fac[0] == 3.0 and fac[1] == 0.1 and 0.1 < fac[2] < 3.0 and fac[2] == dn[2] / 1e-6
                and fac[3] == 0.1 and dn[1] < 1e-6 and 1e-7 < dn[2] < 3e-6):
            raise SystemExit(f"clamp table does not bind as designed: fac {fac.tolist()} dNovrN {dn.tolist()}")
        notes.append(f"centre of plume 1: kernel dNovrN 2005 / 1850 / 1851 = {dn[0]!r} / {dn[1]!r} / {dn[2]!r}; "
                     f"cloud_num_fac for (local, reference) = (2005, 1850) {fac[0]!r}, (1850, 2005) {fac[1]!r}, "
                     f"(1851, 1850) {fac[2]!r} [floor 1e-6 as denominator, inside the limits], (1850, 1850) {fac[3]!r} "
                     f"[1 without the floor]")
        return ins, out, notes

    wv1, wv2 = fx.bands(host_limits)
    bg = fx.background(case.ncol, fx.NLEV, wv1.size)
    ins.update(wv1=wv1, wv2=wv2, bg_aod=bg[0], bg_ssa=bg[1], bg_asy=bg[2], lambdas=fx.LAMBDAS,
               full_date=np.array(fx.FULL_DATE, dtype=np.int32),
               kernel_dates=np.array(fx.KERNEL_DATES, dtype=np.int32))

    # --- NWP interface (public).  "real": the first call, so ICON runs its own setup from inside it.
    if name != "real":
        lib.oracle_setup(I(1))
    out["nwp_add_aod"], out["nwp_add_ssa"], out["nwp_add_asy"] = case.nwp_add(fx.FULL_DATE, wv1, wv2, bg)
    if lib.oracle_nwp_nyears() != nyears:
        raise SystemExit("NWP module holds another number of years than the file")
    if not same(case.nwp_add(fx.NO_PLUME_DATE, wv1, wv2, bg), bg):
        raise SystemExit("NWP add changed the optics in 1850")
    notes.append(f"NWP add in 1850 returns the background unchanged (bitwise); largest year_weight(1850) of "
                 f"this table: {table['year_weight'][0].max()!r}")

    # --- NWP kernels
    d_nwp = fx.dates(name, "nwp")
    tws = [case.nwp_time_weight(d) for d in d_nwp]
    ins["dates_nwp"] = np.array(d_nwp, dtype=np.int32)
    out["nwp_time_weight"], out["nwp_time_weight_bg"] = (np.stack(a) for a in zip(*tws))
    aods, dns = [], []
    for d in fx.KERNEL_DATES:
        aod, dn = case.nwp_plume(*tws[d_nwp.index(d)])
        aods.append(aod)
        dns.append(active(dn, case.ncol, "nwp_plume dNovrN"))
    out["nwp_aod_550"] = np.stack([active(a, case.ncol, "nwp_plume") for a in aods])
    out["nwp_dnovrn"] = np.stack(dns)
    a = out["nwp_aod_550"]
    notes.append(f"NWP aod_550: {int((np.signbit(a) & (a == 0.0)).sum())} negative zeros and "
                 f"{int((a < 0.0).sum())} negative values among {a.size}; kernel dNovrN min "
                 f"{out['nwp_dnovrn'].min()!r} max {out['nwp_dnovrn'].max()!r}")
    aod, dn = case.nwp_plume(*tws[d_nwp.index(fx.FULL_DATE)], with_dn=0)
    if not same([aod], [aods[0]]):
        raise SystemExit("NWP plume without dNovrN: aod_550 differs")
    aod, dn = case.nwp_plume(*tws[0], jce=case.jcs - 1)
    if not ((aod == fx.SENTINEL).all() and (dn == fx.SENTINEL).all()):
        raise SystemExit("NWP plume with an empty column range wrote something")
    notes.append("NWP kernel: dNovrN absent gives the same aod_550; an empty column range writes nothing")
    wl = [case.nwp_wavelength(lam, aods[0]) for lam in fx.LAMBDAS]
    out["nwp_wl_aod"], out["nwp_wl_ssa"], out["nwp_wl_asy"] = (np.stack(a) for a in zip(*wl))
    ins["cloud_num_pairs"] = run_cloud_num(case, name, out, notes)
    if name == "switch":                      # the ratios lie at the designed distances from the floor and the limits
        got, want = out["cloud_num_fac"][:, 0], np.array(fx.SWITCH_CLOUD_NUM_FAC)
        if not np.allclose(got, want, rtol=1e-6, atol=0.0):
            raise SystemExit(f"switch table: cloud_num_fac at the centre of plume 1 {got.tolist()}, designed {want.tolist()}")
        notes.append(f"cloud_num_fac at the centre of plume 1 equals the designed values to "
                     f"{np.abs(got / want - 1.0).max():.1e} relative")

    # --- AES kernels (private) and interface (public)
    lib.oracle_setup(I(2))
    d_aes = fx.dates(name, "aes")
    yfr = [fx.year_fraction(d) for d in d_aes]
    tws = [case.aes_time_weight(y) for y in yfr]
    ins["dates_aes"], ins["aes_year_fr"] = np.array(d_aes, dtype=np.int32), np.array(yfr)
    out["aes_time_weight"], out["aes_time_weight_bg"] = (np.stack(a) for a in zip(*tws))
    notes.append(f"NWP and AES select bitwise equal time weights on "
                 f"{sum(same(a, b) for a, b in zip(tws, zip(out['nwp_time_weight'], out['nwp_time_weight_bg'])))} "
                 f"of the {len(d_aes)} common dates")
    one = [a[:, :, :1].copy() for a in bg]
    f, n = case.new_f(), 0
    for d, tw in zip(d_aes, tws):          # the interface's own year fraction selects the same weights
        if d[0] > 1850:
            got = case.aes_add(d, wv1[:1].copy(), wv2[:1].copy(), one, f)[2:]
            if not same(got, tw):
                raise SystemExit(f"AES interface and kernel time weights differ on {d}")
            n += 1
    notes.append(f"AES: the interface (its own year fraction) and the kernel (banked aes_year_fr) select "
                 f"bitwise equal time weights on {n} dates")

    f = case.new_f()
    case.aes_precalc(f)
    out.update(zip(("aes_f1", "aes_f2", "aes_f3", "aes_f4"), case.f_active(f)))
    notes.append(f"AES f3 == f1 and f4 == f2 bitwise: {same(f[2:], f[:2])}")
    kept = [a.copy() for a in f]
    case.aes_precalc(f, lon=padded(case.g["lon"] + 1.0))
    if not same(f, kept):
        raise SystemExit("AES precalc recomputed although f1(jcs,1) >= 0")
    notes.append("AES precalc on filled arrays with other longitudes leaves them unchanged (cache)")
    y0 = fx.year_fraction(fx.FULL_DATE)
    pr = [case.aes_profile(lam, y0, f) for lam in fx.LAMBDAS]
    out["aes_wl_aod"], out["aes_wl_ssa"], out["aes_wl_asy"] = (np.stack(a) for a in zip(*[p[1] for p in pr]))
    if not all(same([p[0]], [pr[0][0]]) for p in pr):
        raise SystemExit("AES dNovrN depends on the wavelength")
    out["aes_dnovrn"] = np.stack([case.aes_profile(550.0, fx.year_fraction(d), f)[0] for d in fx.KERNEL_DATES])
    if not same([out["aes_dnovrn"][0]], [pr[0][0]]):
        raise SystemExit("AES dNovrN not reproducible")
    for k, d in enumerate(fx.KERNEL_DATES):   # where both variants select the same weights the kernels are comparable
        if same(tws[d_aes.index(d)], (out["nwp_time_weight"][d_nwp.index(d)], out["nwp_time_weight_bg"][d_nwp.index(d)])):
            a, b = out["nwp_dnovrn"][k], out["aes_dnovrn"][k]
            notes.append(f"kernel date {d}: NWP and AES have the same time weights; their dNovrN is bitwise equal in "
                         f"{sum(x.tobytes() == y.tobytes() for x, y in zip(a, b))} of {a.size} columns, largest "
                         f"difference {np.abs(a - b).max()!r}")

    f = case.new_f()
    opt, x, _, _ = case.aes_add(fx.FULL_DATE, wv1, wv2, bg, f)
    out["aes_add_aod"], out["aes_add_ssa"], out["aes_add_asy"], out["aes_add_x_cdnc"] = *opt, x
    out.update(zip(("aes_add_f1", "aes_add_f2", "aes_add_f3", "aes_add_f4"), case.f_active(f)))
    opt2, x2, _, _ = case.aes_add(fx.FULL_DATE, wv1, wv2, bg, f, with_x=0)
    if not same(opt2, opt):
        raise SystemExit("AES add without x_cdnc (and with the cached f1..f4): optics differ")
    opt3, x3, _, _ = case.aes_add(fx.NO_PLUME_DATE, wv1, wv2, bg, case.new_f())
    if not same(opt3, bg) or not (x3 == fx.SENTINEL).all():
        raise SystemExit("AES add changed something in 1850")
    notes.append("AES add: x_cdnc absent and f1..f4 cached gives the same optics; in 1850 the optics are "
                 "unchanged and x_cdnc is NOT written (INTENT(OUT) left undefined by ICON)")
    return ins, out, notes


def fixtures_mode(lib_path, outdir, name, table_nc, bands_nc):
    import netCDF4

    lib, info = load(lib_path)
    real, nyears = fx.read_table(table_nc)
    if info[5] != nyears:
        raise SystemExit(f"the AES size PARAMETER nyears = {info[5]} is not the file's years dimension {nyears}")
    if not all(np.isfinite(v).all() and (k == "year_weight" or np.abs(v).max() < fx.FILL_LIMIT)
               for k, v in real.items()):
        raise SystemExit("the parameter file holds non-finite or fill values outside year_weight")
    nvalid = fx.valid_years(real)
    assert real["sig_lon_E"].shape == (NF, NP) and tuple(real["sig_lon_E"][:, 0]) == (13.0, 80.0)
    assert real["year_weight"].shape == (nyears, NP) and real["ann_cycle"].shape == (NF, fx.NTIMES, NP)
    with netCDF4.Dataset(bands_nc) as nc:
        host_limits = np.asarray(nc["bnd_limits_wavenumber"][:], dtype=np.float64)
    table = {"real": lambda t: t, "synthetic": fx.synthetic, "clamp": fx.clamp, "switch": fx.switch}[name](real)
    ins, out, notes = run_table(lib, name, table, nyears, host_limits)
    bad = [k for k, v in out.items()
           if not np.isfinite(v).all() or (v == fx.SENTINEL).any() or np.abs(v).max() >= fx.FILL_LIMIT]
    if bad:                                 # vote D5: no NaN, Inf, fill-value or unwritten result is banked
        raise SystemExit(f"table {name}: non-finite, fill or unwritten oracle outputs {bad}; no fixture written")
    ins["valid_years"] = np.int32(fx.valid_years(table))
    print(f"NOTE {name}: year_weight of ICON's file is data for {nvalid} years (1850-{1849 + nvalid}) and the "
          f"netCDF fill value for the other {nyears - nvalid}; this table has data for {int(ins['valid_years'])} years")
    arrs = {f"par_{k}": v for k, v in table.items()}
    arrs.update({f"in_{k}": np.asarray(v) for k, v in ins.items()})
    arrs.update({f"out_{k}": v for k, v in out.items()})
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"{name}.npz", **arrs)
    for n in notes:
        print(f"NOTE {name}: {n}")
    print(f"RESULT fixtures {name}: {len(out)} oracle arrays, {sum(v.size for v in out.values())} values, "
          f"build wp/rp bits {info[0]}/{info[1]}, nyears {nyears} written to {outdir / (name + '.npz')}")


def abort_child(lib_path, table_nc, name):
    lib, _ = load(lib_path)
    real, nyears = fx.read_table(table_nc)
    put_table(lib, real, nyears)
    lib.oracle_setup(I(1))
    lib.oracle_setup(I(2))
    case = Case(lib, real)
    entry, arg = fx.ABORTS[name]
    wv = np.array([14285.0])
    bg = fx.background(case.ncol, fx.NLEV, 1)
    print("CALLING", name, flush=True)
    if entry == "nwp_time_weight":
        case.nwp_time_weight(arg)
    elif entry == "nwp_add":
        case.nwp_add(arg, wv, wv, bg)
    elif entry == "nwp_cloud_num":
        case.nwp_cloud_num(arg, fx.FULL_DATE)
    elif entry == "aes_add":
        case.aes_add(arg, wv, wv, bg, case.new_f())
    elif entry == "aes_time_weight":
        case.aes_time_weight(arg)
    else:
        raise SystemExit(f"unknown entry {entry!r}")
    print("RETURNED", name, flush=True)


def aborts_mode(lib_path, out_txt, table_nc):
    """ICON stops the model for dates outside the table (vote D6): run each in its own process."""
    lines, ok = [], True
    for name in fx.ABORTS:
        r = subprocess.run([sys.executable, __file__, "abort", lib_path, table_nc, name],
                           capture_output=True, text=True)
        called, returned = f"CALLING {name}" in r.stdout, f"RETURNED {name}" in r.stdout
        want, status = fx.ABORT_EXPECT[name[:3]]            # ICON's own message and exit status, nothing else
        found = want in [ln.strip() for ln in r.stderr.splitlines()]
        good = called and not returned and found and r.returncode == status
        ok &= good
        if not good:
            print(f"UNEXPECTED {name}: stdout {r.stdout[-300:]!r} stderr {r.stderr[-1500:]!r}")
        lines.append(f"{name}: called={called} returned={returned} exit_status={r.returncode} "
                     f"message={want if found else None!r}")
    pathlib.Path(out_txt).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"RESULT aborts {'ALL STOPPED' if ok else 'UNEXPECTED'}: {len(lines)} cases")
    return ok


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    files, bad, n = sorted(a.glob("*.npz")), 0, 0
    if not sorted(fx.TABLES) == [f.stem for f in files] == sorted(f.stem for f in b.glob("*.npz")):
        print(f"RESULT compare FAILED: not the files of the {len(fx.TABLES)} tables ({a} vs {b})")
        return False
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            n += 1
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
            elif za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({n} arrays, {len(files)} files)")
    return bad == 0


def coverage_mode(gcov_dir, scheme_json, out_txt):
    """Unexecuted lines and never-taken branches (gcov -b -c) inside each routine of the scheme table."""
    rows = json.loads(pathlib.Path(scheme_json).read_text())["routines"]
    text = []
    for src in sorted({r["file"] for r in rows}):
        lines, cur = {}, None                      # line -> [count or None, source, [branch counts]]
        for raw in (pathlib.Path(gcov_dir) / (pathlib.Path(src).name + ".gcov")).read_text().splitlines():
            m = re.match(r"branch\s+\d+\s+(never executed|taken (\d+))", raw)
            if m and cur:
                lines[cur][2].append(int(m.group(2) or 0))
                continue
            m = re.match(r"\s*([^:\s]+):\s*(\d+):(.*)$", raw)
            if m and int(m.group(2)) > 0:
                cur = int(m.group(2))
                c = m.group(1)
                lines.setdefault(cur, [None, m.group(3), []])
                if c != "-":
                    lines[cur][0] = (lines[cur][0] or 0) + (0 if c[0] in "#=" else int(c.rstrip("*")))
        mine = sorted((r for r in rows if r["file"] == src), key=lambda r: r["line"])
        text.append(f"file {src}")
        for r, nxt in zip(mine, mine[1:] + [None]):
            span = [n for n in lines if r["line"] <= n < (nxt["line"] if nxt else 10 ** 9)]
            ex = [n for n in span if lines[n][0] is not None]
            br = [(n, i, c) for n in span for i, c in enumerate(lines[n][2])]
            decision = "ported" if not r["note"].startswith("not ") else "not ported"
            text.append(f"  {r['name']} :{r['line']} ({decision}): lines executed "
                        f"{sum(lines[n][0] > 0 for n in ex)}/{len(ex)}, branches taken "
                        f"{sum(c > 0 for _, _, c in br)}/{len(br)}")
            if decision == "ported":
                text += [f"    line {n} not executed: {lines[n][1].strip()}" for n in ex if lines[n][0] == 0]
                text += [f"    line {n} branch {i} never taken: {lines[n][1].strip()}" for n, i, c in br if c == 0]
    pathlib.Path(out_txt).write_text("\n".join(text) + "\n")
    print("\n".join(text))
    print(f"RESULT coverage written to {out_txt}")


def sites_mode(objdump_txt, out_txt):
    """libm calls and inline min / max / sqrt instructions per routine, in code order."""
    text, name, seq, prev = [], None, [], []
    def flush():
        if name and seq:
            calls = [s for s in seq if not s.startswith("  ")]
            text.append(f"{name}: " + " ".join(calls))
            text.extend(s for s in seq if s.startswith("  "))
    for raw in pathlib.Path(objdump_txt).read_text().splitlines():
        m = re.match(r"[0-9a-f]+ <(\w+)>:$", raw)
        if m:
            flush()
            name, seq, prev = m.group(1), [], []
            continue
        m = re.search(r"R_X86_64_\w+\s+(\S+)", raw)
        if m:                                   # relocation of the instruction before it
            target = re.sub(r"[-+]0x[0-9a-f]+$", "", m.group(1))
            if target in ("pow", "exp", "log", "sin", "cos", "sqrt", "__powidf2"):
                seq.append(target)
            if prev:
                prev[-1] += f" <{m.group(1)}>"
            continue
        m = re.match(r"\s*[0-9a-f]+:\s+(\w+)\s+(.*)$", raw)
        if m:
            ins = f"{m.group(1)} {m.group(2).split('#')[0].strip()}"
            if m.group(1) in ("maxsd", "minsd", "sqrtsd"):
                seq.append(m.group(1))
                seq.append("    " + " | ".join(prev[-3:] + [ins]))
            prev.append(ins)
    flush()
    pathlib.Path(out_txt).write_text("\n".join(text) + "\n")
    print(f"RESULT sites: {len(text)} lines written to {out_txt}")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(*args)
    elif mode == "abort":
        abort_child(*args)
    elif mode == "aborts":
        sys.exit(0 if aborts_mode(*args) else 1)
    elif mode == "compare":
        sys.exit(0 if compare_mode(*args) else 1)
    elif mode == "coverage":
        coverage_mode(*args)
    elif mode == "sites":
        sites_mode(*args)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
