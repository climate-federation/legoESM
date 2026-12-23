"""Run the compiled ICON nwp_util_phys oracle on the fixtures, or compare two runs.

    python run_oracle.py fixtures <liboracle.so> <outdir>     # writes <outdir>/<file>.npz, checks the design
    python run_oracle.py compare <dirA> <dirB>                # bitwise, every array of every file
    python run_oracle.py compare-r8 <dir_oracle> <dir_r8>     # bitwise except the default-REAL sites, which MUST differ
    python run_oracle.py selftest <dir_oracle> <dir_r8>       # planted controls: both gates can fail
    python run_oracle.py hashes <dir>                         # sha256 of the array contents of every file
    python run_oracle.py coverage <file.gcov> ...             # never-executed lines / never-taken branches
    python run_oracle.py minmax <objdump -dr text>            # every maxsd / minsd with its context

Each .npz holds the inputs (``in_*``), the settings (``set_*``) and every oracle output
(``out_*``).  numpy + ctypes only.
"""
import ctypes
import hashlib
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures as fxm  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
SENT, ISENT = fxm.SENTINEL, fxm.ISENTINEL
# order of the integer settings oracle_phytend receives (oracle_wrapper.f90 icfg(1:21))
ICFG = ("inwp_gscp", "inwp_convection", "ldetrain_conv_prec", "l2moment", "lcalc_acc_avg", "lart", "lart_conv",
        "nconv_tracer", "kstart_moist", "iqv", "iqc", "iqi", "iqr", "iqs", "iqni", "ininact", "iqm_max", "iqnc",
        "iqnr", "iqns", "nqtendphy")


def F(x):
    return np.asfortranarray(x, dtype=np.float64)


def ptr(a):
    gate(a.flags.f_contiguous and a.dtype == np.float64, "float64 Fortran-contiguous array expected")
    return a.ctypes.data_as(P)


def iptr(a):
    gate(a.flags.f_contiguous and a.dtype == np.int32, "int32 Fortran-contiguous array expected")
    return a.ctypes.data_as(P)


def filled(*shape):
    return np.full(shape, SENT, order="F")


def gate(cond, what):
    """Hard gate of the harness (X2): unlike ``assert`` it cannot be switched off by ``python -O``."""
    if not cond:
        raise SystemExit(f"HARNESS GATE FAILED: {what}")


# ------------------------------------------------------------------ one function per banked file
def run_gusts(lib):
    fx, nspecial = fxm.gust_inputs()
    a = [F(fx[k]) for k in fxm.GUST_NAMES]
    n = a[0].size
    out = {"ustar": filled(n)}
    lib.oracle_ustar(I(n), ptr(a[2]), ptr(a[3]), ptr(a[4]), ptr(out["ustar"]))
    for name, itune, fac, lim in fxm.GUST_CASES:
        out[f"vgust_{name}"] = filled(n)
        lib.oracle_dyn_gust(I(n), I(itune), D(fac), D(lim), *map(ptr, a), ptr(out[f"vgust_{name}"]))
    st = dict(case_names=np.array([c[0] for c in fxm.GUST_CASES]),
              itune_gust_diag=np.array([c[1] for c in fxm.GUST_CASES], dtype=np.int32),
              tune_gust_factor=np.array([c[2] for c in fxm.GUST_CASES]),
              tune_gustsso_lim=np.array([c[3] for c in fxm.GUST_CASES]), nspecial=nspecial)
    g = {k[6:]: v.tobytes() for k, v in out.items() if k.startswith("vgust_")}
    gate(g["itune0_lim100"] == g["itune1_lim100"], "itune 0 takes CASE default like itune 1 (W1)")
    gate(g["itune5_lim100"] != g["itune1_lim100"], "itune 5 has the ocean shift (W1)")
    gate(g["itune3_lim20_fac7p25"] != g["itune3_lim20"], "tune_gust_factor is read (W2)")
    gate(len(set(g.values())) == len(g) - 1, "every other gust case differs from every other")
    return fx, st, out


def run_con_gust(lib):
    fx, nspecial = fxm.con_gust_inputs()
    a = [F(fx[k]) for k in ("u_850", "u_950", "v_850", "v_950")]
    out = {"vgust_con": filled(a[0].size)}
    lib.oracle_con_gust(I(a[0].size), *map(ptr, a), ptr(out["vgust_con"]))
    gate((out["vgust_con"] == 0.0).any() and (out["vgust_con"] > 0.0).any(), "con_gust on both sides of its clip")
    return fx, dict(nspecial=nspecial), out


def run_humidity(lib):
    fx = fxm.humidity_inputs()
    ncol, nlev = fx["temp"].shape
    t, q, e, p = (F(fx[k]) for k in ("temp", "qv", "exner", "pres"))
    st = dict(itype_satpres_coeffs=np.array([1, 2], dtype=np.int32), sub_slev=3, sub_elev=10, sub_istart=3,
              sub_iend=ncol - 2)
    sub = (st["sub_slev"], st["sub_elev"], st["sub_istart"], st["sub_iend"])
    out = {"vap_pres": filled(ncol, nlev)}
    lib.oracle_vap_pres(I(ncol * nlev), ptr(q), ptr(p), ptr(out["vap_pres"]))

    def field(variant, lclip, slev, elev, istart, iend):
        o = filled(ncol, nlev)
        lib.oracle_rel_hum_field(I(ncol), I(nlev), I(variant), I(lclip), I(slev), I(elev), I(istart), I(iend),
                                 ptr(t), ptr(q), ptr(e), ptr(o))
        return o
    inside = np.zeros((ncol, nlev), dtype=bool)
    inside[sub[2] - 1:sub[3], sub[0] - 1:sub[1]] = True
    for itype in (1, 2):                                        # X1: both coefficient sets of init_satpres_coeffs
        gate(lib.oracle_init_satpres(I(itype)) == 0, "init_satpres_coeffs error code")
        o = {"rel_hum": filled(ncol, nlev)}
        lib.oracle_rel_hum(I(ncol * nlev), ptr(t), ptr(q), ptr(e), ptr(o["rel_hum"]))
        o["rh_wmo"] = field(0, -1, 0, 0, 1, ncol)
        o["rh_ifs"] = field(1, -1, 0, 0, 1, ncol)               # opt_lclip absent
        o["rh_ifs_noclip"] = field(1, 0, 0, 0, 1, ncol)         # opt_lclip = .FALSE.
        o["rh_ifs_clip"] = field(1, 1, 0, 0, 1, ncol)           # opt_lclip = .TRUE.
        o["rh_wmo_sub"] = field(0, -1, *sub)
        o["rh_ifs_clip_sub"] = field(1, 1, *sub)
        # harness identities (X2 iii): the field routine is the elemental function; absent opt_lclip is .FALSE.;
        # the clip bites; the sub-range writes exactly its levels and columns
        gate(o["rel_hum"].tobytes() == o["rh_wmo"].tobytes(), "elemental rel_hum == wmo field routine")
        gate(o["rh_ifs"].tobytes() == o["rh_ifs_noclip"].tobytes(), "absent opt_lclip == .FALSE.")
        gate((o["rh_ifs"] > 100.0).any() and (o["rh_ifs"] < 100.0).any(), "rh_ifs on both sides of 100")
        gate(o["rh_ifs_clip"].tobytes() == np.where(o["rh_ifs"] > 100.0, 100.0, o["rh_ifs"]).tobytes(),
             "clip == 100 exactly where rh_ifs > 100, untouched elsewhere")
        gate((o["rh_ifs"] != o["rh_wmo"]).any() and (o["rh_ifs"] == o["rh_wmo"]).any(),
             "ifs and wmo agree above t3 and differ below")
        for k, full in (("rh_wmo_sub", "rh_wmo"), ("rh_ifs_clip_sub", "rh_ifs_clip")):
            gate((o[k][~inside] == SENT).all() and (o[k][inside] == o[full][inside]).all(),
                 "the sub-range writes exactly its levels and columns")
        out.update({f"{k}_satpres{itype}": v for k, v in o.items()})
    gate(lib.oracle_init_satpres(I(1)) == 0, "init_satpres_coeffs error code")      # back to the namelist default
    gate(out["rel_hum_satpres1"].tobytes() != out["rel_hum_satpres2"].tobytes(), "the coefficient set is read (X1)")
    return fx, st, out


def run_swdir(lib):
    fx, nspecial = fxm.swdir_inputs()
    a = [F(fx[k]) for k in ("albedo", "swdifd_s", "sobs")]
    out = {"swdir_s": filled(a[0].size)}
    lib.oracle_swdir_s(I(a[0].size), *map(ptr, a), ptr(out["swdir_s"]))
    return fx, dict(nspecial=nspecial), out


def run_virtual_temp(lib):
    fx = fxm.virtual_temp_inputs()
    dims = tuple(fx.pop(k) for k in ("ncol", "nlev", "nblks", "npromz"))
    a = [F(fx[k]) for k in ("temp", "qv", "qc", "qi", "qr", "qs", "qg", "qh")]
    out = {}
    for name, mask in fxm.VT_SETS.items():
        m = np.array(mask, dtype=np.int32)
        out[f"temp_v_{name}"] = filled(*dims[:3])
        lib.oracle_virtual_temp(*map(I, dims), iptr(m), *map(ptr, a), ptr(out[f"temp_v_{name}"]))
    st = dict(nblks=dims[2], npromz_c=dims[3], set_names=np.array(list(fxm.VT_SETS)),
              present_qc_qi_qr_qs_qg_qh=np.array(list(fxm.VT_SETS.values()), dtype=np.int32))
    # harness controls: absent arguments are absent (qv = 0 and no condensate passed gives temp back bit for
    # bit); the last block is written up to npromz_c only
    gate(out["temp_v_qv"][0, 0, 0] == fx["temp"][0, 0, 0], "qv = 0 and no condensate passed returns temp")
    gate((out["temp_v_twomom"][dims[3]:, :, -1] == SENT).all() and (out["temp_v_twomom"][:, :, 0] != SENT).all(),
         "the last block is written up to npromz_c only")
    gate(len({o.tobytes() for o in out.values()}) == len(out), "the five argument sets give five results")
    return fx, st, out


def run_set_qn(lib):
    fx, nspecial = fxm.set_qn_inputs()
    x = F(fx["x"])
    out = {k: filled(x.size) for k in ("qnc", "qni", "qnr", "qns")}
    lib.oracle_set_qn(I(x.size), ptr(x), *(ptr(out[k]) for k in ("qnc", "qni", "qnr", "qns")))
    return fx, dict(nspecial=nspecial), out


def run_phytend(lib, name):
    fx, st = fxm.phytend_inputs(name)
    ncol, nlev, nt = fx["tracer"].shape
    nconv = fx["conv_tracer"].shape[2]
    icfg = np.array([st[k] for k in ICFG], dtype=np.int32)
    iqbin = np.asfortranarray(st["iqbin"], dtype=np.int32)
    ins = [F(fx[k]) for k in ("rho", "ddqz_z_full", "ddt_tracer_pconv", "rain_con_rate", "snow_con_rate",
                              "conv_tracer_tend")]
    out = dict(tracer=np.array(fx["tracer"], order="F"), rain_con_rate_corr=filled(ncol),
               snow_con_rate_corr=filled(ncol), **{k: np.array(fx[k]) for k in ("rain_con", "snow_con", "prec_con",
                                                                                 "prec_con_d")},
               conv_tracer=np.array(fx["conv_tracer"], order="F"))            # INOUT: copies, never aliased
    lib.oracle_phytend(I(ncol), I(nlev), I(nt), I(nconv), iptr(icfg), iptr(iqbin), D(st["pdtime"]), D(st["dt_loc"]),
                       D(st["zxiconv"]), I(st["i_startidx"]), I(st["i_endidx"]), *map(ptr, ins),
                       *(ptr(out[k]) for k in ("tracer", "rain_con_rate_corr", "snow_con_rate_corr", "rain_con",
                                               "snow_con", "prec_con", "prec_con_d", "conv_tracer")))
    # design controls on the oracle outputs: the column groups reach the branches they were built for
    if st["inwp_convection"]:
        g = fx["group"][st["i_startidx"] - 1:st["i_endidx"]]
        sl = slice(st["i_startidx"] - 1, st["i_endidx"])
        rr, sr = fx["rain_con_rate"][sl], fx["snow_con_rate"][sl]
        rc, sc = out["rain_con_rate_corr"][sl], out["snow_con_rate_corr"][sl]
        cat = dict(untouched=((rc == rr) & (sc == sr))[g <= 1].sum(),
                   rain_reduced=((rc > 0.0) & (rc < rr) & (sc == sr))[g == 2].sum(),
                   rain_gone_snow_reduced=((rc == 0.0) & (sc > 0.0) & (sc < sr))[g == 3].sum(),
                   both_gone=((rc == 0.0) & (sc == 0.0))[g == 4].sum())
        want = dict(untouched=(g <= 1).sum(), rain_reduced=(g == 2).sum(),
                    rain_gone_snow_reduced=(g == 3).sum(), both_gone=(g == 4).sum())
        print(f"  {name}: precipitation correction columns {cat}")
        if cat != want or min(want.values()) == 0:
            raise SystemExit(f"case {name}: column groups did not reach their branches: {cat} != {want}")
    else:
        gate((out["rain_con_rate_corr"] == SENT).all() and (out["snow_con_rate_corr"] == SENT).all(),
             "without convection the corrected rates are not written")
    return fx, st, out


def _inversion(lib, fx, jktop, istart=1, iend=None):
    ncol, nlev = fx["z"].shape
    iend = ncol if iend is None else iend
    a = [F(fx[k]) for k in ("z", "zsurf", "qc", "te", "exner")]
    kinv, kent = (np.full(ncol, ISENT, dtype=np.int32) for _ in range(2))
    lib.oracle_inversion(I(ncol), I(nlev), I(istart), I(iend), I(jktop), I(nlev), *map(ptr, a), iptr(kinv), iptr(kent))
    return kinv, kent


def run_inversion(lib):
    fx = fxm.inversion_inputs(seed=21)
    ncol, nlev = fx["z"].shape
    st = dict(jktop=1, jkbot=nlev, partial_istart=3, partial_iend=ncol - 2)
    out = dict(zip(("k_inversion", "k_ent_zone"), _inversion(lib, fx, 1)))
    out.update(zip(("partial_k_inversion", "partial_k_ent_zone"), _inversion(lib, fx, 1, 3, ncol - 2)))
    found = out["k_inversion"] < nlev
    print("  inversion: columns with an inversion, by engineered type 0..7:",
          [int(found[k::8].sum()) for k in range(8)], "of", ncol // 8, "each")
    gate(found.any() and not found.all(), "columns with and without an inversion")
    dry = _inversion(lib, dict(fx, qc=np.zeros_like(fx["qc"])), 1)[0]
    print("  inversion: columns whose k_inversion changes when qc is set to zero:",
          int((dry != out["k_inversion"]).sum()))
    gate((dry != out["k_inversion"]).any(), "cloud water is read (the liquid-water term decides a column)")
    gate((out["partial_k_inversion"][[0, 1, -2, -1]] == ISENT).all(), "columns outside the range are not written")
    gate((out["partial_k_inversion"][2:-2] == out["k_inversion"][2:-2]).all(), "partial range == full range inside")
    return fx, st, out


def run_inversion_shallow(lib):
    fx = fxm.inversion_inputs(seed=22, ztop_agl=2500.0)
    nlev = fx["z"].shape[1]
    out = {}
    for jktop in (1, 4):
        out[f"jktop{jktop}_k_inversion"], out[f"jktop{jktop}_k_ent_zone"] = _inversion(lib, fx, jktop)
    print("  inversion_shallow: columns that differ between jktop 1 and 4: k_inversion",
          int((out["jktop1_k_inversion"] != out["jktop4_k_inversion"]).sum()), "k_ent_zone",
          int((out["jktop1_k_ent_zone"] != out["jktop4_k_ent_zone"]).sum()))
    gate((out["jktop1_k_ent_zone"] != out["jktop4_k_ent_zone"]).any(), "jktop is read")
    return fx, dict(jktop=np.array([1, 4], dtype=np.int32), jkbot=nlev), out


# what the reading of mo_util_phys.f90:848-942 gives for the 16 exact columns (0 = no inversion found, i.e.
# k_inversion = jkbot).  A mismatch means the fixture is not on the edge it was built for.
EXACT_DESIGN = [0, 28, 0, 0, 26, 27, 6, 0, 6, 27, 0, 0, 21, 21, 0, 0]


def run_inversion_exact(lib):
    fx = fxm.inversion_exact_inputs()
    nlev = fx["z"].shape[1]
    out = dict(zip(("k_inversion", "k_ent_zone"), _inversion(lib, fx, 1)))
    want = np.array([k or nlev for k in EXACT_DESIGN], dtype=np.int32)
    print("  inversion_exact: k_inversion", out["k_inversion"].tolist(), "k_ent_zone", out["k_ent_zone"].tolist())
    if (out["k_inversion"] != want).any():
        raise SystemExit(f"inversion_exact: design {want.tolist()} != oracle {out['k_inversion'].tolist()}")
    return fx, dict(jktop=1, jkbot=nlev, design_k_inversion=want), out


def run_inversion_f32edge(lib):
    fx = fxm.inversion_f32edge_inputs()
    nlev = fx["z"].shape[1]
    out = dict(zip(("k_inversion", "k_ent_zone"), _inversion(lib, fx, 1)))
    print("  inversion_f32edge: k_inversion", out["k_inversion"].tolist(), "k_ent_zone", out["k_ent_zone"].tolist(),
          f"lapse_lim float32 {fxm.INV_LIM32!r} double {fxm.INV_LIM64!r}")
    st = dict(jktop=1, jkbot=nlev, lapse_lim_float32=fxm.INV_LIM32, lapse_lim_float64=fxm.INV_LIM64,
              strong_layer_upper_level=np.array([lv for lv, _ in fxm.F32EDGE_LEVELS], dtype=np.int32))
    return fx, st, out


FILES = dict(gusts=run_gusts, con_gust=run_con_gust, humidity=run_humidity, swdir=run_swdir,
             virtual_temp=run_virtual_temp, set_qn=run_set_qn, inversion=run_inversion,
             inversion_shallow=run_inversion_shallow, inversion_exact=run_inversion_exact,
             inversion_f32edge=run_inversion_f32edge)


def fixtures_mode(lib_path, outdir):
    lib = ctypes.CDLL(str(lib_path))
    gate(lib.oracle_wp_ok() == 1, "wp == c_double")
    gate(lib.oracle_init_satpres(I(1)) == 0, "init_satpres_coeffs error code")   # ICON default itype_satpres_coeffs
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    jobs = [(name, fn) for name, fn in FILES.items()]
    jobs += [(f"phytend_{name}", lambda lib, name=name: run_phytend(lib, name)) for name in fxm.PHYTEND_CASES]
    total = 0
    for name, fn in jobs:
        fx, st, out = fn(lib)
        bad = [k for k, v in out.items() if v.dtype.kind == "f" and not np.all(np.isfinite(v))]
        if bad:                                   # no fixture carries NaN or Inf (vote V10)
            raise SystemExit(f"file {name}: non-finite oracle outputs {bad}; nothing written")
        arrs = {f"in_{k}": np.ascontiguousarray(v) for k, v in fx.items()}
        arrs.update({f"set_{k}": np.asarray(v) for k, v in st.items()})
        arrs.update({f"out_{k}": np.ascontiguousarray(v) for k, v in out.items()})
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
        size = (outdir / f"{name}.npz").stat().st_size
        total += size
        print(f"file {name}: {len(fx)} inputs, {len(out)} outputs, {size} bytes")
    print(f"RESULT fixtures {len(jobs)} files written to {outdir}, {total} bytes in total")


# ------------------------------------------------------------------ comparisons
def r8_expected(name, z):
    """{key: tracer slice or None} that the -fdefault-real-8 build MUST change (votes V7, W7): the
    default-REAL literal of set_qni (mo_2mom_mcrph_util.f90:2221) and the default-REAL lapse_lim of
    inversion_height_index (mo_util_phys.f90:872)."""
    if name == "set_qn":
        return {"out_qni": None}
    if name == "inversion_f32edge":
        return {"out_k_inversion": None, "out_k_ent_zone": None}
    if name.startswith("phytend_") and int(z["set_l2moment"]) and int(z["set_inwp_convection"]):
        return {"out_tracer": int(z["set_iqni"]) - 1}
    return {}


def _ndiff(xa, xb):
    """Number of elements whose bytes differ."""
    xa, xb = np.ascontiguousarray(xa), np.ascontiguousarray(xb)
    w = xa.dtype.itemsize
    return int((xa.view(np.uint8).reshape(-1, w) != xb.view(np.uint8).reshape(-1, w)).any(axis=1).sum())


def compare(a, b, r8=False, plant=None, quiet=False):
    a, b = pathlib.Path(a), pathlib.Path(b)
    say = (lambda *s: None) if quiet else print
    bad = must = 0
    files = sorted(a.glob("*.npz"))
    if not files or [f.name for f in files] != sorted(f.name for f in b.glob("*.npz")):
        say(f"RESULT compare FAILED: file lists differ ({len(files)} vs {len(list(b.glob('*.npz')))})")
        return False
    for fa in files:
        za = dict(np.load(fa))
        zb = dict(np.load(fa if plant == "identical" else b / fa.name))
        if plant == "one_bit" and fa.stem == "gusts":
            zb["out_ustar"] = zb["out_ustar"].copy()
            zb["out_ustar"][7] = np.nextafter(zb["out_ustar"][7], np.inf)
        if sorted(za) != sorted(zb):
            bad += 1
            say(f"DIFF {fa.stem}: keys {sorted(set(za) ^ set(zb))}")
        expect = r8_expected(fa.stem, za) if r8 else {}
        for k in za:
            if k not in zb or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                say(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
                continue
            if k not in expect:
                if za[k].tobytes() != zb[k].tobytes():
                    bad += 1
                    say(f"DIFF {fa.stem}/{k}")
                continue
            sl = expect[k]
            xa, xb = (za[k], zb[k]) if sl is None else (za[k][..., sl], zb[k][..., sl])
            ndiff = _ndiff(xa, xb)
            if ndiff == 0:
                bad += 1
                say(f"NOT DIFFERENT {fa.stem}/{k}{'' if sl is None else f'[..., {sl}]'}: a default-REAL site "
                    "was expected to change it")
            else:
                must += 1
                say(f"expected difference {fa.stem}/{k}{'' if sl is None else f'[..., {sl}]'}: "
                    f"{ndiff} of {xa.size} elements")
            if sl is not None:                          # every other tracer slice must be bitwise
                rest = [i for i in range(za[k].shape[-1]) if i != sl]
                if za[k][..., rest].tobytes() != zb[k][..., rest].tobytes():
                    bad += 1
                    say(f"DIFF {fa.stem}/{k}: a tracer other than index {sl}")
                # the differences lie in the region the routine writes (levels >= kstart_moist, its columns)
                d = za[k][..., sl] != zb[k][..., sl]
                act = np.zeros(d.shape, dtype=bool)
                act[int(za["set_i_startidx"]) - 1:int(za["set_i_endidx"]), int(za["set_kstart_moist"]) - 1:] = True
                if (d & ~act).any():
                    bad += 1
                    say(f"DIFF {fa.stem}/{k}: difference outside the active region")
    tag = "compare-r8" if r8 else "compare"
    if bad == 0:
        say(f"RESULT {tag} BITWISE on every array of {len(files)} files"
            + (f" except the {must} expected default-REAL differences, all present" if r8 else ""))
    else:
        say(f"RESULT {tag} FAILED: {bad} problems")
    return bad == 0


def selftest(d_oracle, d_r8):
    """Planted controls (W7): each gate must reject what it is there to reject."""
    res = dict(
        plain_one_bit=compare(d_oracle, d_oracle, plant="one_bit", quiet=True),
        r8_one_bit_in_unlisted_array=compare(d_oracle, d_r8, r8=True, plant="one_bit", quiet=True),
        r8_listed_arrays_identical=compare(d_oracle, d_r8, r8=True, plant="identical", quiet=True))
    for k, passed in res.items():
        print(f"selftest {k}: {'NOT REJECTED' if passed else 'rejected'}")
    ok = not any(res.values()) and compare(d_oracle, d_oracle, quiet=True)
    print(f"RESULT selftest {'3 planted failures rejected, clean pair accepted' if ok else 'FAILED'}")
    return ok


def hashes(d):
    for f in sorted(pathlib.Path(d).glob("*.npz")):
        z = np.load(f)
        h = hashlib.sha256()
        for k in sorted(z.files):
            h.update(k.encode())
            h.update(str(z[k].dtype).encode())
            h.update(str(z[k].shape).encode())
            h.update(np.ascontiguousarray(z[k]).tobytes())
        print(f"content_sha256 {f.name} {h.hexdigest()} arrays {len(z.files)} bytes {f.stat().st_size}")


# ------------------------------------------------------------------ build artefacts
def coverage(paths):
    for f in map(pathlib.Path, paths):
        never, untaken, src = [], [], None
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                if m.group(1).strip() == "#####":
                    never.append(src)
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken.append(src)
        untaken = sorted(set(untaken) - set(never))
        print(f"RESULT coverage {f.name}: {len(never)} lines never executed, "
              f"{len(untaken)} executed lines with a never-taken branch")
        for n, t in never:
            print(f"  never-executed {f.name.split('.')[0]}:{n}: {t[:100]}")
        for n, t in untaken:
            print(f"  never-taken-branch {f.name.split('.')[0]}:{n}: {t[:100]}")


def minmax(path):
    lines = pathlib.Path(path).read_text().splitlines()
    func = "?"
    print("# gfortran 10.2 -O0 mo_util_phys.o: every maxsd/minsd with the preceding 6 lines of objdump -dr.")
    print("# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src.")
    n = 0
    for i, ln in enumerate(lines):
        m = re.match(r"[0-9a-f]+ <(.+)>:", ln)
        if m:
            func = m.group(1)
        if re.search(r"\b(maxsd|minsd)\b", ln):
            n += 1
            print(f"== {func}")
            print("\n".join(lines[max(0, i - 6):i + 1]))
    print(f"# {n} sites")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fixtures":
        fixtures_mode(sys.argv[2], sys.argv[3])
    elif mode == "compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "compare-r8":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3], r8=True) else 1)
    elif mode == "selftest":
        sys.exit(0 if selftest(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "hashes":
        hashes(sys.argv[2])
    elif mode == "coverage":
        coverage(sys.argv[2:])
    elif mode == "minmax":
        minmax(sys.argv[2])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
