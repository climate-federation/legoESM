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
              sub_iend=ncol - 5)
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
        warm, cold = fx["temp"] > fxm.T3, (fx["temp"] < fxm.T3 - 23.0) & (fx["qv"] > 0.0)
        at_t3, at_low = fx["temp"] == fxm.T3, fx["temp"] == fxm.T3 - 23.0     # the two branch limits themselves
        if itype == 1:
            same = int((o["rh_ifs"][at_t3] == o["rh_wmo"][at_t3]).sum())
            print(f"  humidity: points exactly at t3: {int(at_t3.sum())}, of which rh_ifs == rh_wmo bitwise: {same}"
                  f" | points exactly at t3-23: {int(at_low.sum())}")
        gate(warm.sum() > 100 and (o["rh_ifs"][warm] == o["rh_wmo"][warm]).all(),
             "above t3 rel_hum_ifs is rel_hum (both over water) at every point")
        gate(cold.sum() > 100 and (o["rh_ifs"][cold] != o["rh_wmo"][cold]).all(),
             "below t3-23 rel_hum_ifs (over ice) differs from rel_hum at every point with vapour")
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
    written = np.ones(dims[:3], dtype=bool)           # temp_v is INTENT(OUT): the rest is undefined in Fortran
    written[dims[3]:, :, -1] = False
    st["written"] = written
    # harness controls: absent arguments are absent (qv = 0 and no condensate passed gives temp back bit for
    # bit); the last block is written up to npromz_c only
    gate(out["temp_v_qv"][0, 0, 0] == fx["temp"][0, 0, 0], "qv = 0 and no condensate passed returns temp")
    gate(all(np.array_equal(o != SENT, written) for o in out.values()),
         "every argument set writes block 1 and the last block up to npromz_c, nothing else")
    gate(len({o.tobytes() for o in out.values()}) == len(out), "the five argument sets give five results")
    return fx, st, out


def run_set_qn(lib):
    fx, nspecial = fxm.set_qn_inputs()
    x = F(fx["x"])
    out = {k: filled(x.size) for k in ("qnc", "qni", "qnr", "qns")}
    lib.oracle_set_qn(I(x.size), ptr(x), *(ptr(out[k]) for k in ("qnc", "qni", "qnr", "qns")))
    return fx, dict(nspecial=nspecial), out


def _phytend_call(lib, fx, st):
    ncol, nlev, nt = fx["tracer"].shape
    nconv = fx["conv_tracer"].shape[2]
    icfg = np.array([st[k] for k in ICFG], dtype=np.int32)
    iqbin = np.asfortranarray(st["iqbin"], dtype=np.int32)
    ins = [F(fx[k]) for k in ("rho", "ddqz_z_full", "ddt_tracer_pconv", "rain_con_rate", "snow_con_rate",
                              "conv_tracer_tend")]
    out = dict(tracer=np.array(fx["tracer"], order="F"),
               **{k: np.array(fx[k]) for k in ("rain_con_rate_corr", "snow_con_rate_corr", "rain_con", "snow_con",
                                               "prec_con", "prec_con_d")},
               conv_tracer=np.array(fx["conv_tracer"], order="F"))            # INOUT: copies, never aliased
    lib.oracle_phytend(I(ncol), I(nlev), I(nt), I(nconv), iptr(icfg), iptr(iqbin), D(st["pdtime"]), D(st["dt_loc"]),
                       D(st["zxiconv"]), I(st["i_startidx"]), I(st["i_endidx"]), *map(ptr, ins),
                       *(ptr(out[k]) for k in ("tracer", "rain_con_rate_corr", "snow_con_rate_corr", "rain_con",
                                               "snow_con", "prec_con", "prec_con_d", "conv_tracer")))
    return out


def run_phytend(lib, name):
    fx, st = fxm.phytend_inputs(name)
    ncol, nlev, nt = fx["tracer"].shape
    out = _phytend_call(lib, fx, st)
    # ---- gates on the oracle outputs (X2): the cases reach the branches and bounds they were built for
    cols = np.zeros(ncol, dtype=bool)
    cols[st["i_startidx"] - 1:st["i_endidx"]] = True
    k0 = st["kstart_moist"] - 1
    act = cols[:, None] & (np.arange(nlev) >= k0)[None, :]            # columns and levels the routine writes
    rr, sr = fx["rain_con_rate"][cols], fx["snow_con_rate"][cols]
    rc, sc = out["rain_con_rate_corr"][cols], out["snow_con_rate_corr"][cols]
    if st["inwp_convection"]:
        g = fx["group"][cols]
        cat = dict(untouched=((rc == rr) & (sc == sr))[g <= 1].sum(),
                   rain_reduced=((rc > 0.0) & (rc < rr) & (sc == sr))[g == 2].sum(),
                   rain_gone_snow_reduced=((rc == 0.0) & (sc > 0.0) & (sc < sr))[g == 3].sum(),
                   both_gone=((rc == 0.0) & (sc == 0.0))[g == 4].sum())
        want = dict(untouched=(g <= 1).sum(), rain_reduced=(g == 2).sum(),
                    rain_gone_snow_reduced=(g == 3).sum(), both_gone=(g == 4).sum())
        print(f"  {name}: precipitation correction columns { {k: int(v) for k, v in cat.items()} }")
        if cat != want or min(want.values()) == 0:
            raise SystemExit(f"case {name}: column groups did not reach their branches: {cat} != {want}")
    else:
        gate(rc.tobytes() == fx["rain_con_rate_corr"][cols].tobytes()
             and sc.tobytes() == fx["snow_con_rate_corr"][cols].tobytes(),
             "without convection the corrected rates keep their incoming values")
        qv_in, qv_out = fx["tracer"][:, :, 0], out["tracer"][:, :, 0]
        gate((qv_in[act] < 0.0).any() and (qv_out[act] >= 0.0).all(),
             "without convection the last clip starts at qv (negative vapour in, none out)")
        m = st["iqm_max"]                     # whatever ldetrain_conv_prec says, no tendency is applied
        gate(np.array_equal(out["tracer"][act][:, :m], np.maximum(fx["tracer"][act][:, :m], 0.0)),
             "without convection the mass tracers are only clipped")
    # ICON keeps to its columns and levels; the ART loop alone starts at level 1 and needs lart AND lart_conv
    gate(out["tracer"][~act].tobytes() == fx["tracer"][~act].tobytes()
         and all(out[k][~cols].tobytes() == fx[k][~cols].tobytes()
                 for k in ("rain_con", "snow_con", "prec_con", "prec_con_d", "conv_tracer", "rain_con_rate_corr",
                           "snow_con_rate_corr")),
         "nothing is written outside the column range or above kstart_moist")
    if st["iqni"] and not (st["l2moment"] or st["inwp_gscp"] == 3):   # e.g. a one-moment domain of a nested run
        num = slice(st["iqni"] - 1, st["ininact"])
        gate((fx["tracer"][act][:, num] < 0.0).any()
             and out["tracer"][:, :, num].tobytes() == fx["tracer"][:, :, num].tobytes(),
             "number tracers are clipped only with l2moment or inwp_gscp 3")
    x = slice(nt - st["nextra"], nt)          # the tracers after the last moisture / number tracer
    gate(st["nextra"] == 0 or ((fx["tracer"][act][:, x] < 0.0).any(axis=0).all()
                               and out["tracer"][:, :, x].tobytes() == fx["tracer"][:, :, x].tobytes()),
         "the tracers after the last moisture / number tracer are never touched")
    changed = out["conv_tracer"] != fx["conv_tracer"]
    if st["lart"] and st["lart_conv"]:
        n = st["nconv_tracer"]
        gate(all(changed[cols, 0, j].any() and changed[cols, -1, j].any() for j in range(n)),
             "the ART loop runs from level 1 to kend for each of its nconv_tracer tracers")
        gate(not changed[:, :, n:].any(), "ART tracers after nconv_tracer are not touched")
    else:
        gate(not changed.any(), "ART tracers are touched only with lart and lart_conv")
    if st["lcalc_acc_avg"]:
        gate(all((out[k][cols] != fx[k][cols]).any() for k in ("rain_con", "snow_con", "prec_con", "prec_con_d")),
             "the accumulators move inside the column range")
    else:
        gate(all(np.array_equal(out[k], fx[k]) for k in ("rain_con", "snow_con", "prec_con", "prec_con_d")),
             "without lcalc_acc_avg the accumulators stay")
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
    st = dict(jktop=1, jkbot=nlev, partial_istart=3, partial_iend=ncol - 5)
    inside = np.zeros(ncol, dtype=bool)
    inside[st["partial_istart"] - 1:st["partial_iend"]] = True
    out = dict(zip(("k_inversion", "k_ent_zone"), _inversion(lib, fx, 1)))
    out.update(zip(("partial_k_inversion", "partial_k_ent_zone"),
                   _inversion(lib, fx, 1, st["partial_istart"], st["partial_iend"])))
    found = out["k_inversion"] < nlev
    print("  inversion: columns with an inversion, by engineered type 0..7:",
          [int(found[k::8].sum()) for k in range(8)], "of", ncol // 8, "each")
    gate(found.any() and not found.all(), "columns with and without an inversion")
    dry = _inversion(lib, dict(fx, qc=np.zeros_like(fx["qc"])), 1)[0]
    print("  inversion: columns whose k_inversion changes when qc is set to zero:",
          int((dry != out["k_inversion"]).sum()))
    gate((dry != out["k_inversion"]).any(), "cloud water is read (the liquid-water term decides a column)")
    for k in ("k_inversion", "k_ent_zone"):
        gate((out[f"partial_{k}"][~inside] == ISENT).all(), "columns outside the range are not written")
        gate((out[f"partial_{k}"][inside] == out[k][inside]).all(), "partial range == full range inside")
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


# what the reading of mo_util_phys.f90:848-942 gives for the 17 exact columns (0 = no inversion found, i.e.
# k_inversion = jkbot).  A mismatch means the fixture is not on the edge it was built for.
EXACT_DESIGN = [0, 28, 0, 0, 26, 27, 6, 0, 6, 27, 0, 0, 21, 21, 0, 0, 0]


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
              strong_layer_upper_level=np.array([c[0] for c in fxm.F32EDGE_COLUMNS], dtype=np.int32),
              strong_layer_gradient=np.array([c[2] for c in fxm.F32EDGE_COLUMNS]))
    return fx, st, out


# ---------------------------------------------------------------- band fixtures (stage C, vote B7)
def run_band_gusts(lib):
    fx, switch = fxm.band_gust_inputs()
    a = [F(fx[k]) for k in fxm.GUST_NAMES]
    n = a[0].size
    cases = [c for c in fxm.GUST_CASES if c[0] in ("itune1_lim100", "itune1_lim20", "itune2_lim100")]
    out = {"ustar": filled(n)}
    lib.oracle_ustar(I(n), ptr(a[2]), ptr(a[3]), ptr(a[4]), ptr(out["ustar"]))
    for name, itune, fac, lim in cases:
        out[f"vgust_{name}"] = filled(n)
        lib.oracle_dyn_gust(I(n), I(itune), D(fac), D(lim), *map(ptr, a), ptr(out[f"vgust_{name}"]))
    return fx, dict(case_names=np.array([c[0] for c in cases]), switch=switch,
                    itune_gust_diag=np.array([c[1] for c in cases], dtype=np.int32),
                    tune_gust_factor=np.array([c[2] for c in cases]),
                    tune_gustsso_lim=np.array([c[3] for c in cases])), out


def run_band_con_gust(lib):
    fx, switch = fxm.band_con_gust_inputs()
    a = [F(fx[k]) for k in ("u_850", "u_950", "v_850", "v_950")]
    out = {"vgust_con": filled(a[0].size)}
    lib.oracle_con_gust(I(a[0].size), *map(ptr, a), ptr(out["vgust_con"]))
    return fx, dict(switch=switch), out


def run_band_humidity(lib):
    fx, switch = fxm.band_humidity_inputs()
    n = switch.size
    fx = {k: v[:, None] for k, v in fx.items()}                      # [ncol, 1 level]
    a = [F(fx[k]) for k in ("temp", "qv", "exner")]
    gate(lib.oracle_init_satpres(I(1)) == 0, "init_satpres_coeffs error code")
    out = {}
    for key, lclip in (("rh_ifs", 0), ("rh_ifs_clip", 1)):
        out[f"{key}_satpres1"] = filled(n, 1)
        lib.oracle_rel_hum_field(I(n), I(1), I(1), I(lclip), I(0), I(0), I(1), I(n), *map(ptr, a),
                                 ptr(out[f"{key}_satpres1"]))
    cap = np.abs(out["rh_ifs_satpres1"][switch == "rh_cap", 0] - 100.0)
    gate(int((cap < 1.0).sum()) >= 4, "at least four columns within 1 % of saturation")
    return fx, dict(switch=switch), out


def run_band_phytend(lib):
    fx, st = fxm.band_phytend_inputs()
    return fx, st, _phytend_call(lib, fx, st)


def run_band_inversion(lib):
    fx, switch = fxm.band_inversion_inputs()
    nlev = fx["z"].shape[1]
    out = dict(zip(("k_inversion", "k_ent_zone"), _inversion(lib, fx, 1)))
    print("  band_inversion: k_inversion", out["k_inversion"].tolist(), "k_ent_zone", out["k_ent_zone"].tolist())
    want = np.repeat([27, 28, nlev, 27, 26], len(fxm.TS))       # beyond 3000 m the hard search has stopped
    gate(np.array_equal(out["k_inversion"], want), f"band_inversion design {want.tolist()}")
    return fx, dict(jktop=1, jkbot=nlev, switch=switch), out


FILES = dict(gusts=run_gusts, con_gust=run_con_gust, humidity=run_humidity, swdir=run_swdir,
             virtual_temp=run_virtual_temp, set_qn=run_set_qn, inversion=run_inversion,
             inversion_shallow=run_inversion_shallow, inversion_exact=run_inversion_exact,
             inversion_f32edge=run_inversion_f32edge, band_gusts=run_band_gusts, band_con_gust=run_band_con_gust,
             band_humidity=run_band_humidity, band_phytend=run_band_phytend, band_inversion=run_band_inversion)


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
def expected_files():
    """The inventory every comparison requires: it comes from the case tables, not from what is on disk."""
    return sorted([f"{n}.npz" for n in FILES] + [f"phytend_{n}.npz" for n in fxm.PHYTEND_CASES])


def r8_expected(name):
    """{key: tracer slice or None} that the -fdefault-real-8 build MUST change (votes V7, W7): the
    default-REAL literal of set_qni (mo_2mom_mcrph_util.f90:2221) and the default-REAL lapse_lim of
    inversion_height_index (mo_util_phys.f90:873).  Derived from the case tables, not from the files."""
    if name == "set_qn":
        return {"out_qni": None}
    if name == "inversion_f32edge":
        return {"out_k_inversion": None, "out_k_ent_zone": None}
    if name.startswith("phytend_"):
        st = dict(fxm.PHYTEND_DEFAULT, **fxm.PHYTEND_CASES[name[len("phytend_"):]])
        if st["l2moment"] and st["conv"]:
            return {"out_tracer": fxm.LAYOUTS[st["layout"] or st["gscp"]]["iqni"] - 1}
    return {}


R8_EXPECTED_COUNT = sum(len(r8_expected(f[:-4])) for f in expected_files())


def _diffmask(xa, xb):
    """Elementwise: do the BYTES differ (so +0.0 and -0.0 count as different)."""
    xa, xb = np.ascontiguousarray(xa), np.ascontiguousarray(xb)
    w = xa.dtype.itemsize
    return (xa.view(np.uint8).reshape(-1, w) != xb.view(np.uint8).reshape(-1, w)).any(axis=1).reshape(xa.shape)


QNI_LITERAL = {"unpromoted": float(np.float32(1e-10)), "promoted": 1e-10}   # set_qni = qi / 1e-10 (default REAL)


def _r8_item(name, k, sl, za, zb):
    """One expected-different item of the promoted-real control.  The two default-REAL sites predict
    exactly WHERE the two builds differ and WHAT each build gives there; anything else is a problem.
    Returns the list of problems (empty = as predicted), the number of differing elements, the size."""
    xa, xb = (za[k], zb[k]) if sl is None else (za[k][..., sl], zb[k][..., sl])
    dm = _diffmask(xa, xb)
    bad = []
    if name == "set_qn":                       # one IEEE division by the literal in each build
        x = za["in_x"]
        if not np.array_equal(dm, x != 0.0):
            bad.append("out_qni must differ exactly where the argument is not zero")
        for who, arr in (("unpromoted", xa), ("promoted", xb)):
            if arr.tobytes() != (x / QNI_LITERAL[who]).tobytes():
                bad.append(f"{who} out_qni is not x / {QNI_LITERAL[who]!r}")
    elif name == "inversion_f32edge":          # design (reading of mo_util_phys.f90:900-937, as EXACT_DESIGN):
        below = za["set_strong_layer_upper_level"] + 1          # promoted: inversion found at the strong layer
        if k == "out_k_inversion":                              # unpromoted: none found
            want = {"unpromoted": np.full_like(below, int(za["set_jkbot"])), "promoted": below}
        else:                                                   # unpromoted: last level index above zmax
            stop = [int(np.flatnonzero(z > 3000.0 + zs).max()) + 1 for z, zs in zip(za["in_z"], za["in_zsurf"])]
            want = {"unpromoted": np.array(stop, dtype=below.dtype), "promoted": below}
        for who, arr in (("unpromoted", xa), ("promoted", xb)):
            if not np.array_equal(arr, want[who]):
                bad.append(f"{who} {k} is {arr.tolist()}, design {want[who].tolist()}")
        if not dm.all():
            bad.append(f"{k} must differ in every column")
    else:                                      # qni = MAX(0, qni + set_qni(pdtime*tend_qi)/rho) (:691-697, :771-779)
        act = np.zeros(dm.shape, dtype=bool)   # inside the columns and levels the routine writes
        act[int(za["set_i_startidx"]) - 1:int(za["set_i_endidx"]), int(za["set_kstart_moist"]) - 1:] = True
        tend = float(za["set_pdtime"]) * za["in_ddt_tracer_pconv"][..., int(za["set_iqi"]) - 1]
        allowed = act & (tend != 0.0)
        if not dm.any():
            bad.append("the iqni slice must differ somewhere")
        if (dm & ~allowed).any():
            bad.append("the iqni slice differs where the ice tendency is zero or outside the written region")
        pred = {who: np.maximum(0.0, za["in_tracer"][..., sl] + tend / lit / za["in_rho"])
                for who, lit in QNI_LITERAL.items()}
        for who, arr in (("unpromoted", xa), ("promoted", xb)):
            if arr[allowed].tobytes() != pred[who][allowed].tobytes():
                bad.append(f"{who} iqni slice is not MAX(0, qni + pdtime*tend_qi/{QNI_LITERAL[who]!r}/rho) "
                           "where the ice tendency is not zero")
        rest = [i for i in range(za[k].shape[-1]) if i != sl]
        if za[k][..., rest].tobytes() != zb[k][..., rest].tobytes():
            bad.append(f"a tracer other than index {sl} differs")
    return bad, int(dm.sum()), xa.size


def _plant(plant, stem, za, zb):
    """Deliberate corruption of the second run, for the self-test of the gates."""
    def writable(key):
        zb[key] = zb[key].copy()
        return zb[key]
    if plant == "one_bit" and stem == "gusts":
        u = writable("out_ustar")
        u[7] = np.nextafter(u[7], np.inf)
    if plant == "wrong_inversion" and stem == "inversion_f32edge":
        writable("out_k_inversion")[:] = 29
    if plant == "wrong_ent_zone" and stem == "inversion_f32edge":
        writable("out_k_ent_zone")[:] = 1
    if plant == "wrong_qni_value" and stem == "set_qn":           # differs where it should, by the wrong amount
        q = writable("out_qni")
        q[za["in_x"] != 0.0] = -1.0 - np.abs(q[za["in_x"] != 0.0])
    if stem == "phytend_twomom" and plant in ("qni_at_zero_tendency", "qni_restored"):
        qni, t = int(za["set_iqni"]) - 1, za["in_ddt_tracer_pconv"][..., int(za["set_iqi"]) - 1]
        o = writable("out_tracer")
        if plant == "qni_at_zero_tendency":                       # a change where the ice tendency is zero
            i = np.argwhere(t == 0.0)[0]
            o[i[0], i[1], qni] = np.nextafter(o[i[0], i[1], qni], np.inf)
        else:                                                     # all but one differing element put back
            d = np.argwhere(_diffmask(za["out_tracer"][..., qni], o[..., qni]))[1:]
            o[d[:, 0], d[:, 1], qni] = za["out_tracer"][d[:, 0], d[:, 1], qni]
    return zb


def compare(a, b, r8=False, plant=None, quiet=False):
    a, b = pathlib.Path(a), pathlib.Path(b)
    say = (lambda *s: None) if quiet else print
    tag = "compare-r8" if r8 else "compare"
    bad = must = 0
    names = [[f.name for f in sorted(d.glob("*.npz")) if not (plant == "missing_file" and f.stem == "set_qn")]
             for d in (a, b)]
    if names[0] != expected_files() or names[1] != expected_files():
        say(f"RESULT {tag} FAILED: the fixture files are not the expected {len(expected_files())} "
            f"({len(names[0])} and {len(names[1])} found)")
        return False
    for fname in names[0]:
        stem = fname[:-4]
        za = dict(np.load(a / fname))
        zb = _plant(plant, stem, za, dict(np.load((a if plant == "identical" else b) / fname)))
        if sorted(za) != sorted(zb):
            bad += 1
            say(f"DIFF {stem}: keys {sorted(set(za) ^ set(zb))}")
        expect = r8_expected(stem) if r8 else {}
        for k in za:
            if k not in zb or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                say(f"DIFF {stem}/{k}: missing / shape / dtype")
            elif k not in expect:
                if za[k].tobytes() != zb[k].tobytes():
                    bad += 1
                    say(f"DIFF {stem}/{k}")
            else:
                problems, ndiff, size = _r8_item(stem, k, expect[k], za, zb)
                where = f"{stem}/{k}" + ("" if expect[k] is None else f"[..., {expect[k]}]")
                for msg in problems:
                    bad += 1
                    say(f"UNEXPECTED {where}: {msg}")
                if not problems:
                    must += 1
                    say(f"expected difference {where}: {ndiff} of {size} elements")
    if r8 and must != R8_EXPECTED_COUNT:
        bad += 1
        say(f"UNEXPECTED: {must} expected differences confirmed, {R8_EXPECTED_COUNT} required")
    if bad == 0:
        say(f"RESULT {tag} BITWISE on every array of {len(names[0])} files"
            + (f" except the {must} expected default-REAL differences, all present and nowhere else" if r8 else ""))
    else:
        say(f"RESULT {tag} FAILED: {bad} problems")
    return bad == 0


def selftest(d_oracle, d_r8):
    """Planted controls (W7, review rounds 1 and 2): each gate must reject what it is there to reject."""
    res = {f"plain_{p}": compare(d_oracle, d_oracle, plant=p, quiet=True) for p in ("one_bit", "missing_file")}
    res.update({f"r8_{p}": compare(d_oracle, d_r8, r8=True, plant=p, quiet=True)
                for p in ("one_bit", "missing_file", "identical", "wrong_inversion", "wrong_ent_zone",
                          "wrong_qni_value", "qni_at_zero_tendency", "qni_restored")})
    for k, passed in res.items():
        print(f"selftest {k}: {'NOT REJECTED' if passed else 'rejected'}")
    ok = not any(res.values()) and compare(d_oracle, d_oracle, quiet=True) and compare(d_oracle, d_r8, r8=True,
                                                                                         quiet=True)
    print(f"RESULT selftest {f'{len(res)} planted failures rejected, clean pairs accepted' if ok else 'FAILED'}")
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
