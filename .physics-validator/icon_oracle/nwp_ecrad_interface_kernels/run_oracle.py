"""Run the compiled ICON ecRad-interface oracle on the fixtures, or compare / summarise banked runs.

    python run_oracle.py fixtures <liboracle.so> <outdir>
    python run_oracle.py compare <dirA> <dirB>          # bitwise, every array of every case
    python run_oracle.py coverage <dir with *.gcov>     # UNCOVERED lines / branches of the ICON files
    python run_oracle.py census <dir with *.npz>        # how often each clamp / threshold side occurs

Each case writes <outdir>/<case>.npz: fixture inputs ``in_*``, settings ``set_*`` (ICON's defaults
come from the compiled oracle, ``oracle_defaults``), oracle outputs ``out_<kernel>_*``.  Storage ICON
leaves unwritten holds ``set_sentinel`` (reals) or ``set_isentinel`` (integers).  Non-finite outputs
are allowed only in cases named ``edge_*`` (vote F4).
"""
import ctypes
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NGAS = 11                                           # stubs.f90 NMaxGases
GAS_NAMES = ("h2o", "co2", "o3", "n2o", "co", "ch4", "o2", "cfc11", "cfc12", "hcfc22", "ccl4")  # harness index 1..11
FLX2 = ("trsolall", "lwflxall", "lwflx_up", "lwflx_dn", "swflx_up", "swflx_dn", "lwflx_up_clr", "lwflx_dn_clr",
        "swflx_up_clr", "swflx_dn_clr")
FLX1 = ("trsol_up_toa", "trsol_up_sfc", "trsol_nir_sfc", "trsol_vis_sfc", "trsol_par_sfc", "fr_nir_sfc_diff",
        "fr_vis_sfc_diff", "fr_par_sfc_diff", "trsol_dn_sfc_diff", "trsolclr_sfc", "lwflx_up_sfc_rs", "lwflxclr_sfc")
SFC_OUT = ("cos_sza", "skin_temperature", "sw_albedo_1", "sw_albedo_2", "sw_albedo_direct_1", "sw_albedo_direct_2",
           "lw_emissivity")
_GAS = fixtures._GAS


def F(x):
    return np.asfortranarray(x, dtype=np.float64)


def FI(x):
    return np.asfortranarray(x, dtype=np.int32)


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def z(*s):
    return np.zeros(s, order="F")


def zi(*s):
    return np.zeros(s, dtype=np.int32, order="F")


def defaults(lib):
    """ICON's defaults read back from the compiled source lines, plus the switches whose defaults live in
    code this harness does not compile (cited)."""
    irad, vmr, rdef, ldef, vpp, isent = zi(8), z(6), z(6), zi(2), z(3, 2), I(0)
    lib.oracle_defaults(ptr(irad), ptr(vmr), ptr(rdef), ptr(ldef), ptr(vpp), ctypes.byref(isent))
    tab = z(30, 5, 3)
    lib.oracle_tegen_tables(ptr(tab))
    d = {f"irad_{g}": int(v) for g, v in zip(_GAS, irad)}
    d.update({f"vmr_{g}": float(v) for g, v in zip(("co2", "ch4", "n2o", "o2", "cfc11", "cfc12"), vmr)})
    d.update(decorr_pole=float(rdef[0]), decorr_equator=float(rdef[1]), tune_difrad_3dcont=float(rdef[2]),
             clc_min=float(rdef[3]), fact_reffc=float(rdef[4]), sentinel=float(rdef[5]), isentinel=isent.value,
             ecrad_check_input=int(ldef[0]), lcalculate_fsd=int(ldef[1]),
             vpp_ch4=np.array(vpp[:, 0]), vpp_n2o=np.array(vpp[:, 1]), tegen_tables=np.array(tab),
             icpl_reff=0,                         # icpl_rad_reff_def, mo_nwp_phy_nml.f90:207
             iqg_present=0,                       # iqg = 0 unless the microphysics has graupel, mo_run_config.f90:124
             use_general_cloud_optics=0,          # mo_radiation_nml.f90:321
             hyd=(fixtures.IQC, fixtures.IQI),    # two cloud types without general optics (ecRad allocate default)
             l_3d_rad_fluxes=0,                   # only if a 3-D flux is in the output, mo_atm_phy_nwp_config.f90:800
             l_scm_mode=0, lon_scm=0.0, lat_scm=0.0,   # mo_grid_nml.f90:166
             idate=(1, 0, 0))
    return d


def k_single_level(lib, fx, st):
    n = fx["ncol"]
    out, seed = z(n, 7), zi(n)
    lib.oracle_single_level(I(n), ptr(FI(st["idate"])), I(st["l_scm_mode"]), ptr(F([st["lon_scm"], st["lat_scm"]])),
                            ptr(F(fx["lon"])), ptr(F(fx["lat"])), ptr(F(fx["sfc"])), ptr(out), ptr(seed))
    res = {nm: out[:, i] for i, nm in enumerate(SFC_OUT)}
    res["iseed"] = seed
    return res


def k_thermodynamics(lib, fx, st):
    n, k = fx["ncol"], fx["nlev"]
    p_hl, t_hl, p_fl, t_fl, cnt = z(n, k + 1), z(n, k + 1), z(n, k), z(n, k), zi(2)
    lib.oracle_thermodynamics(I(n), I(k), I(st["ecrad_check_input"]), ptr(F(fx["temp"])), ptr(F(fx["pres"])),
                              ptr(F(fx["pres_ifc"])), ptr(p_hl), ptr(t_hl), ptr(p_fl), ptr(t_fl), ptr(cnt))
    return dict(pressure_hl=p_hl, temperature_hl=t_hl, pressure_fl=p_fl, temperature_fl=t_fl,
                n_calc_saturation_wrt_liquid=cnt[:1], n_finish=cnt[1:])


def k_clouds(lib, fx, st):
    n, k, hyd = fx["ncol"], fx["nlev"], FI(st["hyd"])
    nt = hyd.size
    iopt = FI([st["use_general_cloud_optics"], st["icpl_reff"], st["ecrad_check_input"], st["lcalculate_fsd"],
               st["l_scm_mode"], st["iqg_present"]])
    ropt = F([st["decorr_pole"], st["decorr_equator"], st["fact_reffc"], st["clc_min"], st["lon_scm"], st["lat_scm"]])
    frac, mixr, effr, fstd, dec, cnt = z(n, k), z(n, k, nt), z(n, k, nt), z(n, k), z(n), zi(2)
    lib.oracle_clouds(I(n), I(k), I(nt), ptr(hyd), ptr(iopt), ptr(ropt), ptr(F(fx["lon"])), ptr(F(fx["lat"])),
                      ptr(F(fx["q"])), ptr(F(fx["clc"])), ptr(F(fx["temp"])), ptr(F(fx["pres"])),
                      ptr(F(fx["acdnc"])), ptr(F(fx["land"])), ptr(F(fx["reff"])), ptr(F(fx["fsd"])),
                      ptr(frac), ptr(mixr), ptr(effr), ptr(fstd), ptr(dec), ptr(cnt))
    return dict(fraction=frac, mixing_ratio=mixr, effective_radius=effr, fractional_std=fstd,
                decorrelation_length=dec, n_set_overlap_param=cnt[:1], n_finish=cnt[1:])


def k_gas(lib, fx, st):
    n, k = fx["ncol"], fx["nlev"]
    irad = FI([st[f"irad_{g}"] for g in _GAS])
    vmr = F([st[f"vmr_{g}"] for g in ("co2", "ch4", "n2o", "o2", "cfc11", "cfc12")])
    units, wm, nput, mr, cnt = zi(NGAS), zi(NGAS), zi(NGAS), z(n, k, NGAS), zi(3)
    lib.oracle_gas(I(n), I(k), ptr(irad), ptr(vmr), ptr(F(fx["ghg"])), ptr(F(fx["o3"])), ptr(F(fx["qv"])),
                   ptr(F(fx["pres"])), ptr(F(fx["ext"])), ptr(units), ptr(wm), ptr(nput), ptr(mr), ptr(cnt))
    return dict(units=units, well_mixed=wm, n_put=nput, mixing_ratio=mr, n_set_gas_units=cnt[:1],
                n_finish=cnt[1:2], n_message=cnt[2:])


def k_store_fluxes(lib, fx, st):
    n, k1 = fx["ncol"], fx["nlev"] + 1
    out1, out2, mu_after, nfin = z(n, 12), z(n, k1, 10), z(n), I(0)
    lib.oracle_store_fluxes(I(n), I(k1), I(fixtures.NSW), ptr(FI([st["l_3d_rad_fluxes"], st["ecrad_check_input"]])),
                            D(fx["zsct"]), ptr(F(fx["cosmu0"])), ptr(FI(fx["mask"])), ptr(FI(fx["nw"])),
                            ptr(FI(fx["ib"])), ptr(F(fx["wgt"])), ptr(F(fx["flx"])), ptr(F(fx["band"])),
                            ptr(out1), ptr(out2), ptr(mu_after), ctypes.byref(nfin))
    res = {nm: out1[:, i] for i, nm in enumerate(FLX1)}
    res.update({nm: out2[:, :, i] for i, nm in enumerate(FLX2)})
    res.update(cosmu0=mu_after, n_finish=np.array([nfin.value], np.int32))
    return res


def k_add_3d(lib, fx, st, store):
    """Called after ecrad_store_fluxes on its diffuse fractions, as ICON does (:484-519)."""
    n, k = fx["ncol"], fx["nlev"]
    names = ("fr_nir_sfc_diff", "fr_vis_sfc_diff", "fr_par_sfc_diff", "trsol_dn_sfc_diff")
    fr = F(np.stack([store[nm] for nm in names], axis=1))
    lib.oracle_add_3d_diffuse_rad(I(n), I(k), D(st["tune_difrad_3dcont"]), ptr(F(fx["clc"])), ptr(F(fx["pres"])),
                                  ptr(F(fx["temp"])), ptr(F(fx["cosmu0"])), ptr(F(fx["flx"][:, :, 0])), ptr(fr))
    return {nm: fr[:, i] for i, nm in enumerate(names)}


def k_tegen(lib, fx, st):
    k, zaeq, scal = fx["nlev"], F(fx["zaeq"]), F(fx["scal"])
    n, nlw, nsw = fx["ncol"], fixtures.NLW, fixtures.NSW
    lw, sw = [z(nlw, k, n) for _ in range(3)], [z(nsw, k, n) for _ in range(3)]
    lib.oracle_aerosol_tegen(I(n), I(k), I(nlw), I(nsw), ptr(FI([1, 1])), ptr(zaeq), ptr(scal),   # do_lw = do_sw = T,
                             *map(ptr, lw), *map(ptr, sw))                                        # mo_nwp_ecrad_init.f90:301-303
    return dict(od_lw=lw[0], ssa_lw=lw[1], g_lw=lw[2], od_sw=sw[0], ssa_sw=sw[1], g_sw=sw[2])


def run_case(lib, fx, st, kernels):
    out = {}
    for kern in kernels:
        if kern == "add_3d":
            res = k_add_3d(lib, fx, st, {key[len("store_fluxes_"):]: v for key, v in out.items()
                                         if key.startswith("store_fluxes_")})
        else:
            res = globals()[f"k_{kern}"](lib, fx, st)
        out.update({f"{kern}_{key}": np.array(v) for key, v in res.items()})
    return out


def fixtures_mode(lib_path, outdir):
    lib = ctypes.CDLL(str(lib_path))
    assert lib.oracle_wp_ok() == 1
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if any(outdir.iterdir()):
        raise SystemExit(f"{outdir} is not empty: stale fixtures would be compared and banked")
    dflt = defaults(lib)
    print("defaults", {k: v for k, v in dflt.items() if k != "tegen_tables"})
    for name, kernels, mk, over in fixtures.CASES:
        unknown = set(over) - set(dflt)
        if unknown:
            raise SystemExit(f"case {name}: unknown settings {sorted(unknown)}")
        st = dict(dflt, **over)
        fx = fixtures.make(defaults=dflt, **mk)
        out = run_case(lib, fx, st, kernels)
        bad = [k for k, v in out.items() if not np.all(np.isfinite(v))]
        if bad and not name.startswith("edge_"):
            raise SystemExit(f"case {name}: non-finite oracle outputs {bad}; no fixture written")
        used = {"ncol", "nlev"}.union(*(fixtures.KERNEL_INPUTS[kern] for kern in kernels))
        arrs = {f"in_{k}": np.asarray(v) for k, v in fx.items() if k in used}
        arrs.update({f"set_{k}": np.asarray(v) for k, v in st.items() if k != "tegen_tables"})
        arrs["set_kernels"] = np.array(kernels)
        arrs.update({f"out_{k}": np.ascontiguousarray(v) for k, v in out.items()})
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
        print(f"case {name}: kernels {','.join(kernels)}; {len(out)} outputs; non-finite: {bad}")
    print(f"RESULT fixtures {len(fixtures.CASES)} cases written to {outdir}")


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    bad = 0
    files = sorted(a.glob("*.npz"))
    if not files or len(files) != len(list(b.glob("*.npz"))):
        print(f"RESULT compare FAILED: {len(files)} vs {len(list(b.glob('*.npz')))} case files")
        return False
    narr = 0
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            narr += 1
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
            elif za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {len(files)} cases {narr} arrays: {'BITWISE' if bad == 0 else f'{bad} arrays differ'}")
    return bad == 0


def coverage_mode(d):
    """List what the fixtures never reach in the two ICON files (gcov -b -c output)."""
    for f in (pathlib.Path(d) / f"{stem}.f90.gcov" for stem in ("mo_nwp_ecrad_prep_aerosol", "mo_nwp_ecrad_utilities")):
        if not f.is_file():
            raise SystemExit(f"coverage: {f} missing")
        never, untaken, src, executed = [], [], None, 0
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                if m.group(1).strip() == "#####":
                    never.append(src)
                elif re.fullmatch(r"[1-9]\d*\*?", m.group(1).strip()):
                    executed += 1
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken.append(src)
        stem = f.name.split(".")[0]
        if executed == 0:
            raise SystemExit(f"coverage: {f} has no executed line (empty or unreadable report)")
        print(f"RESULT coverage {stem}: {executed} lines executed, {len(never)} lines never executed, "
              f"{len(set(untaken))} lines with an untaken branch")
        for n, t in never:
            print(f"  never-executed {stem}:{n}: {t[:100]}")
        for n, t in sorted(set(untaken)):
            print(f"  untaken-branch {stem}:{n}: {t[:100]}")


def census_mode(d):
    """MIN / MAX are branch-free in the binary, so gcov cannot show which side a clamp took: count it."""
    def cnt(x):
        return int(np.sum(x))
    for f in sorted(pathlib.Path(d).glob("*.npz")):
        c, row = np.load(f), {}
        kern = set(c["set_kernels"].tolist())
        sent = float(c["set_sentinel"])
        if "clouds" in kern:
            re_, fr = c["out_clouds_effective_radius"], c["out_clouds_fraction"]
            liq, ice = re_[..., 0], re_[..., 1]
            row.update(frac0=cnt(fr == 0), frac_pos=cnt(fr > 0), frac1=cnt(fr == 1), frac_gt1=cnt(fr > 1),
                       liq_2um=cnt(liq == 2e-6), liq_32um=cnt(liq == 32e-6), liq_mid=cnt((liq > 2e-6) & (liq < 32e-6)),
                       ice_4um=cnt(ice == 4e-6), ice_5um=cnt(ice == 5e-6), ice_99um=cnt(ice == 99e-6),
                       ice_mid=cnt((ice > 5e-6) & (ice < 99e-6)), unset=cnt(c["out_clouds_mixing_ratio"] == sent),
                       nonfinite=cnt(~np.isfinite(re_)), clc_in_gt1=cnt(c["in_clc"] > 1))
        if "store_fluxes" in kern:
            for b in ("nir", "vis", "par"):
                fd = c[f"out_store_fluxes_fr_{b}_sfc_diff"]
                row.update({f"fr_{b}_0": cnt(fd == 0), f"fr_{b}_1": cnt(fd == 1), f"fr_{b}_mid": cnt((fd > 0) & (fd < 1))})
            row.update(dark=cnt(c["in_mask"] == 0), flux3d_unset=cnt(c["out_store_fluxes_swflx_up"] == sent))
        if "add_3d" in kern:
            mu = c["in_cosmu0"]
            lit = mu > 0.05                                    # the columns add_3D_diffuse_rad touches (:1110)
            for b in ("nir", "vis", "par"):
                a, s = c[f"out_add_3d_fr_{b}_sfc_diff"], c[f"out_store_fluxes_fr_{b}_sfc_diff"]
                row.update({f"add3d_{b}_changed": cnt(a != s), f"add3d_{b}_at_cap1": cnt((a == 1) & lit)})
            a, s = c["out_add_3d_trsol_dn_sfc_diff"], c["out_store_fluxes_trsol_dn_sfc_diff"]
            tot = np.divide(c["in_flx"][:, -1, 0], mu, out=np.zeros_like(mu), where=lit)   # first operand of the MIN (:1117)
            row.update(add3d_lit=cnt(lit), add3d_trsol_changed=cnt(a != s), add3d_trsol_at_total=cnt((a == tot) & lit),
                       add3d_changed_cols=np.flatnonzero(a != s).tolist(), add3d_cosmu0_le_005_cols=np.flatnonzero(~lit).tolist())
        if "gas" in kern:
            u = c["out_gas_units"]
            row.update(gas_units=dict(zip(GAS_NAMES, u.tolist())), gas_finish=int(c["out_gas_n_finish"][0]),
                       gas_message=int(c["out_gas_n_message"][0]))
        if "tegen" in kern:
            row.update(tegen_nonfinite=cnt(~np.isfinite(c["out_tegen_ssa_sw"])) + cnt(~np.isfinite(c["out_tegen_g_sw"])),
                       tegen_ssa_lw_zero=cnt(c["out_tegen_ssa_lw"] == 0), tegen_unset=cnt(c["out_tegen_od_lw"] == sent))
        if "single_level" in kern:
            row.update(seed_minmax=(int(c["out_single_level_iseed"].min()), int(c["out_single_level_iseed"].max())),
                       seed_first4=c["out_single_level_iseed"][:4].tolist())
        print(f"census {f.stem}: {row}")
    print("RESULT census done")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fixtures":
        fixtures_mode(sys.argv[2], sys.argv[3])
    elif mode == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "coverage":
        coverage_mode(sys.argv[2])
    elif mode == "census":
        census_mode(sys.argv[2])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
