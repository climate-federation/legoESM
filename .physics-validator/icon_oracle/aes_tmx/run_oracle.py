"""Run the compiled ICON AES TMX oracle on the fixtures, or compare two banked runs.

    python run_oracle.py fixtures <liboracle.so> <outdir>
    python run_oracle.py fixtures-stage2 <liboracle.so> <outdir>
    python run_oracle.py compare <dirA> <dirB>       # bitwise, every array of every case

Each case writes <outdir>/<case>.npz holding the fixture inputs (``in_*``), the
scheme settings (``set_*``) and every oracle output (``out_*``).
"""
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p


def F(x):
    return np.asfortranarray(x, dtype=np.float64)


def ptr(a):
    assert a.flags.f_contiguous and a.dtype == np.float64
    return a.ctypes.data_as(P)


def run_case(lib, fx, st):
    n, k = fx["ncol"], fx["nlev"]
    out = {}
    z = lambda *s: np.zeros(s, order="F")  # noqa: E731
    rpr = 1.0 / st["turb_prandtl"]                                   # mo_turb_vdiff_config.f90:184

    mls, lf = z(n, k + 1), z(n)
    dz_ic, gp, area = F(fx["dz_ic"]), F(fx["geopot_agl_ic"]), F(fx["area"])
    lib.oracle_smag_init(I(n), I(k), D(st["smag_constant"]), D(st["max_turb_scale"]), I(st["use_louis"]),
                         ptr(dz_ic), ptr(gp), ptr(area), ptr(mls), ptr(lf))
    out.update(mix_len_sq=mls, louis_factor=lf)

    names = ("ghf", "static_energy", "temp_from_static", "internal_energy", "temp_from_internal")
    o = {nm: z(n, k) for nm in names}
    uvi, thv = z(n), z(n, k)
    ins = [F(fx[nm]) for nm in ("zf", "zh", "temp", "qv", "qc", "qi", "qr", "qs", "qg", "rho", "dz",
                                 "temp_virt", "pres")]
    lib.oracle_energy(I(n), I(k), *map(ptr, ins[:11]), *(ptr(o[nm]) for nm in names), ptr(uvi),
                      ptr(ins[11]), ptr(ins[12]), ptr(thv))
    out.update(o, uvi=uvi, theta_v=thv)

    rho_ic, bv = z(n, k + 1), z(n, k + 1)
    m = [F(fx[nm]) for nm in ("wgtfac_c", "wgtfacq_c", "wgtfacq1_c", "inv_dz_ic", "rho")]
    lib.oracle_bruvais(I(n), I(k), ptr(thv), *map(ptr, m), ptr(rho_ic), ptr(bv))
    out.update(rho_ic=rho_ic, bruvais=bv)

    km, kh = z(n, k + 1), z(n, k + 1)
    if st["use_km_const"]:
        lib.oracle_const_visc(I(n), I(k), ptr(rho_ic), D(st["km_const"]), D(rpr), ptr(km), ptr(kh))
    else:
        mp, n2 = F(fx["mech_prod"]), F(fx["bruvais_in"])
        fl, fi = F(fx["fract_land"]), F(fx["fract_ice"])
        lib.oracle_smag_model(I(n), I(k), ptr(mp), ptr(n2), ptr(rho_ic), ptr(mls), D(rpr),
                              I(st["use_louis"]), I(st["use_louis_land"]), I(st["use_louis_ice"]),
                              D(st["louis_constant_b"]), ptr(lf), ptr(fl), ptr(fi), ptr(km), ptr(kh))
    out.update(km_ic=km, kh_ic=kh)

    kmc = z(n, k)
    lib.oracle_visc2cell(I(n), I(k), ptr(km), D(st["km_min"]), ptr(kmc))
    out["km_c"] = kmc

    for et in (1, 2):
        fxo = z(n)
        lib.oracle_flux_x(I(n), I(et), *(ptr(F(fx[nm])) for nm in ("shfl", "ufts", "ufvs")), ptr(fxo))
        out[f"flux_x_{et}"] = fxo

    inv_mair = F(1.0 / fx["mair"])
    for half in (0, 1):
        for pre in (0, 1):
            a, b, c = z(n, k), z(n, k), z(n, k)
            lib.oracle_matrix(I(n), I(k), I(half), I(pre), D(0.7), ptr(inv_mair), ptr(F(fx["inv_dz_ic"])),
                              ptr(kh), ptr(a), ptr(b), ptr(c))
            out.update({f"mat{half}{pre}_a": a, f"mat{half}{pre}_b": b, f"mat{half}{pre}_c": c})
    rhs = F(np.linspace(-1e-3, 1e-3, n * k).reshape(n, k))
    for imp in (0, 1):
        tend = F(np.full((n, k), 0.25))
        lib.oracle_diffuse(I(n), I(k), I(imp), D(1.0 / fx["dtime"]), ptr(out["mat00_a"]), ptr(out["mat00_b"]),
                           ptr(out["mat00_c"]), ptr(rhs), ptr(F(fx["temp"])), ptr(tend))
        out[f"diffuse_{imp}"] = tend

    for name, flx, sign in (("qv", "evapotrans", 0), ("qc", None, 0), ("co2", "evapotrans", 1)):
        sf = F(fx[flx]) if flx else z(n)
        st_in = F(fx["qv" if name == "co2" else name])
        tend, new = z(n, k), z(n, k)
        lib.oracle_vdiff_tracer(I(n), I(k), I(st["solver_type"]), I(sign), D(fx["dtime"]), ptr(F(fx["mair"])),
                                ptr(F(fx["inv_dz_ic"])), ptr(kh), ptr(sf), ptr(st_in), ptr(tend), ptr(new))
        out.update({f"vdiff_{name}_tend": tend, f"vdiff_{name}_new": new})

    tend_ta, new_ta = z(n, k), z(n, k)
    args = [F(fx[nm]) for nm in ("mair", "inv_dz_ic")] + [kh, out["ghf"]] + \
        [F(fx[nm]) for nm in ("shfl", "ufts", "ufvs", "qr", "qs", "qg", "qv", "qc", "qi", "qv_new", "qc_new",
                              "qi_new", "temp")]
    lib.oracle_vdiff_temperature(I(n), I(k), I(st["solver_type"]), I(st["energy_type"]),
                                 I(st["use_scale_turb_energy_flux"]), D(st["scale_turb_energy_flux"]),
                                 D(fx["dtime"]), *map(ptr, args), ptr(tend_ta), ptr(new_ta))
    out.update(vdiff_ta_tend=tend_ta, vdiff_ta_new=new_ta)

    heat, dke, tend_e, new_e = z(n, k), z(n, k), np.array(tend_ta, order="F", copy=True), z(n, k)   # INOUT: never alias
    lib.oracle_energy_tendencies(I(n), I(k), D(fx["dtime"]), D(st["dissipation_factor"]),
                                 *map(ptr, [F(fx[nm]) for nm in ("mair", "cvair", "q_snocpymlt", "u", "u_new",
                                                                 "v", "v_new", "temp")]),
                                 ptr(heat), ptr(dke), ptr(tend_e), ptr(new_e))
    out.update(heating=heat, dissip_ke=dke, energy_tend_ta=tend_e, energy_new_ta=new_e)
    return out


def run_stage2(lib, fx, st):
    n, k = fx["ncol"], fx["nlev"]
    dims = (I(n), I(k))
    dt = D(fx["dtime"])
    rpr = D(1.0 / st["turb_prandtl"])
    real = {name: F(v) for name, v in fx.items() if isinstance(v, np.ndarray)}
    out = {}

    def outputs(names, *shape):
        for name in names:
            out[name] = np.zeros(shape, order="F")
        return tuple(ptr(out[name]) for name in names)

    def ins(*names):
        return tuple(ptr(real[name]) for name in names)

    lib.oracle_shear(*dims, *ins("gradient"), *outputs(fixtures.STAGE2_OUTPUTS["P3"], n, k))
    diag = fixtures.STAGE2_OUTPUTS["P6"]
    for name in diag:
        width = k + 1 if name in ("rho_ic", "bruvais", "mech_prod", "km_ic", "kh_ic") else k
        outputs((name,), n, width)
    lib.oracle_column_diagnostics(
        *dims, I(st["use_km_const"]), D(st["km_const"]), rpr, I(st["use_louis"]),
        I(st["use_louis_land"]), I(st["use_louis_ice"]), D(st["louis_constant_b"]), D(st["km_min"]),
        *ins("zf", "zh", "temp", "temp_virt", "pres", "rho", "wgtfac_c", "wgtfacq_c", "wgtfacq1_c",
             "inv_dz_ic", "shear_c", "mix_len_sq", "louis_factor", "fract_land", "fract_ice"),
        *(ptr(out[name]) for name in diag))
    lib.oracle_viscosity_diagnostics(*dims, I(st["use_km_const"]), D(st["km_const"]), rpr,
                                     ptr(out["km_ic"]), ptr(out["kh_ic"]), *ins("km_sfc", "kh_sfc"),
                                     *outputs(fixtures.STAGE2_OUTPUTS["P4"], n, k))
    lib.oracle_vert_wind(
        *dims, dt, ptr(out["rho_ic"]), *ins("inv_dz_ic", "inv_dzf"), ptr(out["km_c"]),
        *ins("div_c", "w", "horizontal_w"), *outputs(fixtures.STAGE2_OUTPUTS["P1"], n, k + 1))
    lib.oracle_hor_wind(
        *dims, I(st["solver_type"]), dt, *ins("rho_e", "inv_dzf", "inv_dz_ic", "km_ie",
        "w_difference", "inv_dual_edge_length", "flux_dn_e", "tot_tend", "u"),
        *outputs(fixtures.STAGE2_OUTPUTS["P2"], n, k))
    tracer = F(np.stack([fx[name] for name in ("qv", "qc", "qi", "co2")], axis=-1))
    trac_tend, new_tracer = (np.zeros((n, k, 4), order="F") for _ in range(2))
    step = fixtures.STAGE2_OUTPUTS["P7"]
    for name in step[6:]:
        outputs((name,), n, k + int(name.startswith("step_w_")))
    lib.oracle_column_step(
        *dims, I(st["solver_type"]), I(st["energy_type"]), I(st["use_scale_turb_energy_flux"]),
        I(fx["with_co2"]), D(st["scale_turb_energy_flux"]), dt, D(st["dissipation_factor"]),
        *ins("mair", "cvair", "inv_dz_ic", "inv_dzf"), ptr(out["kh_ic"]), ptr(out["km_c"]),
        ptr(out["ghf"]), *ins("evapotrans", "co2flx", "shfl", "ufts", "ufvs", "q_snocpymlt",
                             "qr", "qs", "qg"), ptr(tracer), *ins("temp"), ptr(out["rho_ic"]),
        *ins("div_c", "w", "rho_e", "inv_dzf", "inv_dz_ic", "km_ie", "w_difference",
             "inv_dual_edge_length", "flux_dn_e", "tot_tend", "u", "u", "v", "v_reconstruction",
             "horizontal_w"), ptr(trac_tend), ptr(new_tracer), *(ptr(out[name]) for name in step[6:]))
    for i, name in enumerate(("qv", "qc", "qi", "co2") if fx["with_co2"] else ("qv", "qc", "qi")):
        out[f"step_{name}_tend"] = trac_tend[:, :, i]
        out[f"step_{name}_new"] = new_tracer[:, :, i]
    lib.oracle_column_energy_diagnostics(
        *dims, dt, *ins("rho", "dz"), ptr(out["ghf"]),
        *ins("qr", "qs", "qg", "temp", "qv", "qc", "qi"),
        ptr(out["step_temp_new"]), ptr(out["step_qv_new"]), ptr(out["step_qc_new"]),
        ptr(out["step_qi_new"]), ptr(out["step_dissip_ke"]),
        *outputs(fixtures.STAGE2_OUTPUTS["P5"], n))
    return out


def stage2_fixture(lib, fx, st, seed):
    fx = fixtures.stage2_inputs(fx, seed)
    n, k = fx["ncol"], fx["nlev"]
    mix_len_sq, louis_factor = np.zeros((n, k + 1), order="F"), np.zeros(n)
    lib.oracle_smag_init(
        I(n), I(k), D(st["smag_constant"]), D(st["max_turb_scale"]), I(st["use_louis"]),
        *(ptr(F(fx[nm])) for nm in ("dz_ic", "geopot_agl_ic", "area")),
        ptr(mix_len_sq), ptr(louis_factor))
    fx.update(mix_len_sq=mix_len_sq, louis_factor=louis_factor, shear_c=fx["mech_prod"][:, 1:])
    return fx


def fixtures_mode(lib_path, outdir, stage2=False):
    lib = ctypes.CDLL(str(lib_path))
    assert lib.oracle_wp_ok() == 1
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, mk, over in fixtures.CASES:
        fx = fixtures.make(**mk)
        st = dict(fixtures.DEFAULT, **over)
        if stage2:
            fx = stage2_fixture(lib, fx, st, mk["seed"])
        out = run_stage2(lib, fx, st) if stage2 else run_case(lib, fx, st)
        bad = [k for k, v in out.items() if not np.all(np.isfinite(v))]
        if bad and not name.startswith("nan_"):      # V38: only the designed nan_* cases carry NaN
            raise SystemExit(f"case {name}: non-finite oracle outputs {bad}; no fixture written")
        arrs = {f"in_{k}": np.asarray(v, order="C") for k, v in fx.items()}
        arrs.update({f"set_{k}": np.asarray(v) for k, v in st.items()})
        arrs.update({f"out_{k}": np.ascontiguousarray(v) for k, v in out.items()})
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
        print(f"case {name}: {len(out)} outputs, non-finite: {bad}")
    if stage2:
        print(f"RESULT stage2 fixtures {len(fixtures.CASES)} cases written to {outdir}")
        return
    v = np.array([np.nan, 1.0, -1.0, 0.0, -0.0, np.inf, -np.inf])
    a, b = (F(x.ravel()) for x in np.meshgrid(v, v, indexing="ij"))
    mx, mn = F(np.zeros(a.size)), F(np.zeros(a.size))
    lib.oracle_minmax(I(a.size), ptr(a), ptr(b), ptr(mx), ptr(mn))
    np.savez_compressed(outdir / "probe_minmax.npz", a=a, b=b, max=mx, min=mn)
    print(f"RESULT fixtures {len(fixtures.CASES)} cases written to {outdir}")


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    bad = 0
    files = sorted(a.glob("*.npz"))
    if not files or len(files) != len(list(b.glob("*.npz"))):
        print(f"RESULT compare FAILED: {len(files)} vs {len(list(b.glob('*.npz')))} case files")
        return False
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
                continue
            if za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {'BITWISE' if bad == 0 else f'{bad} arrays differ'}")
    return bad == 0


if __name__ == "__main__":
    if sys.argv[1] == "fixtures":
        fixtures_mode(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "fixtures-stage2":
        fixtures_mode(sys.argv[2], sys.argv[3], stage2=True)
    elif sys.argv[1] == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3]) else 1)
    else:
        raise SystemExit(f"unknown mode {sys.argv[1]!r}")
