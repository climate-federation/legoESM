"""Run the compiled ICON 2-D aerosol source oracle, or compare / inspect its results.

    python run_oracle.py fixtures <lib> <outdir>                       # build the inputs (fixtures.py), run, write
    python run_oracle.py replay <lib> <indir> <outdir>                 # rerun the inputs stored in <indir>
    python run_oracle.py compare <dirA> <dirB>                         # every array of every file, same bytes
    python run_oracle.py aborts <lib>                                  # ICON's finish() path, in subprocesses
    python run_oracle.py uncovered <x.gcov>...                         # unexecuted lines, never-taken branches

Each case is written to <outdir>/<case>.npz: inputs ``in_*`` and oracle outputs ``out_*``, one row per column, point or
mesh cell (level index 0 = model top; ``kstart``, ``kend``, ``soiltyp``, ``lc_class``, ``i_lc`` and ``idx`` are ICON's own
numbers).  The drivers run in several layouts (vote Q7): one block; one block with padding before and after; two blocks
with padding; the second one with ICON's index lists in descending order; and the second one with a finite number
instead of NaN in the padding.  Padding must come back with the same bytes, the columns must agree bitwise.  Every call is made
twice, its outputs filled with NaN and with that finite number, so that a slot ICON leaves unwritten shows even where NaN is
the right answer.  Every diffusion case runs in its own process, because ICON keeps the coefficients of
aerosol_2D_diffusion between calls (vote Q6).
"""
import ctypes
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NAN = float("nan")
FINITE = -7.0e77                                          # no input or result of any case comes near it
FILL = NAN                                                # outputs and padding before a call: NAN, or FINITE in the second run
POISON = np.iinfo(np.int32).min
FINISH = "icon_2d_aerosol_oracle: ICON called finish()"
CONSTANTS = ("rd", "grav", "cpd", "rdv", "o_m_rdv", "p0ref", "tmelt", "c1es", "c3les", "c4les")
RAIN = ("rr_gsp", "sr_gsp", "rr_con", "sr_con")


def load(path):
    lib = ctypes.CDLL(str(path))
    if lib.oracle_init(I(1)) != 0:                        # itype_satpres_coeffs = 1, ICON's default
        raise SystemExit("oracle_init failed: kind, index order or saturation coefficients not as documented")
    return lib


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32), (a.dtype, a.shape)
    return a.ctypes.data_as(P)


def constants(lib):
    c = np.zeros(len(CONSTANTS))
    lib.oracle_constants(ptr(c))
    c = dict(zip(CONSTANTS, c.tolist()))
    if not all(np.isfinite(v) and v != 0.0 for v in c.values()):
        raise SystemExit(f"ICON constant not initialised: {c}")
    return c


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ---------------------------------------------------------------- block layouts
class Layout:
    """``n`` columns in slots lo .. lo+n-1 of ``nblks`` blocks of ``np`` slots."""

    def __init__(self, n, name):
        self.n, self.name, self.descending = n, name, name == "descending"
        self.lo = 0 if name == "tight" else 2
        self.nblks = 2 if name == "blocked" else 1
        self.np = -(-(n + 2 * self.lo) // self.nblks)
        last = self.lo + n - 1
        assert self.lo < self.np and last // self.np == self.nblks - 1
        self.istart, self.iend = self.lo + 1, last % self.np + 1

    def range(self):
        return I(self.np), I(self.nblks), I(self.istart), I(self.iend)

    def put(self, a, block_axis=1):
        """(ncol, rest...) -> column-major (np, rest...) with the block axis inserted at ``block_axis`` (1, or -1 = last)."""
        a = np.asarray(a)
        a = a.astype(np.int32) if a.dtype == bool else a
        full = np.full((self.nblks * self.np,) + a.shape[1:], POISON if a.dtype.kind == "i" else FILL, dtype=a.dtype)
        full[self.lo:self.lo + self.n] = a
        full = full.reshape((self.nblks, self.np) + a.shape[1:])
        return np.asfortranarray(np.moveaxis(full, 0, 1 if block_axis == 1 else -1))

    def get(self, name, b, block_axis=-1):
        full = np.moveaxis(b, 1 if block_axis == 1 else -1, 0).reshape((self.nblks * self.np,) + b.shape[1:-1])
        pad = np.concatenate([full[:self.lo], full[self.lo + self.n:]])
        if not same(pad, np.full_like(pad, FILL)):
            raise SystemExit(f"{name} ({self.name}): ICON wrote outside the column range")
        return np.array(full[self.lo:self.lo + self.n], order="C")

    def index_list(self, mask):
        """ICON's index lists of a boolean (ncol,) mask: count(nblks), idx(np, nblks), 1-based, ascending."""
        count, idx = np.zeros(self.nblks, dtype=np.int32), np.full((self.np, self.nblks), POISON, dtype=np.int32, order="F")
        slots = self.lo + np.flatnonzero(mask)
        for b in range(self.nblks):
            jc = slots[slots // self.np == b] % self.np + 1
            count[b] = jc.size
            idx[:jc.size, b] = jc[::-1] if self.descending else jc
        return count, idx


# ---------------------------------------------------------------- one call of each family
def run_dust(lib, fx):
    n = fx["u"].size
    out = {k: np.full(n, FILL) for k in ("aod_flux", "dust_flux", "aod_flux_alone", "wgrav", "h_snow_fac", "f_eta", "f_z0", "ustar", "ustart",
                                         "mflux", "aod_mflux")}
    lib.oracle_dust_point(I(n), *(ptr(np.ascontiguousarray(fx[k])) for k in ("i_lc", "soiltyp", "lc_class", "dzsoil", "w_so", "w_so_ice", "h_snow", "plcov",
                                                                            "rho_a", "tcm", "u", "v")), *map(ptr, out.values()))
    if not same(out["aod_flux"], out["aod_flux_alone"]):
        raise SystemExit("aerosol_dust_aod_source: the optional output changes the result")
    return out


def run_ssa(lib, fx):
    n = fx["sst"].size
    out = {k: np.full(n, FILL) for k in ("aod_flux", "temp_wgt", "ssa_aod")}
    degc = fx["sst"] - constants(lib)["tmelt"]
    lib.oracle_ssa_point(I(n), ptr(fx["sst"]), ptr(degc), ptr(fx["sp_10m"]), *map(ptr, out.values()))
    return out


def run_so4(lib, fx, lay):
    nlev = fx["temp"].shape[1]
    f = {k: np.asfortranarray(lay.put(fx[k])[:, 0]) for k in ("temp", "relhum", "cosmu0", "aod_so4")}      # one block only
    ccrit = np.full_like(f["temp"], FILL)
    lib.oracle_so4(I(lay.np), I(nlev), I(lay.istart), I(lay.iend), I(int(fx["kstart"])), I(int(fx["kend"])), ptr(f["temp"]), ptr(f["relhum"]),
                   ptr(f["cosmu0"]), ptr(f["aod_so4"]), ptr(ccrit))
    return {"aod_so4": lay.get("aod_so4", f["aod_so4"][..., None]), "ccrit": lay.get("ccrit", ccrit[..., None])}


def run_scalars(lib, fx):
    out = {k: np.full(fx["x"].size, FILL) for k in ("val_now", "aod_flux")}
    lib.oracle_scalars(I(fx["x"].size), *(ptr(np.array(fx[k])) for k in ("x", "val_pre", "val_cur", "val_post", "scale_fac")), *map(ptr, out.values()))
    return out


def run_rel_hum(lib, fx):
    rh = np.full(fx["temp"].size, FILL)
    lib.oracle_rel_hum(I(rh.size), ptr(fx["temp"]), ptr(fx["qv"]), ptr(fx["exner"]), ptr(rh))
    return {"rel_hum": rh}


def run_time_weights(lib, calendar, date):
    n = len(calendar)
    idx, weight = np.full((3, n), POISON, dtype=np.int32, order="F"), np.full(n, FILL)
    lib.oracle_time_weights(I(n), ptr(np.ascontiguousarray(calendar)), ptr(np.asfortranarray(np.asarray(date).T)), ptr(idx), ptr(weight))
    return {"idx": np.array(idx.T, order="C"), "time_weight": weight}


def run_tables(lib, fx):
    out = {}
    for key in ("glc2000", "globcover"):
        bare, clay = np.full(23, FILL), np.full(10, FILL)
        lib.oracle_dust_tables(ptr(fx[f"i_lc_{key}"]), ptr(bare), ptr(clay))
        out[f"f_bare_{key}"] = bare
        if "f_clay" in out and not same(out["f_clay"], clay):
            raise SystemExit("f_clay depends on the land-use classes")
        out["f_clay"] = clay
    return out


def run_anthro(lib, fx, lay):
    nlev = fx["temp"].shape[1]
    aerosol = lay.put(fx["aerosol"], -1)
    lib.oracle_anthro(I(lay.np), I(nlev), *lay.range()[1:], *(I(int(fx[k])) for k in ("i2daero_anthro", "i2daero_fire", "calendar")),
                      ptr(np.array(fx["date"])), I(int(fx["kstart"])), I(int(fx["kend"])), D(float(fx["dtime"])), D(float(fx["rcucov"])),
                      *(ptr(lay.put(fx[k], -1)) for k in ("exner", "temp", "qv")),
                      *(ptr(lay.put(fx[k])) for k in ("cosmu0", *RAIN, "aercl_or", "aercl_bc", "aercl_su", "emi_bc", "emi_oc", "emi_so2", "emi_nh3",
                                                      "emi_nox", "bcfire", "ocfire", "so2fire", "bcfire_clim", "ocfire_clim", "so2fire_clim")),
                      ptr(lay.put(fx["llsm"])), ptr(aerosol))
    out = {"aerosol": lay.get("aerosol", aerosol)}
    if fx["i2daero_fire"] == 2:                           # the numbers ICON computed inside the routine
        w = run_time_weights(lib, np.array([fx["calendar"]], dtype=np.int32), np.array(fx["date"])[None])
        out.update(idx=w["idx"][0], time_weight=np.float64(w["time_weight"][0]))
    return out


def run_dust2d(lib, fx, lay):
    nt, nlev, nsoil = fx["tile_mask"].shape[1], 2, 2      # ICON reads the lowest level and the upper soil layer: the others hold NaN
    lowest = lambda a: lay.put(np.stack([np.full(lay.n, NAN), a], axis=1), -1)  # noqa: E731
    upper = lambda a: np.asfortranarray(np.moveaxis(lay.put(np.stack([a, np.full_like(a, NAN)], axis=1)), 1, 2))  # noqa: E731  (np, nsoil, nblks, nt)
    lists = [lay.index_list(fx["tile_mask"][:, t]) for t in range(nt)]
    count, idx = (np.asfortranarray(np.stack([p[i] for p in lists], axis=-1)) for i in (0, 1))
    aerosol = lay.put(fx["aerosol"], -1)
    lib.oracle_dust2d(I(lay.np), I(nlev), *lay.range()[1:], I(nt), I(nsoil), ptr(np.array(fx["i_lc"])), D(float(fx["dtime"])), D(float(fx["rcucov"])),
                      ptr(np.array([float(fx["dzsoil"]), NAN])), *(ptr(lowest(fx[k])) for k in ("u", "v", "rho")),
                      *(ptr(lay.put(fx[k])) for k in (*RAIN, "aercl_du", "plcov_t", "frac_t")),
                      ptr(upper(fx["w_so_t"])), ptr(upper(fx["w_so_ice_t"])),
                      *(ptr(lay.put(fx[k])) for k in ("h_snow_t", "tcm_t", "soiltype", "lc_class_t")), ptr(idx), ptr(count), ptr(aerosol))
    return {"aerosol": lay.get("aerosol", aerosol)}


def run_seas(lib, fx, lay):
    nt = 4                                                # ICON's tile isub_water is one of several: the others hold NaN
    frac = np.full((lay.n, nt), NAN)
    frac[:, 2] = fx["frac_water"]
    count, idx = lay.index_list(fx["open_water"])
    aerosol = lay.put(fx["aerosol"], -1)
    lib.oracle_seas(*lay.range(), I(nt), I(3), D(float(fx["dtime"])), D(float(fx["rcucov"])),
                    *(ptr(lay.put(fx[k])) for k in ("sp_10m", "t_seasfc", *RAIN, "aercl_ss")), ptr(lay.put(frac)), ptr(lay.put(fx["llsm"])), ptr(count),
                    ptr(idx), ptr(aerosol))
    return {"aerosol": lay.get("aerosol", aerosol)}


def run_diffusion(lib, fx, lay, switches):
    slot = lay.lo + fx["neighbor"]
    aerosol, lap = lay.put(fx["aerosol"], -1), lay.put(np.full(fx["aerosol"].shape, FILL), -1)
    lib.oracle_diffusion(I(lay.np), I(7), *lay.range()[1:], *(I(int(s)) for s in switches), ptr(lay.put(fx["area"])),
                         ptr(lay.put(slot % lay.np + 1)), ptr(lay.put(slot // lay.np + 1)), ptr(lay.put(fx["geofac_n2s"], -1)), ptr(lap), ptr(aerosol))
    return {"nabla2": lay.get("nabla2", lap), "aerosol": lay.get("aerosol", aerosol)}


# ---------------------------------------------------------------- cases
def filled(fill, call, *args):
    global FILL
    FILL = fill
    try:
        return call(*args)
    finally:
        FILL = NAN


def agree(name, what, outs):
    if any(not same(np.asarray(outs[0][k]), np.asarray(o[k])) for o in outs[1:] for k in outs[0]):
        raise SystemExit(f"case {name}: {what} differ")
    return outs[0], len(outs)


def layouts(name, fx, call):
    n = fx["aerosol" if "aerosol" in fx else "temp"].shape[0]
    names = ("tight", "padded") + (() if name.startswith("so4") else ("blocked",)) + (("descending",) if name.startswith(("dust2d", "seas")) else ())
    outs = [call(Layout(n, k)) for k in names] + [filled(FINITE, call, Layout(n, "padded"))]
    return agree(name, f"the layouts {names} and the finite filling", outs)


def diffusion_child(lib_path, name, src, dst):
    """One diffusion case in a process of its own.  ``diffusion_memory`` calls ICON with every species on, then with all off."""
    lib = load(lib_path)
    with np.load(src) as z:
        fx = {k: z[k] for k in z.files}
    off = [fx[f"i2daero_{s}"] for s in ("dust", "seas", "anthro")]
    if name == "diffusion_memory":
        run_diffusion(lib, fx, Layout(fx["area"].size, "tight"), (1, 1, 1))
    out, k = layouts(name, fx, lambda lay: run_diffusion(lib, fx, lay, off))
    np.savez(dst, n_layouts=np.int32(k), **out)


def run_case(lib, lib_path, name, fx, tmp):
    family = name.split("_")[0]
    if family == "diffusion":
        np.savez(tmp / "in.npz", **fx)
        subprocess.run([sys.executable, __file__, "diffusion-child", str(lib_path), name, str(tmp / "in.npz"), str(tmp / "out.npz")], check=True)
        with np.load(tmp / "out.npz") as z:
            out = {k: z[k] for k in z.files}
        return out, int(out.pop("n_layouts"))
    drivers = {"so4": run_so4, "anthro": run_anthro, "dust2d": run_dust2d, "seas": run_seas}
    if family in drivers:
        return layouts(name, fx, lambda lay: drivers[family](lib, fx, lay))
    point = {"tables": run_tables, "dust": run_dust, "ssa": run_ssa, "scalars": run_scalars, "rel": run_rel_hum,
             "time": lambda lib, fx: run_time_weights(lib, fx["calendar"], fx["date"])}[family]
    return agree(name, "the two fillings of the outputs", [filled(fill, point, lib, fx) for fill in (NAN, FINITE)])


def check(name, fx, out, ref):
    """The numpy mirror: same NaN slots, 1e-12 of the largest value of each output (vote Q8); indices equal."""
    if sorted(out) != sorted(ref):
        raise SystemExit(f"case {name}: outputs {sorted(out)}, mirror {sorted(ref)}")
    worst = 0.0
    for k, v in out.items():
        v, r = np.asarray(v), np.asarray(ref[k])
        if v.dtype.kind == "i":
            if not np.array_equal(v, r):
                raise SystemExit(f"case {name}: {k}: mirror and oracle disagree at rows {np.flatnonzero((v != r).reshape(v.shape[0], -1).any(axis=1))[:10]}")
            continue
        nan = np.isnan(v)
        if not np.array_equal(nan, np.isnan(r)):
            rows = np.argwhere(nan != np.isnan(r))[:10].tolist()
            raise SystemExit(f"case {name}: {k}: NaN in other slots than the mirror: {rows}")
        if np.isinf(v).any():
            raise SystemExit(f"case {name}: {k}: infinite values")
        if nan.any() and not name.endswith("edges") and "nan_probe" not in name:
            raise SystemExit(f"case {name}: {k}: NaN")
        if (~nan).any():
            e = float(np.max(np.abs(v - r)[~nan]) / max(np.max(np.abs(v[~nan])), 1e-300))
            if not e <= 1e-12:
                raise SystemExit(f"case {name}: {k}: numpy mirror differs from the oracle by {e:.2e} of the largest value")
            worst = max(worst, e)
    if "label" in fx:                                     # which labelled rows hold a NaN, for RULES.md
        rows = {k: [str(s) for s, bad in zip(fx["label"], np.isnan(v).reshape(len(fx["label"]), -1).any(axis=1)) if bad]
                for k, v in out.items() if np.ndim(v) and len(v) == len(fx["label"]) and v.dtype.kind == "f"}
        for k, v in rows.items():
            if v:
                print(f"  {name}/{k}: NaN in {v}")
    return worst


def fixtures_mode(lib_path, outdir, indir=None):
    lib, outdir = load(lib_path), pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if list(outdir.glob("*.npz")):
        raise SystemExit(f"{outdir} already holds fixture files")
    if indir is not None and sorted(p.stem for p in pathlib.Path(indir).glob("*.npz")) != sorted(fixtures.CASES):
        raise SystemExit(f"{indir}: not the {len(fixtures.CASES)} cases of fixtures.py")
    c = constants(lib)
    print("ICON constants", c)
    tmp = outdir / "tmp"
    tmp.mkdir()
    done, census, first = {}, {}, None
    for name in fixtures.CASES:
        with np.errstate(all="ignore"):
            if indir is None:
                fx = fixtures.make(name, c)
            else:
                with np.load(pathlib.Path(indir) / f"{name}.npz") as z:
                    fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
            out, k = run_case(lib, lib_path, name, fx, tmp)
            worst = check(name, fx, out, fixtures.mirror(name, fx, c, census))
        print(f"RESULT {name}: {k} runs (layouts, fillings) BITWISE; outputs {({k: np.shape(v) for k, v in out.items()})}; mirror within {worst:.1e}")
        if name == "tables":
            out.update({f"const_{k}": np.float64(v) for k, v in c.items()})
        if first is None and name == "seas_random":
            first = fixtures.missing({k: list(v) for k, v in census.items()})
        done[name] = {**{f"in_{k}": np.asarray(v) for k, v in fx.items()},
                      **{f"out_{k}": np.ascontiguousarray(v) if np.ndim(v) else v for k, v in out.items()}}
    if not same(done["diffusion_memory"]["out_aerosol"], done["diffusion_111"]["out_aerosol"]):
        raise SystemExit("diffusion_memory: ICON does not keep its coefficients between calls")
    if same(done["diffusion_000"]["out_aerosol"], done["diffusion_000"]["in_aerosol"]):
        raise SystemExit("diffusion_000: the clip at zero did not act with every switch off")
    print("RESULT aerosol_2D_diffusion keeps its coefficients: all switches off after a call with all on == all on: BITWISE")
    for tmpfile in tmp.iterdir():
        tmpfile.unlink()
    tmp.rmdir()
    for site in fixtures.SITES + fixtures.UNREACHABLE:
        print("  arms %-42s <: %6d  =: %4d  >: %6d" % (site, *census.get(site, (0, 0, 0))))
    # the gate itself must be able to fail: before the diffusion cases ran, their sites were unreached
    if "diffusion dust vs 0" not in first:
        raise SystemExit("arm census: the gate does not see an unreached site")
    lacking = fixtures.missing(census)
    if lacking:
        raise SystemExit(f"arm census: one side never reached: {lacking}")
    print(f"RESULT arm census: both sides of all {len(fixtures.SITES)} sites reached")
    for name, arrs in done.items():                       # no file is written unless every case passed
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    names = sorted(p.name for p in a.glob("*.npz"))
    if not names or names != sorted(p.name for p in b.glob("*.npz")):
        print("RESULT compare FAILED: different case files")
        return False
    bad = arrays = 0
    for name in names:
        with np.load(a / name) as za, np.load(b / name) as zb:
            if sorted(za.files) != sorted(zb.files):
                bad += 1
                print(f"DIFF {name}: keys {sorted(set(za.files) ^ set(zb.files))}")
            for k in set(za.files) & set(zb.files):
                arrays += 1
                if not same(za[k], zb[k]):
                    bad += 1
                    print(f"DIFF {name}/{k}")
    print(f"RESULT compare {a} vs {b}: {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({arrays} arrays)")
    return bad == 0


# ---------------------------------------------------------------- ICON's finish() path
def abort_child(which, lib_path):
    load(lib_path).oracle_dust_tables_twice(ptr(np.array(fixtures.GLOBCOVER, dtype=np.int32)), I(int(which == "init_finalize_init")))
    print("RETURNED")


def aborts_mode(lib_path):
    ok = True
    for which, message in (("init_twice", "this_source is already initialized."), ("init_finalize_init", None)):
        r = subprocess.run([sys.executable, __file__, "abort-child", which, str(lib_path)], capture_output=True, text=True)
        text = r.stdout + r.stderr
        if message is None:
            good = r.returncode == 0 and "RETURNED" in text and FINISH not in text
        else:
            good = r.returncode != 0 and message in text and FINISH in text and "RETURNED" not in text
        verdict = ("RETURNED" if message is None else "DIED WITH ICON'S MESSAGE") if good else "FAILED"
        print(f"RESULT abort {which} (mo_aerosol_sources_types.f90:100-101): rc={r.returncode} -> {verdict}")
        if not good:
            print(text)
        ok &= good
    return ok


# ---------------------------------------------------------------- coverage listing
IN_SCOPE = {
    "mo_aerosol_sources.f90": (
        "aerosol_dust_aod_source", "calc_aerosol_dust_correta_fecan1998", "calc_aerosol_dust_corrz0_raupach1993",
        "calc_aerosol_dust_ustart_shaolu2000", "calc_aerosol_dust_mflux_kok2014", "calc_dust_aod", "calc_wgrav", "calc_hsnow_fac",
        "aerosol_ssa_aod_source", "calc_ssa_sst_weighting", "calc_ssa_aod", "get_time_weights", "calc_regression", "calc_anthro_aod",
        "calc_so4_nucleation", "calc_ccrit"),
    "mo_aerosol_sources_types.f90": ("init_aerosol_dust_aod_source",),
    "mo_aerosol_util.f90": ("prog_aerosol_2D_anthro", "prog_aerosol_2D_dust", "prog_aerosol_2D_seas", "aerosol_2D_diffusion"),
    "mo_util_phys.f90": ("calc_ustar", "rel_hum"), "mo_math_laplace.f90": ("nabla2_scalar",),
    "mo_lib_laplace.F90": ("nabla2_scalar_lib",)}


def uncovered_mode(gcov_files):
    """Every unexecuted line and never-taken branch inside the routines in scope.  Line numbers are those of the compiled
    files: ICON's own for the files compiled whole, the generated extract's for mo_util_phys and mo_math_laplace."""
    total, found = 0, set()
    for path in map(pathlib.Path, gcov_files):
        source = path.name.removesuffix(".gcov")
        rows = []                                         # [count, lineno, text, [branch outcomes]]
        for line in path.read_text().splitlines():
            m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
            if m and m[2] != "0":
                rows.append([m[1], int(m[2]), m[3], []])
            elif line.startswith("branch") and rows:
                rows[-1][3].append(line.split(None, 2)[2])
        for name in IN_SCOPE[source]:
            beg = [i for i, r in enumerate(rows) if re.match(rf"\s*(ELEMENTAL\s+)?(SUBROUTINE|FUNCTION)\s+{name}\b", r[2], re.I)]
            end = [i for i, r in enumerate(rows) if re.match(rf"\s*END\s+(SUBROUTINE|FUNCTION)\s+{name}\b", r[2], re.I)]
            if len(beg) != 1 or len(end) != 1:
                raise SystemExit(f"{path}: {name}: start {beg}, end {end}")
            found.add((source, name))
            body = rows[beg[0]:end[0] + 1]
            executable = [r for r in body if r[0] != "-"]
            if not any(r[0][0].isdigit() for r in executable):
                raise SystemExit(f"{path}: no executed line in {name} (missing .gcda?)")
            lines = [r for r in body if r[0].startswith(("#", "="))]
            branches = [(r, i, o) for r in body for i, o in enumerate(r[3])]
            dead = [(r, i, o) for r, i, o in branches if o.startswith(("never executed", "taken 0"))]
            total += len(lines) + len(dead)
            print(f"== {name} ({source}:{body[0][1]}): {len(lines)} of {len(executable)} executable lines not executed; "
                  f"{len(dead)} of {len(branches)} branch outcomes never taken")
            for r in lines:
                print(f"  LINE   {r[1]}: not executed |{r[2].rstrip()}")
            for r, i, o in dead:
                print(f"  BRANCH {r[1]}#{i}: {o} |{r[2].rstrip()}")
    want = {(s, n) for s, names in IN_SCOPE.items() for n in names}
    if found != want:
        raise SystemExit(f"gcov files lack the routines {sorted(want - found)}")
    print(f"RESULT uncovered: {total} entries in {len(found)} routines")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(args[0], args[1])
    elif mode == "replay":
        fixtures_mode(args[0], args[2], indir=args[1])
    elif mode == "compare":
        sys.exit(0 if compare_mode(*args) else 1)
    elif mode == "aborts":
        sys.exit(0 if aborts_mode(args[0]) else 1)
    elif mode == "abort-child":
        abort_child(*args)
    elif mode == "diffusion-child":
        diffusion_child(*args)
    elif mode == "uncovered":
        uncovered_mode(args)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
