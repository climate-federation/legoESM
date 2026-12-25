"""Run the compiled ICON wind, thermodynamic and convection diagnostics, or compare / inspect the results.

    python run_oracle.py fixtures <liboracle.so> <outdir> [r8]         # build the inputs (fixtures.py), run, check, write
    python run_oracle.py replay <liboracle.so> <indir> <outdir> [r8]   # rerun the inputs stored in <indir>
    python run_oracle.py compare <dirA> <dirB> [r8]                    # bitwise, every array of every case
    python run_oracle.py selftest <dir_oracle> <dir_r8>                # planted differences: every gate can fail
    python run_oracle.py uncovered <extract_manifest> <x.gcov>...      # unexecuted lines, never-taken branches
    python run_oracle.py minmax <extract_manifest> <x.f90> <objdump>   # operand order of every MAX / MIN

Each case is one <case>.npz: inputs ``in_*`` (one row per column, level index 0 = model top), settings ``set_*``, ICON
outputs ``out_*``.  Level, column and parent numbers are ICON's own 1-based ones.  Every case runs in two layouts (vote
Q6): one block whose first two and last slots are NaN guard columns outside i_startidx..i_endidx, and every column alone;
the outputs must be bitwise equal and the guard slots must keep the caller's pre-fill or the value ICON writes to the
whole array.  The two diagnostics that read neighbouring cells (wdur / wup_mask, lpi_env) run in the block only.
"""
import ctypes
import math
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures as fxm  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NAN = float("nan")
POISON = np.iinfo(np.int32).min
CONSTANTS = ("grav", "rd", "cpd", "rdv", "o_m_rdv", "vtmpc1", "tmelt", "alvdcp", "pi")
NEIGHBOUR_OUT = ("wdur", "wup_mask", "lpi_env")


def gate(cond, what):
    if not cond:
        raise SystemExit(f"HARNESS GATE FAILED: {what}")


def ptr(a):
    gate(a.flags.f_contiguous and a.dtype in (np.float64, np.int32), "Fortran-contiguous float64 or int32 array expected")
    return a.ctypes.data_as(P)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


class Icon:
    """The compiled library with ICON's constants for one saturation coefficient set."""

    def __init__(self, path, itype=1):
        self.lib = ctypes.CDLL(str(path))
        gate(self.lib.oracle_init(I(itype)) == 0, "oracle_init: wp is not c_double, or ICON refused the coefficient set")
        c = np.zeros(len(CONSTANTS))
        self.lib.oracle_constants(ptr(c))
        self.c = dict(zip(CONSTANTS, c.tolist()))

    def esat(self, t):
        t = np.array(t, dtype=np.float64).ravel()
        out = np.full(t.size, NAN)
        self.lib.oracle_esat_water(I(t.size), ptr(t), ptr(out))
        return out


def run_block(lib, fx, cols, guard):
    """Every routine on the columns ``cols`` with ``guard`` = (before, after) NaN columns around them."""
    n, (lo, hi) = len(cols), guard
    np_, nlev = n + lo + hi, fx["temp"].shape[1]
    b = {}
    for k in fxm.LEVEL_IN + fxm.COLUMN_REAL + fxm.COLUMN_INT:
        a = np.asarray(fx[k])
        full = np.full((np_,) + a.shape[1:], POISON if a.dtype.kind == "i" else NAN, dtype=a.dtype, order="F")
        full[lo:lo + n] = a[cols]
        b[k] = full
    # position 1 (grid-scale qv) stays NaN: no routine reads it
    tracer = np.full((np_, nlev, 9), NAN, order="F")
    for j, k in enumerate(fxm.TRACER):
        tracer[:, :, j + 1] = b[k]
    tot = np.asfortranarray(np.stack([b[k] for k in fxm.TOT], axis=2))
    lib.oracle_set_state(I(np_), I(nlev), I(lo + 1), I(lo + n), *(ptr(b[k]) for k in (
        "z_ifc", "z_mc", "ddqz_z_full", "w", "rho", "exner", "theta_v", "temp", "pres", "u", "v", "vor", "clc")),
        ptr(tracer), ptr(tot), *(ptr(b[k]) for k in ("cosmu0", "k950", "ktype", "mbas_con", "mtop_con")))
    out = {}

    def call(name, args, fields):
        """fields: {output: (pre-fill array, value ICON writes to the whole array first, or None)}"""
        arrs = [np.array(fill, order="F") for fill, _ in fields.values()]
        getattr(lib, name)(*args, *(ptr(a) for a in arrs))
        edge = np.r_[0:lo, lo + n:np_]
        for (key, (fill, whole)), a in zip(fields.items(), arrs):
            want = fill[edge] if whole is None else np.full_like(fill[edge], whole)
            gate(a[edge].tobytes() == want.tobytes(), f"{name}/{key}: guard columns hold {a[edge]}")
            out[key] = np.ascontiguousarray(a[lo:lo + n])

    def blank(*shape):
        return np.full((np_,) + shape, NAN, order="F")

    def many(key, rows, fn):
        """One call per settings row (each leaves its result in ``_``); the results become the columns of ``key``."""
        res = []
        for row in rows:
            fn(row)
            res.append(out.pop("_"))
        out[key] = np.stack(res, axis=1)

    def lpi(row):
        call("oracle_lpi", (k0, I(row[0]), I(row[1]), I(fx["limited_area"])), {"_": (blank(), 0.0)})

    k0 = I(fx["kstart_moist"])
    slev, elev = fx["omega_lev"]
    call("oracle_omega", (I(0), I(0)), {"omega": (blank(nlev), None)})
    call("oracle_omega", (I(slev), I(nlev + elev)), {"omega_sub": (blank(nlev), None)})
    many("lpi", fx["lpi"], lpi)
    many("ceiling", fx["ceiling"], lambda i: call("oracle_ceiling", (k0, I(i)), {"_": (blank(), None)}))
    call("oracle_shallow_heights", (), {"hbas_sc": (blank(), None), "htop_sc": (blank(), None)})
    many("uh_max", range(len(fx["uh_layers"])), lambda j: call(
        "oracle_uh_max", tuple(D(z) for z in fx["uh_layers"][j]), {"_": (b["inc_uh_max"][:, j], None)}))
    call("oracle_cell_tracks", (), {"vorw_ctmax": (b["inc_vorw_ctmax"], None), "w_ctmax": (b["inc_w_ctmax"], None)})
    sun = {k: [] for k in ("dursun", "dursun_m", "dursun_r")}
    inc = {k: np.ascontiguousarray(b[f"inc_{k}"][lo:lo + n]) for k in sun}
    for scaling, thresh, width in fx["dursun"]:
        for nopt in (0, 1, 2):
            call("oracle_dursun", (I(nopt), D(fx["dt_phy"]), D(scaling), D(thresh), D(width), D(fx["zsct"]),
                                   *(ptr(b[k]) for k in ("swflxsfc", "swflx_up_sfc", "swflx_dn_sfc_diff", "twater"))),
                 {f"_{nopt}{k}": (b[f"inc_{k}"], None) for k in sun})
        full = {k: out.pop(f"_2{k}") for k in sun}
        for nopt, present in ((0, ("dursun",)), (1, ("dursun", "dursun_m"))):
            for k in sun:                           # absent optional fields stay, the others do not depend on them
                gate(same(out.pop(f"_{nopt}{k}"), full[k] if k in present else inc[k]), f"dursun with {nopt} optional fields: {k}")
        for k in sun:
            sun[k].append(full[k])
    out.update({k: np.stack(v, axis=1) for k, v in sun.items()})
    heights = np.array(fx["wshear_heights"], dtype=np.float64)
    call("oracle_wshear", (I(heights.size), ptr(heights)), {k: (blank(heights.size), 0.0) for k in ("wshear_u", "wshear_v")})
    call("oracle_lapserate", tuple(D(p) for p in fx["lapserate"]), {"lapserate": (blank(), 0.0)})
    heights = np.array(fx["srh_heights"], dtype=np.float64)
    call("oracle_srh", (I(heights.size), ptr(heights), *(D(z) for z in fx["srh_layers"])), {"srh": (blank(heights.size), 0.0)})
    many("vis", fx["vis"], lambda row: call("oracle_visibility", tuple(I(x) for x in row), {"_": (blank(), None)}))
    call("oracle_inversion_height", (k0,), {"inv_height": (blank(), None), "low_ent_zone": (blank(), None)})
    if lo:                                          # the block layout: the cells have neighbours
        nbr = np.where(b["neighbor_idx"] == POISON, POISON, b["neighbor_idx"] + lo)
        nbr = np.asfortranarray(nbr, dtype=np.int32)
        call("oracle_updraft_duration", (D(fx["dtime"]), ptr(nbr)),
             {"wdur": (b["inc_wdur"], None), "wup_mask": (b["inc_wup_mask"], None)})
        npar, nmax = np.shape(fx["environ_idx"])
        child, env = np.asfortranarray(fx["child_idx"] + np.int32(lo)), np.asfortranarray(fx["environ_idx"])
        area = np.asfortranarray(fx["area_norm"])
        lib.oracle_set_parents(I(npar), I(nmax), ptr(child), ptr(env), ptr(area))
        many("lpi_env", fx["lpi"], lpi)
    return out


def run_case(lib, fx):
    ncol = fx["temp"].shape[0]
    block = run_block(lib, fx, np.arange(ncol), (2, 1))
    alone = [run_block(lib, fx, np.array([i]), (0, 0)) for i in range(ncol)]
    for k in block:
        if k not in NEIGHBOUR_OUT:
            gate(same(block[k], np.concatenate([a[k] for a in alone])), f"{k}: one block with guard columns == single columns")
    return block


# ------------------------------------------------------------------ checks of the design
def updraft_fraction(fx, tmelt):
    """What the neighbour average of compute_field_lpi gives: the share of cells with an updraft of at least 0.5 m/s between
    -20 and 0 C among the children of the neighbouring parents.  Written from the ICON text; checked against ICON below."""
    k = np.arange(fx["temp"].shape[1]) >= fx["kstart_moist"] - 1
    w_c = 0.5 * (fx["w"][:, :-1] + fx["w"][:, 1:])
    flag = (k & (fx["temp"] <= tmelt) & (fx["temp"] >= tmelt - 20.0) & (w_c >= 0.5)).any(axis=1).astype(int)
    per_parent = flag[fx["child_idx"] - 1].sum(axis=1)
    counts = fx["area_norm"] > 1.0e-7
    frac = np.where(counts, per_parent[fx["environ_idx"] - 1], 0).sum(axis=1) / (4 * counts.sum(axis=1))
    out = np.zeros(flag.size)
    out[fx["child_idx"] - 1] = frac[:, None]
    return flag, out


def check_lpi(fx, out, tmelt):
    flag, frac = updraft_fraction(fx, tmelt)
    gate(same(out["lpi_env"], np.where(frac[:, None] < 0.5, 0.0, out["lpi"])),
         "lpi with neighbours == column integral where the updraft fraction is at least 0.5, else 0")
    gate((out["lpi"][flag == 0] == 0.0).all(), "no updraft of 0.5 m/s, no LPI: the self-neighbour run is the column integral")
    pos = out["lpi"].max(axis=1) > 0.0
    print(f"  lpi > 0 in {int(pos.sum())} columns; of these the updraft fraction is below / exactly / above 0.5 in "
          f"{[int((pos & x).sum()) for x in (frac < 0.5, frac == 0.5, frac > 0.5)]}")
    return pos & (frac < 0.5), pos & (frac == 0.5)


R8_COLUMN, R8_TWIN = "gradient between REAL(8) and REAL(4) limit", "gradient above REAL(4) limit"
TIES = (   # (column on the threshold, its neighbour one ulp away, {output: which of its settings must differ})
    ("T = tmelt", "T = tmelt +ulp", {"lpi": (0, 1, 2)}),
    ("T = tmelt-20", "T = tmelt-20 -ulp", {"lpi": (0, 1, 2)}),
    ("w = 0.5", "w = 0.5 -ulp", {"lpi": (0, 1, 2)}),
    ("storm, dry updraft w = 0.5 beside it", "storm, dry updraft w = 0.5 -ulp beside it", {"lpi_env": (0, 1, 2)}),
    ("clc = 0.5", "clc = 0.5 +ulp", {"ceiling": (0, 1)}),
    ("w at 10000 m", "w at 10000 m +ulp", {"w_ctmax": None}),
    ("base", "top level +ulp", {"wshear_u": (2,), "wshear_v": (2,)}),
    ("500 hPa = top level", "500 hPa = top level -ulp", {"lapserate": None}),
    ("w = 10", "w = 10 -ulp", {"wdur": None, "wup_mask": None}),
    ("net shortwave = 1e-4", "net shortwave = 1e-4 +ulp", {"dursun_m": (0, 1)}),
    ("cosmu0 = 1e-9", "cosmu0 = 1e-9 +ulp", {"dursun": (0, 1)}),
    ("incoming maximum = -", "incoming maximum = - and one ulp less", {"uh_max": (0, 1, 2), "vorw_ctmax": None}),
    ("rh = 40.0", "rh = 40.0 next", {"vis": (0,)}),
    ("rh = 98.2", "rh = 98.2 next", {"vis": (0,)}),
    (R8_COLUMN, R8_TWIN, {"inv_height": None}),
)


def check_ties(fx, out):
    at = {str(label): i for i, label in enumerate(fx["label"])}
    gate(len(at) == len(fx["label"]), "column labels are unique")
    failed = 0
    for tie, other, keys in TIES:
        for key, which in keys.items():
            for j in (which or (None,)):
                a, b = (float(out[key][at[x]] if j is None else out[key][at[x], j]) for x in (tie, other))
                ok = abs(a - b) > 1.0e-6 * max(abs(a), abs(b))
                failed += not ok
                print(f"  tie [{tie}] / [{other}]: {key}{'' if j is None else f'[{j}]'} {a:.9g} / {b:.9g}{'' if ok else '  NOT VISIBLE'}")
    gate(failed == 0, f"{failed} designed ties are not visible in ICON's output")
    print(f"RESULT ties: all {len(TIES)} designed ties visible in ICON's output")
    ramp = {key: [int(((x > 0.0) & (x < fx["dt_phy"])).sum()) for x in (out[key] - fx[f"inc_{key}"][:, None]).T] for key in ("dursun", "dursun_m")}
    print(f"RESULT sunshine ramp: columns inside it, per setting: {ramp}")
    gate(min(min(v) for v in ramp.values()) >= 3, "three columns or more inside every sunshine ramp")
    i = at["w = 10"]
    added = float(out["wdur"][i] - fx["inc_wdur"][i])
    print(f"RESULT updraft duration: a time step of {fx['dtime']} s adds {added} s")
    gate(added == math.floor(fx["dtime"]) and added != fx["dtime"], "ICON adds the INTEGER part of the time step (vote Q12)")


LOG_TERM = {4: float(np.float32(-math.log(float(np.float32(0.02))))), 8: -math.log(0.02)}      # -log(0.02) by kind


def literal_check(fx, out, promoted):
    """The visibility in ice fog has a closed form; it shows which value of -log(0.02) the build uses (vote Q8)."""
    i = [str(x) for x in fx["label"]].index("ice fog in daylight")
    conc = max(q * rho * 1000.0 for q, rho in zip(fx["tot_qi"][i, -3:].tolist(), fx["rho"][i, -3:].tolist()))
    log_term = LOG_TERM[8 if promoted else 4]
    want, got = log_term / (327.8 * conc + 1.0e-10) * 1000.0, float(out["vis"][i, 0])
    print(f"RESULT -log(0.02) as REAL({8 if promoted else 4}) = {log_term!r}: visibility {got!r} m, closed form {want!r} m")
    gate(abs(got - want) <= 1.0e-15 * want, "the visibility in ice fog follows the closed form")


def census(fx, out):
    n, agl = len(fx["label"]), fx["z_mc"] - fx["z_ifc"][:, -1:]
    p3, dt = fx["pres"][:, -3], fx["dt_phy"]

    def count(*masks):
        return [int(np.sum(m)) for m in masks]
    default = (fx["z_mc"][:, 0], fx["z_ifc"][:, -1] + 16000.0)          # what ICON returns without a cloud base
    print(f"  ceiling found, variants 1 and 2: {count(*(out['ceiling'][:, j] != default[j] for j in (0, 1)))} of {n}; shallow convection "
          f"{count(fx['ktype'] == 2)[0]}; new maximum in uh_max {count(*(out['uh_max'] != fx['inc_uh_max']).T)}, vorw_ctmax "
          f"{count(out['vorw_ctmax'] != fx['inc_vorw_ctmax'])[0]}, w_ctmax {count(out['w_ctmax'] != fx['inc_w_ctmax'])[0]}")
    for key in ("dursun", "dursun_m"):
        add = out[key] - fx[f"inc_{key}"][:, None]
        print(f"  {key}: columns with none / a part / all of the time step, per setting: "
              f"{[count(x == 0.0, (x > 0.0) & (x < 0.999 * dt), x >= 0.999 * dt) for x in add.T]}")
    r = out["dursun_r"]
    print(f"  dursun_r at 0 / inside / at 100: {count(r == 0.0, (r > 0.0) & (r < 100.0), r == 100.0)}; updraft of 10 m/s in "
          f"{count(out['wup_mask'] == 1)[0]}, wdur > 0 in {count(out['wdur'] > 0.0)[0]}; wind shear 0 in {count(*(out['wshear_u'] == 0.0).T)}")
    print(f"  lapse rate: upper / lower pressure limited in {count(p3 < fx['lapserate'][0], p3 < fx['lapserate'][1])}, zero in "
          f"{count(out['lapserate'] == 0.0)[0]}; visibility < 1 km in {count(*(out['vis'] < 1000.0).T)}, > 10 km in "
          f"{count(*(out['vis'] > 10000.0).T)}; inversion in {count(out['inv_height'] > -99.0)[0]}; lowest full level "
          f"{agl[:, -1].min():.0f}-{agl[:, -1].max():.0f} m above ground")


def process(name, fx, lib_path):
    icon = Icon(lib_path, fx["itype"])
    out = run_case(icon.lib, fx)
    want_nan = np.zeros_like(out["srh"], dtype=bool)
    if name == "calm_wind":                                       # no shear vector: 0/0 in ICON (vote Q9)
        want_nan[[0, 1, 3]] = True
    gate(np.array_equal(np.isnan(out["srh"]), want_nan) and not np.isinf(out["srh"]).any(), f"{name}: srh is NaN exactly where the shear is 0")
    slev, elev = fx["omega_lev"]
    lev = np.arange(out["omega"].shape[1])
    inside = (lev >= slev - 1) & (lev < lev.size + elev)
    gate(np.isnan(out["omega_sub"][:, ~inside]).all() and np.array_equal(out["omega_sub"][:, inside], out["omega"][:, inside]),
         "omega on a level range == the full field there, nothing written elsewhere")
    bad = [k for k, v in out.items() if k not in ("srh", "omega_sub") and v.dtype.kind == "f" and not np.isfinite(v).all()]
    gate(not bad, f"case {name}: non-finite {bad}")
    print(f"case {name}: {fx['temp'].shape[0]} columns x {fx['temp'].shape[1]} levels, block with guards == single columns: BITWISE; "
          f"{len(out)} outputs; srh undefined (NaN) in {int(want_nan.any(axis=1).sum())} columns")
    census(fx, out)
    env = check_lpi(fx, out, icon.c["tmelt"])
    arrs = {f"in_{k}": np.asarray(fx[k]) for k in fxm.INPUTS}
    arrs.update({f"set_{k}": np.asarray(fx[k], dtype=np.int32 if k in fxm.INT_SET else np.float64) for k in fxm.SETTINGS})
    arrs.update({f"out_{k}": v for k, v in out.items()})
    return arrs, env


def set_incoming_maxima(lib_path, fx, name):
    """Two columns of ``thresholds``: incoming uh_max and vorw_ctmax = minus ICON's own new value, and one ulp less; in
    ``smooth_bands``: smaller by a part of the smoothing band."""
    out = run_case(Icon(lib_path, fx["itype"]).lib, fx)
    change = {"incoming maximum = -": lambda x: x, "incoming maximum = - and one ulp less": lambda x: np.nextafter(x, 0.0)}
    if name == "smooth_bands":
        change = {f"incoming maximum:{part}": lambda x, part=part: fxm.below(x, part) for part in fxm.PARTS}
    for label, smaller in change.items():
        i = [str(x) for x in fx["label"]].index(label)
        for key in ("uh_max", "vorw_ctmax"):
            gate(np.all(out[key][i] != 0.0), f"{label}: {key} is not zero")
            fx[f"inc_{key}"][i] = smaller(-out[key][i])
    return fx


def load_case(path):
    with np.load(path) as z:
        fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        fx.update({k[4:]: z[k].tolist() for k in z.files if k.startswith("set_")})
    return fx


def write_mode(lib_path, outdir, indir, promoted):
    outdir = pathlib.Path(outdir)
    gate(not list(outdir.glob("*.npz")), f"{outdir} holds no fixture files yet")
    for itype in (1, 2):
        print(f"ICON constants, itype_satpres_coeffs {itype}: {Icon(lib_path, itype).c}")
    done, env = {}, []
    for name in fxm.CASES:
        if indir is None:
            fx = fxm.make(name, Icon(lib_path, 2 if name == "alt" else 1))
            if name in ("thresholds", "smooth_bands"):
                fx = set_incoming_maxima(lib_path, fx, name)
        else:
            fx = load_case(pathlib.Path(indir) / f"{name}.npz")
        done[name], e = process(name, fx, lib_path)
        env.append(e)
        if name == "thresholds":
            out = {k[4:]: v for k, v in done[name].items() if k.startswith("out_")}
            literal_check(fx, out, promoted)
            if not promoted:
                check_ties(fx, out)
    gate(all(sum(int(e[j].sum()) for e in env) > 0 for j in (0, 1)), "the updraft fraction is below 0.5 and exactly 0.5 where the LPI is positive")
    outdir.mkdir(parents=True, exist_ok=True)       # no file is written unless every case passed
    for name, arrs in done.items():
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")
    return True


# ------------------------------------------------------------------ comparisons
R8_DIFFERS = sorted([f"{c}/out_vis" for c in ("soundings", "alt", "free_random", "thresholds", "low_start", "smooth_bands")]
                    + ["thresholds/out_inv_height", "thresholds/out_low_ent_zone"])
PLANTS = ("one ulp", "missing case", "missing array")


def plant_in(plant, stem, x):
    """A deliberate difference in the second run, for the self-test."""
    if plant == "one ulp" and stem == "soundings":
        x["out_ceiling"] = x["out_ceiling"].copy()
        x["out_ceiling"][3, 0] = np.nextafter(x["out_ceiling"][3, 0], np.inf)
    elif plant == "missing array" and stem == "soundings":
        del x["out_omega"]
    elif plant == "large visibility error" and stem == "alt":
        x["out_vis"] = x["out_vis"] * 1.001
    elif plant == "inversion of another column" and stem == "thresholds":
        x["out_inv_height"] = x["out_inv_height"].copy()
        x["out_inv_height"][0] = 1.0
    elif plant == "wrong height in the designed column" and stem == "thresholds":
        x["out_low_ent_zone"] = np.where(x["in_label"] == R8_COLUMN, 12345.0, x["out_low_ent_zone"])


def compare(a, b, r8=False, plant=None, quiet=False):
    """Bitwise, identical sets of arrays.  r8: the -fdefault-real-8 build promotes the two default-REAL objects of the
    routines, so exactly the arrays R8_DIFFERS must differ: the visibility by at most 1.25 times the relative difference of
    the two values of -log(0.02) (1.59e-8; the night factor (vis/0.05)**0.25 of variants 2 and 3 adds the quarter), and in
    ``thresholds`` the inversion of the ONE column between the two values of the lapse limit, which then gets the heights of
    its twin above both values."""
    say = (lambda *_: None) if quiet else print
    a, b = pathlib.Path(a), pathlib.Path(b)
    names = [sorted(f.stem for f in d.glob("*.npz")) for d in (a, b)]
    if plant == "missing case":
        names[1].remove("alt")
    if names != [sorted(fxm.CASES)] * 2:
        say(f"RESULT compare FAILED: case files {names}")
        return False
    diff, broken, wrong, count, largest = [], [], [], 0, 0.0
    for stem in names[0]:
        with np.load(a / f"{stem}.npz") as za, np.load((a if plant == "identical" else b) / f"{stem}.npz") as zb:
            xa, xb = dict(za), dict(zb)
        plant_in(plant, stem, xb)
        count += len(xa)
        broken += [f"{stem}/{k}" for k in sorted(set(xa) ^ set(xb))]
        for k in sorted(set(xa) & set(xb)):
            if same(xa[k], xb[k]):
                continue
            if xa[k].shape != xb[k].shape or xa[k].dtype != xb[k].dtype:
                broken.append(f"{stem}/{k}")
                continue
            diff.append(f"{stem}/{k}")
            if r8 and k == "out_vis":
                largest = max(largest, float(np.max(np.abs(xb[k] / xa[k] - 1.0))))
            elif r8:
                label, want = xa["in_label"].tolist(), xa[k].copy()
                if R8_COLUMN in label:
                    want[label.index(R8_COLUMN)] = want[label.index(R8_TWIN)]
                if not same(want, xb[k]):
                    wrong.append(f"{stem}/{k}")
    for k in broken:
        say(f"MISSING OR OF ANOTHER SHAPE {k}")
    if r8:
        ok = diff == R8_DIFFERS and not broken and not wrong and largest <= 1.25 * (LOG_TERM[4] / LOG_TERM[8] - 1.0) * (1.0 + 1.0e-6)
        say(f"RESULT r8 control: differs in {diff}, visibility by at most {largest:.3g} relative -> "
            f"{'AS DESIGNED, BITWISE elsewhere' if ok else 'FAILED'} ({count} arrays)")
        return ok
    for k in diff:
        say(f"DIFF {k}")
    bad = len(diff) + len(broken)
    say(f"RESULT compare {a} vs {b}: {'BITWISE' if not bad else f'{bad} arrays differ'} ({count} arrays)")
    return not bad


def selftest(d_oracle, d_r8):
    """Planted differences: every gate must reject what it is there to reject."""
    res = {f"plain, {p}": compare(d_oracle, d_oracle, plant=p, quiet=True) for p in PLANTS}
    res.update({f"r8, {p}": compare(d_oracle, d_r8, r8=True, plant=p, quiet=True)
                for p in PLANTS + ("identical", "large visibility error", "inversion of another column", "wrong height in the designed column")})
    for k, accepted in res.items():
        print(f"selftest [{k}]: {'ACCEPTED BY MISTAKE' if accepted else 'rejected'}")
    clean = compare(d_oracle, d_oracle, quiet=True) and compare(d_oracle, d_r8, r8=True, quiet=True)
    ok = clean and not any(res.values())
    print(f"RESULT selftest: {len(res)} planted differences rejected, clean pairs accepted" if ok else "RESULT selftest FAILED")
    return ok


# ------------------------------------------------------------------ coverage
def uncovered(manifest, gcovs):
    """Every unexecuted line and never-taken branch outcome of the extracted routines, with ICON line numbers."""
    icon_line = {m[0]: int(m[1]) for m in re.findall(r"routine (\w+) line (\d+)", pathlib.Path(manifest).read_text())}
    start = re.compile(r"\s*(?:ELEMENTAL\s+)?(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(", re.I)
    total, found = [0, 0], []
    for path in gcovs:
        rows = []                                                          # [count, line number, text, [branch outcomes]]
        for line in pathlib.Path(path).read_text().splitlines():
            m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
            if m and m[2] != "0":
                rows.append([m[1], int(m[2]), m[3], []])
            elif line.startswith("branch") and rows:
                rows[-1][3].append(line.split(None, 2)[2])
        for i, r in enumerate(rows):
            m = start.match(r[2])
            if not m:
                continue
            name = m[1]
            end = next(j for j in range(i, len(rows)) if re.match(r"\s*END\s+(SUBROUTINE|FUNCTION)\b", rows[j][2], re.I))
            body, shift = rows[i:end + 1], icon_line[name] - r[1]
            found.append(name)
            executable = [x for x in body if x[0] != "-"]
            dead_lines = [x for x in body if x[0].startswith(("#", "="))]
            branches = [(x, n, o) for x in body for n, o in enumerate(x[3])]
            dead = [(x, n, o) for x, n, o in branches if o.startswith(("never executed", "taken 0"))]
            gate(any(x[0][0].isdigit() for x in executable) and branches, f"{name}: executed lines and branch data (missing .gcda?)")
            total[0] += len(dead_lines)
            total[1] += len(dead)
            print(f"== {name} ({icon_line[name]}-{body[-1][1] + shift}): {len(dead_lines)} of {len(executable)} executable lines "
                  f"not executed; {len(dead)} of {len(branches)} branch outcomes never taken")
            for x in dead_lines:
                print(f"  LINE   {x[1] + shift}: not executed |{x[2].rstrip()}")
            for x, n, o in dead:
                print(f"  BRANCH {x[1] + shift}#{n}: {o} |{x[2].rstrip()}")
    gate(sorted(found) == sorted(icon_line), f"gcov files hold {sorted(found)}, the manifest {sorted(icon_line)}")
    print(f"RESULT uncovered: {total[0]} lines and {total[1]} branch outcomes in {len(found)} routines")
    return True


# ------------------------------------------------------------------ MAX / MIN operand order
def origin(code, i, reg, depth=0):
    """Where the value of an SSE register comes from, reading backwards from instruction ``i`` of -O0 code."""
    for j in range(i - 1, max(i - 400, -1), -1):
        op, _, rest = code[j].partition(" ")
        rest = rest.strip()
        src, _, dst = rest.rpartition(",")
        if dst != reg or op.startswith(("ucomi", "comi")):
            continue
        if op == "pxor":
            return "0.0"
        if op == "movapd":
            return origin(code, j, src, depth)
        if op == "movsd" and re.fullmatch(r"-0x[0-9a-f]+\(%rbp\)", src):       # a local variable or a temporary
            for k in range(j - 1, max(j - 400, -1), -1):
                if re.fullmatch(rf"movsd\s+(%xmm\d+),{re.escape(src)}", code[k]) and depth < 3:
                    return f"local {src} = {origin(code, k, code[k].split()[1].split(',')[0], depth + 1)}"
            return f"local {src}"
        if op == "movsd" and "(%rip)" in src:
            return "constant"
        if op == "movsd":
            base = src.strip("()").split(",")[0]
            for k in range(j - 1, max(j - 12, -1), -1):
                if code[k].endswith("," + base):
                    last = code[k]
                    return f"via pointer {last.split()[1].split(',')[0]}" if last.startswith("mov ") else "array element"
            return "memory"
        if op in ("maxsd", "minsd", "addsd", "subsd", "mulsd", "divsd", "cvtss2sd", "cvtsi2sd"):
            return f"{op} {src}"
        return op
    return "?"


def minmax(manifest, source, objdump):
    """One line per maxsd / minsd: ICON line, (p, q) with MAX = p > q ? p : q and MIN = p < q ? p : q, statement text."""
    icon_line = {m[0]: int(m[1]) for m in re.findall(r"routine (\w+) line (\d+)", pathlib.Path(manifest).read_text())}
    text = pathlib.Path(source).read_text().splitlines()
    start = re.compile(r"\s*(?:ELEMENTAL\s+)?(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(", re.I)
    shift = {m[1]: icon_line[m[1]] - i for i, l in enumerate(text, 1) for m in [start.match(l)] if m}
    code, where, fn, line, n = [], [], "?", 0, 0
    for l in pathlib.Path(objdump).read_text().splitlines():
        m = re.match(r"[0-9a-f]+ <.*_MOD_(\w+)>:", l)
        if m:
            fn = m[1]
        m = re.match(r"\S+\.f90:(\d+)", l)
        if m:
            line = int(m[1])
        m = re.match(r"\s+[0-9a-f]+:\t(?!\s*R_X86)(.*)$", l)
        if m:
            code.append(re.sub(r"\s+", " ", m[1].split("#")[0]).strip())
            where.append((fn, line))
    print("# MAX(a,b) and MIN(a,b) of gfortran 10.2 -O0: MAX = p > q ? p : q, MIN = p < q ? p : q (AT&T maxsd q,p).")
    names = {k.lower(): k for k in shift}
    for i, c in enumerate(code):
        op, _, rest = c.partition(" ")
        if op not in ("maxsd", "minsd"):
            continue
        n += 1
        q, p = rest.split(",")
        fn, line = where[i]
        print(f"{fn}:{line + shift[names[fn]]} {op[:3].upper()} p = {origin(code, i, p)} | q = {origin(code, i, q)} | {text[line - 1].strip()[:110]}")
    print(f"# {n} sites")
    gate(n > 0, "MAX / MIN sites found")
    return True


def main(mode, *args):
    r8 = bool(args) and args[-1] == "r8"
    args = args[:-1] if r8 else args
    if mode == "fixtures":
        return write_mode(args[0], args[1], None, r8)
    if mode == "replay":
        return write_mode(args[0], args[2], args[1], r8)
    if mode == "compare":
        return compare(*args, r8=r8)
    if mode == "selftest":
        return selftest(*args)
    if mode == "uncovered":
        return uncovered(args[0], args[1:])
    if mode == "minmax":
        return minmax(*args)
    raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:]) else 1)
