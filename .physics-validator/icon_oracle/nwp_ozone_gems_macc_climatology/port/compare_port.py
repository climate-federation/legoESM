"""JAX port (radiation/ozone_icon_nwp.py) against the banked compiled-ICON fixtures, bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--numpy-libm] [--mutants]

Every ``out_*`` array of the eight files is computed by the port at the hard limit.  The static
set-up's sin/cos/pow are glibc's (``math``), as in the compiled code; ``--numpy-libm`` keeps NumPy's.
The two set-up cases with an irad_o3 that has no table climatology must be refused by the port
(counted apart from the arrays).  Of ICON's time weights the month labels 1..12 and the years are not
compared: the port does not compute them, o3_timeint does not read them.
In the cases ICON aborts in there is no ICON ozone; they are counted apart (ABORTED).  ICON's search,
its loops written out in ``icon_search``, says what the port must return: NaN in exactly the columns
with a tropopause but no 100 hPa level, the banked ozone without coupling in the columns without a
tropopause.  Columns with both have no reference; they are not compared (random_columns.py compares
such cases with ICON column by column).  ``--mutants`` plants one-site faults (MUTANTS) in the port's
source, one at a time, and requires every one of them to break a comparison that is bitwise without it.
"""
import argparse
import math
import pathlib
import sys
import types

import jax
import numpy as np
from legoesm.atmosphere.physics.radiation import ozone_icon_nwp as PORT

from legoesm import constants

ABORTED = "o3 (ICON aborts)"
# name -> (text of the port, replacement); each site occurs exactly once
MUTANTS = {
    "month_29_february": ("idy = 27 if idy == 28 else idy", "idy = idy"),
    "table_antarctic_fall": ("_ANTARCTIC_LOWER_PA, _ANTARCTIC_LOWER_FALL_PA)", "_ANTARCTIC_LOWER_PA)"),
    "spline_grouping": ("3.0 * o - 2.0 * z1 - z2)", "3.0 * o - (2.0 * z1 + z2))"),
    "increment_cap": ("_min(tuning.ozone_maxinc, add, cfg.limiter_rel_width)", "add"),
    "setup_top_edge": ("(z >= ztop)", "(z > ztop)"),
    "wmo_depth": ("_WMO_DEPTH_M = 2000.0", "_WMO_DEPTH_M = 500.0"),
    "sharpness_level": ("0.5 * (dtdz + dtdz_below)", "0.5 * (dtdz + dtdz)"),
    "variant_2_weight": ("profile = (1.0 - wfac2) * o3 + wfac2 * _above(o3)", "profile = o3"),
    "source_level": ("source * profile", "source * _above(profile)"),
    "pl2ml_column_end": ("bottom = pph[:, -2:-1]", "bottom = pph[:, -1:]"),
    "month_middle": ("if now <= middle:", "if now < middle:"),
}


def glibc_libm(port):
    for name in ("sin", "cos", "pow"):
        setattr(port, f"_{name}", np.vectorize(getattr(math, name), otypes=[np.float64]))
    return port


def mutant(name):
    old, new = MUTANTS[name]
    src = pathlib.Path(PORT.__file__).read_text()
    if src.count(old) != 1:
        raise SystemExit(f"mutant {name}: site found {src.count(old)} times")
    m = types.ModuleType(f"ozone_mutant_{name}")
    m.__file__ = PORT.__file__
    exec(compile(src.replace(old, new), f"<{name}>", "exec", dont_inherit=True), m.__dict__)
    return m


def hard(port):
    return port.IconOzoneConfig(**port.ICON_NWP_OZONE_HARD_LIMIT)


def gems_inputs(port, z, c):
    """Static part of case ``c``: (climatology columns, tuning, latitude)."""
    irad, itune = int(z["case_irad_o3"][c]), int(z["case_itune_o3"][c])
    tuning = port.ozone_tuning_setup(irad, itune, z["vct_a"], z["lat"])
    lat = z["lat"]
    if z["case_l_scm_mode"][c]:                         # mo_o3_util.f90:1189-1194
        lat = np.full_like(lat, z["lat_scm"] * np.pi / 180.0)
    table = port.climatology_ozone_table(irad, tuning.itune_o3, *(int(x) for x in z["case_date"][c][1:5]))
    return port.climatology_ozone_columns(table, lat), tuning, lat


def gems_kernel(port):
    return jax.jit(port.calc_o3_gems, static_argnames=("icpl_o3_tp", "cfg"))


def gems_state(z):
    return tuple(z[k] for k in ("pres_ifc", "dpres_mc", "pres", "temp", "k850"))


def tuning_pairs(name, tuning, z, c):
    itune = z["out_itune_eff"][c]
    return {f"{name}/itune_eff": (itune.dtype.type(tuning.itune_o3), itune),
            f"{name}/fac_ozone": (tuning.fac_ozone, z["out_fac_ozone"][c]),
            f"{name}/shapefunc_ozone": (tuning.shapefunc_ozone, z["out_shapefunc_ozone"][c]),
            f"{name}/ozone_maxinc": (np.float64(tuning.ozone_maxinc), z["out_ozone_maxinc"][c])}


def icon_search(z):
    """Per column (tropopause found, 100 hPa level found), mo_o3_util.f90:1681-1730 loop by loop."""
    out = np.zeros((2, len(z["lat"])), bool)
    for c, (t, p, k850) in enumerate(zip(z["temp"], z["pres"], z["k850"].tolist())):
        if not abs(z["lat"][c]) * (180.0 / np.pi) > 25.0:
            continue
        dz = -constants.R_d_icon / constants.g_icon * (t[:-1] + t[1:]) * (p[:-1] - p[1:]) / (p[:-1] + p[1:])
        dtdz = (t[:-1] - t[1:]) / dz
        ktp = None
        for k in range(k850 - 1, 1, -1):
            if 10000.0 < p[k] < 37500.0 and dtdz[k] < -2.0e-3 < dtdz[k - 1]:
                ok = True
                for a in range(k - 1, 0, -1):
                    depth = 0.0
                    for d in dz[a:k]:                   # SUM(deltaz(jk1:jk-1)), upper level first
                        depth += d
                    if depth > 2000.0:
                        break
                    ok = ok and (a == k - 1 or (t[a] - t[k]) / depth >= -2.0e-3)
                if ok:
                    ktp = k
                    break
        out[0, c] = ktp is not None
        out[1, c] = ktp is not None and any(p[k] > 10000.0 >= p[k - 1] for k in range(ktp, 1, -1))
    return out


def gems_family(port, z, cfg):
    kernel, out = gems_kernel(port), {}
    for c, name in enumerate(z["case_name"]):
        zo3, tuning, lat = gems_inputs(port, z, c)
        o3 = np.asarray(kernel(zo3, tuning, *gems_state(z), lat, icpl_o3_tp=int(z["case_icpl_o3_tp"][c]), cfg=cfg))
        if z["out_nfinish"][c]:
            free = (z["case_icpl_o3_tp"] == 0) & (z["case_date"] == z["case_date"][c]).all(axis=1)
            tropopause, level_100 = icon_search(z)
            stop, known = tropopause & ~level_100, ~(tropopause & level_100)
            if not stop.any() or free.sum() != 1:
                raise SystemExit(f"{name}: no reference")
            out[f"{name}/{ABORTED}"] = (o3[known], np.where(stop[:, None], np.nan, z["out_o3"][free][0])[known])
        else:
            out[f"{name}/o3"] = (o3, z["out_o3"][c])
        out.update(tuning_pairs(name, tuning, z, c))
    return out


def tune_setup(port, z, cfg):
    out = {}
    for c, (irad, itune) in enumerate(zip(z["case_irad_o3"].tolist(), z["case_itune_o3"].tolist())):
        if irad not in (7, 9, 79, 97, 10):              # no table climatology: the port refuses the option
            try:
                port.ozone_tuning_setup(irad, itune, z["vct_a"], z["lat"])
            except ValueError as err:
                print(f"RESULT tune_setup {irad}_{itune}: refused ({err})")
                continue
            raise SystemExit(f"tune_setup: the port accepts irad_o3 = {irad}")
        tuning = port.ozone_tuning_setup(irad, itune, z["vct_a"], z["lat"])
        out.update(tuning_pairs(f"{irad}_{itune}", tuning, z, c))
    return out


def pl2ml(port, z, cfg):
    kernel, out = jax.jit(port.o3_pl2ml), {}
    for c, (name, grid) in enumerate(zip(z["case_name"], z["case_grid"])):
        o3 = kernel(z[f"{grid}_pfoz"], z[f"{grid}_phoz"], z["ppf"], z["pph"], z[f"{grid}_o3_time_int"])
        rows = slice(int(z["case_jcs"][c]) - 1, int(z["case_jce"][c]))      # ICON's active columns (vote V22)
        out[f"{name}/o3_clim"] = (np.asarray(o3)[rows], z["out_o3_clim"][c][rows])
    return out


def timeint(port, z, cfg):
    kernel, out = jax.jit(port.o3_timeint), {}
    for cal, name in ((1, "proleptic_gregorian"), (2, "noleap"), (3, "360_day")):
        w = [port.time_interpolation_weights(d, name) for d in z[f"cal{cal}_date"]]
        out[f"{name}/weights"] = (np.array([x[:2] for x in w]), z[f"out_cal{cal}_weights"])
        out[f"{name}/months"] = (np.array([x[2:] for x in w], np.int32), z[f"out_cal{cal}_month"][:, :2])
        out[f"{name}/o3_time_int"] = (np.stack([kernel(z["ext_o3"], *x) for x in w]), z[f"out_cal{cal}_o3_time_int"])
    return out


FAMILIES = {"gems_table_grid": gems_family, "gems_columns": gems_family, "gems_near_top": gems_family,
            "gems_low_top": gems_family, "gems_bands": gems_family, "tune_setup": tune_setup,
            "pl2ml": pl2ml, "timeint": timeint}


def load(directory, name):
    with np.load(pathlib.Path(directory) / f"{name}.npz") as z:
        return dict(z)


def bitwise(got, ref):
    got, ref = np.asarray(got), np.asarray(ref)
    return got.shape == ref.shape and got.dtype == ref.dtype and got.tobytes() == ref.tobytes()


def compare(port, directory, report=True):
    """[bitwise arrays, arrays, aborted cases as expected, aborted cases]."""
    cfg, count = hard(port), np.zeros(4, int)
    for name, family in FAMILIES.items():
        pairs = family(port, load(directory, name), cfg)
        bad = {k: v for k, v in pairs.items() if not bitwise(*v)}
        aborted = [k for k in pairs if k.endswith(ABORTED)]
        wrong = len(set(aborted) & bad.keys())
        arrays = len(pairs) - len(aborted)
        same = arrays - len(bad) + wrong
        count += (same, arrays, len(aborted) - wrong, len(aborted))
        if report:
            for k, (got, ref) in bad.items():
                got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
                where = np.argwhere(got != ref) if got.shape == ref.shape else [got.shape, ref.shape]
                gap = np.abs(got - ref).max() if got.shape == ref.shape else np.nan
                print(f"DIFF {name}/{k}: {len(where)} elements, max abs {gap:.3e} (max|ICON| {np.abs(ref).max():.3e}), "
                      f"first at {tuple(where[0]) if len(where) else 'dtype'}")
            print(f"RESULT {name}: {same}/{arrays} arrays bitwise"
                  + (f", {len(aborted) - wrong}/{len(aborted)} aborted cases as expected" if aborted else ""))
    return count.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("banked")
    ap.add_argument("--numpy-libm", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    a = ap.parse_args()
    libm = (lambda port: port) if a.numpy_libm else glibc_libm
    good, total, right, aborted = compare(libm(PORT), a.banked)
    print(f"RESULT hard port: {good}/{total} arrays bitwise, {right}/{aborted} aborted cases as expected")
    ok = good == total and right == aborted
    if a.mutants and ok:
        alive = []
        for name in MUTANTS:
            good, total, _, _ = compare(libm(mutant(name)), a.banked, report=False)
            print(f"RESULT mutant {name}: {total - good} of {total} arrays differ")
            alive += [name] if good == total else []
        print(f"RESULT mutants: {len(MUTANTS) - len(alive)}/{len(MUTANTS)} rejected; not rejected: {alive or 'none'}")
        return 1 if alive else 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
