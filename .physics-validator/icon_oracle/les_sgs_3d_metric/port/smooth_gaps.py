"""How far the smooth default of the LES port is from ICON's hard form, on the banked cases (RULES.md, "Switches").

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py OUT.json        # the table stored as tests/atmosphere/icon_les_metric_smooth_gaps.json
        python smooth_gaps.py --summary       # largest entries, columns per switch, water budget of both forms

{"arms": {arm: {case: {output: {column: gap}}}}, "sites": {switch: {case: {column: gap}}}}

gap = largest |smooth - hard| over the levels of a column, over the largest |hard| of that array in the case (1 if the
array is 0); entries up to 1e-12 are left out.  A column is a cell, edge or vertex; for the flux profiles it is the
profile, each with its own largest value.
arms: the whole step with ONE field of ICON_LES_METRIC_HARD_LIMIT at its default and the others hard, and with "all".
sites: every switch by itself, as the function that contains it calls it in the hard run: what the switch returns.
Both sides are the port, in one process, with XLA's own pow; the hard form is bitwise with ICON here (compare_port.py).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np

# not `import compare_port`: other schemes have a file of that name, and one test session loads several
_spec = importlib.util.spec_from_file_location("les_sgs_3d_metric_compare_port", Path(__file__).resolve().with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
les = cp.les
HARD = les.ICON_LES_METRIC_HARD_LIMIT
DEFAULT = {k: les.IconLesMetricConfig._field_defaults[k] for k in HARD}
OUTPUTS = ("ddt_u", "ddt_v", "ddt_w", "ddt_temp", "ddt_qv", "ddt_qc", "km_ic", "kh_ic", "tke_new", "profiles")
FLOOR = 1.0e-12
# switch: (function that contains it, helper it calls, which of its calls of that helper)
SITES = {
    "SQRT(MAX(0, shear/2 - N2/Pr)) (:620)": ("smagorinsky_viscosity", "stability_term_classic", 0),
    "Smagorinsky MAX(km_min, km_c) (:666)": ("smagorinsky_viscosity", "_max", 0),
    "Smagorinsky MAX(km_min, km_iv) (:685)": ("smagorinsky_viscosity", "_max", 1),
    "Smagorinsky MAX(km_min, km_ie) (:706)": ("smagorinsky_viscosity", "_max", 2),
    "Smagorinsky MAX(km_min, km_ic) (:721)": ("smagorinsky_viscosity", "_max", 3),
    "TKE diffusion MAX(km_min, km_c) (:3260)": ("diffuse_tke", "_max", 0),
    "TKE diffusion MAX(km_min, km_e) (:3277)": ("diffuse_tke", "_max", 1),
    "MIN(l_grid, l_stable) (:1075, :1078)": ("prognostic_tke", "_min", 0),
    "tke_new < 0 (:1092)": ("prognostic_tke", "_reset_negative", 0),
    "Deardorff MAX(km_min, km_c) (:1118)": ("prognostic_tke", "_max", 0),
    "Deardorff MAX(km_min, km_iv) (:1140)": ("prognostic_tke", "_floor_below_top", 0),
    "Deardorff MAX(km_min, km_ie) (:1141)": ("prognostic_tke", "_floor_below_top", 1),
    "Deardorff MAX(km_min, km_ic) (:1139)": ("prognostic_tke", "_floor_below_top", 2),
    "Deardorff MAX(km_min, kh_ie) (:1142)": ("prognostic_tke", "_floor_below_top", 3),
}
HELPERS = ("stability_term_classic", "_max", "_min", "_floor_below_top", "_reset_negative")


def step(case, widths, **changes):
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, widths)
    return les.les_metric_step(cfg, dt, st._replace(**changes), m, grid, profiles)


def column_gaps(soft, hard, axis=0):
    """``{column: gap}`` of two arrays whose columns are along ``axis``"""
    soft, hard = (np.moveaxis(np.asarray(x), axis, 0) for x in (soft, hard))
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise FloatingPointError("non-finite value")
    size = np.abs(hard).max(axis=1) if axis else np.abs(hard).max()
    gap = np.abs(soft - hard).max(axis=1) / np.where(size > 0.0, size, 1.0)
    return {str(i): float(f"{v:.9g}") for i, v in enumerate(gap) if v > FLOOR}


def arm_table():
    arms = {**{k: {**HARD, k: DEFAULT[k]} for k in HARD}, "all": DEFAULT}
    table = {arm: {} for arm in arms}
    for case in cp.cases(cp.BANK):
        hard = step(case, HARD)
        for arm, widths in arms.items():
            soft = step(case, widths)
            assert soft.keys() == hard.keys()
            gaps = {k: column_gaps(soft[k], hard[k], int(k == "profiles")) for k in OUTPUTS if k in hard}
            table[arm][case] = {k: g for k, g in gaps.items() if g}
    return table


def switch(name, widths, args):
    """The helper ``name`` by itself at ``widths``; ``args`` without the config or width it was called with."""
    if name == "stability_term_classic":
        return les.stability_term_classic(*args, widths["positive_part_rel_width"])
    return getattr(les, name)(les.IconLesMetricConfig(km_min=args[0])._replace(**widths), *args[1:])


def operands(case):
    """``{switch: (helper, arguments for switch())}`` of the switches a hard run of ``case`` passes through"""
    found, count, old = {}, {}, {k: getattr(les, k) for k in HELPERS}
    of_call = {v: k for k, v in SITES.items()}

    def recorder(name):
        def run(*args):
            caller = sys._getframe(1).f_code.co_name
            if caller not in HELPERS:              # _floor_below_top calls _max: one switch, not two
                key = (caller, name, count.setdefault((caller, name), 0))
                count[caller, name] += 1
                found[of_call[key]] = (name, args[:-1] if name == "stability_term_classic" else (args[0].km_min, *args[1:]))
            return old[name](*args)
        return run
    vars(les).update({k: recorder(k) for k in HELPERS})
    try:
        step(case, HARD)
    finally:
        vars(les).update(old)
    return found


def site_table():
    table = {site: {} for site in SITES}
    for case in cp.cases(cp.BANK):
        for site, (name, args) in operands(case).items():
            gaps = column_gaps(*(switch(name, w, args) for w in (DEFAULT, HARD)))
            if gaps:
                table[site][case] = gaps
    return table


def water_residual(case, widths):
    """``{"qv", "qc": (residual, sum of |change|)}`` [kg/s] of one case: change of sum(area rho dz q) minus the surface source"""
    cfg, dt, st, m, grid, profiles, *_ = cp.load(cp.BANK, case, widths)
    out = les.les_metric_step(cfg, dt, st, m, grid, profiles)
    mass = np.asarray(grid.cell_area)[:, None] * np.asarray(st.rho) / np.asarray(m.inv_ddqz_z_full)
    source = {"qv": float((np.asarray(grid.cell_area) * np.asarray(st.lhfl_s)).sum() / les._ALV), "qc": 0.0}
    change = {q: mass * np.asarray(out[f"ddt_{q}"]) for q in source}
    return {q: (float(change[q].sum() - source[q]), float(np.abs(change[q]).sum())) for q in source}


def summary():
    table = {"arms": arm_table(), "sites": site_table()}
    for arm, by_case in table["arms"].items():
        for out in OUTPUTS:
            best = max(((v, case, i) for case, g in by_case.items() for i, v in g.get(out, {}).items()), default=None)
            if best:
                n = sum(len(g.get(out, {})) for g in by_case.values())
                print(f"RESULT {arm} {out}: largest gap {best[0]:.3g} ({best[1]} column {best[2]}), {n} columns")
    for site, by_case in table["sites"].items():
        n = {case: len(g) for case, g in by_case.items()}
        print(f"RESULT site {site}: largest gap {max((v for g in by_case.values() for v in g.values()), default=0.0):.3g}, columns {n}")
    for case in cp.cases(cp.BANK):
        if cp.load(cp.BANK, case)[0].dry:
            continue
        r = {name: water_residual(case, w) for name, w in (("hard", HARD), ("default", DEFAULT))}
        print(f"RESULT water {case}: residual over sum of |change|: " + ", ".join(
            f"{q} {name} {r[name][q][0] / r[name][q][1]:+.2e}" for q in ("qv", "qc") for name in r))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    jax.config.update("jax_enable_x64", True)      # not at import: a test module loads this file
    table = summary() if a.summary else {"arms": arm_table(), "sites": site_table()}
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=0, allow_nan=False).replace("\n", "") + "\n")
        print(f"RESULT wrote {a.out}: {Path(a.out).stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
