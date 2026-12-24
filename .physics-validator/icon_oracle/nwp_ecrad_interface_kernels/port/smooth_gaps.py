"""RULE 5 gaps of the smoothed ecRad-interface port (method of cloud_cover/port/smooth_gaps.py).

    python smooth_gaps.py OUT_JSON

Hard = all widths 0 (bitwise ICON on the banked fixtures, compare_port.py); soft = one width field at its default
and the others 0, or every field at its default (``all_default``).  x64, under ICON_EXACT_XLA_FLAGS
(tests/atmosphere/conftest.py), jnp transcendentals.

``gaps[field]["<case>/<kernel>"][column]`` = max over the kernel's outputs of max_level |soft - hard| / max |hard| over
the whole fixture array.  Only non-zero columns are stored; ``edge_*`` cases (droplet number 0) are left out.
``sites[site][output]`` = largest cell-wise |soft - hard| / |hard| on the site's own column, only its field smooth.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cp = _load("ecrad_compare_port", HERE / "compare_port.py")
fixtures, iei = cp.fixtures, cp.iei
BANK = HERE.parent / "banked"
KERNELS = ("clouds", "store_fluxes", "add_3d")                 # the kernels with a branch on traced state
HARD = dict(iei.ICON_ECRAD_INTERFACE_HARD_LIMIT)
FIELDS = tuple(HARD)
DEFAULTS = {f: getattr(iei.IconEcradInterfaceConfig(), f) for f in FIELDS}

_LIM, _POS, _CMP = "limiter_rel_width", "positive_part_rel_width", "comparison_rel_width"
_LIQ, _ICE = ("effective_radius[0]",), ("effective_radius[1]",)
_FR = ("fr_nir_sfc_diff", "fr_vis_sfc_diff", "fr_par_sfc_diff")


def _column(names, site):
    return names.index(site)


def _sites():
    """site -> (case, kernel, column, width field, outputs it changes); one ICON switch each (RULES.md)."""
    own = {
        "clc_min": ("clouds", _CMP, ("fraction",) + _LIQ + _ICE),
        "liq_max": ("clouds", _LIM, _LIQ), "liq_min": ("clouds", _LIM, _LIQ),
        "ice_max": ("clouds", _LIM, _ICE), "ice_min": ("clouds", _LIM, _ICE),
        "direct_total": ("store_fluxes", _POS, _FR), "eps_floor": ("store_fluxes", _LIM, _FR[:1]),
        "pres_frac": ("add_3d", _CMP, _FR), "ccmax": ("add_3d", _POS, _FR), "clc_floor": ("add_3d", _LIM, _FR),
        "alpha": ("add_3d", _LIM, _FR), "cap_one": ("add_3d", _POS, _FR),
        "cap_total": ("add_3d", _POS, ("trsol_dn_sfc_diff",)),
    }
    ext = {"liq_max": (_LIM, _LIQ), "liq_min": (_LIM, _LIQ), "ice_max": (_LIM, _ICE), "ice_min": (_LIM, _ICE),
           "check_input": (_POS, ("fraction",))}
    gen = {s: (_CMP, ("fraction", f"mixing_ratio[{i}]"))                # position in hyd_list (1, 2, 4, 3, 5)
           for s, i in (("snow_qcrit", 2), ("rain_qcrit", 3), ("graupel_qcrit", 4))}
    out = {f"own/{s}": ("bands_own", k, _column(fixtures.BAND_OWN_SITES, s), f, o) for s, (k, f, o) in own.items()}
    out.update({f"external/{s}": ("bands_external", "clouds", _column(fixtures.BAND_EXT_SITES, s), f, o)
                for s, (f, o) in ext.items()})
    out.update({f"general/{s}": ("bands_general", "clouds", _column(fixtures.BAND_GEN_SITES, s), f, o)
                for s, (f, o) in gen.items()})
    return out


SITES = _sites()


def one_field(field):
    return dict(HARD, **{field: DEFAULTS[field]})


def run(z, kernel, widths):
    res = cp.RUNNERS[kernel](z, cp.config(z, **widths), iei.icon_ecrad_interface_constants())
    out = {k: np.asarray(v, np.float64) for k, v in res.items() if v is not None}
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(f"non-finite {k}")
    return out


def column_gap(soft, hard):
    g = 0.0
    for k, h in hard.items():
        d = np.abs(soft[k] - h).reshape(h.shape[0], -1).max(axis=1)
        g = np.maximum(g, d / max(float(np.abs(h).max()), 1e-300))
    return g


def cases():
    for f in sorted(BANK.glob("*.npz")):
        z = np.load(f)
        if not f.stem.startswith("edge_"):
            for k in z["set_kernels"].tolist():
                if k in KERNELS:
                    yield f.stem, k, z


def measure():
    gaps, sites = {f: {} for f in (*FIELDS, "all_default")}, {}
    for case, kernel, z in cases():
        hard = run(z, kernel, HARD)
        soft = {f: run(z, kernel, one_field(f)) for f in FIELDS}
        soft["all_default"] = run(z, kernel, DEFAULTS)
        for f, s in soft.items():
            gaps[f][f"{case}/{kernel}"] = {str(i): float(v) for i, v in enumerate(column_gap(s, hard)) if v > 0.0}
        for site, (c, k, col, f, outputs) in SITES.items():
            if (c, k) == (case, kernel):
                sites[site] = {o: float(np.max(np.abs(soft[f][o][col] - hard[o][col]) / np.maximum(np.abs(hard[o][col]), 1e-300)))
                               if np.all(hard[o][col] != 0.0) else
                               float(np.max(np.abs(soft[f][o][col] - hard[o][col])) / max(np.max(np.abs(hard[o][col])), 1e-300))
                               for o in outputs}
    return {"gaps": gaps, "sites": sites}


def main():
    table = measure()
    for f, per in table["gaps"].items():
        mx, where = max(((v, f"{n} column {i}") for n, g in per.items() for i, v in g.items()), default=(0.0, "-"))
        print(f"RESULT gap {f}: max {mx:.3e} at {where}, {sum(map(len, per.values()))} columns with a gap")
    for s, per in table["sites"].items():
        print(f"RESULT site {s} ({SITES[s][3]}): " + ", ".join(f"{o} {v:.3e}" for o, v in per.items()))
    Path(sys.argv[1]).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
