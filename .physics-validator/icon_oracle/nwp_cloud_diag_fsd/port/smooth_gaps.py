"""RULE 5 gaps of the smoothed cloud_diag / calculate_fsd_mod port, under
ICON_EXACT_XLA_FLAGS (tests/atmosphere/conftest.py; ../../GAP_TABLES.md).

    python smooth_gaps.py OUT_JSON
    python smooth_gaps.py --mutants RECORDED_JSON      control: one switch at a time made hard

"fixtures": per width field and banked call, the port with that field at its default
(the others 0) vs all fields 0 (the oracle-bitwise hard form); "all_default": every field
at its default.  Gap per column = max over the output arrays of max_k |soft - hard| / max
|hard over the assigned cells|; only non-zero columns are stored.

"sites": the same for one constructed cell per switch SITE of the two routines, placed
inside that switch's band (the fixtures decide which sites a field's fixture gap shows;
these cells make every site visible on its own).  Gap = |soft - hard| / max(|soft|, |hard|).
--mutants replaces one smooth switch of the port's source by its hard form at a time; the
site gaps must then differ from the recorded ones by more than the test's tolerance.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cloud_diag_fsd_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
port, jnp = cp.port, cp.jnp
FIELDS = ("presence_width", "limiter_rel_width", "positive_part_rel_width", "comparison_rel_width")


def widths(kind, field):
    """Hard limit of the kernel with ``field`` at its default; None: the kernel has no such field."""
    default = (port.IconCloudDiagConfig if kind == "cloud_diag" else port.IconFsdConfig)()
    if field == "all_default":
        return {k: getattr(default, k) for k in cp.HARD[kind]}
    return dict(cp.HARD[kind], **{field: getattr(default, field)}) if field in cp.HARD[kind] else None


def assigned(z, m, w):
    """The port's output on the cells the oracle call assigned (no sentinels)."""
    f, a, c, reg = cp.CALLS[m["kind"]](port, z, m["opts"], **w)
    return {k: np.asarray(v) for k, v in cp.jax.jit(f)(a, c).items()}, reg[0].start


def column_gap(soft, hard):
    g = 0.0
    for k in hard:
        if not (np.isfinite(soft[k]).all() and np.isfinite(hard[k]).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        g = np.maximum(g, np.abs(soft[k] - hard[k]).max(axis=1) / np.abs(hard[k]).max())
    return g


def fixture_gaps():
    out = {f: {} for f in FIELDS + ("all_default",)}
    for name, (z, m) in cp.cases().items():
        hard, c0 = assigned(z, m, cp.HARD[m["kind"]])
        for f in out:
            w = widths(m["kind"], f)
            if w is not None:
                g = column_gap(assigned(z, m, w)[0], hard)
                out[f][name] = {str(c0 + i): float(v) for i, v in enumerate(g) if v > 0.0}
    return out


# --- one cell per switch site ---
_C = port.icon_cloud_diag_constants(port.IconCloudDiagConfig())
QS = float(port.icon_aes_specific_humidity(
    port.tetens_vapor_pressure(np.exp, *(_C[k] for k in ("c1es", "c3les", "c4les", "tmelt")), 280.0), 9.0e4))
CD_CELL = dict(t=280.0, qv=QS, qc=0.0, pp=9.0e4, p0=0.0, rcld=5.0e-4, ps=1.0e5)
FSD_CELL = dict(deltaz=300.0, qv=5.0e-3, qi=1.0e-5, cc_tot=0.5, qv_tot=5.0e-3, qc_tot=1.0e-4, qi_tot=2.0e-5,
                qx_conv=3.0e-5, stratocumulus=False)
SIG, QC, FLOOR = CD_CELL["rcld"], 1.6, 0.01 * QS


def cell(kind, inputs, cfg_over, m=port):
    """{output: value} of a one-cell column with ``inputs`` over the base cell, from module ``m``."""
    base, conf, consts, kernel = (
        (CD_CELL, m.IconCloudDiagConfig, m.icon_cloud_diag_constants, m.icon_cloud_diag) if kind == "cloud_diag"
        else (FSD_CELL, m.IconFsdConfig, m.icon_fsd_constants, m.icon_fsd))
    cfg = conf(**cfg_over)
    a = {k: jnp.asarray(v)[None] if k in ("ps", "stratocumulus") else jnp.asarray(v)[None, None]
         for k, v in dict(base, **inputs).items()}
    out = kernel(**a, consts=consts(cfg), cfg=cfg)
    return {k: v[0, 0] for k, v in (out._asdict() if kind == "cloud_diag" else {"fsd": out}).items()}


def _hard_fsd(inputs, cfg):
    return float(cell("calculate_fsd_mod", inputs, dict(cfg, **port.ICON_FSD_HARD_LIMIT))["fsd"])


def sites():
    """{site: (kernel, width field, perturbed input, output, inputs, config)}; line numbers
    are those of mo_cloud_diag.f90 / mo_fsd.f90.  The tests :147, :215, :241 share a band
    whenever ice is alone at the threshold, so that cell shows all three; :215 and :241 have
    cells of their own."""
    def gauss(q, clc_diag=0.5):          # inputs with normalised saturation deficit q
        return dict(qv=QS + q * SIG), dict(clc_diag=clc_diag)

    zs = 0.9
    uc = 0.95 - 0.8 * zs * (1.0 - zs) * (1.0 + np.sqrt(3.0) * (zs - 0.5))
    rh = dict(itype_wcld=1)
    ice, liq = dict(qc_tot=0.0), dict(qi_tot=0.0)
    lim = 1.0e-8
    # cell values that put the unclipped FSD next to 0.1 and next to 3.575
    no_ice = dict(lcalculate_ice_fsd=False)
    low = dict(qc_tot=1.0e-6)
    low["qi_tot"] = low["qc_tot"] * (_hard_fsd(dict(low, qi_tot=0.0), no_ice) / 0.1002 - 1.0)
    coarse = dict(fsd_gridlen=5000.0)
    high = dict(ice, deltaz=450.0, qv=0.025)
    r = (3.575 * 0.999 - _hard_fsd(dict(high, qx_conv=0.0), coarse)) / (1.3 * 1.5)
    high["qx_conv"] = FSD_CELL["qi_tot"] * r ** 2.5
    cd, fsd = "cloud_diag", "calculate_fsd_mod"
    lm, pp, cm, pr = "limiter_rel_width", "positive_part_rel_width", "comparison_rel_width", "presence_width"
    return {
        "188 rh cover min 1": (cd, lm, "qv", "clc", dict(qv=QS * (uc + 1.998 * (1.0 - uc))), rh),
        "188 rh cover max 0": (cd, pp, "qv", "clc", dict(qv=QS * (uc + 0.01 * (1.0 - uc))), rh),
        "195 rh dq > 0": (cd, cm, "qv", "clwc", dict(qv=QS * 1.01), rh),
        "206 min sig_max": (cd, lm, "rcld", "clc", dict(qv=QS + 0.5e-3, rcld=1.002e-3), {}),
        "211 sig <= 0, sign(dq)": (cd, cm, "qv", "clc", dict(qv=QS + 0.5 * FLOOR, rcld=0.0), {}),
        "211 minimum spread joined to rcld": (cd, lm, "rcld", "clc", dict(qv=QS + 0.5 * FLOOR, rcld=1.002 * FLOOR),
                                             dict(comparison_rel_width=0.01)),
        "216 cover max 0": (cd, pp, "qv", "clc", *gauss(-0.99 * QC)),
        "216 cover min 1": (cd, lm, "qv", "clc", *gauss(0.998 * QC)),
        "218 q <= -q_crit": (cd, cm, "qv", "clwc", *gauss(-0.99 * QC, 0.75)),
        "220 q >= zq_max": (cd, cm, "qv", "clwc", *gauss(0.99 * QC / 3.0, 0.75)),
        "147 qc + qi > zcldlim, ratio": (fsd, pr, "qi_tot", "fsd", dict(ice, qi_tot=1.05 * lim), {}),
        "154 ratio min 1": (fsd, lm, "qx_conv", "fsd", dict(ice, qx_conv=1.002 * FSD_CELL["qi_tot"]), {}),
        "152 ratio ** 0.4 near 0": (fsd, pp, "qx_conv", "fsd", dict(ice, qx_conv=0.002 * FSD_CELL["qi_tot"]), {}),
        "178 total water min 30": (fsd, lm, "qv_tot", "fsd", dict(liq, qv_tot=0.02995), {}),
        "185 qc > zcldlim": (fsd, pr, "qc_tot", "fsd", dict(qc_tot=1.05 * lim), {}),
        "194 cover max 0.1": (fsd, lm, "cc_tot", "fsd", dict(liq, cc_tot=0.1002), {}),
        "205 cc > 0.95, liquid": (fsd, cm, "cc_tot", "fsd", dict(liq, cc_tot=0.9595), {}),
        "215 qi > zcldlim": (fsd, pr, "qi_tot", "fsd", dict(qi_tot=1.05 * lim), {}),
        "220 ice water min 30": (fsd, lm, "qv", "fsd", dict(ice, qv=0.03), {}),
        "220 ice water max 1e-5": (fsd, lm, "qv", "fsd", dict(ice, qv=1.002e-8, qi=0.0), {}),
        "222 depth min 500 m": (fsd, lm, "deltaz", "fsd", dict(ice, deltaz=500.5), {}),
        "222 depth max 1 m": (fsd, lm, "deltaz", "fsd", dict(ice, deltaz=1.001), {}),
        "225 cc > 0.95, ice": (fsd, cm, "cc_tot", "fsd", dict(ice, cc_tot=0.9595), {}),
        "229 cc > 0.001, ice": (fsd, cm, "cc_tot", "fsd", dict(ice, cc_tot=0.00101), {}),
        "241 qi + qc > zcldlim": (fsd, pr, "qc_tot", "fsd", dict(qc_tot=0.525 * lim, qi_tot=0.525 * lim), {}),
        "256 fsd max 0.1": (fsd, lm, "qc_tot", "fsd", low, no_ice),
        "256 fsd min 3.575": (fsd, lm, "qx_conv", "fsd", high, coarse),
    }


def site_values(site, m=port):
    """(soft, hard) output of a site: its field at the default, the others 0; every field 0.
    A width named in the site's own config holds in both."""
    kind, field, _, out, inputs, cfg = site
    return tuple(float(cell(kind, inputs, dict(w, **cfg), m)[out]) for w in (widths(kind, field), cp.HARD[kind]))


def site_gap(site, m=port):
    soft, hard = site_values(site, m)
    return abs(soft - hard) / max(abs(soft), abs(hard))


# {switch: (site that shows it, smooth expression, hard expression)}; each expression occurs once
SMOOTH_MUTANTS = {
    "rh cap": ("188 rh cover min 1", "_min(sw, 1.0, clc_diag * ((", "fmin_gf10(1.0, clc_diag * (("),
    "rh floor": ("188 rh cover max 0", "x = _pos(sw, ", "x = fmax_gf10(0.0, "),
    "rh dq": ("195 rh dq > 0", "sw.cgt(dq > 0.0, qt, qs)", "dq > 0.0"),
    "sig cap": ("206 min sig_max", "_min(sw, _ZSIG_MAX, ", "fmin_gf10(_ZSIG_MAX, "),
    "minimum spread": ("211 sig <= 0, sign(dq)", "cfg.comparison_rel_width * jnp.abs(qs) + _SPREAD_FLOOR)", "1.0e-12)"),
    "spread join": ("211 minimum spread joined to rcld", "_max(sw, sig, cfg", "fmax_gf10(sig, cfg"),
    "cover floor": ("216 cover max 0", "_pos(sw, clc_diag * (1.0 + q", "fmax_gf10(0.0, clc_diag * (1.0 + q"),
    "cover cap": ("216 cover min 1", "_min(sw, 1.0, _pos(", "fmin_gf10(1.0, _pos("),
    "lower arm": ("218 q <= -q_crit", 'sw.gt("comparison_rel_width", ~(q <= -q_crit), q + q_crit, 2.0 * q_crit)', "~(q <= -q_crit)"),
    "upper arm": ("220 q >= zq_max", 'sw.le("comparison_rel_width", q >= zq_max, zq_max - q, q_crit + zq_max)', "q >= zq_max"),
    "ratio presence": ("147 qc + qi > zcldlim, ratio", "zratfsd = if_(cloudy, ", "zratfsd = if_(qcond > zcldlim, "),
    "ratio cap": ("154 ratio min 1", "_min(sw, ratio, 1.0)", "fmin_gf10(ratio, 1.0)"),
    "ratio power": ("152 ratio ** 0.4 near 0", "    if w == 0:\n        return _pow(r", "    if w >= 0:\n        return _pow(r"),
    "total water": ("178 total water min 30", "_min(sw, _QTOT_MAX_GKG, ", "fmin_gf10(_QTOT_MAX_GKG, "),
    "liquid presence": ("185 qc > zcldlim", "sw.pres(qc_tot > zcldlim, qc_tot, zcldlim)", "qc_tot > zcldlim"),
    "cover cut": ("194 cover max 0.1", "_max(sw, _CC_LIQ_MIN, ", "fmax_gf10(_CC_LIQ_MIN, "),
    "overcast liquid": ("205 cc > 0.95, liquid", "if_(overcast, zedgefree", "if_(cc_tot > _CC_OVERCAST, zedgefree"),
    "ice presence": ("215 qi > zcldlim", "sw.pres(qi_tot > zcldlim, qi_tot, zcldlim)", "qi_tot > zcldlim"),
    "ice water cap": ("220 ice water min 30", "_min(sw, (qv + qi)", "fmin_gf10((qv + qi)"),
    "ice water floor": ("220 ice water max 1e-5", "_max(sw, _QTOT_MIN_GKG, ", "fmax_gf10(_QTOT_MIN_GKG, "),
    "depth cap": ("222 depth min 500 m", "_min(sw, deltaz", "fmin_gf10(deltaz"),
    "depth floor": ("222 depth max 1 m", "_max(sw, _DZ_MIN_KM, ", "fmax_gf10(_DZ_MIN_KM, "),
    "overcast ice": ("225 cc > 0.95, ice", "if_(overcast, _ZR12", "if_(cc_tot > _CC_OVERCAST, _ZR12"),
    "clear ice": ("229 cc > 0.001, ice", "sw.cgt(cc_tot > _CC_CLEAR, cc_tot, _CC_CLEAR)", "cc_tot > _CC_CLEAR"),
    "cloudy": ("241 qi + qc > zcldlim", "fsd = if_(cloudy, fsd", "fsd = if_(qcond > zcldlim, fsd"),
    "fsd floor": ("256 fsd max 0.1", "_max(sw, fsd, _FSD_MIN)", "fmax_gf10(fsd, _FSD_MIN)"),
    "fsd cap": ("256 fsd min 3.575", "_min(sw, _FSD_MAX, ", "fmin_gf10(_FSD_MAX, "),
}


def run_mutants(recorded):
    missed = []
    table = sites()
    assert {v[0] for v in SMOOTH_MUTANTS.values()} == set(table) == set(recorded)
    for name, (site, *_) in SMOOTH_MUTANTS.items():
        g, ref = site_gap(table[site], cp.mutant_module(name, SMOOTH_MUTANTS)), recorded[site]
        seen = abs(g - ref) > 1e-6 * ref + 1e-12
        missed += [name] * (not seen)
        print(f"RESULT smooth mutant {name}: site '{site}' gap {g:.4g}, recorded {ref:.4g}: "
              f"{'detected' if seen else 'MISSED'}")
    print(f"RESULT smooth mutants: {len(SMOOTH_MUTANTS) - len(missed)} of {len(SMOOTH_MUTANTS)} detected, "
          f"missed: {missed or 'none'}")
    return cp.MISMATCH_EXIT if missed else 0


def main():
    if sys.argv[1] == "--mutants":
        return run_mutants(json.loads(Path(sys.argv[2]).read_text())["sites"])
    table = dict(fixtures=fixture_gaps(), sites={})
    for f, per in table["fixtures"].items():
        for kind, prefix in (("cloud_diag", "cd_"), ("calculate_fsd_mod", "fsd_")):
            g = {(n, c): v for n, cols in per.items() if n.startswith(prefix) for c, v in cols.items()}
            if g:
                w = max(g, key=g.get)
                print(f"RESULT gap {kind} {f}: max {g[w]:.4g} ({w[0]} column {w[1]}) over {len(g)} columns with a gap")
    for name, site in sites().items():
        soft, hard = site_values(site)
        table["sites"][name] = site_gap(site)
        print(f"RESULT site {site[0]} {name} ({site[1]}): hard {hard:.6g} soft {soft:.6g} "
              f"gap {table['sites'][name]:.4g}")
    Path(sys.argv[1]).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
