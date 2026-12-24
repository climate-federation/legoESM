"""RULE 5 gaps of the radar reflectivity port: how far the differentiable default is from ICON's hard form.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON
    python smooth_gaps.py --sweep

Run as compare_port.py (its XLA_FLAGS, x64), with XLA's own exp / log / tanh.  Votes C6, C7 (RULES.md).
For every width field alone (that field at its default, the others 0) and for all of them (``all_default``):

    gap = |Z_default - Z_hard| / Z_hard   in every cell ICON computes,

per cell because the cells of the fixtures are independent random draws, not columns.  Z_hard is the port with all
widths 0: bitwise ICON with glibc's functions, 1.5e-14 relative with XLA's (compare_port.py).  Where Z_hard is 0 the
default must be 0 too, or the script stops.  Only non-zero gaps are written, one line per field and case:
{field: {case: {cell: gap}}}; a cell is "column,level,block" of the fixture, 0-based.

The case ``bands`` is synthetic and has no compiled reference: the fixtures hold each threshold and the doubles next
to it, not the inside of a band, so SWITCHES places three cells inside the band of every switch and one outside it
(cell "switch:position", position in units of the band).  The gradient tests use the same cells.  The cells of
``snow_n0_high`` have presence_width 0 in every column, also in ``all_default`` (vote C9): with ICON's threshold that
limit decides nothing, and at the threshold 1e-13 used there the default presence band would hide it.

The table holds sizes; the RESULT lines give the difference with its sign, (Z_default - Z_hard) / Z_hard.

--sweep writes nothing: it scans the switches at ICON's default constants, at the sizes and temperatures the fixtures do
not hold, and prints the range of Z_default / Z_hard (votes E3, E4).  Left out: the own threshold of each mass, whose
weight between 0 and 1 multiplies the ratios printed here, and the snow limit 100 hlp (vote C9)."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

_spec = importlib.util.spec_from_file_location("reflectivity_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
irr = cp.icon_radar_reflectivity

DEFAULT = irr.IconRadarReflectivityConfig()
HARD = DEFAULT._replace(**irr.ICON_RADAR_REFLECTIVITY_HARD_LIMIT)
CONFIGS = {**{f: HARD._replace(**{f: getattr(DEFAULT, f)}) for f in HARD._fields}, "all_default": DEFAULT}

# --- one cell inside each switch's band; x = distance from the switch in units of the band ---
C1 = irr.icon_dbz_1mom_constants(cp.IconGraupelConfig(), igscp=2)
C1_LOW = irr.icon_dbz_1mom_constants(cp.IconGraupelConfig(), igscp=2, q_crit_radar=1.0e-13)
C2 = irr.icon_dbz_2mom_constants(cp.tables.COEFFICIENTS)
RHO, Q = 0.8, 1.0e-3                                              # [kg/m3], [kg/kg]
TM, QC = C1["t_melt"], C1["q_crit"]
W_Q, W_T, W_LIM = DEFAULT


class Switch(NamedTuple):
    routine: str
    field: str
    inputs: object                      # x -> the kernel's array arguments that are not zero
    x: tuple = (0.25, 0.5, 0.9, 1.5)    # three positions inside the band, the last one outside
    c: dict = None                      # default: the routine's constants with ICON's values
    off: tuple = ()                     # fields kept at 0


def _snow_q(t, limit):
    """Snow [kg/kg] at which the unlimited N0 of ``t`` equals ``limit(hlp)``: log N0 is linear in log q."""
    s = dict(C1["snow"], n0s_lo=0.0, n0s_hi=math.inf, n0s_max=math.inf, n0s_min=0.0)
    n = [float(irr.icon_snow_n0(irr._switches(HARD), s, t, RHO, q, True)) for q in (1e-6, 1e-4)]
    slope = math.log(n[1] / n[0]) / math.log(100.0)
    hlp = s["zn0s1"] * math.exp(s["zn0s2"] * min(t - TM, 0.0))
    return 1e-6 * math.exp(math.log(limit(hlp) / n[0]) / slope), slope


def _at_snow_limit(t, limit):
    q, slope = _snow_q(t, limit)
    return lambda x: dict(t=t, q_snow=q * jnp.exp(W_LIM * x / slope))


def _two(sp, x=None):
    """Mass [kg/kg] and number [1/kg] of one species with the mean mass ``x`` (default: between its limits)."""
    x = math.sqrt(C2[f"{sp}_x_min"] * C2[f"{sp}_x_max"]) if x is None else x
    return {f"q_{sp}": Q, f"n_{sp}": Q / x}


def _rain_mass(d):
    """Mean mass [kg] of drops of diameter ``d`` [m]."""
    return (d / C2["rain_a_geo"]) ** (1.0 / C2["rain_b_geo"])


def _switches():
    mid, warm = (-0.6, 0.0, 0.6, 1.5), 280.0
    out = {}
    for sp in ("cloud", "rain", "ice", "snow", "graupel"):
        out[f"{sp}_threshold_1mom"] = Switch("1mom", "presence_width", lambda x, sp=sp: {
            "t": 260.0, f"q_{sp}": (QC + W_Q * x) / RHO})
        if sp in ("ice", "snow", "graupel"):
            out[f"{sp}_melting_1mom"] = Switch("1mom", "temperature_width_K", lambda x, sp=sp: {
                "t": TM - W_T * x, f"q_{sp}": Q})
    out["droplet_floor"] = Switch("1mom", "limiter_rel_width", lambda x: dict(
        t=warm, q_cloud=Q, n_cloud_s=C1["n_cloud_min"] * (1.0 + W_LIM * x)), mid)
    cap = math.log(C1["znimax"] / C1["cooper_a"]) / C1["cooper_b"]
    out["crystal_cap"] = Switch("1mom", "limiter_rel_width", lambda x: dict(
        t=TM - cap - W_LIM / C1["cooper_b"] * x, q_ice=Q), mid)
    # band T - limit = -width/2 .. width/2; at the melting point only the half where the ice factor is 1, and not
    # T_melt itself: the ice factor's own band starts there and a central difference across its edge is first order
    out["snow_t_max"] = Switch("1mom", "temperature_width_K", lambda x: dict(
        t=TM + W_T * x, q_snow=1.0e-4), (0.1, 0.2, 0.4, 0.6))
    out["snow_t_min"] = Switch("1mom", "temperature_width_K", lambda x: dict(
        t=TM + C1["snow"]["tc_min"] + W_T * x, q_snow=3.0e-5), (-0.3, 0.0, 0.3, 0.7))
    s = C1["snow"]
    out["snow_n0_low"] = Switch("1mom", "limiter_rel_width", _at_snow_limit(TM - 20.0, lambda h: s["n0s_lo"] * h), mid)
    out["snow_n0_cap"] = Switch("1mom", "limiter_rel_width", _at_snow_limit(TM - 30.0, lambda h: s["n0s_max"]), mid)
    # decides only for snow near 1e-12 kg/m3, far below ICON's threshold (vote C9)
    out["snow_n0_high"] = Switch("1mom", "limiter_rel_width", _at_snow_limit(TM + 1.0, lambda h: s["n0s_hi"] * h), mid,
                                 C1_LOW, ("presence_width",))
    for sp in cp.SPECIES:
        out[f"{sp}_threshold_2mom"] = Switch("2mom", "presence_width", lambda x, sp=sp: {
            "t": 260.0, f"q_{sp}": (QC + W_Q * x) / RHO, f"n_{sp}": QC / Q * _two(sp)[f"n_{sp}"]})
        for lim in ("x_min", "x_max"):
            out[f"{sp}_{lim}"] = Switch("2mom", "limiter_rel_width", lambda x, sp=sp, lim=lim: {
                "t": warm, **_two(sp, C2[f"{sp}_{lim}"] * jnp.exp(W_LIM * x))}, mid)
    out["rain_in_cloud"] = Switch("2mom", "presence_width", lambda x: {
        "t": warm, **_two("rain"), "q_cloud": (QC + W_Q * x) / RHO, "n_cloud": 1.0e8})
    # the drop size where ICON's two rain shapes differ most: the mu-D factor is largest at D = cmu3 (vote E1)
    out["rain_in_cloud_1mm"] = Switch("2mom", "presence_width", lambda x: {
        "t": warm, **_two("rain", _rain_mass(C2["cmu3"])), "q_cloud": (QC + W_Q * x) / RHO, "n_cloud": 1.0e8})
    out["melting_2mom"] = Switch("2mom", "temperature_width_K", lambda x: {
        "t": TM - W_T * x, **{k: v for sp in cp.SPECIES[2:] for k, v in _two(sp).items()}})
    return out


SWITCHES = _switches()
ARRAYS = {"1mom": ("t", "rho", "q_cloud", "q_rain", "q_ice", "q_snow", "q_graupel", "n_cloud_s"),
          "2mom": ("t", "rho", *(f"{v}_{sp}" for sp in cp.SPECIES for v in "qn"))}


def band_inputs(label, x):
    """All array arguments of the kernel, [len(x), 1] (the surface droplet number [len(x)])."""
    s = SWITCHES[label]
    a = {**dict.fromkeys(ARRAYS[s.routine], 0.0), "rho": RHO, **s.inputs(x)}
    if s.routine == "1mom" and "n_cloud_s" not in s.inputs(x):
        a["n_cloud_s"] = 1.0e8
    return {k: v if k == "n_cloud_s" else v[:, None] for k, v in
            ((k, jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape)) for k, v in a.items())}


def band_config(label, config):
    return config._replace(**dict.fromkeys(SWITCHES[label].off, 0.0))


def kernel(routine):
    """(jit-compiled kernel, its static argument)"""
    if routine == "1mom":
        return cp.jitted(irr.icon_compute_field_dbz_1mom), {}
    return cp.jitted(irr.icon_compute_field_dbz_2mom), dict(luse_mu_dm_rain=True)


def band_z(label, x, config):
    """Z of the cells of one switch at the positions ``x`` (differentiable in ``x``)."""
    s = SWITCHES[label]
    k, static = kernel(s.routine)
    c = s.c or {"1mom": C1, "2mom": C2}[s.routine]
    return k(c, **band_inputs(label, x), **static, config=band_config(label, config))[:, 0]


def signed(soft, hard):
    return (soft - hard) / np.where(hard == 0.0, 1.0, hard)


def gaps(soft, hard, names):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise SystemExit("non-finite Z")
    if soft[hard == 0.0].any():
        raise SystemExit("the default is not 0 where ICON is 0")
    g = np.abs(signed(soft, hard))
    return {names(i): float(g[i]) for i in zip(*np.nonzero(g))}


def sweep():
    """Z_default / Z_hard on grids at ICON's default constants; only the cloud water around rain is inside a presence band."""
    q, near = np.geomspace(QC + W_Q, 2.0e-2, 4001), np.linspace(-0.03, 0.03, 61)
    below, above = TM - np.geomspace(1e-9, 0.1, 41), TM + np.linspace(0.0, 0.06, 13)
    cold, away = TM - 40.0 + np.linspace(-0.06, 0.06, 25), np.linspace(195.0, 330.0, 271)
    cap = TM - math.log(C1["znimax"] / C1["cooper_a"]) / C1["cooper_b"]
    c1 = {"scheme 2": C1, "schemes 1, 3": irr.icon_dbz_1mom_constants(cp.IconCloudiceConfig(), igscp=1)}

    def show(what, c, label=None, **a):
        routine = "2mom" if c is C2 else "1mom"
        f, static = kernel(routine)
        if c is not C2:                 # the 3-D droplet number, so that every argument has the same shape
            static = dict(igscpaer=2)
            a = {"n_cloud": 1.0e8, **a}
        names = [k for k in ARRAYS[routine] if k != "n_cloud_s"]
        shape = np.broadcast_shapes(*map(np.shape, a.values()))
        a = {**dict.fromkeys(names, 0.0), "rho": 1.0, **a}
        soft, hard = (np.asarray(f(c, **{k: jnp.asarray(np.broadcast_to(v, shape)) for k, v in a.items()}, **static, config=k))
                      for k in (DEFAULT, HARD))
        ratio = 1.0 + signed(soft, hard)
        at = {k: np.broadcast_to(v, shape) for k, v in (label or a).items() if np.ndim(v)}
        if "t" in at:                   # as an offset: T_melt - 1e-9 K would be printed as T_melt
            at["t - T_melt"] = at.pop("t") - TM
        low, high = (f"{ratio.flat[i]:.5f} ({10.0 * math.log10(ratio.flat[i]):+.3f} dB) at "
                     + ", ".join(f"{k} {v.flat[i]:.7g}" for k, v in at.items()) for i in (ratio.argmin(), ratio.argmax()))
        print(f"RESULT sweep {what}: default / ICON from {low} to {high}")

    d = np.append(np.geomspace(*(C2["rain_a_geo"] * C2[f"rain_{x}"] ** C2["rain_b_geo"] for x in ("x_min", "x_max")), 401),
                  C2["cmu3"])[:, None]
    for u in (1e-6, 0.25, 0.5, 0.9, 1.0):
        show(f"rain, cloud water at {u:g} of its band", C2, dict(diameter_mm=1e3 * d), t=280.0, q_rain=Q, n_rain=Q / _rain_mass(d),
             q_cloud=QC + W_Q * u, n_cloud=1.0e8)
    for name, c in c1.items():
        for where, t in (("at and above T_melt", above), ("around T_melt - 40", cold), ("195 to 330 K", away),
                         ("in the 0.1 K below T_melt", below)):
            show(f"snow, one-moment {name}, {where}", c, t=t[:, None], q_snow=q)
    show("graupel, one-moment, in the 0.1 K below T_melt", C1, t=below[:, None], q_graupel=q)
    show("cloud ice, one-moment, in the 0.1 K below T_melt", C1, t=below[:, None], q_ice=q)
    show("cloud ice, one-moment, around the crystal cap", C1, t=cap + 5.0 * near[:, None], q_ice=q)
    show("cloud water, one-moment, around the droplet floor", C1, t=280.0, q_cloud=q, n_cloud=C1["n_cloud_min"] * (1.0 + near[:, None]))
    for sp in cp.SPECIES:
        for lim in ("x_min", "x_max"):
            n = q / (C2[f"{sp}_{lim}"] * (1.0 + near[:, None]))
            show(f"{sp}, two-moment, around {lim}", C2, t=280.0, **{f"q_{sp}": q, f"n_{sp}": n})
            if sp in cp.SPECIES[2:]:
                show(f"{sp}, two-moment, around {lim}, just below T_melt", C2, t=TM - 1e-9, **{f"q_{sp}": q, f"n_{sp}": n})
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir", nargs="?", type=Path)
    ap.add_argument("--write", type=Path)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    if a.sweep:
        return sweep()
    if not (a.fixture_dir and a.write):
        ap.error("FIXTURE_DIR and --write, or --sweep")
    table = {f: {"bands": {}} for f in CONFIGS}
    for label, s in SWITCHES.items():
        x = jnp.array(s.x)
        hard = np.asarray(band_z(label, x, HARD))
        for f, config in CONFIGS.items():
            soft = np.asarray(band_z(label, x, config))
            table[f]["bands"].update(gaps(soft, hard, lambda i, label=label, s=s: f"{label}:{s.x[i[0]]}"))
            if f == s.field:
                own = signed(soft, hard)
        print(f"RESULT band {label} ({s.field}): difference at x = " + ", ".join(
            f"{x}: {g:+.3e}" for x, g in zip(s.x, own)) + f"; Z hard {hard[1]:.3e} mm6/m3")
    meta = json.loads((a.fixture_dir / "meta.json").read_text())
    worst, most = dict.fromkeys(CONFIGS, (0.0, "")), dict.fromkeys(CONFIGS, (0.0, ""))
    above = dict.fromkeys(CONFIGS, (0.0, "no cell"))
    for name, m in meta.items():
        if not m["entry"].startswith("dbz_"):
            continue
        with np.load(a.fixture_dir / f"{name}.npz") as f:
            z = dict(f)
        mask = cp.cells(z)
        hard = np.where(mask, cp.run_dbz(z, m["init"], m["entry"], irr), 0.0)
        for f, config in CONFIGS.items():
            soft = np.where(mask, cp.run_dbz(z, m["init"], m["entry"], irr, config=config), 0.0)
            g = table[f][name] = gaps(soft, hard, lambda i: ",".join(map(str, i)))
            d = signed(soft, hard)
            i = np.unravel_index(np.argmax(d), d.shape)
            above[f] = max(above[f], (d[i], f"{name} [{','.join(map(str, i))}]"))
            if g:
                cell = max(g, key=g.get)
                worst[f] = max(worst[f], (g[cell], f"{name} [{cell}]"))
                i = np.unravel_index(np.argmax(np.abs(soft - hard)), hard.shape)
                most[f] = max(most[f], (abs(soft[i] - hard[i]), f"{name} {[int(j) for j in i]} (hard {hard[i]:.4e})"))
    for f, (g, where) in worst.items():
        n = sum(len(c) for k, c in table[f].items() if k != "bands")
        print(f"RESULT gap {f}: {n} fixture cells differ, largest {g:.4e} in {where}; largest "
              f"absolute difference {most[f][0]:.4e} mm6/m3 in {most[f][1]}; largest above ICON {above[f][0]:+.4e} in {above[f][1]}")
    lines = [f' "{f}": {{\n' + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in per.items()) + "\n }"
             for f, per in table.items()]
    a.write.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
