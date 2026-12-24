"""RULE 5 gaps of the radar reflectivity port: how far the differentiable default is from ICON's hard form.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON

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
limit decides nothing, and at the threshold 1e-13 used there the default presence band would hide it."""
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


def gaps(soft, hard, names):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise SystemExit("non-finite Z")
    if soft[hard == 0.0].any():
        raise SystemExit("the default is not 0 where ICON is 0")
    g = np.abs(soft - hard) / np.where(hard == 0.0, 1.0, np.abs(hard))
    return {names(i): float(g[i]) for i in zip(*np.nonzero(g))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir", type=Path)
    ap.add_argument("--write", required=True, type=Path)
    a = ap.parse_args()
    table = {f: {"bands": {}} for f in CONFIGS}
    for label, s in SWITCHES.items():
        x = jnp.array(s.x)
        hard = np.asarray(band_z(label, x, HARD))
        for f, config in CONFIGS.items():
            table[f]["bands"].update(gaps(np.asarray(band_z(label, x, config)), hard,
                                          lambda i, label=label, s=s: f"{label}:{s.x[i[0]]}"))
        own = table[s.field]["bands"]
        print(f"RESULT band {label} ({s.field}): gap at x = " + ", ".join(
            f"{x}: {own.get(f'{label}:{x}', 0.0):.3e}" for x in s.x) + f"; Z hard {hard[1]:.3e} mm6/m3")
    meta = json.loads((a.fixture_dir / "meta.json").read_text())
    worst, most = dict.fromkeys(CONFIGS, (0.0, "")), dict.fromkeys(CONFIGS, (0.0, ""))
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
            if g:
                cell = max(g, key=g.get)
                worst[f] = max(worst[f], (g[cell], f"{name} [{cell}]"))
                i = np.unravel_index(np.argmax(np.abs(soft - hard)), hard.shape)
                most[f] = max(most[f], (abs(soft[i] - hard[i]), f"{name} {[int(j) for j in i]} (hard {hard[i]:.4e})"))
    for f, (g, where) in worst.items():
        n = sum(len(c) for k, c in table[f].items() if k != "bands")
        print(f"RESULT gap {f}: {n} fixture cells differ, largest {g:.4e} in {where}; largest "
              f"absolute difference {most[f][0]:.4e} mm6/m3 in {most[f][1]}")
    lines = [f' "{f}": {{\n' + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in per.items()) + "\n }"
             for f, per in table.items()]
    a.write.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
