"""RULE 5 gaps of the hail and radar diagnostics: how far the differentiable default is from ICON's hard form.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON

Run as compare_port.py (its XLA_FLAGS, x64), with XLA's own exp / log.  Votes: RULES.md, vote E.
For every width field alone (that field at its default, the others 0) and for all of them (``all_default``):

    gap = |default - hard|   in every number of every banked call, in the unit of the output.

"hard" is the port with all widths 0: bitwise ICON with glibc's functions (compare_port.py).  Only non-zero gaps are written,
{field: {file: {"call__output:cell": gap}}}; a cell is "column" or "column,level or threshold", 0-based.  The reflectivity
(``dbz3d``) has no switch of its own: its gaps are those of nwp_radar_reflectivity/port/smooth_gaps.py.

The file ``bands`` is synthetic and has no compiled reference: the fixtures hold the thresholds and the doubles next to them, not
the inside of a band.  SWITCHES places three cells inside the band of every switch and one outside it (key "switch:position",
position in units of the band; the switch sits at 0).  The gradient tests use the same cells."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import NamedTuple

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

_spec = importlib.util.spec_from_file_location("nwp_opt_diag_hail_radar_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
hrd = cp.icon_hail_radar_diagnostics

DEFAULT = hrd.IconHailRadarConfig()
HARD = DEFAULT._replace(**hrd.ICON_HAIL_RADAR_HARD_LIMIT)
WIDTHS = {f: {**cp.HARD, f: getattr(DEFAULT, f)} for f in hrd.ICON_HAIL_RADAR_WIDTH_FIELDS}
WIDTHS["all_default"] = {f: getattr(DEFAULT, f) for f in hrd.ICON_HAIL_RADAR_WIDTH_FIELDS}

# --- one cell inside each switch's band; x = distance from the switch in units of the band ---
HAIL = cp.tables.PARTICLES["hail"]
W_REL, W_LIM, W_T, W_DOWN = (getattr(DEFAULT, f) for f in hrd.ICON_HAIL_RADAR_WIDTH_FIELDS)
DBZ, Z18 = (18.0,), 10.0**1.8                                  # ICON's default threshold [dBZ], [mm6/m3]
P = (3.0e4, 4.0e4, 5.0e4, 6.0e4, 7.0e4, 9.0e4)                 # [Pa]
HEIGHT = (9.0e3, 7.5e3, 6.0e3, 4.5e3, 3.0e3, 1.0e3)            # [m]
STORM = (0.0, 5.0, 100.0, 300.0, 300.0, 200.0)                 # echo top between levels 1 and 2 [mm6/m3]
ONE_SIDED, TWO_SIDED = (0.25, 0.5, 0.9, 1.5), (-0.6, 0.0, 0.6, 1.5)      # the last position is outside the band


class Switch(NamedTuple):
    field: str
    f: object                           # (positions x, config) -> one output per position
    x: tuple = ONE_SIDED


def levels(x, *values):
    """[position, level]: every value is a number or an array over the positions."""
    return jnp.stack([jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape) for v in values], axis=-1)


def below(limit, x):
    """The value that lies ``x`` bands below ``limit``: (limit - value) / (limit + value) = x W_REL."""
    return limit * (1.0 - W_REL * x) / (1.0 + W_REL * x)


def above(other, x):
    """The value that lies ``x`` bands above ``other`` (the larger of two)."""
    return other * (1.0 + W_LIM * x) / (1.0 - W_LIM * x)


def around(limit, x):
    """The value ``x`` half bands from ``limit``: the C1 maximum or minimum of the two joins the larger or smaller one at x = -1 and 1."""
    return limit * (1.0 + 0.5 * W_LIM * x) / (1.0 - 0.5 * W_LIM * x)


def condensate(x, config, stored, *, cold, temp, q):
    n = len(temp)
    one = levels(x, *([1.0] * n))
    kw = {"tcond10_max" if cold else "tcond_max": jnp.broadcast_to(jnp.asarray(stored, x.dtype), x.shape)}
    return hrd.icon_compute_field_tcond_max(rho=one, dz=100.0 * one, temp=levels(x, *temp), qc=levels(x, *q), qr=0.0 * one, config=config,
                                            **kw)[int(cold)]


def echo_top(pressure):
    """The echo top of the reflectivity ``z``: pressure [Pa] or height [m]; ``stored`` None = missing."""
    def f(x, config, z, stored=None, top=0):
        level = levels(x, *(P if pressure else HEIGHT))
        old = levels(x, hrd._MISSING if stored is None else stored)
        routine = hrd.icon_compute_field_echotop if pressure else hrd.icon_compute_field_echotopinm
        return routine(levels(x, *z), level, old, DBZ, top, config)[..., 0]
    return f


def hail(x, config, *, q=1.0e-3, n=None, mass=None, rate=1.0e-2, energy=10.0, rho=1.0, w=0.0, out="diameter"):
    """Surface hail of mean mass ``mass`` [kg] or number ``n`` [1/kg]."""
    mean = 1.0e-4 if mass is None else mass
    q, n = levels(x, q), levels(x, q / mean if n is None else n)
    rho = levels(x, rho)
    full = [jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape) for v in (rate, energy)]
    if out == "diameter":
        return hrd.icon_compute_field_dmhail_2mom_surf(HAIL, q, n, config)
    if out == "largest":
        return hrd.icon_compute_field_demaxhail_2mom_surf(HAIL, q_hail=q, n_hail=n, rho=rho, hail_gsp_rate=full[0], kef_hail_s=full[1],
                                                          config=config)
    wind = levels(x, 3.0, 3.0, 3.0)
    return hrd.icon_compute_field_kef_2mom_surf(HAIL, q_hail=q, n_hail=n, u=wind, v=wind, w=levels(x, *([w] * 6)),
                                                config=config._replace(lwindeffect=out == "energy flux with wind"))


def _switches():
    rel, lim, ten = "comparison_rel_width", "limiter_rel_width", (10.0, 5.0, 3.0, 0.0)
    out = {
        "cold layer": Switch("temperature_width_K", lambda x, c: condensate(
            x, c, 0.0, cold=True, temp=(250.0, hrd._T_COLD + W_T * x, 280.0), q=(0.01, 0.02, 0.01))),
        "stored condensate": Switch(lim, lambda x, c: condensate(x, c, 2.0, cold=False, temp=(250.0,), q=(above(2.0, x) / 100.0,))),
        "stored cold condensate": Switch(lim, lambda x, c: condensate(x, c, 2.0, cold=True, temp=(250.0,), q=(above(2.0, x) / 100.0,))),
        "column maximum": Switch(lim, lambda x, c: hrd.icon_compute_field_dbzcmax(levels(x, 0.0, 1.0e3, above(1.0e3, x), 10.0), 0, c)),
        "layer maximum": Switch(lim, lambda x, c: hrd.icon_compute_field_dbzlmx(
            levels(x, 1.0e4, 1.0e3, above(1.0e3, x), 1.0e4), levels(x, 3000.0, 1900.0, 1100.0, 100.0),
            levels(x, 3500.0, 2500.0, 1500.0, 500.0, 0.0), 1000.0, 2000.0, 0, c)),
        "largest embryo": Switch(lim, lambda x, c: hrd.icon_compute_hail_statistics(levels(x, ten[0], above(ten[0], x), *ten[1:]), c)[0]),
        "downdraught": Switch("downdraught_width_m_s", lambda x, c: hail(x, c, w=-W_DOWN * x, out="energy flux with wind")),
    }
    for name, f in (("pressure", echo_top(True)), ("height", echo_top(False))):
        out.update({
            # a thin echo above a storm; the storm's echo top lies between levels 3 and 4
            f"echo top {name}: upper layer": Switch(rel, lambda x, c, f=f: f(x, c, (0.0, below(Z18, x), 1.0, 5.0, 300.0, 200.0))),
            # nothing else reaches the threshold: weighted against a valid stored value, lower down
            f"echo top {name}: only echo": Switch(rel, lambda x, c, f=f, name=name: f(
                x, c, (0.0, below(Z18, x), 1.0, 1.0, 1.0, 1.0), 8.0e4 if name == "pressure" else 2.0e3)),
            # the lower level just above the threshold
            f"echo top {name}: just reached": Switch(rel, lambda x, c, f=f: f(
                x, c, (0.0, 1.0, Z18 * (1.0 + W_REL * x) ** (1.0 / hrd._RATE_EXPONENT), 300.0, 300.0, 200.0))),
            # the level above the first one searched
            f"echo top {name}: above the first level": Switch(rel, lambda x, c, f=f: f(x, c, (0.0, 0.0, below(Z18, x), 300.0, 300.0, 200.0), top=3)),
            # next to no echo above the storm (never a negative one)
            f"echo top {name}: weak echo above": Switch(rel, lambda x, c, f=f: f(x, c, (0.0, W_REL * Z18 * jnp.abs(x), 300.0, 300.0, 300.0, 200.0))),
            f"echo top {name}: stored": Switch(lim, lambda x, c, f=f, name=name: f(
                x, c, STORM, above(TOP[name], x) if name == "pressure" else TOP[name] ** 2 / above(TOP[name], x))),
        })
    for what in ("diameter", "energy flux"):
        out.update({
            f"smallest mass, {what}": Switch(lim, lambda x, c, what=what: hail(x, c, mass=around(HAIL["x_min"], x), out=what), TWO_SIDED),
            f"largest mass, {what}": Switch(lim, lambda x, c, what=what: hail(x, c, mass=around(HAIL["x_max"], x), out=what), TWO_SIDED),
            f"negative number, {what}": Switch(lim, lambda x, c, what=what: hail(x, c, n=-W_LIM * x * 1.0e-3 / HAIL["x_max"], out=what)),
        })
    out["mass and number negative, diameter"] = Switch(lim, lambda x, c: hail(x, c, q=-1.0e-3, n=-W_LIM * x * 1.0e-3 / HAIL["x_max"]))
    out["hail rate"] = Switch(rel, lambda x, c: hail(x, c, rate=below(DEFAULT.prhthresh, x), out="largest"))
    out["hail energy flux"] = Switch(rel, lambda x, c: hail(x, c, energy=below(DEFAULT.kefthresh, x), out="largest"))
    out["hail number"] = Switch(rel, lambda x, c: hail(x, c, rho=below(DEFAULT.qnhthresh, x), n=1.0, q=1.0e-4, out="largest"))
    return out


TOP = {name: float(echo_top(name == "pressure")(jnp.zeros(1), HARD, STORM)[0]) for name in ("pressure", "height")}
SWITCHES = _switches()


def band(label, x, widths):
    """The output of one switch at the positions ``x`` (differentiable in ``x``)."""
    return SWITCHES[label].f(x, DEFAULT._replace(**widths))


def gaps(soft, hard, name):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise SystemExit(f"{name}: not finite")
    g = np.abs(soft - hard)
    return {f"{name}:{','.join(map(str, i))}": float(g[i]) for i in zip(*np.nonzero(g))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir", type=Path)
    ap.add_argument("--write", type=Path, required=True)
    a = ap.parse_args()
    table = {f: {"bands": {}} for f in WIDTHS}
    for label, s in SWITCHES.items():
        x = jnp.array(s.x)
        hard = np.asarray(band(label, x, cp.HARD))
        for f, widths in WIDTHS.items():
            soft = np.asarray(band(label, x, widths))
            if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
                raise SystemExit(f"{label}: not finite")
            table[f]["bands"].update({f"{label}:{p}": float(abs(d)) for p, d in zip(s.x, soft - hard) if d})
            if f == s.field:
                print(f"RESULT band {label} ({f}): hard " + ", ".join(f"{p}: {h:.6g}" for p, h in zip(s.x, hard))
                      + "; default minus hard " + ", ".join(f"{d:+.3e}" for d in soft - hard), flush=True)
    worst = {}
    for name, (z, m) in cp.load(a.fixture_dir).items():
        for call in m["calls"]:
            if call["entry"] == "dbz3d":
                continue
            hard = cp.run_call(hrd, m["init"], call, z, False)
            for f, widths in WIDTHS.items():
                soft = cp.run_call(hrd, m["init"], call, z, False, widths)
                for k, x in soft.items():
                    found = gaps(x, hard[k], k)
                    table[f].setdefault(name, {}).update(found)
                    if found:
                        cell = max(found, key=found.get)
                        key = f, f"{call['entry']} {k.rsplit('__', 1)[1]}"
                        g, where, n = worst.get(key, (-1.0, "", 0))
                        i = tuple(map(int, cell.rsplit(":", 1)[1].split(",")))
                        text = f"{name}/{cell} (hard {hard[k][i]:.6g}, default {x[i]:.6g})"
                        worst[key] = (*max((g, where), (found[cell], text)), n + len(found))
    for (f, what), (g, where, n) in sorted(worst.items()):
        print(f"RESULT gap {f}, {what}: {n} numbers differ, largest {g:.4e} in {where}")
    print("RESULT table: " + ", ".join(f"{f} {sum(map(len, t.values()))}" for f, t in table.items()) + " entries")
    lines = [f' "{f}": {{\n' + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in per.items()) + "\n }" for f, per in table.items()]
    a.write.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
