"""Where the ion drag stops being usable going down: how much wind one step leaves, and where single precision fails (F2, F9 in RULES.md).

    JAX_ENABLE_X64=1 python ion_drag_low_levels.py

No verdict.  ``icon_ion_drag`` at its default, wind (80, -35) m/s, gravity 9.80665 m/s2, latitudes 0.01, 0.7 and 1.5, the three solar
activities, steps of 300 and 1800 s, every 0.1 km from 5 to 100 km and every 1 km up to 400 km; float32 against float64.  Heights are
geopotential / gravity.  Every result depends on its own level only, so one derivative per input gives all levels.
BANK lines: the same comparison on the levels of ``iondrag_columns``, and what ICON's banked results leave of the wind."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("upatmo_drag_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
up = cp.up

KM = np.round(np.concatenate([np.arange(5.0, 100.0, 0.1), np.arange(100.0, 400.5, 1.0)]), 1)
LATITUDES = (0.01, 0.7, 1.5)
INPUTS = ("u", "v", "qv", "gravity", "geopotential", "cp")
RESULTS = ("dudt", "dvdt", "dtdt")
DEFAULT = {k: getattr(up.IconUpatmoDragConfig(), k) for k in up.ICON_UPATMO_DRAG_HARD_LIMIT}


def scan(activity, dt, dtype):
    """values (result, latitude, height) and per input the derivatives of the same shape in reverse and in forward mode"""
    shape, g = (len(LATITUDES), KM.size), up.constants.g_icon
    x = dict(zip(INPUTS, (jnp.full(shape, v, dtype) for v in (80.0, -35.0, 1.0e-4, g, 0.0, 1005.0)), strict=True))
    x["geopotential"] = jnp.broadcast_to(jnp.asarray(1.0e3 * g * KM, dtype), shape)

    def f(x):
        t = up.icon_ion_drag(**x, latitude=jnp.asarray(LATITUDES, dtype), dt=jnp.asarray(dt, dtype),
                             config=up.IconUpatmoDragConfig(solar_activity=activity))
        return jnp.stack([t.dudt, t.dvdt, t.dtdt])
    y, back = jax.vjp(f, x)
    rows = [back(jnp.zeros_like(y).at[i].set(1.0))[0] for i in range(len(RESULTS))]
    slopes = {}
    for k in INPUTS:
        forward = jax.jvp(f, (x,), ({n: jnp.ones_like(v) if n == k else jnp.zeros_like(v) for n, v in x.items()},))[1]
        slopes[k] = [np.asarray(d, np.float64) for d in (jnp.stack([r[k] for r in rows]), forward)]
    return np.asarray(y, np.float64), slopes


def top(bad):
    """The highest height at which ``bad`` (latitude, height) is true for any latitude"""
    return KM[bad.any(axis=0)].max(initial=0.0)


def heights(values):
    return "nowhere" if max(values) == 0.0 else f"up to {min(values):g} to {max(values):g} km"


def off(y4, y8, share=0.01):
    return np.isfinite(y4) & (np.abs(y4 - y8) > share * np.abs(y8))


def main():
    for dt in (300.0, 1800.0):
        double, single = ({a: scan(a, dt, d) for a in up._ION_DRAG} for d in (np.float64, np.float32))
        print(f"STEP {dt:g} s; ranges are over the solar activities")
        left = [np.hypot(80.0 + dt * y[0], -35.0 + dt * y[1]) / np.hypot(80.0, 35.0) for y, _ in double.values()]
        for share in (0.5, 0.9, 0.99):
            print(f"  WIND less than {share:g} of the speed is left after one step {heights([top(x < share) for x in left])}")
        pairs = [(single[a], double[a]) for a in double]
        for i, name in enumerate(RESULTS):
            y = [(s[0][i], d[0][i]) for s, d in pairs]
            print(f"  VALUE {name}: not finite {heights([top(~np.isfinite(a)) for a, _ in y])}; "
                  f"exactly 0 where float64 is not {heights([top((a == 0.0) & (b != 0.0)) for a, b in y])}; "
                  f"more than 1 % off {heights([top(off(a, b)) for a, b in y])}, "
                  f"above 15 km by at most {max(np.abs(a - b)[:, KM > 15.0].max() for a, b in y):.1e}")
            for k in INPUTS:
                z = [(s[1][k][m][i], d[1][k][m][i]) for s, d in pairs for m in (0, 1)]
                if not any(b.any() for _, b in z):
                    continue
                print(f"    by {k}: not finite {heights([top(~np.isfinite(a)) for a, _ in z])}; more than 1 % off {heights([top(off(a, b)) for a, b in z])}")
    bank = cp.Bank(HERE.parent / "banked" / "fixtures")
    for label, kw, out in bank.calls("iondrag_columns"):
        km, dt = kw["pgeom1"] / kw["grav"] / 1.0e3, kw["psteplen"]
        y = {}
        for dtype in (np.float64, np.float32):
            f, a = cp.kernel("iondrag", kw, dtype, DEFAULT)
            value, back = jax.vjp(f, a)
            slope = back({k: jnp.ones_like(v) if k == "pvom" else jnp.zeros_like(v) for k, v in value.items()})[0]["geopotential"]
            y[dtype] = [np.asarray(v, np.float64) for v in (value["pvom"], slope)]
        (value8, _), (value4, slope4) = y[np.float64], y[np.float32]
        text = [f"{what} {int(m.sum())}" + (f" ({km[m].min():.1f} to {km[m].max():.1f} km)" if m.any() else "") for what, m in (
            ("not finite", ~np.isfinite(value4)), ("0 for a value that is not 0", (value4 == 0.0) & (value8 != 0.0)),
            ("finite with a derivative by geopotential that is not", np.isfinite(value4) & ~np.isfinite(slope4)))]
        print(f"BANK {label}, {dt:g} s, du/dt in {km.size} cells: " + "; ".join(text))
        left = np.hypot(kw["pum1"] + dt * out["pvom"], kw["pvm1"] + dt * out["pvol"]) / np.hypot(kw["pum1"], kw["pvm1"])
        print("  median share of the wind speed left: " + ", ".join(
            f"{lo} to {hi} km {np.median(left[(km >= lo) & (km < hi)]):.3f}" for lo, hi in ((0, 20), (20, 23), (23, 25), (25, 27), (27, 30), (30, 50))))


if __name__ == "__main__":
    main()
