"""Where the ion drag stops being usable going down: how much wind one step leaves, and where single precision fails (F2, F9 in RULES.md).

    JAX_ENABLE_X64=1 python ion_drag_low_levels.py

No verdict.  ``icon_ion_drag`` at its default, wind (80, -35) m/s, gravity 9.80665 m/s2, latitudes 0.01, 0.7 and 1.5, the three solar
activities, steps of 300 and 1800 s, every 0.1 km from 5 to 100 km and every 1 km up to 400 km; float32 against float64.  Heights are
geopotential / gravity.  Every result depends on its own level only, so one derivative per input gives all levels; derivatives are
compared with themselves and with the largest one, for a relative change of an input, of the same result in the same cell.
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
    """The inputs, the values (result, latitude, height), and the derivatives (input, result, latitude, height) in reverse and in forward mode"""
    shape, g = (len(LATITUDES), KM.size), up.constants.g_icon
    x = dict(zip(INPUTS, (jnp.full(shape, v, dtype) for v in (80.0, -35.0, 1.0e-4, g, 0.0, 1005.0)), strict=True))
    x["geopotential"] = jnp.broadcast_to(jnp.asarray(1.0e3 * g * KM, dtype), shape)

    def f(x):
        t = up.icon_ion_drag(**x, latitude=jnp.asarray(LATITUDES, dtype), dt=jnp.asarray(dt, dtype),
                             config=up.IconUpatmoDragConfig(solar_activity=activity))
        return jnp.stack([t.dudt, t.dvdt, t.dtdt])
    y, back = jax.vjp(f, x)
    rows = [back(jnp.zeros_like(y).at[i].set(1.0))[0] for i in range(len(RESULTS))]
    reverse = [jnp.stack([r[k] for r in rows]) for k in INPUTS]
    forward = [jax.jvp(f, (x,), ({n: jnp.ones_like(v) if n == k else jnp.zeros_like(v) for n, v in x.items()},))[1] for k in INPUTS]
    return (np.stack([np.asarray(x[k], np.float64) for k in INPUTS]), np.asarray(y, np.float64),
            {m: np.stack([np.asarray(d, np.float64) for d in ds]) for m, ds in (("reverse", reverse), ("forward", forward))})


def up_to(masks):
    """The highest height at which a mask (..., height) is true, over the masks (one per solar activity)"""
    tops = [KM[:m.shape[-1]][m.reshape(-1, m.shape[-1]).any(axis=0)].max(initial=0.0) for m in masks]
    if max(tops) == 0.0:
        return "nowhere"
    return f"up to {min(t for t in tops if t):g} to {max(tops):g} km" + (" (for some activities nowhere)" if min(tops) == 0.0 else "")


def main():
    low = int((KM < 100.0).sum())
    for dt in (300.0, 1800.0):
        pairs = [(scan(a, dt, np.float32), scan(a, dt, np.float64)) for a in up._ION_DRAG]
        print(f"STEP {dt:g} s; each range is over the solar activities")
        left = [np.hypot(80.0 + dt * y[0], -35.0 + dt * y[1])[:, :low] / np.hypot(80.0, 35.0) for _, (_, y, _) in pairs]
        print("  WIND below 100 km: " + "; ".join(f"less than {s:g} of the speed left after one step {up_to([x < s for x in left])}" for s in (0.5, 0.9, 0.99)))
        for j, latitude in enumerate(LATITUDES):
            print(f"    latitude {latitude:g}: less than half of the speed left {up_to([x[j] < 0.5 for x in left])}")
        single = np.concatenate([np.concatenate([s[1].ravel(), *(d.ravel() for d in s[2].values())]) for s, _ in pairs])
        print(f"  NOT FINITE in float32, values and derivatives together: {int(np.isnan(single).sum())} NaN, {int(np.isinf(single).sum())} infinite; "
              f"in float64 {sum(int((~np.isfinite(x)).sum()) for _, d in pairs for x in (d[1], *d[2].values()))}")
        for i, name in enumerate(RESULTS):
            y = [(s[1][i], d[1][i]) for s, d in pairs]
            wrong = [np.isfinite(a) & (np.abs(a - b) > 0.01 * np.abs(b)) for a, b in y]
            print(f"  VALUE {name}: not finite {up_to([~np.isfinite(a) for a, _ in y])}; exactly 0 where float64 is not {up_to([(a == 0.0) & (b != 0.0) for a, b in y])}; "
                  f"finite and more than 1 % off {up_to(wrong)}")
            above = [w & (KM > 15.0) for w in wrong]
            if any(w.any() for w in above):
                print(f"    the cells above 15 km that are more than 1 % off: from {min(KM[w.any(axis=0)].min(initial=1e9) for w in above):g} km, float32 "
                      f"{min(a[w].min(initial=0.0) for w, (a, _) in zip(above, y, strict=True)):.1e} to {max(a[w].max(initial=0.0) for w, (a, _) in zip(above, y, strict=True)):.1e}, "
                      f"float64 up to {max(np.abs(b[w]).max(initial=0.0) for w, (_, b) in zip(above, y, strict=True)):.1e}")
            for mode in ("reverse", "forward"):
                for group in (("u", "v", "qv", "cp"), ("gravity", "geopotential")):
                    at = [INPUTS.index(k) for k in group]
                    z = []
                    for s, d in pairs:
                        single, double, size = s[2][mode][at, i], d[2][mode][at, i], np.abs(d[0])
                        largest = (np.abs(d[2][mode][:, i]) * size).max(axis=0)
                        error = np.abs(single - double)
                        z.append((~np.isfinite(single), error > 0.01 * np.abs(double), error * size[at] > 0.01 * largest, np.abs(double) * size[at] / largest))
                    under, over = KM <= 23.0, KM > 23.0
                    print(f"    {mode} derivative by {', '.join(group)}: not finite {up_to([a for a, *_ in z])}; up to 23 km off by more than 1 % of itself "
                          f"{up_to([a & under for _, a, *_ in z])}, of the largest derivative of this result there {up_to([a & under for _, _, a, _ in z])}")
                    cells = [a & over for _, a, *_ in z]
                    if any(c.any() for c in cells):
                        km = np.concatenate([np.broadcast_to(KM, c.shape)[c] for c in cells])
                        print(f"      above 23 km off by more than 1 % of itself: {km.size} of {sum(c[..., over].size for c in cells)}, {km.min():g} to {km.max():g} km, themselves at "
                              f"most {max(share[c].max(initial=0.0) for c, (*_, share) in zip(cells, z, strict=True)):.1e} of the largest there; of the largest {up_to([a & over for _, _, a, _ in z])}")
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
