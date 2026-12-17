"""ICON GWD port (ifs_wms.wms_drag with icon_wms_config) vs the banked compiled-oracle
fixtures (run_oracle.py), fp64.

  compare_port.py FIX_DIR                     A: hard form (every width 0), bitwise per array
  compare_port.py FIX_DIR --mutant nc|cap     C: a deliberately wrong port; exit 4 when not
                                              bitwise (the control must fail)
  compare_port.py FIX_DIR --gaps OUT.json     E: RULE 5 gaps, per fixture column, each width at
                                              its default (others 0) and all at default
  compare_port.py FIX_DIR --band-flux         B: launch flux that puts an L137 column's largest
                                              pre-cap tendency at BAND_TARGET (votes G15-G19)

Run A/C with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
(no FMA contraction, no algebraic rewrites; the oracle is gfortran -O0 -ffp-contract=off).
No libm hooks: the hard path's transcendentals (spectrum exp, azimuth cos/sin) are
evaluated in CPython's math module = glibc, as gfortran's.  Exit 4 = not bitwise."""
import argparse
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms import (  # noqa: E402
    icon_wms_config, wms_drag, wms_launch_level,
)

MISMATCH_EXIT = 4
WIDTHS = {"n2_floor_rel_width": 0.01, "speed_width_m_s": 0.01, "saturation_rel_width": 0.01,
          "deposit_rel_width": 0.01, "tendency_cap_rel_width": 0.01}
HARD = {k: 0.0 for k in WIDTHS}
RAW = ("tenu", "tenv", "fluxu", "fluxv")
POST = ("tenu_post", "tenv_post")
MUTANTS = {"nc": dict(n_phase_speeds=21), "cap": dict(tendency_cap_m_s2=0.0)}


def cases(fix_dir):
    fix_dir = Path(fix_dir)
    meta = json.loads((fix_dir / "meta.json").read_text())
    for f in sorted(fix_dir.glob("*.npz")):
        yield f.stem, dict(np.load(f)), dict(meta[f.stem], **meta["constants"])


def config(m, widths=HARD, **over):
    return icon_wms_config(flux_launch_pa=m["fluxlaun"], c_star=m["gcstar"],
                           launch_level=m["klaunch"], **dict(widths, **over))


def run(z, m, cfg):
    """(dudt, dvdt, flux_u, flux_v) of the port, jitted, on fixture ``z``."""
    a = {k: jnp.asarray(z[f"in_{k}"]) for k in ("T", "u", "v", "p_full", "p_half", "geo_full", "lat")}
    pgaw = jnp.ones_like(a["lat"])          # read only by launch_flux_mode "ifs"

    @jax.jit
    def f(T, u, v, pf, ph, geo, lat):
        return wms_drag(T, u, v, pf, ph, geo, lat, pgaw, launch_level=cfg.launch_level,
                        dt_gw=m["ptstep"], cfg=cfg, g=m["g"], R_d=m["R_d"], c_pd=m["c_pd"])
    return [np.asarray(x) for x in f(a["T"], a["u"], a["v"], a["p_full"], a["p_half"],
                                     a["geo_full"], a["lat"])]


def outputs(z, m, widths=HARD, **over):
    """Port arrays keyed like the oracle's: raw gwdrag_wms (no ICON post-processing) and
    the post-processed tendencies."""
    raw = run(z, m, config(m, widths, **dict(over, top_layer_factor=1.0, tendency_cap_m_s2=0.0)))
    post = run(z, m, config(m, widths, **over))
    return dict(zip(RAW, raw)) | dict(zip(POST, post[:2]))


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def compare(fix_dir, mutant=None):
    n = bad = 0
    for name, z, m in cases(fix_dir):
        lev = wms_launch_level(z["in_pref"])
        if lev != m["klaunch"]:
            print(f"  {name}: launch level {lev} != oracle klaunch {m['klaunch']}")
            n, bad = n + 1, bad + 1
        got = outputs(z, m, **MUTANTS.get(mutant, {}))
        for k, v in got.items():
            n += 1
            ref = z[f"out_{k}"]
            if not same(np.ascontiguousarray(v), np.ascontiguousarray(ref)):
                bad += 1
                d = np.abs(v - ref)
                print(f"  {name} {k}: NOT bitwise (max abs {d.max():.3e}, rel "
                      f"{d.max() / max(np.abs(ref).max(), 1e-300):.3e}, {int((d != 0).sum())} cells)")
    print(f"RESULT port{'' if mutant is None else ' mutant ' + mutant}: {n - bad}/{n} arrays bitwise")
    return 0 if bad == 0 else MISMATCH_EXIT


def column_gaps(fix_dir, widths):
    """Per fixture, per column: max over the six arrays and levels of |smooth - hard| /
    max|hard| (that array, that column; 1e-300 floor)."""
    out = {}
    for name, z, m in cases(fix_dir):
        h, s = outputs(z, m), outputs(z, m, widths)
        col = np.zeros(z["in_T"].shape[0])
        for k in h:
            col = np.maximum(col, np.abs(s[k] - h[k]).max(1) / np.maximum(np.abs(h[k]).max(1), 1e-300))
        out[name] = col.tolist()
    return out


def gaps(fix_dir):
    g = {k: column_gaps(fix_dir, dict(HARD, **{k: v})) for k, v in WIDTHS.items()}
    g["all_default"] = column_gaps(fix_dir, WIDTHS)
    return g


BAND_SRC = "l137_dt86400_f4.0e+00"   # columns 2-4 are the only ones past the cap at 4 Pa
BAND_TARGET = 0.05 - 1.0e-4          # [m/s2] inside the C1 band, below the cap (vote G16)


def band_flux(fix_dir, lo=1.0, hi=4.0, tol=1.0e-7, nmax=60):
    """Per column, bisect the launch flux so max |pre-cap tendency| (top-layer factor on, cap
    off, hard form) = BAND_TARGET; G15/G17/G18.  The smallest f*, rounded to 6 significant
    digits, is re-measured (G19)."""
    z = dict(np.load(Path(fix_dir) / f"{BAND_SRC}.npz"))
    meta = json.loads((Path(fix_dir) / "meta.json").read_text())
    m = dict(meta[BAND_SRC], **meta["constants"])
    cfg0 = config(m, tendency_cap_m_s2=0.0)

    def peak(col):
        a = [jnp.asarray(z[f"in_{k}"][col:col + 1]) for k in ("T", "u", "v", "p_full", "p_half",
                                                               "geo_full", "lat")]

        @jax.jit
        def f(flux):
            du, dv, _, _ = wms_drag(*a, jnp.ones_like(a[-1]), launch_level=cfg0.launch_level,
                                    dt_gw=m["ptstep"], cfg=cfg0._replace(flux_launch_pa=flux),
                                    g=m["g"], R_d=m["R_d"], c_pd=m["c_pd"])
            return jnp.maximum(jnp.abs(du).max(), jnp.abs(dv).max())
        return lambda x: float(f(jnp.float64(x)))

    best = None
    for col in range(z["in_T"].shape[0]):
        g = peak(col)
        a, b = lo, hi
        if not g(a) < BAND_TARGET < g(b):
            print(f"  col {col}: no bracket (peak {g(a):.4e} at {a}, {g(b):.4e} at {b})")
            continue
        for _ in range(nmax):
            c = 0.5 * (a + b)
            v = g(c)
            if abs(v - BAND_TARGET) < tol:
                break
            a, b = (c, b) if v < BAND_TARGET else (a, c)
        print(f"  col {col}: f* {c!r} peak {v!r}")
        if best is None or c < best[1]:
            best = (col, c, g)
    if best is None:
        print("RESULT band-flux: no column brackets the target")
        return 1
    col, c, g = best
    fr = float(f"{c:.6g}")
    v = g(fr)
    ok = abs(abs(v) - 0.05) < 0.5 * WIDTHS["tendency_cap_rel_width"] * 0.05
    print(f"RESULT band-flux: {BAND_SRC} col {col} flux {fr!r} peak pre-cap {v!r} "
          f"({'inside' if ok else 'OUTSIDE'} the default band)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fix_dir")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--gaps")
    ap.add_argument("--band-flux", action="store_true")
    a = ap.parse_args()
    if a.band_flux:
        return band_flux(a.fix_dir)
    if a.gaps:
        g = gaps(a.fix_dir)
        Path(a.gaps).write_text(json.dumps(g, indent=1))
        for k, v in g.items():
            print(f"RESULT gap {k}: max {max(max(c) for c in v.values()):.3e} over "
                  f"{sum(len(c) for c in v.values())} columns")
        return 0
    return compare(a.fix_dir, a.mutant)


if __name__ == "__main__":
    sys.exit(main())
