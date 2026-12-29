"""look.py: where the additional July turns of the top soil layer come from (arm Bc and others against A), and which measure reproduces the published counts."""
import glob, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__))
def load(a, w):  # noqa: E302
    z = [np.load(f) for f in sorted(glob.glob(f"{D}/out/cells/{a}.{w}.p*.npz"))]; return {k: np.concatenate([x[k] for x in z], 1 if z[0][k].ndim == 2 and k not in ("T0", "T_end") else 0) for k in z[0].files if k not in ("water_rest", "z")}  # noqa: E702
def turns(d, x):  # noqa: E302
    m = np.zeros(d.shape, bool); m[1:] = (d[1:] * d[:-1] < 0) & (np.minimum(abs(d[1:]), abs(d[:-1])) > x); return m  # noqa: E702
for w in ("jan", "jul"):  # noqa: E305
    A = load("A", w); dA = A["top"].astype(float) - A["top0"]  # noqa: E702
    for b in sys.argv[1:]:
        if not glob.glob(f"{D}/out/cells/{b}.{w}.p*.npz"): continue  # noqa: E701
        B = load(b, w); o = np.argsort(B["cell"]); oA = np.argsort(A["cell"]); assert (B["cell"][o] == A["cell"][oA]).all()  # noqa: E702
        dB = (B["top"].astype(float) - B["top0"])[:, o]; dA_ = dA[:, oA]; snow = (A["swe"][:, oA] > .1) | (B["swe"][:, o] > .1); lat = np.degrees(A["lat"][oA])  # noqa: E702
        print(f"\n{w} {b} against A: cell steps with snow {snow.mean():.3f}")
        for x in (.2, .5, 1, 2):
            tA, tB = turns(dA_, x), turns(dB, x)
            print(f"  turns > {x} K: all {tA.sum()} -> {tB.sum()} | with snow {(tA & snow).sum()} -> {(tB & snow).sum()} | without {(tA & ~snow).sum()} -> {(tB & ~snow).sum()} | same place and time {(tA & tB).sum()}"
                  + " | by latitude " + ", ".join(f"{l}..{h}: {(tA & ~snow)[:, (lat >= l) & (lat < h)].sum()} -> {(tB & ~snow)[:, (lat >= l) & (lat < h)].sum()}" for l, h in ((-90, -30), (-30, 0), (0, 30), (30, 60), (60, 90))))
        s = (~snow).all(0); print(f"  cells without snow all the time: {s.sum()}; rms difference of the top layer {np.sqrt(np.mean((B['top'][:, o] - A['top'][:, oA])[:, s]**2)):.3f} K, mean size of a half-hour step {abs(dA_[:, s]).mean():.3f} -> {abs(dB[:, s]).mean():.3f} K")
        c = (turns(dB, 1).sum(0) - turns(dA_, 1).sum(0)); k = np.argsort(-c)[:6]; print("  largest increases:", [(int(A["cell"][oA][i]), round(float(lat[i]), 1), int(c[i]), "snow" if snow[:, i].any() else "no snow", f"LAI {A['lai'][:, oA][0, i]:.1f}", f"evap {A['evap'][:, oA][:, i].mean() * 86400:.1f} -> {B['evap'][:, o][:, i].mean() * 86400:.1f} mm/d") for i in k])  # noqa: E702
        for v, f in (("skin", 1), ("h", 1), ("le", 1), ("rn", 1), ("T_2m", 1), ("evap", 86400), ("runoff", 86400), ("gpp", 1), ("swe", 1)):
            x = (B[v][:, o].astype(float) - A[v][:, oA]).mean(0) * f; north = (lat > 45) & snow.all(0)  # noqa: E702
            print(f"  {v}: mean change {np.nanmean(x):.3f}; cells with snow {np.nanmean(x[snow.all(0)]):.3f}; north of 45 N with snow {np.nanmean(x[north]) if north.any() else np.nan:.3f}; without snow {np.nanmean(x[s]):.3f}; rms {np.sqrt(np.nanmean(x**2)):.3f}")
