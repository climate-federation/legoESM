"""look4.py: (1) where main's own changes since the two pull requests moved the surface jumps (old_A -> A); (2) how much of production's land has evaporation that goes on and off every other half hour."""
import glob, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); exec(open(D + "/look.py").read().split("for w in (")[0])  # noqa: E702
for w in ("jan", "jul"):
    X = {a: load(a, w) for a in ("old_A", "A", "Bc") if len(glob.glob(f"{D}/out/cells/{a}.{w}.p*.npz")) == 16}; o = {a: np.argsort(x["cell"]) for a, x in X.items()}  # noqa: E702
    f = lambda a, k: X[a][k][:, o[a]].astype(float)  # noqa: E731
    lat = np.degrees(X["A"]["lat"][o["A"]]); lai = f("A", "lai")[0]; n = f("A", "le").shape[1]  # noqa: E702
    j = {a: np.abs(np.diff(f(a, "skin"), axis=0)) > 5 for a in X}; s = {a: f(a, "swe")[1:] > .1 for a in X}  # noqa: E702
    print(f"\n== {w}: surface jumps > 5 K, " + " | ".join(f"{a}: {j[a].sum()}, with snow {(j[a] & s[a]).sum()}, without {(j[a] & ~s[a]).sum()}" for a in X))
    for name, m in (("leaf area < 0.5", lai < .5), ("0.5 to 2", (lai >= .5) & (lai < 2)), ("> 2", lai >= 2), ("north of 45 N", lat > 45), ("south of 45 N", lat <= 45)):
        print(f"   {name} ({m.sum()} cells): " + " | ".join(f"{a} snow {(j[a] & s[a])[:, m].sum()} bare {(j[a] & ~s[a])[:, m].sum()}" for a in X))
    for a in X:
        le = f(a, "le"); t = turns(np.diff(le, axis=0), 20.); c = t.sum(0); ev = f(a, "evap").mean(0) * 86400; free = (f(a, "swe") < .1).all(0)  # noqa: E702
        print(f"   {a}: evaporation turns round by more than 20 W/m2 twice in a row: {t.sum()} times in {(c > 0).sum()} of {n} cells; {(c >= 10).sum()} cells at least ten times in ten days (leaf area < 0.5: {((c >= 10) & (lai < .5)).sum()}, no snow: {((c >= 10) & free).sum()}); share of their half hours {t[:, c >= 10].mean() if (c >= 10).any() else 0:.3f}; their evaporation {ev[c >= 10].mean() if (c >= 10).any() else 0:.2f} mm/d")
        d = f(a, "top") - f(a, "top0"); T = turns(d, 1.); print(f"      turns of the top layer > 1 K: {T.sum()}, of them in cells whose evaporation goes on and off {T[:, c >= 10].sum()}")  # noqa: E702
