"""quarter.py: a quarter of the global test (parts 0 to 3 of 16, 252 cells): why the turns of the top layer grow in July (arm Bw: the water that moves in the soil brings no heat of its own), and the planted fault (Pc)."""
import glob, os  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); exec(open(D + "/look.py").read().split("for w in (")[0].split("def load")[0]); turns = lambda d, x: np.concatenate([np.zeros((1, d.shape[1]), bool), (d[1:] * d[:-1] < 0) & (np.minimum(abs(d[1:]), abs(d[:-1])) > x)])  # noqa: E702,E731
def part(a, w):  # noqa: E302
    f = "quarter" if a in ("Ao", "Bw", "Pc") else "cells"; z = [np.load(f"{D}/out/{f}/{a}.{w}.p{i:02d}.npz") for i in range(4)]; return {k: np.concatenate([x[k] for x in z], 1 if z[0][k].ndim == 2 and k not in ("T0", "T_end") else 0) for k in z[0].files if k not in ("water_rest", "z")}  # noqa: E702
for w in ("jan", "jul"):  # noqa: E305
    X = {a: part(a, w) for a in ("A", "Ao", "B", "Bc", "Bw", "Pc") if os.path.exists(f"{D}/out/{'quarter' if a in ('Ao', 'Bw', 'Pc') else 'cells'}/{a}.{w}.p03.npz")}; free = np.logical_and.reduce([(x["swe"] < .1).all(0) for x in X.values()])  # noqa: E702
    assert all((x["cell"] == X["A"]["cell"]).all() for x in X.values()); print(f"\n{w}: {free.size} cells, {free.sum()} without snow")  # noqa: E702
    for a, x in X.items():
        d = x["top"].astype(float) - x["top0"]; s = np.diff(x["skin"].astype(float), axis=0)  # noqa: E702
        print(f"  {a:3s} steps of the top layer > 10 K {(abs(d) > 10).sum()}, surface steps > 5 K {(abs(s) > 5).sum()}, rejected {int(x['rejected'].sum())}, held {int(x['held'].sum())}, not converged {int(x['fallback'].sum())} | turns, all cells: " + ", ".join(f"> {q} K {turns(d, q).sum()}" for q in (.3, .5, 1, 2)) + " | without snow: " + ", ".join(f"> {q} K {turns(d, q)[:, free].sum()}" for q in (.3, .5, 1, 2)))
