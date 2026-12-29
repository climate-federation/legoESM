"""look5.py: are the additional July turns of the top layer in the cells whose evaporation goes on and off in production already?"""
import glob, os  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); exec(open(D + "/look.py").read().split("for w in (")[0])  # noqa: E702
A, B = load("A", "jul"), load("Bc", "jul"); a, b = np.argsort(A["cell"]), np.argsort(B["cell"]); assert (A["cell"][a] == B["cell"][b]).all()  # noqa: E702
rev = turns(np.diff(A["le"][:, a].astype(float), axis=0), 20.).sum(0); dA, dB = (A["top"].astype(float) - A["top0"])[:, a], (B["top"].astype(float) - B["top0"])[:, b]; snow = (A["swe"][:, a] > .1).any(0)  # noqa: E702
for n in (1, 3, 10):
    q = rev >= n
    print(f"cells whose evaporation reverses by more than 20 W/m2 at least {n} times in ten days in production: {q.sum()}, with snow {(q & snow).sum()} | " + " | ".join(f"turns > {x} K there {turns(dA, x)[:, q].sum()} -> {turns(dB, x)[:, q].sum()}, elsewhere {turns(dA, x)[:, ~q].sum()} -> {turns(dB, x)[:, ~q].sum()}" for x in (.3, 1, 2)))
