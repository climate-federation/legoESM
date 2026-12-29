"""look3.py: are the additional turns of the top layer in snow-free cells new events or the same ones, slightly larger?"""
import glob, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); exec(open(D + "/look.py").read().split("for w in (")[0])  # noqa: E702
for ref, arms in (("A", ("B", "Bc", "Bw", "C", "Cc", "K", "Kc", "S", "Ks")), ("old_A", ("old_O", "old_N"))):
    for w in ("jan", "jul"):
        if len(glob.glob(f"{D}/out/cells/{ref}.{w}.p*.npz")) < 16: continue  # noqa: E701
        A = load(ref, w); oA = np.argsort(A["cell"]); dA = (A["top"].astype(float) - A["top0"])[:, oA]  # noqa: E702
        for b in arms:
            if len(glob.glob(f"{D}/out/cells/{b}.{w}.p*.npz")) < 16: continue  # noqa: E701
            B = load(b, w); o = np.argsort(B["cell"]); dB = (B["top"].astype(float) - B["top0"])[:, o]; free = (A["swe"][:, oA] < .1).all(0) & (B["swe"][:, o] < .1).all(0)  # noqa: E702
            t = turns(dA, .5) & free; both = t & (dA * dB > 0); r = np.abs(dB[both]).mean() / np.abs(dA[both]).mean()  # noqa: E702
            n = {x: (int((turns(dA, x) & free).sum()), int((turns(dB, x) & free).sum()), int((turns(dA * r, x) & free).sum())) for x in (.3, .5, 1, 2)}
            print(f"{w} {b:6s} against {ref}: snow-free cells {free.sum()}; of {t.sum()} turns > 0.5 K {both.sum() / max(t.sum(), 1):.3f} keep their sign, size x {r:.3f}; turns ref -> arm (ref scaled by that): " + ", ".join(f"> {x} K {a} -> {c} ({s})" for x, (a, c, s) in n.items()))
