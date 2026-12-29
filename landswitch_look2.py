"""look2.py: half-hourly course of the top layer in the snow-free cells whose July turns > 1 K rise most from arm A to arm Bc."""
import glob, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = ["x"]; exec(open(D + "/look.py").read().split("for w in (")[0])  # noqa: E702
A, B = load("A", "jul"), load("Bc", "jul"); oA, o = np.argsort(A["cell"]), np.argsort(B["cell"])  # noqa: E702
dA, dB = (A["top"].astype(float) - A["top0"])[:, oA], (B["top"].astype(float) - B["top0"])[:, o]
tA, tB = turns(dA, 1), turns(dB, 1); free = (A["swe"][:, oA] < .1).all(0) & (B["swe"][:, o] < .1).all(0); c = np.where(free, tB.sum(0) - tA.sum(0), -99)  # noqa: E702
print("cells without snow", free.sum(), "turns > 1 K", tA[:, free].sum(), tB[:, free].sum(), "| cells with more", (c > 0).sum(), "with fewer", ((c < 0) & free).sum(), "| wet hours: evap > 2 mm/d", )
h = np.arange(480) % 48; loc = lambda i: ((np.arange(480) + .5) / 2 + np.degrees(A["lon"][oA][i]) / 15) % 24  # noqa: E731,E702
H = np.zeros((2, 24)); [np.add.at(H[k], loc(i).astype(int)[t[:, i]], 1) for i in np.flatnonzero(free) for k, t in enumerate((tA, tB))]; print("turns by local hour, A ", H[0].astype(int).tolist()); print("turns by local hour, Bc", H[1].astype(int).tolist())  # noqa: E702
for i in np.argsort(-c)[:3]:
    k = int(np.argmax([(tB[d * 48:d * 48 + 48, i].sum() - tA[d * 48:d * 48 + 48, i].sum()) for d in range(10)])); s = slice(k * 48, k * 48 + 48); print(f"\ncell {A['cell'][oA][i]} lat {np.degrees(A['lat'][oA][i]):.1f} LAI {A['lai'][:, oA][0, i]:.1f} day {k}: turns {tA[s, i].sum()} -> {tB[s, i].sum()}")  # noqa: E702
    print("hour topA topB | skinA skinB | dA dB | H_A H_B LE_A LE_B Rn_A Rn_B | fallback A B"); v = lambda X, q, n: X[n][s][:, q][:, i]  # noqa: E731,E702
    for t in range(48):
        if tA[s, i][max(t - 2, 0):t + 3].any() or tB[s, i][max(t - 2, 0):t + 3].any():
            print(f"{loc(i)[t + k * 48]:5.1f} {v(A, oA, 'top')[t]:.2f} {v(B, o, 'top')[t]:.2f} | {v(A, oA, 'skin')[t]:.2f} {v(B, o, 'skin')[t]:.2f} | {dA[s, i][t]:+.2f} {dB[s, i][t]:+.2f} | {v(A, oA, 'h')[t]:.0f} {v(B, o, 'h')[t]:.0f} {v(A, oA, 'le')[t]:.0f} {v(B, o, 'le')[t]:.0f} {v(A, oA, 'rn')[t]:.0f} {v(B, o, 'rn')[t]:.0f} | {v(A, oA, 'fallback')[t]:.0f} {v(B, o, 'fallback')[t]:.0f}")
