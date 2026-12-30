"""Hand-set parameters against trained and untrained on the 32 held-out dates. Rule: hand_prereg.txt."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = json.load(open("/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274/final/energy_eval.json"))["protocol"]["dates"]
src = open("surf.py").read(); head = src.split("rng = np.random")[0]
for a, b in (('A3 = ("untrained", "start", "trained")', 'A3 = ("untrained", "hand", "trained")'), ('np.savez("surf.npz"', 'np.savez("hand.npz"')): assert head.count(a) == 1; head = head.replace(a, b)
cut = 'cut = \'DATES, DAY'; assert head.count(cut) == 1   # the loader in snap.py names its three arms: put "hand" in place of "start"
head = head.replace(cut, '\nfor x, y in ((\'start=("#E69F00"\', \'hand=("#E69F00"\'), (\'["untrained", "start", "trained"]\', \'["untrained", "hand", "trained"]\')): assert src.count(x) == 1; src = src.replace(x, y)\n' + cut)
exec(head)
old = np.load("surf.npz"); assert list(old["dates"]) == list(DATES) and np.allclose(old["R"][2], R[2]) and np.allclose(old["R"][0], R[0]); print("CONTROL trained and untrained reproduce surf.npz")
D6 = R[:, :, 5]; rng = np.random.default_rng(0); I = rng.integers(0, nd, (10000, nd)); V = {}
for q, n in enumerate(Q):
    for i, l in ((1, 2), (1, 0)):
        a, b = D6[i, :, q], D6[l, :, q]; p = 100 * (a[I].mean(1) / b[I].mean(1) - 1); V[n, l] = (100 * (a.mean() / b.mean() - 1), *np.quantile(p, (.025, .975)), int((a < b).sum()))
        print("%-5s hand against %-9s %+.2f %% [%+.2f, %+.2f], better on %d of %d" % (n, A3[l], *V[n, l], nd))
print("RULE hand set:", "HOLDS" if V["T", 2][2] < 0 and V["T", 2][3] >= 22 and all(V[n, 2][1] <= 0 for n in Q[1:]) else "FAILS")
print("day-6 means", {n: dict(zip(A3, D6[:, :, q].mean(1).round(4))) for q, n in enumerate(Q)})
fig, ax = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
for l, dy, c, t in ((0, -.15, "#0072B2", "against untrained"), (2, .15, "#009E73", "against trained")):
    for y, n in enumerate(Q):
        v = V[n, l]; ax[0].errorbar(v[0], y + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=c, ms=8, capsize=4, label=t if y == 0 else None); ax[0].annotate(f"{v[0]:+.1f} %", (v[0], y + dy), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
ax[0].axvline(0, color="black", lw=1); ax[0].set_yticks(range(5), [NAME[n] for n in Q]); ax[0].set_ylim(4.6, -.6); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set(title="Hand-set parameters: change of the day-6 error, 95 % interval", xlabel="change of the RMS error [%] (left: better)")
ax[1].plot(range(1, 11), keep[:, :, 0].mean(0), ":", color="black", lw=2, label="start-day field kept")
for i, c, s in ((0, "#0072B2", "o-"), (2, "#009E73", "^-"), (1, "#D55E00", "D-")): ax[1].plot(range(1, 11), R[i, :, :, 0].mean(0), s, color=c, lw=2, label={"untrained": "untrained", "trained": "trained, 8 epochs", "hand": "hand-set (trained, four values changed)"}[A3[i]])
ax[1].set_ylim(0); ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set(title="Surface temperature error by day", xlabel="forecast day", ylabel="RMS error [K]")
fig.suptitle("OceanBench, 32 unseen dates 2018-2022, one forecast each"); fig.savefig("hand.png", dpi=90); print("HAND_DONE")
