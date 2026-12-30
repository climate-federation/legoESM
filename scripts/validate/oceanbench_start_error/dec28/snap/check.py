"""Two checks of the snapshots: surface-temperature error by latitude band (day 6), and day-to-day jumps of ORAS5 around each New Year."""
import json, os
import numpy as np
src = open("snap.py").read().split("res = {}")[0]; exec(src)
B = (("60-90 N", 60, 90), ("30-60 N", 30, 60), ("30 S-30 N", -30, 30), ("60-30 S", -60, -30), ("90-60 S", -90, -60), ("60 S-60 N", -60, 60))
for d in DATES:
    o = oras(d, DAY); e = {a: diff(model(raw[a][d], DAY), o)["T"] for a in ARMS}
    ice = o["T"] < -1.0
    for n, lo, hi in B:
        k = ((lat >= lo) & (lat < hi))[:, None] & np.isfinite(e["trained"]); f = lambda x, k=k: (np.sqrt(np.sum(x[k] ** 2 * w[k]) / w[k].sum()), np.sum(x[k] * w[k]) / w[k].sum())
        print(d, n, {a: "rms %.3f bias %+.3f" % f(e[a]) for a in ARMS}, "share of the squared-error rise %.2f" % (np.sum((e["trained"] ** 2 - e["untrained"] ** 2)[k] * w[k]) / np.nansum((e["trained"] ** 2 - e["untrained"] ** 2) * w)))
    k = np.isfinite(e["trained"]) & ~ice; print(d, "without cells colder than -1 C in ORAS5", {a: "rms %.3f" % np.sqrt(np.sum(e[a][k] ** 2 * w[k]) / w[k].sum()) for a in ARMS})
def f(t, i):
    p = f"{STORE}/{t}.npy"; return np.asarray(np.load(p, mmap_mode="r")[i], float) if os.path.exists(p) else None
for y in range(1999, 2024):
    t = np.datetime64(f"{y}-01-01"); out = []
    for i, c in ((0, 1), (k100, 1), (300, 100)):
        x = [f(t + j, i) for j in range(-3, 3)]
        out.append(" ".join("  -  " if a is None or b is None else "%.3f" % (c * np.sqrt(np.nansum((b - a) ** 2 * w) / np.sum(w * np.isfinite(b - a)))) for a, b in zip(x, x[1:])))
    print("day-to-day rms around", t, "| surface T", out[0], "| T 97 m", out[1], "| sea level cm", out[2])
D = json.load(open(f"{'/work/bb1596/b381103/diffESM/oceanbench_retrain'}/abd92b3274/before/energy_eval.json"))["protocol"]["dates"]; print("held-out dates", D); print("CHECK_DONE")
