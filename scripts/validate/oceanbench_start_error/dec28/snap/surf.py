"""Surface temperature (and the other surface fields) on all held-out dates: untrained, start, trained. Rule: surf_prereg.txt. TEST=1 uses only the dates that are there."""
import json, os
import numpy as np
P = json.load(open("/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274/final/energy_eval.json"))["protocol"]["dates"]
A3 = ("untrained", "start", "trained"); OLD, SEAM = ("2019-07-06", "2020-12-29"), "2020-12-29"
have = [d for d in P if all(os.path.exists(f"{a}_{d}/ens_{d}_m00.npz") for a in A3)]
assert os.environ.get("TEST") or len(have) == 32, len(have)
src = open("snap.py").read().split("res = {}")[0]; cut = 'DATES, DAY, lon = ("2019-07-06", "2020-12-29"), 6,'; assert src.count(cut) == 1
exec(src.replace(cut, "DATES, DAY, lon = tuple(have), 6,").replace("np.load(f\"{a}_{d}/ens_{d}_m00.npz\")", "dict(np.load(f\"{a}_{d}/ens_{d}_m00.npz\"))"))
for a in A3: assert len({str(raw[a][d]["params"]) for d in DATES}) == 1
Q = ("T", "T100", "S", "eta", "uv"); NAME = dict(T="surface temperature", T100="97 m temperature", S="surface salinity", eta="sea level", uv="surface current")
BANDS = (("60-90 N", 60, 90), ("30-60 N", 30, 60), ("0-30 N", 0, 30), ("0-30 S", -30, 0), ("30-60 S", -60, -30), ("60-90 S", -90, -60))
nd = len(DATES); R = np.zeros((3, nd, 10, 5)); keep = np.zeros((nd, 10, 5)); band = np.zeros((3, nd, 6, 2)); share = np.zeros((nd, 6)); mp = np.zeros((3, 180, 360)); cnt = np.zeros((180, 360))
rms = lambda x: np.sqrt(np.nansum(x ** 2 * w) / np.sum(w * np.isfinite(x)))
for j, d in enumerate(DATES):
    o0, s0 = oras(d, 0), np.asarray(np.load(f"{STORE}/{d}.npy", mmap_mode="r")[75], float)
    for k in range(1, 11):
        o = oras(d, k); s = np.asarray(np.load(f"{STORE}/{np.datetime64(d) + k}.npy", mmap_mode="r")[75], float); sal = lambda x: rms(np.where(wet & np.isfinite(s), x - s, np.nan))
        r = rmse(diff(o0, o)); keep[j, k - 1] = [sal(s0) if q == "S" else r[q] for q in Q]; sq = []
        for i, a in enumerate(A3):
            e = diff(model(raw[a][d], k), o); r = rmse(e); R[i, j, k - 1] = [sal(raw[a][d]["S0"][k - 1].astype(float)) if q == "S" else r[q] for q in Q]
            if k == DAY:
                x = e["T"]; sq.append(np.nan_to_num(x) ** 2 * w); mp[i] += np.nan_to_num(x); cnt += np.isfinite(x) * (i == 0)
                for b, (_, lo, hi) in enumerate(BANDS):
                    m = ((lat >= lo) & (lat < hi))[:, None] & np.isfinite(x); band[i, j, b] = np.sqrt(np.sum(x[m] ** 2 * w[m]) / w[m].sum()), np.sum(x[m] * w[m]) / w[m].sum()
        if k == DAY: share[j] = [(sq[2] - sq[0])[(lat >= lo) & (lat < hi)].sum() for _, lo, hi in BANDS]
assert np.isfinite(R).all()
np.savez("surf.npz", R=R, keep=keep, band=band, share=share, dates=np.array(DATES))
rng = np.random.default_rng(0); D6 = R[:, :, DAY - 1]; M6 = R[:, :, :6].mean(2)


def cmp(X, i, l, sel, q):
    a, b = X[i, sel, q], X[l, sel, q]; n = len(a); I = rng.integers(0, n, (10000, n)); p = 100 * (a[I].mean(1) / b[I].mean(1) - 1); c = (a - b)[I].mean(1)
    return 100 * (a.mean() / b.mean() - 1), *np.quantile(p, (.025, .975)), (a - b).mean(), *np.quantile(c, (.025, .975)), int((a > b).sum()), n


al = np.ones(nd, bool); new = np.array([d not in OLD for d in DATES]); nos = np.array([d != SEAM for d in DATES]); f = lambda c: "%+.1f %% [%+.1f, %+.1f], difference %+.4f [%+.4f, %+.4f], worse on %d of %d" % c
for q, n in enumerate(Q):
    print(n, "day 6 mean error:", {a: round(D6[i, :, q].mean(), 4) for i, a in enumerate(A3)}, "start field kept", round(keep[:, DAY - 1, q].mean(), 4))
    for i, l in ((2, 0), (2, 1), (1, 0)):
        print("  ", A3[i], "against", A3[l], "day 6:", f(cmp(D6, i, l, al, q)), "| days 1-6:", f(cmp(M6, i, l, al, q)))
for n, s in (("30 new dates", new), ("without 2020-12-29", nos)):
    if s.any(): print("surface temperature", n, "trained against untrained:", f(cmp(D6, 2, 0, s, 0)), "| against start:", f(cmp(D6, 2, 1, s, 0)))
if new.any(): c = cmp(D6, 2, 0, new, 0); print("RULE the problem holds:", "YES" if c[4] > 0 and c[6] >= 20 and c[7] == 30 else "NO", "(30 new dates needed, have %d)" % c[7])
for b, (n, *_) in enumerate(BANDS): print(n, {a: "rms %.3f bias %+.3f" % tuple(band[i, :, b].mean(0)) for i, a in enumerate(A3)}, "share of the squared-error change %.2f" % (share[:, b].sum() / share.sum()))

lab, col = {a: ST[a][2] for a in A3}, {a: ST[a][0] for a in A3}
fig, ax = plt.subplots(2, 3, figsize=(20, 10.5), layout="constrained")
p = ax[0, 0]
for a, i in zip(A3, range(3)): p.plot(D6[i, :, 0], np.arange(nd), ST[a][1][0], color=col[a], ms=7, label=lab[a])
p.set_yticks(range(nd), DATES, fontsize=8); p.invert_yaxis(); p.legend(fontsize=9); p.set(title="Surface temperature, day 6, each start date", xlabel="RMS error against ORAS5 [K]"); p.grid(alpha=.3)
p = ax[0, 1]
for y, q in enumerate(range(5)):
    for l, dy, c, t in ((0, -.15, "#0072B2", "against untrained"), (1, .15, "#E69F00", "against the start of this training")):
        v = cmp(D6, 2, l, al, q); p.errorbar(v[0], y + dy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", color=c, ms=8, capsize=4, label=t if y == 0 else None); p.annotate(f"{v[0]:+.1f} %", (v[0], y + dy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
p.axvline(0, color="black", lw=1); p.set_yticks(range(5), [NAME[q] for q in Q]); p.set_ylim(4.6, -.6); p.legend(fontsize=9); p.set(title=f"Change of the day-6 error by training, {nd} dates, 95 % interval", xlabel="change of the RMS error [%] (left: better)"); p.grid(alpha=.3, axis="x")
p = ax[0, 2]; p.plot(range(1, 11), keep[:, :, 0].mean(0), ":", color="black", lw=2, label="start-day field kept")
for i, a in enumerate(A3): p.plot(range(1, 11), R[i, :, :, 0].mean(0), ST[a][1], color=col[a], lw=2, label=lab[a])
p.set_ylim(0); p.legend(fontsize=9); p.grid(alpha=.3); p.set(title=f"Surface temperature error by day, mean of {nd} dates", xlabel="forecast day", ylabel="RMS error [K]")
p = ax[1, 0]
for i, a in enumerate(A3): p.plot(band[i, :, :, 1].mean(0), np.arange(6) + .12 * (i - 1), ST[a][1][0], color=col[a], ms=9, label=lab[a])
p.axvline(0, color="black", lw=1); p.set_yticks(range(6), [b[0] for b in BANDS]); p.invert_yaxis(); p.legend(fontsize=9); p.grid(alpha=.3); p.set(title="Mean surface temperature bias on day 6 by latitude", xlabel="model minus ORAS5 [K]")
for p, i in ((ax[1, 1], 0), (ax[1, 2], 2)):
    p.set_facecolor("0.75"); c = p.pcolormesh(lon, lat, np.where(cnt > 0, mp[i] / np.maximum(cnt, 1), np.nan), cmap="PuOr_r", vmin=-.8, vmax=.8, shading="nearest"); p.set(title=f"{A3[i]}: mean bias of surface temperature, day 6 [K]", xlabel="longitude [°E]", ylabel="latitude [°]")
fig.colorbar(c, ax=ax[1, 1:], extend="both", shrink=.9, pad=.01)
fig.suptitle(f"OceanBench held-out dates 2018-2022: surface fields before and after training, same model, {nd} dates, one run each", fontsize=14)
fig.savefig("surf_test.png" if os.environ.get("TEST") else "surf.png", dpi=90); print("SURF_DONE")
