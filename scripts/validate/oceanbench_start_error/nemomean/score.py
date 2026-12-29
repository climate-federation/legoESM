"""Tripole check: rules of prereg.txt and the figure. python score.py <folder> [explicit old new]"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
D = Path(sys.argv[1]); ARMS = sys.argv[2:] or ["explicit", "old", "new"]; REF = ARMS[0]; COL = dict(explicit="#000000", old="#D55E00", new="#0072B2"); NAME = dict(explicit="term applied as a whole (reference)", old="before the fix", new="after the fix")
f = {a: {int(p.stem.split("_")[1]): np.load(p) for p in sorted(D.glob(a + "_*.npz"))} for a in ARMS}; steps = sorted(set.intersection(*(set(v) for v in f.values()))); q = f["new"][steps[-1]]; day = [q0["seconds"] / 86400 for q0 in (f["new"][s] for s in steps)]
lat = np.rad2deg(q["lat"]); wet = (q["mask"] > 0) & (q["Hu"][:, :-1] > 50) & (q["Hv"][:-1] > 50); wt = q["area"] * wet
band = {"all": (0, 91), "within 10 degrees of the equator": (0, 10), "poleward of 10 degrees": (10, 91)}


def rms(a, b, s, keys, lo=0, hi=91):                             # area-weighted rms of the difference between two arms (b None: of the field itself); currents in cm/s, sea level in cm with its mean removed
    w = wt * (abs(lat) >= lo) * (abs(lat) < hi); t = 0
    for k in keys:
        x = f[a][s][k] - (f[b][s][k] if b else 0); x = x[:, :-1] if x.shape[1] > lat.shape[1] else x[:-1] if x.shape[0] > lat.shape[0] else x; x = np.where(w > 0, x, 0)
        if k == "eta": x = x - (w * x).sum() / w.sum()
        t = t + (w * x**2).sum() / w.sum()
    return 100 * float(np.sqrt(t))


res = {}
for s, d in zip(steps, day):
    r = {n: dict(current=rms("new", None, s, "UV", *b), new_minus_old=rms("new", "old", s, "UV", *b), **{a + " to " + REF: rms(a, REF, s, "UV", *b) for a in ARMS if a != REF}) for n, b in band.items()}; r["sea level"] = dict(field=rms("new", None, s, ["eta"]), new_minus_old=rms("new", "old", s, ["eta"])); res[f"day {d:.2f}"] = r
row = np.abs(lat + 60).min(1).argmin(); col = np.abs((np.rad2deg(q["lon"][row]) + 67 + 180) % 360 - 180).argmin(); south = (lat[:, col] > -69) & (lat[:, col] < -54)          # Drake Passage at 67 W
drake = lambda x: float((x["U"][:, col] * x["Hu"][:, col] * x["dyu"][:, col])[south].sum() / 1e6)
for s, d in zip(steps, day): res[f"day {d:.2f}"]["kinetic energy, cm2/s2"] = {a: 1e4 * float(f[a][s]["ke"]) for a in ARMS}; res[f"day {d:.2f}"]["Drake Passage, Sv"] = {a: drake(f[a][s]) for a in ARMS}
print("Drake section: column", int(col), "longitude", round(float(np.rad2deg(q["lon"][row, col])), 1), "wet faces", int((q["Hu"][:, col] > 0)[south].sum()), "of", int(south.sum()))
print(json.dumps(res, indent=1)); (D / "score.json").write_text(json.dumps(res, indent=1))
log = {a: [json.loads(l) for l in open(D / f"{a}.jsonl")] for a in ARMS}; top = {a: max(max(r["umax"], r["vmax"]) for r in v) for a, v in log.items()}; print("largest current over the run, m/s", top, "| steps", {a: v[-1]["step"] for a, v in log.items()})
if REF == "explicit":
    one, last = (res[k]["all"] for k in (next((k for k in res if float(k.split()[1]) >= .99), list(res)[-1]), list(res)[-1]))
    print("RULE 1 stable:", bool(all(np.isfinite(v) for v in top.values()) and top["new"] <= 1.1 * top["old"])); print("RULE 2 right: day 1 ratio old/new", round(one["old to explicit"] / one["new to explicit"], 1), "| last day", round(last["old to explicit"] / last["new to explicit"], 1), "->", bool(one["old to explicit"] >= 5 * one["new to explicit"] and last["new to explicit"] < last["old to explicit"]))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); fig = plt.figure(figsize=(12, 7.6)); g = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=.32, wspace=.22, left=.07, right=.97, top=.9, bottom=.08)
ax = fig.add_subplot(g[0, :]); lo, la = np.arange(-179.5, 180), np.arange(-79.5, 90); G = np.stack(np.meshgrid(la, lo, indexing="ij"), -1); xyz = lambda a, o: np.stack([np.cos(np.deg2rad(a)) * np.cos(np.deg2rad(o)), np.cos(np.deg2rad(a)) * np.sin(np.deg2rad(o)), np.sin(np.deg2rad(a))], -1)
near = cKDTree(xyz(lat, np.rad2deg(q["lon"])).reshape(-1, 3)).query(xyz(G[..., 0], G[..., 1]).reshape(-1, 3))[1]; s = steps[-1]
diff = 100 * np.hypot(f["new"][s]["U"][:, :-1] - f["old"][s]["U"][:, :-1], f["new"][s]["V"][:-1] - f["old"][s]["V"][:-1]); m = np.where(q["mask"] > 0, diff, np.nan).reshape(-1)[near].reshape(G.shape[:2]); hi = max(np.nanpercentile(m, 99), 1e-6)
im = ax.pcolormesh(lo, la, m, cmap="Blues", vmin=0, vmax=hi, rasterized=True); ax.set_facecolor("#d9d9d9"); ax.set_aspect("auto"); ax.set(xlabel="longitude", ylabel="latitude", title=f"Change of the depth-mean current by the fix after {f"{day[-1]:.0f} days" if day[-1] >= 1.5 else f"{24 * day[-1]:.0f} hours"} (cm/s)"); fig.colorbar(im, ax=ax, pad=.01, extend="max")
ax = fig.add_subplot(g[1, 0])
if REF == "explicit":
    for a in ("old", "new"): y = [res[k]["all"][f"{a} to explicit"] for k in res]; ax.semilogy(day, y, "o-", ms=5, lw=2, color=COL[a]); ax.annotate(NAME[a], (day[-1], y[-1]), xytext=(-4, 9), textcoords="offset points", ha="right", color="#333333")
    ax.set(title="Error of the depth-mean current against the reference", ylabel="rms difference (cm/s)", xlabel="day"); lo_, hi_ = ax.get_ylim(); ax.set_ylim(lo_ / 1.3, hi_ * 2.2)
else: y = [res[k]["all"]["new_minus_old"] for k in res]; z = [res[k]["all"]["current"] for k in res]; ax.plot(day, z, lw=2, color="#999999"); ax.plot(day, y, lw=2, color=COL["new"]); ax.annotate("current itself", (day[-1], z[-1]), xytext=(-4, 6), textcoords="offset points", ha="right"); ax.annotate("change by the fix", (day[-1], y[-1]), xytext=(-4, 6), textcoords="offset points", ha="right"); ax.set(title="Depth-mean current, rms over the ocean", ylabel="cm/s", xlabel="day", ylim=(0, None))
ax = fig.add_subplot(g[1, 1])
for a in ARMS: v = log[a]; ax.plot([r["hours"] / 24 for r in v], [max(r["umax"], r["vmax"]) for r in v], lw=2, color=COL[a], ls=(0, (3, 3)) if a == "explicit" else "-", zorder=3 if a == "explicit" else 2, label=NAME[a])
ax.set(title="Largest current anywhere", ylabel="m/s", xlabel="day", ylim=(0, None)); ax.legend(frameon=False, fontsize=9)
fig.suptitle(f"Tripole ocean, 1 degree, 75 levels: production settings, start at rest with ORAS5 water of 1 January 2010, constant ERA5 wind ({len(ARMS)} runs)", fontsize=11); fig.savefig(D / "tripole.png", dpi=130); print("SCORE_DONE")
