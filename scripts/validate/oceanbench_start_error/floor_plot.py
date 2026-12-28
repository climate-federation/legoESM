"""Reads floor_etopo/ and floor_oras5/: controls, rules R1 and R2 of README.txt, figure."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; J = lambda p: json.load(open(f"{P}/{p}"))
E, D = J("floor_etopo/floor.json"), J("decay/decay.json"); std = E["spread"]; O_ = J("floor_oras5/floor.json")
key = lambda R: {(r["run"], r["date"], r["step"]): r for r in R["rows"]}; e, o = key(E), key(O_); dec = {(r["arm"], r["date"], r["step"]): r for r in D["rows"]}
cur = lambda m: .5 * (m["u"] / std["u"] + m["v"] / std["v"]); dates = sorted({k[1] for k in e if k[1] != "none"}); S, F, W = "as scored", "no lateral friction at all", "water at rest"
c1 = max(abs(e[a, d, 48]["mae"][c] / dec[a, d, 48]["mae"][c] - 1) for a in (S, F) for d in dates for c in ("u", "v", "T", "eta")); c2 = e["one kind of water at rest", "none", 48]["size_units"]
print(f"CONTROL same floor against decay.json {100 * c1:.4f} %", "PASS" if c1 < 1e-3 else "FAIL", f"| one kind of water at rest {c2:.1e}", "PASS" if c2 < 1e-6 else "FAIL")
gap = {(fl, a, d, n): cur(r[a, d, 48 * n]["mae"]) - cur(r[a, d, 48 * n]["still"]) for fl, r in (("etopo", e), ("oras5", o)) for a in (S, F) for d in dates for n in (1, 2, 3) if (a, d, 48 * n) in r}
for a in (S, F):                                       # days 2 and 3 on the model's floor come from decay.json, "nothing changes" from the scorer
    st = {r["date"]: r["mae"] for r in J("persist/mae.json")["rows"]}
    for d in dates:
        for n in (2, 3): gap["etopo", a, d, n] = cur(dec[a, d, 48 * n]["mae"]) - cur(st[d][n - 1])
g0 = np.mean([gap["etopo", S, d, 1] for d in dates]); t = e[W, "none", 48]["size_units"]
print("water at rest after 1, 4, 12, 24 h, share of the day-1 gap:", {n: {k[0]: f"{100 * r['size_units'] / g0:.1f} %" for k, r in e.items() if k[1] == "none" and k[2] == n} for n in (2, 8, 24, 48)}); print("   rows after a day:", {k[0]: dict(speed_cm_s={c: round(100 * r["size"][c], 3) for c in "uv"}, energy=np.round(r["energy"][:2], 4).tolist(), top=round(r["top"], 2)) for k, r in e.items() if k[1] == "none" and k[2] == 48})
if c1 < 1e-3:
    print("RULE R1 the false pressure force is large enough to matter:", "YES" if t >= .09 else "SMALL" if t < .03 else "IN BETWEEN", f"({t:.4f} against a gap of {g0:.4f}; on ORAS5's floor {o[W, 'none', 48]['size_units']:.4f})")
    c = [1 - gap["oras5", S, d, 1] / gap["etopo", S, d, 1] for d in dates]; print("RULE R2 replacing the sea floor helps:", "YES" if min(c) >= .25 else "NO" if max(c) < .10 else "A LITTLE", [f"{100 * x:.0f} %" for x in c])
    for a in (S, F): print("  gap closed by ORAS5's floor,", a, "days 1-3:", {d: [f"{100 * (1 - gap['oras5', a, d, n] / gap['etopo', a, d, n]):.0f} %" for n in (1, 2, 3)] for d in dates})
    print("  model's own error day 1, u v cm/s, eta cm, T K: ETOPO floor", {d: [round(100 * e[S, d, 48]["mae"][c], 3) for c in ("u", "v", "eta")] + [round(e[S, d, 48]["mae"]["T"], 4)] for d in dates}, "ORAS5 floor", {d: [round(100 * o[S, d, 48]["mae"][c], 3) for c in ("u", "v", "eta")] + [round(o[S, d, 48]["mae"]["T"], 4)] for d in dates})
    print("  nothing changes, day 1: ETOPO weights", {d: round(cur(e[S, d, 48]["still"]), 4) for d in dates}, "ORAS5 weights", {d: round(cur(o[S, d, 48]["still"]), 4) for d in dates})
    print("  depth-mean energy kept after a day:", {(fl, a): [round(r[a, d, 48]["energy"][1], 2) for d in dates] for fl, r in (("etopo", e), ("oras5", o)) for a in (S, F)}, "| start imbalance m/day after 0.5 h:", {fl: [round(r[S, d, 1]["imbalance"][0], 1) for d in dates] for fl, r in (("etopo", e), ("oras5", o))})
    w_ = np.load(f"{P}/model_oldparams_s8/fields_{dates[0]}.npz"); both = {}
    for a in (S, F):
        z1, z2 = (np.load(f"{P}/floor_{q}/{a.replace(' ', '_')}_{dates[0]}.npz") for q in ("etopo", "oras5")); er = {k: {} for k in ("etopo", "oras5", "still")}
        for c in "uv":
            wk = w_[f"w_{c}"].astype(float) * (z1[f"{c}1"] != 0) * (z2[f"{c}1"] != 0); t_ = w_[f"oras1_{c}"]
            for k, x in (("etopo", z1[f"{c}48"]), ("oras5", z2[f"{c}48"]), ("still", w_[f"start_{c}"])): er[k][c] = float((wk * np.abs(x - t_)).sum() / wk.sum())
            both[c] = wk.sum() / w_[f"w_{c}"].astype(float).sum()
        print(f"  common volume ({100 * both['u']:.1f} / {100 * both['v']:.1f} % of the present one), {dates[0]}, {a}: day-1 gap {cur(er['etopo']) - cur(er['still']):.4f} on the present floor, {cur(er['oras5']) - cur(er['still']):.4f} on ORAS5's: {100 * (1 - (cur(er['oras5']) - cur(er['still'])) / (cur(er['etopo']) - cur(er['still']))):.0f} % closed")
d = dates[0]; steps = (1, 2, 4, 8, 16, 24, 32, 48); print("way from the start, share of its day-1 value after 0.5 1 2 4 8 12 16 24 h:", {a: [f"{100 * e[a, d, n]['moved_units'] / e[a, d, 48]['moved_units']:.0f}" for n in steps] for a in (S, F)}, "| density and sea level only, size against ORAS5's currents:", [round(e["density and sea level only", d, n]["energy"][0], 2) for n in steps])
fig, ax = plt.subplots(1, 3, figsize=(18, 5), layout="constrained"); C = {S: "#009E73", F: "#D55E00", W: "#0072B2"}
for a in (S, F): ax[0].plot(np.r_[0, steps] / 2, [0] + [e[a, d, n]["moved_units"] for n in steps], color=C[a], lw=2, marker="o", ms=4, label="from ORAS5, " + a)
n_ = (2, 8, 24, 48); ax[0].plot(np.r_[0, n_] / 2, [0] + [e[W, "none", n]["size_units"] for n in n_], color=C[W], lw=2, marker="s", ms=5, label="water at rest: should not move"); ax[0].set_xlabel("hours after the start"); ax[0].set_ylabel("change of the currents (units of their spread)"); ax[0].set_title(f"How fast the currents leave the start, {d}"); ax[0].legend(frameon=False, fontsize=9); ax[0].grid(alpha=.3); ax[0].set_ylim(0)
for i, (a, fl, c, h) in enumerate(((S, "etopo", "#009E73", None), (S, "oras5", "#009E73", "//"), (F, "etopo", "#D55E00", None), (F, "oras5", "#D55E00", "//"))):
    y = [np.mean([gap[fl, a, q, n] for q in dates]) for n in (1, 2, 3)]; ax[1].bar(np.arange(3) + .2 * (i - 1.5), y, .18, color=c if h is None else "white", edgecolor=c, hatch=h, label=f"{a}, {'present' if fl == 'etopo' else 'ORAS5' + chr(39) + 's own'} sea floor")
    for q in dates: ax[1].plot(np.arange(3) + .2 * (i - 1.5), [gap[fl, a, q, n] for n in (1, 2, 3)], "k.", ms=5)
ax[1].set_xticks(range(3), ["day 1", "day 2", "day 3"]); ax[1].set_ylabel('extra current error over "nothing changes"'); ax[1].set_title("With ORAS5's own sea floor (dots: single dates)"); ax[1].legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.09), ncols=2); ax[1].grid(alpha=.3, axis="y")
z = np.load(f"{P}/floor_etopo/water_at_rest_none.npz"); w = np.load(f"{P}/model_oldparams_s8/fields_2018-01-05.npz"); f = []
for c, ax_ in (("u", 1), ("v", 0)):
    wk = w[f"w_{c}"].astype(float); q = np.divide((wk * z[f"{c}48"]).sum(-1), wk.sum(-1), out=np.zeros(wk.shape[:2]), where=wk.sum(-1) > 0); f.append(.5 * (np.take(q, range(q.shape[ax_] - 1), ax_) + np.take(q, range(1, q.shape[ax_]), ax_)))
sp = 100 * np.hypot(*f); sp = np.roll(np.where(w["w_eta"] > 0, sp, np.nan), 180, 1); m = ax[2].pcolormesh(np.arange(-180, 181) - .5, np.linspace(-90, 90, 181), sp, cmap="cividis", vmin=0, vmax=2); fig.colorbar(m, ax=ax[2], extend="max", label="cm/s"); ax[2].set_facecolor("0.85"); ax[2].set_title("Water at rest: false depth-mean current after a day"); ax[2].set_xlabel("longitude"); ax[2].set_ylabel("latitude")
fig.savefig(f"{P}/floor.png", dpi=110); print("FLOOR_PLOT_DONE")
