"""Rule of ../handscore_prereg.txt: hand-set against trained parameters, 32 held-out dates, paired by date."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274"; K = ("mean", "var", "spec")
S = {"start of training": (f"{R}/before", "#000000"), "trained": (f"{R}/final", "#0072B2"), "hand-set": (f"{R}/handset/final", "#D55E00")}
J = {k: json.load(open(f"{p}/energy_eval.json")) for k, (p, _) in S.items()}
a, b = J["trained"], J["hand-set"]; pa, pb = a["protocol"], b["protocol"]
print("protocol keys that differ:", [k for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)])
for k in J: assert J[k]["status"] == "COMPLETE" and len(J[k]["per_date"]) == 32
dates = [r["date"] for r in a["per_date"]]; assert dates == [r["date"] for r in b["per_date"]] == [r["date"] for r in J["start of training"]["per_date"]]
g = lambda k, f: np.array([f(r) for r in J[k]["per_date"]])
own = {k: g(k, lambda r: r["energy_loss"]) for k in J}; det = {k: g(k, lambda r: r["deterministic_loss"]) for k in J}
day = {k: g(k, lambda r: r["deterministic_daily"]) for k in J}; term = {k: g(k, lambda r: [r["energy_terms"][t] for t in K]) for k in J}
rng = np.random.default_rng(0); I = rng.integers(0, 32, (10000, 32))
def ci(x, y):
    q = lambda i: 100 * (x[i].mean(-1) / y[i].mean(-1) - 1); d = x - y; m = d[I].mean(1)
    return f"{d.mean():+.5f} [{np.quantile(m,.025):+.5f}, {np.quantile(m,.975):+.5f}] = {100*(x.mean()/y.mean()-1):+.2f} % [{np.quantile(q(I),.025):+.2f}, {np.quantile(q(I),.975):+.2f}], lower {(d<0).sum()}/32", np.quantile(m, .975)
for k in J: print(k, f"own {own[k].mean():.5f} 6-day {det[k].mean():.5f} daily", day[k].mean(0).round(4), "terms", term[k].mean(0).round(5), "no blow-up", J[k]["no_blowup"])
for y in ("trained", "start of training"):
    print("hand-set minus", y, "| own", ci(own["hand-set"], own[y])[0], "| 6-day", ci(det["hand-set"], det[y])[0])
    for i, t in enumerate(K): print("   ", t, ci(term["hand-set"][:, i], term[y][:, i])[0])
s, hi = ci(own["hand-set"], own["trained"]); q = {"score interval below zero": bool(hi < 0), "6-day error not higher": bool(det["hand-set"].mean() <= det["trained"].mean()), "no blow-up": bool(b["no_blowup"])}
print("RULE:", "PASS" if all(q.values()) else "FAIL", q)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained"); x = np.arange(32)
for k, (_, c) in S.items():
    ax[0].plot(x, own[k], color=c, marker="o", ms=5, lw=1.5, label=f"{k} (mean {own[k].mean():.4f})")
    ax[1].plot(range(1, 7), day[k].mean(0), color=c, marker="o", ms=6, lw=2, label=f"{k} (6-day mean {det[k].mean():.4f})")
ax[0].set_xticks(x[::3], dates[::3], rotation=45, ha="right", fontsize=8); ax[0].set_xlabel("start date"); ax[0].set_ylabel("energy score (10-day windows, 4 members)"); ax[0].set_title("Official score on each date (peak: jump in the reanalysis)")
ax[1].set_xlabel("forecast day"); ax[1].set_ylabel("normalised error of a single run"); ax[1].set_title("Error growth, mean of 32 dates")
for i in ax: i.legend(frameon=False); i.grid(alpha=.3)
fig.suptitle("OceanBench, 32 held-out dates 2018-2022 against the ORAS5 reanalysis: lower is better"); fig.savefig("handscore.png", dpi=110); print("DONE")
