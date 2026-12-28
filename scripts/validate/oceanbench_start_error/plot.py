"""Model against "nothing changes" on the 32 held-out dates, per variable and lead day: controls C1-C3 and reading rule of README.txt."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = "/work/bb1596/b381103/diffESM/oceanbench_retrain"; P = f"{H}/persist27"
V = {"T": ("temperature", "K", 1), "S": ("salinity", "psu", 1), "u": ("eastward current", "cm/s", 100), "v": ("northward current", "cm/s", 100), "eta": ("sea level", "cm", 100)}
J = lambda p: json.load(open(p))
A = {"persist": J(f"{P}/persist/mae.json")}
if os.path.exists(f"{P}/model_oldparams/mae.json"): A["model"] = J(f"{P}/model_oldparams/mae.json")
OLD, D26 = J(f"{H}/f6776a6621/oldparams/final/energy_eval.json"), J(f"{H}/67f67cea76/final/energy_eval.json")
ref = OLD["protocol"]; std = ref["normalizers"]
loss, mae = {}, {}
for m, d in A.items():
    R, pr = d["rows"], d["protocol"]; assert len(R) == 32, (m, len(R))
    loss[m] = np.array([r["loss"] for r in R]); mae[m] = {v: np.array([[q[v] for q in r["mae"]] for r in R]) for v in V}
    c1 = np.abs(sum(mae[m][v] / pr["normalizers"][v] for v in V) / 5 - loss[m]).max()
    same = pr["dates"] == ref["dates"], pr["scales"] == ref["scales"], pr["geometry"]["wet3"] == ref["geometry"]["wet3"], max(abs(pr["normalizers"][v] / std[v] - 1) for v in V)
    print(f"C1 {m}: largest difference to the scorer's daily error {c1:.1e}", "PASS" if c1 < 1e-9 else "FAIL", "| C3 dates, scales, wet cells:", same[:3], f"spread differs by {same[3]:.1e}", "PASS" if all(same[:3]) and same[3] < 1e-9 else "FAIL")
stored = {"new model": np.array([r["deterministic_daily"] for r in OLD["per_date"]]), "26 Dec model": np.array([r["deterministic_daily"] for r in D26["per_date"]])}
assert D26["protocol"]["dates"] == ref["dates"]
if "model" in A:
    c2 = np.abs(loss["model"] - stored["new model"]).max(); print(f"C2 model run against the stored score: largest difference {c2:.1e}", "PASS" if c2 < 1e-6 else "FAIL")
    w = [np.array([[list(q.values()) for q in r["weight_sums"]] for r in A[m]["rows"]]) for m in ("persist", "model")]; print("C3 weight sums differ by", np.abs(w[0] / w[1] - 1).max())


def verdict(a, b):   # a = model, b = nothing changes, 32 dates
    n = int((a < b).sum()); return f"{'BEATS' if a.mean() < b.mean() and n >= 24 else 'LOSES' if a.mean() > b.mean() and n <= 8 else 'UNDECIDED'} ({n}/32)"


print("6-DAY ERROR, all variables: nothing changes %.5f" % loss["persist"].mean(), *(f"| {k} {q.mean():.5f} = {q.mean() / loss['persist'].mean():.2f} x, {verdict(q.mean(1), loss['persist'].mean(1))}" for k, q in stored.items()))
for i in range(6): print(f"day {i + 1}: nothing changes {loss['persist'][:, i].mean():.4f}", *(f"| {k} {q[:, i].mean():.4f} {verdict(q[:, i], loss['persist'][:, i])}" for k, q in stored.items()))
if "model" in A:
    for v, (n, un, f) in V.items():
        p, q = mae["persist"][v] * f, mae["model"][v] * f
        print(f"{n} [{un}]:", " ".join(f"d{i + 1} {q[:, i].mean():.4g}/{p[:, i].mean():.4g} {verdict(q[:, i], p[:, i])}" for i in range(6)), f"| share of the model's excess error over six days {100 * ((q - p).mean() / f / std[v] / 5) / (loss['model'] - loss['persist']).mean():.0f} %")
first = lambda v: np.atleast_1d(v)[0]
if os.path.exists(f"{P}/model_oldparams_s8/mae.json"): A["model"] = J(f"{P}/model_oldparams_s8/mae.json")   # 4 dates, with the energy score
T = {k: np.mean([first(r["terms"][k]) for r in A["persist"]["rows"]]) for k in ("mean", "var", "spec")}; O = {k: np.mean([r["energy_terms"][k] for r in OLD["per_date"]]) for k in T}
print("ENERGY SCORE TERMS, 10 days (nothing changes / new model):", {k: (round(T[k], 4), round(O[k], 4)) for k in T})
for m in [m for m in A if "terms" in A[m]["rows"][0]]:   # one variable alone: distance d_k; the whole is roughly sqrt(sum d_k^2), so d_k^2 / sum d_k^2 is its share
    R = [(r["date"], r["terms"]) for r in A[m]["rows"] if "terms" in r]
    if m == "model": s0 = {r["date"]: r["energy_terms"] for r in OLD["per_date"]}; c5 = max(abs(first(t[k]) / s0[d][k] - 1) for d, t in R for k in T); print(f"C5 model's energy score terms against the stored ones: {c5:.1e}", "PASS" if c5 < 1e-6 else "FAIL")
    for k in ("mean", "var"):
        d2 = np.mean([t[k][1:] for _, t in R], 0) ** 2; print(f"share of the energy score's {k} term, {m}, {len(R)} dates:", {v: f"{100 * x:.2f} %" for v, x in zip(V, d2 / d2.sum())})
C = {"nothing changes": "#000000", "new model": "#009E73", "26 Dec model": "#0072B2"}; x = np.arange(1, 7)
fig, ax = plt.subplots(2, 3, figsize=(14, 7.6), layout="constrained"); ax = ax.ravel()
for k, q in {"nothing changes": loss["persist"], **stored}.items(): ax[0].plot(x, q.mean(0), color=C[k], marker="o", lw=2, ls="--" if k == "nothing changes" else "-", label=k)
ax[0].set_title("all five variables, each divided by its spread"); ax[0].set_ylabel("error (share of spread)"); ax[0].legend(frameon=False)
for a, (v, (n, un, f)) in zip(ax[1:], V.items()):
    for k, m in (("nothing changes", "persist"), ("new model", "model")):
        if m in mae: a.plot(x, mae[m][v].mean(0) * f, color=C[k], marker="o", lw=2, ls="--" if m == "persist" else "-", label=k)
    a.set_title(n); a.set_ylabel(f"mean absolute error ({un})")
for a in ax: a.set_ylim(0); a.set_xlabel("forecast day"); a.grid(alpha=.3); a.set_xticks(x)
fig.suptitle("OceanBench: does the model beat a forecast in which nothing changes? 32 held-out dates 2018-2022, all 75 levels by volume, against ORAS5"); fig.savefig(f"{P}/persist.png", dpi=110); print("PERSIST_DONE")
