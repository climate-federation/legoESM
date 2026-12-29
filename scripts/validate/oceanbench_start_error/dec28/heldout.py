"""Held-out scores (32 dates, 2018-2022) of the trainings of 22, 26 and 28 Dec on the scales of 22 Dec, and the rule of prereg.txt."""
import json, os, re, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = "/work/bb1596/b381103/diffESM/oceanbench_retrain"; ROOT = os.environ["ENERGY_RUN_ROOT"]
D = {"22 Dec": ("/work/bb1596/b309178/diffESM/ocean_wb/energy_train/5749e8e3cd", "#E69F00"), "26 Dec": (f"{H}/67f67cea76", "#0072B2"), "28 Dec (this one)": (ROOT, "#009E73"), "new model, 26 Dec parameters": (f"{ROOT}/oldparams", "#CC79A7"), "27 Dec model, 26 Dec parameters": (f"{H}/f6776a6621/oldparams", "#000000")}
K = ("mean", "var", "spec"); rng = np.random.default_rng(0); A, B, C, O, P = D


def load(p):
    d = json.load(open(p)) if os.path.exists(p) else {"status": "missing"}
    return d if d["status"] == "COMPLETE" else None


def ci(d):
    b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{d.mean():+.5f} [{np.quantile(b, .025):+.5f}, {np.quantile(b, .975):+.5f}], lower on {(d < 0).sum()}/{len(d)}"


E = {(n, a): load(f"{p}/{a}/energy_eval.json") for n, (p, _) in D.items() for a in ("before", "final")}
E = {k: v for k, v in E.items() if v and k not in ((O, "before"), (P, "before"))}; ref = E[A, "before"]["protocol"]; SC = ref["scales"]; own, com, det = {}, {}, {}
for k, v in E.items():
    pr, R = v["protocol"], v["per_date"]
    assert pr["dates"] == ref["dates"] and pr["geometry"]["wet3"] == ref["geometry"]["wet3"] and len(R) == 32
    raw = np.array([[r["energy_terms"][t] / SC[t] for t in K] for r in R])
    own[k], com[k], det[k] = np.array([r["energy_loss"] for r in R]), raw.mean(1), np.array([r["deterministic_loss"] for r in R])
    print(k, f"own scale {own[k].mean():.5f} | common scale {com[k].mean():.5f} (" + " ".join(f"{t} {x:.4f}" for t, x in zip(K, raw.mean(0))) + f") | 6-day error {det[k].mean():.5f} | no blow-up {v['no_blowup']}")
for a, b in (((C, "before"), (C, "final")), ((B, "before"), (C, "before")), ((B, "final"), (C, "final")), ((P, "final"), (O, "final")), ((B, "final"), (O, "final")), ((O, "final"), (C, "final")), ((A, "final"), (C, "final"))):
    if a in E and b in E: print(" ".join(b), "minus", " ".join(a), "| own", ci(own[b] - own[a]), "| common", ci(com[b] - com[a]), "| 6-day", ci(det[b] - det[a]), f"= {100 * (det[b].mean() / det[a].mean() - 1):+.2f} %")
T = os.environ.get("TRAIN_DIR", f"{ROOT}/train"); h = f"{T}/training_history.jsonl"   # relaunch: trained in its own folder, scored here
if os.path.exists(f"{T}/TRAIN_DONE"):
    rows = [json.loads(l) for l in open(h)]; skip = sum(not s["updated"] for r in rows for s in r["stat_terms_by_step"])
    log = "".join(open(f).read() for f in glob.glob(f"{H}/logs/ob28_train[123]_*.out")); print(f"RULE training counts: {'PASS' if len(rows) == 8 and skip <= 8 else 'FAIL'} ({len(rows)} epochs, {skip} of 32 updates skipped, {len(re.findall('gradient check draw .* REJECTED', log))} draws refused)")
if (O, "final") in E: x = det[O, "final"].mean() / 0.13981 - 1; print("CONTROL 26 Dec parameters against the patched run (0.13981, smoothed start):", "PASS" if abs(x) <= .005 else "FAIL", f"{100 * x:+.2f} %")
if (C, "final") in E and (C, "before") in E:
    f, b, l = (C, "final"), (C, "before"), (B, "final"); q = {"energy score below start": own[f].mean() < own[b].mean(), "6-day error <= start + 0.5 %": det[f].mean() <= 1.005 * det[b].mean(), "no blow-up": E[f]["no_blowup"] and E[b]["no_blowup"]}
    print("RULE held-out:", "PASS" if all(q.values()) else "FAIL", q)
    for m in (f, (O, "final")):
        if m in E: print(f"RULE {m[0]}, 6-day error not above 26 Dec's:", "PASS" if det[m].mean() <= det[l].mean() else "FAIL", "| if recommended, ASK THE USER (energy score on the common scale worse by more than 0.5 %):", bool(com[m].mean() > 1.005 * com[l].mean()))
    if (O, "final") in E:
        o = (O, "final"); q = {"energy score below (own scale)": own[f].mean() < own[o].mean(), "6-day error <= +0.5 %": det[f].mean() <= 1.005 * det[o].mean()}; print("RULE new against 26 Dec parameters, both in the new model:", "PASS" if all(q.values()) else "FAIL", q)
fig, ax = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
for x, q, t in zip(ax, (own, com, det), ("energy score divided by own training start: progress", "energy score on one common scale: absolute quality", "6-day error of a single run, all variables")):
    for m, (_, c) in D.items():
        y = [(i, q[m, a].mean()) for i, a in enumerate(("before", "final")) if (m, a) in E]
        if not y: continue
        x.plot(*zip(*y), color=c, marker="o", lw=2, ms=8, label=m)
    lo, hi = x.get_ylim(); x.set_ylim(lo - .1 * (hi - lo), hi + .1 * (hi - lo)); gap = .042 * 1.2 * (hi - lo)
    for i, a in enumerate(("before", "final")):   # labels in the order of the values, pushed apart where they would overlap
        at = -np.inf
        for v in sorted(q[m, a].mean() for m in D if (m, a) in E):
            at = max(v, at + gap); x.annotate(f"{v:.4f}", (i, at), textcoords="offset points", xytext=(12 if i else -12, 0), ha="left" if i else "right", va="center", fontsize=9)
    x.set_xticks([0, 1], ["before training", "after training"]); x.set_title(t, fontsize=10); x.set_xlim(-.5, 1.5); x.grid(alpha=.3)
ax[0].set_ylabel("score (lower is better)"); ax[0].legend(frameon=False, loc="lower left", fontsize=8)
fig.suptitle("OceanBench on 32 held-out dates, 2018-2022 (energy score: 10-day windows, 4 members)"); fig.savefig(os.environ.get("FIG", f"{H}/dec28/heldout.png"), dpi=110); print("HELDOUT_DONE")
