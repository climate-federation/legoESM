"""Training loss per epoch of the four energy trainings, and the start-up check and refused gradients of the running one."""
import ast, json, glob, os, re, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = "/work/bb1596/b381103/diffESM/oceanbench_retrain"; W = "/work/bb1596/b309178/diffESM/ocean_wb/energy_train/5749e8e3cd/train"
R = [("22 Dec", W, [], "#E69F00", "s"), ("26 Dec", f"{H}/67f67cea76/train", glob.glob(f"{H}/logs/obv_train[12]_302339*.out"), "#0072B2", "o"), ("27 Dec: sharper convection switch,\nheat of rain, evaporation, snow", f"{H}/6d8d0cc8af/train", sorted(glob.glob(f"{H}/logs/ob27b_train*.out")), "#009E73", "D"), ("28 Dec: corrected vertical term,\nproduction friction", sys.argv[1], sorted(glob.glob(f"{H}/logs/ob28_train[123]_*.out")), "#D55E00", "^")]
def updates(t):   # {(epoch, step): (date, noise draws, gradient or None)}; the first update reuses the start-up gradient, a later link repeats an unfinished epoch
    gate, out, n = {}, {}, 0
    for l in t.splitlines():
        if "gradient check draw" in l: n += 1
        elif m := re.search(r'"phase": "statistical_access_gate".*"sample": (\d+)', l): gate[int(m[1])], n = n, 0
        elif m := re.search(r"epoch (\d+) step (\d+) sample (\d+) \((.*?)\) loss .* raw-space grad (.*)", l):
            out[int(m[1]), int(m[2])] = (m[4], n or gate.get(int(m[3]), 0), ast.literal_eval(m[5].strip())); n = 0
    return gate, out
SC = json.load(open(W + "/energy_scales.json"))["scales"]; fig, ax = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
for name, d, files, c, m in R:
    h = [json.loads(l) for l in open(d + "/training_history.jsonl")] if os.path.exists(d + "/training_history.jsonl") else []
    t = "".join(open(f, errors="replace").read() for f in files); ref, skip, n = len(re.findall("gradient check draw .* REJECTED", t)), t.count("raw-space grad None"), len(re.findall("gradient check draw", t))
    own, com = [r["train_loss"] for r in h], [sum(r["stat_terms_mean"][k] / SC[k] for k in SC) / 3 for r in h]; e = range(1, len(h) + 1)
    print(name, "own", [round(x, 5) for x in own], "common", [round(x, 5) for x in com], f"| draws {n} refused {ref} skipped {skip}")
    gate, u = updates(t); print("    start-up check, draws per date (order of the dates):", dict(sorted(gate.items())))
    for d in sorted({v[0] for v in u.values()}):
        v = [x for x in u.values() if x[0] == d]; g = [x for x in v if x[2]]; print("   ", d, "draws per update", [x[1] for x in v], "skipped", len(v) - len(g))
        for tag, w in (("draws 1-3", [x[2] for x in g if x[1] <= 3]), ("draws 4-8", [x[2] for x in g if x[1] > 3])):
            if w: print("        accepted at", tag, len(w), "mean gradient", {k: float(f"{sum(x[k] for x in w) / len(w):.3g}") for k in w[0]})
    for a, y in zip(ax, (own, com)): a.plot(e, y, color=c, marker=m, lw=2, ms=7, label=name + (f"\n({ref} of {n} gradient draws refused, {skip} updates skipped)" if n else ""))
for a, t in zip(ax, ("each divided by its own start: progress", "all divided by the start of 22 Dec: absolute quality")): a.set(xlabel="epoch (4 updates each)", xlim=(.6, 8.4)); a.set_title(t, fontsize=10, loc="left"); a.margins(y=.2); a.grid(color="0.92"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("training loss (energy score, lower is better)"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside lower center", ncols=4); fig.suptitle("OceanBench training loss: mean of 4 start dates (1999-2014), 10-day windows, 4 members"); fig.savefig(f"{H}/dec28/loss.png", dpi=130); print("LOSS_DONE")
