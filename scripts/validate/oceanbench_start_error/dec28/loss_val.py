"""Latest training only: training loss per epoch and the held-out loss before and after (the only two times it was scored)."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274"
t = [json.loads(l)["train_loss"] for l in open(R + "/train/training_history.jsonl")]; assert len(t) == 8
v = []
for a in ("before", "final"):
    r = json.load(open(f"{R}/{a}/energy_eval.json"))["per_date"]; assert len(r) == 32; v.append(sum(x["energy_loss"] for x in r) / 32)
fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
ax.plot(range(1, 9), t, "o-", color="#0072B2", lw=2, ms=8, label="training: 4 dates, 1999-2014, mean over each epoch")
ax.plot([0, 8], v, "D:", color="#D55E00", lw=1.5, ms=10, label="validation: 32 unseen dates, 2018-2022\n(scored only before and after; dotted line joins the two)")
for x, y, c, dy in ((1, t[0], "#0072B2", 10), (8, t[-1], "#0072B2", 12), (0, v[0], "#D55E00", -20), (8, v[1], "#D55E00", -20)): ax.annotate(f"{y:.4f}", (x, y), xytext=(0, dy), textcoords="offset points", ha="center", color="0.15")
ax.set(xlabel="epoch (0 = before training, 4 updates per epoch)", ylabel="loss (energy score, lower is better)", xlim=(-.5, 8.6), ylim=(.953, 1.006), title="OceanBench, latest training (28-30 December): loss by epoch")
ax.grid(color="0.92"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="lower left")
fig.savefig("loss_val.png", dpi=120); print("train", [round(x, 4) for x in t], "validation", v, "LOSS_VAL_DONE")
