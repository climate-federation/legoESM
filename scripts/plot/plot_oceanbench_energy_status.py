"""Four-panel status figure for an OceanBench energy-score training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]


def load_history(train_dir: Path):
    start = json.loads((train_dir / "start_ema.jsonl").read_text().splitlines()[-1])
    start = start.get("params", start)
    rows = [json.loads(l) for l in (train_dir / "training_history.jsonl").read_text().splitlines() if l.strip()]
    return start, rows


def load_eval(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    done = [r for r in d["per_date"] if r.get("status") == "COMPLETE"]
    if not done:
        return None
    return {r["date"]: r["deterministic_loss"] for r in done}, {r["date"]: r["energy_loss"] for r in done}, d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    start, rows = load_history(a.root / "train")
    before = load_eval(a.root / "before" / "energy_eval.json")
    final = load_eval(a.root / "final" / "energy_eval.json")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    ep = [r["epoch"] for r in rows]
    ax[0, 0].plot(ep, [r["train_loss"] for r in rows], "o-", color=OKABE_ITO[4])
    ax[0, 0].set(title="Training energy loss, epoch mean (4 dates)", xlabel="epoch", ylabel="loss (1 = start scale)")

    for i, k in enumerate(start):
        ax[0, 1].plot([rows[0]["epoch"] - 1] + ep,
                      [0.0] + [100 * (r["ema_params"][k] / start[k] - 1) for r in rows],
                      "o-", color=OKABE_ITO[i % 8], label=k)
    ax[0, 1].axhline(0, color="grey", lw=0.5)
    ax[0, 1].set(title="Parameter change vs start (EMA)", xlabel="epoch", ylabel="%")
    ax[0, 1].legend(fontsize=7, ncol=2)

    if before:
        dates = sorted(before[0])
        x = range(len(dates))
        common = [d for d in dates if final and d in final[0]]
        mean = lambda m, ds: sum(m[d] for d in ds) / len(ds)
        ax[1, 0].plot(x, [before[0][d] for d in dates], "o-", color=OKABE_ITO[0],
                      label=f"before (mean {mean(before[0], dates):.4f}, {len(dates)} dates)")
        if final:
            ax[1, 0].plot(x, [final[0].get(d, float("nan")) for d in dates], "s-", color=OKABE_ITO[4],
                          label=f"trained (mean {mean(final[0], common):.4f}; before on same "
                                f"{len(common)} dates {mean(before[0], common):.4f})")
        ax[1, 0].set_xticks(list(x)[::4], dates[::4], rotation=30, fontsize=7)
        ax[1, 0].legend(fontsize=8)
    ax[1, 0].set(title=f"Held-out 6-day forecast error ({len(before[0]) if before else 0} dates)",
                 ylabel="deterministic loss")

    common = sorted(final[1]) if final else sorted(before[1]) if before else []
    labels, vals = [], []
    if before:
        labels.append("before")
        vals.append(sum(before[1][d] for d in common) / len(common))
    if final:
        labels.append("trained")
        vals.append(sum(final[1][d] for d in common) / len(common))
    ax[1, 1].bar(labels, vals, color=OKABE_ITO[:len(vals)])
    for i, v in enumerate(vals):
        ax[1, 1].text(i, v, f"{v:.4f}", ha="center", va="bottom")
    ax[1, 1].set(title=f"Held-out energy score, same {len(common)} dates (lower = better)", ylabel="energy loss",
                 ylim=(min(vals) * 0.98, max(vals) * 1.01))

    fig.suptitle(f"OceanBench energy-score training {a.root.name}: real ORAS5 data")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)


if __name__ == "__main__":
    main()
