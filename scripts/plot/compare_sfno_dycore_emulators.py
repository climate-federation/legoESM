#!/usr/bin/env python
"""Plot saved SFNO scores without inference or changing their reductions.

Legacy scores have no sample hashes. Reconstructed lists are current metadata,
not proof of historical file contents. All outputs are provisional for review.
Unequal samples or persistence refuse a comparison, including the tempting
23-sample versus 31-sample legacy validation comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

# Reuse the evaluator's palette; do not duplicate its scoring implementation.
_spec = importlib.util.spec_from_file_location(
    "sfno_evaluator", Path(__file__).resolve().parents[1]
    / "validate/evaluate_sfno_dycore_emulator.py")
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)
SETS = ("new_validation", "val_dTm4", "val_dTm2", "val_dTp2", "val_dTp4")
UNITS = {"ps": "Pa", "z": "m", "t": "K", "u": "m/s", "v": "m/s",
         "w": "m/s", "q": "kg/kg"}


def sample_paths(score, run):
    """Reconstruct the unchanged evaluator's store selection, including extras."""
    data = Path(score["data"])
    if score["split"] == "all":
        return sorted(str(p.resolve()) for p in data.glob("*.zarr"))
    return sorted(str((data / p).resolve()) for p in run[score["split"]])


def incompatibilities(a, b, samples_a, samples_b):
    """Exact compatibility checks for scores from the same legacy evaluator."""
    reasons = [f"{key} differs" for key in (
        "data", "split", "n_samples", "grid", "precision", "sh_env",
        "rmse_persistence", "scored_area_fraction") if a[key] != b[key]]
    if samples_a != samples_b:
        reasons.append("sample paths differ")
    for label, score, samples in (("no-shift", a, samples_a), ("shifts", b, samples_b)):
        if len(samples) != score["n_samples"] or len(set(samples)) != len(samples):
            reasons.append(f"{label}: sample count or duplicates")
        if not samples or not all(Path(p).is_dir() for p in samples):
            reasons.append(f"{label}: missing samples")
        if set(score["rmse"]) != set(score["rmse_persistence"]):
            reasons.append(f"{label}: channel mismatch")
        for key in ("rmse", "rmse_persistence"):
            values = np.asarray(list(score[key].values()))
            if not np.all(np.isfinite(values) & (values >= 0)):
                reasons.append(f"{label}: invalid {key}")
    if set(a["rmse"]) != set(b["rmse"]):
        reasons.append("model channels differ")
    return reasons


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-shift-eval", type=Path, required=True)
    ap.add_argument("--shift-eval", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    report = {"review": "UNREVIEWED — provisional", "sets": {},
              "plotter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "source_sha":
              subprocess.check_output(["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
                                      text=True).strip(),
              "historical_provenance": "Legacy scores lack sample/content hashes; lists reconstructed now.",
              "interpretation": "Saved-model comparison; unequal epochs and normalization; no causal augmentation claim."}
    fig, axes = plt.subplots(len(SETS), len(UNITS), figsize=(25, 19), squeeze=False)
    rows = []
    checkpoints = [set(), set()]
    for set_name, row_axes in zip(SETS, axes):
        pair, samples, sources = [], [], []
        for root, ckpts in zip((args.no_shift_eval, args.shift_eval), checkpoints):
            path = root / set_name / "scores.json"
            score = json.loads(path.read_text())
            run_path = Path(score["run"]) / "run.json"
            run = json.loads(run_path.read_text())
            pair.append(score)
            samples.append(sample_paths(score, run))
            sources.append({"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "run_json_sha256": hashlib.sha256(run_path.read_bytes()).hexdigest()})
            ckpts.add((score["checkpoint"], score["epoch"]))
        a, b = pair
        reasons = incompatibilities(a, b, *samples)
        report["sets"][set_name] = {"withheld": reasons, "sources": sources,
                                       "samples": samples, "scores": pair}
        title = f"{set_name}: N={a['n_samples']}/{b['n_samples']}"
        for ax, (var, unit) in zip(row_axes, UNITS.items()):
            ax.set_title(f"{title}\n{var} RMSE [{unit}]", fontsize=9)
            if reasons:
                ax.text(.5, .5, "WITHHELD\nunequal evaluation support", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9)
                ax.set_axis_off()
                continue
            names = [c for c in a["rmse"] if c == "ps" or c.startswith(var)]
            if var != "ps":
                names = sorted((c for c in names if c != "ps"), key=lambda c: int(c[1:]))
            else:
                names = ["ps"]
            for idx, (score, key, label) in enumerate(((a, "rmse", "no shifts"),
                    (b, "rmse", "with shifts"), (a, "rmse_persistence", "persistence"))):
                values = [score[key][c] for c in names]
                if var == "ps":
                    ax.plot([idx], values, "o", color=evaluator.OKABE_ITO[idx], label=label)
                else:
                    ax.plot(values, [int(c[1:]) for c in names], "o-", markersize=3,
                            color=evaluator.OKABE_ITO[idx], label=label)
            if var == "ps":
                ax.set_xticks(range(3), ("no shifts", "shifts", "persist."), rotation=25)
                ax.set_ylabel("RMSE [Pa]")
            else:
                ax.invert_yaxis()
                ax.set_ylabel("pressure [hPa]")
                ax.set_xlabel(f"RMSE [{unit}]")
                if var == "q":
                    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useOffset=False)
            ax.grid(alpha=.25)
        if not reasons:
            for channel in a["rmse"]:
                rows.append([set_name, a["n_samples"], channel,
                             UNITS["ps" if channel == "ps" else channel[0]],
                             a["rmse"][channel], b["rmse"][channel], a["rmse_persistence"][channel]])
    if any(len(c) != 1 for c in checkpoints):
        plt.close(fig)
        raise ValueError("checkpoint changes between evaluation sets; no figure written")
    labels = [f"{json.loads((root / SETS[0] / 'scores.json').read_text())['run'].split('/')[-1]} "
              f"{next(iter(c))[0]}" for root, c in zip((args.no_shift_eval, args.shift_eval), checkpoints)]
    handles, legend = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", ncol=3)
    fig.suptitle("PROVISIONAL / UNREVIEWED — 3 h, single precision\n" + " versus ".join(labels)
                 + "\nSaved-model comparison; training epochs differ. Original evaluator coverage >1 retained; RMSE unchanged.", fontsize=12)
    fig.tight_layout(rect=(0, .025, 1, .95))
    fig.savefig(out / "comparison.png", dpi=140)
    fig.savefig(out / "comparison.pdf")
    plt.close(fig)
    with (out / "rmse.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("set", "n_samples", "channel", "unit", "no_shift_rmse", "shift_rmse", "persistence_rmse"))
        writer.writerows(rows)
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[COMPARISON] {len(rows)} matched channel rows; withheld: "
          + ", ".join(k for k, v in report["sets"].items() if v["withheld"]))


if __name__ == "__main__":
    main()
