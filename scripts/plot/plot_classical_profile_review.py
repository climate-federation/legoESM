"""Okabe-Ito PNG and TSV review artifacts; missing measurements stay missing."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#999999"]


def profile_rows(fwd=None, vg=None):
    if fwd is not None or vg is not None:
        if fwd is None or vg is None:
            raise ValueError("both FWD and VG are required for comparison")
        for r in (fwd, vg):
            if r["backend"] != "gpu" or len(r["devices"]) != 16:
                # jax.default_backend() is 'gpu' on CUDA, not 'cuda'.
                raise ValueError("current comparison needs the real 16-GPU profile")
        for key in ("model_sha", "deck_sha256", "grid", "dt", "precision_policy",
                    "segment_steps", "adjoint_per_segment", "scored_leads"):
            if fwd[key] != vg[key]:
                raise ValueError(f"different profile inputs: {key}")
    rows = [
        ("VG, 12 model steps (s)", 541, 193,
         None if vg is None else vg["warm_median_s"]),
        ("FWD, 12 model steps (s)", None, None,
         None if fwd is None else fwd["warm_median_s"]),
        ("VG minus FWD increment (s)", None, None,
         None if vg is None else vg["warm_median_s"] - fwd["warm_median_s"]),
    ]
    for mode, r in (("FWD", fwd), ("VG", vg)):
        for key in ("build_s", "table_warmup_s", "sample_list_s", "first_sample_read_s",
                    "cached_sample_read_s", "placement_s", "shape_trace_s", "lower_s", "compile_s", "first_s"):
            rows.append((mode + " " + key, None, None, None if r is None else r[key]))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fwd", type=Path)
    p.add_argument("--vg", type=Path)
    p.add_argument("--kernels", type=Path)
    p.add_argument("--dycore", type=Path)
    p.add_argument("--setup", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(path):
        return None if path is None else json.loads(path.read_text())

    fwd, vg, kernels, dycore = map(read, (a.fwd, a.vg, a.kernels, a.dycore))
    setup = read(a.setup)
    rows = profile_rows(fwd, vg)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "profile_comparison.tsv").open("w") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["metric", "historical_before", "historical_after", "current"])
        writer.writerows([[x if x is not None else "UNMEASURED" for x in row] for row in rows])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    vals, labels = [49, 21, 8, 7, 15], ["CLUBB mixing length", "ZM entropy solve",
                                        "tridiagonal", "sedimentation", "rest"]
    left.barh(labels[::-1], vals[::-1], color=OKABE_ITO[:5][::-1])
    left.set_xlabel("Pre-speedup backward kKernel share (%)")
    left.set_title("Historical launch-count attribution", fontsize=10)
    for i, v in enumerate(vals[::-1]):
        left.text(v + 0.4, i, str(v) + "%", va="center")
    times, names, colors = [541, 193], ["historical\nbefore", "Oct 8\nafter"], [OKABE_ITO[5], OKABE_ITO[2]]
    if vg is not None:
        times.append(vg["warm_median_s"])
        names.append("current\n6-step adjoint")
        colors.append(OKABE_ITO[4])
    right.bar(names, times, color=colors)
    right.set_ylabel("Value + gradient seconds / 12 model steps")
    right.set_title("Historical context; differing programs", fontsize=10)
    for i, v in enumerate(times):
        right.text(i, v + 5, f"{v:.2f} s", ha="center")
    if vg is None:
        right.text(0.98, 0.83, "Current: UNMEASURED\nInstrument review required",
                   transform=right.transAxes, ha="right", va="top", fontsize=9,
                   bbox=dict(facecolor="white", edgecolor=OKABE_ITO[7]))
    fig.suptitle("CAM6 profile review — kernel counts are not component seconds", fontsize=11)
    fig.text(0.5, 0.01, "Historical values: nrprof/plots/plot_oct_profile.py; no isolated merge speedup claim.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(a.out / "profile_review.png", dpi=150)
    plt.close(fig)
    components = ["dycore/transforms", "radiation", "CLUBB", "ZM",
                  "MG2/other microphysics", "sedimentation", "GWD", "surface",
                  "shared tridiagonal", "shared timestepping", "loss/other", "unattributed"]
    with (a.out / "component_launches.tsv").open("w") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["component", "metadata_fwd_kernel_upper_bound", "metadata_bwd_kernel_upper_bound",
                         "unknown_direction_kernel_upper_bound", "component_seconds"])
        indexed = {} if kernels is None else {
            (r["component"], r["direction"]): r["kernels"] for r in kernels["rows"]}
        for c in components:
            writer.writerow([c, *["UNMEASURED" if kernels is None else indexed.get((c, d), 0)
                                   for d in ("fwd", "bwd", "unknown")], "UNMEASURED"])
    if dycore is not None:
        if dycore["backend"] != "cpu":
            raise ValueError("dycore CPU figure requires CPU measurements")
        t = dycore["timings"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, suffix, title in zip(axes, ("fwd", "vg"), ("Dry full-state forward", "Perturbation loss + gradient")):
            keys = ["spectral_" + suffix,
                    "speedy_steady_fwd" if suffix == "fwd" else "speedy_vg"]
            values = [t[k]["median_s"] * 1000 for k in keys]
            lower = [(t[k]["median_s"] - t[k]["min_s"]) * 1000 for k in keys]
            upper = [(t[k]["max_s"] - t[k]["median_s"]) * 1000 for k in keys]
            cut = dycore["spectral_config"]["dealiasing_fraction"]
            ax.bar([f"spectral SI RK3\ncut={cut:g}", "SPEEDY leapfrog\nfull band"], values,
                   color=[OKABE_ITO[4], OKABE_ITO[0]], yerr=[lower, upper], capsize=4)
            for i, v in enumerate(values):
                ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
            ax.set_title(title, fontsize=10)
            ax.set_ylabel("CPU ms / call; median and min–max")
        lat, lon, lev = dycore["grid"]
        fig.suptitle(f"PROVISIONAL dry {lat}×{lon}×{lev} CPU comparison — no CAM6, no GPU extrapolation", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(a.out / "dycore_cpu_review.png", dpi=150)
        plt.close(fig)
        with (a.out / "dycore_cpu.tsv").open("w") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["call", "lower_s", "compile_s", "first_s", "warm_median_s", "min_s", "max_s"])
            for key, r in t.items():
                writer.writerow([key, r["lower_s"], r["compile_s"], r["first_s"],
                                 r["median_s"], r["min_s"], r["max_s"]])
    # Planned sample counts through the production indexer, not run results.
    from types import SimpleNamespace
    import numpy as np
    import yaml
    from legoesm.training import scale_build as sb
    decks = Path(__file__).resolve().parents[2] / "config/wb/campaign"
    cfg = SimpleNamespace(training_core="spectral", smoke=False)
    calendar = np.arange(np.datetime64("2015-01-01T00"),
                         np.datetime64("2021-01-01T00"), np.timedelta64(6, "h"))
    counts, updates = [], []
    for name in ("spectral_t63_cam6_tier3_v9.yaml", "spectral_t63_cam6_tier3_v10_thin_proposal.yaml"):
        y = yaml.safe_load((decks / name).read_text())
        _, stride, _ = sb.wb_lead_strides(cfg, y, 6)
        n = len(list(sb._training_sample_indices(cfg, y, calendar, 4, stride)))
        counts.append(n)
        updates.append(n * y["n_epochs"])
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, values, title in zip(axes, (counts, updates), ("Training ICs per pass", "Maximum optimizer updates")):
        ax.bar(["v9", "thin proposal"], values, color=[OKABE_ITO[4], OKABE_ITO[2]])
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    fig.suptitle("Sampling proposal — VOTE-PENDING; no training launched", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(a.out / "thin_deck_proposal.png", dpi=150)
    plt.close(fig)
    (a.out / "thin_counts.json").write_text(json.dumps(dict(
        ic_per_pass=counts, max_updates=updates, scope="planned production-indexer counts"), indent=2))
    if setup is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        values = [setup["core_scalars"], setup["head_scalars"]]
        ax.bar(["physics core", "surface head\n(including position embedding)"], values,
               color=[OKABE_ITO[4], OKABE_ITO[0]])
        ax.set_yscale("log")
        ax.set_ylim(1, max(values) * 4)
        ax.set_ylabel("candidate scalar parameters (log scale)")
        for i, v in enumerate(values):
            ax.text(i, v * 1.1, f"{v:,}", ha="center", va="bottom")
        ax.set_title("UNREVIEWED v9 parameter census — before gradient gate", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.out / "parameter_census.png", dpi=150)
        plt.close(fig)
        if setup.get("status") == "shape_validated":
            keys = ["build_s", "table_warmup_s", "sample_list_s", "first_sample_read_s",
                    "cached_sample_read_s", "placement_s", "shape_trace_s"]
            labels = ["build", "table warmup", "list + raw/cache gate", "first lazy sample read",
                      "repeat lazy sample read", "placement", "abstract loss/gradient trace"]
            vals = [setup[k] for k in keys]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.barh(labels[::-1], vals[::-1], color=OKABE_ITO[:7][::-1])
            ax.set_xscale("log")
            ax.set_xlim(min(vals) / 2, max(vals) * 3)
            ax.set_xlabel("CPU preflight wall seconds (log scale)")
            for i, v in enumerate(vals[::-1]):
                ax.text(v * 1.05, i, f"{v:.3f}", va="center", fontsize=9)
            ax.set_title("UNREVIEWED CPU preflight — no model-step or GPU compile timing", fontsize=10)
            fig.tight_layout()
            fig.savefig(a.out / "cpu_preflight.png", dpi=150)
            plt.close(fig)
    print("PLOTS_COMPLETE", a.out)


if __name__ == "__main__":
    main()
