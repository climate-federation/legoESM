"""Okabe-Ito PNG and TSV review artifacts; missing measurements stay missing."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shlex

OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#999999"]


def stacked_upper_limit(totals):
    return max(totals) * 1.08 if max(totals) else 1


def validate_horizontal_bar_bounds(ax):
    """Reject real drawn bars extending beyond the displayed numeric axis."""
    if any(p.get_x() + p.get_width() > ax.get_xlim()[1] for p in ax.patches):
        raise ValueError("horizontal bar clipped by axis limit")


def validate_profile_inputs(fwd, vg):
    for key in ("model_sha", "deck_sha256", "grid", "dt", "precision_policy",
                "segment_steps", "adjoint_per_segment", "scored_leads",
                "jax", "jaxlib", "compile_protocol", "persistent_jit_cache_enabled"):
        if fwd[key] != vg[key]:
            raise ValueError(f"different profile inputs: {key}")
    flags = [sorted(token for token in shlex.split(r["effective_xla_flags"])
                    if not token.startswith("--xla_dump_to=")) for r in (fwd, vg)]
    if flags[0] != flags[1]:
        raise ValueError("different profile inputs: effective XLA flags")


def profile_rows(fwd=None, vg=None):
    if fwd is not None or vg is not None:
        if fwd is None or vg is None:
            raise ValueError("both FWD and VG are required for comparison")
        for r in (fwd, vg):
            if r["backend"] != "gpu" or len(r["devices"]) != 16:
                # jax.default_backend() is 'gpu' on CUDA, not 'cuda'.
                raise ValueError("current comparison needs the real 16-GPU profile")
        validate_profile_inputs(fwd, vg)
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
    p.add_argument("--legacy-kernel-taxonomy", action="store_true",
                   help="visibly qualify old censuses that omit extracted ZM helpers")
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
    provenance = vg or fwd or setup or dycore
    if provenance is None:
        raise ValueError("a stamped current-snapshot artifact is required")
    stamp = (f"snapshot {provenance['model_sha'][:10]} | "
             f"{provenance['date_utc'][:10]} UTC")
    runtime = {name: {key: record[key] for key in (
        "model_sha", "date_utc", "jax", "jaxlib", "effective_xla_flags",
        "compile_protocol", "persistent_jit_cache_enabled")}
        for name, record in (("fwd", fwd), ("vg", vg), ("setup", setup), ("dycore", dycore))
        if record is not None}
    png_metadata = {"Description": json.dumps(runtime)}
    scenes = int("scene" in (vg or fwd or setup or {}))
    rows = profile_rows(fwd, vg)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "runtime_provenance.json").write_text(json.dumps(runtime, indent=2))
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
    fig.suptitle(f"CAM6 profile — {stamp}\nn={scenes} scene, "
                 f"{0 if vg is None else len(vg['warm_s'])} measured warm VG calls; historical n unknown",
                 fontsize=10)
    fig.text(0.5, 0.01, "Historical values: nrprof/plots/plot_oct_profile.py; no isolated merge speedup claim.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(a.out / "profile_review.png", dpi=150, metadata=png_metadata)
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
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].barh(labels[::-1], vals[::-1], color=OKABE_ITO[:5][::-1])
    axes[0].set_xlabel("Historical backward kernel-launch share (%)")
    axes[0].set_ylabel("Historical routine (whole schemes differ)")
    axes[0].set_title("2026-10-08 context; elapsed shares unmeasured", fontsize=9)
    axes[1].set_xlabel("Static kKernel upper bound (calls / loss execution)")
    axes[1].set_ylabel("Current component / shared solver")
    if kernels is None:
        axes[1].text(0.5, 0.5, "Current component census: UNMEASURED\n"
                     "Step-time shares: UNMEASURED", ha="center", va="center",
                     transform=axes[1].transAxes)
        axes[1].set_yticks([])
    else:
        indexed = {(r["component"], r["direction"]): r["kernels"] for r in kernels["rows"]}
        ordered = components[::-1]
        left = [0] * len(ordered)
        for direction, color in zip(("fwd", "bwd", "unknown"), OKABE_ITO[:3]):
            values = [indexed.get((c, direction), 0) for c in ordered]
            axes[1].barh(ordered, values, left=left, label=direction, color=color)
            left = [a + b for a, b in zip(left, values)]
        axes[1].set_xlim(0, stacked_upper_limit(left))
        validate_horizontal_bar_bounds(axes[1])
        axes[1].legend(title="Compiler metadata direction", fontsize=8)
    axes[1].set_title("Upper bounds exclude FFT/BLAS/communication; not seconds", fontsize=9)
    taxonomy_note = "; legacy ZM helper labels incomplete" if a.legacy_kernel_taxonomy else ""
    fig.suptitle(f"Component evidence — {stamp}\nn={int(kernels is not None)} compiled loss programs; historical sample count unknown{taxonomy_note}",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(a.out / "component_comparison.png", dpi=150, metadata=png_metadata)
    plt.close(fig)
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
        fig.suptitle(f"Dry {lat}×{lon}×{lev} CPU — snapshot {dycore['model_sha'][:10]} | "
                     f"{dycore['date_utc'][:10]} UTC\nn={dycore['argv']['repeats']} warm calls per kernel; "
                     "no CAM6 or GPU extrapolation", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(a.out / "dycore_cpu_review.png", dpi=150, metadata=png_metadata)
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
    for ax in axes:
        ax.set_ylabel("Count (ICs or planned updates)")
        ax.set_xlabel("Sampling deck")
    fig.suptitle(f"Sampling proposal — {stamp}\nn=60 proposed windows; VOTE-PENDING", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(a.out / "thin_deck_proposal.png", dpi=150, metadata=png_metadata)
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
        ax.set_xlabel("Parameter group")
        ax.set_title(f"v9 parameter census — {stamp}\nn=1 initial parameter tree; before gradient gate", fontsize=9)
        fig.tight_layout()
        fig.savefig(a.out / "parameter_census.png", dpi=150, metadata=png_metadata)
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
            ax.set_ylabel("Preflight phase")
            ax.set_title(f"CPU preflight — {stamp}\nn=1 scene; no GPU timing", fontsize=10)
            fig.tight_layout()
            fig.savefig(a.out / "cpu_preflight.png", dpi=150, metadata=png_metadata)
            plt.close(fig)
    print("PLOTS_COMPLETE", a.out)


if __name__ == "__main__":
    main()
