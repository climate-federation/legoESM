"""Lead-5 evidence figures. Inputs are explicitly named in a run manifest."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scripts.plot.plot_classical_profile_review import OKABE_ITO, validate_profile_inputs


def validate_trace_pair(fwd, vg):
    profiles = [t["profile"] for t in (fwd, vg)]
    if [p.get("argv", {}).get("mode") for p in profiles] != ["fwd", "vg"]:
        raise ValueError("runtime pair requires distinct FWD and VG arms")
    validate_profile_inputs(*profiles)
    if any(p["backend"] != "gpu" or len(p["devices"]) != 1 for p in profiles):
        raise ValueError("runtime pair requires one GPU per arm")
    for key in ("hardware", "scene", "resolved_classical", "trainable_leaf_shapes",
                "parameters_and_sample_sha256", "fingerprint_scene", "sample_leaf_dtypes"):
        if profiles[0][key] != profiles[1][key]:
            raise ValueError(f"different runtime pair inputs: {key}")
    if any(not t["native_reconciliation"]["passed"] for t in (fwd, vg)):
        raise ValueError("runtime pair requires native reconciliation")


def convection_ablation_evidence(on, off, on_profile, off_profile):
    validate_profile_inputs(on_profile, off_profile)
    if any(p["backend"] != "gpu" or len(p["devices"]) != 1 for p in (on_profile, off_profile)):
        raise ValueError("convection ablation requires matched one-GPU compiles")
    if any(on_profile[k] != off_profile[k] for k in ("hardware", "scene")):
        raise ValueError("different hardware or scene in convection ablation")
    on_cfg, off_cfg = dict(on_profile["resolved_classical"]), dict(off_profile["resolved_classical"])
    if on_cfg.pop("convection") != "zhang_mcfarlane" or off_cfg.pop("convection") != "none" or on_cfg != off_cfg:
        raise ValueError("ablation must change only the convection selector")
    totals = [c["kernel_upper_bound"] for c in (on, off)]
    zm = [sum(r["kernels"] for r in c["rows"] if r["component"] == "ZM") for c in (on, off)]
    return dict(total_on=totals[0], total_off=totals[1], total_delta_off_minus_on=totals[1]-totals[0],
                zm_on=zm[0], zm_off=zm[1], zm_delta_off_minus_on=zm[1]-zm[0],
                arrays_on=on_profile["trainable_arrays"], arrays_off=off_profile["trainable_arrays"],
                attribution_visibility_supported=totals[0] != totals[1] and zm[0] > 0 and zm[1] == 0,
                scope="static kernel upper bounds; fusion and parameter-tree changes; not runtime cost")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import yaml

    paths = json.loads(a.manifest.read_text())
    data = {k: json.loads(Path(v).read_text()) for k, v in paths.items()}
    base = data.get("vg") or data.get("fwd") or data["setup"]
    stamp = f"{base['model_sha'][:10]} | {base['date_utc'][:10]} UTC"
    a.out.mkdir(parents=True, exist_ok=True)
    metadata = {"Description": json.dumps(paths)}

    def save(fig, filename, title, n):
        import textwrap
        title = textwrap.fill(title, width=max(60, int(fig.get_figwidth() * 10)))
        fig.suptitle(f"{title}\n{stamp} | n={n}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .9))
        fig.savefig(a.out / filename, dpi=160, metadata=metadata, bbox_inches="tight")
        plt.close(fig)

    memory_records = [(k, data[k]) for k in ("failed1", "failed2", "vg")
                      if k in data and "executable_memory_bytes" in data[k]]
    if memory_records:
        fig, ax = plt.subplots(figsize=(9, 4))
        labels = {"failed1": "1 GPU: allocation failed", "failed2": "2 GPUs: pool failed",
                  "vg": "2 GPUs: explicit 90% pool"}
        values = [r["executable_memory_bytes"]["temp_size_in_bytes"] / 2**30
                  for _, r in memory_records]
        ax.barh([labels[k] for k, _ in memory_records], values, color=OKABE_ITO[:len(values)])
        ax.axvline(80, color=OKABE_ITO[7], linestyle="--", label="physical device capacity")
        ax.set_xlim(0, max(80, max(values)) * 1.12)
        ax.set_xlabel("Required temporary buffer per device (GiB)")
        for i, value in enumerate(values):
            ax.text(value + .5, i, f"{value:.2f}", va="center")
        ax.legend()
        save(fig, "memory_capacity_diagnostics.png", "Physical capacity does not certify allocator fit; no timing comparison", f"{len(memory_records)} compiled programs")

    if "vg" in data:
        import hashlib
        from scripts.bench.profile_wb_classical import combine_gradient_scenes
        inputs = [data[k] for k in ("vg", "vg_extra") if k in data]
        evidence = combine_gradient_scenes(inputs)
        evidence["input_sha256"] = {paths[k]: hashlib.sha256(Path(paths[k]).read_bytes()).hexdigest()
                                    for k in ("vg", "vg_extra") if k in paths}
        (a.out / "gradient_intersection.json").write_text(json.dumps(evidence, indent=2))
        scenes = evidence["scenes"]
        zeros = sorted({r["index"] for s in scenes for r in s["gradient_leaves"] if not r["nonzero"]})
        first = {r["index"]: r for r in scenes[0]["gradient_leaves"]}
        matrix = [[next(r for r in s["gradient_leaves"] if r["index"] == i)["nonzero"]
                   for s in scenes] for i in zeros]
        fig, ax = plt.subplots(figsize=(12, max(4, len(zeros) * .32)))
        if zeros:
            from matplotlib.colors import ListedColormap
            ax.imshow(matrix, aspect="auto", cmap=ListedColormap([OKABE_ITO[7], OKABE_ITO[2]]), vmin=0, vmax=1)
            ax.set_yticks(range(len(zeros)), [f"{i}: {first[i]['path']}" for i in zeros], fontsize=7)
            ax.set_xticks(range(len(scenes)), [f"{np.datetime64('2015-01-01') + np.timedelta64(s['scene'][1], 'D')} 00 UTC" for s in scenes])
            for row, values in enumerate(matrix):
                for col, value in enumerate(values):
                    ax.text(col, row, "NZ" if value else "0", ha="center", va="center", fontsize=9)
            ax.set_xticks(np.arange(-.5, len(scenes), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(zeros), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1)
            ax.tick_params(which="minor", length=0)
        ax.set_xlabel("Scene (grey = exact zero; green = nonzero gradient)")
        ax.set_ylabel("Zero-based parameter leaf index and path")
        save(fig, "zero_gradient_intersection.png", f"Observed exact-zero arrays ({len(zeros)} of {data['vg']['trainable_arrays']} shown); no freeze decision", f"{len(scenes)} scenes")
        with (a.out / "gradient_leaves.tsv").open("w") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["day2015", "index", "path", "finite", "nonzero", "max_abs_raw_gradient"])
            for scene in scenes:
                writer.writerows([[scene["scene"][1], r["index"], r["path"], r["finite"], r["nonzero"], r["max_abs"]]
                                   for r in scene["gradient_leaves"]])
    traces = [(name, data[name]) for name in ("fwd_trace", "vg_trace") if name in data]
    if traces:
        if len(traces) == 2:
            validate_trace_pair(*(t for _, t in traces))
            (a.out / "runtime_pair_validation.json").write_text(json.dumps(dict(
                passed=True, inputs={k: paths[k] for k, _ in traces},
                scope="same one-GPU input program except differentiation; startup diagnostic"), indent=2))
        fig, axes = plt.subplots(len(traces), 3, figsize=(18, 4 * len(traces)), squeeze=False)
        for (name, trace), row in zip(traces, axes):
            top = trace["kernels"][:10]
            labels = [r["short_names"][0][:45] for r in top][::-1]
            row[0].barh(labels, [r["share"] * 100 for r in top][::-1], color=OKABE_ITO[4])
            row[0].set_xlabel("Share of summed GPU kernel duration (%)")
            row[0].set_title(f"{name}: {trace['kernel_executions']:,} executions", fontsize=9)
            vals = trace["kernel_duration_us"]
            row[1].bar(list(vals), list(vals.values()), color=OKABE_ITO[2])
            row[1].tick_params(axis="x", labelrotation=30, labelsize=9)
            row[1].set_yscale("log")
            row[1].set_ylabel("Kernel invocation duration (µs, log scale)")
            row[1].set_title(f"Top-10 names {100*trace['top10_name_share']:.2f}%; individual {100*trace['top10_invocation_share']:.3f}%", fontsize=9)
            lib = trace["library_name_share"]
            lib_labels = ["Other / unresolved" if k.startswith("other/") else k.replace("name-identified", "name") for k in lib]
            row[2].barh(lib_labels, [x * 100 for x in lib.values()], color=OKABE_ITO[0])
            row[2].set_xlim(0, 115)
            for i, value in enumerate(lib.values()):
                row[2].text(value * 100 + 1, i, f"{value * 100:.3f}%", va="center", fontsize=8)
            row[2].set_xlabel("Share of summed kernel duration (%)")
            row[2].set_title("Names identify libraries only;\nunresolved is not proven non-library", fontsize=9)
        program = traces[0][1]["profile"]
        scope = (f"{program['grid'][0]}×{program['grid'][1]} grid/{program['grid'][2]} levels; "
                 f"g-point batch {program['resolved_classical']['rrtmgp_gpoint_batch_size']}; "
                 f"{program['segment_steps']}-step forecast/"
                 f"{program['adjoint_per_segment']}-step adjoint")
        save(fig, "kernel_runtime_distribution.png", f"Warm single-GPU CUDA capture: {scope}; startup diagnostic", f"{len(traces)} one-call captures")
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(traces))
        for offset, key, label, color in ((-.18, "unprofiled_warm_s", "Unprofiled warm", OKABE_ITO[0]),
                                           (.18, "capture_wall_s", "Nsight captured", OKABE_ITO[4])):
            values = [float(np.median(t[key])) for _, t in traces]
            ax.bar(x + offset, values, width=.36, color=color, label=label)
            for i, v in enumerate(values):
                ax.text(i + offset, v, f"{v:.3f}", va="bottom", ha="center", fontsize=8)
        ax.set_xticks(x, [name for name, _ in traces])
        ax.set_ylabel("Synchronized elapsed time (s)")
        ax.set_ylim(0, max(float(np.median(t[key])) for _, t in traces
                          for key in ("unprofiled_warm_s", "capture_wall_s")) * 1.2)
        ax.legend()
        save(fig, "runtime_capture_overhead.png", f"{scope}: profiler intrusion; no unprofiled launch-bound verdict", f"{len(traces)} arms, 1 warm + 1 captured call each")
        fig, axes = plt.subplots(1, len(traces), figsize=(8 * len(traces), 6), squeeze=False)
        for (name, trace), ax in zip(traces, axes[0]):
            items = sorted(trace["component_kernel_s"].items(), key=lambda x: x[1])
            ax.barh([x[0] for x in items], [x[1] for x in items], color=OKABE_ITO[4])
            ax.set_xlabel("Summed GPU kernel seconds (overlap included)")
            ax.set_title(f"{name}; union/span={trace['kernel_busy_fraction']:.1%}", fontsize=9)
        save(fig, "runtime_source_attribution.png", f"{scope}: biased single-source fused ownership; unknowns retained", f"{len(traces)} captures")
        with (a.out / "runtime_kernel_sources.tsv").open("w") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["arm", "kernel_name", "instances", "kernel_sum_s", "share", "component", "source"])
            for name, trace in traces:
                writer.writerows([[name, r["name"], r["instances"], r["duration_s"], r["share"], r["component"], r["source"]]
                                  for r in trace["kernels"]])
    if "fwd" in data:
        fig, ax = plt.subplots(figsize=(8, 4))
        labels, values = [], []
        if "original_fwd" in data and "original_vg" in data:
            labels.append("Earlier 16-GPU FWD − VG")
            values.append(abs(data["original_fwd"]["loss"] - data["original_vg"]["loss"]))
        if data["fwd"].get("ulp_protocol") == "unprofiled_baseline_and_perturbation":
            labels.append("1-GPU unprofiled one-ulp contrast")
            values.append(abs(data["fwd"]["ulp_loss_delta"]))
            labels.append("Baseline return drift after perturbation")
            values.append(abs(data["fwd"]["ulp_baseline_repeat_delta"]))
        else:
            ax.text(.98, .03, "Matched unprofiled ULP control: UNMEASURED", ha="right", transform=ax.transAxes, fontsize=8)
        if "fp64_fwd" in data and "fp64_vg" in data:
            labels.append("fp64-policy FWD − VG")
            values.append(abs(data["fp64_fwd"]["loss"] - data["fp64_vg"]["loss"]))
        ax.barh(labels, values, color=OKABE_ITO[:len(values)])
        fp64_pair = "fp64_fwd" in data and "fp64_vg" in data
        if fp64_pair:
            ax.set_xscale("symlog", linthresh=1e-12)
            ax.axvline(1e-12, color=OKABE_ITO[5], linestyle="--", label="registered fp64 bar")
            ax.legend()
        ax.set_xlabel("Absolute loss difference (dimensionless)" + ("; symlog" if fp64_pair else ""))
        for i, value in enumerate(values):
            ax.text(value, i, f" {value:.4g}", va="center", fontsize=9)
        ax.set_xlim(0, max(values) * (4 if fp64_pair else 1.4) if max(values) else 1)
        protocol = data["fwd"].get("ulp_protocol") == "unprofiled_baseline_and_perturbation"
        result = ("passed" if data["fwd"].get("ulp_repeatability_pass") else "FAILED") if protocol else "UNMEASURED"
        save(fig, "loss_precision_discriminator.png", f"Unprofiled baseline return control: {result}; full-fp64 equivalence UNMEASURED", "1 scene; context uses 16 GPUs, control uses 1")
    if "on_census" in data and "off_census" in data:
        profiles = [json.loads(Path(data[k]["profile_path"]).read_text())
                    for k in ("on_census", "off_census")]
        ablation = convection_ablation_evidence(data["on_census"], data["off_census"], *profiles)
        (a.out / "convection_ablation.json").write_text(json.dumps(ablation, indent=2))
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, label in zip(axes, ("Total", "ZM-attributed")):
            values = [r["kernel_upper_bound"] if label == "Total" else
                      sum(v["kernels"] for v in r["rows"] if v["component"] == "ZM")
                      for r in (data["on_census"], data["off_census"])]
            ax.bar(["ZM on", "convection off"], values, color=[OKABE_ITO[4], OKABE_ITO[0]])
            ax.set_ylabel("Static kernel calls / loss execution\n(upper bound)")
            ax.set_title(label)
            ax.set_ylim(0, max(values) * 1.15 if max(values) else 1)
            for i, v in enumerate(values):
                ax.text(i, v, f"{v:,}", ha="center", va="bottom")
        save(fig, "convection_static_ablation.png", "Compile-only ablation includes fusion/tree changes; not runtime cost", "2 compiled VG programs")
    fig, ax = plt.subplots(figsize=(8, 4))
    cl = base["resolved_classical"]
    ax.axis("off")
    ax.text(.05, .75, f"Resolved bulk scheme: {cl['surface_bulk']}\n"
            f"ERA5 surface fluxes prescribed: {base['prescribed_surface_fluxes']}\n"
            "Zero surface-attributed kernels does not establish zero surface cost.",
            color=OKABE_ITO[4], transform=ax.transAxes)
    ax.text(.05, .15, "Selector evidence only; component time unit: seconds (UNMEASURED here)", transform=ax.transAxes)
    save(fig, "surface_resolved_configuration.png", "Surface attribution requires the actual resolved forcing path", "1 resolved config")
    decks = Path(__file__).resolve().parents[2] / "config/wb/campaign"
    thin = yaml.safe_load((decks / "spectral_t63_cam6_tier3_v10_thin_proposal.yaml").read_text())
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, year in enumerate(range(2015, 2020)):
        dates = [np.datetime64(f"{y}-01-01") + np.timedelta64(day, "D") for y, day, _ in thin["train_windows"] if y == year]
        day_of_month = [int(str(d)[-2:]) for d in dates]
        ax.plot(range(1, 13), day_of_month, "o-", color=OKABE_ITO[i], label=str(year))
    ax.set_xlabel("Calendar month (1–12)")
    ax.set_ylabel("Proposed initialization day of month (day)")
    ax.set_ylim(0, 29)
    ax.legend(ncol=5)
    save(fig, "thin_staggered_calendar.png", "Reduced-budget training: expected undertraining; evaluation unchanged", "60 proposed windows; no training")
    print("FOLLOWUP_FIGURES_COMPLETE", a.out)


if __name__ == "__main__":
    main()
