"""Issue #2866: days of samples behind each CMOR monthly mean in a two-link
restart chain whose first link ends mid-month.

``measure`` runs the chain with whatever ``legoesm`` is importable (synthetic
fields, MPAS clean-completion finalizer) and writes a JSON record of every
written month and its sample count.  ``plot`` draws two such records (before /
after the fix) against the calendar month length.

    python plot_cmor_partial_month_i2866.py measure OUT.json LABEL
    python plot_cmor_partial_month_i2866.py plot BEFORE.json AFTER.json OUT.png
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

_LINK1_END = 50.0     # day 50.0 = 20 February: inside February
_LINK2_END = 59.0     # day 59.0 = 1 March


def _diag(out):
    from legoesm.driver.diagnostics import DiagnosticCollector
    nlev = 4
    return DiagnosticCollector(
        nlev=nlev, sigma_full=np.linspace(0.1, 0.9, nlev),
        dsigma=np.full(nlev, 1.0 / nlev), experiment_id="test",
        cmip_output=True, output_dir=str(out), cmip_resolution_deg=30.0,
        n_days=400)


def _finalize(diag, out, final_day):
    from legoesm.driver.model_driver import ModelDriver
    fake = types.SimpleNamespace(diagnostics=diag, _mpi_rank=None,
                                 _output_dir=out)
    fake._save_cmor_accumulator_sidecar = types.MethodType(
        ModelDriver._save_cmor_accumulator_sidecar, fake)
    ModelDriver._finalize_mpas_cmip(fake, final_day)


def measure(out_json, label):
    import legoesm
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        field = {"tas": np.full((6, 12), 280.0)}
        for link, (d0, d1) in enumerate(((0, _LINK1_END),
                                         (_LINK1_END, _LINK2_END)), 1):
            diag = _diag(out)
            restored = False
            if link == 2:
                restored = diag.load_cmor_accumulators(
                    out / f"cmor_accum_day_{int(_LINK1_END):04d}.npz")
            counts = diag._spatial_monthly._call_counts

            def _rec(data, link=link, restored=restored, counts=counts):
                for m in data["months"]:
                    rows.append({"link": link, "month": m[1],
                                 "samples": int(counts[m]),
                                 "sidecar_restored": bool(restored)})
            diag._write_cmip_data = _rec
            for day in range(int(d0), int(d1)):          # one sample per day
                diag._spatial_monthly.add_2d(day + 1, 0, field)
            diag.save_cmor_accumulators(
                out / f"cmor_accum_day_{int(d1):04d}.npz")  # in-loop ckpt
            _finalize(diag, out, d1)
    sha = subprocess.run(["git", "-C", str(Path(legoesm.__path__[0]).parent),
                          "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    Path(out_json).write_text(json.dumps(
        {"label": label, "legoesm_path": list(legoesm.__path__),
         "git_sha": sha, "rows": rows}, indent=1))
    print(json.dumps(rows))


def plot(before_json, after_json, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    recs = [json.loads(Path(p).read_text()) for p in (before_json, after_json)]
    colours = ("#E69F00", "#0072B2")            # Okabe-Ito orange / blue
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, rec, col in zip(axes, recs, colours):
        rows = rec["rows"]
        x = np.arange(len(rows))
        ax.bar(x, [r["samples"] for r in rows], color=col)
        ax.set_xticks(x, [f"{'JFM'[r['month'] - 1]} (link {r['link']})"
                          for r in rows])
        for xi, r in zip(x, rows):
            cal = (31, 28, 31)[r["month"] - 1]
            ax.hlines(cal, xi - 0.4, xi + 0.4, colors="k", linestyles="--")
            ax.text(xi, r["samples"] + 0.5, str(r["samples"]), ha="center")
        ax.set_title(f"{rec['label']} ({rec['git_sha']})\n"
                     f"{len(rows)} monthly means written", fontsize=10)
        ax.set_xlabel("monthly mean written to the CMOR file")
    axes[0].set_ylabel("days of samples behind the mean [days]")
    axes[0].plot([], [], "k--", label="calendar month length")
    axes[0].legend(loc="lower left")
    fig.suptitle("Issue #2866, synthetic 2-link chain: link 1 days 0-50 "
                 "(ends 20 Feb), link 2 extends to day 59; 1 sample/day")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(out_png)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(sys.argv[2], sys.argv[3])
    else:
        plot(sys.argv[2], sys.argv[3], sys.argv[4])
