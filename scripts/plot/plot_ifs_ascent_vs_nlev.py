"""Issue #2208 re-check: faithful IFS convection (use_ifs_ascent=True) on the
IFS test deep sounding, vs number of levels.  Records KTYPE, top of the
updraught mass flux, and d(sum dT/dt)/d(epsilon_deep) by central FD, then
plots them next to the 2026-09 numbers recorded in the issue.

Usage: python scripts/plot/plot_ifs_ascent_vs_nlev.py OUT_DIR
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection  # noqa: E402
from legoesm.atmosphere.physics.convection.config import BechtoldConfig  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.validate.shared.ifs_column import _DX, _deep_column, _kwargs  # noqa: E402

NLEVS = [30, 32, 40, 60, 90, 137]
# issue #2208 body (2026-09, earlier standalone test-ascent port)
ISSUE = {30: (2, 0.0), 40: (2, 0.0), 60: (1, -7.54), 90: (1, -6.24)}


def _cam_l32_column(ps=101300.0):
    """Same sounding as the test fixture ``_deep_column`` (T0 300 K, q0 17 g/kg,
    dry adiabat below 950 hPa, moist adiabat - 1 K above, 80 % RH, 200 K floor
    above 150 hPa) on the production CAM6 L32 hybrid interfaces."""
    from legoesm import constants
    from legoesm.atmosphere.physics.thermodynamics import compute_moist_adiabat
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.thermo import saturation_specific_humidity
    c = make_cam6_l32_levels()
    ph = (np.asarray(c.A_half) * c.p_ref + np.asarray(c.B_half) * ps)[None, :]
    pf = 0.5 * (ph[:, 1:] + ph[:, :-1])
    p = pf[0]
    T0, q0 = 300.0, 0.017
    rcpl = constants.R_d / constants.c_pd
    Tad = np.asarray(compute_moist_adiabat(jnp.array([T0]), jnp.array(p)[None, :], jnp.array([q0])))[0]
    T = np.where(p > 95000, T0 * (p / ps) ** rcpl, Tad - 1.0)
    T = np.where(p < 15000, np.maximum(T, 200.0), T)
    qs = np.asarray(saturation_specific_humidity(jnp.array(T), jnp.array(p)))
    q = np.minimum(np.where(p > 95000, q0, 0.8 * qs), q0)
    return (jnp.asarray(T[None, :]), jnp.asarray(q[None, :]), jnp.asarray(pf), jnp.asarray(ph))


def probe(nlev, sign=1.0, cam=False):
    col = _cam_l32_column() if cam else _deep_column(nlev=nlev)
    T, q, pf, ph = [a.astype(jnp.float64) for a in col]
    kw = _kwargs(*T.shape)
    kw["shf_w_m2"] = sign * kw["shf_w_m2"]
    kw["lhf_w_m2"] = sign * kw["lhf_w_m2"]
    base = BechtoldConfig(use_ifs_ascent=True, dx_m=_DX)

    def run(eps):
        out, _, _ = bechtold_convection(T, q, pf, ph, config=base._replace(epsilon_deep=eps), **kw)
        return out

    out = run(base.epsilon_deep)
    c = out.ifs_cloudsc_conv
    mfu = np.asarray(c.pmfu)[0]
    up = np.nonzero(mfu > 0)[0]
    # PMFU(JK) sits on half level JK (interface above full level JK): read ph
    ph0 = np.asarray(ph)[0]
    top = float(ph0[up.min()]) / 100.0 if up.size else float("nan")
    # Historical JSON key base_hPa is the PMFU extent base, NOT KCBOT.
    bot = float(ph0[up.max()]) / 100.0 if up.size else float("nan")
    v = base.epsilon_deep
    h = 1e-4 * v
    fd = (float(jnp.sum(run(v + h).dT_dt)) - float(jnp.sum(run(v - h).dT_dt))) / (2 * h)
    return dict(nlev=nlev, cam_l32=cam, sign=sign, ktype=int(np.asarray(c.ktype)[0]),
                ldcum=bool(np.asarray(c.ldcum)[0]), mfu_max=float(mfu.max()),
                sum_dTdt=float(jnp.sum(out.dT_dt)),
                top_hPa=top, base_hPa=bot, d_eps_deep=fd)


def main(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import legoesm
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent).stdout.strip()
    print("legoesm.__path__", list(legoesm.__path__), "sha", sha)
    rows = [probe(n, s) for n in NLEVS for s in (1.0, -1.0)]
    rows += [probe(32, s, cam=True) for s in (1.0, -1.0)]
    for r in rows:
        print(r)
    (out_dir / "ifs_ascent_vs_nlev.json").write_text(json.dumps(dict(sha=sha, rows=rows), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, green = "#0072B2", "#E69F00", "#009E73"
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    main_rows = [r for r in rows if r["sign"] == 1.0 and not r["cam_l32"]]
    rev_rows = [r for r in rows if r["sign"] == -1.0 and not r["cam_l32"]]
    cam_rows = [r for r in rows if r["cam_l32"]]
    ax[0].plot([r["nlev"] for r in main_rows], [r["top_hPa"] for r in main_rows], "o-", c=blue,
               label="uniform sigma, fixture fluxes (downward, -20/-100 W m-2)")
    ax[0].plot([r["nlev"] for r in rev_rows], [r["top_hPa"] for r in rev_rows], "x--", c=green,
               label="uniform sigma, fluxes upward (+20/+100 W m-2)")
    ax[0].plot([32], [cam_rows[1]["top_hPa"]], "D", c=orange, ms=8,
               label=f"CAM6 L32 hybrid (production deck), KTYPE {cam_rows[1]['ktype']}")
    ax[0].vlines([r["nlev"] for r in rev_rows], [r["base_hPa"] for r in rev_rows],
                 [r["top_hPa"] for r in rev_rows], colors=green, lw=6, alpha=0.3,
                 label="mass-flux extent (fluxes upward)")
    ax[0].vlines([33], [cam_rows[1]["base_hPa"]], [cam_rows[1]["top_hPa"]], colors=orange,
                 lw=6, alpha=0.4)
    for r in main_rows:
        ax[0].annotate(f"KTYPE {r['ktype']}", (r["nlev"], r["top_hPa"]), fontsize=8,
                       xytext=(3, 5), textcoords="offset points")
    ax[0].invert_yaxis()
    ax[0].set(xlabel="number of levels", ylabel="updraught mass-flux top, half level (hPa)",
              title="Mass-flux top (KTYPE 1 deep, 2 shallow)")
    ax[0].legend(fontsize=8)
    ax[1].plot([r["nlev"] for r in main_rows], [r["d_eps_deep"] for r in main_rows], "o-", c=blue,
               label="uniform sigma, fixture fluxes (downward)")
    ax[1].plot([r["nlev"] for r in rev_rows], [r["d_eps_deep"] for r in rev_rows], "x--", c=green,
               label="uniform sigma, fluxes upward")
    ax[1].plot([32], [cam_rows[1]["d_eps_deep"]], "D", c=orange, ms=8,
               label="CAM6 L32 hybrid, fluxes upward")
    ax2 = ax[1].twinx()
    ax2.plot(list(ISSUE), [v[1] for v in ISSUE.values()], "s--", c="#CC79A7",
             label="issue body, 2026-09 (older port; right axis, units as recorded)")
    ax2.set_ylabel("issue-recorded sensitivity (units as recorded)", color="#CC79A7")
    ax2.legend(fontsize=8, loc="lower right")
    ax[1].axhline(0, c="k", lw=0.5)
    ax[1].set(xlabel="number of levels", ylabel="d(sum dT/dt)/d(epsilon_deep) (K s-1, main)",
              title="Sensitivity to deep entrainment (central FD)")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"#2208: faithful IFS convection, IFS test deep sounding (synthetic), 1 column per point, x64, main {sha[:10]}")
    fig.tight_layout()
    fig.savefig(out_dir / "ifs_ascent_vs_nlev.png", dpi=120)


def plot_cloud_depth(payload, output):
    """Plot actual classification-stage pressure intervals; JSON from #2208."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = payload["rows"]
    labels = [f"L{r['nlev']}\n{r['grid']}" for r in rows]
    blue, orange, green = "#0072B2", "#E69F00", "#009E73"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for j, stage in enumerate(("trigger", "ascent_exit")):
        ax = axes[j]
        for i, row in enumerate(rows):
            s = row["stages"][stage]
            color = orange if row["stages"]["final"]["ktype"] == 2 else blue
            ax.plot([i, i], [s["base_pa"] / 100, s["top_pa"] / 100],
                    "o-", color=color, lw=4)
            final = row["stages"]["final"]
            ax.annotate(f"{s['depth_pa']/100:.1f} hPa\nKTYPE {s['ktype']}"
                        + (f" → {final['ktype']}" if stage == "ascent_exit" else ""),
                        (i, s["top_pa"] / 100), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(len(rows)), labels, fontsize=8)
        ax.set(xlabel="vertical grid (level count, dimensionless)",
               ylabel="cloud base / top pressure (hPa)",
               title="CUBASEN: initial depth" if j == 0 else "CUASCN: depth before reclassification")
        ax.set_ylim(1100, -150)    # room for the labels above 130 hPa tops
        ax.set_yticks(range(0, 1001, 200))
        ax.margins(x=0.15)
        ax.grid(alpha=0.2)
    if "perturbation" in payload:
        cf = payload["perturbation"]
        baseline = next(r for r in rows if r["nlev"] == 32 and r["grid"] == cf["grid"])
        before, after = baseline["stages"]["final"], cf["stages"]["final"]
        fig.text(0.5, 0.02,
                 f"{cf['grid']} L32, diagnostic threshold only: {baseline['threshold_pa']/100:g} → "
                 f"{cf['threshold_pa']/100:g} hPa; final KTYPE "
                 f"{before['ktype']} → {after['ktype']}", ha="center", color=green)
    fig.suptitle("#2208 synthetic deep sounding | one column/case, one 112.5 s call\n"
                 f"x64 + fp64 policy | git {payload['sha'][:10]} | "
                 "depth split 200 hPa (base − top)\n"
                 "blue: ends deep (KTYPE 1), orange: ends shallow (KTYPE 2)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_updraught_top(out_dir, output):
    """Where the updraught ends (#2208): the synthetic sounding against level count
    and level by level, and the ERA5 columns on several grids.  Reads what
    scripts/validate/ifs_updraught_top_2208.py wrote into ``out_dir``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    levels = json.loads((out_dir / "levels.json").read_text())
    rows = json.loads((out_dir / "openifs.json").read_text())["rows"]
    report = json.loads((out_dir / "report.json").read_text())
    blue, orange, green, grey = "#0072B2", "#E69F00", "#009E73", "0.55"
    types = ((1, blue, "deep"), (2, orange, "shallow"), (3, green, "mid-level"))
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    # a, b: OpenIFS itself on the synthetic sounding, against level count
    n = [r["nlev"] for r in rows]
    top, heat = axes[0, 0], axes[0, 1]
    top.plot(n, [np.nan if r["trigger_top"] is None else r["trigger_top"] for r in rows], "-",
             c=grey, lw=1.2, label="top of the trigger's test parcel")
    heat.plot(n, [r["heating_w_m2"] for r in rows], "-", c=grey, lw=0.8)
    for t, color, label in types:
        sub = [r for r in rows if r["type"] == t]
        for ax, key in ((top, "top"), (heat, "heating_w_m2")):
            ax.plot([r["nlev"] for r in sub], [r[key] for r in sub], "o", c=color, ms=5,
                    label=f"updraught, final type {label}")
    port = [(int(k.split("L")[-1]), v["scaled"]["smooth default"]) for k, v in
            levels["grids"].items() if k.startswith("sigma")]
    heat.plot([k for k, _ in port], [v["heating_w_m2"] for _, v in port], "D", c="k", mfc="w",
              ms=7, label="port at the deck's defaults")
    top.set(xlabel="number of levels (uniform sigma)", ylabel="pressure (hPa)",
            title="a. Synthetic sounding, OpenIFS itself: cloud top")
    top.invert_yaxis()
    heat.set(xlabel="number of levels (uniform sigma)", ylabel="column heating (W m$^{-2}$)",
             yscale="log", title="b. The same columns: heating")
    top.legend(fontsize=8, loc="center right")
    heat.legend(fontsize=8, loc="lower right")

    # c: buoyancy level by level
    ax = axes[0, 2]
    for name, color in (("sigma L60", blue), ("CAM L32", orange)):
        lev = levels["grids"][name]["levels"]["as is"]
        up = [r for r in lev if "buoy_k" in r]
        ax.plot([r["trigger_buoy_k"] for r in lev], [r["p_hpa"] for r in lev], "s--", c=color,
                mfc="w", label=f"{name}: test parcel")
        ax.plot([r["buoy_k"] for r in up], [r["p_hpa"] for r in up], "o-", c=color,
                label=f"{name}: updraught")
        ax.annotate("updraught ends", (up[-1]["buoy_k"], up[-1]["p_hpa"]), fontsize=8,
                    xytext=(0, 7), textcoords="offset points", ha="center")
    ax.margins(x=0.12, y=0.1)
    ax.axvline(0, c="k", lw=0.6)
    ax.set(xlabel="buoyancy (K, virtual temperature)", ylabel="pressure (hPa)",
           title="c. Buoyancy up to the end of the updraught")
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc="center right")

    # d to f: ERA5 columns, the port at the deck's defaults
    grids = sorted(report["grids"], key=lambda g: (report["nlev"][g], g))
    x = np.arange(len(grids))
    names = [g.replace("CAM L32 x", "CAM L32\nsplit x") for g in grids]
    get = lambda key: [report["grids"][g]["default"][key] for g in grids]
    share = np.array(get("types")) * 100.0 / sum(get("types")[0])
    ncol, base, ax = sum(get("types")[0]), np.zeros(len(grids)), axes[1, 0]
    for t, color, label in types:
        ax.bar(x, share[:, t], 0.7, bottom=base, color=color, edgecolor="w", lw=1.5, label=label)
        base += share[:, t]
    ax.plot(x, np.array(get("trigger_types"))[:, 1] * 100.0 / ncol, "kD", ms=6,
            label="deep at the trigger")
    deep = np.array(get("deep_in_both")) / get("types")[grids.index("L137")][1] * 100.0
    for k in range(len(grids)):
        ax.annotate(f"{deep[k]:.0f}%", (x[k], base[k]), xytext=(0, 4), fontsize=9,
                    textcoords="offset points", ha="center")
    ax.set(ylabel="share of columns (%)", ylim=(0, 80), title="d. ERA5 columns: type",
           xlabel="above the bars: share of the columns deep on L137 that are deep here")
    ax.legend(fontsize=8, ncol=2, loc="upper left")

    ax = axes[1, 1]
    q = np.array([v or [np.nan] * 3 for v in get("top_minus_reference_hpa")])
    ax.axhline(0, c="k", lw=0.6)
    ax.vlines(x, q[:, 0], q[:, 2], color=blue, lw=6, alpha=0.35, label="middle half")
    ax.plot(x, q[:, 1], "o", c=blue, ms=8, label="median")
    ax.set(ylabel="cloud top minus L137 (hPa; positive: lower cloud)",
           title="e. ERA5 columns deep on both grids: cloud top")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    ax.plot(x, get("heating_w_m2"), "o", c=blue, ms=8, label="mean of all columns")
    other = np.array(grids) != "L137"
    ax.plot(x[other], np.array(get("heating_rms_difference_w_m2"))[other], "s", c=orange, ms=8,
            label="rms difference from L137, column by column")
    ax.set(ylabel="column heating (W m$^{-2}$)", ylim=(0, None), title="f. ERA5 columns: heating")
    ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xticks(x, names, fontsize=8)
        ax.margins(x=0.08)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("#2208: IFS convection, where the updraught ends.  a, b: OpenIFS 8f6f722 on the "
                 "synthetic sounding, exact switches; c: port, exact switches (identical);\n"
                 f"d to f: port at the deck's defaults, {ncol} ERA5 columns 60S to 60N, "
                 + ", ".join(report["hours"]) + " UTC, one call of 112.5 s each | git "
                 + levels["provenance"]["sha"][:10], fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "--updraught-top":
        plot_updraught_top(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--cloud-depth":
        plot_cloud_depth(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
    else:
        main(sys.argv[1])
