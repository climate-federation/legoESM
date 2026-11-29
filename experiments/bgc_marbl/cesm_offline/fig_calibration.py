"""Calibration figures: bias and RMSE of the control and of the ensemble fits against observations.

On Levante (reads the ensemble results, the two fits and, when they exist, the confirmation runs):
    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/fig_calibration.py --name ens1
Anywhere, from the log of the fit job alone:
    python fig_calibration.py --log jaxensfit_29201303.log --out .

Writes fig_calibration_bias.png/.pdf, fig_calibration_rmse.png/.pdf and fig_calibration_table.csv.
Values of a fit are the emulator's prediction (open symbols) until a model run at the fitted
parameters has been scored with 'ensemble.py confirm' (filled symbols).
"""
import argparse
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))
BANDS = [("Southern Ocean  (<50S)", "S. Ocean"), ("S subtrop gyre  (40-15S)", "S gyre"), ("equatorial      (5S-5N)", "Equator"),
         ("N subtrop gyre  (15-40N)", "N gyre"), ("subpolar N      (>45N)", "Subpolar N")]
SURF = [("chl", "Chlorophyll", "mg m$^{-3}$"), ("NO3", "Nitrate", "mmol m$^{-3}$"), ("PO4", "Phosphate", "mmol m$^{-3}$"),
        ("SiO3", "Silicate", "mmol m$^{-3}$"), ("O2", "Oxygen", "mmol m$^{-3}$")]
LAYERS = ["100-200 m", "200-500 m", "500-1000 m", "1000-2000 m"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
SERIES = [("control", "Control (CESM2 parameters)", "#52514e", "o"),
          ("surface", "Fit to surface data", "#2a78d6", "D"),
          ("all", "Fit to surface and interior data", "#eb6834", "^")]
from matplotlib import font_manager  # noqa: E402
_HAVE = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in _HAVE), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.labelcolor": INK})


def norm(k):
    return re.sub(r"\s+", " ", k.replace("::", " ")).strip()


def from_log(path):
    """{'obs','sigma','control': {key: value}, 'fit': {'all'|'surface': {key: value}}, 'run': {}} from the log of the fit job."""
    row = re.compile(r"^(.*?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)(\s+\(not fitted\))?\s*$")
    d = dict(obs={}, sigma={}, control={}, fit={"all": {}, "surface": {}}, run={})
    which, table = None, False
    for line in open(path):
        line = re.sub(r"^\s*\d+\t", "", line.rstrip("\n"))               # tolerate a line-numbered paste
        if line.startswith("targets:"):
            which, table = ("all" if "interior" in line else "surface"), False
        elif line.startswith("quantity, band"):
            table = True
        elif table:
            m = row.match(line)
            if not m:
                table = False
                continue
            k = norm(m.group(1))
            o, c, f, s = (float(m.group(i)) for i in (2, 3, 4, 5))
            d["obs"][k], d["sigma"][k] = o, s
            d["fit"][which][k] = f
            if which == "all" or k not in d["control"]:
                d["control"][k] = c
    return d


def add_confirm_log(d, path):
    """Add the model runs printed by 'ensemble.py confirm' (one or several blocks in one text file) to d."""
    row = re.compile(r"^(.*?)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-|-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+([+-]\d+\.\d+)(\s+\(.*\))?\s*$")
    which, table = None, False
    for line in open(path):
        line = re.sub(r"^\s*\d+\t", "", line.rstrip("\n"))
        if line.startswith("confirmation of "):
            which, table = ("surface" if "_surface.json" in line else "all"), False
            d["run"].setdefault(which, {})
        elif line.startswith("quantity, band") and "model run" in line:
            table = True
        elif table and which:
            m = row.match(line)
            if not m:
                table = False
                continue
            k = norm(m.group(1))
            d["obs"][k], d["sigma"][k] = float(m.group(2)), float(m.group(6))
            d["control"][k] = float(m.group(3))                     # the control run itself (member m00)
            d["run"][which][k] = float(m.group(5))
            if m.group(4) != "-":
                d["fit"].setdefault(which, {})[k] = float(m.group(4))
    return d


def from_files(name):
    z = np.load(os.path.join(OUT, "ens", name, "results.npz"))
    keys = [norm(str(k)) for k in z["keys"]] + [norm(str(k)) for k in z["keys_int"]]
    obs, sig = np.concatenate([z["obs"], z["obs_int"]]), np.concatenate([z["sigma"], z["sigma_int"]])
    ctrl = np.concatenate([z["Y"][0], z["Y_int"][0]])
    d = dict(obs=dict(zip(keys, obs)), sigma=dict(zip(keys, sig)), control=dict(zip(keys, ctrl)), fit={}, run={})
    for which, sfx in (("all", ""), ("surface", "_surface")):
        p = os.path.join(OUT, f"calibration_1deg_{name}{sfx}.json")
        if os.path.exists(p):
            f = json.load(open(p))
            d["fit"][which] = {norm(k): v for k, v in zip(f["keys"], f["fitted"])}
        p = os.path.join(OUT, f"confirm_1deg_{name}_fit_{which}.json")
        if os.path.exists(p):
            c = json.load(open(p))
            d["run"][which] = {norm(k): v for k, v in zip(c["keys"], c["model"])}
            print(f"model run at the parameters of the '{which}' fit: {p}")
    return d


def value(d, series, key):
    """(value, is it a model run) of one series for one quantity, or (None, False)."""
    if series == "control":
        return d["control"].get(key), True
    if key in d["run"].get(series, {}):
        return d["run"][series][key], True
    return d["fit"].get(series, {}).get(key), False


def groups():
    surf = [(lab, unit, [(norm(f"{v} {b}"), short) for b, short in BANDS]) for v, lab, unit in SURF]
    o2 = [(lay.replace("-", "–").replace("1000", "1,000").replace("2000", "2,000"), "mmol m$^{-3}$", [(norm(f"O2 {lay} {b}"), short) for b, short in BANDS]) for lay in LAYERS]
    no3 = [(lay.replace("-", "–").replace("1000", "1,000").replace("2000", "2,000"), "mmol m$^{-3}$", [(norm(f"NO3 {lay} {b}"), short) for b, short in BANDS]) for lay in LAYERS]
    return [("a", "Surface", surf), ("b", "Interior oxygen", o2), ("c", "Interior nitrate", no3)]


def fig_bias(d, out):
    fig, axes = plt.subplots(1, 3, figsize=(180 / 25.4, 150 / 25.4), gridspec_kw=dict(wspace=0.42, left=0.085, right=0.985, top=0.9, bottom=0.075))
    handles = {}
    for ax, (letter, title, grp) in zip(axes, groups()):
        y, ticks, labels, heads, xs = 0.0, [], [], [], []
        for gname, _, rows in grp:
            ticks.append(y); labels.append(gname); heads.append(len(ticks) - 1); y += 1
            for key, short in rows:
                if key in d["obs"]:
                    for off, (sid, slabel, col, mk) in zip((0.0, 0.0, 0.0), SERIES):
                        v, real = value(d, sid, key)
                        if v is None:
                            continue
                        x = (v - d["obs"][key]) / d["sigma"][key]
                        xs.append(x)
                        h = ax.plot(x, y, mk, ms=4.6 if mk != "D" else 4.0, mfc=col if real else "white", mec=col, mew=1.0,
                                    zorder=3 if sid != "control" else 4, clip_on=False)[0]
                        handles[(sid, real)] = (h, slabel + ("" if real or sid == "control" else ", emulator prediction")
                                                + (", model run" if real and sid != "control" else ""))
                ax.axhline(y, color=GRID, lw=0.4, zorder=0)
                ticks.append(y); labels.append(short); y += 1
            y += 0.35
        lo, hi = np.floor(min(xs + [-3]) - 0.5), np.ceil(max(xs + [3]) + 0.5)
        ax.axvspan(-1, 1, color="#eeeeea", zorder=0, lw=0)
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(y - 0.6, -0.9)
        ax.set_yticks(ticks); ax.set_yticklabels(labels)
        for i, t in enumerate(ax.get_yticklabels()):
            if i in heads:
                t.set_fontweight("bold"); t.set_color(INK)
        ax.tick_params(axis="y", length=0, pad=2); ax.tick_params(axis="x", length=2.5)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("model minus observed, in tolerances")
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=8, fontweight="bold", pad=5)
    order = [k for sid, *_ in SERIES for k in ((sid, True), (sid, False)) if k in handles]
    fig.legend([handles[k][0] for k in order], [handles[k][1] for k in order], loc="upper center", ncol=len(order), frameon=False,
               fontsize=7, handletextpad=0.3, columnspacing=1.6, bbox_to_anchor=(0.53, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_calibration_bias.{ext}"), dpi=600)
    plt.close(fig)


def rmse_table(d):
    """rows: (group label, number of quantities, {series: (rmse in tolerances, rmse in units, mean bias in units, model run?)}, unit)"""
    sets = [(f"{lab}, surface", unit, [norm(f"{v} {b}") for b, _ in BANDS]) for v, lab, unit in SURF]
    sets += [("Oxygen, 100–2,000 m", "mmol m$^{-3}$", [norm(f"O2 {lay} {b}") for lay in LAYERS for b, _ in BANDS]),
             ("Nitrate, 100–2,000 m", "mmol m$^{-3}$", [norm(f"NO3 {lay} {b}") for lay in LAYERS for b, _ in BANDS])]
    rows = []
    for label, unit, keys in sets:
        keys = [k for k in keys if k in d["obs"]]
        res = {}
        for sid, *_ in SERIES:
            vals = [value(d, sid, k) for k in keys]
            if not keys or any(v is None for v, _ in vals):
                continue
            e = np.array([v - d["obs"][k] for (v, _), k in zip(vals, keys)])
            s = np.array([d["sigma"][k] for k in keys])
            res[sid] = (float(np.sqrt(np.mean((e / s) ** 2))), float(np.sqrt(np.mean(e ** 2))), float(e.mean()), all(r for _, r in vals))
        rows.append((label, len(keys), res, unit))
    return rows


def fig_rmse(d, out):
    rows = rmse_table(d)
    n = len(rows)
    fig = plt.figure(figsize=(180 / 25.4, 118 / 25.4))
    L, R = 0.065, 0.925
    ax = fig.add_axes([L, 0.52, R - L, 0.36])
    w, handles = 0.26, {}

    def name(sid, slabel, real):
        return slabel + ("" if real or sid == "control" else ", emulator prediction") + (", model run" if real and sid != "control" else "")

    for i, (label, nq, res, unit) in enumerate(rows):
        for j, (sid, slabel, col, mk) in enumerate(SERIES):
            if sid not in res:
                continue
            r, _, _, real = res[sid]
            h = ax.bar(i + (j - 1) * w, r, w * 0.9, color=col if real else "white", edgecolor=col, lw=1.0, zorder=3)
            handles[(sid, real)] = (h, name(sid, slabel, real))
            ax.text(i + (j - 1) * w, r + 0.1, f"{r:.1f}", ha="center", va="bottom", fontsize=6.4, color=INK, zorder=5,
                    bbox=dict(fc="white", ec="none", pad=0.4))
    ax.axhline(1, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.annotate("tolerance", xy=(1.005, 1), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=6.4, color=MUTED)
    ax.set_xlim(-0.5, n - 0.5); ax.set_xticks([])
    ax.set_ylabel("RMSE in tolerances")
    ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(a) RMSE against observations, relative to the tolerance of each quantity", loc="left", fontsize=8, fontweight="bold", pad=5)
    fig.text(L, 0.425, "(b) RMSE in the units of each quantity", fontsize=8, fontweight="bold", ha="left", va="center")
    cell = (R - L) / n
    for i, (label, nq, res, unit) in enumerate(rows):
        a2 = fig.add_axes([L + i * cell + 0.012, 0.13, cell - 0.024, 0.24])
        top = max([v[1] for v in res.values()] + [1e-9])
        for j, (sid, slabel, col, mk) in enumerate(SERIES):
            if sid not in res:
                continue
            _, ru, _, real = res[sid]
            a2.bar(j, ru, 0.8, color=col if real else "white", edgecolor=col, lw=1.0, zorder=3)
            a2.text(j, ru + 0.03 * top, f"{ru:.2f}" if top < 1 else f"{ru:.1f}", ha="center", va="bottom", fontsize=6.4, color=INK)
        a2.set_xlim(-0.6, 2.6); a2.set_ylim(0, top * 1.3)
        a2.set_xticks([]); a2.set_yticks([])
        for sp in ("top", "right", "left"):
            a2.spines[sp].set_visible(False)
        a2.text(0.0, 1.0, unit, transform=a2.transAxes, ha="left", va="top", fontsize=6.4, color=MUTED)
        a2.set_xlabel(label.replace(", ", chr(10)), labelpad=4)
    order = [k for sid, *_ in SERIES for k in ((sid, True), (sid, False)) if k in handles]
    fig.legend([handles[k][0] for k in order], [handles[k][1] for k in order], loc="upper center", ncol=len(order), frameon=False,
               fontsize=7, handlelength=1.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_calibration_rmse.{ext}"), dpi=600)
    plt.close(fig)
    lines = ["quantity,regions,unit,series,model_run,rmse_in_tolerances,rmse,mean_bias"]
    print(f"\n{'quantity':<26s}{'series':<36s}{'RMSE/tol':>9s}{'RMSE':>9s}{'bias':>9s}")
    for label, n, res, unit in rows:
        for sid, slabel, *_ in SERIES:
            if sid in res:
                r, ru, b, real = res[sid]
                u = unit.replace("$^{-3}$", "-3")
                print(f"{label:<26s}{slabel + ('' if real else ' (emulator)'):<36s}{r:>9.2f}{ru:>9.3f}{b:>+9.3f}  {u}")
                lines.append(f"\"{label}\",{n},{u},{slabel},{int(real)},{r:.3f},{ru:.4f},{b:.4f}")
    open(os.path.join(out, "fig_calibration_table.csv"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ens1")
    ap.add_argument("--log", default="", help="log of the fit job; without it the files in the output folder are read")
    ap.add_argument("--out", default="", help="folder for the figures (default: the output folder)")
    ap.add_argument("--confirm-log", default="", help="text with the tables printed by 'ensemble.py confirm'")
    a = ap.parse_args()
    if a.log:
        d = from_log(a.log)
    elif a.confirm_log:
        d = dict(obs={}, sigma={}, control={}, fit={}, run={})
    else:
        d = from_files(a.name)
    if a.confirm_log:
        add_confirm_log(d, a.confirm_log)
    out = a.out or OUT
    os.makedirs(out, exist_ok=True)
    print(f"{len(d['obs'])} observed quantities; fits: {[k for k, v in d['fit'].items() if v]}; model runs: {list(d['run'])}")
    fig_bias(d, out)
    fig_rmse(d, out)
    print(f"wrote {os.path.join(out, 'fig_calibration_bias.png')}\nwrote {os.path.join(out, 'fig_calibration_rmse.png')}\n"
          f"wrote {os.path.join(out, 'fig_calibration_table.csv')}")


if __name__ == "__main__":
    main()
