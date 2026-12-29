"""figure.py OUT.png: the arms side by side: errors at the towers (upper row) and events in 1000 land cells (lower row).  Reads out/score.json and out/plate.ARM.json."""
import json, os, sys  # noqa: E401
import numpy as np
import matplotlib; matplotlib.use("Agg")  # noqa: E702
import matplotlib.pyplot as plt  # noqa: E402
D = os.path.dirname(os.path.abspath(__file__)); R = json.load(open(D + "/out/score.json")); PLATE = lambda k: json.load(open(f"{D}/out/plate.{k}.json"))  # noqa: E731
FOREST = ["FI-Hyy", "DE-Tha", "DE-Hai", "BE-Vie", "CH-Dav", "RU-Fyo", "DK-Sor", "CZ-BK1", "NL-Loo", "BE-Bra"]
ARMS = [("A", "production today: one store of snow", "#A6A6A6", ""), ("Bc", "five snow layers (proposed)", "#0072B2", ""), ("Cc", "five layers + CLM5's soil heat", "#E69F00", ""), ("Kc", "five layers + organic soil on production's minerals (needs new code)", "#56B4E9", ""), ("Pc", "five layers, coupling broken on purpose", "#FFFFFF", "////")]
INK, SOFT = "#222222", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E6E6", "grid.linewidth": .8, "axes.axisbelow": True, "axes.titlesize": 9.5, "axes.titlelocation": "left"})
fig, ax = plt.subplots(2, 5, figsize=(14, 7.6)); fig.subplots_adjust(left=.05, right=.99, top=.80, bottom=.10, wspace=.32, hspace=.62)  # noqa: E702


def bars(a, groups, arms, value, fmt):
    w = .8 / len(arms); top = max(v for k, *_ in arms for name in groups if (v := value(k, name)) is not None and np.isfinite(v)) or 1  # noqa: E702
    for i, (k, _, c, h) in enumerate(arms):
        for g, name in enumerate(groups):
            v = value(k, name)
            if v is None or not np.isfinite(v): continue  # noqa: E701
            x = g + (i - (len(arms) - 1) / 2) * w; a.bar(x, v, w * .88, color=c, hatch=h, edgecolor="#D55E00" if h else c, linewidth=.8 if h else 0)  # noqa: E702
            inside = v > .27 * top; a.text(x, .02 * top if inside else v + .02 * top, fmt(v), ha="center", va="bottom", rotation=90, fontsize=7.5, color="white" if inside and c == "#0072B2" else INK)  # noqa: E702
    a.set_xticks(range(len(groups))); a.set_ylim(0, 1.18 * top)  # noqa: E702


T = R["towers"]; four = [x for x in ARMS if x[0] in T]; P = {k: PLATE(k) for k, *_ in four}; sites = list(P["A"])  # noqa: E702
G = next(k for k in P["A"]["FI-Hyy"] if k.startswith("G 0.04")).rsplit(" ", 1)[0]
for a, (v, title) in zip(ax[0], ((G, "Heat flux in the soil at 4 cm, W m$^{-2}$"), ("T5 0.05 m", "Soil temperature at 5 cm, K"), ("H", "Sensible heat flux, W m$^{-2}$"), ("LE", "Latent heat flux, W m$^{-2}$"), ("Rn", "Net radiation, W m$^{-2}$"))):
    if v in ("H", "LE", "Rn"):
        f, o = ([s for s in sites if (s in FOREST) == b and v in T["A"][s]] for b in (True, False)); groups, labels = {"f": f, "o": o}, [f"{len(f)} forests", f"{len(o)} open\nsites"]; get = lambda k, s, g: T[k][s][v]["rmse"]  # noqa: E731,E702
    else:
        f, o = ([s for s in sites if (s in FOREST) == b and f"{v} year" in P["A"][s]] for b in (True, False)); n = [s for s in sites if f"{v} snow" in P["A"][s]]  # noqa: E702
        groups, labels = {"f": f, "o": o, "s": n}, [f"{len(f)} forests", f"{len(o)} open\nsites", f"snow days,\n{len(n)} sites"]; get = lambda k, s, g: P[k][s][f"{v} snow" if g == "s" else f"{v} year"]["rmse"]  # noqa: E731,E702
    bars(a, list(groups), four, lambda k, g: float(np.mean([get(k, s, g) for s in groups[g]])), lambda x: f"{x:.1f}")
    a.set_title(title); a.set_xticklabels(labels)  # noqa: E702
C = R["cells"]; five = [x for x in ARMS if x[0] + ".jan" in C]  # noqa: E702
for a, (v, title) in zip(ax[1], (("top10", "Top soil layer jumps > 10 K"), ("skin5", "Surface jumps > 5 K"), ("flip0.3", "Top layer back and forth > 0.3 K"), ("flip1", "Top layer back and forth > 1 K"), ("fallback", "Canopy solution not converged"))):
    bars(a, ["jan", "jul"], five, lambda k, g: C[f"{k}.{g}"][v], lambda x: f"{x:,.0f}")
    for g, s in enumerate(("jan", "jul")): a.plot([g - .45, g + .45], [1.1 * C[f"A.{s}"][v]] * 2, color=SOFT, lw=1.5, ls=(0, (4, 2.7)))  # noqa: E701
    a.set_title(title); a.set_xticklabels(["January", "July"])  # noqa: E702
ax[0, 0].set_ylabel("rms error of daily means, mean over sites"); ax[1, 0].set_ylabel("events in 10 days")  # noqa: E702
fig.text(.05, .955, "Five snow layers in production's land: half the soil error under snow, about as stable as today", fontsize=13, fontweight="bold")
fig.text(.05, .848, "Flux towers, all of 2005, production's land under the measured weather after five years of spin-up", fontsize=10); fig.text(.05, .435, "1000 land cells, 10 days after 30 days of spin-up, hourly weather of 1979.  Dashed: 10 % more events than production.  No canopy step was rejected", fontsize=10)  # noqa: E702
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="#D55E00" if h else c) for _, _, c, h in five], [n for _, n, _, _ in five], loc="upper left", bbox_to_anchor=(.044, .945), ncol=5, frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.4)
fig.savefig(sys.argv[1], dpi=170)
