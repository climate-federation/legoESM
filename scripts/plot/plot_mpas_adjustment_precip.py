"""#2855: does adjustment-convection (sbm) water leave the MPAS column?

``run <yaml> <out.json>``: run the deck, save area-weighted column water per
species (start and end, from the model state, weights = mesh areaCell).
``plot <before_dir> <after_dir> <png>``: daily column-water change (from the
run's area-weighted p_s, dry mass is held by the fixer), surface precip and
evaporation (precip derived as E - dW/dt: the lane writes no precip
series), and end-state condensate, before vs after on the same axes.
"""
import json
import sys

import numpy as np

from legoesm import constants


def _column_water(d):
    ps = np.asarray(d.state.p_s.data, np.float64)
    area = np.asarray(d.grid.areaCell, np.float64)
    dp = np.asarray(d.sigma.layer_thickness_dp(d.state.p_s.data), np.float64)
    out = {}
    for k, tr in (d.state.tracers or {}).items():
        if k.startswith("q_"):
            w = (np.asarray(tr.data, np.float64) * dp).sum(-1) / constants.g
            out[k] = float((w * area).sum() / area.sum())
    out["p_s"] = float((ps * area).sum() / area.sum())
    return out


def run(yaml_path, out_json):
    from legoesm.config import Config
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.runtime import bootstrap_from_yaml_config

    cfg = Config.from_yaml(yaml_path)
    bootstrap_from_yaml_config(cfg)
    d = ModelDriver(cfg.to_experiment_config())
    d.setup()
    s0 = _column_water(d)
    status = d.run()
    s1 = _column_water(d)
    print("START", s0, "\nEND", s1, "\nSTATUS", status, flush=True)
    with open(out_json, "w") as f:
        json.dump({"start": s0, "end": s1, "status": str(status)}, f, indent=1)


def derived_precip(days, p_s, evap):
    """Mid-interval precip [kg/m^2/s] from the water budget P = E - dW/dt.

    The MPAS lane writes no precip series (NaN).  Dry mass is held by the
    fixer, so the column-water change is dp_s/g (the lane's cell-mean p_s
    [Pa]); E is the daily evaporation [kg/m^2/s].  The lane writes E as
    end-of-interval SNAPSHOTS (energy_flux_interval_mean = 0), so the interval
    value is their trapezoid mean."""
    days, p_s, evap = (np.asarray(x, np.float64) for x in (days, p_s, evap))
    dwdt = np.diff(p_s) / constants.g / (np.diff(days) * 86400.0)
    return 0.5 * (days[1:] + days[:-1]), 0.5 * (evap[1:] + evap[:-1]) - dwdt


def plot(before, after, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = {"before (main)": (before, "#E69F00"), "after (fix)": (after, "#0072B2")}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for lab, (path, c) in arms.items():
        ts = np.load(f"{path}/timeseries.npz")
        pr = json.load(open(f"{path}/column_water.json"))
        days = ts["days"]
        # the lane's p_s series is an UNWEIGHTED cell mean (E is area-weighted);
        # measured on this deck the two p_s means differ by 0.4 Pa in a 120 Pa
        # 20-day change (#2855 issue table), i.e. ~0.002 mm/day of derived
        # precip -- below what the panel resolves.  Relative to its own day-1
        # sample so no area-weighted start value is mixed in.
        ax[0].plot(days, (ts["dry_mass_ps"] - ts["dry_mass_ps"][0]) / constants.g,
                   color=c, label=lab)
        mid, p_derived = derived_precip(days, ts["dry_mass_ps"], ts["evspsbl"])
        ax[1].plot(mid, p_derived * 86400.0, color=c,
                   label=f"{lab}: precip (derived E - dW/dt)")
        ax[1].plot(days, ts["evspsbl"] * 86400.0, color=c, ls="--", label=f"{lab}: evaporation")
        cond = [pr[s].get("q_c", 0.0) + pr[s].get("q_r", 0.0) for s in ("start", "end")]
        ax[2].bar([f"{lab}\nday 0", f"{lab}\nday {days[-1]:.0f}"], cond, color=c)
    ax[0].set(xlabel="day", ylabel="column water change since day 1 [kg/m$^2$]",
              title="total water (cell-mean p_s / g; dry mass held)")
    ax[1].set(xlabel="day", ylabel="[mm/day]", title="global-mean surface fluxes (daily)")
    ax[2].set(ylabel="cloud + rain water [kg/m$^2$]", title="area-weighted condensate (model state)")
    for a in ax[:2]:
        a.legend(fontsize=8)
    ax[2].tick_params(axis="x", labelsize=7)
    fig.suptitle("MPAS ico5 L26 gray + sbm, microphysics none, dt 240 s, "
                 f"{len(days)} daily samples (real model runs, CPU)")
    fig.tight_layout()
    fig.savefig(png, dpi=120)


if __name__ == "__main__":
    {"run": run, "plot": plot}[sys.argv[1]](*sys.argv[2:])
