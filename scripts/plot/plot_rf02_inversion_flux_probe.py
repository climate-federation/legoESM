"""RF02 LES probe (#2698): inversion theta_l / q_t flux, LWP and cloud cover per arm.

Reads each arm's ``run_dycoms_les.py --budget`` output (``<out>/budget/*.npz``) and
its SLURM log (LWP / cloud-cover lines), and plots them on shared axes. The
turbulent flux at z_i comes from the dynamics-operator budget (see
:func:`inversion_fluxes`), z_i = top of planar-mean q_t >= 8 g/kg. SAM points are the values quoted in the issue table (not re-run).

Usage: plot_rf02_inversion_flux_probe.py OUT.png label=out_dir:log ...
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants  # noqa: E402

QT_INV = 8.0e-3
OKABE = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2", "#CC79A7"]
# Issue #2698 table (SAM 6.11.8): hour-midpoint -> value.
SAM_FLUX_THL = {0.5: -43.0, 1.5: -47.0, 3.0: -48.0}
SAM_FLUX_QT = {0.5: 57.0, 1.5: 61.0, 3.0: 64.0}
SAM_LWP = {1.0: 114.0, 2.0: 100.0, 4.0: 85.0}


def inversion_fluxes(out_dir):
    """Turbulent flux at z_i per budget interval, [W/m2].

    The spectral core is Boussinesq: d(phi)/dt|_dyn = -d(w'phi')/dz with no density
    weight, so the KINEMATIC flux is F_sfc - sum(dyn * dz) up to the face above z_i
    (z_i from the interval-mean q_t profile, prev frame and this one averaged), then
    converted with the local rho*c_pd*Pi (theta_l) or rho*L_v (q_t) at that face.
    This is an EFFECTIVE (budget-residual) flux: the dynamics operator also holds
    the advective free-stream correction phi*div_fv(u), which is not a flux."""
    rows, prev_qt = [], None
    for f in sorted(Path(out_dir, "budget").glob("budget_*.npz")):
        b = np.load(f)
        z, rho, exn = b["z"], b["rho"], b["exner"]
        dz = z[1] - z[0]
        qt = b["q_t"] if prev_qt is None else 0.5 * (b["q_t"] + prev_qt)
        prev_qt = b["q_t"]
        k = np.nonzero(qt >= QT_INV)[0][-1]
        kf = min(k + 1, z.size - 1)                   # face above z_i cell (centre avg)
        rf, ef = 0.5 * (rho[k] + rho[kf]), 0.5 * (exn[k] + exn[kf])
        dyn = b["tendency"][0]                        # (2 vars, nz), per second
        f_th = float(b["sfc_theta_flux"]) - np.sum(dyn[0][: k + 1]) * dz
        f_qt = float(b["sfc_qv_flux"]) - np.sum(dyn[1][: k + 1]) * dz
        rows.append((float(b["t0_hours"]), float(b["t1_hours"]),
                     f_th * rf * constants.c_pd * ef, f_qt * rf * constants.L_v))  # latent-ok: follow-up: evaluate L(T) in plot_rf02_inversion_flux_probe
    return np.array(rows)


def log_series(log):
    pat = re.compile(r"\s+\d+\s+([\d.]+)h .*cc=([\d.]+) LWP=\s*([\d.]+)")
    out = [tuple(map(float, m.groups())) for m in map(pat.match, open(log)) if m]
    return np.array(out)


def main():
    png = sys.argv[1]
    arms = [a.split("=", 1) for a in sys.argv[2:]]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    for i, (lab, spec) in enumerate(arms):
        out_dir, log = spec.split(":")
        c = OKABE[i % len(OKABE)]
        fl = inversion_fluxes(out_dir)
        h1 = fl[:, 1] <= 1.0 + 1e-9
        h2 = (~h1) & (fl[:, 1] <= 2.0 + 1e-9)
        print(f"{lab}: 0-1 h mean theta_l flux {fl[h1, 2].mean():.1f} W/m2, "
              f"q_t flux {fl[h1, 3].mean():.1f} W/m2; 1-2 h "
              f"{fl[h2, 2].mean():.1f} / {fl[h2, 3].mean():.1f} W/m2")
        edges = np.append(fl[:, 0], fl[-1, 1])
        ax[0, 0].stairs(fl[:, 2], edges, color=c, label=lab)
        ax[0, 1].stairs(fl[:, 3], edges, color=c, label=lab)
        s = log_series(log)
        ax[1, 0].plot(s[:, 0], s[:, 2], color=c, label=lab)
        ax[1, 1].plot(s[:, 0], s[:, 1], color=c, label=lab)
        print(f"{lab}: LWP at end {s[-1, 2]:.1f} g/m2 cc {s[-1, 1]:.2f} (t={s[-1, 0]:.2f} h)")
    for d, a in ((SAM_FLUX_THL, ax[0, 0]), (SAM_FLUX_QT, ax[0, 1]), (SAM_LWP, ax[1, 0])):
        a.plot(list(d), list(d.values()), "s", color=OKABE[6], label="SAM (issue table)")
    ax[1, 1].plot([1, 2], [1, 1], "s", color=OKABE[6], label="SAM (issue table)")
    ax[0, 0].set(ylabel="budget-derived theta_l flux at z_i [W/m2]\n(neg = down)", xlabel="time [h]")
    ax[0, 1].set(ylabel="budget-derived q_t flux at z_i [W/m2]", xlabel="time [h]")
    ax[1, 0].set(ylabel="LWP [g/m2]", xlabel="time [h]")
    ax[1, 1].set(ylabel="cloud cover [-]", xlabel="time [h]")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    for a in ax.flat:
        a.set_xlim(0.0, 2.1)
    fig.suptitle("DYCOMS-II RF02 spectral LES 96x96x192, 0-2 h, 15-min budget intervals "
                 "(1 run per arm, simulated; SAM points beyond 2 h clipped)")
    fig.tight_layout()
    fig.savefig(png, dpi=120)


if __name__ == "__main__":
    main()
