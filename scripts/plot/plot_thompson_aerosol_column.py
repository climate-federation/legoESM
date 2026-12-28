#!/usr/bin/env python
"""Supercooled cloud in the single column under different ice-friendly aerosols.

Runs ``microphysics='thompson_aerosol'`` (WRF Thompson, mp_physics=28) in one
SYNTHETIC column, not an observed case: a liquid cloud between 820 and 900 hPa
at -18 to -23 C that a slow ascent keeps condensing.  The curves differ only in
the ice-friendly aerosol number (``nifa_init_scale`` times WRF's default
profile), plus one run with the default aerosols and a seeding layer in the
cloud.  Plots liquid and ice water path against time, thick for the model's
smooth default and thin for WRF's own switches (``smoothing="wrf"``).

WRF's ice nucleation reads at least 0.5 dust particles per cm^3 (DeMott et al.
2010 as coded there), about the default profile aloft: fewer change nothing.

Usage (SLURM batch):
    plot_thompson_aerosol_column.py --out FIGURE.png [--hours 6] [--seeding 5000]
"""

from __future__ import annotations

import argparse

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
from legoesm.atmosphere.physics.combined import PhysicsConfig
from legoesm.atmosphere.physics.microphysics.config import (
    MicrophysicsConfig,
    ThompsonAerosolConfig,
)
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.thermo import saturation_mixing_ratio

NLEV, SIGMA_TOP, DT = 40, 0.6, 60.0           # 10 hPa layers from 1000 to 600 hPa; [s]
P_SFC, T_SFC, T_EXPONENT = 1.0e5, 260.0, 0.19  # [Pa], [K]; T = T_SFC (p / P_SFC)^exponent
CLOUD_TOP, CLOUD_BASE = 8.2e4, 9.0e4          # [Pa]
Q_CLOUD, N_DROPLETS = 1.0e-4, 5.0e7           # [kg/kg], [1/kg]
RH_ABOVE, RH_BELOW = 0.5, 0.8                 # [1] over liquid, outside the cloud
ASCENT = 0.01                                 # [m/s]
LIQUID, ICE = ("q_c", "q_r"), ("q_i", "q_s", "q_g")
SEEDING = dict(nifa_layer_source=5.0e3, nifa_layer_p_top_pa=CLOUD_TOP,
               nifa_layer_p_bottom_pa=CLOUD_BASE)   # [1/(kg s)]


def supercooled_column(config=ThompsonAerosolConfig(), *, ascent=ASCENT):
    """The single-column model of the case, ready to step."""
    sigma = create_sigma_coordinate(NLEV, sigma_top=SIGMA_TOP, dtype=jnp.float64)
    p = sigma.pressure_at_full(jnp.asarray([P_SFC]))[0]
    T = T_SFC * (p / P_SFC) ** T_EXPONENT
    cloud = (p > CLOUD_TOP) & (p < CLOUD_BASE)
    rh = jnp.where(cloud, 1.0, jnp.where(p < CLOUD_TOP, RH_ABOVE, RH_BELOW))
    return SingleColumnModel.create(
        physics_config=PhysicsConfig(microphysics=MicrophysicsConfig(
            scheme="thompson_aerosol", thompson_aerosol=config)),
        nlev=NLEV, dt=DT, sigma_top=SIGMA_TOP, p_s=P_SFC, dtype=jnp.float64, T_profile=T,
        q_v_profile=rh * saturation_mixing_ratio(T, p),
        q_c_profile=jnp.where(cloud, Q_CLOUD, 0.0),
        forcing=SCMForcing(subsidence_w=lambda t: jnp.full(NLEV, ascent)),
        number_profiles={"N_c": N_DROPLETS})


def run(scm, nsteps, *, scan=True):
    """``({name: path [kg/m2] after every step}, final state)``.

    ``scan=False`` steps in Python, for ``jax.grad``: its compiled loop over this
    scheme takes 13 minutes and 45 GB to compile (CPU)."""
    dp = scm.sigma_coord.layer_thickness_dp(scm.state.p_s.data)

    def path(state, names):
        return jnp.sum(sum(state.tracers[n].data for n in names) * dp) / constants.g

    def body(carry, _):
        state, phys, t = carry
        state, new_phys = scm.pure_step(state, phys, t)
        carry = (state, phys if new_phys is None else new_phys, t + scm.dt)
        return carry, {"liquid": path(state, LIQUID), "ice": path(state, ICE)}

    carry = (scm.state, scm.phys_state, scm.t_seconds)
    if scan:
        carry, paths = jax.lax.scan(body, carry, None, length=nsteps)
    else:
        steps = []
        for _ in range(nsteps):
            carry, out = body(carry, None)
            steps.append(out)
        paths = jax.tree.map(lambda *x: jnp.stack(x), *steps)
    return paths, carry[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--seeding", type=float, default=SEEDING["nifa_layer_source"],
                    help="ice nuclei released in the cloud layer [1/(kg s)]")
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nsteps = round(args.hours * 3600.0 / DT)
    hours = np.arange(1, nsteps + 1) * DT / 3600.0
    rate = args.seeding
    total = rate * (CLOUD_BASE - CLOUD_TOP) / constants.g * 3600.0
    # Okabe-Ito
    curves = [(f"{s:g} x WRF default nifa", ThompsonAerosolConfig(nifa_init_scale=s), c, "-")
              for s, c in ((1.0, "#56B4E9"), (10.0, "#0072B2"), (100.0, "#D55E00"))]
    curves.append((f"1 x default + seeding {rate:g} /(kg s) in cloud ({total:.1e} /m$^2$ per hour)",
                   ThompsonAerosolConfig(**{**SEEDING, "nifa_layer_source": rate}), "#E69F00", "--"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for label, config, colour, style in curves:
        for form, width in (("smooth", 2.2), ("wrf", 0.8)):
            paths, _ = run(supercooled_column(config._replace(smoothing=form)), nsteps)
            for ax, name in zip(axes, ("liquid", "ice")):
                ax.plot(hours, np.asarray(paths[name]) * 1e3, style, color=colour, lw=width,
                        label=label if form == "smooth" else None)
            print(f"{label}, {form}: " + "; ".join(
                f"{name} " + " ".join(f"{float(x) * 1e3:.1f}" for x in paths[name][59::60])
                for name in paths) + " g/m2 at the end of each hour")
    for ax, name in zip(axes, ("Liquid", "Ice")):
        ax.set(xlabel="time [h]", ylabel=f"{name} water path [g m$^{{-2}}$]", ylim=(0, None))
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, ncol=4, loc="lower center")
    fig.suptitle("Aerosol-aware Thompson (WRF mp_physics=28), single column, synthetic supercooled "
                 f"cloud, {NLEV} levels, dt = {DT:g} s\nthick: smooth form (default), thin: WRF's own switches",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
