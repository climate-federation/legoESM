#!/usr/bin/env python
"""Water added by the post-microphysics positivity step of the RICO / DYCOMS
LES runners: old plain clip vs the column-conserving borrow (#2786).

Runs a runner's own ``main`` with its ``conserving_positive`` wrapped so every
call records the domain-mean water it ADDS (``sum(rho*dz*(q_out - q_in))`` over
vapour and declared condensate mass (including optional hail), divided by
the number of columns) [kg/m2]. Arm ``clip``
substitutes the removed plain clip; arm ``borrow`` is the runner as shipped.

    python scripts/plot/plot_les_positivity_water_budget.py \
        --case rico --nx 32 --hours 1 --out results/les_positivity
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

_RUN = Path(__file__).resolve().parents[1] / "run"
_RUNNERS = {"bomex": _RUN / "run_bomex_les.py", "rico": _RUN / "run_rico_les.py", "dycoms": _RUN / "run_dycoms_les.py"}
_OKABE = {"clip": "#D55E00", "borrow": "#0072B2"}


def run_arm(case, arm, argv, inject_negative=0.0):
    """Run ``case``'s runner main with ``argv``; return per call
    ``(added, clip_would_add)`` domain-mean water [kg/m2], the number of
    (column, species) pairs with a negative column total, and the largest
    single-column water addition [kg/m2], the domain-mean column water
    before the step [kg/m2], the largest |column-water change| over (column,
    columns [kg/m2], the smallest water value left [kg/kg], largest relative
    column frozen-MSE residual, and largest theta change [K]; shape (n_calls, 9).

    ``inject_negative`` [kg/kg] (tests only): before every positivity call the
    vapour of one surface cell is set to ``-inject_negative`` (its column stays
    vapour-positive), and its entire cloud-liquid column is made negative,
    so both the borrow and the vapour/latent-heat payment are exercised."""
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics.config import condensate_mass_slots
    from legoesm.core.tracers import option_tracer_slots
    import jax
    import jax.numpy as jnp

    spec = importlib.util.spec_from_file_location(f"_les_{case}_{arm}", _RUNNERS[case])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shipped = mod.conserving_positive
    rec = []

    def wrapped(tracers, rho_c, dz, n_water=6, *, theta, exner,
                microphysics_config=None, mass_slots=None):
        if inject_negative:
            tracers = tracers.at[0, 0, 0, 0].set(-inject_negative)
            tracers = tracers.at[0, 0, :, 1].set(-inject_negative)
        theta_before = theta
        diagnostic_slots = mass_slots
        if diagnostic_slots is None and microphysics_config is not None:
            diagnostic_slots = condensate_mass_slots(microphysics_config.scheme)
        water_slots = (list(range(n_water)) if diagnostic_slots is None else
                       [k for k in (0,) + tuple(diagnostic_slots) if k < n_water])
        options = {} if microphysics_config is None else option_tracer_slots(microphysics_config)
        if "q_h" in options:
            water_slots.append(options["q_h"])
        frozen_slots = [k for k in water_slots if k >= 3]
        q = tracers[..., water_slots]
        w = (rho_c * dz)[None, None, :, None]
        if arm == "clip":
            out = jnp.clip(tracers, 0.0, None)
            created = jnp.sum(jnp.clip(-q, 0.0, None) * w)
        elif arm == "borrow":
            out, created, theta = shipped(
                tracers, rho_c, dz, n_water, theta=theta, exner=exner,
                microphysics_config=microphysics_config, mass_slots=mass_slots)
        else:
            raise ValueError(f"unknown arm {arm!r}")
        ncol = tracers.shape[0] * tracers.shape[1]
        col_added = jnp.sum((out[..., water_slots] - q) * w, axis=2)
        added = jnp.sum(col_added) / ncol
        # Count species totals requiring payment, and retain the largest
        # residual summed across all water species in a single column.
        neg_total = jnp.sum(q * w, axis=2) < 0
        n_neg = jnp.sum(neg_total)
        # Per-column water closure and frozen moist energy closure, including
        # the vapour/condensate transfer and the returned theta correction.
        worst_pair = jnp.max(jnp.abs(jnp.sum(col_added, axis=-1)))
        def energy(q, th):
            return jnp.sum((constants.c_pd * th * exner + constants.L_v * q[..., 0]  # latent-ok: reference energy definition
                            - constants.L_f * jnp.sum(q[..., frozen_slots], axis=-1))  # latent-ok: reference energy definition
                           * (rho_c * dz), axis=-1)
        e0 = energy(tracers, theta_before)
        e1 = energy(out, theta)
        energy_error = jnp.max(jnp.abs((e1 - e0) / e0))
        jax.debug.callback(
            lambda *v: rec.append(tuple(float(x) for x in v)),
            added, created / ncol, n_neg, jnp.max(jnp.sum(col_added, axis=-1)),
            jnp.sum(q * w) / ncol, worst_pair, jnp.min(out[..., water_slots]),
            energy_error, jnp.max(jnp.abs(theta - theta_before)))
        return out, created, theta

    mod.conserving_positive = wrapped
    old = sys.argv
    sys.argv = [str(_RUNNERS[case]), *argv]
    try:
        rc = mod.main()
    finally:
        sys.argv = old
    if rc not in (0, None):
        raise RuntimeError(f"{case} {arm}: runner returned {rc}")
    jax.effects_barrier()
    return np.asarray(rec, dtype=np.float64).reshape(-1, 9)


def plot_closure_log(log, out):
    """Plot synthetic budget tests and the analytic unpaid-floor baseline."""
    import re
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = re.findall(r"(legacy_)?species=(\d) water_relative=([\deE.+-]+) energy_relative=([\deE.+-]+)",
                         log.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col, label in zip(axes, (2, 3), ("Water", "Frozen moist energy")):
        for legacy, name, color in ((True, "Unpaid floor (analytic)", "#D55E00"),
                                     (False, "Vapour payment (measured)", "#0072B2")):
            rows = [r for r in records if bool(r[0]) == legacy]
            if len(rows) != 5:
                raise ValueError("need all five species closure results")
            ax.semilogy([int(r[1]) for r in rows],
                        [max(float(r[col]), 1e-18) for r in rows], "o-", label=name, color=color)
        ax.set_xticks(range(1, 6), ["cloud", "rain", "ice", "snow", "graupel"])
        ax.set_ylabel("Relative column budget error [1]")
        ax.set_title(label)
        ax.set_xlabel("Species with negative column total")
        ax.legend(fontsize=8)
    fig.suptitle("LES positivity: synthetic instantaneous repair, 10 columns, x64\n"
                 "Each case also has a second liquid/ice deficit; exact zero plotted at 1e-18", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "b6_closure.png", dpi=140)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=sorted(_RUNNERS), action="append")
    p.add_argument("--nx", type=int, default=32)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--closure-log", type=Path)
    a = p.parse_args()
    if a.closure_log:
        plot_closure_log(a.closure_log, a.out)
        return 0
    if not a.case:
        p.error("--case or --closure-log is required")
    a.out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(a.case), figsize=(6 * len(a.case), 4.2),
                             squeeze=False)
    for ax, case in zip(axes[0], a.case):
        dt = {"bomex": 1.0, "rico": 2.0, "dycoms": 0.5}[case]
        argv = ["--nx", str(a.nx), "--ny", str(a.nx), "--hours", str(a.hours),
                "--dt", str(dt), "--record-frames", "0",
                "--output", str(a.out / f"{case}_run")]
        for arm in ("clip", "borrow"):
            r = run_arm(case, arm, argv)
            t_h = np.arange(1, len(r) + 1) * dt / 3600.0
            cum = np.cumsum(r[:, 0])
            np.savez(a.out / f"{case}_{arm}.npz", t_h=t_h, added=r[:, 0],
                     clip_would_add=r[:, 1], n_neg_total=r[:, 2],
                     max_col_added=r[:, 3])
            print(f"{case} {arm}: calls={len(r)} cum_added={cum[-1]:.3e} kg/m2 "
                  f"max|added|/call={np.abs(r[:, 0]).max():.3e} "
                  f"sum(clip_would_add)={r[:, 1].sum():.3e} "
                  f"calls_with_neg_total={int((r[:, 2] > 0).sum())} "
                  f"max_neg_total_pairs={int(r[:, 2].max())} "
                  f"max_col_added={r[:, 3].max():.3e} kg/m2", flush=True)
            ax.semilogy(t_h, np.maximum(np.abs(cum), 1e-30), color=_OKABE[arm],
                        label=f"{arm}: final {cum[-1]:.2e} kg/m²")
        ax.set_xlabel("simulated time [h]")
        ax.set_ylabel("|cumulative water added by positivity| [kg/m²]")
        ax.set_title(f"{case.upper()} LES {a.nx}²×default nz, 0–{a.hours:g} h, "
                     f"{len(r)} micro calls\n(real case forcing, reduced grid, x64, "
                     f"floor 1e-30 = exact 0)", fontsize=9)
        ax.legend(fontsize=8)
    fig.tight_layout()
    png = a.out / "les_positivity_water_budget.png"
    fig.savefig(png, dpi=130)
    print(f"figure -> {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
