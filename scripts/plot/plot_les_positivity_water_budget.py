#!/usr/bin/env python
"""Water added by the post-microphysics positivity step of the RICO / DYCOMS
LES runners: old plain clip vs the column-conserving borrow (#2786).

Runs a runner's own ``main`` with its ``conserving_positive`` wrapped so every
call records the domain-mean water it ADDS (``sum(rho*dz*(q_out - q_in))`` over
the six water slots, divided by the number of columns) [kg/m2]. Arm ``clip``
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
_RUNNERS = {"rico": _RUN / "run_rico_les.py", "dycoms": _RUN / "run_dycoms_les.py"}
_OKABE = {"clip": "#D55E00", "borrow": "#0072B2"}


def run_arm(case, arm, argv, inject_negative=0.0):
    """Run ``case``'s runner main with ``argv``; return per call
    ``(added, clip_would_add)`` domain-mean water [kg/m2], the number of
    (column, species) pairs with a negative column total, and the largest
    single-column water addition [kg/m2], the domain-mean column water
    before the step [kg/m2], the largest |column-water change| over (column,
    species) pairs with a non-negative total [kg/m2] and the smallest water
    value left [kg/kg]; shape (n_calls, 7).

    ``inject_negative`` [kg/kg] (tests only): before every positivity call the
    vapour of one surface cell is set to ``-inject_negative`` (its column stays
    vapour-positive), so the borrow is exercised even when a short run produces
    no undershoot."""
    import jax
    import jax.numpy as jnp

    spec = importlib.util.spec_from_file_location(f"_les_{case}_{arm}", _RUNNERS[case])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    shipped = mod.conserving_positive
    rec = []

    def wrapped(tracers, rho_c, dz, n_water=6):
        if inject_negative:
            tracers = tracers.at[0, 0, 0, 0].set(-inject_negative)
        q = tracers[..., :n_water]
        w = (rho_c * dz)[None, None, :, None]
        if arm == "clip":
            out = jnp.concatenate([jnp.clip(q, 0.0, None),
                                   jnp.clip(tracers[..., n_water:], 0.0, None)],
                                  axis=-1)
            created = jnp.sum(jnp.clip(-q, 0.0, None) * w)
        elif arm == "borrow":
            out, created = shipped(tracers, rho_c, dz, n_water)
        else:
            raise ValueError(f"unknown arm {arm!r}")
        ncol = tracers.shape[0] * tracers.shape[1]
        col_added = jnp.sum((out[..., :n_water] - q) * w, axis=2)  # (ny,nx,n_water)
        added = jnp.sum(col_added) / ncol
        # Residual of the borrow: a species whose column total is negative is
        # zeroed, creating |total|. Count those (column, species) pairs and
        # keep the largest single-column addition, summed over species [kg/m2].
        neg_total = jnp.sum(q * w, axis=2) < 0
        n_neg = jnp.sum(neg_total)
        # Per (column, species) closure where the borrow can conserve, and
        # the smallest water value it leaves.
        worst_pair = jnp.max(jnp.where(neg_total, 0.0, jnp.abs(col_added)))
        jax.debug.callback(
            lambda *v: rec.append(tuple(float(x) for x in v)),
            added, created / ncol, n_neg, jnp.max(jnp.sum(col_added, axis=-1)),
            jnp.sum(q * w) / ncol, worst_pair, jnp.min(out[..., :n_water]))
        return out, created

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
    return np.asarray(rec, dtype=np.float64).reshape(-1, 7)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=sorted(_RUNNERS), action="append", required=True)
    p.add_argument("--nx", type=int, default=32)
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(a.case), figsize=(6 * len(a.case), 4.2),
                             squeeze=False)
    for ax, case in zip(axes[0], a.case):
        dt = {"rico": 2.0, "dycoms": 0.5}[case]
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
