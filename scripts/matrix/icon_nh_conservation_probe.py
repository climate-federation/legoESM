"""Dycore-gate conservation probe for the ICON-NH core (fp64, no fixers).

Mirrors the probe contract of the dycore acceptance gate (PR #2750,
``scripts/matrix/conservation_probes.py::integrate``; not on main yet): a short
fp64 integration with every fixer off (ICON-NH has none), the stepped class's
own ``step``, the solver id reported, the MAX relative mass and total-energy
drift over EVERY step, every returned state finite and fp64, and every
prognostic field changing on every step.  When the gate lands, ``probe_nh_icon``
is registered there (registry entry + ``budgets.json`` target row in
``docs/icon_nh.md``).

Usage::

    JAX_ENABLE_X64=1 python scripts/matrix/icon_nh_conservation_probe.py
"""

from __future__ import annotations

import json
import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

#: probe deck (frozen with the budget when registered in the gate)
PROBE_LEVEL = 3
PROBE_NLEV = 20
PROBE_TOP = 30000.0
PROBE_STEPS = 12
PROBE_DT = 900.0

#: frozen budget of THIS deck (default variant only), enforced by the probe
#: (status FAIL above it) and by tests/matrix/test_icon_nh_conservation_probe.py.
#: Mass: round-off.  Energy: the measured reference-ICON drift 1.381e-6
#: (dissipative_heating off) x1.3 -- a PENDING-IMPROVEMENT budget, NOT the
#: gate's 1e-8 target for new cores, which this core does not meet (reported
#: as ``energy_target_met``; see docs/icon_nh.md "Dynamics energy drift").
PROBE_BUDGET = dict(mass_rel_max=1e-12, energy_rel_max=1.8e-6)
ENERGY_TARGET = 1e-8


def solver_id(obj) -> str:
    """``module.Class`` of the stepped solver (gate convention)."""
    t = type(obj)
    return f"{t.__module__}.{t.__qualname__}"


def build_probe(*, apply_diffusion: bool = True, divdamp: bool = True,
                dissipative_heating: bool = False, mountain: bool = True):
    """(model, initial state): perturbed JW wave over a 2 km Gaussian mountain
    (``mountain=False``: over the wave's own zonally symmetric surface).
    ``dissipative_heating`` (legoESM addition) is OFF for the gate probe:
    reference ICON (user decision 2026-12-01, second round: the closure is
    exact per operator but raised the measured total drift)."""
    from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (
        ICONMetricsConfig, ICONVerticalConfig, build_icon_metrics)
    from legoesm.atmosphere.idealized.topography import gaussian_mountain
    from legoesm.grids.icon_grid import build_icon_grid
    from scripts.matrix.conservation_probes import probe_mesh

    grid = build_icon_grid(probe_mesh(PROBE_LEVEL))
    topo = np.asarray(gaussian_mountain(np.asarray(grid.cell_lon), np.asarray(grid.cell_lat),
                                        grid.radius)
                      if mountain else ic.jablonowski_williamson_topography(grid))
    vcfg = ICONVerticalConfig(num_levels=PROBE_NLEV, model_top_height=PROBE_TOP,
                              rayleigh_damping_height=0.75 * PROBE_TOP)
    mcfg = ICONMetricsConfig() if divdamp else ICONMetricsConfig(
        divdamp_fac=0.0, divdamp_fac2=0.0, divdamp_fac3=0.0, divdamp_fac4=0.0)
    metrics = build_icon_metrics(grid, vcfg, topography=topo, mcfg=mcfg)
    model = nh.ICONNonhydrostaticModel(grid, metrics,
                                       nh.ICONNHConfig(apply_diffusion=apply_diffusion,
                                                     dissipative_heating=dissipative_heating))
    return model, ic.jablonowski_williamson(grid, metrics, perturbed=True)


def probe_nh_icon(n_steps: int = PROBE_STEPS, dt: float = PROBE_DT, **variant) -> dict:
    """Run the probe; returns the gate's ProbeResult fields as a dict."""
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("probe needs JAX_ENABLE_X64=1")
    if not (type(n_steps) is int and n_steps >= 1 and math.isfinite(dt) and dt > 0):
        raise ValueError(f"need n_steps >= 1 (int) and finite dt > 0, got {n_steps!r}, {dt!r}")
    model, state = build_probe(**variant)
    evolving = ("vn", "w", "rho", "exner", "theta_v")
    m0 = float(model.compute_dry_mass(state))
    e0 = float(model.compute_total_energy(state))
    if not (math.isfinite(m0) and math.isfinite(e0) and m0 > 0 and e0 > 0):
        raise ValueError(f"non-finite / non-positive initial integrals: mass {m0}, energy {e0}")
    m_max = e_max = 0.0
    changed = True
    finite = True
    t0 = time.time()
    for _ in range(n_steps):
        new = type(model).step(model, state, dt)
        for f in evolving:
            a, b = getattr(state, f), getattr(new, f)
            if a.dtype != jnp.float64 or b.dtype != jnp.float64:
                finite = False
            if not bool(jnp.any(a != b)):
                changed = False
            if not bool(jnp.all(jnp.isfinite(b))):
                finite = False
        state = new
        dm = abs(float(model.compute_dry_mass(state)) / m0 - 1.0)
        de = abs(float(model.compute_total_energy(state)) / e0 - 1.0)
        if not (math.isfinite(dm) and math.isfinite(de)):
            finite = False          # latched: max() would keep the last finite value
            dm = de = math.inf
        m_max, e_max = max(m_max, dm), max(e_max, de)
    within = (m_max <= PROBE_BUDGET["mass_rel_max"]
              and e_max <= PROBE_BUDGET["energy_rel_max"])
    # the budget is frozen for the deck: only the default variant over the
    # full deck is judged against it (shorter runs / variants report only)
    judged = (not variant and n_steps == PROBE_STEPS and dt == PROBE_DT)
    ok = finite and changed and (within or not judged)
    return dict(name="nh_icon", solver=solver_id(model),
                variant=f"icon{PROBE_LEVEL}L{PROBE_NLEV}"
                        + "".join(f" {k}={v}" for k, v in variant.items()),
                mass_rel_max=m_max, energy_rel_max=e_max,
                mass_rel_end=abs(float(model.compute_dry_mass(state)) / m0 - 1.0),
                energy_rel_end=abs(float(model.compute_total_energy(state)) / e0 - 1.0),
                n_steps=n_steps, dt=dt, wall=time.time() - t0,
                status="OK" if ok else "FAIL",
                budget_judged=judged, within_budget=within, budget=dict(PROBE_BUDGET),
                energy_target=ENERGY_TARGET, energy_target_met=e_max <= ENERGY_TARGET,
                state_changed=changed, energy_diagnostic="exact", mass0=m0, energy0=e0)


def main(argv=None) -> int:
    # the first entry is the judged deck (status FAIL above PROBE_BUDGET); the
    # two variants are attribution runs (no budget)
    out = [probe_nh_icon(),
           probe_nh_icon(apply_diffusion=False),
           probe_nh_icon(apply_diffusion=False, divdamp=False)]
    print(json.dumps(out, indent=1))
    return 0 if all(r["status"] == "OK" for r in out) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
