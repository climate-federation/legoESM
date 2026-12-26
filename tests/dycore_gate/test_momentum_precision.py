"""Tier 1 (d): every core conserves momentum, and mass, energy and momentum
hold in fp32 as well as fp64 -- all fixers off.

``budgets.json`` gates mass and energy in fp64 on the probes' first deck.  The
tables here add the momentum of those runs and the runs that gate does not
make: fp32, and the decks with wind (``FLOW_DECKS``; an atmosphere at rest
moves no momentum).  Momentum drift is the equivalent uniform wind change
[m/s]: axial absolute angular momentum on the sphere, linear x and y momentum
on the plane.  Limits may only decrease.
"""
from __future__ import annotations

import math

import jax
import pytest

from scripts.matrix import conservation_probes as cp
from scripts.matrix.conservation_probes import FLOW_DECKS, PROBES, run_probe

#: fp64, the ``budgets.json`` deck: momentum [m/s] (read by
#: test_conservation_budgets, which makes that run)
MOMENTUM_LIMITS = {
}
#: (probe, precision, deck): (mass, energy, momentum [m/s])
LIMITS = {
}


def drift(r) -> tuple[float, float, float]:
    return r.mass_rel_max, r.energy_rel_max, r.momentum_drift_max


def failures(r, limits) -> list[str]:
    if r.status != "OK" or not r.state_changed:
        return [f"{r.name}: {r.status}, state changed {r.state_changed}: {r.notes}"]
    return [f"{r.name}: {what} drift {got:.3e} over the limit {lim:.3e}"
            for what, got, lim in zip(("mass", "energy", "momentum"), drift(r),
                                      limits, strict=True)
            if not (math.isfinite(got) and got <= lim)]


def test_every_core_has_every_limit():
    assert set(MOMENTUM_LIMITS) == set(PROBES)
    # the run with wind says more than the one at rest: fp32 makes only it
    assert set(LIMITS) == (
        {(n, "fp64", "flow") for n in FLOW_DECKS}
        | {(n, "fp32", "flow") for n in FLOW_DECKS}
        | {(n, "fp32", None) for n in set(PROBES) - set(FLOW_DECKS)})


@pytest.mark.parametrize("name,precision,ic", sorted(LIMITS, key=str),
                         ids=lambda v: v or "first_deck")
def test_drift_within_limits(name, precision, ic):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    r = run_probe(name, precision, **({"ic": ic} if ic else {}))
    print(r)
    assert r.precision == precision
    errs = failures(r, LIMITS[name, precision, ic])
    assert not errs, "\n".join(errs)


def test_planted_momentum_sink_fails(monkeypatch):
    """A step that loses 1e-3 m/s of zonal wind fails on momentum alone."""
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        PlaneCompressibleEulerModel as Core,
    )
    step = Core.step

    def drag(self, state, dt, *a, **kw):
        out = step(self, state, dt, *a, **kw)
        return out._replace(u=out.u.replace(data=out.u.data - 1.0e-3))
    monkeypatch.setattr(Core, "step", drag)
    r = run_probe("nh_plane", ic="flow", n_steps=2)
    errs = failures(r, LIMITS["nh_plane", "fp64", "flow"])
    assert any("momentum" in e for e in errs) and not any("mass" in e for e in errs)


def test_planted_promotion_to_fp64_fails_in_fp32(monkeypatch):
    """A core that hands back fp64 fields in an fp32 run fails."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterModel as Core,
    )
    step = Core.step
    monkeypatch.setattr(Core, "step", lambda self, state, dt: cp._cast(
        step(self, state, dt), cp.PRECISIONS["fp64"]))
    r = run_probe("sw_mpas", "fp32", n_steps=2)
    assert failures(r, LIMITS["sw_mpas", "fp32", None])
