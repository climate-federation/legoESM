"""Tier 1 (d): every core conserves momentum, and mass, energy and momentum
hold in fp32 as well as fp64 -- all fixers off.

``budgets.json`` gates mass and energy in fp64 on the probes' first deck.
``momentum_budgets.json`` adds the momentum of those runs and the runs that gate
does not make: fp32, and the decks with wind (``FLOW_DECKS``; an atmosphere at rest
moves no momentum).  Momentum drift is the equivalent uniform wind change
[m/s]: axial absolute angular momentum on the sphere, linear x and y momentum
on the plane.  Limits may only decrease (test_ratchet).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts.matrix import conservation_probes as cp
from scripts.matrix.conservation_probes import FLOW_DECKS, PROBES, run_probe

HERE = Path(__file__).parent
#: probe -> its solver and deck (the runs here step the same ones)
DECKS = json.loads((HERE / "budgets.json").read_text())["probes"]
#: "<probe>.<precision>[.<deck>]" -> limits, and the initial mass that
#: identifies the grid and the start state
RUNS = json.loads((HERE / "momentum_budgets.json").read_text())["runs"]
#: fp64, the ``budgets.json`` deck: momentum [m/s] (read by
#: test_conservation_budgets, which makes that run)
MOMENTUM_LIMITS = {k.split(".")[0]: b["momentum_max"]
                   for k, b in RUNS.items() if k.endswith(".fp64")}
KEYS = sorted(k for k in RUNS if not k.endswith(".fp64"))


def drift(r) -> tuple[float, float, float]:
    return r.mass_rel_max, r.energy_rel_max, r.momentum_drift_max


def limits(key):
    return tuple(RUNS[key][q] for q in
                 ("mass_rel_max", "energy_rel_max", "momentum_max"))


def drift_failures(r, lims, parts=None) -> list[str]:
    """``parts``: limits of the energy's components (an ocean's total energy,
    heat and salt)."""
    if r.status != "OK" or not r.state_changed:
        return [f"{r.name}: {r.status}, state changed {r.state_changed}: {r.notes}"]
    return [f"{r.name}: {what} drift {got:.3e} over the limit {lim:.3e}"
            for what, got, lim in zip(("mass", "energy", "momentum"), drift(r),
                                      lims, strict=True)
            if not (math.isfinite(got) and got <= lim)] + (
        [] if parts is None else
        [f"{r.name}: energy component {i} drift {got:.3e} over the limit {lim:.3e}"
         for i, (got, lim) in enumerate(zip(r.energy_component_rel_max, parts,
                                            strict=True))
         if not got <= lim])


def deck_failures(r, key) -> list[str]:
    """The run stepped the solver, configuration, grid, time step, step count
    and start state its limits were measured on (a shorter run drifts less)."""
    b = DECKS[r.name]
    want = {"solver": b["measured"]["solver"], "dt": b["deck"]["dt"],
            "n_steps": b["deck"]["n_steps"], "precision": key.split(".")[1],
            "variant": RUNS[key]["deck"]["variant"],
            "energy_diagnostic": b["energy_diagnostic"]}
    got = {q: getattr(r, q) for q in want}
    errs = [f"{key}: deck {q} is {got[q]!r}, not {want[q]!r}"
            for q in want if got[q] != want[q]]
    # the start energy tells a deck with wind from the one at rest
    for what in ("mass0", "energy0"):
        x, y = getattr(r, what), RUNS[key]["deck"][what]
        if np.shape(x) != np.shape(y) or not np.allclose(x, y, rtol=1.0e-5,
                                                         atol=0.0):
            errs.append(f"{key}: deck start {what} is {x!r}, not {y!r}")
    x, y = np.array(r.fields0), np.array(RUNS[key]["deck"]["fields0"])
    # to fp32 rounding of a field against its own rms: a reversed or mirrored
    # wind has the same energy
    if x.shape != y.shape or np.any(np.abs(x - y) > 1.0e-5 * y[:, -1:] + 1e-300):
        errs.append(f"{key}: deck start fields are {x.tolist()}, not {y.tolist()}")
    return errs


def test_every_core_has_every_limit():
    # the run with wind says more than the one at rest: fp32 makes only it,
    # but for SPEEDY, whose two decks are two planets (its own and the Earth)
    assert set(RUNS) == ({f"{n}.fp64" for n in PROBES} | {"pe_speedy.fp32"}
                         | {f"{n}.{p}.flow" for n in FLOW_DECKS
                            for p in ("fp32", "fp64")}
                         | {f"{n}.fp32" for n in set(PROBES) - set(FLOW_DECKS)})
    for key in KEYS:            # total energy, heat and salt apart
        assert ("energy_component_rel_max" in RUNS[key]) == (
            np.size(RUNS[key]["deck"]["energy0"]) > 1), key


@pytest.mark.parametrize("key", KEYS)
def test_drift_within_limits(key):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    name, precision, *ic = key.split(".")
    r = run_probe(name, precision, **({"ic": ic[0]} if ic else {}))
    print(r)
    errs = deck_failures(r, key) + drift_failures(
        r, limits(key), RUNS[key].get("energy_component_rel_max"))
    share = RUNS[key].get("fp64_share_max", math.inf)
    if precision == "fp32" and not r.fp64_share <= share:
        errs.append(f"{key}: {r.fp64_share:.3f} of the step is computed in "
                    f"fp64, over the limit {share}")
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("key", [k for k in RUNS
                                 if "momentum_unreturned_max" in RUNS[k]])
def test_momentum_before_the_return(key, monkeypatch):
    """What the scheme itself loses, with the return switched off: the drift
    above is that of the closure, and a worse scheme would hide behind it."""
    from legoesm.atmosphere.dynamics.gcm import icon_nh, spectral_nh
    from legoesm.core import conservation, fv3_dynamics
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    reached = []
    for module in (conservation, fv3_dynamics, icon_nh, spectral_nh):
        monkeypatch.setattr(module, "return_angular_momentum",
                            lambda kinetic, wind, *a: reached.append(1) or wind)
    name, precision, *ic = key.split(".")
    r = run_probe(name, precision, **({"ic": ic[0]} if ic else {}))
    lost, limit = r.momentum_drift_max, RUNS[key]["momentum_unreturned_max"]
    print(key, lost)
    assert r.status == "OK" and r.state_changed, r.notes
    assert reached, "the step never came to the return: the switch did nothing"
    assert lost <= limit, (key, lost, limit)


def test_fp64_share_sees_inside_the_step():
    """A step that widens its state, computes in fp64 and rounds back."""
    def step(x, dtype):
        y = jax.lax.scan(lambda c, _: (c * c + 1, None), x.astype(dtype), None,
                         length=10)[0]
        return y.astype(jnp.float32)
    x = jnp.ones(8, jnp.float32)
    assert cp.fp64_share(lambda x: step(x, jnp.float32), x) == 0.0
    assert cp.fp64_share(lambda x: step(x, jnp.float64), x) > 0.9

    @jax.jit
    def both(x):
        return step(x, jnp.float64), step(jnp.ones(10**6, jnp.float32),
                                          jnp.float32)
    # work the result does not need hides nothing
    assert cp.fp64_share(lambda x: both(x)[0], x) > 0.9
    assert cp.fp64_share(both, x) < 0.1

    def carried(x, feed):       # a second, large carry
        return jax.lax.scan(lambda c, _: ((
            0.5 * c[0] + (jnp.sum(c[1]) if feed else 0.0), 0.5 * c[1]), None),
            (x.astype(jnp.float64), jnp.ones(10**6, jnp.float32)), None,
            length=10)[0][0].astype(jnp.float32)
    assert cp.fp64_share(lambda x: carried(x, False), x) > 0.9
    assert cp.fp64_share(lambda x: carried(x, True), x) < 0.1
    # nor does moving numbers about; a contraction counts what it sums
    assert cp.fp64_share(lambda x: (step(x, jnp.float64), jnp.broadcast_to(
        x[:1], (10**6,))), x) > 0.9
    # nor does taking a complex number apart and putting it together
    assert cp.fp64_share(lambda x: (step(x, jnp.float32), jax.lax.complex(*(
        f(jnp.ones(10**6, jnp.complex128)) for f in (jnp.real, jnp.imag)))), x) == 0.0
    a = jnp.ones((100, 100), jnp.float32)
    assert cp.fp64_share(lambda a: ((a @ a), a.astype(jnp.float64) + 1), a) < 0.02

    def solve(x, dtype):        # nobody knows how often a while loop runs
        s = jax.lax.while_loop(lambda s: s > 1e-3, lambda s: 0.5 * s,
                               x[0].astype(dtype))
        return jnp.zeros(10**6, jnp.float32) + s.astype(jnp.float32)
    assert cp.fp64_share(lambda x: solve(x, jnp.float32), x) == 0.0
    assert cp.fp64_share(lambda x: solve(x, jnp.float64), x) == 1.0


def _digested_arrays(name, precision, monkeypatch, **deck) -> list:
    """The float arrays the variant digest of this run goes through."""
    class Digested(Exception):
        pass
    arrays, canonical = [], cp._canonical

    def recording(obj, *a):
        if isinstance(obj, (np.ndarray, jax.Array)) and np.ndim(obj):
            if np.asarray(obj).dtype.kind in "fc":
                arrays.append(np.asarray(obj))
        return canonical(obj, *a)

    def digest(obj):
        recording(obj)
        raise Digested
    with monkeypatch.context() as m:
        m.setattr(cp, "_canonical", recording)
        m.setattr(cp, "config_digest", digest)
        with pytest.raises(Digested), cp._run_policy(precision):
            PROBES[name](**deck)
    return arrays


def _array_failures(narrow, wide) -> list[str]:
    if [x.shape for x in narrow] != [x.shape for x in wide]:
        return ["other arrays"]
    return [f"array {i}, shape {x.shape}: off by {off:.1e} of its maximum"
            for i, (x, y) in enumerate(zip(narrow, wide, strict=True))
            if x.size and not (off := np.max(np.abs(x - y))
                               / max(np.max(np.abs(y)), 1e-300)) <= ARRAY_TOL]


#: fp32 rounding of a grid metric, relative to the array's maximum (measured:
#: 1.1e-5 on the cube, under 1e-5 elsewhere)
ARRAY_TOL = 3.0e-5


@pytest.mark.parametrize("key", [k for k in KEYS if ".fp32" in k])
def test_fp32_arrays_are_those_of_the_fp64_run(key, monkeypatch):
    """The digest of an fp32 run knows its arrays by shape alone; their values
    are those of the fp64 run, which its own digest binds."""
    name, _, *ic = key.split(".")
    deck = {"ic": ic[0]} if ic else {}
    wide = _digested_arrays(name, "fp64", monkeypatch, **deck)
    narrow = _digested_arrays(name, "fp32", monkeypatch, **deck)
    errs = _array_failures(narrow, wide)
    print(key, len(wide), "arrays")
    assert not errs, "\n".join(errs[:20])
    if wide:
        k = max(range(len(narrow)), key=lambda i: narrow[i].size)
        assert _array_failures([1.01 * x if i == k else x
                                for i, x in enumerate(narrow)], wide)


def test_fp64_share_covers_the_warm_step(monkeypatch):
    """A leapfrog that computes in fp64 from its second step on."""
    from legoesm.atmosphere.dynamics.gcm.speedy_pe import (
        SpeedyPrimitiveEquationModel as Core,
    )
    step = Core.step

    def widened(self, state, dt, *a, **kw):
        warm = self._carry is not None
        out = step(self, state, dt, *a, **kw)
        if not warm:
            return out
        T = out.T_hat.data
        more = jax.lax.scan(lambda c, _: (0.5 * c, None), T.astype(
            jnp.complex128), None, length=10**6)[0]
        return out._replace(T_hat=out.T_hat.replace(
            data=T + more.astype(T.dtype)))
    limit = RUNS["pe_speedy.fp32"]["fp64_share_max"]    # its budget sums
    assert run_probe("pe_speedy", "fp32", n_steps=2).fp64_share <= limit
    monkeypatch.setattr(Core, "step", widened)
    assert run_probe("pe_speedy", "fp32", n_steps=1).fp64_share <= limit
    assert run_probe("pe_speedy", "fp32", n_steps=2).fp64_share > 0.5 > limit


def test_planted_momentum_sink_fails(monkeypatch):
    """A step that loses 1e-3 m/s of zonal wind fails on momentum, and on the
    kinetic energy that goes with it."""
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        PlaneCompressibleEulerModel as Core,
    )
    step = Core.step

    def drag(self, state, dt, *a, **kw):
        out = step(self, state, dt, *a, **kw)
        return out._replace(u=out.u.replace(data=out.u.data - 1.0e-3))
    monkeypatch.setattr(Core, "step", drag)
    r = run_probe("nh_plane", ic="flow", n_steps=2)
    errs = drift_failures(r, limits("nh_plane.fp64.flow"))
    assert len(errs) == 2 and "energy drift" in errs[0], errs
    assert "momentum drift" in errs[1], errs
    # ... and a run of 2 steps instead of 20 is refused whatever it drifts
    assert any("n_steps" in e for e in deck_failures(r, "nh_plane.fp64.flow"))


@pytest.mark.parametrize("name", FLOW_DECKS)
def test_the_rest_run_is_no_run_with_wind(name):
    """The start energies of the two decks of a core differ by more than the
    deck check allows, so neither can stand in for the other."""
    rest = DECKS[name]["deck"]["energy0"]
    assert not np.allclose(RUNS[f"{name}.fp64.flow"]["deck"]["energy0"], rest,
                           rtol=1.0e-5, atol=0.0)


def test_plane_winds_carry_the_mass_of_the_face():
    """Density alternating 0.9 / 1.1, so every face has the mean density 1:
    face winds alternating -10 / +10 m/s carry no momentum, and winds
    alternating 0 / 20 m/s 200 J per pair of faces wherever the 20 sits."""
    from types import SimpleNamespace as NS

    from legoesm.grids.vertical import create_height_coordinate
    n = 8
    sign = jnp.where(jnp.arange(n) % 2, 1.0, -1.0)
    grid = NS(area_T=jnp.ones((n, n)))
    hc = NS(rho_ref=jnp.ones(1), dz=jnp.ones(1))
    tm = NS(jacobian=jnp.ones((n, n)))

    def state(rho_p, u, v, nlev=1):
        x = dict(rho_prime=rho_p, u=u, v=v, theta_prime=0.0)
        return NS(w=NS(data=jnp.zeros((n, n, nlev + 1))), **{
            k: NS(data=jnp.broadcast_to(
                jnp.broadcast_to(f, (n, n))[..., None], (n, n, nlev)))
            for k, f in x.items()})

    def momentum(rho_p, u, v):
        return cp._plane_momentum(state(rho_p, u, v), grid, hc, tm)
    (mu, mv), mass = momentum(0.1 * sign, 10.0 * sign, 3.0)
    assert abs(mu) < 1e-12 * mass and mv == pytest.approx(3.0 * mass)
    (mu, mv), mass = momentum(0.1 * sign[:, None], 3.0, 10.0 * sign[:, None])
    assert abs(mv) < 1e-12 * mass and mu == pytest.approx(3.0 * mass)

    h2 = create_height_coordinate(2, H=2000.0)
    h2 = h2._replace(rho_ref=jnp.ones(2))
    for flip in (1.0, -1.0):
        for axis in (0, 1):
            rho_p = 0.1 * (sign if axis else sign[:, None])
            wind = 10.0 * (1.0 + flip * (sign if axis else sign[:, None]))
            uv = (wind, 0.0) if axis else (0.0, wind)
            e, e0 = (float(cp._plane_energy(state(rho_p, *x, nlev=2), h2, tm,
                                            grid.area_T)) for x in (uv, (0.0, 0.0)))
            assert e - e0 == pytest.approx(100.0 * n * n * 2000.0, rel=1e-6)
    slope = jax.grad(lambda u: cp._plane_energy(
        state(rho_p, u, 0.0, nlev=2), h2, tm, grid.area_T))(jnp.zeros((n, n)))
    assert jnp.all(slope == 0.0)        # smooth at rest


@pytest.mark.parametrize("fault", [None, "promoted", "frozen"])
def test_planted_fp32_faults(fault, monkeypatch):
    """In an fp32 run a core that hands back fp64 fields fails, and so does one
    whose wind never moves while its height does."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterModel as Core,
    )
    step = Core.step
    plant = {
        None: step,
        "promoted": lambda self, state, dt: cp._cast(
            step(self, state, dt), cp.PRECISIONS["fp64"]),
        "frozen": lambda self, state, dt: step(self, state, dt)._replace(
            u=state.u),
    }[fault]
    monkeypatch.setattr(Core, "step", plant)
    r = run_probe("sw_mpas", "fp32", n_steps=3)
    assert ("is float64" in r.notes) == (fault == "promoted"), r.notes
    assert r.state_changed == (fault != "frozen")
    assert bool(drift_failures(r, (1.0, 1.0, 1.0e3))) == (fault is not None)


def test_cli_refuses_a_deck_with_wind_the_probe_lacks(monkeypatch):
    from scripts.matrix.check_conservation_all import main

    def no_x64():
        raise RuntimeError("x64 is off")
    monkeypatch.setattr(cp, "require_x64", no_x64)     # arguments come first
    with pytest.raises(SystemExit) as e:
        main(["--probe", "sw_mpas", "--ic", "flow"])
    assert e.value.code == 2
