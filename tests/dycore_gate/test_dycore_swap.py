"""Swapping the dycore: one deck, one driver, only the names that pick the
core change -- and every core runs in the precision the deck asks for.

``ModelDriver(deck).setup()`` builds the core and its initial state; the core's
own ``step(state, dt)`` is called twice, and the driver's own time loop
(``run()``) makes the same two steps.  A core the driver cannot run is
refused in ``setup()`` with a message that says what to do instead (it never
fails inside the first step).
"""
from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    hydrostatic_to_facewind,
)

from scripts.matrix.conservation_probes import fp64_share
from tests.dycore_gate.registry import DRIVER_ROWS, EXEMPT, REGISTRY
from tests.dycore_gate.test_factory_products import deck_config, product_failures
from tests.dycore_gate.test_moist_buoyancy import DRIVER_SETUP_REFUSED

#: every physics-based 3-D core (the driver refuses the shallow-water rows;
#: learned emulators have no precision contract)
ROWS = sorted(r for r, (key, _) in DRIVER_ROWS.items()
              if r[0] != "shallow_water" and REGISTRY[key].status != EXEMPT)

#: fp32 runs: the fields a core returns in fp64 on purpose, so that the mass
#: budget does not round (#1675)
FP64_IN_FP32 = {
    ("hydrostatic", "finite_volume", "latlon"): {".p_s[<flat index 0>]"},
    ("hydrostatic", "centered", "latlon"): {".p_s[<flat index 0>]"},
    ("hydrostatic", "latlon_cgrid", "latlon"): {".p_s[<flat index 0>]"},
}


#: fields no core moves on these decks: the terrain, FV3's vertical-velocity
#: diagnostic and lower boundary, and w of the hydrostatic cube
STILL = {".phis[<flat index 0>]", ".phis_hat[<flat index 0>]", "['omga']",
         "['nh']['zs']", "['nh']['ws']", "['nh']['ws3']",
         (("hydrostatic", "fv3_duo", "cubed_sphere"), "['state']['w']")}


def _fp64_fields(row, precision):
    """The fields ``row`` returns in fp64 on purpose in an fp32 or mixed run:
    in mixed the MPAS and spectral cores keep their surface pressure in fp64
    too (#1675)."""
    if precision == "mixed" and row[1] in ("mpas", "spectral"):
        return {{"mpas": ".p_s", "spectral": ".lnps_hat"}[row[1]]
                + "[<flat index 0>]"}
    return FP64_IN_FP32.get(row, ())


def _leaves(state):
    return {jax.tree_util.keystr(p): x
            for p, x in jax.tree_util.tree_leaves_with_path(state)}


def _wide(dtype):
    """float64, complex128 for a complex field."""
    return np.result_type(dtype, np.float64)


def _schema(state, fp64_fields=()):
    """Tree structure and, per leaf, shape and dtype (the type of a leaf that
    is no array); ``fp64_fields`` are expected in fp64."""
    def leaf(k, x):
        if not hasattr(x, "dtype"):
            return type(x)
        return x.shape, _wide(x.dtype) if k in fp64_fields else x.dtype
    return (jax.tree_util.tree_structure(state),
            {k: leaf(k, x) for k, x in _leaves(state).items()})


def _host(state):
    """Copies: a compiled run may reuse the buffers of the state it is given."""
    return {k: np.array(x) for k, x in _leaves(state).items()
            if hasattr(x, "dtype")}


def _not_run(d, row, monkeypatch, kind, first, alone):
    """What is wrong with ``d.run()`` (the driver's own time loop) over two
    steps of the deck: it executes the step of the core ``row`` names (or of its
    copy with the mass fixer moved out) for that time (the CFL check may halve
    the step), returns the state it started from (its ``kind`` and its leaves
    ``first``: structure, ``Field`` metadata, dtypes, shapes), and changes each
    as the core does on its own (``alone``, the state after the same time).  The driver adds surface physics: on these decks the part of
    its change along the core's is 0.9 to 1.1 of it (-1 for a wrong sign, about
    0.5 for half the time), and the rest is below 1 % of it, for the heated
    temperature 1.5 times it."""
    stepped, executed = [], []
    core = type(d.model)
    step = core.step

    def spy(self, state, dt, *a, **kw):
        stepped.append(self)
        # records executions: the compiled loop traces the step once
        jax.debug.callback(lambda x: executed.append(float(x)), dt)
        return step(self, state, dt, *a, **kw)
    with monkeypatch.context() as m:
        m.setattr(core, "step", spy)
        status = d.run()
        jax.effects_barrier()
    errs = [] if status == "COMPLETED" else [f"run status {status}"]
    if not stepped or any(product_failures(row, c) for c in stepped):
        errs.append("the loop did not step the core of this row")
    time = 2 * float(deck_config(row).dycore.dt)
    if len(executed) < 2 or not np.isclose(sum(executed), time):
        errs.append(f"the loop stepped {executed} s, not {time} s")
    last = _host(d.state)
    if (last_kind := jax.tree_util.tree_structure(d.state)) != kind:
        errs.append(f"structure {last_kind}, not {kind}")
    if set(first) != set(last):
        errs.append(f"fields of the driver's state: {sorted(last)}, not "
                    f"{sorted(first)}")
    for n in first.keys() & last.keys():
        x = last[n]
        if x.shape != first[n].shape:
            errs.append(f"{n}: shape {x.shape}, not {first[n].shape}")
            continue
        # what a core returns in fp64 on purpose the loop's fp32 carry rounds
        allowed = {first[n].dtype} | ({_wide(first[n].dtype)} if n in
                                      _fp64_fields(row, d.config.precision)
                                      else set())
        if x.dtype not in allowed:
            errs.append(f"{n}: {first[n].dtype} became {x.dtype}")
        if not np.all(np.isfinite(x)):
            errs.append(f"{n}: non-finite")
        x, start, want = (np.asarray(y, np.result_type(y, np.float64))
                          for y in (x, first[n], alone[n]))
        core, change = want - start, x - start
        if core.any() == (n in STILL or (row, n) in STILL):
            errs.append(f"{n}: the core itself {'moves' if core.any() else 'leaves'} it")
        if not core.any():
            if change.any():
                errs.append(f"{n}: changed, which the core does not do")
            continue
        size = np.vdot(core, core).real
        part = np.vdot(core, change).real / size
        rest = np.linalg.norm(change - part * core) / np.sqrt(size)
        if not (abs(part - 1.0) < 0.2 and rest < (2.0 if ".T" in n else 0.05)):
            errs.append(f"{n}: {part:.3g} of the core's own change, "
                        f"and {rest:.3g} of its size beside it")
    return errs


def _start(d, row):
    """The state the driver's loop starts from."""
    if row[1] == "fv3_duo":
        return d._fv3_duo_fresh_ic()
    if row in FP64_IN_FP32:     # the lat-lon loop carries the C-grid winds
        return hydrostatic_to_facewind(d.state, d.model.grid)
    if row[1] == "speedy":      # starts from exact rest: give it a wave
        T = d.state.T_hat
        d.state = d.state._replace(T_hat=T.replace(data=T.data.at[5].add(10.0)))
    return d.state


def _driver(row, precision, tmp_path, request):
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver

    prev = get_policy()                 # setup() installs the deck's policy
    request.addfinalizer(lambda: set_policy(prev))
    cfg = deck_config(row)._replace(precision=precision)
    return ModelDriver(cfg._replace(days=2 * float(cfg.dycore.dt) / 86400.0),
                       output_dir=str(tmp_path))


@pytest.mark.parametrize("precision", ["fp64", "fp32", "mixed"])
@pytest.mark.parametrize("row", ROWS, ids="-".join)
def test_driver_runs_the_core_the_deck_names(row, precision, tmp_path, request,
                                             monkeypatch):
    d = _driver(row, precision, tmp_path, request)
    if row in DRIVER_SETUP_REFUSED:
        refused = DRIVER_SETUP_REFUSED[row]
        with pytest.raises(refused[0], match=refused[1]):
            d.setup()
        return
    d.setup()
    core = d.model
    assert not product_failures(row, core)
    state = _start(d, row)
    first = _host(state)
    run = {"fp64": (jnp.float64, jnp.complex128),
           "fp32": (jnp.float32, jnp.complex64),
           "mixed": ((jnp.float64, jnp.complex128) if row[1] == "speedy"
                     else (jnp.float32, jnp.complex64))}[precision]
    assert not [k for k, x in first.items()
                if jnp.issubdtype(x.dtype, jnp.inexact) and x.dtype not in run]
    # the step returns the state it was given: same tree, shapes and dtypes
    want = _schema(state, _fp64_fields(row, precision))
    dt = float(d.config.dycore.dt)      # the CFL check may have halved it
    if precision == "mixed" and row[2] == "latlon":
        # its trace holds no rounding that a GPU would skip (refused here)
        fp64_share(lambda s: type(core).step(core, s, dt), state)
    for k in range(1, 1 + round(2 * float(deck_config(row).dycore.dt) / dt)):
        state = type(core).step(core, state, dt)
        got = _host(state)
        bad = [n for n, x in got.items() if not np.all(np.isfinite(x))]
        assert not bad, f"non-finite {bad} after step {k}"
        assert _schema(state) == want, f"after step {k}"
    if hasattr(core, "reset"):          # a leapfrog core keeps its older level
        core.reset()
    errs = _not_run(d, row, monkeypatch, want[0], first, got)
    assert not errs, "\n".join(errs)


@pytest.mark.parametrize("fault,expect", [
    (None, None), ("idle", "0 of the core's own change"),
    ("reversed", "of the core's own change"), ("gust", "beside it"),
    ("terrain", "changed, which the core"), ("units", "structure"),
    ("c_grid_units", "structure"),
    ("frozen_core", "the core itself leaves it"),
    ("complex_pressure", "became complex64"),
    ("promoted", "became float64"),
    ("dropped", "fields of the driver's state"), ("flattened", "shape"),
    ("one_step", "the loop stepped")])
def test_planted_driver_loop_faults(fault, expect, tmp_path, request, monkeypatch):
    """A loop that hands back its initial state, a wind of the wrong sign or
    with something added, another terrain, other units or precision or a state
    without its temperature or with a flat one fails, and so do one that stops
    a step early and a core that never moves its temperature."""
    row = (("hydrostatic", "latlon_cgrid", "latlon")
           if fault in ("c_grid_units", "complex_pressure")
           else ("hydrostatic", "mpas", "mpas"))
    d = _driver(row, "fp32", tmp_path, request)
    if fault == "one_step":
        d.config = d.config._replace(days=0.5 * d.config.days)
    d.setup()
    if fault == "frozen_core":      # alone and in the loop
        core = type(d.model)
        monkeypatch.setattr(core, "step", lambda self, s, *a, _step=core.step,
                            **kw: _step(self, s, *a, **kw)._replace(T=s.T))
    alone, dt = _start(d, row), float(d.config.dycore.dt)
    first, run = _host(alone), type(d).run
    kind = jax.tree_util.tree_structure(alone)
    for _ in range(round(2 * float(deck_config(row).dycore.dt) / dt)):
        alone = d.model.step(alone, dt)
    plant = {
        "idle": lambda s0, s: s0,
        "gust": lambda s0, s: s._replace(u=s.u.replace(
            data=s.u.data + 0.1 * jnp.max(jnp.abs(s.u.data)) * jnp.where(
                jnp.arange(s.u.data.size).reshape(s.u.data.shape) % 2, 1, -1))),
        "units": lambda s0, s: s._replace(
            T=s.T.replace(units="degC")),
        "c_grid_units": lambda s0, s: s._replace(
            u_f=s.u_f.replace(units="km/h")),
        "complex_pressure": lambda s0, s: s._replace(
            p_s=s.p_s.replace(data=s.p_s.data.astype(jnp.complex64))),
        "terrain": lambda s0, s: s._replace(
            phis=s.phis.replace(data=s.phis.data + 1.0)),
        "reversed": lambda s0, s: s._replace(u=s.u.replace(data=-s.u.data)),
        "promoted": lambda s0, s: jax.tree.map(
            lambda x: x.astype(jnp.float64), s),
        "dropped": lambda s0, s: s._replace(T=None),
        "flattened": lambda s0, s: s._replace(
            T=s.T.replace(data=s.T.data.ravel())),
    }.get(fault, lambda s0, s: s)

    def planted(self):
        s0 = self.state
        status = run(self)
        self.state = plant(s0, self.state)
        return status
    monkeypatch.setattr(type(d), "run", planted)
    errs = _not_run(d, row, monkeypatch, kind, first, _host(alone))
    assert bool(errs) == bool(fault) and (
        not fault or any(expect in e for e in errs)), errs


#: run in a process of its own, started with x64 off as a user starts it
_FRESH = """
import sys, tempfile
import jax
from legoesm.driver.model_driver import ModelDriver
from tests.dycore_gate.test_factory_products import deck_config
row, precision, column = tuple(sys.argv[1].split(",")), sys.argv[2], sys.argv[3] == "1"
cfg = deck_config(row, "kessler" if column else "none")._replace(precision=precision)
if column:
    cfg = cfg._replace(dycore=cfg.dycore._replace(column_lane=True),
                       grid=cfg.grid._replace(nlev=10))
with tempfile.TemporaryDirectory() as out:
    d = ModelDriver(cfg._replace(days=2 * cfg.dycore.dt / 86400.0), output_dir=out)
    d.setup()
    print("RESULT", d.run(), bool(jax.config.jax_enable_x64), ",".join(sorted(
        {str(x.dtype) for x in jax.tree.leaves(d.state) if x.dtype.kind in "fc"})))
"""


@pytest.mark.parametrize("row,precision,column,x64,dtypes", [
    (("hydrostatic", "mpas", "mpas"), "fp32", False, False, "float32"),
    (("hydrostatic", "spectral", "gaussian"), "fp32", False, True, "complex64"),
    (("hydrostatic", "fv3_duo", "cubed_sphere"), "fp32", True, False, "float32"),
    (("hydrostatic", "fv3_duo", "cubed_sphere"), "mixed", True, True, "float32"),
], ids=["mpas", "spectral", "duo-physics-fp32", "duo-physics-mixed"])
def test_driver_sets_x64_itself(row, precision, column, x64, dtypes):
    """Every other test here has x64 on.  A user sets ``precision`` and nothing
    else: the driver turns x64 on where the run needs it (the Legendre tables,
    the fp64 sums of mixed) and the state keeps the precision asked for."""
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    env["PYTHONPATH"] = os.pathsep.join([os.getcwd(), *sys.path])
    out = subprocess.run([sys.executable, "-c", _FRESH, ",".join(row), precision,
                          str(int(column))], env=env, capture_output=True,
                         text=True, timeout=600)
    got = [x for x in out.stdout.splitlines() if x.startswith("RESULT")]
    assert out.returncode == 0 and got == [
        f"RESULT COMPLETED {x64} {dtypes}"], out.stderr[-2000:]


def test_every_core_runs_by_name_in_both_precisions():
    """The rows the driver refuses, and the shallow-water ones, step from their
    own start state: one call, ``run_probe(name, precision)``, runs every core.
    test_conservation_budgets and test_momentum_precision make those runs."""
    from tests.dycore_gate.test_momentum_precision import DECKS, RUNS
    for row, (key, variant) in DRIVER_ROWS.items():
        if REGISTRY[key].status == EXEMPT:
            continue
        probes = [n for n, b in DECKS.items()
                  if b["measured"]["solver"] == key
                  and variant in b["measured"]["variant"]]
        assert probes, row
        for name in probes:
            assert {k.split(".")[1] for k in RUNS if k.split(".")[0] == name} == {
                "fp32", "fp64"}, (row, name)


def test_decks_differ_only_in_the_core():
    """The shared deck is ONE configuration: apart from the names (and the
    grid size, a number of a different meaning on each grid) only the cores
    with a fixed grid or without a mass fixer need their own values."""
    ref = deck_config(("hydrostatic", "mpas", "mpas"))
    own = {"speedy": {"grid.nlev", "grid.vertical_coord", "dycore.dt",
                      "dycore.fix_mass"},
           "icon": {"dycore.fix_mass"}}
    names = {"grid.grid_type", "grid.resolution", "dycore.model_type",
             "dycore.discretization"}
    for row in ROWS:
        cfg = deck_config(row)
        diff = {f for f in cfg._fields if getattr(cfg, f) != getattr(ref, f)}
        assert diff <= {"grid", "dycore"}, (row, diff)
        sub = {f"{part}.{f}" for part in ("grid", "dycore")
               for f in getattr(cfg, part)._fields
               if getattr(getattr(cfg, part), f) != getattr(getattr(ref, part), f)}
        assert sub <= names | own.get(row[1], set()), (row, sub)
