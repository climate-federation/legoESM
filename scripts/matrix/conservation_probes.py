"""Dycore conservation probes (importable; the dycore acceptance gate's tier 1).

Each probe integrates ONE dycore for a short fp64 run with every conservation
fixer OFF and returns a :class:`ProbeResult`:

* ``solver`` -- the fully-qualified class (or stepping function) the probe
  ACTUALLY stepped, read off the instantiated object, so the gate can check a
  probe still exercises the core the registry says it covers;
* ``variant`` -- the configuration that matters for the identity (e.g. the
  FV3 duo ``hydrostatic`` switch);
* ``mass_rel_max`` / ``energy_rel_max`` -- the MAXIMUM over every step of
  ``|X(t) - X(0)| / |X(0)|`` (end-step cancellation cannot hide drift), plus
  the end-step values for reference.

* ``momentum_drift_max`` -- the maximum drift of the conserved momentum over
  the run, as the equivalent uniform wind change [m/s] (axial absolute angular
  momentum on the sphere, linear x and y momentum on the plane).

Every probe runs in fp64 and in fp32 (``run_probe(name, "fp32")``).  x64 stays
on in both (:func:`require_x64`): :func:`integrate` checks after every step that
each floating leaf still has the run's precision, so an fp32 core that promotes
its state to fp64 fails, and the budgets are summed in fp64 either way.

Where the atmosphere test matrix has a diagnostic for a core
(``scripts/matrix/run_atmosphere_test_matrix.py``: ``_pe_total_energy``,
``_latlon_pe_energy_fn``, ``_mpas_pe_energy_fn``, ``_duo_pe_energy_fn``) the
probe uses THAT function, so the probe and the matrix measure the same energy.
The cube probes are built on the FV3 duo core through the matrix's own
adapters (``scripts/matrix/_cube_duo_adapters.py``).

``scripts/matrix/check_conservation_all.py`` is the CLI;
``tests/dycore_gate/`` is the gate.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import inspect
import math
import re
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Var

from legoesm import constants

_PUBLIC_JAX_ARRAY = jax.Array

# ---------------------------------------------------------------------------
# Result record + common integration loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProbeResult:
    name: str
    solver: str
    variant: str
    mass_rel_max: float
    energy_rel_max: float
    mass_rel_end: float
    #: signed, of the energy component that changed most: < 0 a loss
    energy_rel_end: float
    n_steps: int
    wall: float
    x64: bool
    status: str = "OK"
    notes: str = ""
    #: "exact" = the core's total-energy integral; "proxy" = an approximate
    #: form (a regression tripwire only, NOT an energy-conservation claim);
    #: "content" = separately conserved tracer contents (ocean heat, salt;
    #: NOT total energy); "none" = no valid diagnostic: the reported energy
    #: drift is informational and NOT gated (open debt)
    energy_diagnostic: str = "exact"
    #: every prognostic field changed over the run (a no-op step fails)
    state_changed: bool = True
    #: the probe's time step [s] (the frozen deck: n_steps x dt)
    dt: float = math.nan
    #: initial mass and (first) energy integral: the frozen deck's
    #: initial-condition / grid fingerprint
    mass0: float = math.nan
    energy0: list = dataclasses.field(default_factory=list)
    #: mean, projection on cos(array index) and rms of each prognostic field
    #: of the start state (a mirrored or reversed wind has the same rms)
    fields0: list = dataclasses.field(default_factory=list)
    #: per-component max relative energy drift (the order of ``energy0``):
    #: a budget may bound each component separately
    #: (``energy_component_rel_max``)
    energy_component_rel_max: list = dataclasses.field(default_factory=list)
    #: uncorrected energy drift and cumulative external work [J], for
    #: moving-boundary budgets. Positive work adds energy to the domain.
    energy_raw_rel_max: float = math.nan
    energy_work_end: float = 0.0
    #: max drift of the momentum integral over the run, as the uniform wind
    #: change [m/s] that carries it: |M(t) - M(0)| / sum(r dm) (axial absolute
    #: angular momentum on the sphere; linear x, y momentum on the plane, r = 1).
    #: A relative drift would be blind: the planet's own rotation is ~95 % of M.
    momentum_drift_max: float = math.nan
    precision: str = "fp64"
    #: fp32 runs: the part of one step's floating-point work done in fp64
    #: (:func:`fp64_share`)
    fp64_share: float = math.nan

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


ENERGY_DIAGNOSTICS = ("exact", "proxy", "content", "none")


def require_x64() -> None:
    """Refuse to run the probes outside fp64 (a fp32 run measures rounding)."""
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "conservation probes need fp64: set JAX_ENABLE_X64=1 before "
            "importing jax (jax.config.jax_enable_x64 is False)")


def solver_id(obj) -> str:
    """``module.QualName`` of a class, an instance's class, or a function."""
    target = obj if isinstance(obj, type) or inspect.isfunction(obj) \
        else type(obj)
    return f"{target.__module__}.{target.__qualname__}"


#: precision of the stepped core: every probe runs in both.  x64 stays on in
#: either, so an fp32 core that promotes one leaf to fp64 is caught, and the
#: budgets of an fp32 run are still summed in fp64.
PRECISIONS = {"fp64": (jnp.float64, jnp.complex128),
              "fp32": (jnp.float32, jnp.complex64)}
_run_dtypes = PRECISIONS["fp64"]


def _cast(state, dtypes):
    def one(x):
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.inexact):
            return x.astype(dtypes[int(jnp.issubdtype(x.dtype,
                                                      jnp.complexfloating))])
        return x
    return jax.tree.map(one, state)


def to_run_precision(state):
    """Every real / complex floating leaf at the run's precision (fp64: the
    matrix's ``_state_run_precision``)."""
    require_x64()
    state = _cast(state, _run_dtypes)
    # an ocean cast to fp32 here gets the slots its builder gives an fp32 one
    for tracers in (("T", "S"), ("T_hat", "S_hat")):
        if hasattr(state, f"{tracers[0]}_lo"):
            from legoesm.ocean.tracer_remainder import seeded
            state = seeded(state, tracers)
    return state


def assert_run_precision(state, where: str) -> None:
    bad = sorted({str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(state)
                  if hasattr(leaf, "dtype")
                  and jnp.issubdtype(leaf.dtype, jnp.inexact)
                  and leaf.dtype not in _run_dtypes})
    if bad:
        raise TypeError(f"{where}: inexact state leaves {bad}, the run is "
                        f"{jnp.dtype(_run_dtypes[0])}")


def rel_drift(initial: float, value: float) -> float:
    """``|value - initial| / |initial|``; NaN for a non-finite value or a
    zero baseline (a zero baseline has no relative drift: the probe is
    wrong, and NaN fails every budget)."""
    if not (math.isfinite(initial) and math.isfinite(value)) or initial == 0.0:
        return math.nan
    return abs(value - initial) / abs(initial)


def _components(x) -> tuple[float, ...]:
    return tuple(float(v) for v in x) if isinstance(x, (tuple, list)) \
        else (float(x),)


def _latch_max(current: float, new: float) -> float:
    """Running max that LATCHES NaN (a transient NaN cannot be forgotten)."""
    if math.isnan(current) or math.isnan(new):
        return math.nan
    return max(current, new)


def _differs(a, b) -> bool:
    """Values differ; a changed tree structure or leaf shape is an error
    (a metadata/structure change is not evolution)."""
    if jax.tree_util.tree_structure(a) != jax.tree_util.tree_structure(b) or \
            [np.shape(x) for x in jax.tree_util.tree_leaves(a)] != \
            [np.shape(x) for x in jax.tree_util.tree_leaves(b)]:
        raise ValueError("the step changed the prognostic tree/shapes")
    return any(_leaf_moved(np.asarray(x), np.asarray(y))
               for x, y in zip(jax.tree_util.tree_leaves(a),
                               jax.tree_util.tree_leaves(b))
               if hasattr(x, "dtype"))


#: a prognostic "moved" when its RMS change exceeds this many ulps of its
#: scale (a round-off-only update is not evolution)
MOVE_ULPS = 64


def _leaf_moved(x, y) -> bool:
    if x.dtype.kind not in "fc":
        return not np.array_equal(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return False
    dx, dy = x[ok], y[ok]
    scale = max(float(np.max(np.abs(dx))), float(np.max(np.abs(dy))), 1e-300)
    if x.dtype in PRECISIONS["fp32"]:
        # near a steady state one fp32 step moves less than 64 ulps
        return not np.array_equal(x, y)
    eps = float(np.finfo(x.dtype).eps)
    return bool(np.sqrt(np.mean(np.abs(dy - dx) ** 2)) > MOVE_ULPS * eps * scale)


def start_fields(fields) -> list:
    """``ProbeResult.fields0``."""
    out = []
    for x in map(np.asarray, jax.tree.leaves(fields)):
        x = np.stack([x.real, x.imag]).ravel()
        out.append([float(np.mean(x)), float(np.mean(x * np.cos(np.arange(x.size)))),
                    float(np.sqrt(np.mean(x ** 2)))])
    return out


#: primitives that move or convert numbers and compute none
_MOVES = frozenset((
    "broadcast_in_dim", "complex", "concatenate", "convert_element_type", "copy",
    "copy_p", "dynamic_slice", "dynamic_update_slice", "gather", "imag", "pad",
    "real", "reshape", "rev", "select_n", "slice", "split", "squeeze",
    "stop_gradient", "transpose"))


def _operations(eqn) -> int:
    """Size of an equation's arithmetic: its largest array, for a contraction
    result times summed length."""
    size = max(int(np.prod(getattr(v.aval, "shape", ())))
               for v in (*eqn.invars, *eqn.outvars))
    if eqn.primitive.name == "dot_general":
        shape = eqn.invars[0].aval.shape
        size = int(np.prod(eqn.outvars[0].aval.shape)) * int(np.prod(
            [shape[i] for i in eqn.params["dimension_numbers"][0][0]]))
    return size


def _inner_jaxprs(eqn) -> list:
    """The traced functions an equation calls (loop bodies, jitted calls)."""
    found = [getattr(x, "jaxpr", x) for v in eqn.params.values()
             for x in (v if isinstance(v, (tuple, list)) else (v,))]
    return [x for x in found if hasattr(x, "eqns")]


def _live(jaxpr, wanted):
    """Equations the wanted results need (the compiler drops the others
    too), last first, and every variable those equations read."""
    used = {v for v, w in zip(jaxpr.outvars, wanted, strict=True)
            if w and isinstance(v, Var)}
    eqns = []
    for eqn in reversed(jaxpr.eqns):
        if eqn.effects or used.intersection(eqn.outvars):
            eqns.append(eqn)
            used.update(v for v in eqn.invars if isinstance(v, Var))
    return eqns, used


def dropped_roundings(closed) -> list[str]:
    """Where a traced step narrows an fp64 number to fp32 with a plain cast, keeps the
    result AND widens it again.  A GPU may skip the rounding for the second use
    (XLA's ``allow_excess_precision``): the state is rounded, and the rest the
    step computes from the wide copy is zero.  The oceans lost 30 times their
    fp32 energy limit that way, on the GPU only.
    ``legoesm.core.precision.round_to`` rounds for certain.  Not followed across
    the edge of a loop or a branch: its operands and results are stored in fp32."""
    narrowed, uses, held = {}, {}, set()

    def dtype(v):
        return str(getattr(v.aval, "dtype", ""))

    def key(env, v):
        if isinstance(v, Var):
            return env.setdefault(v, object())
        if v.aval.shape:                    # jax_use_simplified_jaxpr_constants
            return ("captured", id(v.val))
        number = ("written", str(v.aval), repr(v.val))
        held.add(number)                    # the compiler itself rounds it
        return number

    def captured(f):
        """An array the function captured is one constant wherever it is used."""
        return {v: ("captured", id(c)) for v, c in zip(
            getattr(getattr(f, "jaxpr", None), "constvars", ()), getattr(f, "consts", ()))}

    def walk(jaxpr, env, same, wanted=None):
        eqns, used = _live(jaxpr, wanted or [True] * len(jaxpr.outvars))
        for eqn in reversed(eqns):
            name, read = eqn.primitive.name, [key(env, v) for v in eqn.invars]
            inner = _inner_jaxprs(eqn)
            if (len(inner) == 1 and name not in ("scan", "while", "cond")
                    and len(inner[0].invars) == len(read)
                    and len(inner[0].outvars) == len(eqn.outvars)):
                call = dict(zip(inner[0].invars, read))       # compiled inline
                for f in eqn.params.values():
                    call.update(captured(f))
                walk(inner[0], call, same, [v in used for v in eqn.outvars])
                env.update((o, key(call, v)) for o, v in zip(eqn.outvars, inner[0].outvars)
                           if isinstance(v, Var))
                continue
            fixed = read[1:] if name == "cond" else read[:eqn.params.get("num_consts", 0)]
            for body in inner:                      # a constant stays one inside
                own = {v: k for v, k in zip(body.invars, fixed) if type(k) is tuple}
                walk(body, own, {})
                keep(key(own, v) for v in body.outvars)
            out = key(env, eqn.outvars[0]) if eqn.outvars else None
            if len(eqn.outvars) == 1 and not (inner or eqn.effects):
                # one formula written twice is one value (as compiled)
                out = env[eqn.outvars[0]] = same.setdefault(
                    (name, str(eqn.params), *read), out)
            if name == "reduce_precision" and (
                    eqn.params["exponent_bits"], eqn.params["mantissa_bits"]) == (8, 23):
                held.add(out)
            move = None if name not in _MOVES else out
            if name == "convert_element_type":
                before, after = dtype(eqn.invars[0]), dtype(eqn.outvars[0])
                if (before, after) == ("float64", "float32"):
                    if read[0] not in held:
                        narrowed.setdefault(out, eqn)
                    move = "narrow"
                elif (before, after) == ("float32", "float64"):
                    move = "wide"
            for r in read:
                uses.setdefault(r, []).append(move)

    def keep(values):
        for v in values:
            uses.setdefault(v, []).append(None)

    top = captured(closed)
    walk(closed.jaxpr, top, {})
    keep(key(top, v) for v in closed.jaxpr.outvars)
    found = []
    for value, eqn in narrowed.items():
        todo, seen, ends = [value], set(), set()
        while todo:                          # through reshapes, slices, ...
            v = todo.pop()
            if v in seen:
                continue
            seen.add(v)
            for use in uses.get(v, ()):
                todo.append(use) if type(use) is object else ends.add(use)
        if {"wide", None} <= ends:
            trace = eqn.source_info.traceback
            found.append(next((f"{f.file_name}:{f.line_num}"
                               for f in (trace.frames if trace else ())
                               if "/legoesm/" in f.file_name), "?"))
    return found


def fp64_share(step, state) -> float:
    """Part of the floating-point arithmetic of ``step(state)`` (operations in
    its trace that reach what it returns, loops counted by their length, no
    data movement) that is fp64; 1.0 if a ``while`` loop, whose length the
    trace does not know, computes in fp64.  A step may widen its fp32 state,
    compute in fp64 and round the result back; the dtype of the state cannot
    tell."""
    count = {False: 0, True: 0}

    def walk(jaxpr, times, wanted=None):
        eqns, used = _live(jaxpr, wanted or [True] * len(jaxpr.outvars))
        for eqn in eqns:
            n = times * (eqn.params["length"] if eqn.primitive.name == "scan" else 1)
            subs = _inner_jaxprs(eqn)
            wanted = [v in used for v in eqn.outvars]
            if eqn.primitive.name == "scan":    # a carry another one needs
                body, before = subs[0], None
                carry = body.invars[eqn.params["num_consts"]:][
                    :eqn.params["num_carry"]]
                while wanted != before:
                    before, (_, needs) = wanted, _live(body, wanted)
                    wanted = [w or (i < len(carry) and carry[i] in needs)
                              for i, w in enumerate(wanted)]
            loop, before = eqn.primitive.name == "while", count[True]
            for sub in subs:
                walk(sub, n, wanted if not loop and
                     len(sub.outvars) == len(wanted) else None)
            if loop and count[True] > before:
                count[True] = math.inf
            if subs or eqn.primitive.name in _MOVES:
                continue
            dtypes = [v.aval.dtype for v in (*eqn.invars, *eqn.outvars)
                      if jnp.issubdtype(getattr(v.aval, "dtype", int), jnp.inexact)]
            if dtypes:      # a comparison returns no float and still computes
                count[any(d in PRECISIONS["fp64"] for d in dtypes)] += (
                    n * _operations(eqn))
    # no argument: everything is staged out all the same, and a core that knows
    # the state it last returned (a leapfrog) still gets that one
    traced = jax.make_jaxpr(lambda: step(state))()
    if lost := dropped_roundings(traced):
        raise RuntimeError("fp32 rounding that a GPU skips where it is measured; use "
                           f"legoesm.core.precision.round_to at {lost}")
    walk(traced.jaxpr, 1)
    return 1.0 if count[True] == math.inf else (
        count[True] / max(sum(count.values()), 1))


def _state_fault(state) -> str:
    """The first inexact leaf that is non-finite or off the run precision
    (Python float / complex scalar leaves must be finite too); "" if none."""
    for path, x in jax.tree_util.tree_leaves_with_path(state):
        name = jax.tree_util.keystr(path)
        if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.inexact):
            if x.dtype not in _run_dtypes:
                return f"{name} is {x.dtype}"
        elif not isinstance(x, (float, complex)):
            continue
        if not bool(np.all(np.isfinite(np.asarray(x)))):
            return f"{name} is non-finite"
    return ""


# ``_return_fixer_columns=True`` asks a step for a diagnostic; it fixes nothing.
_FIXER_FIELD = re.compile(
    r"^(?!_return_fixer_columns$).*((^|_)(fix|fixer|anchor)(_|$)|fixer)")


def _is_switch_on(v) -> bool:
    """A truthy bool / integer switch (Python or NumPy scalar, or a 0-d
    bool/int array)."""
    if isinstance(v, (np.ndarray, jax.Array)) and np.ndim(v) == 0 and \
            np.asarray(v).dtype.kind in "biu":
        return bool(np.asarray(v))
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)) and not isinstance(v, float):
        return int(v) != 0
    return False


#: depth bound of the fixer scan; a STRICT scan (the stepped config) that
#: cannot reach every value within it fails closed
FIXER_SCAN_DEPTH = 8


def active_fixers(config, prefix: str = "", _depth: int = 0,
                  _seen=None, strict: bool = False) -> list[str]:
    """Names of every truthy fixer-like field (``fix_*``, ``*fixer*``,
    ``anchor_*``) in a (nested) config: NamedTuple, dataclass, dict, list /
    tuple, SimpleNamespace, any plain object with a ``__dict__``, and a
    function's own default arguments (no ``__wrapped__`` following) and
    closure values (Python or NumPy bool/int switches).  ``strict``: raise
    instead of stopping at the depth bound."""
    import dataclasses
    _seen = set() if _seen is None else _seen
    if config is None or id(config) in _seen or \
            isinstance(config, (str, bytes, float, int, np.ndarray, jax.Array,
                                type)) or inspect.ismodule(config):
        return []
    if _depth > FIXER_SCAN_DEPTH:
        if strict:
            raise ValueError(f"fixer scan cannot reach {prefix!r} (deeper "
                             f"than {FIXER_SCAN_DEPTH})")
        return []
    _seen.add(id(config))
    if hasattr(config, "_asdict"):
        items = config._asdict().items()
    elif dataclasses.is_dataclass(config):
        items = ((f.name, getattr(config, f.name))
                 for f in dataclasses.fields(config))
    elif isinstance(config, dict):
        items = config.items()
    elif isinstance(config, (list, tuple)):
        items = ((str(i), v) for i, v in enumerate(config))
    elif inspect.isfunction(config):
        sig = inspect.signature(config, follow_wrapped=False)
        items = [(k, p.default) for k, p in sig.parameters.items()
                 if p.default is not inspect.Parameter.empty]
        cv = inspect.getclosurevars(config)
        items += list(cv.nonlocals.items())
        # module-level helpers, switches and configs the function reads
        items += [(k, v) for k, v in cv.globals.items()
                  if not (inspect.ismodule(v) or inspect.isclass(v))]
    elif hasattr(config, "__dict__") and not callable(config):
        items = vars(config).items()
    else:
        return []
    out = []
    for k, v in list(items):
        k = str(k)
        if _is_switch_on(v) and _FIXER_FIELD.search(k):
            out.append(prefix + k)
        elif inspect.isfunction(config) and (
                inspect.isfunction(v) or isinstance(v, functools.partial)
                or getattr(v, "__wrapped__", None) is not None):
            continue    # a referenced function: the delegate walk scans it
        elif not _is_switch_on(v):
            out += active_fixers(v, prefix + k + ".", _depth + 1, _seen,
                                 strict)
    return out


#: bound on the delegate walk (functions reachable from the step); the largest,
#: the lat-lon ocean, has 420
REACH_MAX_FUNCTIONS = 800
REACH_MAX_DEPTH = 4


#: only the project's own code is walked and fingerprinted (a third-party
#: helper's defaults/constants change with its version, not with a scheme)
_OWN_CODE = ("legoesm", "scripts", "tests")


def _self_attr(owner, name):
    """``owner.<name>`` as the step would see it -- the INSTANCE's own
    binding first (a constructor-cached ``partial``), then the class --
    without running properties (static lookup)."""
    try:
        attr = inspect.getattr_static(owner, name)
    except AttributeError:
        return None
    if isinstance(attr, (staticmethod, classmethod)):
        attr = attr.__func__
    return attr


def reachable_functions(fn, owner=None, owners: dict | None = None) -> list:
    """Functions reachable from ``fn``: its ``__wrapped__`` layers, closure
    values, referenced module globals, and ``self.<name>`` methods looked up
    on the receiver -- the model for its own methods, the captured object
    for a method reached through it (``duo.step`` -> ``self._advance``) --
    to a bounded depth.  ``owners`` (optional) receives ``id(f) -> receiver``
    for every reached method. A 0–1 breadth-first walk visits each function
    at its minimum depth, independent of closure/global enumeration order.
    Partial/JIT/decorator unwrap edges retain depth; delegate edges consume one level. Duplicate
    queue entries are checked on dequeue, never on enqueue. The bounded
    result retains functions while their identities are in ``seen``; an
    overfull result is refused rather than silently truncated."""
    out, seen, sources = [], set(), {}
    frontier = deque((f, 0, owner) for f in _wrapper_chain(fn))
    while frontier:
        f, d, own = frontier.popleft()
        bound_self = getattr(f, "__self__", None)
        if inspect.ismethod(f) and not inspect.isclass(bound_self):
            own = bound_self                     # bound method: its receiver
        f = getattr(f, "__func__", f)            # bound method -> function
        if not inspect.isfunction(f) and not isinstance(f, functools.partial) \
                and getattr(f, "__wrapped__", None) is not None:
            frontier.appendleft((f.__wrapped__, d, own))  # jax.jit & co.
            continue
        if isinstance(f, functools.partial):
            if id(f) not in seen:
                if len(out) >= REACH_MAX_FUNCTIONS:
                    raise RuntimeError(f"reachable function scan exceeds "
                                       f"{REACH_MAX_FUNCTIONS}; cannot attest "
                                       "scheme or fixers")
                seen.add(id(f))
                out.append(f)           # its bound arguments are scanned
                frontier.appendleft((f.func, d, own))
            continue
        # one visit per (function, receiver): two instances sharing a
        # method (split-step pre/post stages) are both walked
        if not inspect.isfunction(f) or (id(f), id(own)) in seen or \
                not (f.__module__ or "").startswith(_OWN_CODE):
            continue
        if len(out) >= REACH_MAX_FUNCTIONS:
            raise RuntimeError(f"reachable function scan exceeds "
                               f"{REACH_MAX_FUNCTIONS}; cannot attest "
                               "scheme or fixers")
        seen.add((id(f), id(own)))
        out.append(f)
        if owners is not None:
            owners.setdefault(id(f), []).append(own)
        # a functools.wraps layer is no delegate: what it wraps keeps the depth
        # and the receiver (so it is not walked again as a closure value below)
        wrapped = _wrapper_chain(getattr(f, "__wrapped__", None))
        frontier.extendleft((g, d, own) for g in reversed(wrapped))
        if d >= REACH_MAX_DEPTH:
            continue
        nxt = []
        cv, names = _source_reads(f, sources)
        if cv is not None:
            nxt += [(v, None) for v in cv.nonlocals.values()
                    if callable(v) and all(v is not g for g in wrapped)]
            # methods of captured OBJECTS the function calls (a probe
            # trampoline ``lambda: duo.step(...)`` captures ``duo``); the
            # object is the receiver of what they reach in turn
            for obj in cv.nonlocals.values():
                if inspect.isfunction(obj) or inspect.ismodule(obj) or \
                        inspect.isclass(obj) or callable(obj) or \
                        isinstance(obj, (bool, int, float, str, bytes,
                                         type(None))):
                    continue
                for name in names:
                    attr = _self_attr(obj, name)
                    if inspect.isfunction(attr) or inspect.ismethod(attr) or \
                            isinstance(attr, functools.partial) or \
                            getattr(attr, "__wrapped__", None) is not None:
                        nxt.append((attr, obj))
            nxt += [(v, None) for v in cv.globals.values()
                    if inspect.isfunction(v) or isinstance(v, functools.partial)
                    or getattr(v, "__wrapped__", None) is not None]
            # module-qualified helpers (``mod.helper(...)``)
            for mod in (v for v in (*cv.globals.values(),
                                    *cv.nonlocals.values())
                        if inspect.ismodule(v)):
                for name in names:
                    attr = getattr(mod, name, None)
                    if inspect.isfunction(attr) or \
                            isinstance(attr, functools.partial) or \
                            getattr(attr, "__wrapped__", None) is not None:
                        nxt.append((attr, None))
        if own is not None:
            for name in names:
                attr = _self_attr(own, name)
                if inspect.isfunction(attr) or inspect.ismethod(attr) or \
                        isinstance(attr, functools.partial) or \
                        getattr(attr, "__wrapped__", None) is not None:
                    nxt.append((attr, own))
        frontier.extend((g, d + 1, o) for g, o in nxt)
    return out


def _code_constants(function, sources=None, *, source_root=False):
    """Source literals, independent of bytecode folding and Python minor.

    Docstrings and annotations are excluded, including nested definitions.
    Operators and their expression tree remain exact too. Positions never
    enter the hash (f-string positions changed in Python 3.12). The complete
    file must compile to the running code object; stale source is refused.
    Bytecode is used only for that check, never as the fingerprint payload.
    """
    import ast
    code = function.__code__
    sources = {} if sources is None else sources
    try:
        filename = inspect.getsourcefile(code)
        if filename not in sources:
            text = Path(filename).read_bytes()
            tree = ast.parse(text, filename=filename)
            def codes(c):
                yield c
                for value in c.co_consts:
                    if inspect.iscode(value):
                        yield from codes(value)
            compiled = list(codes(compile(text, code.co_filename, "exec",
                                          dont_inherit=True, optimize=-1)))
            sources[filename] = tree, compiled
        tree, compiled = sources[filename]
    except (OSError, IOError, TypeError, SyntaxError) as exc:
        raise ValueError(f"source unavailable for {function.__qualname__}") from exc
    if not any(c == code for c in compiled):
        raise ValueError(f"source stale or transformed for {function.__qualname__}")
    if code.co_name == "<lambda>":
        roots = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda)
                 and n.lineno == code.co_firstlineno]
    else:
        roots = [n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name == code.co_name and
                 min([n.lineno] + [d.lineno for d in n.decorator_list]) ==
                 code.co_firstlineno]
    if len(roots) != 1:
        raise ValueError(f"source ambiguous for {function.__qualname__}")
    if source_root:
        return roots[0]
    def visit(node):
        if not isinstance(node, ast.AST):
            return node
        if type(node).__name__ == "TypeAlias":
            return None
        if isinstance(node, ast.Constant):
            return ("literal", type(node.value).__name__, repr(node.value))
        fields = []
        for field, value in ast.iter_fields(node):
            if field in ("annotation", "returns", "type_params", "type_comment"):
                continue
            children = value if isinstance(value, list) else [value]
            if field == "body" and isinstance(node, (
                    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if children and isinstance(children[0], ast.Expr) and \
                        isinstance(children[0].value, ast.Constant) and \
                        isinstance(children[0].value.value, str):
                    children = children[1:]
            nested = [visit(child) for child in children]
            if nested:
                fields.append((field, nested))
        return (type(node).__name__, fields)
    return visit(roots[0])


def _source_reads(f, sources=None):
    """Direct source names and attributes; no local alias/data-flow analysis."""
    import ast
    root = _code_constants(f, sources, source_root=True)
    nodes = []
    def walk(node):
        nodes.append(node)
        for field, value in ast.iter_fields(node):
            if field in ("annotation", "returns", "type_params", "type_comment"):
                continue
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    walk(child)
    walk(root)
    cells = {k: c.cell_contents for k, c in
             zip(f.__code__.co_freevars, f.__closure__ or ())}
    names = {n.id for n in nodes if isinstance(n, ast.Name)}
    attrs = {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    return SimpleNamespace(nonlocals=cells, globals={
        k: f.__globals__[k] for k in sorted(names)
        if k in f.__globals__ and k not in cells}), attrs


#: call sites that pass a fixer ON inside a branch the probe config keeps
#: dead, reviewed: ``"<module>.<qualname>"`` -> the guarding config switch
#: (itself checked by the strict config scan)
_GUARDED_FIXER_CALLS = {
    # (guard parameter of that function, the ONE callee whose fixer call is
    # exempt, reviewed reason); the guard is ENFORCED: its default must be
    # 0 and no reached call or partial may bind it non-zero
    "legoesm.core.fv3_dynamics.fv_dynamics_step": (
        "consv_te", "close_out_pt",
        "close_out_pt(fixer_on=True) runs only under |consv_te| > "
        "consv_min (FV3's total-energy fixer)"),
}


def _guarded_exempt(finding: str) -> bool:
    """A call-site finding that is the reviewed guarded call (same caller,
    same callee)."""
    caller, _, rest = finding.partition(": call passes ")
    entry = _GUARDED_FIXER_CALLS.get(caller)
    return entry is not None and rest.endswith(f"(to {entry[1]})")


def guarded_call_failures(reach, owner) -> list[str]:
    """Each allow-listed guarded fixer call: its guard stays OFF."""
    errs = []
    for f in reach:
        if isinstance(f, functools.partial):
            continue
        key = f"{f.__module__}.{f.__qualname__}"
        if key not in _GUARDED_FIXER_CALLS:
            continue
        guard = _GUARDED_FIXER_CALLS[key][0]
        for g in reach:                  # partials binding the guard
            if isinstance(g, functools.partial) and \
                    inspect.unwrap(getattr(g.func, "__func__", g.func)) is f:
                try:
                    b = inspect.signature(f).bind_partial(
                        *g.args, **g.keywords).arguments
                except TypeError:
                    b = dict(g.keywords)
                if b.get(guard, 0) != 0:
                    errs.append(f"{key}: a partial binds {guard}="
                                f"{b[guard]!r}")
        p = inspect.signature(f).parameters.get(guard)
        if p is None or p.default != 0:
            errs.append(f"{key}: guard {guard} default is not 0")
        errs += callsite_fixers(reach, owner,
                                field=re.compile(rf"^{guard}$"), nonzero=True)
    return errs


def _delegate_fixers(f) -> list[str]:
    """Fixer switches of a reached delegate: its SCALAR defaults (a
    config-object default is the caller's to override -- an omitted
    argument is caught at the call site), and every value it reads from its
    closure or module (deep)."""
    out = active_fixers(_scalar_defaults(f))
    try:
        cv = inspect.getclosurevars(f)
    except (TypeError, ValueError):
        return out
    read = {**cv.nonlocals,
            **{k: v for k, v in cv.globals.items()
               if not (inspect.ismodule(v) or inspect.isclass(v))}}
    read = {k: v for k, v in read.items()
            if not (inspect.isfunction(v) or isinstance(v, functools.partial)
                    or getattr(v, "__wrapped__", None) is not None)}
    return out + active_fixers(read) + module_attr_fixers(f)


def module_attr_fixers(f) -> list[str]:
    """Fixer switches read as ``module.attr`` (``if options.fix_mass:``)."""
    try:
        cv = inspect.getclosurevars(f)
    except (TypeError, ValueError):
        return []
    out = []
    for mname, mod in (*cv.globals.items(), *cv.nonlocals.items()):
        if not inspect.ismodule(mod):
            continue
        for n in f.__code__.co_names:
            v = getattr(mod, n, None) if hasattr(mod, n) else None
            if _FIXER_FIELD.search(n) and _is_switch_on(v):
                out.append(f"{mname}.{n}")
    return out


def _scalar_defaults(f) -> dict:
    """Scalar default arguments of ``f``."""
    out = {}
    try:
        for k, p in inspect.signature(f, follow_wrapped=False) \
                .parameters.items():
            if p.default is not inspect.Parameter.empty:
                out[k] = p.default
    except (TypeError, ValueError):
        pass
    return {k: v for k, v in out.items()
            if isinstance(v, (bool, int, np.bool_, np.integer))
            or (isinstance(v, (np.ndarray, jax.Array)) and np.ndim(v) == 0)}


def callsite_fixers(fns, owner=None, field=None, nonzero=False,
                    built_configs: list | None = None,
                    owners: dict | None = None) -> list[str]:
    """Fixer-like keyword arguments passed as a truthy LITERAL at a call
    site inside any of ``fns`` (``advance(s, dt, fix_mass=True)``)."""
    import ast
    import textwrap
    out = []
    default_owner = owner
    visits: dict = {}
    for f in fns:
        if isinstance(f, functools.partial):
            continue
        # the receiver this visit of the method was reached through (a
        # captured adapter; one entry per receiver)
        k = visits.get(id(f), 0)
        visits[id(f)] = k + 1
        rcvs = (owners or {}).get(id(f)) or []
        owner = rcvs[k] if k < len(rcvs) and rcvs[k] is not None \
            else default_owner
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        except (OSError, TypeError, SyntaxError):
            continue
        try:
            nonlocal_vals = inspect.getclosurevars(f).nonlocals
        except (TypeError, ValueError):
            nonlocal_vals = {}
        scope = {**getattr(f, "__globals__", {}), **nonlocal_vals}

        def value(node):
            """A literal, or a (dotted) name resolved in the function's
            module/closure scope (``options.FIX_MASS``); else unknown."""
            if isinstance(node, ast.Constant):
                return True, node.value
            if isinstance(node, ast.Name) and node.id in scope:
                return True, scope[node.id]
            if isinstance(node, ast.Attribute) and owner is not None and \
                    isinstance(node.value, ast.Name) and \
                    node.value.id == "self" and \
                    _self_attr(owner, node.attr) is not None:
                attr = _self_attr(owner, node.attr)
                try:
                    raw = inspect.getattr_static(owner, node.attr)
                except AttributeError:
                    raw = None
                if isinstance(attr, functools.partial) or \
                        isinstance(raw, staticmethod) or \
                        node.attr in getattr(owner, "__dict__", {}):
                    return True, attr       # no implicit self argument
                return True, ("self", attr)
            if isinstance(node, ast.Attribute):
                ok, base = value(node.value)
                if ok and hasattr(base, node.attr):
                    return True, getattr(base, node.attr)
            return False, None

        def truthy(v):
            try:
                return bool(v) and v is not None and \
                    isinstance(v, (bool, int, float, np.bool_, np.integer))
            except Exception:
                return False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            named = [(kw.arg, kw.value) for kw in node.keywords if kw.arg]
            ok, callee = value(node.func)
            drop = 0
            if ok and isinstance(callee, tuple) and callee[:1] == ("self",):
                callee, drop = callee[1], 1         # self.method(...): skip self
            sig = None
            if ok and callable(callee):     # positional args by parameter
                try:
                    sig = inspect.signature(callee)
                    params = list(sig.parameters)[drop:]
                except (TypeError, ValueError):
                    params = []
                named += list(zip(params, node.args))
            cname = getattr(callee, "__name__", type(callee).__name__) \
                if ok else "?"
            if field is None and sig is not None and not any(
                    isinstance(a, ast.Starred) for a in node.args) and \
                    not any(kw.arg is None for kw in node.keywords):
                # an OMITTED argument falls back to the callee's default:
                # a fixer-enabled config default then runs in the probe
                bound = {n for n, _ in named}
                for pname, prm in list(sig.parameters.items())[drop:]:
                    if pname in bound or \
                            prm.default is inspect.Parameter.empty or \
                            prm.kind in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD):
                        continue
                    try:
                        hot = active_fixers(prm.default)
                    except Exception:
                        hot = []
                    if hot and not _is_switch_on(prm.default):
                        out.append(f"{f.__module__}.{f.__qualname__}: call "
                                   f"to {cname} omits {pname}, whose default "
                                   f"has fixers ON {hot}")
            if field is None:
                for arg, vnode in named:
                    # a SHARED config object passed by name
                    # (``config=options.DEFAULT_CONFIG``): scan + fingerprint
                    if isinstance(vnode, (ast.Attribute, ast.Name)):
                        okv, obj = value(vnode)
                        if not okv:
                            continue
                        if isinstance(obj, tuple) and obj[:1] == ("self",):
                            obj = obj[1]
                        if owner is not None and \
                                obj is getattr(owner, "config", None):
                            continue        # self.config: the scanned one
                        if callable(obj) or inspect.ismodule(obj) or not (
                                (type(obj).__module__ or "").startswith(
                                    _OWN_CODE)
                                or isinstance(obj, (dict, SimpleNamespace))
                                or hasattr(obj, "_asdict")
                                or (dataclasses.is_dataclass(obj)
                                    and not isinstance(obj, type))):
                            continue
                        try:
                            hot = active_fixers(obj)
                        except Exception:
                            hot = []
                        if hot:
                            out.append(f"{f.__module__}.{f.__qualname__}: "
                                       f"call to {cname} passes {arg}="
                                       f"{ast.unparse(vnode)} with fixers "
                                       f"ON {hot}")
                        if built_configs is not None:
                            try:
                                built_configs.append(
                                    (ast.unparse(vnode),
                                     repr(_canonical(obj))))
                            except ValueError:
                                built_configs.append((ast.unparse(vnode), "?"))
                        continue
                    # a config BUILT at the call (``config=OceanConfig()``)
                    # instead of forwarding the scanned one: build it (a
                    # project class with literal arguments) and scan it
                    if not isinstance(vnode, ast.Call):
                        continue
                    okc, ctor = value(vnode.func)
                    if not (okc and inspect.isclass(ctor) and
                            (ctor.__module__ or "").startswith(_OWN_CODE)):
                        continue
                    if not all(isinstance(x, ast.Constant) for x in
                               (*vnode.args,
                                *(k.value for k in vnode.keywords))) or \
                            any(k.arg is None for k in vnode.keywords):
                        continue
                    try:
                        built = ctor(*(x.value for x in vnode.args),
                                     **{k.arg: k.value.value
                                        for k in vnode.keywords})
                        hot = active_fixers(built)
                    except Exception:
                        continue
                    if built_configs is not None:
                        try:
                            built_configs.append(
                                (ctor.__qualname__, repr(_canonical(built))))
                        except ValueError:
                            built_configs.append((ctor.__qualname__, "?"))
                    if hot:
                        out.append(f"{f.__module__}.{f.__qualname__}: call "
                                   f"to {cname} builds {arg}="
                                   f"{ctor.__name__}(...) with fixers ON "
                                   f"{hot}")
            for arg, vnode in named:
                if not (field or _FIXER_FIELD).search(arg):
                    continue
                ok, v = value(vnode)
                if isinstance(v, tuple) and v[:1] == ("self",):
                    v = v[1]
                if ok and (truthy(v) or (nonzero and isinstance(
                        v, (float, np.floating)) and v != 0.0)):
                    out.append(f"{f.__module__}.{f.__qualname__}: call "
                               f"passes {arg}={v!r} (to {cname})")
    return out


def _selector_globals(f, sources=None) -> dict:
    """Module-level plain values a function reads (``REMAP_ORDER = 3``)."""
    cv, names = _source_reads(f, sources)
    g = dict(cv.globals)
    # values captured from an enclosing factory (``make_advance(order)``)
    g.update({f"<closure>.{k}": v for k, v in cv.nonlocals.items()})
    # ``mod.REMAP_ORDER``: plain attributes of modules the function reads
    for mname, mod in (*cv.globals.items(), *cv.nonlocals.items()):
        if inspect.ismodule(mod):
            for n in names:
                if n in vars(mod):
                    g[f"{mname}.{n}"] = vars(mod)[n]
    out = {}
    for k, v in g.items():
        if v is _PUBLIC_JAX_ARRAY:
            out[k] = ("public class", "jax.Array")
        elif isinstance(v, (bool, int, float, complex, str, bytes, tuple,
                            frozenset, type(None), np.generic)):
            try:
                out[k] = _canonical(v)
            except ValueError:
                out[k] = ("unfingerprintable", type(v).__qualname__)
    return out


def _defaults_fingerprint(fns) -> list:
    """(qualname, defaults, literal constants) of each function, for the
    variant digest: a scheme selector in a default OR hard-coded in a
    delegate body changes the digest."""
    out = []
    sources = {}
    for f in fns:
        if isinstance(f, functools.partial):
            def canon(v):
                try:
                    return repr(_canonical(v))
                except ValueError:      # bound grids/meshes: type only
                    return ("unfingerprintable", type(v).__qualname__)
            out.append(("partial",
                        f"{getattr(f.func, '__module__', '')}."
                        f"{getattr(f.func, '__qualname__', '')}",
                        [canon(a) for a in f.args],
                        sorted((k, canon(v)) for k, v in f.keywords.items())))
            continue
        consts = _code_constants(f, sources)
        try:
            params = inspect.signature(f, follow_wrapped=False).parameters
        except (TypeError, ValueError):
            continue
        d = {}
        for k, p in params.items():
            if p.default is inspect.Parameter.empty:
                continue
            try:
                d[k] = _canonical(p.default)
            except ValueError:
                d[k] = ("unfingerprintable", type(p.default).__qualname__)
        out.append((f"{f.__module__}.{f.__qualname__}", sorted(d.items()),
                    consts, sorted(_selector_globals(f, sources).items())))
    return sorted(out, key=repr)


def _wrapper_chain(fn) -> list:
    """``fn`` and every function it wraps (``__wrapped__``), outermost first."""
    chain = []
    while fn is not None and fn not in chain:
        chain.append(fn)
        fn = getattr(fn, "__wrapped__", None)
    return chain


def _rounded_floats(array):
    """Eight significant digits relative to the field maximum, read-only.

    The exponent is retained, so uniform scaling is not hidden. Changes of
    1e-6 of the field maximum remain visible; smaller elements are resolved
    against that maximum, not their individual magnitude. Quantisation has
    bin boundaries; it is a portability tripwire, not approximate equality.
    Binary prescaling avoids decimal overflow/underflow, even for subnormals.
    """
    from decimal import Decimal, localcontext

    a = np.asarray(array)
    parts = np.stack((a.real, a.imag), axis=-1) if a.dtype.kind == "c" else a
    finite = np.isfinite(parts)
    # Keep nonfinite positions, signs and NaN payloads exact, while finite
    # entries beside them still get the same roundoff treatment.
    tags = (None if np.all(finite) else
            np.ascontiguousarray(np.where(finite, 0, parts)).tobytes().hex())
    parts = np.asarray(np.where(finite, parts, 0), dtype=np.float64)
    maximum = float(np.max(np.abs(parts))) if parts.size else 0.0
    if maximum == 0:
        return (0, np.zeros(parts.shape, dtype="<i8"), tags)
    # Round the maximum before choosing the decade (1 +/- 1 ulp agrees).
    exponent = int(f"{maximum:.7e}".split("e")[1]) - 7
    binary_exponent = math.frexp(maximum)[1]
    with localcontext() as ctx:
        ctx.prec = 50
        quantum = float(Decimal(10) ** exponent /
                        Decimal(2) ** binary_exponent)
    coefficients = np.rint(np.ldexp(parts, -binary_exponent) / quantum)
    return exponent, coefficients.astype("<i8"), tags


def _canonical(obj, _depth: int = 0):
    """A repr-independent serialisation of a config: every non-None
    NamedTuple / dataclass field (``repr=False`` included), dict items,
    namespace / plain-object attributes, array shape+dtype+bytes digest;
    an object whose identity cannot be established is refused."""
    import dataclasses
    import hashlib
    if _depth > 8:
        raise ValueError("config too deep to fingerprint")
    if obj is _PUBLIC_JAX_ARRAY:
        return ("public class", "jax.Array")
    if isinstance(obj, (float, complex, np.floating, np.complexfloating)):
        exponent, coefficients, tags = _rounded_floats(np.asarray(obj))
        value = (type(obj).__name__, exponent, coefficients.tolist())
        return value if tags is None else value + (("nonfinite", tags),)
    if obj is None or isinstance(obj, (bool, int, str, np.bool_, np.integer)):
        return repr(obj)
    if isinstance(obj, (np.ndarray, jax.Array)):
        a = np.asarray(obj)
        if a.dtype.hasobject:
            raise ValueError("object-dtype array in a config: no stable "
                             "fingerprint")
        exponent = None
        tags = None
        if (a.ndim and a.dtype.kind in "fc"
                and _run_dtypes != PRECISIONS["fp64"]):
            # grid metrics computed in 32 bit differ in the last bit between
            # two NumPy versions: test_fp32_arrays_are_those_of_the_fp64_run
            # compares the values with those the fp64 digest binds
            return ("array", a.shape, repr(a.dtype.descr))
        if a.dtype.kind in "fc":
            exponent, data, tags = _rounded_floats(a)
        else:
            data = a
        value = ("array", a.shape, repr(a.dtype.descr), exponent,
                 hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest())
        return value if tags is None else value + (("nonfinite", tags),)
    if isinstance(obj, (list, tuple)) and not hasattr(obj, "_asdict"):
        return (type(obj).__name__, [_canonical(v, _depth + 1) for v in obj])
    if hasattr(obj, "_asdict") and not inspect.isclass(obj):
        values = obj._asdict()
        from legoesm.grids.icon_grid import ICONGrid
        if type(obj) is ICONGrid:
            values["pos_on_tplane_e_xy"] = np.stack((
                values.pop("pos_on_tplane_e_x"),
                values.pop("pos_on_tplane_e_y")), axis=-1)
        items = values.items()
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        items = ((f.name, getattr(obj, f.name))
                 for f in dataclasses.fields(obj))
    elif isinstance(obj, dict):
        items = obj.items()
    elif inspect.isfunction(obj) or inspect.isclass(obj):
        return ("callable", f"{obj.__module__}.{obj.__qualname__}")
    elif hasattr(obj, "__dict__") and not callable(obj):
        items = vars(obj).items()
    else:
        raise ValueError(f"cannot fingerprint config value of type "
                         f"{type(obj).__name__}")
    return (type(obj).__qualname__,
            sorted((repr(k), _canonical(v, _depth + 1))
                   for k, v in items if v is not None))


def config_digest(config) -> str:
    """Digest of the stepped config's canonical serialisation: the stepped
    scheme's identity (non-None fields, including repr-hidden ones).
    Adding an unset field is inert; setting or unsetting a value changes it."""
    import hashlib
    return hashlib.sha256(repr(_canonical(config)).encode()).hexdigest()[:10]


def _mesh_file(level):
    return Path(__file__).resolve().parents[2] / "tests/dycore_gate/meshes" / f"voronoi{level}.npz"


def probe_mesh(level):
    """The production saved-mesh loader; never generate geometry on load."""
    from legoesm.grids.voronoi_mesh_file import load_voronoi_mesh
    return load_voronoi_mesh(_mesh_file(level))


def mesh_sha(level):
    import hashlib
    return hashlib.sha256(_mesh_file(level).read_bytes()).hexdigest()


def integrate(name: str, *, variant: str, state, diags: Callable,
              evolving: Callable, n_steps: int, dt: float, model=None,
              step_fn: Callable | None = None, solver: str | None = None,
              config=None, calls: Callable | None = None, notes: str = "",
              energy_diagnostic: str = "exact",
              step_work: Callable | None = None,
              momentum: Callable | None = None) -> ProbeResult:
    """Step ``n_steps`` times, tracking the max relative mass/energy drift
    over EVERY step.  ``diags(state) -> (mass, energy)``; ``energy`` may be a
    tuple of separately conserved quantities (e.g. ocean heat, salt): its
    drift is the max over the components, so they cannot cancel.
    Optional ``step_work(before, after, dt)`` returns external work [J]
    for a single-component energy budget: positive INTO the domain, so the
    residual is E(t) - E(0) - accumulated work. It never changes the state.
    ``momentum(state) -> (components, scale)``: the momentum integrals and
    sum(r dm) (:func:`_axial_momentum`).

    The stepped solver is ``model``: its class's own ``step`` is called
    (``type(model).step``) and its identity is ``solver_id(model)``.  Only a
    FUNCTION core passes ``step_fn`` + ``solver`` (the caller proves that
    ``step_fn`` invokes ``solver``).  Every returned state must be finite and
    fp64 (latched), and each item of ``evolving(state)`` -- the prognostic
    fields -- must change over the run (a no-op step fails)."""
    require_x64()
    if not (type(n_steps) is int and n_steps >= 1
            and math.isfinite(dt) and dt > 0):
        raise ValueError(f"{name}: need n_steps >= 1 and finite dt > 0")
    if energy_diagnostic not in ENERGY_DIAGNOSTICS:
        raise ValueError(f"{name}: energy_diagnostic {energy_diagnostic!r}")
    if model is not None:
        if step_fn is not None or solver is not None:
            raise ValueError(f"{name}: pass model OR step_fn+solver")
        solver = solver_id(model)
        step = type(model).step.__get__(model)
        step_config = getattr(model, "config", None)
        step_callable = type(model).step

    elif step_fn is not None and solver is not None:
        # a FUNCTION core: the caller must hand an observed call counter of
        # the registered function (``count_calls``), checked every step
        # (after the fixer scan below)
        _inner = step_fn

        def step(st, dt_):
            before = calls()
            out = _inner(st, dt_)
            if calls() != before + 1:
                raise RuntimeError(f"{name}: the step did not call {solver} "
                                   f"exactly once")
            return out
        step_config = config
        step_callable = step_fn
        # the configs a function core closes over must show no fixer
        cv = inspect.getclosurevars(step_fn)
        for v in list(cv.nonlocals.values()):
            for inner in ([v] + list(inspect.getclosurevars(v).nonlocals
                                     .values()) if callable(v)
                          and hasattr(v, "__code__") else [v]):
                on = active_fixers(inner)
                if on:
                    raise RuntimeError(f"{name}: conservation fixers ON in "
                                       f"the function core's config: {on}")
    else:
        raise ValueError(f"{name}: no solver to step")
    if step_config is None:
        raise ValueError(f"{name}: the stepped core exposes no config; the "
                         f"gate cannot attest its scheme or fixers")
    # the stepped config (strict: fail closed) AND every layer of the callable
    # that actually steps (its own defaults and closure values)
    on = active_fixers(step_config, strict=True)
    # the INSTANCE: its own bindings (constructor-cached partials) win
    owner = model
    owners: dict = {}
    reach = reachable_functions(step_callable, owner, owners)
    if model is None and getattr(calls, "core", None) is not None:
        reach += reachable_functions(calls.core, None, owners)
    top = set(_wrapper_chain(step_callable))
    if model is None:
        top |= set(_wrapper_chain(getattr(calls, "core", None)))
    for f in reach:
        if isinstance(f, functools.partial):
            try:                       # positional bindings by NAME too
                bound = dict(inspect.signature(f.func).bind_partial(
                    *f.args, **f.keywords).arguments)
            except (TypeError, ValueError):
                bound = dict(f.keywords)
            on += [f"partial-bound {k}" for k in active_fixers(bound)]
            continue
        if f in top:
            # the stepping callable's own layers: deep (config defaults too)
            on += [f"step default {k}" for k in active_fixers(f)]
            on += [f"module switch {k}" for k in module_attr_fixers(f)]
        else:
            # a reached delegate: its SCALAR switches (defaults, captured
            # and module values). A config-object default is overridden by
            # the caller's config, which is scanned at the call/config level
            on += [f"delegate {f.__qualname__} {k}"
                   for k in _delegate_fixers(f)]
    built_configs: list = []
    on += [c for c in callsite_fixers(reach, owner,
                                      built_configs=built_configs,
                                      owners=owners)
           if not _guarded_exempt(c)]
    # 3 scalar selectors cached on a receiver (``self.remap_order = 3``)
    #   and read by a reached method enter the digest
    visits: dict = {}
    for f in reach:
        if isinstance(f, functools.partial):
            continue
        k = visits.get(id(f), 0)
        visits[id(f)] = k + 1
        rcvs = owners.get(id(f)) or []
        rcv = rcvs[k] if k < len(rcvs) else None
        if rcv is None or not hasattr(rcv, "__dict__"):
            continue
        for n in _source_reads(f)[1]:
            v = vars(rcv).get(n)
            if isinstance(v, (bool, int, float, str, np.bool_, np.integer,
                              np.floating)):
                built_configs.append((f"{type(rcv).__qualname__}.{n}",
                                      repr(_canonical(v))))
    on += guarded_call_failures(reach, owner)
    if model is not None:
        # switches cached on the INSTANCE (``self._fix_mass = True``)
        flags = {k: v for k, v in vars(model).items()
                 if isinstance(v, (bool, int, np.bool_, np.integer))
                 or (isinstance(v, (np.ndarray, jax.Array))
                     and np.ndim(v) == 0)} \
            if hasattr(model, "__dict__") else {}
        on += [f"instance attribute {k}" for k in active_fixers(flags)]
    if model is not None and "step" in getattr(model, "__dict__", {}):
        raise RuntimeError(f"{name}: the model carries an instance-level "
                           f"step; the probe runs the class step, so the "
                           f"instance one would run unprobed")
    if model is None and (calls is None
                          or getattr(calls, "target", None) != solver):
        if on:
            raise RuntimeError(f"{name}: conservation fixers ON in the "
                               f"stepped config: {on}")
        raise ValueError(f"{name}: a function core needs calls= from "
                         f"count_calls() on {solver}")
    if on:
        raise RuntimeError(f"{name}: conservation fixers ON in the stepped "
                           f"config: {on}")
    # the variant ends with the digest of the ACTUAL stepped config: a
    # scheme switch flipped under an unchanged probe label is a new variant
    # defaults of every delegate the step can reach (self.<method>, module
    # helpers, closures, the counted core): a scheme selector flipped in
    # a helper is a new variant
    defaults = _defaults_fingerprint(reach) + sorted(built_configs)
    # the class/function that DEFINED the stepping code: a borrowed
    # implementation (``Approved.step = Other.step``) is a different scheme
    raw = inspect.unwrap(step_callable)
    impl = f"{raw.__module__}.{raw.__qualname__}"
    level = {"nh_icon": 3, "ocean_mpas": 3, "sw_mpas": 4,
             "pe_mpas": 4, "nh_mpas": 4}.get(name)
    mesh_id = mesh_sha(level) if level is not None else None
    variant = (f"{variant} "
               f"cfg={config_digest((step_config, repr(defaults), impl, mesh_id))}")
    assert_run_precision(state, f"{name} initial state")
    if _state_fault(state):
        raise ValueError(f"{name}: initial state: {_state_fault(state)}")
    if not evolving(state):
        raise ValueError(f"{name}: evolving() names no prognostic field")
    def wide(st):               # diagnostics always summed in fp64
        return _cast(st, PRECISIONS["fp64"])
    fields0 = start_fields(evolving(wide(state)))
    m0, *_ = _components(diags(wide(state))[0])
    e0 = _components(diags(wide(state))[1])
    p0, p_scale = momentum(wide(state)) if momentum else ((), math.nan)
    p_max = 0.0 if momentum else math.nan
    if not e0:
        raise ValueError(f"{name}: empty energy diagnostic")
    if step_work is not None and len(e0) != 1:
        raise ValueError(f"{name}: step work needs one energy component")
    work = raw_max = 0.0
    m_max = e_max = 0.0
    m_rel = e_rel = 0.0
    e_comp = [0.0] * len(e0)
    fault = ""
    def _schema(st):
        return {jax.tree_util.keystr(p): (np.shape(x), getattr(x, "dtype", None))
                for p, x in jax.tree_util.tree_leaves_with_path(st)}
    # reference = the schema after the FIRST step (a lane may normalise its
    # carry once, e.g. the km=1 duo SW stepper drops the unused `w`); every
    # leaf it shares with the initial state must keep its shape and dtype
    schema_ref = None
    schema0 = _schema(state)
    t0 = time.time()
    # liveness: step 1 must move SOME declared prognostic (from rest, a
    # field driven by another -- e.g. salt advected by a flow that starts
    # at zero -- may only start on step 2); every later step must move
    # EVERY declared prognostic -- in fp32 SOME, and every one at least once
    # in the run: a slow field (ocean salt) may move less than one fp32 ulp
    # in a single step
    fp32 = _run_dtypes != PRECISIONS["fp64"]
    live = True
    ever = [False] * len(evolving(state))
    share = 0.0 if fp32 else math.nan
    for i in range(n_steps):
        if fp32 and i < 2:          # a leapfrog starts with another step
            # a copy of the model: its attributes would keep traced values.
            # The cube's ``step`` reads its sub-step count on the host; its
            # one-step segment is the same step without that
            m = copy.copy(model)
            share = max(share, fp64_share(
                m.make_segment_fn(1, dt).raw if hasattr(m, "make_segment_fn")
                else functools.partial(type(m).step, m, dt=dt)
                if m is not None else lambda s: step(s, dt), state))
        prev = state
        state = step(state, dt)
        moved = [_differs(x, y) for x, y in
                 zip(evolving(prev), evolving(state), strict=True)]
        live = live and (any if i == 0 or fp32 else all)(moved)
        ever = [a or b for a, b in zip(ever, moved, strict=True)]
        # latched: non-finite, non-fp64, or any leaf whose dtype/shape
        # changed (e.g. a float prognostic replaced by an int array)
        sch = _schema(state)
        if schema_ref is None:
            schema_ref = sch
        changed = [k for k, v in sch.items()
                   if v != (schema0.get(k, v) if i == 0 else schema_ref.get(k))]
        fault = fault or _state_fault(state) or (
            f"shape/dtype of {changed or 'the tree'} changed"
            if changed or sch.keys() != schema_ref.keys() else "")
        fault = fault and (fault if ": step" in fault
                           else f"{fault}: step {i + 1}")
        m_d, e_d = diags(wide(state))
        if step_work is not None:
            work += float(step_work(wide(prev), wide(state), dt))
        if momentum is not None:
            for a, b in zip(p0, momentum(wide(state))[0], strict=True):
                p_max = _latch_max(p_max, abs(float(b) - float(a))
                                   / float(p_scale))
        m_rel = rel_drift(m0, _components(m_d)[0])
        e_rel = 0.0
        for j, (a, b) in enumerate(zip(e0, _components(e_d), strict=True)):
            raw_max = _latch_max(raw_max, rel_drift(a, b))
            d = rel_drift(a, b - work)
            if not d <= abs(e_rel):
                e_rel = math.copysign(d, b - work - a)
            e_max = _latch_max(e_max, d)
            e_comp[j] = _latch_max(e_comp[j], d)
        m_max = _latch_max(m_max, m_rel)
    jax.block_until_ready(jax.tree.leaves(state))
    wall = time.time() - t0
    if fault:                          # non-finite / off-precision: fails
        m_max = e_max = p_max = math.nan
        notes = f"BAD STATE ({fault}); {notes}"
        e_comp = [math.nan] * len(e0)
    # an exact periodic return is not a stall
    changed = live and (all(ever) or not fp32 or n_steps == 1)
    return ProbeResult(name=name, solver=solver, variant=variant,
                       mass_rel_max=m_max, energy_rel_max=e_max,
                       mass_rel_end=m_rel, energy_rel_end=e_rel,
                       n_steps=n_steps, wall=wall, x64=True, notes=notes,
                       energy_diagnostic=energy_diagnostic,
                       state_changed=changed, dt=float(dt),
                       mass0=m0, energy0=list(e0), fields0=fields0,
                       energy_component_rel_max=list(e_comp),
                       energy_raw_rel_max=raw_max, energy_work_end=work,
                       momentum_drift_max=p_max, fp64_share=share,
                       precision="fp64" if _run_dtypes == PRECISIONS["fp64"]
                       else "fp32")


@contextlib.contextmanager
def count_calls(module, name: str):
    """Replace ``module.name`` by a counting wrapper for the duration (a
    consumer importing it inside the block binds the wrapper); yields a
    zero-arg counter whose ``target`` is the function's registry key."""
    core = getattr(module, name)
    n = [0]

    @functools.wraps(core)
    def counted(*a, **kw):
        n[0] += 1
        return core(*a, **kw)
    setattr(module, name, counted)

    def counter():
        return n[0]
    counter.target = solver_id(core)
    counter.core = core
    try:
        yield counter
    finally:
        setattr(module, name, core)


def _matrix():
    """The atmosphere test matrix module (its energy diagnostics are reused)."""
    import scripts.matrix.run_atmosphere_test_matrix as matrix
    return matrix


def _axial_momentum(u_east, layer_mass, lat, area, radius,
                    omega=constants.Omega):
    """``((M,), sum r dm)``: the absolute axial angular momentum
    ``sum (r^2 Omega + r u) dm`` (the shared FV3 ``compute_aam`` column sum)
    and the moment arm that turns a drift of M into a wind [m/s].
    ``layer_mass`` is mass per area, level axis last.  The columns are added
    exactly: the planet's own 465 m/s in a plain sum round 1e-12 m/s."""
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass
    col = functools.partial(aam_column_from_layer_mass, delp=layer_mass,
                            lat=lat, area=area, radius=float(radius), g=1.0)
    return ((math.fsum(np.asarray(col(u_east, omega=omega)).ravel()),),
            jnp.sum(col(jnp.ones_like(u_east), omega=0.0)))


def _own_momentum(kinetic, wind, turn, planet):
    """:func:`_axial_momentum` in the metric of the core's OWN kinetic energy
    (``column_angular_momentum``): the sum an unstructured or cubed core can
    keep.  A wind rebuilt in the cells reads its own truncation on top, 1e-5
    (MPAS) to 1e-3 m/s (cube), which goes up and down without a trend."""
    from legoesm.core.conservation import column_angular_momentum
    return ((jnp.sum(column_angular_momentum(kinetic, wind, turn, planet)),),
            jnp.sum(column_angular_momentum(
                kinetic, jax.tree.map(jnp.zeros_like, wind), turn, 1.0)))


def _mpas_momentum(u_edge, layer_mass, mesh):
    """:func:`_own_momentum` of an MPAS atmosphere core."""
    from legoesm.core.conservation import planet_rotation, voronoi_rotation_wind
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    axis, omega = planet_rotation(mesh.lonEdge, mesh.latEdge, mesh.fEdge)
    mass = layer_mass * jnp.asarray(mesh.areaCell, jnp.float64)[:, None]
    return _own_momentum(
        lambda u: jnp.sum(mass * kinetic_energy_cell_3d(u, mesh), axis=1), u_edge,
        voronoi_rotation_wind(mesh, axis).astype(jnp.float64)[:, None], omega * mesh.radius)


#: probes whose frozen mass/energy deck cannot test momentum (at rest, no mean
#: wind, or a mountain torque): ``ic="flow"`` runs them in a wind over a
#: surface without torque.  Every hydrostatic core then runs ONE initial
#: state, the DCMIP-2016 baroclinic wave the cube probes always run.
FLOW_DECKS = ("pe_spectral", "pe_speedy", "pe_latlon", "pe_mpas", "nh_icon",
              "nh_plane", "nh_plane_spectral", "nh_spectral", "nh_mpas")


def _pe_ic(ic, rest, flow):
    if ic not in ("rest", "flow"):
        raise ValueError(f"ic must be 'rest' or 'flow', got {ic!r}")
    return rest() if ic == "rest" else flow()


def _pe_note(ic):
    """The start states of the hydrostatic probes, by deck."""
    return {"rest": "atmosphere at rest",
            "flow": "Jablonowski-Williamson baroclinic wave"}[ic]


# ---------------------------------------------------------------------------
# Atmosphere shallow water
# ---------------------------------------------------------------------------

def probe_sw_spectral(n_steps=20, dt=600.0):
    from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
        SpectralShallowWaterModel,
        SpectralSWConfig,
        spectral_to_grid,
        williamson_test2_spectral,
    )
    from legoesm.core.williamson_sw_analytic import (
        RH4_K_HZ,
        RH4_MEAN_DEPTH_M,
        RH4_OMEGA_WAVE_HZ,
        rossby_haurwitz_4_geopotential,
    )
    from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis
    grid = create_gaussian_grid(n_max=21, run_dtype=_run_dtypes[0])
    # Williamson 6 (wave 4): this core holds the steady flow of Williamson 2
    # to the bit, which tests nothing.  Vorticity of its streamfunction (eq. 143)
    lat, lon = (jnp.asarray(x, jnp.float64) for x in (grid.lat2d, grid.lon2d))
    vor = (2.0 * RH4_OMEGA_WAVE_HZ - 30.0 * RH4_K_HZ * jnp.cos(lat) ** 4
           * jnp.cos(4.0 * lon)) * jnp.sin(lat)
    phi = rossby_haurwitz_4_geopotential(
        lon, lat, radius=grid.radius, omega=constants.Omega,
        gh0=constants.g * RH4_MEAN_DEPTH_M, xp=jnp)
    state = williamson_test2_spectral(grid)
    state = to_run_precision(state._replace(
        vor_hat=state.vor_hat.replace(data=sh_analysis(grid, vor)),
        phi_hat=state.phi_hat.replace(data=sh_analysis(grid, phi))))
    model = SpectralShallowWaterModel(grid, SpectralSWConfig())
    area = grid.grid_area

    def diags(st):
        gp = spectral_to_grid(st, grid)
        h, u, v = gp['h'], gp['u'], gp['v']
        mass = jnp.sum(h * area)
        e = (jnp.sum(0.5 * (u**2 + v**2) * h * area)
             + 0.5 * constants.g * jnp.sum(h**2 * area))
        return mass, e

    def momentum(st):
        gp = spectral_to_grid(st, grid)
        return _axial_momentum(gp['u'][..., None], gp['h'][..., None],
                               grid.lat2d, area, grid.radius)

    return integrate("sw_spectral", momentum=momentum,
                     evolving=lambda st: (st.phi_hat, st.vor_hat, st.div_hat),
                     model=model, variant="T21",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W6 (Rossby-Haurwitz wave 4), T21")


def probe_sw_latlon(n_steps=20, dt=300.0):
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig,
        CGridLatLonShallowWaterModel,
        williamson_test2_cgrid,
    )
    from legoesm.grids.latlon import create_latlon_grid
    grid = create_latlon_grid(n_lat=72, radius=constants.R_earth,
                              omega=constants.Omega)
    state = to_run_precision(williamson_test2_cgrid(grid))
    model = CGridLatLonShallowWaterModel(grid, CGridLatLonShallowWaterConfig(
        fix_mass=False, anchor_mass_to_initial=False))
    m = _matrix()
    area = jnp.asarray(grid.area, jnp.float64)

    def diags(st):
        # the matrix's C-grid energy: face-weighted (TRiSK) KE * h + g h^2/2
        d = m._modon_energy_enstrophy_latlon(st, grid)
        return jnp.sum(st.h * area), d["energy_total_E"]

    def momentum(st):
        u = 0.5 * (st.u[:, :-1] + st.u[:, 1:])   # = face u on face-mean mass
        return _axial_momentum(u[..., None], st.h[..., None], grid.lat2d,
                               area, grid.radius)

    return integrate("sw_latlon", momentum=momentum,
                     evolving=lambda st: (st.h, st.u, st.v), model=model, variant="72x144",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W2, 72x144, fixers off")


def _mpas_u_east(u_edge, mesh):
    from legoesm.grids.voronoi import reconstruct_cell_velocity
    return reconstruct_cell_velocity(u_edge, mesh)[0]


def probe_sw_mpas(n_steps=40, dt=300.0):
    # dt 300 s, not 600: at 600 s the drift is RK4 time truncation (6.8e-12,
    # falling ~31x per halving to round-off), which hides a leak below it.
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterConfig,
        MPASShallowWaterModel,
    )
    from legoesm.core.operators_voronoi import kinetic_energy_cell

    from tests.atmosphere.shallow_water.test_cases.williamson_mpas import (
        williamson_test2_mpas,
    )
    mesh = probe_mesh(4)
    state = to_run_precision(williamson_test2_mpas(mesh))
    model = MPASShallowWaterModel(mesh, MPASShallowWaterConfig(
        fix_mass=False, anchor_mass_to_initial=False, fix_energy=False))
    area = jnp.asarray(mesh.areaCell, jnp.float64)

    def diags(st):
        h, u, h_s = st.h.data, st.u.data, st.h_s.data
        ke = jnp.sum(kinetic_energy_cell(u, mesh) * h * area)
        pe = 0.5 * constants.g * jnp.sum(((h + h_s)**2 - h_s**2) * area)
        return jnp.sum(h * area), ke + pe

    def momentum(st):
        return _axial_momentum(_mpas_u_east(st.u.data[:, None], mesh),
                               st.h.data[:, None], mesh.latCell, area,
                               mesh.radius)

    return integrate("sw_mpas", momentum=momentum,
                     evolving=lambda st: (st.h, st.u), model=model, variant="ico4",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt, notes="W2, subdiv-4, fixers off")


def _duo_momentum(u_east, layer_mass, duo):
    from legoesm.grids.fv3_native_gridstruct import FV3_OMEGA, FV3_RADIUS_M
    return _axial_momentum(jnp.asarray(u_east), jnp.asarray(layer_mass),
                           np.radians(duo.lat_deg), duo.area, FV3_RADIUS_M,
                           FV3_OMEGA)


def probe_sw_cubed_sphere(n_steps=6, dt=None):
    """FV3 duo km=1 shallow-water stepper (the cube matrix's SW lane) on
    Williamson 2, C24, the deck's outer step (dt_atmos 3600 s, n_split 7)."""
    import legoesm.core.fv3_duo_stepper as stepper_mod

    from scripts.matrix._cube_duo_adapters import build_duo_sw
    m = _matrix()
    core = stepper_mod.advance_duo_outer_step
    # build_duo_sw imports the stepper at call time: it binds the counting
    # wrapper, so integrate() can PROVE each step went through the core
    with count_calls(stepper_mod, "advance_duo_outer_step") as calls:
        duo = build_duo_sw(2, 24, dtype=_run_dtypes[0])
    state = to_run_precision(duo.state)
    # the adapter's step closes over its SW config (SWConfig): no fixer
    for v in list(inspect.getclosurevars(duo.step).nonlocals.values()) \
            + [duo]:
        on = active_fixers(v)
        if on:
            raise RuntimeError(f"sw_cubed_sphere: fixers ON in the duo SW "
                               f"adapter config: {on}")

    def step_fn(st, dt_):
        return duo.step(st, dt_)

    def diags(st):
        h = duo.h(st)
        d = m._modon_energy_enstrophy_cube(st, duo)
        return float(np.sum(h * duo.area)), d["energy_total_E"]

    def momentum(st):
        return _duo_momentum(duo.winds(st)[0][..., None],
                             duo.h(st)[..., None], duo)

    nl = inspect.getclosurevars(duo.step).nonlocals
    return integrate("sw_cubed_sphere", step_fn=step_fn, calls=calls,
                     solver=solver_id(core), variant="km=1 C24", state=state,
                     config={"sw_cfg": nl["sw_cfg"], "n_split": nl["n_split"],
                             "beta": nl["CUBE_PGRAD_BETA"]},
                     evolving=lambda st: (st["delp"], st["u"], st["v"]),
                     diags=diags, momentum=momentum, n_steps=n_steps,
                     dt=duo.dt if dt is None else dt,
                     notes=f"W2; {duo.note}")


# ---------------------------------------------------------------------------
# Atmosphere hydrostatic 3D PE
# ---------------------------------------------------------------------------

def probe_pe_spectral(n_steps=20, dt=600.0, ic="rest"):
    from legoesm.atmosphere.idealized.baroclinic_wave import (
        baroclinic_wave_init_spectral,
    )
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig,
        SpectralPrimitiveEquationModel,
        isothermal_rest_state_spectral,
        spectral_pe_to_grid,
    )
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_gaussian_grid(n_max=21, run_dtype=_run_dtypes[0])
    sigma = create_sigma_coordinate(8)
    state = to_run_precision(_pe_ic(
        ic, lambda: isothermal_rest_state_spectral(
            grid, sigma, perturbation_amplitude=0.1),
        lambda: baroclinic_wave_init_spectral(grid, sigma)))
    model = SpectralPrimitiveEquationModel(grid, sigma, SpectralPEConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    area = grid.grid_area

    def diags(st):
        gp = spectral_pe_to_grid(st, grid, sigma)
        ps = gp['p_s']
        ke = 0.5 * (gp['u']**2 + gp['v']**2)
        return (jnp.sum(ps * area) / constants.g,
                m._pe_total_energy(gp['T'], ke, ps, gp['phis'], sigma, area))

    # no step_work: the core returns the work on its moving top as heat
    # (spectral_pe._without_sources), so the energy itself is constant
    return integrate("pe_spectral",
                     momentum=lambda st: _spectral_pe_momentum(st, grid, sigma),
                     evolving=lambda st: (st.vor_hat, st.div_hat, st.T_hat, st.lnps_hat),
                     model=model, variant="T21L8",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes=f"T21/8L, {_pe_note(ic)}, fixers off")


def _spectral_pe_momentum(st, grid, sigma):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    gp = spectral_pe_to_grid(st, grid, sigma)
    return _axial_momentum(gp['u'], gp['p_s'][..., None] * sigma.dsigma,
                           grid.lat2d, grid.grid_area, grid.radius, grid.omega)


def probe_pe_speedy(n_steps=20, dt=2400.0, ic="rest"):
    """SPEEDY (``speedy_pe``) on its own T30 96x48 grid and L8 sigma: the
    SPEEDY rest atmosphere + 0.1 K noise, legoESM default config (no fixer
    exists on this core).  Mass ``speedy_global_mass``; energy the core's
    dry ``speedy_total_energy`` (c_p T + K + phis under a top at zero
    pressure: exact)."""
    from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        isothermal_rest_state_spectral,
    )
    from legoesm.atmosphere.idealized.baroclinic_wave import (
        baroclinic_wave_init_spectral,
    )
    sigma = sp.speedy_sigma_coordinate(8)

    def rest():
        s = sp.speedy_rest_state(grid, sigma)
        noise = isothermal_rest_state_spectral(grid, sigma, T_init=0.0,
                                               perturbation_amplitude=0.1)
        return s._replace(T_hat=s.T_hat.replace(
            data=s.T_hat.data + noise.T_hat.data))
    if ic == "rest":
        grid = sp.create_speedy_grid(30, run_dtype=_run_dtypes[0])
        model = sp.SpeedyPrimitiveEquationModel(grid, sigma)
    else:    # the constants the wave is balanced in (the matrix's SPEEDY lane)
        grid = sp.create_speedy_grid(30, radius=constants.R_earth,
                                     omega=constants.Omega,
                                     run_dtype=_run_dtypes[0])
        model = sp.SpeedyPrimitiveEquationModel(grid, sigma, sp.SpeedyDycoreConfig(
            rgas=constants.R_d, akap=constants.kappa, grav=constants.g))
    state = to_run_precision(_pe_ic(
        ic, rest, lambda: baroclinic_wave_init_spectral(grid, sigma)))

    def diags(st):
        return (sp.speedy_global_mass(st, grid, model.config),
                sp.speedy_total_energy(st, grid, sigma, model.config))

    return integrate("pe_speedy",
                     momentum=lambda st: _spectral_pe_momentum(st, grid, sigma),
                     evolving=lambda st: (st.vor_hat, st.div_hat, st.T_hat,
                                          st.lnps_hat),
                     model=model, variant="T30L8", state=state, diags=diags,
                     n_steps=n_steps, dt=dt, energy_diagnostic="exact",
                     notes=f"T30L8 96x48, {_pe_note(ic)}, "
                           "legoESM default (n = 0 ln p_s tendency kept)")


def probe_nh_icon(n_steps=20, dt=900.0, ic="mountain"):
    """ICON-NH (``icon_nh``) on the deck of
    ``scripts/matrix/icon_nh_conservation_probe.py`` (ICON level-3 grid,
    20 SLEVE levels to 30 km, perturbed JW wave over a 2 km Gaussian
    mountain, ICON option set with ``conserve_energy``; no
    fixer exists on this core).  Mass ``compute_dry_mass``; energy the
    core's ``compute_total_energy`` (exact total: c_v T + g z + K)."""
    import importlib.util
    import sys as _sys
    path = Path(__file__).resolve().parent / "icon_nh_conservation_probe.py"
    name = "_icon_nh_conservation_probe"
    mod = _sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    # the mountain's pressure torque is a real momentum source: the "flow"
    # deck keeps the wave's own zonally symmetric surface, which has none
    model, state = mod.build_probe(mountain={"mountain": True,
                                             "flow": False}[ic])
    state, grid, metrics = to_run_precision((state, model.grid, model.metrics))
    if _run_dtypes != PRECISIONS["fp64"]:    # built in fp64, run on fp32 geometry
        state = state._replace(heat_lo=jnp.zeros_like(state.rho))    # as make_state does
        model = type(model)(grid, metrics, model.config, model.tracer_config)

    def diags(st):
        return model.compute_dry_mass(st), model.compute_total_energy(st)

    def momentum(st):
        from legoesm.atmosphere.dynamics.gcm.icon_nh import cell_kinetic_energy_h
        from legoesm.core.operators_icon import rotation_wind
        g = model.grid
        mass = st.rho * model.metrics.ddqz_z_full * g.cell_area[:, None]
        return _own_momentum(
            lambda u: jnp.sum(mass * cell_kinetic_energy_h(u, g), axis=1), st.vn,
            rotation_wind(g)[:, None], g.omega * g.radius)

    return integrate("nh_icon", momentum=momentum,
                     evolving=lambda st: (st.vn, st.w, st.rho, st.exner,
                                          st.theta_v),
                     model=model,
                     variant=f"icon{mod.PROBE_LEVEL}L{mod.PROBE_NLEV}",
                     state=state, diags=diags, n_steps=n_steps, dt=dt,
                     energy_diagnostic="exact",
                     notes="ICON-NH JW perturbed wave over "
                           + ("a 2 km Gaussian mountain" if ic == "mountain"
                              else "its own surface") + ", icon3 L20 top 30 km, ICON option set "
                           "with conserve_energy")


def probe_pe_latlon(n_steps=20, dt=30.0, ic="rest"):
    # Lat-lon C-grid PE is CFL-limited at poles where dx -> 0;
    # at 36x72 with the default polar filter dt=30 s is the stable bound.
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_latlon
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_latlon_grid(n_lat=36, radius=constants.R_earth,
                              omega=constants.Omega)
    sigma = create_sigma_coordinate(8)
    # the matrix's lat-lon PE path: cell-centre IC -> C-grid state
    state = to_run_precision(hydrostatic_to_cgrid(_pe_ic(
        ic, lambda: held_suarez_init_latlon(grid, sigma, T_init=280.0),
        lambda: baroclinic_wave_init_latlon(grid, sigma)), grid))
    model = CGridLatLonPrimitiveEquationModel(
        grid, sigma, CGridLatLonPrimitiveEquationConfig(
            fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    energy = m._latlon_pe_energy_fn(grid, sigma)
    lid_step = m._latlon_as83_lid_step_work_fn(grid, sigma, model.config)
    if lid_step is None:
        raise RuntimeError("pe_latlon requires the matrix moving-lid work callback")
    area = jnp.asarray(grid.area, jnp.float64)

    def diags(st):
        return jnp.sum(st.p_s * area) / constants.g, energy(st)

    def momentum(st):
        u = 0.5 * (st.u[:, :-1] + st.u[:, 1:])   # = face u on face-mean mass
        return _axial_momentum(u, st.p_s[..., None] * sigma.dsigma,
                               grid.lat2d, area, grid.radius)

    return integrate("pe_latlon", momentum=momentum,
                     evolving=lambda st: (st.u, st.v, st.T, st.p_s), model=model, variant="36x72L8",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt,
                     step_work=lambda before, after, dt_: lid_step(before, after),
                     notes=f"{_pe_note(ic)}, no forcing, fixers off")


def probe_pe_mpas(n_steps=20, dt=300.0, ic="rest"):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
        MPASPrimitiveEquationModel,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_mpas
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas
    from legoesm.grids.vertical import as83_lid_window_work, create_sigma_coordinate
    mesh = probe_mesh(4)
    sigma = create_sigma_coordinate(8)
    state = to_run_precision(_pe_ic(
        ic, lambda: held_suarez_init_mpas(mesh, sigma, T_init=280.0),
        lambda: baroclinic_wave_init_mpas(mesh, sigma)))
    model = MPASPrimitiveEquationModel(mesh, sigma, MPASPrimitiveEquationConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    m = _matrix()
    energy = m._mpas_pe_energy_fn(mesh, sigma)
    area = jnp.asarray(mesh.areaCell, jnp.float64)

    def diags(st):
        return jnp.sum(st.p_s.data * area) / constants.g, energy(st)

    def momentum(st):
        return _mpas_momentum(st.u.data, st.p_s.data[:, None] * sigma.dsigma, mesh)

    def lid_work(before, after, dt_):
        # the sigma lid (sigma_top p_s) moves: the air above does work on it
        return jnp.sum(area * as83_lid_window_work(
            sigma, before.T.data, before.p_s.data, after.T.data, after.p_s.data,
            state.phis.data))

    return integrate("pe_mpas", momentum=momentum, step_work=lid_work,
                     evolving=lambda st: (st.u, st.T, st.p_s), model=model, variant="ico4L8",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt,
                     notes=f"{_pe_note(ic)}, no forcing, fixers off")


#: FV3 duo probes' ``d_con`` (dissipative heating): FV3DuoConfig's default
FV3_PROBE_D_CON = 0.0


def _duo_nh_energy_fn(duo):
    """FV3 duo NONHYDROSTATIC total energies [J], ``b -> (H, te)``, the NH
    twins of the matrix's hydrostatic ``_duo_pe_energy_fn`` pair:

    * ``te`` is FV3's own NH ``compute_total_energy`` te_2d
      (fv_mapz.F90:1154-1183): sum_k delp*(cv*T + gz + w^2/2 + K_D) / g,
      with gz the layer-mean height geopotential from ``delz`` (not the
      hydrostatic recurrence), w the NH vertical velocity and K_D FV3's
      D-grid KE norm;
    * ``H = te + p_top*Phi_top/g`` adds the work of the constant-pressure
      lid (Phi_top = hs - g*sum(delz), the model-top geopotential), the
      energy a constant-p_top NH column conserves (the hydrostatic H of
      the matrix, with the NH lid height).

    Both are main's ``legoesm.core.fv3_dynamics.
    total_energy_2d_nonhydrostatic_jax`` (#2978, the consv_te fixer's own
    definition): ``include_lid=True`` is H, ``include_lid=False`` te.

    Both over the compute-window cell areas, FV3's cv_air = cp_air - rdgas
    (the dry deck: zvir = 0, so pt is temperature)."""
    from legoesm.core.fv3_dynamics import total_energy_2d_nonhydrostatic_jax
    from legoesm.grids.fv3_native_gridstruct import (
        FV3_CP_AIR, FV3_GRAV, FV3_RDGAS)
    ctx = duo.grid.ctx_np
    n, ng = int(ctx["n"]), int(ctx["ng"])
    gs = ctx["gs6"]

    def _stack(key):
        return jnp.asarray(np.stack([np.asarray(gs[t][key], np.float64)
                                     for t in range(6)]))
    rsin2, cosa_s = _stack("rsin2"), _stack("cosa_s")
    area = _stack("area")[:, ng:ng + n, ng:ng + n]
    hs6 = ctx.get("hs6")
    hs = (jnp.zeros((6, n + 2 * ng, n + 2 * ng), jnp.float64) if hs6 is None
          else jnp.asarray(np.stack([np.asarray(hs6[t], np.float64)
                                     for t in range(6)])))
    ptop = float(duo.model.ptop)

    def energy(b):
        st = b["state"]
        args = (st["pt"], st["delp"], st["u"], st["v"], st["delz"],
                st["w"], hs, rsin2, cosa_s)
        kw = dict(cv=FV3_CP_AIR - FV3_RDGAS, grav=FV3_GRAV, ptop=ptop,
                  n=n, ng=ng)
        h = total_energy_2d_nonhydrostatic_jax(*args, **kw)
        te = total_energy_2d_nonhydrostatic_jax(*args, **kw,
                                                include_lid=False)
        return (float(jnp.sum(h * area) / FV3_GRAV),
                float(jnp.sum(te * area) / FV3_GRAV))
    return energy


def _duo_probe(name: str, *, hydrostatic: bool, n_steps: int):
    """FV3 duo ``FV3DuoDynamicsModel`` on the matrix's C36 CAM6-L32 deck
    (``build_duo_hydro``: dt_atmos 1920 s, n_split 8), DCMIP16 baroclinic
    wave.  ``hydrostatic=False`` rebuilds the SAME deck with the model's
    nonhydrostatic switch (the driver's ``model_type='nonhydrostatic'`` arm:
    one solver, a static switch)."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel

    from scripts.matrix._cube_duo_adapters import build_duo_hydro
    m = _matrix()
    duo = build_duo_hydro(36, perturbed=True)
    dt = duo.dt
    # d_con = 0 (FV3DuoConfig's default: the driver factory's product and
    # the oracle decks).  The matrix's hydrostatic rows run FV3's
    # dissipative heating (d_con = 1, #2748), which is ported on the
    # hydrostatic arm only (the NH arm refuses it); the budgets below were
    # frozen on d_con = 0, and the matrix (tier 2) gates the d_con = 1
    # deck.  Vote recorded in docs/dycore_acceptance.md.  The budgets were
    # re-frozen 2026-12-13 on the (H, te) pair (codex round 1 of that day).
    model = FV3DuoDynamicsModel(duo.grid, duo.model.config._replace(
        hydrostatic=hydrostatic, d_con=FV3_PROBE_D_CON,
        storage_dtype=str(jnp.dtype(_run_dtypes[0]))))
    if hydrostatic:
        state = duo.state              # the IC does not depend on d_con
    else:
        state = model.dcmip16_initial_state(
            do_pert=True, use_dcmip2016_perturbation=True)
    if bool(model.config.hydrostatic) != hydrostatic or \
            float(model.config.d_con) != FV3_PROBE_D_CON:
        raise RuntimeError(f"{name}: built hydrostatic="
                           f"{model.config.hydrostatic} d_con="
                           f"{model.config.d_con}, wanted {hydrostatic}, "
                           f"{FV3_PROBE_D_CON}")
    # hydrostatic: the matrix's own (H, te0_2d) pair (tier 1 and tier 2
    # measure the same energy); NH: FV3's NH te_2d and its lid-work H
    energy_pair = (m._duo_pe_energy_fn(duo) if hydrostatic
                   else _duo_nh_energy_fn(duo))

    def energy(b):
        # H alone: the energy a column under a constant-pressure lid keeps.
        # FV3's te0_2d (te) leaves out the lid work p_top*Phi_top, so it
        # moves by that work, 1.2e-8 here, whatever the scheme does.
        return energy_pair(b)[0]
    area = duo.area
    sl = slice(duo.grid.ng, duo.grid.ng + duo.grid.n)

    def diags(b):
        # air mass from the model's own delp (hydrostatic and NH alike)
        delp = np.asarray(b["state"]["delp"], np.float64)[:, sl, sl, :]
        return float(np.sum(delp.sum(-1) * area)), energy(b)

    from legoesm.core.fv3_dynamics import cube_rotation, ke_layer_jax, rotation_winds
    gs = {k: jnp.stack([jnp.asarray(g[k], jnp.float64) for g in duo.grid.ctx_np["gs6"]])
          for k in ("grid_lon", "grid_lat", "rsin2", "cosa_s", "area")}
    axis, planet, _ = cube_rotation(duo.grid.ctx_np)
    turn = rotation_winds(gs, axis, n=duo.grid.n, ng=duo.grid.ng)

    def momentum(b):
        mass = (b["state"]["delp"] * gs["area"][..., None])[:, sl, sl, :]
        return _own_momentum(lambda wind: jnp.sum(mass * ke_layer_jax(
            *wind, gs["rsin2"], gs["cosa_s"], n=duo.grid.n, ng=duo.grid.ng), axis=-1),
            (b["state"]["u"], b["state"]["v"]), turn, planet)

    cfg = model.config
    variant = f"hydrostatic={cfg.hydrostatic} km={cfg.km} eta={cfg.eta} C36"
    note = duo.note if hydrostatic else duo.note.replace(
        "hydrostatic,", "NONHYDROSTATIC,")
    note = note.replace(f"d_con={duo.model.config.d_con:g}",
                        f"d_con={FV3_PROBE_D_CON:g} (probe; matrix deck "
                        f"{duo.model.config.d_con:g})")
    note += ("; energy = H (FV3's te0_2d + p_top*Phi_top, the "
             "constant-lid conserved form)")
    if not hydrostatic:
        note += ("; in FV3's NONHYDROSTATIC form (compute_total_energy "
                 "NH branch: cv*T + gz from delz + w^2/2 + K_D)")
    return integrate(name, model=model, variant=variant,
                     # every prognostic: delp, pt, u, v, the tracer; NH adds
                     # w and delz (hydrostatic w is unused and stationary)
                     evolving=lambda b: (b["state"]["delp"], b["state"]["pt"],
                                         b["state"]["u"], b["state"]["v"],
                                         b["q"][0])
                     + (() if hydrostatic else (b["state"]["w"],
                                                b["state"]["delz"])),
                     state=to_run_precision(state), diags=diags,
                     momentum=momentum, n_steps=n_steps, dt=dt, notes=note,
                     energy_diagnostic="exact")


def probe_pe_cubed_sphere(n_steps=12):
    return _duo_probe("pe_cubed_sphere", hydrostatic=True, n_steps=n_steps)


def probe_nh_cubed_sphere(n_steps=12):
    return _duo_probe("nh_cubed_sphere", hydrostatic=False, n_steps=n_steps)


# ---------------------------------------------------------------------------
# Ocean 3D
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _run_policy(precision: str = "fp64"):
    """Full fp64 or fp32 policy for construction and stepping, restored on
    exit.  State promotion alone cannot recover geometry built under fp32.
    """
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    global _run_dtypes
    old = get_policy(), _run_dtypes
    _run_dtypes = PRECISIONS[precision]
    set_policy(getattr(PrecisionPolicy, precision)())
    try:
        yield
    finally:
        set_policy(old[0])
        _run_dtypes = old[1]


@contextlib.contextmanager
def refuse_reduced_products():
    """Refuse a single-precision matrix product that does not ask for full
    precision: NVIDIA GPUs from Ampere on compute it in TF32, a 10-bit mantissa
    (-1.8 % of a tracer's mass in 3 h, #3190).  Seen when a step is traced, so
    a CPU run finds it."""
    prim = jax.extend.core.primitives.dot_general_p
    bind, nested = prim.bind, "bind" in vars(prim)

    def checked(a, b, **params):
        asked = params.get("precision")
        if {str(a.dtype), str(b.dtype)} & {"float32", "complex64", "bfloat16"} and (
                asked is None or set(asked) != {jax.lax.Precision.HIGHEST}):
            at = [f"{f.filename}:{f.lineno}" for f in traceback.extract_stack()
                  if "/legoesm/" in f.filename]
            raise RuntimeError("single-precision matrix product without precision="
                               f"'highest' (TF32 on GPUs) at {at[-1] if at else '?'}")
        return bind(a, b, **params)
    prim.bind = checked
    try:
        yield
    finally:
        if nested:
            prim.bind = bind
        else:
            del prim.bind


def _ocean_diags_fn(state0, z, area, energy, rho_0):
    """``state -> volume, (E, M, salt)``: the volume (mass) and three amounts,
    each bounded on its own (``energy_component_rel_max``).

    ``M`` is the energy of flow and position (:func:`_ocean_total_energy_fn`),
    ``E`` its sum with the heat, counted from ``state0``'s mean temperature.
    ``E`` is conserved.  ``M`` is not: mixing takes from the heat what it lifts
    and friction gives it back.  Its bound is for fp32, where rounding of the
    temperature hides in ``E`` a loss of the size of the whole surface bump."""
    from legoesm.ocean.vertical import compute_layer_thickness
    from legoesm.ocean.tracer_remainder import whole
    a_col = jnp.asarray(area)[..., None] * state0.land_mask.data[..., None]
    rho_c = float(rho_0) * constants.c_sw

    def contents(state):
        cells = a_col * compute_layer_thickness(
            state.eta.data, state.H_bathy.data, z, min_water_column_m=1.0)
        heat = jnp.sum(state.T.data * cells)
        pending = getattr(state, "heat_residual", None)   # what fp32 T could not hold
        if pending is not None:
            heat = heat + jnp.sum(pending.data[..., None] * a_col)
        return jnp.sum(cells), heat, jnp.sum(state.S.data * cells)
    volume0, heat0, _ = contents(whole(state0))
    T_mean = heat0 / volume0

    def diags(state):
        state = whole(state)      # T and S with what fp32 could not hold
        volume, heat, salt = contents(state)
        flow = energy(state)
        return volume, (flow + rho_c * (heat - T_mean * volume),
                        flow, salt)
    return diags


def _ocean_momentum(state, z, u_east, lat, area, radius):
    """Boussinesq: the layer mass is the wet layer thickness (rho_0 = 1)."""
    from legoesm.ocean.vertical import compute_layer_thickness
    h_k = compute_layer_thickness(state.eta.data, state.H_bathy.data, z,
                                  min_water_column_m=1.0)
    return _axial_momentum(u_east, h_k * state.land_mask.data[..., None],
                           lat, area, radius)


def _ocean_total_energy_fn(config, z, *, grid_type, grid, cell_velocity=None):
    """``state -> E`` [J]: ``legoesm.ocean.budgets.
    compute_boussinesq_total_energy`` (Young 2010 Boussinesq total energy:
    rho_0 (KE + dynamic enthalpy h_dagger) dV + 0.5 rho_0 g eta^2 dA) with
    the core's OWN equation of state (``make_eos_fn(config.eos,
    config.eos_linear)``, the construction every probed core uses),
    ``config.rho_0`` and ``config.g``, on the probe's layer thicknesses
    (``min_water_column_m=1``), KE in the core's native norm (C-grid C2,
    MPAS TRiSK, collocated cube).  ``cell_velocity(state) -> (u, v)``
    supplies collocated winds instead (spectral grid-space winds)."""
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.eos import make_eos_fn
    if config.eos not in ("wright", "linear"):
        raise ValueError(f"ocean probe energy: eos {config.eos!r} is built "
                         f"with extra coefficients by the core; extend "
                         f"_ocean_total_energy_fn first")
    eos_fn = make_eos_fn(config.eos, config.eos_linear)
    rho_0, g = float(config.rho_0), float(config.g)

    def energy(state):
        uv = (None, None) if cell_velocity is None else cell_velocity(state)
        return compute_boussinesq_total_energy(
            state, z, grid_type=grid_type, grid=grid, eos_fn=eos_fn,
            rho_0=rho_0, g_val=g, u_cell=uv[0], v_cell=uv[1],
            min_water_column_m=1.0).total
    return energy


#: ocean probe IC: a 0.1 m Gaussian sea-surface bump (e-folding 0.3 rad) at
#: (0N, 180E) on the rest state, so the barotropic/baroclinic dynamics move
#: (from rest only the tracers evolve), plus a 0.01 psu salinity anomaly
_SSH_BUMP_M = 0.1
_SSH_BUMP_WIDTH_RAD = 0.3
_SALT_BUMP_PSU = 0.01


def _ssh_bump(state, lat, lon):
    lat = jnp.asarray(lat, jnp.float64)
    lon = jnp.asarray(lon, jnp.float64)
    d2 = lat ** 2 + jnp.angle(jnp.exp(1j * (lon - jnp.pi))) ** 2
    shape = jnp.exp(-d2 / _SSH_BUMP_WIDTH_RAD ** 2) * state.land_mask.data
    eta = state.eta.data + _SSH_BUMP_M * shape
    # and a salinity anomaly of the same footprint, so salt is advected (a
    # uniform salinity would legitimately never change)
    salt = state.S.data + _SALT_BUMP_PSU * shape[..., None]
    return state._replace(eta=state.eta.replace(data=eta),
                          S=state.S.replace(data=salt))


#: every ocean conservation fixer OFF, explicitly (the fix_* sub-switches
#: are inert without the master switch; set anyway so the stepped config
#: shows no fixer)
_OCEAN_FIXERS_OFF = dict(use_conservation_fixer=False, fix_volume=False,
                         fix_heat=False, fix_salt=False)


def _ocean_evolving(st):
    """Every ocean prognostic (eta, velocities, T, S); masks and bathymetry
    are stationary by construction."""
    # mandatory on every layout (a missing one is an error, not a skip);
    # `v` exists on the cell-vector layouts (cube, lat-lon), not on MPAS
    # edge-normal velocity.  T and S with what their fp32 rounding dropped:
    # salt may move by less than its last digit in a whole run
    from legoesm.ocean.tracer_remainder import whole
    st = whole(st)
    fields = ("eta", "u", "T", "S") + (("v",) if hasattr(st, "v") else ())
    return tuple(getattr(st, f) for f in fields)


_OCEAN_NOTE = ("rest state + 0.1 m SSH bump, fixers off, fp64 policy; "
               "mass = volume; components (E, M, salt) bounded separately: "
               "M = rho_0 (|u|^2/2 + dynamic enthalpy with the core's EOS) dV "
               "+ rho_0 g eta^2/2 dA, E = M + rho_0 c_sw T dV (mixing and "
               "friction trade the parts), salt the content")


def probe_ocean_cubed_sphere(n_steps=20, dt=600.0):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_cubed_sphere(12, gnomonic="ed")
    z = create_ocean_z_star(8, H_max=4000.0)
    state = to_run_precision(_ssh_bump(rest_state_ocean(grid, z),
                                   grid.lat, grid.lon))
    model = OceanModel(grid, z, OceanConfig(
        barotropic_staggering="fv3_duo", **_OCEAN_FIXERS_OFF))
    energy = _ocean_total_energy_fn(model.config, z,
                                    grid_type="cubed_sphere", grid=grid)
    def momentum(s):
        a = grid.angle[..., None]
        return _ocean_momentum(
            s, z, jnp.cos(a) * s.u.data - jnp.sin(a) * s.v.data, grid.lat,
            grid.area, grid.radius)

    return integrate("ocean_cubed_sphere", model=model, variant="C12L8",
                     momentum=momentum,
                     evolving=_ocean_evolving, state=state,
                     diags=_ocean_diags_fn(state, z, grid.area, energy,
                                           model.config.rho_0),
                     n_steps=n_steps, dt=dt, notes=_OCEAN_NOTE,
                     energy_diagnostic="exact")


def probe_ocean_latlon(n_steps=20, dt=600.0):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_latlon_grid(n_lat=36, radius=constants.R_earth,
                              omega=constants.Omega)
    z = create_ocean_z_star(8, H_max=4000.0)
    lat2, lon2 = jnp.meshgrid(grid.lat, grid.lon, indexing="ij")
    state = to_run_precision(_ssh_bump(rest_state_latlon_cgrid_ocean(grid, z),
                                   lat2, lon2))
    model = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        **_OCEAN_FIXERS_OFF, fix_eta_drift=False))
    energy = _ocean_total_energy_fn(model.config, z, grid_type="latlon",
                                    grid=grid)
    def momentum(s):
        u = s.u.data
        return _ocean_momentum(s, z, 0.5 * (u[:, :-1] + u[:, 1:]), lat2,
                               grid.area, grid.radius)

    return integrate("ocean_latlon", model=model, variant="36x72L8",
                     momentum=momentum,
                     evolving=_ocean_evolving, state=state,
                     diags=_ocean_diags_fn(state, z, grid.area, energy,
                                           model.config.rho_0),
                     n_steps=n_steps, dt=dt, notes=_OCEAN_NOTE,
                     energy_diagnostic="exact")


def probe_ocean_mpas(n_steps=20, dt=600.0):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    mesh = probe_mesh(3)
    z = create_ocean_z_star(8, H_max=4000.0)
    state = to_run_precision(_ssh_bump(rest_state_mpas_ocean(mesh, z),
                                   mesh.latCell, mesh.lonCell))
    model = MPASOceanModel(mesh, z, MPASOceanConfig(**_OCEAN_FIXERS_OFF))
    energy = _ocean_total_energy_fn(model.config, z, grid_type="mpas",
                                    grid=mesh)
    def momentum(s):
        return _ocean_momentum(s, z, _mpas_u_east(s.u.data, mesh),
                               mesh.latCell, mesh.areaCell, mesh.radius)

    return integrate("ocean_mpas", model=model, variant="ico3L8",
                     momentum=momentum,
                     evolving=_ocean_evolving, state=state,
                     diags=_ocean_diags_fn(state, z, mesh.areaCell, energy,
                                           model.config.rho_0),
                     n_steps=n_steps, dt=dt, notes=_OCEAN_NOTE,
                     energy_diagnostic="exact")


# ---------------------------------------------------------------------------
# Non-hydrostatic: total energy through the shared NH formula
# ---------------------------------------------------------------------------

def _nh_energy(u, v, w, theta_p, rho_p, hcoord, jacobian, area, lead):
    """EXACT dry total energy of the NH height-coordinate cores (spectral,
    MPAS, plane): ``legoesm.core.conservation.compute_nh_energy`` in its exact
    form, KE + c_v T + g z weighted rho J dz dA, with
    ``T = (theta_ref + theta') * (exner_ref + pi')`` where pi' is the
    cores' OWN equation of state
    (``compressible_euler.compute_exner_perturbation``, the pi' both
    cores' PGF uses: ``pi = (R_d rho theta / p_0)^(R_d/c_v)``) and the
    vertical KE ``0.25 (w_lo^2 + w_hi^2)`` of the staggered half-level w
    (the ICON-NH form).  With the rigid lid (w = 0 at the top and the flat
    bottom) this is the energy the dry inviscid equations conserve.

    That function is written for (6, n, n, nlev) arrays (it broadcasts dz /
    z_full as ``[None, None, None, :]``); ``lead`` leading singleton axes are
    added to every field so a (n_lat, n_lon, nlev) Gaussian field (lead=1) or
    a (nCells, nlev) Voronoi field (lead=2) has that rank.
    """
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation,
    )
    from legoesm.core.conservation import compute_nh_energy

    def f(x):
        return SimpleNamespace(data=x.reshape((1,) * lead + x.shape))

    st = SimpleNamespace(u=f(u), v=f(v), w=f(w),
                         theta_prime=f(theta_p), rho_prime=f(rho_p))
    tm = SimpleNamespace(jacobian=jacobian.reshape((1,) * lead
                                                   + jacobian.shape))
    grid = SimpleNamespace(area=area.reshape((1,) * lead + area.shape))
    pi_p = compute_exner_perturbation(rho_p, theta_p, hcoord)
    return compute_nh_energy(st, grid, hcoord, tm,
                             exner_prime=pi_p.reshape((1,) * lead
                                                      + pi_p.shape),
                             w_ke="mean_of_squares")["total_energy"]


_NH_NOTE = ("energy = EXACT dry total energy (compute_nh_energy exact form: "
            "KE + c_v T + g z_full, rho J dz dA, T = theta * (exner_ref + "
            "pi') with pi' the core's own EOS compute_exner_perturbation, "
            "w KE 0.25(w_lo^2 + w_hi^2)); rigid lid, dry (no tracers); "
            "flat terrain (mountain_height=0) so z_full is the physical "
            "height; sponge + del-4 hyperdiffusion ON (matrix TC1 settings), "
            "their loss returned as heat in the same cell (conserve_energy)")


#: start states of the two global DCMIP TC1 probes, by deck
_TC1_NOTE = {"rest": "DCMIP25 TC1 flat (20 m/s wind on a resting atmosphere)",
             "flow": "20 m/s solid-body wind, balanced; its start sends "
                     "vertical sound waves through every column"}


def _tc1_flow(ic, state, hc, tm, sin_lat, radius, put):
    """``state`` of the flat TC1 with the balanced theta', rho' of its own wind
    (``ic="flow"``); ``put(state, theta', rho')`` stores them."""
    def flow():
        from scripts.validate.nh_steady_flow_growth import balanced_flow

        from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import TC1_PARAMS
        return put(state, *balanced_flow(hc, tm, sin_lat, TC1_PARAMS["u0"], radius))
    return _pe_ic(ic, lambda: state, flow)


def probe_nh_spectral(n_steps=20, n_max=21, nlev=20, ic="rest"):
    """Spectral NH (DCMIP-2025 TC1 flat, T21), matrix TC1 settings
    (``run_nonhydrostatic`` spectral arm), fixers off."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralCompressibleEulerModel,
        SpectralNHConfig,
        dcmip25_tc1_init_spectral,
    )
    from legoesm.grids.gaussian import (
        create_gaussian_grid,
        dealiasing_mask,
        sh_analysis_3d,
        sh_synthesis_3d,
        uv_from_vordiv_3d,
    )

    grid = create_gaussian_grid(n_max, run_dtype=_run_dtypes[0])
    df = SpectralNHConfig._field_defaults["dealiasing_fraction"]
    state, hc, tm = dcmip25_tc1_init_spectral(
        grid, n_levels=nlev, params={"mountain_height": 0.0},
        dealiasing_fraction=df)
    cut = dealiasing_mask(grid, df)[:, None]
    state = _tc1_flow(
        ic, state, hc, tm, jnp.sin(grid.lat2d), grid.radius,
        lambda s, th, rho: s._replace(
            theta_prime_hat=s.theta_prime_hat.replace(
                data=cut * sh_analysis_3d(grid, th)),
            jrho_prime_hat=s.jrho_prime_hat.replace(
                data=cut * sh_analysis_3d(grid, rho))))
    hc, tm = to_run_precision((hc, tm))
    # matrix TC1 (sef=1): dt = max(0.5, 6*21/N), nu4 = 2.338e15*(21/N)^4
    dt = max(0.5, 6.0 * (21.0 / n_max))
    cfg = SpectralNHConfig(
        n_acoustic_substeps=10, semi_implicit_acoustic=True,
        sponge_width=10000.0, sponge_coeff=0.05,
        hyperdiff_coeff=2.338e15 * (21.0 / n_max) ** 4,
        small_earth_factor=1.0, rotating=True,
        fix_mass=False, anchor_mass_to_initial=False,
        dealiasing_fraction=df)
    model = SpectralCompressibleEulerModel(grid, hc, tm, cfg)
    # measured on fp64 transforms: fp32 ones round 1e-9 of the energy
    g = create_gaussian_grid(n_max)
    jac = tm.jacobian
    area = g.grid_area
    cos3 = g.cos_lat[:, None, None]

    def fp64(s):
        return jax.tree.map(lambda x: x.astype(
            jnp.complex128 if jnp.iscomplexobj(x) else jnp.float64), s)

    def diags(s):
        s = fp64(s)
        u_c, v_c = uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data)
        w = sh_synthesis_3d(g, s.w_hat.data)
        th = sh_synthesis_3d(g, s.theta_prime_hat.data)
        rho_p = sh_synthesis_3d(g, s.jrho_prime_hat.data) / jac[..., None]
        e = _nh_energy(u_c / cos3, v_c / cos3, w, th, rho_p, hc, jac, area, 1)
        return model.compute_dry_mass(s), e

    def momentum(s):
        s = fp64(s)
        u_c = uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data)[0]
        rho_p = sh_synthesis_3d(g, s.jrho_prime_hat.data) / jac[..., None]
        return _axial_momentum(
            u_c / cos3, (hc.rho_ref + rho_p) * jac[..., None] * hc.dz,
            g.lat2d, area, g.radius)

    return integrate("nh_spectral", momentum=momentum,
                     evolving=lambda st: (st.vor_hat, st.div_hat, st.w_hat,
                                          st.theta_prime_hat,
                                          st.jrho_prime_hat),
                     model=model, variant=f"T{n_max}L{nlev}",
                     state=to_run_precision(state),
                     diags=diags, n_steps=n_steps, dt=dt,
                     notes=f"{_TC1_NOTE[ic]}, fixers off; {_NH_NOTE}",
                     energy_diagnostic="exact")


def probe_nh_mpas(n_steps=20, level=4, nlev=20, ic="rest"):
    """MPAS NH (DCMIP-2025 TC1 flat), matrix TC1 settings
    (``run_nonhydrostatic`` icosahedral arm), fixers off."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig,
        MPASCompressibleEulerModel,
    )
    from legoesm.core.conservation import compute_nh_dry_mass_mpas

    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas,
    )

    mesh = probe_mesh(level)
    state, hc, tm, base_state = dcmip25_tc1_init_mpas(
        mesh, n_levels=nlev, params={"mountain_height": 0.0})
    state = _tc1_flow(
        ic, state, hc, tm, jnp.sin(mesh.latCell), mesh.radius,
        lambda s, th, rho: s._replace(
            theta_prime=s.theta_prime.replace(data=th),
            rho_prime=s.rho_prime.replace(data=rho)))
    hc, tm, base_state = to_run_precision((hc, tm, base_state))
    dx_mean = float(jnp.sqrt(4.0 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    dt = min(max(0.2, 6.0 * (200.0 / (dx_mean / 1000.0))), 6.0)
    cfg = MPASCompressibleEulerConfig(
        n_acoustic_substeps=12, sponge_width=10000.0, sponge_coeff=0.05,
        nu_del4=dx_mean ** 4 / (48.0 * 3600.0),
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False)
    model = MPASCompressibleEulerModel(mesh, hc, tm, cfg, base_state=base_state)
    # the matrix's own MPAS NH dry energy: compute_nh_energy with T = theta
    # * (exner_ref + pi') from the core's compute_exner_perturbation,
    # physical heights and the TRiSK horizontal KE; the vertical KE in the
    # staggered norm 0.25 (w_lo^2 + w_hi^2) (squaring the averaged w drops
    # the 2-dz content of the half-level w: not the invariant)
    energy = _matrix()._mpas_nh_dry_energy_fn(mesh, hc, tm, base_state)

    def diags(s):
        return (compute_nh_dry_mass_mpas(s.rho_prime.data, hc, tm, mesh),
                energy(s))

    def momentum(s):
        return _mpas_momentum(
            s.u.data, (hc.rho_ref + s.rho_prime.data) * tm.jacobian[..., None] * hc.dz, mesh)

    return integrate("nh_mpas", momentum=momentum,
                     evolving=lambda st: (st.u, st.w, st.theta_prime, st.rho_prime), model=model,
                     variant=f"ico{level}L{nlev}", state=to_run_precision(state),
                     diags=diags, n_steps=n_steps, dt=dt,
                     notes=(f"{_TC1_NOTE[ic]}, fixers off; energy = the "
                            "matrix's _mpas_nh_dry_energy_fn (EXACT: EOS "
                            "temperature, physical height, TRiSK KE; "
                            "staggered w KE 0.25 (w_lo^2 + w_hi^2)); sponge (w only, its "
                            "KE returned as heat) + del-4 ON (matrix TC1 "
                            "settings), its KE returned as heat too"),
                     energy_diagnostic="exact")


#: "flow" deck of the plane probes: the bubble in a uniform wind (u, v) [m/s]
_PLANE_WIND = (10.0, 5.0)


def _add_wind(st, grid):
    """``_PLANE_WIND`` with a cross wind that varies along x: the deck does not
    vary along y, where a uniform v would (correctly) never change."""
    wave = jnp.sin(2.0 * jnp.pi * grid.xc / (grid.nx * grid.dx))
    return st._replace(
        u=st.u.replace(data=st.u.data + _PLANE_WIND[0]),
        v=st.v.replace(data=st.v.data + _PLANE_WIND[1]
                       * (1.0 + 0.5 * wave[None, :, None])))


def _plane_energy(st, hc, tm, area):
    """Exact dry total energy; a cell takes half the kinetic energy of each of
    its faces, so a face wind carries the mass of the face."""
    return sum(0.5 * _nh_energy(
        jnp.roll(st.u.data, k, axis=1), jnp.roll(st.v.data, k, axis=0),
        st.w.data, st.theta_prime.data, st.rho_prime.data, hc, tm.jacobian,
        area, 1) for k in (0, -1))


def _plane_momentum(st, grid, hc, tm):
    """Linear x and y momentum and the air mass (doubly periodic, no Coriolis
    force and a flat bottom: both are conserved).  The winds live on faces and
    carry the mass of the face, as in the core's mass fluxes."""
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        interp_cell_to_xface_vlast,
        interp_cell_to_yface_vlast,
    )
    dm = ((hc.rho_ref + st.rho_prime.data) * tm.jacobian[..., None]
          * grid.area_T[..., None] * hc.dz)
    return ((jnp.sum(st.u.data * interp_cell_to_xface_vlast(dm, grid)),
             jnp.sum(st.v.data * interp_cell_to_yface_vlast(dm, grid))),
            jnp.sum(dm))


def probe_nh_plane(n_steps=20, dt=0.5, ic="rest"):
    """Doubly-periodic plane NH core (the driver's plane_compressible_euler),
    the CI warm-bubble deck of tests/validation/test_plane_nh_rising_thermal
    (20x4x20, dx 200 m, Lz 4 km, sponge 0.05/1 km, explicit acoustic, no
    hyperdiffusion) with the mass fixer OFF; 10 s, inside that deck's stable
    window."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import CompressibleEulerConfig
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        PlaneCompressibleEulerModel,
        compute_dry_mass_plane,
        make_flat_plane_terrain_metric,
        make_rest_state,
    )
    from legoesm.grids.plane import create_plane_grid
    from legoesm.grids.vertical import create_height_coordinate

    grid = create_plane_grid(nx=20, ny=4, nlev=20, dx=200.0, dy=200.0,
                             dtype=_run_dtypes[0])
    hc = create_height_coordinate(grid.nlev, H=4000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    hc, tm = to_run_precision((hc, tm))
    model = PlaneCompressibleEulerModel(grid, hc, tm, CompressibleEulerConfig(
        sponge_coeff=0.05, sponge_width=1000.0, hyperdiff_coeff=0.0,
        hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
        semi_implicit_acoustic=False, use_coriolis=False,
        fix_mass=False, anchor_mass_to_initial=False))
    # cos^2 warm bubble (2 K, r = 1 km at x = z = 2 km), rho'/rho = -th'/th
    r = jnp.sqrt(((grid.xc[None, :, None] - 2000.0) / 1000.0) ** 2
                 + ((hc.z_full[None, None, :] - 2000.0) / 1000.0) ** 2)
    th = jnp.broadcast_to(2.0 * jnp.cos(0.5 * jnp.pi * r) ** 2 * (r < 1.0),
                          (grid.ny, grid.nx, grid.nlev))
    base = make_rest_state(grid, hc, dtype=_run_dtypes[0])
    base = _pe_ic(ic, lambda: base, lambda: _add_wind(base, grid))
    state = to_run_precision(base._replace(
        theta_prime=base.theta_prime.replace(data=th),
        rho_prime=base.rho_prime.replace(data=-hc.rho_ref * th / hc.theta_ref)))
    area = jnp.asarray(grid.area_T, jnp.float64)

    def diags(st):
        e = _plane_energy(st, hc, tm, area)
        return compute_dry_mass_plane(st, grid, hc, tm), e

    return integrate("nh_plane",
                     momentum=lambda st: _plane_momentum(st, grid, hc, tm),
                     evolving=lambda st: (st.u, st.v, st.w, st.theta_prime,
                                          st.rho_prime),
                     model=model, variant="20x4x20",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt, energy_diagnostic="exact",
                     notes=f"warm bubble, {ic} deck, fixers off, full acoustic split "
                           "(the driver's); energy = the exact dry total")


def probe_nh_plane_spectral(n_steps=20, dt=0.5, ic="rest"):
    """The spectral-state plane NH core (``SpectralPlaneCompressibleEuler
    Model``: the FD plane step between rfft2 transforms, plus the 2/3-rule
    dealias filter it adds by default) on the nh_plane warm-bubble deck,
    fixers off."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import CompressibleEulerConfig
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        compute_dry_mass_plane,
        make_flat_plane_terrain_metric,
        make_rest_state,
    )
    from legoesm.atmosphere.dynamics.les.spectral_plane import (
        SpectralPlaneCompressibleEulerModel,
    )
    from legoesm.grids.plane import create_plane_grid
    from legoesm.grids.vertical import create_height_coordinate

    grid = create_plane_grid(nx=20, ny=4, nlev=20, dx=200.0, dy=200.0,
                             dtype=_run_dtypes[0])
    hc = create_height_coordinate(grid.nlev, H=4000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    hc, tm = to_run_precision((hc, tm))
    model = SpectralPlaneCompressibleEulerModel(
        grid, hc, tm, CompressibleEulerConfig(
            sponge_coeff=0.05, sponge_width=1000.0, hyperdiff_coeff=0.0,
            hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
            semi_implicit_acoustic=False, use_coriolis=False,
            fix_mass=False, anchor_mass_to_initial=False))
    r = jnp.sqrt(((grid.xc[None, :, None] - 2000.0) / 1000.0) ** 2
                 + ((hc.z_full[None, None, :] - 2000.0) / 1000.0) ** 2)
    th = jnp.broadcast_to(2.0 * jnp.cos(0.5 * jnp.pi * r) ** 2 * (r < 1.0),
                          (grid.ny, grid.nx, grid.nlev))
    base = make_rest_state(grid, hc, dtype=_run_dtypes[0])
    base = _pe_ic(ic, lambda: base, lambda: _add_wind(base, grid))
    phys = to_run_precision(base._replace(
        theta_prime=base.theta_prime.replace(data=th),
        rho_prime=base.rho_prime.replace(data=-hc.rho_ref * th / hc.theta_ref)))
    state = to_run_precision(model.to_spectral(phys))

    area = jnp.asarray(grid.area_T, jnp.float64)

    def diags(st):
        ph = model.to_physical(st)
        return (compute_dry_mass_plane(ph, grid, hc, tm),
                _plane_energy(ph, hc, tm, area))

    return integrate("nh_plane_spectral",
                     momentum=lambda st: _plane_momentum(
                         model.to_physical(st), grid, hc, tm),
                     evolving=lambda st: (st.u_hat, st.v_hat, st.w_hat,
                                          st.theta_prime_hat,
                                          st.rho_prime_hat),
                     model=model, variant="20x4x20",
                     state=state, diags=diags,
                     n_steps=n_steps, dt=dt, energy_diagnostic="exact",
                     notes=f"the nh_plane {ic} deck through the spectral wrapper; "
                           "energy = the exact dry total")


# ---------------------------------------------------------------------------
# Ocean
# ---------------------------------------------------------------------------

def probe_ocean_spectral(n_steps=20, dt=600.0, n_max=21):
    from legoesm.core.field import Field
    from legoesm.grids.gaussian import (
        create_gaussian_grid,
        sh_analysis,
        sh_analysis_3d,
        sh_synthesis,
        sh_synthesis_3d,
        uv_from_vordiv_3d,
    )
    from legoesm.ocean.dynamics.spectral_ocean_pe import (
        SpectralOceanModel,
        rest_state_spectral_ocean,
    )
    from legoesm.ocean.state import SpectralOceanConfig
    from legoesm.ocean.tracer_remainder import whole
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_gaussian_grid(n_max, run_dtype=_run_dtypes[0])
    z = create_ocean_z_star(8, H_max=4000.0)
    # AQUAPLANET (land_lat_threshold=90): with a land mask the spectral
    # ocean is documented unsupported (Gibbs ringing at the coast, issue #99)
    # and loses 4.0e-5 volume / 2.0e-5 heat+salt in 20 steps (T21L8, land
    # poleward of 80 deg, measured 2026-12-01), above the gate's 1e-5
    # ceiling -- recorded as debt in docs/dycore_acceptance.md.
    state = to_run_precision(rest_state_spectral_ocean(
        grid, z, H_max=4000.0, land_lat_threshold=90.0))
    # the same SSH bump + salinity anomaly as the grid-point ocean probes,
    # analysed to spectral space (from rest the aquaplanet only moves at
    # round-off, which is not evolution)
    d2 = grid.lat2d ** 2 + jnp.angle(jnp.exp(1j * (grid.lon2d - jnp.pi))) ** 2
    shape = jnp.exp(-d2 / _SSH_BUMP_WIDTH_RAD ** 2)
    state = state._replace(
        eta_hat=state.eta_hat.replace(data=state.eta_hat.data + sh_analysis(
            grid, _SSH_BUMP_M * shape)),
        S_hat=state.S_hat.replace(data=state.S_hat.data + sh_analysis_3d(
            grid, jnp.broadcast_to((_SALT_BUMP_PSU * shape)[..., None],
                                   shape.shape + (z.n_levels,)))))
    model = SpectralOceanModel(grid, z, SpectralOceanConfig(
        use_conservation_fixer=False))
    g = model.grid
    area = (g.radius ** 2) * g.weights[:, None] * (2.0 * jnp.pi / g.n_lon)

    cos3 = jnp.maximum(g.cos_lat[:, None, None], 1.0e-6)

    def winds(view):
        # the core's own grid-space winds (spectral_ocean_pe tendencies:
        # uv_from_vordiv_3d / max(cos lat, 1e-6); aquaplanet, all wet)
        u_cos, v_cos = uv_from_vordiv_3d(g, view.vor_hat, view.div_hat)
        return u_cos / cos3, v_cos / cos3

    energy = _ocean_total_energy_fn(
        model.config, z, grid_type="spectral",
        grid=SimpleNamespace(area=area), cell_velocity=winds)

    def view_of(s):
        # grid-space view of the spectral state for the shared _ocean_diags_fn
        def as_field(x):
            return Field(data=x, name="x", dims=(), units="")
        s = whole(s, ("T_hat", "S_hat"))
        return SimpleNamespace(
            eta=as_field(sh_synthesis(g, s.eta_hat.data).real),
            T=as_field(sh_synthesis_3d(g, s.T_hat.data).real),
            S=as_field(sh_synthesis_3d(g, s.S_hat.data).real),
            T_lo=None, S_lo=None,
            H_bathy=as_field(sh_synthesis(g, s.H_bathy_hat.data).real),
            land_mask=s.land_mask_grid,
            vor_hat=s.vor_hat.data, div_hat=s.div_hat.data)

    view_diags = _ocean_diags_fn(view_of(state), z, area, energy,
                                 model.config.rho_0)

    def diags(s):
        return view_diags(view_of(s))

    def momentum(s):
        view = view_of(s)
        return _ocean_momentum(view, z, winds(view)[0], g.lat2d, area,
                               g.radius)

    return integrate("ocean_spectral", model=model, momentum=momentum,
                     evolving=lambda st: (st.eta_hat, st.vor_hat, st.div_hat,
                                          st.T_hat, st.S_hat),
                     variant=f"T{n_max}L8 aquaplanet", state=state,
                     diags=diags, n_steps=n_steps, dt=dt,
                     energy_diagnostic="exact",
                     notes=("rest state + SSH bump + salinity anomaly, "
                            "aquaplanet, mass=volume, grid-space synthesis; "
                            + _OCEAN_NOTE.split("; ", 1)[1]))



# ---------------------------------------------------------------------------
# Registry of probes (name -> function); the gate's budgets.json is keyed
# by these names.
# ---------------------------------------------------------------------------

PROBES: dict[str, Callable[[], ProbeResult]] = {
    "sw_spectral": probe_sw_spectral,
    "sw_latlon": probe_sw_latlon,
    "sw_cubed_sphere": probe_sw_cubed_sphere,
    "sw_mpas": probe_sw_mpas,
    "pe_spectral": probe_pe_spectral,
    "pe_speedy": probe_pe_speedy,
    "nh_icon": probe_nh_icon,
    "pe_cubed_sphere": probe_pe_cubed_sphere,
    "pe_latlon": probe_pe_latlon,
    "pe_mpas": probe_pe_mpas,
    "nh_cubed_sphere": probe_nh_cubed_sphere,
    "ocean_cubed_sphere": probe_ocean_cubed_sphere,
    "ocean_latlon": probe_ocean_latlon,
    "ocean_mpas": probe_ocean_mpas,
    "nh_spectral": probe_nh_spectral,
    "nh_mpas": probe_nh_mpas,
    "ocean_spectral": probe_ocean_spectral,
    "nh_plane": probe_nh_plane,
    "nh_plane_spectral": probe_nh_plane_spectral,
}


def run_probe(name: str, precision: str = "fp64", **deck) -> ProbeResult:
    """Run one probe; an exception becomes an ``ERROR`` result (NaN drifts).
    ``deck`` goes to the probe function (e.g. ``ic="wave"``)."""
    t0 = time.time()
    try:
        with _run_policy(precision), refuse_reduced_products():
            result = PROBES[name](**deck)
        if result.name != name:
            raise RuntimeError(f"probe {name!r} reported name {result.name!r}")
        return result
    except Exception as e:  # noqa: BLE001 -- reported, and fails every budget
        tb = traceback.format_exception_only(e)[0].strip()      # without jax's own notes
        return ProbeResult(name=name, solver="?", variant="?",
                           mass_rel_max=math.nan, energy_rel_max=math.nan,
                           mass_rel_end=math.nan, energy_rel_end=math.nan,
                           n_steps=0, wall=time.time() - t0,
                           x64=bool(jax.config.jax_enable_x64),
                           status="ERROR", notes=tb[:300],
                           precision=precision)
