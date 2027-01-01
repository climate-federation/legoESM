"""Run the atmosphere test matrix with solver-identity recording (gate tier 2).

``python scripts/matrix/_gate_matrix_shim.py <run_atmosphere_test_matrix args>``

The matrix records no solver identity, so this shim wraps the ``step`` of
every registry class (``tests/dycore_gate/registry.py``) and the FV3 duo SW
stepper function before the matrix runs.  Every class with a callable
``step`` under the atmosphere and ocean dynamics packages is wrapped too,
so an unregistered core is recorded.  Each ``summary.json`` record then
carries ``solvers`` (the sorted
``"module.Class|variant"`` of every core stepped since the previous record;
variant = the FV3 duo ``hydrostatic`` switch, else empty) and
``solver_steps`` (the step-call count per identity).  ``scripts/matrix/dycore_gate.py``
checks those against the registry.  The wrappers only observe: each calls
the original unchanged.

The shim also pins the relaxed cell centres of the Voronoi meshes
(``pin_mesh_centres``): 50 Lloyd steps amplify one ulp to about 1e-3 of a cell
area, so a mesh relaxed on another CPU is a different initial condition.
"""
from __future__ import annotations

import collections
import functools
import importlib
import inspect
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: identity -> step-call count since the last ``record`` call
STEPPED: collections.Counter = collections.Counter()
#: packages whose every class with a callable ``step`` is instrumented, so
#: an UNREGISTERED core stepped by the matrix is recorded too
INSTRUMENT_ROOTS = ("legoesm.atmosphere.dynamics", "legoesm.ocean.dynamics")
FUNCTION_CORES = ("legoesm.core.fv3_duo_stepper.advance_duo_outer_step",)


def _variant(obj) -> str:
    cfg = getattr(obj, "config", None)
    if type(obj).__name__ == "FV3DuoDynamicsModel":
        return f"hydrostatic={bool(cfg.hydrostatic)}"
    return ""


#: canonical key -> class object, filled by ``all_step_classes`` (a nested
#: or alias-exposed class is wrapped through its OBJECT, never re-imported
#: by dotted path)
CLASS_OBJECTS: dict = {}


#: class keys whose ``step`` is wrapped (their own entries record themselves)
_WRAPPED: set[str] = set()


def instrument(keys, missing_ok=(), always_record=()) -> list[str]:
    # ``always_record`` is kept for callers: every entry is now recorded
    """Wrap ``step`` of every class key (and the function cores); returns
    the keys instrumented.  A key that cannot be resolved is an error,
    except for ``missing_ok`` keys (deleted RETIRED solvers)."""
    done = []
    for key in keys:
        mod_name, name = key.rsplit(".", 1)
        if key in CLASS_OBJECTS:
            obj = CLASS_OBJECTS[key]
        else:
            from tests.dycore_gate.registry import resolve
            try:
                obj = resolve(key)
            except LookupError:
                if key in missing_ok:
                    continue
                raise RuntimeError(f"shim cannot instrument {key}")
        if key in FUNCTION_CORES:
            orig_fn = obj

            if getattr(orig_fn, "_gate_wrapped", False):
                done.append(key)            # idempotent: wrap once
                continue

            @functools.wraps(orig_fn)
            def fn_wrapper(*a, _k=key, _f=orig_fn, **kw):
                STEPPED[f"{_k}|"] += 1
                return _f(*a, **kw)
            fn_wrapper._gate_wrapped = True
            setattr(importlib.import_module(mod_name), name, fn_wrapper)
        elif inspect.isclass(obj):
            orig_step = obj.__dict__.get("step")
            if getattr(orig_step, "_gate_wrapped", False):
                _WRAPPED.add(key)
                done.append(key)            # idempotent: wrap once
                continue
            if orig_step is None:          # inherited step: wrap on the class
                orig_step = obj.step

            # the class that DEFINED the implementation being wrapped: an
            # alias (``Approved.step = Retired.step``) runs Retired's code
            raw = inspect.unwrap(orig_step)
            impl_owner = (f"{raw.__module__}."
                          f"{raw.__qualname__.rsplit('.', 1)[0]}"
                          if "." in getattr(raw, "__qualname__", "") else None)

            @functools.wraps(orig_step)
            def step_wrapper(self, *a, _k=key, _s=orig_step,
                             _impl=impl_owner, **kw):
                # a core is recorded when it is the receiver's own class;
                # an ALWAYS-recorded (retired) implementation is recorded on
                # every entry, e.g. reached through super() from a subclass;
                # an implementation borrowed from another class is recorded
                # under that class too
                # EVERY entry records: the receiver's own class with its
                # variant; a base/shared implementation entered by another
                # receiver (super(), inheritance) under its own key, so an
                # unreviewed superclass cannot run unseen
                own = type(self).__module__ + "." + type(self).__qualname__
                STEPPED[f"{_k}|{_variant(self) if own == _k else ''}"] += 1
                if _impl is not None and _impl != _k:
                    STEPPED[f"{_impl}|"] += 1
                if "step" in getattr(self, "__dict__", {}):
                    # an INSTANCE-installed step around the class step: its
                    # extra work runs unprobed; recorded under an
                    # unregistered key so the validator rejects it
                    STEPPED[f"{own}#instance-step|"] += 1
                if own != _k and own not in _WRAPPED:
                    # an UNINSTRUMENTED receiver (an out-of-root subclass
                    # inheriting this step, overriding its tendencies) is
                    # recorded too: the validator rejects it as unregistered
                    STEPPED[f"{own}|"] += 1
                return _s(self, *a, **kw)
            step_wrapper._gate_wrapped = True
            obj.step = step_wrapper
            _WRAPPED.add(key)
        done.append(key)
    return done


def module_classes(mod) -> list:
    """Every class DEFINED in ``mod``: module-level bindings and, recursively,
    classes nested in those classes' namespaces (``Outer.Core``)."""
    out, stack, seen = [], list(vars(mod).values()), set()
    while stack:
        obj = stack.pop()
        if not inspect.isclass(obj) or id(obj) in seen or \
                obj.__module__ != mod.__name__:
            continue
        seen.add(id(obj))
        out.append(obj)
        stack.extend(vars(obj).values())
    return out


def all_step_classes(roots=INSTRUMENT_ROOTS) -> set[str]:
    """``module.Class`` of every class with a callable ``step`` defined under
    ``roots``.  An import failure is FATAL: a module the shim cannot see is
    a core it cannot record."""
    import pkgutil
    found = set()
    for root in roots:
        pkg = importlib.import_module(root)
        def _fail(name):
            raise ImportError(f"shim discovery could not import {name}")
        for info in [None] + list(pkgutil.walk_packages(
                pkg.__path__, root + ".", onerror=_fail)):
            name = root if info is None else info.name
            mod = importlib.import_module(name)   # failure is fatal
            for obj in module_classes(mod):
                # canonical key from the class itself: an alias binding
                # (``Alias = Core``) resolves to the same, single key
                if callable(getattr(obj, "step", None)):
                    key = f"{obj.__module__}.{obj.__qualname__}"
                    found.add(key)
                    CLASS_OBJECTS[key] = obj
    return found


#: unit-sphere cell centres of the 50-step level-5 mesh, fp64 (10242, 3)
MESH_CENTRES = REPO / "tests" / "dycore_gate" / "meshes" / "voronoi5_centres.npy"


def pin_mesh_centres() -> None:
    """Every Voronoi mesh of this process is built by the production code from
    the committed centres; a mesh they do not describe is refused."""
    import numpy as np
    from legoesm.grids import voronoi
    centres = np.load(MESH_CENTRES)
    build = voronoi._build_mesh_from_generators

    def relax(points, n_iter=50, density_fn=None):
        same = points.shape == centres.shape and n_iter == 50 and density_fn is None
        return centres.copy() if same else points

    def build_pinned(cell_xyz, *a, **kw):
        # every Voronoi mesh passes here, relaxed or not
        if not np.array_equal(cell_xyz, centres):
            raise ValueError(f"no pinned mesh for these {len(cell_xyz)} cells: "
                             "the gate has level 5 with 50 Lloyd steps only")
        return build(cell_xyz, *a, **kw)
    voronoi._lloyd_relaxation = relax
    voronoi._build_mesh_from_generators = build_pinned
    os.environ["LEGOESM_MESH_CACHE_DISABLE"] = "1"    # never load another mesh


def main(argv=None) -> None:
    from tests.dycore_gate.registry import REGISTRY

    # instrument BEFORE the matrix module (and its adapters) import anything,
    # so no early `from ... import <core>` binding can bypass a wrapper
    instrument(list(FUNCTION_CORES))      # before discovery imports anything
    retired = {k for k, e in REGISTRY.items()
               if e.status == "RETIRED_ATMOSPHERE"}
    instrument(sorted(set(REGISTRY) | all_step_classes()), missing_ok=retired,
               always_record=retired)
    pin_mesh_centres()
    import scripts.matrix.run_atmosphere_test_matrix as matrix
    orig_record = matrix.record

    @functools.wraps(orig_record)
    def record(*a, **kw):
        out = orig_record(*a, **kw)
        matrix.ALL_RESULTS[-1]["solvers"] = sorted(STEPPED)
        matrix.ALL_RESULTS[-1]["solver_steps"] = dict(sorted(STEPPED.items()))
        STEPPED.clear()
        return out
    matrix.record = record
    sys.argv = [str(Path(matrix.__file__))] + list(
        sys.argv[1:] if argv is None else argv)
    matrix.main()


if __name__ == "__main__":
    main()
