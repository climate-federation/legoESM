"""Run the atmosphere test matrix with solver-identity recording (gate tier 2).

``python scripts/matrix/_gate_matrix_shim.py <run_atmosphere_test_matrix args>``

The matrix records no solver identity, so this shim wraps the ``step`` of
every registry class (``tests/dycore_gate/registry.py``) and the FV3 duo SW
stepper function before the matrix runs.  Each ``summary.json`` record then
carries ``solvers``: the sorted ``"module.Class|variant"`` of every
registered core stepped since the previous record (variant = the FV3 duo
``hydrostatic`` switch, else empty).  ``scripts/matrix/dycore_gate.py``
checks those against the registry.  The wrappers only observe: each calls
the original unchanged.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: identities stepped since the last ``record`` call
STEPPED: set[str] = set()
FUNCTION_CORES = ("legoesm.core.fv3_duo_stepper.advance_duo_outer_step",)


def _variant(obj) -> str:
    cfg = getattr(obj, "config", None)
    if type(obj).__name__ == "FV3DuoDynamicsModel":
        return f"hydrostatic={bool(cfg.hydrostatic)}"
    return ""


def instrument(keys) -> list[str]:
    """Wrap ``step`` of every class key (and the function cores); returns
    the keys instrumented."""
    done = []
    for key in keys:
        mod_name, name = key.rsplit(".", 1)
        try:
            obj = getattr(importlib.import_module(mod_name), name)
        except (ImportError, AttributeError):
            continue    # a deleted (retired) solver; the registry tests
            #             fail for a missing GATED one
        if key in FUNCTION_CORES:
            orig_fn = obj

            @functools.wraps(orig_fn)
            def fn_wrapper(*a, _k=key, _f=orig_fn, **kw):
                STEPPED.add(f"{_k}|")
                return _f(*a, **kw)
            setattr(importlib.import_module(mod_name), name, fn_wrapper)
        elif inspect.isclass(obj):
            orig_step = obj.__dict__.get("step")
            if orig_step is None:          # inherited step: wrap on the class
                orig_step = obj.step

            @functools.wraps(orig_step)
            def step_wrapper(self, *a, _k=key, _s=orig_step, **kw):
                if type(self).__module__ + "." + type(self).__qualname__ == _k:
                    STEPPED.add(f"{_k}|{_variant(self)}")
                return _s(self, *a, **kw)
            obj.step = step_wrapper
        done.append(key)
    return done


def main(argv=None) -> None:
    import scripts.matrix.run_atmosphere_test_matrix as matrix
    from tests.dycore_gate.registry import REGISTRY

    instrument(list(REGISTRY))
    orig_record = matrix.record

    @functools.wraps(orig_record)
    def record(*a, **kw):
        out = orig_record(*a, **kw)
        matrix.ALL_RESULTS[-1]["solvers"] = sorted(STEPPED)
        STEPPED.clear()
        return out
    matrix.record = record
    sys.argv = [str(Path(matrix.__file__))] + list(
        sys.argv[1:] if argv is None else argv)
    matrix.main()


if __name__ == "__main__":
    main()
