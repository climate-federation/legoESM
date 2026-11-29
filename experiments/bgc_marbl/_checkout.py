"""Make ``import legoesm`` resolve to THIS checkout, whatever is installed in the environment.

On this core ``legoesm`` is a namespace package spread over ``packages/*/legoesm`` and
``src/legoesm`` (no ``__init__.py`` at the top).  Python only assembles a namespace package when no
REGULAR package of that name is found anywhere on ``sys.path`` -- so an editable install of an older
checkout (which has ``src/legoesm/__init__.py``) wins over ``PYTHONPATH``, silently, and the first
module that exists only here fails with ModuleNotFoundError.

``use_this_checkout()`` removes such foreign ``legoesm`` locations from the import system for this
process only and puts this checkout's package directories first.  Nothing is changed on disk or in
the environment.
"""
from __future__ import annotations

import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def use_this_checkout(verbose: bool = False) -> str:
    ours = [os.path.join(ROOT, "src")] + sorted(p.rstrip("/") for p in glob.glob(os.path.join(ROOT, "packages", "*", ""))) + [ROOT]
    inside = lambda p: os.path.abspath(p or ".").startswith(ROOT + os.sep) or os.path.abspath(p or ".") == ROOT   # noqa: E731
    dropped = [p for p in sys.path if not inside(p) and os.path.isdir(os.path.join(p or ".", "legoesm"))]
    sys.path[:] = ours + [p for p in sys.path if p not in dropped and p not in ours]
    for f in list(sys.meta_path):                      # editable installs that redirect through an import hook
        name = f"{getattr(f, '__module__', '')}.{getattr(f, '__name__', type(f).__name__)}".lower()
        if "editable" not in name:
            continue
        table = getattr(f, "_redirections", None)      # the ``editables`` package: one finder, a name -> path table
        if isinstance(table, dict) and "legoesm" in table:
            dropped.append(str(table.pop("legoesm")))
        elif "legoesm" in name:                        # setuptools: one finder module per project
            sys.meta_path.remove(f)
            dropped.append(name)
    stale = [m for m in sys.modules if m == "legoesm" or m.startswith("legoesm.")]
    if stale and not all(inside(os.path.dirname(getattr(sys.modules[m], "__file__", None) or ROOT + os.sep)) for m in stale):
        for m in stale:
            del sys.modules[m]
    if verbose and dropped:
        print("legoesm: ignoring the copy at " + ", ".join(dropped) + f"; using {ROOT}", flush=True)
    return ROOT


if __name__ == "__main__":                             # python experiments/bgc_marbl/_checkout.py  -> report
    use_this_checkout(verbose=True)
    import legoesm
    print("legoesm is loaded from:")
    for p in legoesm.__path__:
        print("   ", p)
