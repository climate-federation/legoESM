"""Reuse graupel synthetic inputs and variants with cloudice's argument list.

Cloudice has no use3Dcdnc flag. Its namesake fixture verifies the same
cloudice result when the graupel-only input and flag are dropped.
"""
from pathlib import Path
import runpy

from oracle import G_ARRAYS

_RECIPE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "graupel_1mom" / "fixtures.py"))


def synthetic():
    arrays = _RECIPE["synthetic"]()
    return {k: arrays[k] for k in G_ARRAYS}


def variants():
    base, variants = _RECIPE["variants"]()
    del base["use3dcdnc"]
    return base, [(name, init, {k: v for k, v in opts.items() if k != "use3dcdnc"})
                  for name, init, opts in variants if name != "verbose"]
