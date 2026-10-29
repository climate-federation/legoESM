#!/usr/bin/env python
"""Forward bit-identity of the physics sub-step loop remat on REAL columns.

``legoesm.atmosphere.physics._shared.loop_remat`` wraps the bodies of the MG2
sedimentation, CLUBB sub-step and dropmixnuc mixing loops in
``jax.checkpoint`` (reverse-pass memory only).  This runs the production MPAS
physics (full variant, radiation on) once on the state of a production
checkpoint with the remat ON and once with it replaced by the identity in all
three modules, both jitted, and requires EVERY output leaf (tendencies, the
carried physics state, diagnostics) to be bitwise equal.

The physics is the run loop's own (``run_amip.main`` with the run's manifest
argv and ``--restart-from``; ``ModelDriver.run`` replaced by
``export_mpas_step``).  Prints ``BITWISE_OK n_leaves=...`` or exits 1 naming
the first differing leaf.  Restarting another commit's checkpoint needs
``LEGOESM_ALLOW_VERSION_DRIFT=1``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[3]
_MODULES = ("legoesm.atmosphere.physics.microphysics.output",
            "legoesm.atmosphere.physics.turbulence.clubb",
            "legoesm.atmosphere.physics.microphysics.cam6_dropmixnuc")


def _trainer():
    spec = importlib.util.spec_from_file_location(
        "train_amip_params_era5", REPO / "scripts/run/train_amip_params_era5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare_trees(a, b) -> tuple[int, str | None]:
    """``(n_leaves, first differing leaf path or None)``, bitwise."""
    la = jax.tree_util.tree_flatten_with_path(a)[0]
    lb = jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return len(la), f"leaf count {len(la)} != {len(lb)}"
    for (path, x), y in zip(la, lb):
        if hasattr(x, "dtype"):
            if not np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True):
                return len(la), jax.tree_util.keystr(path)
    return len(la), None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import importlib
    T = _trainer()
    man = json.loads((Path(a.run_dir) / "run_manifest.json").read_text())
    rargv = man["run"]["argv"][1:]

    def flag(name):
        return rargv[rargv.index(name) + 1]
    argv_run = T.launch_argv(Path(a.run_dir) / "run_manifest.json",
                             ic_path=flag("--ic-path"), land_ic=flag("--land-ic"),
                             start_day=float(flag("--start-day")), out=a.out)
    argv_run += ["--restart-from", a.checkpoint]
    _, exp = T.capture(argv_run, 0)
    f = dict(exp["forcing"])
    doy, sod = exp["calendar"](exp["step0"])
    f.update(day_of_year=jnp.asarray(doy), seconds_of_day=jnp.asarray(sod))
    mesh, sig = exp["model"].mesh, exp["model"].sigma_coord
    pfn = exp["physics_fn"]
    print(f"columns={exp['state'].T.data.shape[0]} step0={exp['step0']}", flush=True)

    def call():
        return pfn(exp["state"], mesh, sig, phys_state=exp["phys_state"], forcing=f)
    on = jax.jit(lambda: call())()
    mods = [importlib.import_module(m) for m in _MODULES]
    saved = [m.loop_remat for m in mods]
    try:
        for m in mods:
            m.loop_remat = lambda fn: fn
        off = jax.jit(lambda: call())()
    finally:
        for m, s in zip(mods, saved):
            m.loop_remat = s
    n, bad = compare_trees(on, off)
    if bad is not None:
        print(f"BITWISE_FAIL first differing leaf {bad} (of {n})", flush=True)
        return 1
    print(f"BITWISE_OK n_leaves={n}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
