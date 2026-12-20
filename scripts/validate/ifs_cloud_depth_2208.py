"""Bounded #2208 diagnosis; temporary callbacks observe the full host wrapper.

No physics changes. Fortran KCBOT/KCTOP are 1-based half-level indices;
PMFU extent is a different diagnostic. Run only on a batch CPU allocation:
    python -m scripts.validate.ifs_cloud_depth_2208 OUT_DIR
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.convection import _ifs_cumastrn as master
from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
from legoesm.atmosphere.physics.convection.config import BechtoldConfig
from legoesm.core.precision import PrecisionPolicy, set_policy
from scripts.plot.plot_ifs_ascent_vs_nlev import _cam_l32_column
from tests.atmosphere.test_bechtold_ifs_oracle import _DX, _deep_column, _kwargs


def depth_snapshot(paph, kcbot, kctop, ktype, ldcum, threshold_pa):
    """Record padded half-level pressures and the actual depth-test operands."""
    base, top = master.kget(paph, kcbot), master.kget(paph, kctop)
    return dict(kcbot=kcbot, kctop=kctop, ktype=ktype, ldcum=ldcum,
                base_pa=base, top_pa=top, depth_pa=base - top, threshold_pa=threshold_pa,
                depth_ge_threshold=(base - top >= threshold_pa))


def run_case(nlev, *, cam=False, threshold_pa=None):
    """Observe initial trigger, ascent entry/exit, and final wrapper result.

    ``threshold_pa`` overrides ONLY the master's depth split in this process
    (initial classification and reclassification); CUASCN/CUBASEN constants
    stay intact. This is a diagnostic counterfactual, never an adopted knob.
    """
    if not jax.config.jax_enable_x64:
        raise RuntimeError("#2208 requires JAX_ENABLE_X64=1")
    threshold = master.RDEPTHS if threshold_pa is None else threshold_pa
    col = _cam_l32_column() if cam else _deep_column(nlev=nlev)
    T, q, pf, ph = (a.astype(jnp.float64) for a in col)
    config = BechtoldConfig(use_ifs_ascent=True, dx_m=_DX)
    snapshots = {}

    def record(stage, values):
        if stage in snapshots:
            raise RuntimeError(f"duplicate stage {stage}: expected one column")
        snapshots[stage] = {k: np.asarray(v).item() for k, v in values.items()}

    def observe(stage, args, base, top, ktype, active):
        values = depth_snapshot(args["paph"], base, top, ktype, active, threshold)
        jax.debug.callback(lambda v: record(stage, v), values)

    originals = {name: getattr(master, name)
                 for name in ("cubasen", "cuascn", "cumastrn_column")}

    def wrapped(name):
        fn = originals[name]
        signature = inspect.signature(fn)

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            if name == "cuascn":
                jax.debug.callback(lambda v: record("ascent_entry", v),
                                   dict(ktype=bound["ktype"], ldcum=bound["ldcum"]))
            out = fn(*args, **kwargs)
            if name == "cubasen":
                # CUBASEN has no KTYPE output. Read the actual initial type
                # from CUASCN's input below instead of reimplementing it.
                observe("trigger", bound, out["kcbot"], out["kctop"],
                        None, out["ldcum"])
            elif name == "cuascn":
                observe("ascent_exit", bound, out["kcbot"], out["kctop"],
                        out["ktype"], out["ldcum"])
            else:
                observe("final", bound, out.kcbot, out.kctop, out.ktype, out.ldcum)
            return out
        return call

    # Each call traces fresh scan bodies; do not allow cached diagnostic closures
    # or the counterfactual threshold to leak across cases.
    jax.clear_caches()
    with (patch.object(master, "RDEPTHS", threshold),
          patch.object(master, "cubasen", wrapped("cubasen")),
          patch.object(master, "cuascn", wrapped("cuascn")),
          patch.object(master, "cumastrn_column", wrapped("cumastrn_column"))):
        out, _, _ = bechtold_convection(T, q, pf, ph, config=config, **_kwargs(*T.shape))
        jax.block_until_ready(out)
        jax.effects_barrier()
    if set(snapshots) != {"trigger", "ascent_entry", "ascent_exit", "final"}:
        raise RuntimeError(f"missing classification stages: {list(snapshots)}")
    snapshots["trigger"]["ktype"] = snapshots["ascent_entry"]["ktype"]
    flux = np.asarray(out.ifs_cloudsc_conv.pmfu)[0]
    active = np.flatnonzero(flux > 0)
    inputs_sha = hashlib.sha256(b"".join(np.asarray(a).tobytes() for a in (T, q, pf, ph))).hexdigest()
    row = dict(nlev=nlev, grid="CAM6 hybrid" if cam else "uniform sigma",
               threshold_pa=threshold, stages=snapshots, inputs_sha256=inputs_sha,
               config=config._asdict(), input_dtype=str(T.dtype),
               wrapper_ktype=int(out.ifs_cloudsc_conv.ktype[0]),
               mass_flux_base_pa=float(ph[0, active[-1]]) if active.size else None,
               mass_flux_top_pa=float(ph[0, active[0]]) if active.size else None)
    return row, out


def main(out_dir):
    set_policy(PrecisionPolicy.fp64())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run_case(n)[0] for n in (30, 32, 40, 60)]
    rows.append(run_case(32, cam=True)[0])
    perturbation = run_case(32, cam=True, threshold_pa=10000.0)[0]
    root = Path(__file__).resolve().parents[2]
    imported_sources = {str(Path(inspect.getsourcefile(obj)).resolve())
                        for obj in (master.cumastrn_column, master.cubasen,
                                    _deep_column, _cam_l32_column)}
    payload = dict(imported_sources_sha256={
                       name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                       for name in sorted(imported_sources)},
                   sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   jax_version=jax.__version__, jax_enable_x64=jax.config.jax_enable_x64,
                   platform=jax.default_backend(), precision_policy="fp64", rows=rows,
                   perturbation=perturbation, created_utc=datetime.now(timezone.utc).isoformat(),
                   sample="synthetic existing deep fixture; one column, one call, dt=112.5 s",
                   fluxes_w_m2=dict(shf=-20.0, lhf=-100.0))
    (out_dir / "cloud_depth.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    for row in [*rows, perturbation]:
        print(json.dumps({k: v for k, v in row.items() if k != "config"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
