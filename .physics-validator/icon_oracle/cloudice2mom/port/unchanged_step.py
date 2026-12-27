"""Digest one short MPAS trajectory and every legacy registry on either checkout."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
from legoesm.atmosphere.physics.microphysics.integration import min_tracer_slots
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver
from legoesm.driver.physics_pipeline import moisture_registry_for


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    # Stage 1 cloudice is also absent on the specified main baseline.
    shared = set(MicrophysicsConfig._fields) - {"scheme", "icon_cloudice"} - {"icon_cloudice2mom"}
    registries = {}
    for scheme in sorted(shared | {"none"}):
        registry = moisture_registry_for(scheme)
        registries[scheme] = dict(tracers=registry.tracers, minimum=min_tracer_slots(scheme))
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="mpas", dt=300.0),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=0),
        days=301.0 / 86400.0, dataset="analytical", distributed=False, n_devices=1,
        turbulence="none", radiation="none", convection="none", microphysics="kessler",
        gravity_wave_drag="none", cloud_scheme="none", precision="fp64")
    args.output.mkdir(parents=True, exist_ok=True)
    driver = ModelDriver(cfg, output_dir=str(args.output / "run"))
    driver.setup()
    assert driver.run(segment_callback=lambda *_: None) == "COMPLETED"
    leaves = jax.tree_util.tree_flatten_with_path(driver.state)[0]
    state = {jax.tree_util.keystr(path): hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
             for path, x in leaves if hasattr(x, "dtype")}
    report = json.loads(json.dumps(dict(registries=registries, state_sha256=state)))
    (args.output / "digest.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.compare:
        assert report == json.loads(args.compare.read_text())
        print(f"RESULT unchanged: {len(registries)} registries/minima and {len(state)} MPAS state arrays bitwise")


if __name__ == "__main__":
    main()
