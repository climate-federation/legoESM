"""Compare default and hard one-moment kernels with the stage 1 repository head."""
import argparse
from importlib import import_module
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ORACLES = HERE.parents[1]
ROOT = HERE.parents[3]
PACKAGE = "packages/atmosphere/legoesm/atmosphere/physics/microphysics"
MODULE = "legoesm.atmosphere.physics.microphysics"


def run(base=None):
    for module in ("icon_graupel", "icon_cloudice"):
        leaf = import_module(f"{MODULE}.{module}")
        if base:
            snapshot = subprocess.check_output(
                ["git", "-C", str(ROOT), "show", f"{base}:{PACKAGE}/{module}.py"])
            exec(compile(snapshot, f"{base}:{module}.py", "exec"), leaf.__dict__)
    report = {}
    for experiment, module in (("graupel_1mom", "icon_graupel"), ("cloudice_1mom", "icon_cloudice")):
        oracle = ORACLES / experiment
        sys.path.insert(0, str(oracle / "port"))
        methods = runpy.run_path(str(oracle / "port" / "smooth_gaps.py"))
        sys.path.pop(0)
        fields, init, opts = next((a, i, o) for name, a, i, o in methods["cases"](oracle / "banked" / "fixtures")
                                  if name == "base")
        leaf = import_module(f"{MODULE}.{module}")
        hard = getattr(leaf, f"{module.upper()}_HARD_LIMIT")
        for kind, widths in (("hard", hard), ("default", methods["default_widths"]())):
            out = methods["run"](fields, init, opts, widths)
            report.update({f"{module}.{kind}.{key}": value for key, value in out.items()})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    output = run(args.baseline)
    if args.save:
        np.savez_compressed(args.save, **output)
    if args.compare:
        with np.load(args.compare) as other:
            assert set(other.files) == set(output)
            for key, data in output.items():
                np.testing.assert_array_equal(np.ascontiguousarray(data).view(np.uint8),
                                              np.ascontiguousarray(other[key]).view(np.uint8),
                                              err_msg=key)
        print(f"RESULT unchanged one-moment hard and default: {len(output)}/{len(output)} arrays bitwise")


if __name__ == "__main__":
    main()
