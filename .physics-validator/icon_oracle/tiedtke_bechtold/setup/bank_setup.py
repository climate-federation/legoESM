"""Compile the standalone ICON setup oracle and bank its inputs and outputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "banked" / "fixtures"


def bank(compiler, output):
    pressures = dict(synthetic=np.array([
        [90000, 6000, 35000, 35001, 68000, 72000, 85000, 101325],
        [100, 1000, 2000, 3000, 4000, 5000, 5900, 6000],
        [50000, 50000, 85000, 90000, 35000, 82000, 85000, 100000],
        [100, 2000, 2000, 2000, 2000, 2000, 2000, 2000],
    ], dtype=np.float64))
    geopotential = dict(synthetic=np.array([
        [4000, 2000, 1600, 1500, 650, 541, 540, 0],
        [539, 400, 300, 200, 100, 90, 80, 70],
        [4000, 2500, 0, 200, 2000, 800, 600, 100],
        [4100, 3900, 2500, 2000, 1850, 1750, 1650, 1550],
    ], dtype=np.float64))
    gravity = dict(synthetic=1.0)  # Synthetic geo_full equals height.
    for name in ("L32", "L137", "STRESS"):
        with np.load(FIXTURES / f"L13_{name}.npz") as f:
            pressures[name] = f["in_pap"]
            geopotential[name] = f["in_pgeo"]
            gravity[name] = json.loads(str(f["state"]))["rg"]

    latitudes = np.array([-35., -30., -27.3, -25., -24., 0., 24., 25., 28.7, 30., 35.])
    neighbours = np.array([
        [100.] * 9,
        [100.] * 9,
        [100.] * 9,
        [100.] * 9,
        [400., 500., 600., 700., 800., 900., 1000., 1100., 100.],
        [10.1, 210.3, 500.6, 1100.2, 800.4, 500.6, 76.3, 101.7, 245.9],
    ])
    own = np.array([100., 300., 320.5, 2500., 500., 450.5])
    resolution = np.array([13000., 13000., 13000., 1000., 13000., 13000.])
    centres = np.array([0.17, 0.015, 0.018])
    edges = np.array([[0.2, 0.3, 0.4], [1., 0.15, 0.7], [0.001, 0.007, 0.0]])

    def row(values):
        return " ".join(str(float(value)) for value in values)

    ncol = sum(len(p) for p in pressures.values())
    inputs = [str(ncol)]
    data = {}
    for name, p in pressures.items():
        phi, rg = geopotential[name], gravity[name]
        data.update({f"{name}_p": p, f"{name}_phi": phi, f"{name}_rg": rg})
        for pc, gc in zip(p, phi):
            inputs.extend((f"{len(pc)} {rg}", row(pc), row(gc)))
    inputs.extend([str(len(latitudes)), *map(str, latitudes), str(len(own))])
    inputs.extend(row([h, dx, *ns]) for h, dx, ns in zip(own, resolution, neighbours))
    inputs.append(str(len(centres)))
    for centre, edge in zip(centres, edges):
        inputs.extend((f"{len(edge)} {centre}", row(edge)))

    flags = ["-O0", "-ffp-contract=off"]
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        binary = Path(directory) / "setup_oracle"
        subprocess.run([compiler, *flags, str(HERE / "setup_oracle.f90"), "-o", str(binary)],
                       check=True)
        run = subprocess.run([str(binary)], input="\n".join(inputs) + "\n",
                             capture_output=True, text=True, check=True)
    lines = iter(run.stdout.splitlines())
    for name, p in pressures.items():
        data[f"{name}_levels"] = np.array([next(lines).split() for _ in p], dtype=np.int32)

    def results(n):
        return np.array([float(next(lines)) for _ in range(n)])

    data.update(
        latitude=latitudes, tropics_mask=results(len(latitudes)),
        own=own, neighbours=neighbours, resolution=resolution, mtnmask=results(len(own)),
        centres=centres, edges=edges, cell_avg=results(len(centres)),
    )
    if next(lines, None) is not None:
        raise ValueError("Unexpected extra oracle output")
    np.savez(output, **data)
    print(f"{ncol * 4 + len(latitudes) + len(own) + len(centres)} setup oracle values banked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="gfortran")
    parser.add_argument("--output", type=Path, default=HERE / "setup_oracle.npz")
    args = parser.parse_args()
    bank(args.compiler, args.output.resolve())
