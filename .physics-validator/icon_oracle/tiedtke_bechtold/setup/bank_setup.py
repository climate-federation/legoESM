"""Compile the standalone ICON setup oracle and bank its inputs and outputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from unittest.mock import patch
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "banked" / "fixtures"


SUVDF = ("rlam", "rkap", "rchar", "rvdifts", "rz0ice", "repdu2", "repust", "rsez0h", "rsez0q",
         "rnum", "rnuh", "rnuq", "rentr", "rpar", "rpar1", "rparsrf", "rparzi", "rlamsk", "lelwdd")
SUPHLI = ("lphylin", "lenopert", "rlptrc", "rlpal1", "rlpal2", "rlpbb", "rlpcc", "rlpdd",
          "rlpmixl", "rlpbeta", "rlpdrag", "rlpevap", "rlpp00", "lraisanen")
TUNE = ("gkdrag", "gkdrag_enh", "gkwake", "grcrit", "grcrit_enh", "gfrcrit", "minsso_m",
        "minsso_gwd_m", "blockred")
SUGWD = ("nktopg", "ngwdtop", *TUNE[:6], "minsso", "minsso_gwd", "blockred", "ngwdlim")
BOOL_PARAMS = {"lelwdd", "lphylin", "lenopert", "lraisanen"}
INT_PARAMS = {"nktopg", "ngwdtop", "ngwdlim"}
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

    phase = []
    for arm in ("N13", "L13"):
        with np.load(FIXTURES / f"{arm}_L32.npz") as fixture:
            st = json.loads(str(fixture["state"]))
            phase.append([st["rtice"], st["rtwat"]])
    inputs.extend([str(len(phase)), *(row(t) for t in phase)])

    gwd_pressure = (
        np.array([1., 9.8, 9.9, 999., 1000., 2000., 74999., 75000., 95000.]),
        np.linspace(1., 90000., 20),
        np.array([2., 4., 10., 42.]),
        np.array([10., 5000., 80000.]),
        np.r_[np.arange(1., 19.), 5000., 75000.],
    )
    gwd_tune = np.array([
        [.075, .075, 1.5, .25, .25, .4, 10., 0., 100.],  # ICON nwp_tuning_nml.f90:446–462
        [.06, .08, 1.7, .30, .35, .45, 12., 1., 120.],
    ])
    tune_rows = [0, 1, 0, 1, 0]
    inputs.append(str(len(gwd_pressure)))
    for i, (p, j) in enumerate(zip(gwd_pressure, tune_rows)):
        data[f"sugwd_p_{i}"] = p
        inputs.extend([str(len(p)), row(p), row(gwd_tune[j])])
    data.update(suphli_phase=np.array(phase), sugwd_tune=gwd_tune, sugwd_tune_rows=tune_rows)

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
    def bank_setup_fields(name, keys, n):
        rows = [next(lines).split() for _ in range(n)]
        for key, raw in zip(keys, zip(*rows, strict=True), strict=True):
            if key in BOOL_PARAMS:
                values = np.array([bool(int(x)) for x in raw])
            elif key in INT_PARAMS:
                values = np.array(raw, dtype=np.int32)
            else:
                values = np.array(raw, dtype=np.float64)
            data[f"{name}_{key}"] = values

    bank_setup_fields("suvdf", SUVDF, 1)
    bank_setup_fields("suphli", SUPHLI, len(phase))
    bank_setup_fields("sugwd", SUGWD, len(gwd_pressure))
    if next(lines, None) is not None:
        raise ValueError("Unexpected extra oracle output")
    np.savez(output, **data)
    nold = ncol * 4 + len(latitudes) + len(own) + len(centres)
    nnew = len(SUVDF) + len(SUPHLI) * len(phase) + len(SUGWD) * len(gwd_pressure)
    print(f"{nold} existing + {nnew} new setup oracle values banked")


def setup_checks(data, mutant=False):
    from legoesm.atmosphere.physics import _ifs_thermo as th
    from legoesm.atmosphere.physics.convection import _icon_cuparameters as params
    from legoesm.atmosphere.physics.gravity_wave_drag.icon_sso import IconSSOConfig, icon_sugwd

    keys = {"suvdf": SUVDF, "suphli": SUPHLI, "sugwd": SUGWD}

    def checks(name, result, i):
        assert tuple(result) == keys[name]
        for key, v in result.items():
            expected = data[f"{name}_{key}"][i]
            assert type(v) is (bool if key in BOOL_PARAMS else int if key in INT_PARAMS else float)
            yield f"{name}.{key}[{i}]", np.asarray(v, dtype=expected.dtype).tobytes() == expected.tobytes()

    out = list(checks("suvdf", params.icon_suvdf(), 0))
    for i, bundle in enumerate((th.icon_thermo(), th.lego_thermo())):
        assert tuple(data["suphli_phase"][i]) == (bundle.RTICE, bundle.RTWAT)
        if mutant:
            with patch.object(params, "_RLPAL1", 0.16):
                result = params.icon_suphli(bundle)
        else:
            result = params.icon_suphli(bundle)
        out.extend(checks("suphli", result, i))
    for i, row in enumerate(data["sugwd_tune_rows"]):
        p = data[f"sugwd_p_{i}"]
        tune = IconSSOConfig() if row == 0 else IconSSOConfig(**dict(zip(TUNE, data["sugwd_tune"][row])))
        out.extend(checks("sugwd", icon_sugwd(len(p), p, tune), i))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="gfortran")
    parser.add_argument("--output", type=Path, default=HERE / "setup_oracle.npz")
    parser.add_argument("--compare", action="store_true", help="compare the Python setups to the bank")
    parser.add_argument("--mutant", action="store_true", help="plant rlpal1=0.16 during comparison")
    args = parser.parse_args()
    if args.compare:
        with np.load(args.output) as data:
            checked = setup_checks(data, mutant=args.mutant)
        bad = [name for name, ok in checked if not ok]
        if args.mutant:
            print(f"RESULT mutant rlpal1: {len(bad)}/{len(checked)} values differ "
                  f"({'CAUGHT' if bad else 'NOT CAUGHT'})")
        else:
            print(f"RESULT SUVDF/SUPHLI/SUGWD: {len(checked) - len(bad)}/{len(checked)} bitwise")
        raise SystemExit(bool(bad) != args.mutant)
    bank(args.compiler, args.output.resolve())
