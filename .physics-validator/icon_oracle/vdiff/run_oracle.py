"""Run and bank the compiled single-column oracle through ctypes."""
import argparse
import ctypes as ct
from pathlib import Path
import re

import numpy as np

from extract import DIAG, SOLVER
from fixtures import CASES, fixture, output_shapes
from legoesm import constants


def bind(library):
    run = ct.CDLL(str(library)).run_vdiff
    run.restype = None
    nd = np.ctypeslib.ndpointer(dtype=np.float64, flags=("F_CONTIGUOUS", "ALIGNED"))
    options = np.ctypeslib.ndpointer(dtype=np.int32, flags=("F_CONTIGUOUS", "ALIGNED"))
    run.argtypes = [ct.c_int] * 3 + [options] + [nd] * (9 + len(output_shapes(10, 2, 3)))
    return run


def call(run, data):
    n, ntr = data["tracers"].shape
    nt = data["tile"].shape[0]
    out = {key: np.empty(shape, dtype=np.float64, order="F")
           for key, shape in output_shapes(n, ntr, nt).items()}
    run(n, ntr, nt, *(np.asfortranarray(a) for a in data.values()), *out.values())
    for key, arr in out.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"oracle returned nonfinite {key}")
    return out


def coverage(directory, bank):
    report = ["gcov -b -c, gfortran 10.2.0, instrumented oracle checked byte-for-byte against the bank.",
              "Source IF arms below. Branch counts can include generated descriptor and boolean branches."]
    for filename in ("vdiff_diag", "vdiff_solver", "mo_convect_tables", "mo_thdyn_functions"):
        gcov = directory / f"{filename}.f90.gcov"
        source = ""
        branches = []
        executable = executed = 0
        offset = 0
        extracted = DIAG if filename == "vdiff_diag" else SOLVER if filename == "vdiff_solver" else {}
        source_file = {"vdiff_diag": "mo_turb_vdiff_diag", "vdiff_solver": "mo_turb_vdiff"}.get(filename, filename)
        for line in gcov.read_text().splitlines():
            match = re.match(r"\s*([^:]+):\s*(\d+):(.*)", line)
            if match:
                if branches:
                    report.append(f"  {source} [{', '.join(branches)}]")
                count, number, code = match.groups()
                count = count.strip().rstrip("*")
                executable += count.isnumeric() or count == "#####"
                executed += count.isnumeric() and int(count) > 0
                header = re.match(r"\s*(?:REAL\(wp\)\s+)?(?:SUBROUTINE|FUNCTION)\s+(\w+)", code, re.I)
                if header and header[1].lower() in extracted:
                    offset = extracted[header[1].lower()][0] - int(number)
                source = f"{source_file}.f90:{int(number) + offset}: {code.strip()}"
                branches = []
            elif line.startswith("branch") and re.match(r".*:\s*(?:ELSE\s+)?IF\s*\(", source, re.I):
                branches.append(line.strip())
        if branches:
            report.append(f"  {source} [{', '.join(branches)}]")
        report.append(f"RESULT lines {filename}: {executed}/{executable}")

    report.append("Fixture hits, counted from banked outputs and geometry:")
    for name in CASES:
        with np.load(bank / f"{name}.npz") as data:
            h = data["full"][:-1, 0] - data["half"][-1, 0]
            cbl = data["scalar"][0]
            ri = data["interior"][:, 8]
            lmix = data["interior"][:, 9]
            tte = data["interior"][:, 1]
            report.append(f"  {name}: Ri(+/0/-) {sum(ri > 0)}/{sum(ri == 0)}/{sum(ri < 0)}, "
                          f"CBL(lower/upper) {sum(h <= 0.5 * cbl)}/{sum((h > 0.5 * cbl) & (h <= cbl))}, "
                          f"lmix cap {sum(lmix == data['params'][6])}, TTE min {sum(tte == 1e-10)}, "
                          f"variance min {sum(data['interior'][:, 0] == 1e-10)}, CBL={cbl:.6g} m")
            z = data["full"][:, 0] - data["half"][-1, 0]
            shear = (np.diff(data["full"][:, 4])**2 + np.diff(data["full"][:, 5])**2) / np.diff(z)**2
            coriolis, ustar = data["fc"]
            ustar = data["params"][1] if data["options"][1] == 1 else ustar
            indicators = {
                "shear-floor": int(sum(shear <= 1e-5)),
                "coriolis-floor": int(abs(coriolis) <= 5e-5),
                "dynamic-height-cap": int(0.3 * ustar / max(abs(coriolis), 5e-5) >= z[0]),
                "old-TTE-floor": int(sum(data["full"][:-1, 14] <= 1e-10)),
                "new-variance-floor": int(sum(data["tendency"][:, 8] == 1e-10)),
                "temperature-below-freezing": int(sum(data["full"][:, 6] < constants.T_freeze)),
            }
            water = data["options"][3] - 1
            if water < len(data["tile"]) and data["tile"][water, 2] > 0:
                speed = np.sqrt((1.5 * data["solution"][-1, 0] - data["boundary"][4])**2
                                + (1.5 * data["solution"][-1, 1] - data["boundary"][5])**2
                                + (0.5 * data["tile"][water, 3])**2)
                drag = data["tile"][water, 1] * max(speed, 1.0)
                indicators.update({
                    "relative-wind-floor": int(speed <= 1.0),
                    "viscous-cap": int(constants.nu_air / np.sqrt(drag) >= 0.01),
                    "roughness-floor": int(data["z0tile"][water] == 1.5e-5),
                })
            report.append("    " + ", ".join(f"{key}={value}" for key, value in indicators.items()))
    (bank / "coverage.txt").write_text("\n".join(report) + "\n")
    for line in report:
        if line.startswith("RESULT"):
            print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--coverage", type=Path)
    args = parser.parse_args()
    if args.coverage is not None:
        coverage(args.coverage, args.bank)
        return
    run = bind(args.library)
    for name in CASES:
        inputs = fixture(name)
        out = call(run, inputs)
        path = args.bank / f"{name}.npz"
        if args.check:
            with np.load(path) as archived:
                for key, arr in (inputs | out).items():
                    if archived[key].tobytes() != arr.tobytes():
                        raise ValueError(f"instrumented oracle changed {name}/{key}")
        else:
            np.savez_compressed(path, **inputs, **out)
    print(f"RESULT oracle {'coverage control bitwise' if args.check else 'banked'}: {len(CASES)} columns")


if __name__ == "__main__":
    main()
