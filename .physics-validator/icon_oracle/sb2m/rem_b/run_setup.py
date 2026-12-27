"""Compile-time fixtures for the remaining ICON two-moment setup routines."""

import argparse
import ctypes as ct
import subprocess
import sys
from pathlib import Path

import numpy as np

# Reuse the original banked-fixture comparison, including its uint64 comparison.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_oracle import cmd_compare  # noqa: E402


def call(lib, name, shape, *args):
    result = np.full(shape, np.nan, dtype=np.float64)
    fn = getattr(lib, f"setup_{name}")
    argtypes, values = [], []
    for arg in (*args, result):
        if isinstance(arg, np.ndarray):
            argtypes.append(ct.c_void_p)
            values.append(arg.ctypes.data)
        elif isinstance(arg, (int, np.integer)):
            argtypes.append(ct.c_int)
            values.append(int(arg))
        else:
            argtypes.append(ct.c_double)
            values.append(float(arg))
    fn.argtypes = argtypes
    fn.restype = None
    fn(*values)
    if not np.isfinite(result).all():
        raise RuntimeError(f"setup_{name} returned a non-finite or unwritten value")
    return result


def state_fixtures(oracle, particles):
    rain = call(oracle, "rain_coefficients", 5)
    mass_d = np.stack([p[4] * np.geomspace(p[3], p[2], 13) ** p[5] for p in particles])
    mass = np.stack([call(oracle, "mass", d.shape, i + 1, d.size, d) for i, d in enumerate(mass_d)])

    # The gscp7 particle definitions carry the liquid-water fit coefficients.
    fit = call(oracle, "particles", (6, 11), 7)[4:, 8:]
    lo = 10 ** (-fit[:, 1]) / fit[:, 0]
    hi = 10 ** (1 / fit[:, 2] - fit[:, 1]) / fit[:, 0]
    norm_d = np.column_stack(
        [
            lo / 2,
            np.nextafter(lo, 0),
            lo,
            np.nextafter(lo, np.inf),
            1.02 * lo,
            1.10 * lo,
            1.20 * lo,
            np.sqrt(lo * hi),
            0.98 * hi,
            np.nextafter(hi, 0),
            hi,
            np.nextafter(hi, np.inf),
            1.02 * hi,
            2 * hi,
        ]
    )
    norm = np.stack(
        [call(oracle, "normdiameter", d.shape, sp, d.size, d) for sp, d in zip((5, 6), norm_d)]
    )

    q = np.asfortranarray(np.geomspace(1e-20, 1e-3, 16).reshape(4, 4))
    q[0, 0] = 0
    ratio = np.array(
        [
            [0, -0.1, 1.01, 0.15],
            [0, 0.002, 0.006, 0.01],
            [0.5, 0.99, 0.994, 0.998],
            [1.0, 1.002, 1.006, 1.2],
        ]
    )
    liquid = np.asfortranarray(ratio * (q + 1e-20))
    i, j = np.unravel_index(np.arange(q.size)[::-1], q.shape)
    fi, fj = np.intc(i + 1), np.intc(j + 1)
    lwf = call(oracle, "lwf_idx", i.size, *q.shape, q, liquid, i.size, fi, fj)

    threshold = rain[3]
    rain_d = np.array(
        [
            0.0,
            0.1 * threshold,
            0.75 * threshold,
            0.99 * threshold,
            np.nextafter(threshold, 0),
            threshold,
            np.nextafter(threshold, np.inf),
            1.002 * threshold,
            1.006 * threshold,
            1.01 * threshold,
            1.016 * threshold,
            1.02 * threshold,
            1.022 * threshold,
            1.05 * threshold,
            2 * threshold,
            6 * threshold,
        ]
    )
    mue = call(oracle, "rain_relation", rain_d.shape, rain_d.size, rain_d)
    return dict(
        particles=particles,
        mass_d=mass_d,
        mass=mass,
        fit=fit,
        norm_d=norm_d,
        norm=norm,
        q=q,
        l=liquid,
        i=i.astype(np.int64),
        j=j.astype(np.int64),
        lwf=lwf,
        rain=rain,
        rain_d=rain_d,
        mue=mue,
    )


def host_fixtures(oracle, access, particles):
    # Call every private routine independently, including both indices in each collision moment.
    cases = [
        (sp, n, fexp, x)
        for sp, p in enumerate(particles, 1)
        for n, fexp, x in ((0, 0.0, p[3]), (1, p[5], p[2]), (2, 1.0 + p[7], np.sqrt(p[2] * p[3])))
    ]
    args = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 2.0, 1.0, 1.0], [0.5, -0.25, 1.5, 2.0]])
    moments = np.stack(
        [call(access, "moments", 9, sp, n, fexp, x, args[n]) for sp, n, fexp, x in cases]
    )
    explog = np.array([call(oracle, "fracmoment_explog", (), sp, fexp) for sp, n, fexp, x in cases])

    pairs = np.array([(5, 1), (6, 1), (5, 2), (6, 2)], dtype=np.int64)
    helper_cases = [(a, b, n, m) for a, b in pairs for n in range(2) for m in range(2)]
    collision_helpers = np.stack(
        [call(access, "collision_helpers", 10, *case) for case in helper_cases]
    )
    collisions = np.stack(
        [[call(oracle, "collisions", 46, a, b, full) for a, b in pairs] for full in range(2)]
    )

    cloud_parameters = [
        (mu, particles[0, 0], particles[0, 2]) for mu in dict.fromkeys(particles[:, 1])
    ]
    cloud_parameters.append((particles[0, 1], particles[2, 0], particles[2, 2]))
    autoconversion = np.stack(
        [call(oracle, "autoconversion", 3, *case) for case in cloud_parameters]
    )

    ccn_cases = [
        (has_n, has_cfg, code, 250.0e6, wcb)
        for has_n in (0, 1)
        for wcb in (0.1, 0.25)
        for has_cfg, code in [(0, 0), (1, -1), (1, 0), *((1, t) for t in (1, 6, 7, 8, 9))]
    ]
    ccn = np.stack([call(oracle, "ccn", 10, *case) for case in ccn_cases])
    diag = np.stack([call(oracle, "diag", 3, sp) for sp in range(1, 7)])
    return dict(
        moment_cases=np.array(cases),
        moment_args=args,
        moments=moments,
        explog=explog,
        pairs=pairs,
        helper_cases=np.array(helper_cases, dtype=np.int64),
        collision_helpers=collision_helpers,
        collisions=collisions,
        cloud_parameters=np.array(cloud_parameters),
        autoconversion=autoconversion,
        ccn_cases=np.array(ccn_cases),
        ccn=ccn,
        diag=diag,
    )


def check_invalid_ccn(oracle_path):
    # ICON's CASE DEFAULT aborts. Run it in a child so this cannot kill fixture generation.
    code = (
        "import ctypes, resource, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "from run_setup import call; "
        "resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
        "call(ctypes.CDLL(sys.argv[2]), 'ccn', 10, 0, 1, 2, 0., 0.1)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(Path(__file__).resolve().parent), str(oracle_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 0 or "Invalid value for ccn_type" not in result.stdout + result.stderr:
        raise RuntimeError(
            f"invalid CCN check failed ({result.returncode})\n{result.stdout}\n{result.stderr}"
        )
    return np.int64(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixtures = commands.add_parser("fixtures")
    fixtures.add_argument("oracle", type=Path)
    fixtures.add_argument("access", type=Path)
    fixtures.add_argument("outdir", type=Path)
    compare = commands.add_parser("compare")
    compare.add_argument("a", type=Path)
    compare.add_argument("b", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        args.skip = ""
        return cmd_compare(args)
    oracle_path = args.oracle.resolve()
    oracle, access = ct.CDLL(str(oracle_path)), ct.CDLL(str(args.access.resolve()))
    particles = call(oracle, "particles", (6, 11), 4)
    state = state_fixtures(oracle, particles)
    host = host_fixtures(oracle, access, particles)
    host["invalid_ccn"] = check_invalid_ccn(oracle_path)
    args.outdir.mkdir(parents=True, exist_ok=True)
    np.savez(args.outdir / "setup_state.npz", **state)
    np.savez(args.outdir / "setup_host.npz", **host)
    print(f"RESULT setup fixtures: {args.outdir} (2 npz, invalid CCN abort verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
