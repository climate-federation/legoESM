"""Settings the bank does not hold: 40 random call sequences of the compiled ICON library, to compare the port with.

    python fresh_cases.py LIBORACLE OUT_DIR
    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python compare_port.py OUT_DIR --no-ftz

LIBORACLE is the library of an oracle job.  Each sequence (init and two steps, a map after each) runs in a fresh process
with the processor's flush-to-zero mode on (ftz_control.py), as XLA's CPU backend has it.  Not banked.  No JAX.
"""
import importlib.util
import pathlib
import subprocess
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("stoch_pattern_ftz_control", pathlib.Path(__file__).with_name("ftz_control.py"))
ftz = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ftz)
fixtures = ftz.oracle.fixtures


def cases(earth_radius):
    r = np.random.default_rng(20261224)
    out = {}
    for k in range(40):
        fourier = k % 2 == 1
        n_patterns = int(r.integers(1, 4))
        n_scales = int(r.integers(1, n_patterns + 1))

        def pick(lo, hi):                                     # one value per scale, uniform in the logarithm
            return fixtures.pad(*(lo * (hi / lo) ** x for x in r.random(n_scales)))
        case = dict(npat=n_patterns, ncell=16, cseed=100 + k, member=int(r.integers(0, 50)), dtime=float(10.0 + 600.0 * r.random()),
                    ptime=pick(1800.0, 2.0e5), pvar=pick(1.0e-3, 3.0), ops=fixtures.seq(2),
                    pmodes=fixtures.pad(*map(int, r.integers(2, 14 if fourier else 60, n_scales)), kind=int))
        if fourier or k % 4 == 0:                             # a limited area; spherical harmonics may be used there too
            south, west, dlat, dlon = (float(lo + (hi - lo) * x) for (lo, hi), x in
                                       zip(((-60, 40), (-150, 100), (1, 19), (1, 31)), r.random(4), strict=True))
            case.update(limited_area=1, plam=int(fourier), box=(south, south + dlat, west, west + dlon))
        lo, hi = 6.0e4, 3.0e6
        if fourier:                                           # 0.05 to 1.5 times the doubled shorter side of the box
            lo, hi = (x * earth_radius * 2.0 * min(dlat, dlon) * fixtures.D2R for x in (0.05, 1.5))
        case["plength"] = pick(lo, hi)
        out[f"{'fou' if fourier else 'sph'}_fresh_{k:02d}"] = case
    return out


def main():
    lib, out = sys.argv[1:3]
    fixtures.SEQUENCES.clear()
    fixtures.SEQUENCES.update(cases(ftz.oracle.Oracle(lib).const["earth_radius"]))
    if len(sys.argv) > 3:                                     # LIB OUT NAME: one case
        ftz.flush_mode_on()
        assert ftz.flushes() == (True, True)
        ftz.oracle.case_mode(lib, out, sys.argv[3])
        return 0
    pathlib.Path(out).mkdir(parents=True)                     # must be new
    failed = 0
    for name in fixtures.SEQUENCES:
        p = subprocess.run([sys.executable, __file__, lib, out, name], capture_output=True, text=True)
        failed += p.returncode != 0
        print(next((line for line in p.stdout.splitlines() if line.startswith("CENSUS")), f"FAILED {name}: {p.stderr[-500:]}"))
    print(f"RESULT fresh_cases: {len(fixtures.SEQUENCES)} sequences, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
