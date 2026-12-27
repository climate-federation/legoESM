"""Capture or check the 21 smooth-default outputs on the four banked whole calls.

    python smooth_ref.py FIXDIR --dump OUT.npz
    python smooth_ref.py FIXDIR --check REF.npz
"""

import argparse

import numpy as np

from smooth_gaps import OUT_KEYS, cases, default_widths, run


def compare(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        print(f"{name}: got {actual.shape} {actual.dtype}, "
              f"expected {expected.shape} {expected.dtype}")
        return False
    if not np.isfinite(expected).all():
        print(f"{name}: non-finite reference output")
        return False
    if np.array_equal(actual, expected):
        return True
    changed = actual != expected
    print(f"{name}: {np.count_nonzero(changed)}/{actual.size} differ, "
          f"max abs diff {np.max(np.abs(actual[changed] - expected[changed])):.17g}")
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_dir")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dump", metavar="OUT.npz")
    mode.add_argument("--check", metavar="REF.npz")
    args = parser.parse_args()

    outputs = {}
    finite = True
    widths = default_widths()
    for fixture, state, dt in cases(args.fixture_dir):
        result = run(state, dt, widths)
        for key in OUT_KEYS:
            name = f"{fixture}/{key}"
            output = result[key]
            if not np.isfinite(output).all():
                print(f"{name}: non-finite smooth output")
                finite = False
            outputs[name] = output
        print(f"Evaluated {fixture}", flush=True)
    if not finite:
        return 4
    if args.dump:
        np.savez(args.dump, **outputs)
        return 0

    passed = True
    with np.load(args.check, allow_pickle=False) as reference:
        for name in sorted(set(reference.files) - outputs.keys()):
            print(f"{name}: unexpected reference output")
            passed = False
        for name, output in outputs.items():
            if name not in reference:
                print(f"{name}: missing reference output")
                passed = False
            elif not compare(name, output, reference[name]):
                passed = False
    if not passed:
        return 4
    print("RESULT smooth-default vs reference: BITWISE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
