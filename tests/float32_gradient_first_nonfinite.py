"""Report the first eager nonfinite operation and its model source per case."""

import traceback

import jax

from tests.unit.test_float32_gradient_regressions import (
    ATMOSPHERE_CASES,
    production_precision,
)


def main():
    with production_precision(), jax.disable_jit(), jax.debug_nans(True), jax.debug_infs(True):
        for case in ATMOSPHERE_CASES:
            try:
                case()
            except FloatingPointError as exc:
                frames = traceback.extract_tb(exc.__traceback__)
                source = next(
                    (f for f in reversed(frames) if "/legoesm/" in f.filename),
                    frames[-1],
                )
                print(case.__name__, str(exc), source.filename, source.lineno, source.line)
            except AssertionError as exc:
                print(case.__name__, "assertion without trapped operation", str(exc))
            else:
                print(case.__name__, "no nonfinite operation trapped")


if __name__ == "__main__":
    main()
