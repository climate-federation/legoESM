import functools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

# No fused multiply-add or algebraic rewrites: XLA's default code differs between CPU models, and
# a fixture column that sits on an ICON threshold then takes the other branch.
ICON_EXACT_XLA_FLAGS = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


class _IconGaps:
    def __init__(self, tmp):
        self._tmp = tmp
        self.measure = functools.lru_cache(maxsize=None)(self._measure)

    def _measure(self, script, *args):
        """The table ``script *args OUT`` writes under ICON_EXACT_XLA_FLAGS."""
        out = self._tmp / f"{self.measure.cache_info().misses}.json"
        env = dict(os.environ, XLA_FLAGS=ICON_EXACT_XLA_FLAGS, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
        r = subprocess.run([sys.executable, str(script), *map(str, args), str(out)],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
        return json.loads(out.read_text())

    @staticmethod
    def check(gap, recorded, floor=0.0):
        """``{column: non-zero gap}`` against the bank; the same columns must exceed ``floor``."""
        assert {i for i, v in gap.items() if not v <= floor} == {i for i, v in recorded.items() if v > floor}
        cols = sorted(gap.keys() | recorded.keys())
        np.testing.assert_allclose([gap.get(i, 0.0) for i in cols], [recorded.get(i, 0.0) for i in cols],
                                   rtol=1e-6, atol=1e-12)


@pytest.fixture(scope="session")
def icon_gaps(tmp_path_factory):
    return _IconGaps(tmp_path_factory.mktemp("icon_gaps"))
