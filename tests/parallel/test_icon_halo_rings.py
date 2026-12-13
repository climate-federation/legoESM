"""The per-field halo ring table (icon_nh_spmd.HALO_RINGS) keeps the sharded
ICON step bitwise: as shipped, and with every ring the table skips poisoned
at every fill at once (NaN, then large random values), 10 steps of owned
outputs equal the whole-halo run.  One table entry a ring lower must change
the shipped (unpoisoned) step, so the gate cannot pass vacuously, and every
ppermute operand must carry exactly the table's rows, fewer than the whole
halo.
Driver: scripts/bench/probe_icon_halo_reach.py --joint.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parents[2] / "scripts" / "bench" / "probe_icon_halo_reach.py"


def _joint(level, n_dev, lower=""):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "PMI", "PMIX", "OMPI_", "XLA_FLAGS"))}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    cmd = [sys.executable, str(PROBE), "--level", str(level), "--n-devices", str(n_dev),
           "--steps", "10", "--joint"] + (["--lower", lower] if lower else [])
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
    line = [x for x in p.stdout.splitlines() if x.startswith("{")]
    assert p.returncode == 0 and line, p.stderr[-3000:]
    return json.loads(line[-1])


@pytest.mark.parametrize("level,n_dev", [(3, 2), (3, 4), (4, 4), (1, 80)])
def test_skipped_rings_never_reach_owned_rows(level, n_dev):
    r = _joint(level, n_dev)
    assert r["n_targets"] > 0, r
    assert r["joint_bitwise"] == {"production": True, "nan": True, "rand": True}, r
    # the probe checks every ppermute operand against the table's row counts
    assert 0 < r["payload"]["shipped"] < r["payload"]["full"], r


def test_one_ring_lower_breaks_it():
    # refresh-site w needs 2 rings (probe); 1 must show up in owned rows
    r = _joint(3, 2, lower="refresh:c:0")
    assert r["joint_bitwise"]["production"] is False, r
