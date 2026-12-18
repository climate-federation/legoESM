"""bench_icon_spmd_scaling: runs on two virtual CPU devices and writes one
finite JSON record with the halo and schedule fields."""

import json
import os
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[2] / "scripts" / "bench" / "bench_icon_spmd_scaling.py"


def test_bench_writes_a_finite_record(tmp_path):
    out = tmp_path / "rows.jsonl"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "PMI", "PMIX", "OMPI_"))}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=2")
    p = subprocess.run([sys.executable, str(BENCH), "--level", "2", "--nlev", "10",
                        "--n-devices", "2", "--depth", "3", "--steps", "2", "--warmup", "1",
                        "--out", str(out)], env=env, capture_output=True, text=True,
                       timeout=1800)
    assert p.returncode == 0, p.stderr[-3000:]
    rec = json.loads(out.read_text().splitlines()[-1])
    assert rec["finite"] and rec["n_devices"] == 2 and rec["n_rounds"] == 1
    assert rec["ms_per_step"] > 0 and rec["halo_overhead"] > 0
