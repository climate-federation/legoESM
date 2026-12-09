"""Install the non-finite stage probe into a CODE COPY used for one diagnostic run.

The per-step finite guard of the MPAS host loop stops a run on the first non-finite prognostic and
dumps the pre-step state.  This probe adds, in a throw-away copy of the code, a replay of that
failing step with one record per physics call (inputs and tendencies), per step stage (after
dynamics, physics, mass fixer, positivity) and the exact arguments of the microphysics kernel; it
also counts negative tracer values per stage.  The hooks are gated at trace time by environment
variables set only for the replay, so the compiled production step of the diagnostic run is the
unmodified one.  They are kept out of the model source on purpose (vote 2026-12-01: no
instrumentation in the production step); ``stage_probe.patch`` is checked against the tree by
``tests/unit/test_nonfinite_capture_probe.py``.

    python scripts/validate/nonfinite_capture/apply_stage_probe.py <code dir>

Run with ``LEGOESM_NF_REPLAY=<output dir>`` and ``JAX_PLATFORMS=cuda,cpu`` (the records travel
through jax.debug.callback, which needs a CPU device).  ``LEGOESM_NF_TEST_STEP=<loop step>`` plants
a NaN after that step to exercise the machinery on a clean state.  Output per rank:
``nf_replay_rank<r>.txt`` / ``.npz`` and ``micro_kernel_static.pkl``.
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDER_DEST = "packages/core/legoesm/parallel/_nf_probe.py"


def apply(code_dir):
    code_dir = Path(code_dir).resolve()
    if code_dir == HERE.parents[2]:
        raise SystemExit("refusing to patch the checkout this tool lives in: pass a throw-away code copy")
    subprocess.run(["git", "apply", str(HERE / "stage_probe.patch")], cwd=code_dir, check=True)
    shutil.copyfile(HERE / "nf_probe_recorder.py", code_dir / RECORDER_DEST)


if __name__ == "__main__":
    apply(sys.argv[1])
