#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1

set -euo pipefail

# Submit from the pinned worktree.
if (( $# < 6 )); then
    echo "Usage: sbatch scripts/cluster/les_regen/regen.sbatch CASE K HOURS FRAMES OUT PIN [EXTRA DRIVER ARGS...]" >&2
    exit 1
fi
case_key=$1 k=$2 hours=$3 frames=$4 out=$5 pin=$6
extra=("${@:7}")
worktree=$(git rev-parse --show-toplevel)
cd "$worktree"
check_worktree() {
    local head dirty
    head=$(git rev-parse HEAD) || return 1
    dirty=$(git --no-optional-locks status --porcelain --untracked-files=all) || return 1
    if [[ "$head" != "$pin" || -n "$dirty" ]]; then
        echo "Expected clean worktree at HEAD $pin, found HEAD $head" >&2
        return 1
    fi
}
check_worktree

case "$case_key" in
    bomex)
        driver=run_bomex_les label=bomex_cu
        args=(--case-dir data/les_cases/BOMEX --nx 64 --ny 64 --nz 75
              --Lx 6400 --Ly 6400 --Lz 3000 --dt 1.0 --z0 1e-4
              --dynamic --sgs-buoyancy --nu-floor 0.0 --scalar-advection van_leer
              --positive-mode conserving --microphysics kessler --micro-every 1
              --micro-substeps 1 --micro-order pre --micro-relax-factor 1.0
              --time-scheme rk3 --n-tracers 9 --sgs-model vreman --cs 0.18
              --w-hyperdiff 0.0 --theta-hyperdiff 0.0 --div-damping 0.0 --print-every 500)
        ;;
    astex)
        driver=run_dycoms_les label=astex_sc
        args=(--case astex --case-dir data/les_cases/ASTEX209 --nx 144 --ny 144 --nz 100
              --Lx 7200 --Ly 7200 --Lz 2500 --dt 3 --microphysics kessler
              --scalar-advection van_leer --dynamic --sgs-buoyancy --nu-floor 0
              --z0 1e-4 --micro-every 1 --rad-every 1 --print-every 100)
        ;;
    *) echo "CASE must be bomex or astex" >&2; exit 1 ;;
esac
args+=("${extra[@]}")

export PYTHONPATH="$worktree/src$(printf ':%s' "$worktree"/packages/*)${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
python_status=0
"$PY" - "$driver" "$k" "${args[@]}" --case-label "$label" --hours "$hours" \
    --record-frames "$frames" --emit-suite-artifact "$out/$label.npz" --output "$out" \
    --kessler-saturation-sharpness "$k" <<'PYTHON' || python_status=$?
import sys
from importlib import import_module
from pathlib import Path

from legoesm.atmosphere.physics.microphysics import integration

driver, k = sys.argv[1:3]
expected = float(k)
sys.argv = [f"{driver}.py", *sys.argv[3:]]
root = Path.cwd()
sys.path.insert(0, str(root / "scripts" / "run"))
module = import_module(driver)


def check_module_origins():
    for name, imported in tuple(sys.modules.items()):
        if name == driver or name == "legoesm" or name.startswith("legoesm."):
            path = getattr(imported, "__file__", None)
            if path and not Path(path).resolve().is_relative_to(root):
                raise SystemExit(f"{name} imported from outside {root}: {path}")


check_module_origins()

original = getattr(integration, "kessler_microphysics", None)
if not callable(original):
    raise SystemExit("Missing patch target integration.kessler_microphysics")
calls = 0


def checked_kessler(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config):
    global calls
    if config.saturation_sharpness != expected:
        raise AssertionError(f"Kessler sharpness {config.saturation_sharpness} != {expected}")
    calls += 1
    return original(T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config)


# The LES adapter captures this function when main builds the micro step.
integration.kessler_microphysics = checked_kessler
try:
    status = module.main()
    check_module_origins()
finally:
    if calls == 0:
        raise RuntimeError("The patched Kessler kernel was never called")
    print(f"Checked Kessler sharpness {expected} on {calls} kernel calls")
sys.exit(status)
PYTHON

worktree_status=0
check_worktree || worktree_status=$?
if (( python_status != 0 || worktree_status != 0 )); then
    if [[ -e "$out/$label.npz" || -L "$out/$label.npz" ]]; then
        mv -T -- "$out/$label.npz" "$out/$label.npz.FAILED"
    fi
    (( python_status != 0 )) && exit "$python_status"
    exit "$worktree_status"
fi
