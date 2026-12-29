#!/usr/bin/env bash
# CPU-only merge audit. Reuses merge/{leafset,defaults}.py's collectors, adds
# the actual v9 deck resolution and param specs. No forecast or profiling.
# Usage: sbatch merge_audit.sbatch ABSOLUTE_SNAPSHOT ABSOLUTE_OUTPUT_JSON
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/b/b381103/nrprof/merge3/audit_%j.out
set -euo pipefail
WT=${1:?snapshot}
OUT=${2:?output JSON}
cd "$WT"
export PYTHONPATH=$(ls -d $WT/packages/*/ | tr '\n' ':')$WT/src:$WT
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python - "$OUT" <<'PY'
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import equinox as eqx
import jax
import numpy as np
import yaml
from legoesm.training import param_collector as pc, scale_build as sb
from legoesm.atmosphere.physics import combined
from legoesm.atmosphere.physics.radiation import integration as radiation


def plain(value):
    if hasattr(value, '_asdict'):
        return {k: plain(v) for k, v in value._asdict().items()}
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, (jax.Array, np.ndarray)):
        return np.asarray(value).tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f'Unserialized config value: {type(value)}')


defaults, specs = {}, {}
for name in pc.SPEC_MODULES:
    module = importlib.import_module(name)  # fail loudly on missing modules
    specs[name] = plain(module.__param_spec__)
    for key, cls in vars(module).items():
        if isinstance(cls, type) and hasattr(cls, '_field_defaults') and cls.__module__ == name:
            defaults[f'{name}.{key}'] = {k: repr(v) for k, v in cls._field_defaults.items()}

deck_path = Path('config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml')
deck = yaml.safe_load(deck_path.read_text())
# Full deck geometry, levels, physics, dt and head retained. No data loaded.
cfg = SimpleNamespace(mode='physics', training_core='spectral', smoke=False,
                      multi_step_hours=(6, 12), n_days=None)
_, grid, sigma, params, make_seg, loss_config, dt = sb.build_mode_components(cfg, deck)
core = params.core if hasattr(params, 'core') else params
leaves = {}
for path, value in jax.tree_util.tree_leaves_with_path(eqx.filter(params, eqx.is_inexact_array)):
    array = np.asarray(value)
    leaves[jax.tree_util.keystr(path)] = dict(shape=list(array.shape), dtype=str(array.dtype),
                                            initial_sha256=hashlib.sha256(array.tobytes()).hexdigest())

captured = {}
class AuditComplete(Exception):
    pass

def capture_nonrad(config, *args, **kwargs):
    captured['nonradiative'] = plain(config)
    captured['nonradiative_factory_kwargs'] = plain(kwargs)
    return lambda *a, **k: None

def capture_radiation(config, *args, **kwargs):
    captured['radiation'] = plain(config)
    captured['radiation_factory_kwargs'] = plain(kwargs)
    raise AuditComplete

# Configuration assembly and trainable injection run unchanged. Replace only
# the two downstream kernel factories; no physics executes and no tables load.
combined.make_physics = capture_nonrad
radiation.make_radiation_physics = capture_radiation
try:
    make_seg(params)
except AuditComplete:
    pass
assert {'nonradiative', 'radiation'} <= captured.keys(), captured.keys()
assert captured['nonradiative']['microphysics']['scheme'] == deck['classical']['microphysics']
assert captured['radiation']['scheme'] == 'rrtmgp'
assert captured['nonradiative_factory_kwargs']['cld_macmic_num_steps'] == deck['classical']['cld_macmic_num_steps']
assert all(np.isfinite(np.asarray(v)).all() for v in core.schemes.raw_values.values())
record = dict(snapshot=str(Path.cwd()), job=os.environ['SLURM_JOB_ID'],
              backend=jax.default_backend(), x64=jax.config.x64_enabled,
              module_paths=dict(scale_build=sb.__file__, param_collector=pc.__file__),
              deck_sha256=hashlib.sha256(deck_path.read_bytes()).hexdigest(),
              resolved_deck=plain(deck), resolved_spectral=plain(sb._spectral_pe_config(deck)),
              resolved_loss=plain(loss_config), dt=dt,
              grid=[int(grid.n_lat), int(grid.n_lon), sigma.n_levels],
              leaves=leaves, scheme_leaves=sorted(core.schemes.raw_values),
              classical_leaves=sorted(k for k, v in core.classical.raw_values.items() if isinstance(v, jax.Array)),
              constraints=plain(core.schemes.constraints),
              initial_physical_values=plain(core.schemes.as_dict()),
              resolved_physics=captured, config_defaults=defaults, param_specs=specs)
Path(sys.argv[1]).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
print('CLASSICAL_MERGE_AUDIT_COMPLETE', sys.argv[1], len(leaves), len(core.schemes.raw_values), flush=True)
PY
