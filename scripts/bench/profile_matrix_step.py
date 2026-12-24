"""Issue 2762: bounded CPU profiles of existing spectral and SFNO PE steps.

No numerical implementation: calls existing drivers and records clean timings,
separate XLA traces, native path output/JVP differences and optimized dot HLO.
See docs/performance/issue2762/preregistration.md before running.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_jax_trace_gaps import load_trace, union_us  # noqa: E402


def dot_inventory(hlo):
    """Keep exact optimized instruction names and full shape/source receipts."""
    return {m.group(1): line.strip() for line in hlo.splitlines()
            if (m := re.match(r"\s*(?:ROOT )?%([\w.-]+) = .*?\bdot\(", line))}


def dot_family(line):
    """Classify by recorded source, refusing to label unknowns as Legendre."""
    if 'grids/gaussian.py' in line:
        # Source line on the pinned base; retain the full HLO for audit.
        if 'source_line=1710' in line or 'vordiv_from_uv_exact_3d' in line:
            return 'wind inverse'
        return 'Legendre'
    if 'spectral_conv.py' in line:
        return 'SFNO spectral mixing'
    if 'sfno' in line or 'linear' in line:
        return 'SFNO pointwise'
    return 'other dot'


def attribute_trace(events, inventory, expected_steps):
    """Union operation intervals inside separately blocked whole-step windows.

    This is CPU HLO attribution, not GPU kernel-name guessing. A trace with no
    steps, missing dot HLO events, or an unknown dot name has no numeric verdict.
    """
    steps = [e for e in events if e.get('ph') == 'X'
             and e.get('name') == 'i2762_step' and e.get('dur', 0) > 0]
    if len(steps) != expected_steps:
        raise ValueError(f'expected {expected_steps} step windows, got {len(steps)}')
    dots = []
    family = collections.defaultdict(list)
    observed = set()
    window_observed = [set() for _ in steps]
    for e in events:
        if e.get('ph') != 'X' or e.get('dur', 0) <= 0:
            continue
        op = str(e.get('args', {}).get('hlo_op', '')).lstrip('%')
        # CPU HLO events carry hlo_op; wrappers / end markers are excluded.
        if not op:
            continue
        if op not in inventory:
            if re.match(r'(?:dot|dot_general)[.-]', op):
                raise ValueError(f'unmapped dot event: {op}')
            continue
        windows = [i for i, s in enumerate(steps)
                   if s['ts'] <= e['ts'] and e['ts'] + e['dur'] <= s['ts'] + s['dur']]
        if not windows:
            continue
        dots.append(e)
        observed.add(op)
        for i in windows:
            window_observed[i].add(op)
        family[dot_family(inventory[op])].append(e)
    for seen in window_observed:
        missing = set(inventory) - seen
        if missing:
            raise ValueError(f'dot HLO missing from trace window: {sorted(missing)}')
    span = union_us(steps)
    dot = union_us(dots)
    share = dot / span
    if not 0 <= share < 1:
        raise ValueError('dot union must be inside whole-step span')
    return dict(trace_step_ms=span / expected_steps / 1000,
                dot_ms=dot / expected_steps / 1000, dot_share=share,
                infinite_dot_speedup_ceiling=1 / (1 - share),
                family_ms={k: union_us(v) / expected_steps / 1000
                           for k, v in family.items()},
                observed_dot_names=sorted(observed))


def errors(a, b):
    """Absolute max and relative L2 per leaf; report zero-reference separately."""
    import jax
    rows = []
    for (path, x), y in zip(jax.tree.leaves_with_path(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        norm = float(np.linalg.norm(x.ravel()))
        delta = y - x
        rows.append(dict(path=jax.tree_util.keystr(path), shape=list(x.shape), dtype=str(x.dtype),
                         finite=bool(np.all(np.isfinite(x)) and np.all(np.isfinite(y))),
                         max_abs=float(np.max(np.abs(delta))),
                         reference_l2=norm,
                         relative_l2=float(np.linalg.norm(delta.ravel()) / norm)
                         if norm else None))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--truncation', type=int, default=42)
    p.add_argument('--levels', type=int, default=20)
    p.add_argument('--embed', type=int, default=64)
    p.add_argument('--blocks', type=int, default=4)
    p.add_argument('--repeats', type=int, default=15)
    p.add_argument('--trace-repeats', type=int, default=5)
    args = p.parse_args(argv)
    if min(args.truncation, args.levels, args.embed, args.blocks,
           args.repeats, args.trace_repeats) < 1:
        p.error('sizes and repeats must be positive')
    import jax
    import jax.numpy as jnp
    import jaxlib
    import equinox as eqx
    from legoesm import constants
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids import gaussian
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig, SpectralPrimitiveEquationModel)
    from legoesm.atmosphere.dynamics.neural.sfno_pe import (
        SFNOPrimitiveEquationConfig, SFNOPrimitiveEquationModel)
    from legoesm.ml.sfno import SFNO, SFNOConfig
    from legoesm.io.git_provenance import git_provenance
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral

    jax.config.update('jax_enable_x64', True)
    set_policy(PrecisionPolicy.fp64())
    if jax.default_backend() != 'cpu':
        raise RuntimeError('this preregistered instrument is CPU-only')
    args.out.mkdir(parents=True, exist_ok=True)
    original_env = {k: os.environ.get(k) for k in
                    ('LEGOESM_SH_GEMM', 'LEGOESM_SH_GEMM_BF16', 'LEGOESM_SH_CHUNK_SIZE')}
    os.environ['LEGOESM_SH_GEMM_BF16'] = '0'
    os.environ['LEGOESM_SH_CHUNK_SIZE'] = '0'
    grid = gaussian.create_gaussian_grid(args.truncation, radius=constants.R_earth,
                                        omega=constants.Omega, dealiasing='cubic')
    sigma = create_sigma_coordinate(args.levels)
    # Use one IC generated on the native CPU default path for all profiles.
    os.environ['LEGOESM_SH_GEMM'] = '0'
    state = baroclinic_wave_init_spectral(grid, sigma, perturbed=True, moist=False)
    tangent = jax.tree.map(jnp.ones_like, state)
    pe_config = SpectralPEConfig(time_integrator='ssp_rk3', semi_implicit=False)
    n_channels = 4 * args.levels + 2
    net_config = SFNOConfig(in_channels=n_channels, out_channels=n_channels,
                            embed_dim=args.embed, n_blocks=args.blocks,
                            mlp_expansion=4)
    sfno_config = SFNOPrimitiveEquationConfig(sfno_config=net_config,
                                             mode='state_update', correct_mass=True,
                                             correct_moisture_budget=False,
                                             clip_q=False, dt_sfno=21600.0)
    net = SFNO(net_config, grid, key=jax.random.PRNGKey(0))
    payload = dict(provenance=git_provenance(gaussian.__file__)._asdict(),
                   started_utc=datetime.now(timezone.utc).isoformat(),
                   instrument_provenance=git_provenance(__file__)._asdict(),
                   jax=jax.__version__, jaxlib=jaxlib.__version__,
                   python=sys.version, numpy=np.__version__, equinox=eqx.__version__,
                   device=str(jax.devices()[0]), backend=jax.default_backend(),
                   hostname=os.uname().nodename, affinity=sorted(os.sched_getaffinity(0)),
                   slurm_job=os.environ.get('SLURM_JOB_ID'),
                   cpu_model=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0],
                   grid=dict(T=args.truncation, nlat=grid.n_lat, nlon=grid.n_lon,
                             n_sh=grid.n_sh, levels=args.levels,
                             radius_m=float(grid.radius), omega_s=float(constants.Omega),
                             sigma_full=np.asarray(sigma.sigma_full).tolist(),
                             sigma_half=np.asarray(sigma.sigma_half).tolist()),
                   pe_config=pe_config._asdict(), sfno_config=sfno_config._asdict(),
                   net_config=net_config._asdict(),
                   transform_env={k: os.environ[k] for k in original_env},
                   net_weight_dtypes=sorted({str(x.dtype) for x in jax.tree.leaves(net)}),
                   input_shapes=[dict(shape=list(x.shape), dtype=str(x.dtype))
                                 for x in jax.tree.leaves(state)], rows=[])
    outputs = {}
    try:
        for kind in ('spectral_pe', 'sfno_pe'):
            for mode in ('0', '1'):
                os.environ['LEGOESM_SH_GEMM'] = mode
                # Fresh model/closure per mode: the switch is read at trace time.
                if kind == 'spectral_pe':
                    model = SpectralPrimitiveEquationModel(grid, sigma, pe_config)
                    jax.block_until_ready(model.step(state, 60.0))
                    def step(s, n):
                        return model.step(s, 60.0)
                    weights = None
                else:
                    def step(s, n):
                        wrapper = SFNOPrimitiveEquationModel(
                            grid, sigma, sfno_config, sfno_model=n)
                        return wrapper.step(s, 21600.0)
                    weights = net
                shapes = jax.eval_shape(step, state, weights)
                jitted = jax.jit(step)
                start = time.perf_counter()
                compiled = jitted.lower(state, weights).compile()
                compile_s = time.perf_counter() - start
                label = f'{kind}_gemm{mode}'
                hlo = compiled.as_text()
                (args.out / f'{label}.hlo.txt').write_text(hlo)
                for _ in range(3):
                    jax.block_until_ready(compiled(state, weights))
                samples = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    out = jax.block_until_ready(compiled(state, weights))
                    samples.append(1000 * (time.perf_counter() - start))
                trace_dir = args.out / label
                with jax.profiler.trace(trace_dir, create_perfetto_trace=True):
                    for _ in range(args.trace_repeats):
                        with jax.profiler.TraceAnnotation('i2762_step'):
                            jax.block_until_ready(compiled(state, weights))
                inventory = dot_inventory(hlo)
                try:
                    attribution = attribute_trace(load_trace(trace_dir), inventory,
                                                  args.trace_repeats)
                except ValueError as exc:
                    attribution = dict(unmeasured=str(exc))
                # Accuracy/AD is outside timing and uses the same traced function.
                jvp_fn = jax.jit(lambda s, t, n: jax.jvp(lambda v: step(v, n), (s,), (t,)))
                _joint_primal, deriv = jax.block_until_ready(jvp_fn(state, tangent, weights))
                # Score the actual timed forward result, not a primal produced
                # by a separately compiled joint primal/JVP executable.
                outputs[(kind, mode)] = (out, deriv)
                rt = jax.jit(lambda c: sh_analysis_3d(grid, sh_synthesis_3d(grid, c)))
                coeff = state.T_hat.data
                rt_error = errors(coeff, jax.block_until_ready(rt(coeff)))
                row = dict(kind=kind, gemm=mode, compile_s=compile_s,
                           clean_ms=samples, median_ms=float(np.median(samples)),
                           min_ms=min(samples), max_ms=max(samples),
                           q25_ms=float(np.quantile(samples, .25)),
                           q75_ms=float(np.quantile(samples, .75)),
                           attribution=attribution, dots=inventory,
                           output_shapes=[dict(shape=list(x.shape), dtype=str(x.dtype))
                                          for x in jax.tree.leaves(shapes)],
                           round_trip_error=rt_error)
                payload['rows'].append(row)
                (args.out / 'profile.json').write_text(json.dumps(payload, indent=2, default=str))
                print(label, row['median_ms'], attribution, flush=True)
            outputs_old, outputs_new = outputs[(kind, '0')], outputs[(kind, '1')]
            payload.setdefault('accuracy', {})[kind] = dict(
                output=errors(outputs_old[0], outputs_new[0]),
                jvp=errors(outputs_old[1], outputs_new[1]))
        payload['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (args.out / 'profile.json').write_text(json.dumps(payload, indent=2, default=str))
    finally:
        for key, value in original_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
