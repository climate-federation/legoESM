"""Figures and strict paired-result validation for the owner-authorized trial."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics


def validate_vg_protocol(a, b):
    if (a['resolved_dycore'] != 'spectral_pe' or b['resolved_dycore'] != 'speedy'
            or a['argv']['mode'] != 'vg' or b['argv']['mode'] != 'vg'
            or a['argv']['fp64'] != b['argv']['fp64']):
        raise ValueError('protocol requires distinct spectral_pe/speedy VG arms under the same policy')
    keys = ('model_sha', 'deck_sha256', 'probe_sha256', 'parameters_and_sample_sha256',
            'grid', 'dt', 'segment_steps', 'adjoint_per_segment', 'scored_leads',
            'forecast_steps', 'precision_policy', 'hardware', 'devices',
            'trainable_leaf_shapes', 'resolved_classical', 'scene', 'sigma_arrays')
    for key in keys:
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f'paired protocol mismatch: {key}')
    for key in ('XLA_CLIENT_MEM_FRACTION', 'XLA_PYTHON_CLIENT_PREALLOCATE'):
        if a['flags'].get(key) != b['flags'].get(key):
            raise ValueError(f'paired allocator mismatch: {key}')
    flags = lambda r: re.sub(r'--xla_dump_to=\S+', '', r['effective_xla_flags']).split()
    if flags(a) != flags(b):
        raise ValueError('paired XLA flags mismatch')
    return True


def validate_vg_pair(a, b):
    validate_vg_protocol(a, b)
    rows = {}
    for name, row in [('spectral_pe', a), ('speedy', b)]:
        if (row['status'] != 'complete' or row['argv']['mode'] != 'vg'
                or row['resolved_dycore'] != name or row['argv']['fp64'] != a['argv']['fp64']):
            raise ValueError('pair requires distinct completed same-policy VG arms')
        if len(row['warm_s']) < 5 or not all(math.isfinite(x) and x > 0 for x in row['warm_s']):
            raise ValueError('pair requires at least five finite warm calls')
        grad = row['gradient_leaves']
        if len(grad) != row['trainable_arrays'] or not all(r['finite'] for r in grad):
            raise ValueError('missing or nonfinite gradients')
        if not math.isfinite(row['loss']):
            raise ValueError('nonfinite loss')
        rows[name] = dict(min_s=min(row['warm_s']), median_s=statistics.median(row['warm_s']),
                          max_s=max(row['warm_s']), compile_s=row['compile_s'],
                          n=len(row['warm_s']), loss=row['loss'],
                          memory_bytes=row['executable_memory_bytes'])
    return dict(arms=rows, whole_step_speedup=rows['spectral_pe']['median_s']/rows['speedy']['median_s'],
                scope='T63/L32 same production precision policy; native SPEEDY fp64; exact sigma arrays and shared CAM6 configuration')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hlo', type=Path, required=True)
    p.add_argument('--budgets', type=Path)
    p.add_argument('--cam6-budgets', type=Path)
    p.add_argument('--species-budgets', type=Path)
    p.add_argument('--production-sigma-budgets', type=Path)
    p.add_argument('--resources', type=Path)
    p.add_argument('--vg-failure-log', type=Path)
    p.add_argument('--pair-dir', type=Path)
    p.add_argument('--scatter-hint-dir', type=Path)
    p.add_argument('--scatter-split-dir', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sha', required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']  # Okabe-Ito
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = f'instrument {a.sha[:10]} | {datetime.now(timezone.utc).date()}'
    inputs = {}

    def read(path):
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())

    def save(fig, name, n):
        fig.suptitle(f'{stamp} | {n}', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(a.out/name, dpi=160, bbox_inches='tight')
        plt.close(fig)

    hlo = read(a.hlo)
    arms = [hlo['arms'][k] for k in ('fwd', 'vg')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, label in [(axes[0], 'synthesis_loop_count', 'Optimized synthesis while nodes (count)'),
                           (axes[1], 'synthesis_kernels_with_loop_descendants', 'Attributed synthesis kernels / loss\n(static branch schedule)')]:
        values = [r[key] if isinstance(r[key], int) else sum(x['kernels'] for x in r[key]) for r in arms]
        ax.bar(['FWD', 'VG'], values, color=colors[:2])
        ax.set_ylabel(label)
        ax.set_ylim(0, max(values)*1.2)
        for i, val in enumerate(values):
            ax.text(i, val, f'{val:,}', ha='center', va='bottom')
    runtime = arms[0].get('runtime_sha', 'UNSTAMPED')[:10]
    axes[0].set_title(f'Production T63 ({runtime}): VG retains three initial loops', fontsize=9)
    axes[1].set_title('Total-maximizing branches; no runtime/time bound', fontsize=9)
    save(fig, 'production_synthesis_loops.png', 'n=1 compiled module/arm; 2080 iterations/loop')
    for option, name in [(a.budgets, 'manufactured'), (a.cam6_budgets, 'cam6'),
                         (a.production_sigma_budgets, 'production_geometry')]:
        if option is None or not option.is_file():
            continue
        data = read(option)
        vals = {k: abs(v) for k, v in data.items() if k.endswith('_residual_relative')}
        if vals:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.barh([k.replace('_', ' ') for k in vals], list(vals.values()), color=colors[:len(vals)])
            ax.set_xscale('symlog', linthresh=1e-16)
            ax.set_xlabel('Absolute relative residual (dimensionless; symlog)')
            ax.axvline(1e-13, color=colors[1], linestyle='--', label='mass bar only; no energy waiver')
            ax.legend(fontsize=8)
            ax.set_title(data['scope'] + ('\nStored production sigma: fp32; arithmetic: fp64'
                                          if name == 'production_geometry' else ''), fontsize=10)
            save(fig, f'{name}_coupled_residuals.png', 'n=1 coupled trajectory')
        if name == 'cam6':
            fig, ax = plt.subplots(figsize=(9, 3))
            ax.axis('off')
            deficit = data['tracer_sink_deficit_Pa']
            ax.text(.05, .65, f'Native sink feasibility: {"FAIL" if deficit > 0 else "PASS"}\n'
                    f'SPEEDY API sink-deficit metric: {deficit:.6g} Pa (API-reported units)',
                    transform=ax.transAxes, fontsize=12, color=colors[1] if deficit > 0 else colors[2])
            ax.text(.05, .15, 'Strict native bar: zero. No floor, tolerance, xfail or alternative IC.',
                    transform=ax.transAxes, fontsize=10)
            save(fig, 'cam6_native_feasibility.png', 'n=1 synthetic moist startup; species attribution unresolved')
            if all(k in data for k in ('ad', 'finite_difference', 'ad_fd_relative_error')):
                fig, axes = plt.subplots(1, 2, figsize=(10, 4))
                vals = [data['ad'], data['finite_difference']]
                axes[0].bar(['AD', 'central FD'], vals, color=colors[:2])
                axes[0].set_ylabel('Derivative of Σ|div_hat|²\nper temperature-mode increment\n(s⁻² K⁻¹)')
                axes[0].set_title('CAM6 T3/L32 synthetic startup, fp64', fontsize=9)
                axes[1].set_title('One direction; production T63 VG failed', fontsize=9)
                axes[1].bar(['relative error'], [data['ad_fd_relative_error']], color=colors[2])
                axes[1].axhline(1e-5, linestyle='--', color=colors[1], label='existing SPEEDY AD bar')
                axes[1].set_yscale('symlog', linthresh=1e-16)
                axes[1].set_ylabel('Absolute relative AD–FD error (dimensionless)')
                axes[1].legend(fontsize=8)
                save(fig, 'cam6_coupled_ad_fd.png', 'n=1 direction; FD h=0.001 K, dt=1800 s')
            elif data.get('ad_fd_status'):
                fig, ax = plt.subplots(figsize=(9, 3))
                ax.axis('off')
                ax.text(.05, .6, data['ad_fd_status'], transform=ax.transAxes)
                ax.text(.05, .2, 'Derivative units: s⁻² K⁻¹. No zero substituted for a missing result.',
                        transform=ax.transAxes)
                save(fig, 'cam6_coupled_ad_fd.png', 'n=0 accepted derivative pairs')
    for path, suffix in [(a.species_budgets, 'fp64_sigma'),
                         (a.production_sigma_budgets, 'production_sigma32')]:
        if path is None or not path.is_file():
            continue
        data = read(path)
        fig, ax = plt.subplots(figsize=(10, 5))
        budgets = data['tracer_budgets']
        labels = [f"{key} [{data['tracer_units'][key]}]" for key in budgets]
        vals = [abs(row['relative_residual']) for row in budgets.values()]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError('nonfinite per-species budget cannot be drawn as zero')
        ax.barh(labels, vals, color=colors[0])
        ax.set_xscale('symlog', linthresh=1e-16)
        ax.axvline(1e-13, color=colors[1], linestyle='--', label='unchanged roundoff bar')
        ax.set_xlabel('Absolute relative residual (dimensionless); each species uses its own inventory/source scale')
        ax.set_title(f'Actual CAM6: mass and number inventories; {suffix}; includes reservoir')
        ax.legend(fontsize=8)
        save(fig, f'cam6_all_tracer_budgets_{suffix}.png', f'n={len(budgets)} registry species; one startup')
    if a.resources and a.resources.is_file():
        data = read(a.resources)
        rows = [r for r in data['rows'] if r['allocated_gpu_hours'] > 0]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh([r['job']+' '+r['state'] for r in rows],
                [r['allocated_gpu_hours'] for r in rows], color=colors[0])
        ax.set_xlabel('Allocated GPU-hours (GPU count × elapsed hours; not measured utilization)')
        ax.set_title(f"Owned trial GPU allocations: {data['allocated_gpu_hours']:.5g} GPU-hours")
        save(fig, 'allocated_gpu_hours.png', f'n={len(rows)} nonzero GPU allocations; failed/cancelled included')
    if a.scatter_hint_dir and a.scatter_split_dir:
        series = []
        for directory in (a.scatter_hint_dir, a.scatter_split_dir):
            series.append([read(f) for f in sorted(directory.glob('T63_*.json'))])
        if all(len(x) == 2 for x in series):
            assert all(r['value_parity'] == r['gradient_parity'] and
                       r['value_parity'] in ('array_equal', 'bitwise')
                       for rows in series for r in rows)
            fig, ax = plt.subplots(figsize=(9, 4))
            values = [statistics.mean(r['while_nodes']['old'] for r in series[0]),
                      statistics.mean(r['while_nodes']['new'] for r in series[0]),
                      statistics.mean(r['while_nodes']['new'] for r in series[1])]
            ax.bar(['original complex packing', 'uniqueness hint only\nREFUTED as loop cure',
                    'separate real/imag packing'], values, color=colors[:3])
            ax.set_ylim(0, max(values)*1.3)
            ax.set_ylabel('Optimized while nodes / synthesis call (count)')
            ax.set_title('T63/L32 GPU: exact value and gradient parity in both parities')
            save(fig, 'isolated_transform_lowering.png', 'n=2 parity variants/implementation; not whole-step timing')
    pair = None
    compiled_protocol_validated = False
    failure = None
    if a.vg_failure_log and a.vg_failure_log.is_file():
        inputs[str(a.vg_failure_log)] = hashlib.sha256(a.vg_failure_log.read_bytes()).hexdigest()
        log = a.vg_failure_log.read_text()
        events = [json.loads(line[len('PROFILE_RUNTIME '):]) for line in log.splitlines()
                  if line.startswith('PROFILE_RUNTIME ')]
        if events and events[-1]['argv']['dycore'] == 'speedy' and \
                'RuntimeError: nonfinite gradient; timing not accepted' in log:
            failure = 'FAILED: SPEEDY nonfinite gradient'
    if a.pair_dir:
        files = [a.pair_dir/f'{arm}_rank0.json' for arm in ('spectral_pe', 'speedy')]
        fig, ax = plt.subplots(figsize=(9, 4))
        if all(f.is_file() for f in files):
            records = [read(f) for f in files]
            pair = validate_vg_pair(*records)
            control = a.pair_dir/'controls_exitcode.txt'
            pair['physics_controls_passed'] = control.is_file() and control.read_text().strip() == '0'
            rows = pair['arms']
            for i, (name, row) in enumerate(rows.items()):
                ax.errorbar(row['median_s'], i, xerr=[[row['median_s']-row['min_s']],
                    [row['max_s']-row['median_s']]], fmt='o', color=colors[i], capsize=5)
            ax.set_yticks([0, 1], ['spectral PE', 'SPEEDY'])
            ax.set_xlabel('Whole VG warm wall time (s); median and min/max')
            hold = '' if pair['physics_controls_passed'] else '; physics acceptance HOLD'
            ax.set_title(f'Whole-step speed-up: {pair["whole_step_speedup"]:.4g}×{hold}')
        else:
            pe_file = a.pair_dir/'spectral_pe_rank0.json'
            ax.axis('off')
            ax.text(.05, .72, failure or 'Missing completed matched VG pair', transform=ax.transAxes,
                    color=colors[1], fontsize=13)
            ax.text(.05, .5, 'Whole-step speed-up NOT ESTABLISHED', transform=ax.transAxes, fontsize=12)
            if pe_file.is_file():
                pe = read(pe_file)
                ax.text(.05, .25, f"PE warm min / median / max: {min(pe['warm_s']):.3f} / "
                        f"{statistics.median(pe['warm_s']):.3f} / {max(pe['warm_s']):.3f} s (n={len(pe['warm_s'])})",
                        transform=ax.transAxes)
            ax.text(.05, .07, 'Rejected candidate warm distribution was not retained; no zero or ratio imputed.',
                    transform=ax.transAxes, fontsize=9)
        save(fig, 'whole_step_vg_pair.png', 'n≥5 warm calls/arm if validated; otherwise n=0 accepted pairs')
        compiled_files = [a.pair_dir/f'{arm}_compiled_rank0.json' for arm in ('spectral_pe', 'speedy')]
        if all(f.is_file() for f in compiled_files):
            validate_vg_protocol(*[read(f) for f in compiled_files])
            compiled_protocol_validated = True
        setup_files = [a.pair_dir/f'{arm}_setup_rank0.json' for arm in ('spectral_pe', 'speedy')]
        if all(f.is_file() for f in setup_files):
            pe, sp = [read(f)['resolved_dycore_config'] for f in setup_files]
            fig, ax = plt.subplots(figsize=(11, 4))
            ax.axis('off')
            rows = [
                ['time scheme', f"{pe['time_integrator']}; SI substeps={pe['si_substeps']}",
                 f"leapfrog; RAW rob={sp['rob']}, wil={sp['wil']}"],
                ['high-order diffusion', f"del{2*pe['hyperdiff_order']}; {pe['hyperdiff_coeff']:.3g} m⁴/s",
                 f"del{2*sp['npowhd']}; cutoff times {sp['thd']}/{sp['thdd']} h"],
                ['top damping', f"sponge tau={pe['sponge_tau']} s",
                 f"del2={sp['thds']} h; drag={sp['tdrs']} h"],
                ['spectral post-filter', f"strength={pe['spectral_filter_strength']}; order={pe['spectral_filter_order']}", 'native diffusion + RAW'],
                ['active tendency band', f"dealiasing fraction={pe['dealiasing_fraction']}", 'full triangular T63'],
                ['tracer transport', pe['tracer_vertical_scheme'], f"native FV; {sp['tracer_substeps']} substeps"],
                ['CAM6 call levels', 'RK stage states; same step-initial memory', 'once at lag n−1 (initial at startup)'],
            ]
            table = ax.table(cellText=rows, colLabels=['resolved choice / units', 'spectral PE', 'SPEEDY'],
                             colWidths=[.19, .40, .41], loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.7)
            ax.set_title('Same stored T63/L32 grid and dt=1800 s; numerical schemes differ', color=colors[0])
            save(fig, 'resolved_dycore_differences.png', 'n=1 resolved configuration/arm; constants and CAM6 shared')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for i, arm in enumerate(('spectral_pe', 'speedy')):
            path = a.pair_dir/f'{arm}_compiled_rank0.json'
            record = read(path) if path.is_file() else {}
            temp = (record.get('executable_memory_bytes') or {}).get('temp_size_in_bytes')
            for ax, val in zip(axes, (record.get('compile_s'), None if temp is None else temp/2**30)):
                if val is None:
                    ax.text(i, .05, 'UNMEASURED', ha='center', rotation=90,
                            transform=ax.get_xaxis_transform())
                else:
                    ax.bar(i, val, color=colors[i])
                    ax.text(i, val, f'{val:.4g}', ha='center', va='bottom')
        for ax in axes:
            ax.set_xticks([0, 1], ['spectral PE', 'SPEEDY'])
            ax.margins(y=.2)
        axes[0].set_ylabel('Backend cold compile wall time [s]\n(lowering excluded)')
        axes[1].set_ylabel('XLA-reported temporary storage (GiB)')
        axes[1].set_title('Backend memory analysis; not observed peak GPU use', fontsize=9)
        save(fig, 'compile_and_temporary_memory.png', 'n≤1 cold executable/arm; 2 A100-80 GPUs, same 90% pool')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, arm in zip(axes, ('spectral PE', 'SPEEDY')):
        ax.axis('off')
        rows = ['T850 [K]', 'Z500 [m]', 'U850 [m/s]', 'q700 [kg/kg]', 'ps [Pa]', 'blow-up status']
        table = ax.table(cellText=[['UNMEASURED']*3 for _ in rows], rowLabels=rows,
                         colLabels=['6 h', '24 h', '120 h'], loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(.85, 1.4)
        ax.set_title(arm + ': forecast set pending', color=colors[1])
    save(fig, 'untrained_forecast_status.png', 'n=0/8 until completed forecast records are supplied; adoption HOLD')
    (a.out/'evidence.json').write_text(json.dumps(dict(plot_probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), input_sha256=inputs, pair=pair, vg_failure=failure, compiled_protocol_validated=compiled_protocol_validated), indent=2))
    print('WB_SPEEDY_FIGURES_COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    main()
