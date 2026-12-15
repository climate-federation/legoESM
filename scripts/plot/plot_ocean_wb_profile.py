"""Summarize warm JAX Chrome traces and plot the OceanBench compute profile."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def interval_union(intervals):
    """Length of a union: overlapping GPU streams must not count twice."""
    total, end = 0.0, float('-inf')
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize_trace(events, model_steps=48):
    """Use named GPU stream threads; report unknown when a trace lacks GPU events."""
    gpu_pids, stream_tids = set(), set()
    for event in events:
        name = event.get('args', {}).get('name', '').lower()
        if event.get('ph') == 'M' and event.get('name') == 'process_name' and 'gpu' in name:
            gpu_pids.add(event['pid'])
        if event.get('ph') == 'M' and event.get('name') == 'thread_name' and 'stream' in name:
            stream_tids.add((event['pid'], event['tid']))
    windows = [e for e in events if e.get('ph') == 'X' and e.get('name') in (
        'profile_warm_forward', 'profile_warm_value_and_grad')]
    result = {}
    for window in windows:
        start, stop = window['ts'], window['ts'] + window['dur']
        gpu = [e for e in events if e.get('ph') == 'X' and e.get('dur', 0) > 0
               and ((e.get('pid') in gpu_pids and (e.get('pid'), e.get('tid')) in stream_tids)
                    or e.get('cat', '').lower() == 'kernel')
               and e['ts'] < stop and e['ts'] + e['dur'] > start]
        if not gpu:
            result[window['name']] = {'gpu_events': 0, 'idle_fraction': None}
            continue
        spans, kernels, copies = [], defaultdict(lambda: [0, 0.0]), []
        transfer_s = defaultdict(float)
        for e in gpu:
            a, b = max(start, e['ts']), min(stop, e['ts'] + e['dur'])
            spans.append((a, b))
            kernels[e['name']][0] += 1
            kernels[e['name']][1] += (b-a) / 1e6
            if e['name'].lower().startswith(('memcpyh2d','memcpyd2h','memcpyd2d')):
                copies.append(e['name'])
                transfer_s[e['name']] += (b-a)/1e6
        result[window['name']] = {'gpu_events': len(gpu),
            'gpu_events_per_model_step': len(gpu) / model_steps,
            'idle_fraction': 1 - interval_union(spans) / window['dur'],
            'window_s': window['dur']/1e6,
            'transfer_counts':{name:copies.count(name) for name in set(copies)},
            'transfer_s':dict(transfer_s), 'kernel_count':len(gpu)-len(copies),
            'kernel_launches_per_model_step':(len(gpu)-len(copies))/model_steps,
            'top_events': sorted([{'name': k, 'count': v[0], 'sum_s': v[1]} for k,v in kernels.items()],
                                 key=lambda v: -v['sum_s'])[:15]}
    return result


def reconcile_trace_exports(chrome, full):
    """A truncated export cannot estimate idle; retain only a count lower bound."""
    for name, window in list(chrome.items()):
        expected = full.get(name, {}).get('gpu_events')
        if expected is not None and window['gpu_events'] < expected:
            chrome[name] = {'incomplete_export':True,
                            'gpu_events_lower_bound':window['gpu_events'],
                            'idle_fraction':None,
                            'reason':'GPU event count is lower than the full XPlane'}
    return chrome


def xspace_class():
    """Use protobuf for the published XPlane schema; unneeded fields stay unknown.

    Schema: openxla/xla third_party/tsl/tsl/profiler/protobuf/xplane.proto.
    Reading XPlane avoids the Chrome export's event-count cap.
    """
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    fd = descriptor_pb2.FileDescriptorProto(name='ocean_profile_xplane.proto',
                                           package='ocean_profile', syntax='proto3')
    # (name, field number, protobuf type, repeated, message type)
    definitions = {
        'XEvent': [('metadata_id',1,3,False,None), ('offset_ps',2,3,False,None),
                   ('duration_ps',3,3,False,None)],
        'XLine': [('id',1,3,False,None), ('name',2,9,False,None),
                  ('timestamp_ns',3,3,False,None), ('events',4,11,True,'XEvent'),
                  ('display_name',11,9,False,None)],
        'XEventMetadata': [('id',1,3,False,None), ('name',2,9,False,None),
                           ('display_name',4,9,False,None)],
        'MetadataEntry': [('key',1,3,False,None), ('value',2,11,False,'XEventMetadata')],
        'XPlane': [('id',1,3,False,None), ('name',2,9,False,None),
                   ('lines',3,11,True,'XLine'), ('event_metadata',4,11,True,'MetadataEntry')],
        'XSpace': [('planes',1,11,True,'XPlane'), ('errors',2,9,True,None),
                   ('warnings',3,9,True,None)]}
    for name, fields in definitions.items():
        msg = fd.message_type.add(name=name)
        for field, number, kind, repeated, target in fields:
            item = msg.field.add(name=field, number=number, type=kind,
                                 label=3 if repeated else 1)
            if target:
                item.type_name = '.ocean_profile.' + target
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('ocean_profile.XSpace'))


def summarize_xplane(path, model_steps):
    """Summarize full raw GPU streams and host annotation windows, without export caps."""
    space = xspace_class()()
    space.ParseFromString(Path(path).read_bytes())
    if space.errors:
        raise ValueError('XPlane collection errors: ' + str(list(space.errors)))
    base_ns = min(line.timestamp_ns for plane in space.planes for line in plane.lines)
    events = []
    for pid, plane in enumerate(space.planes):
        gpu = 'gpu' in plane.name.lower()
        metadata = {entry.key: entry.value for entry in plane.event_metadata}
        if gpu:
            events.append(dict(ph='M',name='process_name',pid=pid,args={'name':plane.name}))
        for line in plane.lines:
            stream = 'stream' in (line.display_name or line.name).lower()
            if gpu and not stream:
                continue
            if gpu:
                events.append(dict(ph='M',name='thread_name',pid=pid,tid=line.id,
                                   args={'name':line.display_name or line.name}))
            for event in line.events:
                meta = metadata.get(event.metadata_id)
                name = (meta.display_name or meta.name) if meta else str(event.metadata_id)
                if gpu or name in ('profile_warm_forward','profile_warm_value_and_grad'):
                    events.append(dict(ph='X',name=name,pid=pid,tid=line.id,
                        ts=(line.timestamp_ns-base_ns)/1000 + event.offset_ps/1e6,
                        dur=event.duration_ps/1e6))
    return {'source':str(path), 'collection_warnings':list(space.warnings),
            'windows':summarize_trace(events, model_steps)}


def real6_budget(record, batch, run_dir, log_path):
    """Reconcile six-day measurements with run-5's preserved timestamps.

    File timestamps bound intervals, not exact phase transitions. Gate includes
    its cold gradient compile. The epoch window includes the cold MAE compile.
    """
    import datetime
    import re
    import statistics
    from zoneinfo import ZoneInfo
    run_dir, log_path = Path(run_dir), Path(log_path)
    log = log_path.read_text()
    start = re.search(r"Start time\s*:\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", log).group(1)
    end = re.search(r"End time\s*:\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", log).group(1)
    stamp = lambda text: datetime.datetime.fromisoformat(text).replace(tzinfo=ZoneInfo('Europe/Brussels')).timestamp()
    gate_s = float(re.search(r"GATE PASSED \(([0-9.]+) s\)", log).group(1))
    paths = {k: run_dir/v for k,v in dict(meta='run_meta.json', history='training_history.jsonl',
                                         checkpoint='checkpoint.pkl', d20='d20_diagnostic.npz').items()}
    times = {k:p.stat().st_mtime for k,p in paths.items()}
    n_epochs = len([line for line in paths['history'].read_text().splitlines() if line.strip()])
    grad = statistics.median(record['gradient_warm_s'])
    mae = statistics.median(record['mae_five_call_s'])
    single_mae = statistics.median(record['mae_warm_s'])
    epoch_s = (times['history']-times['meta'])/n_epochs
    components = dict(setup_and_pregate_s=times['meta']-stamp(start)-gate_s,
        startup_gate_including_compile_s=gate_s, epoch_window_s=epoch_s*n_epochs,
        final_diagnostic_window_s=times['d20']-times['history'],
        shutdown_s=stamp(end)-times['d20'])
    # The observed epoch window has one MAE compile; warm gradients reuse gate JIT.
    residual_s = epoch_s-16*(grad+mae)-record['mae_compile_s']/n_epochs
    levers = {'Gate fewer samples (candidate; job saving / epochs)':15*grad/n_epochs/3600,
        'Gate first-update reuse (conditional; job saving / epochs)':grad/n_epochs/3600,
        'MAE reuse four duplicate rollouts (estimate)':16*(mae-single_mae)/3600,
        'Omit MAE (diagnostic change; ceiling)':16*mae/3600,
        'Compile reuse (job saving / epochs; overlaps gate)':
            (record['gradient_compile_s']+record['mae_compile_s'])/n_epochs/3600}
    batch_comparison = None
    if batch is not None and batch.get('status') == 'FIT':
        keys = ('days','date','names','params','sample_index')
        if any(batch[k] != record[k] for k in keys) or batch['batch_size'] != 2:
            raise ValueError('Six-day batch estimate requires matched sample and parameters')
        levers['Batch 2 (changes Adam; estimate)'] = 16*(grad-statistics.median(batch['gradient_warm_s'])/2)/3600
        batch_comparison = dict(loss_abs=abs(record['loss']-batch['loss']),
            gradients={name:dict(serial=a,batch2=b,abs=abs(a-b),
                                rel=abs(a-b)/max(abs(a),float.fromhex('0x1.0000000000000p-1022')))
                       for name,a,b in zip(record['names'],record['gradients'],batch['gradients'])})
    return dict(job='29701913', sources={k:str(p) for k,p in paths.items()},
        log=str(log_path), timestamps_unix_s=times, epochs=n_epochs,
        job_elapsed_s=stamp(end)-stamp(start), job_components_s=components,
        observed_epoch_s=epoch_s, six_day_gradient_s=grad, six_day_mae_five_call_s=mae,
        six_day_mae_single_call_s=single_mae, gradient_epoch_s=16*grad,
        mae_epoch_s=16*mae, mae_compile_amortized_s=record['mae_compile_s']/n_epochs,
        unattributed_s_per_epoch=residual_s, levers=levers,
        batch_comparison=batch_comparison,
        duplicated_mae_s_per_epoch=16*(mae-single_mae),
        duplicated_mae_majority_gap_verdict=('CONFIRM' if 16*(mae-single_mae) > 480 else 'REFUTE'),
        batch_status='UNMEASURED' if batch is None else batch.get('status','INCOMPLETE'),
        batch_failure_log=None if batch is None else batch.get('failure_log'))


def plot_real6(record, batch, run_dir, log_path, out):
    """Plot measured job costs and conditional levers with explicit denominators."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    budget = real6_budget(record, batch, run_dir, log_path)
    (out/'estimates.json').write_text(json.dumps(budget, indent=2))
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    comp = budget['job_components_s']
    axes[0].barh(list(comp),[v/60 for v in comp.values()],color='#0072B2')
    axes[0].set(xlabel='Wall time per run-5 job [min]',title=f"Observed run 5: {budget['epochs']} epochs, 16 samples each")
    split = {'Gradient ×16':budget['gradient_epoch_s'],
        'MAE five calls ×16':budget['mae_epoch_s'],
        f"MAE compile /{budget['epochs']}":budget['mae_compile_amortized_s'],
        'Unattributed (signed)':budget['unattributed_s_per_epoch']}
    axes[1].barh(list(split),[v/60 for v in split.values()],color=['#009E73','#E69F00','#56B4E9','#999999'])
    axes[1].set(xlabel='Wall time per epoch [min]',title='Six-day sample measurement ×16 + residual')
    fig.suptitle('OceanBench wall budget — 2026-12-15 — 1 six-day sample measured')
    fig.tight_layout(); fig.savefig(out/'wall_split.png',dpi=180); plt.close(fig)
    values = {**budget['levers'], 'Unattributed cost (not a saving)':budget['unattributed_s_per_epoch']/3600}
    if budget['batch_status'] != 'FIT':
        # Unknown is a text annotation, never a zero-saving bar.
        batch_note = 'Batch 2: '+budget['batch_status']+'; '+('no eligible saving' if budget['batch_status'] == 'OOM' else 'saving unknown')
    else:
        batch_note = 'Batch 2: six-day FIT; changes optimizer updates'
    ordered = sorted(values.items(), key=lambda p:p[1])
    fig, ax = plt.subplots(figsize=(13,6))
    colors = ['#999999' if k.startswith('Unattributed') else '#E69F00' for k,v in ordered]
    bars = ax.barh([k for k,v in ordered],[v for k,v in ordered],color=colors)
    for bar,(key,value) in zip(bars,ordered):
        if key.startswith('Unattributed'):
            bar.set_hatch('//')
        ax.text(value,bar.get_y()+bar.get_height()/2,f' {value:.3f}',va='center')
    ax.set(xlabel=f"GPU-h per epoch equivalent (16 six-day samples; job savings ÷{budget['epochs']} epochs)",
        title='OceanBench run-5 conditional levers — 2026-12-15 — 1 six-day sample measured\nEstimates/ceilings overlap; grey bar is cost, not saving')
    fig.text(.01,.01,batch_note,fontsize=9)
    fig.tight_layout(rect=(0,.03,1,1));fig.savefig(out/'ranked_levers.png',dpi=180);plt.close(fig)


def plot_mae_pair(record, out):
    """Warm MAE cost; two sampled dates extrapolated to a 16-sample epoch."""
    if record["verdict"] != "CONFIRM":
        raise ValueError("Unconfirmed paired MAE result cannot produce savings")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    costs = record["estimated_epoch_s"]
    saving = (costs["old"] - costs["new"]) / 3600
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(["Before: 5 calls/sample", "After: 1 call/sample"],
                  [costs["old"], costs["new"]], color=["#D55E00", "#0072B2"])
    ax.bar_label(bars, fmt="%.1f s")
    ax.set(ylabel="Warm MAE wall time per 16-sample epoch [s, estimated]",
           title="OceanBench MAE — 2026-12-15 — 2 samples × 6 days\n"
                 "Mean of two order-balanced pairs, scaled to 16 samples")
    fig.text(.5, .01, f"AOT compile {record['compile_s']:.1f} s measured separately; excluded from warm costs",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(out / "mae_before_after.png", dpi=180)
    plt.close(fig)
    (out / "mae_estimates.json").write_text(json.dumps(dict(
        verdict=record["verdict"], measured_samples=record["sample_count"],
        estimated_epoch_samples=16, estimated_epoch_s=costs,
        estimated_gpu_h_saved_per_epoch=saving, compile_s=record["compile_s"]), indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--fp32', type=Path)
    parser.add_argument('--batch', type=Path, help='Two-replica capacity/throughput record')
    parser.add_argument('--precision-reference', type=Path, help='Matched fp64 window for --fp32')
    parser.add_argument('--batch-log', type=Path, help='Failure evidence for an incomplete capacity record')
    parser.add_argument('--run5-dir', type=Path)
    parser.add_argument('--run5-log', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    record = json.loads(args.profile.read_text())
    if record.get('mode') == 'mae_pair_no_updates':
        plot_mae_pair(record, args.out)
        return
    if record.get('mode') == 'real6_no_updates':
        batch = json.loads(args.batch.read_text()) if args.batch else None
        if batch is not None and batch.get('status') != 'FIT' and args.batch_log:
            failure_log = args.batch_log.read_text()
            if 'RESOURCE_EXHAUSTED' in failure_log and 'Out of memory' in failure_log:
                batch = {**batch, 'status':'OOM', 'failure_log':str(args.batch_log)}
        plot_real6(record, batch, args.run5_dir, args.run5_log, args.out)
        return
    if record.get('batch_size', 1) != 1:
        (args.out/'batch_summary.json').write_text(json.dumps({
            'batch_size': record['batch_size'], 'days': record['days'],
            'warm_s': record['value_and_grad_warm_s'],
            'memory_stats': record.get('memory_stats'),
            'executable_memory': record['value_and_grad_executable_memory']}, indent=2))
        return
    scale = 6 * 16 / record['days']
    full = None
    xplanes = sorted(args.profile.parent.glob('trace/**/*.xplane.pb'))
    if len(xplanes) > 1:
        raise ValueError('Ambiguous XPlane files: use one-device output per run')
    if len(xplanes) == 1:
        full = summarize_xplane(xplanes[0], record.get('model_steps', round(record['days']*86400/1800)))
        (args.out/'xplane_summary.json').write_text(json.dumps(full, indent=2))
    traces = sorted(args.profile.parent.glob('trace/**/*.trace.json.gz'))
    if len(traces) > 1:
        raise ValueError('Ambiguous trace directory: use a fresh output directory per run')
    if traces:
        with gzip.open(traces[0], 'rt') as source:
            trace = summarize_trace(json.load(source)['traceEvents'], record['model_steps'] if 'model_steps' in record else round(record['days']*86400/1800))
        if full is not None:
            trace = reconcile_trace_exports(trace, full['windows'])
        else:
            trace = {name:{'gpu_events_lower_bound':window.get('gpu_events',0),
                           'idle_fraction':None, 'reason':'No raw XPlane to establish export completeness'}
                     for name,window in trace.items()}
        (args.out/'trace_summary.json').write_text(json.dumps({'format':'Chrome export; may be event-capped, prefer XPlane', 'windows':trace}, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    forward = float(np.median(record['forward_warm_s']))
    combined = float(np.median(record['value_and_grad_warm_s']))
    split = dict(record['setup_s'])
    split.update(forward_compile_s=record['forward_compile_s'],
                 gradient_compile_s=record['value_and_grad_compile_s'],
                 forward_s=forward, backward_increment_s=combined-forward,
                 probe_ad_fd_gate_s=record.get('ad_fd_gate_s', 0))
    for key in ('epoch_mae_compile_s', 'checkpoint_write_s'):
        if key in record:
            split[key] = record[key]
    if 'epoch_mae_warm_s' in record:
        split['epoch_mae_s'] = float(np.median(record['epoch_mae_warm_s']))
    fig, ax = plt.subplots(figsize=(10,5))
    ax.barh(list(split), list(split.values()), color='#0072B2')
    ax.set(xlabel='Wall time [s]', title=f"OceanBench profile — 2026-12-15 — 1 sample, {record['days']} day(s)\nCold setup + compile + probe gate; warm execution")
    fig.tight_layout(); fig.savefig(args.out/'wall_split.png', dpi=180); plt.close(fig)
    # These are upper bounds for changing diagnostics/scheduling, not proven speedups.
    levers = {'Persistent compile reuse (5-epoch amortized ceiling)':
              (record['value_and_grad_compile_s']+record.get('epoch_mae_compile_s',0))/5/3600}
    if 'epoch_mae_warm_s' in record:
        levers['Omit epoch MAE (changes diagnostics; ceiling)'] = float(np.median(record['epoch_mae_warm_s']))*scale/3600
    if args.fp32:
        other = json.loads(args.fp32.read_text())
        reference = json.loads(args.precision_reference.read_text()) if args.precision_reference else record
        if (reference['date'], reference['days'], reference['names']) != (other['date'], other['days'], other['names']):
            raise ValueError('Precision comparisons require identical sample, rollout and parameter names')
        if ('value_and_grad_warm_s' in other and other.get('value_and_grad_output_dtypes') == ['float32','float32']):
            comparison = {'hlo_f64_array_mentions':other.get('value_and_grad_hlo_f64_array_mentions'),
                'measured_runtime_delta_gpu_h_per_epoch':float((np.median(reference['value_and_grad_warm_s'])-np.median(other['value_and_grad_warm_s']))*6*16/reference['days']/3600),
                'eligible_training_saving':False, 'loss_abs': abs(reference['loss']-other['loss']),
                'loss_rel': abs(reference['loss']-other['loss'])/abs(reference['loss']),
                'gradients': {name: {'fp64': a, 'fp32': b, 'abs': abs(a-b), 'rel': abs(a-b)/max(abs(a),np.finfo(float).tiny)}
                              for name,a,b in zip(reference['names'],reference['gradients'],other['gradients'])}}
            (args.out/'precision_comparison.json').write_text(json.dumps(comparison, indent=2))
    if args.batch:
        batch = json.loads(args.batch.read_text())
        reference = json.loads(args.precision_reference.read_text()) if args.precision_reference else record
        if (batch['date'],batch['days'],batch['names'],batch.get('batch_size')) != (reference['date'],reference['days'],reference['names'],2):
            raise ValueError('Batch estimate requires two replicas of the matched scalar window')
        if batch['days'] == 6:
            levers['Batch 2 — changes Adam sequence (estimated)'] = (
                np.median(reference['value_and_grad_warm_s']) - np.median(batch['value_and_grad_warm_s'])/2
            )*16/3600
        else:
            (args.out/'batch_savings_withheld.json').write_text(json.dumps({
                'eligible_training_saving':False,
                'reason':'Short-rollout fit does not establish six-day memory capacity',
                'measured_days':batch['days']}, indent=2))
    ordered = sorted(levers.items(), key=lambda p:p[1])
    fig, ax = plt.subplots(figsize=(10,4))
    ax.barh([p[0] for p in ordered], [p[1] for p in ordered], color='#E69F00')
    ax.set(xlabel='Potential GPU-hours saved per epoch [GPU-h / 16 six-day samples]',
           title='OceanBench levers — 2026-12-15 — 1 sample measured\nLinear estimates and ceilings; no optimization adopted')
    fig.tight_layout(); fig.savefig(args.out/'ranked_levers.png', dpi=180); plt.close(fig)
    (args.out/'estimates.json').write_text(json.dumps(dict(forward_s=forward, combined_s=combined,
        six_day_16_sample_training_gpu_h=combined*scale/3600, levers=levers),indent=2))


if __name__ == '__main__':
    main()
