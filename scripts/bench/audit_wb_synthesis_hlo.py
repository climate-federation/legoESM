"""Saved production HLO audit; launch bounds do not bound elapsed time."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from scripts.bench.count_wb_kernel_launches import read_hlo, source_for_frame, count


def audit(hlo, seq, meta):
    tables, inst, trips = read_hlo(hlo)
    census = count(hlo, seq, meta)
    owner = 'grids/gaussian.py:_synthesis_legendre_gemm'
    expanded = count(hlo, seq, meta, enclosing_loop_source=owner)
    assert expanded['kernel_upper_bound'] == census['kernel_upper_bound']
    loops = []
    for line in hlo.read_text().splitlines():
        if ' while(' not in line:
            continue
        name = re.search(r'%(\S+) =', line)[1]
        fid = inst[name][0]
        source = source_for_frame(tables, fid)
        if '_synthesis_legendre_gemm' in source:
            loops.append(dict(name=name, trips=trips.get(name), source=source,
                              instruction=line.strip()))
    return dict(synthesis_count_scope='Attribution along total-kernel-maximizing conditional branches; not an independently maximized source bound or measured runtime count.',
                synthesis_loops=loops,
                synthesis_loop_count=len(loops),
                synthesis_kernels_with_loop_descendants=[
                    r for r in expanded['sources'] if r['source'] == owner],
                synthesis_kernels=[r for r in census['sources']
                                   if '_synthesis_legendre_gemm' in r['source']],
                dycore_kernels=[r for r in census['rows']
                                if r['component'] == 'dycore/transforms'],
                kernel_upper_bound=census['kernel_upper_bound'],
                excluded_thunks=census['excluded_thunks'],
                elapsed_speedup_upper_bound=None,
                bound_reason='Static launch fractions cannot bound whole-step wall time.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = dict(date_utc=datetime.now(timezone.utc).isoformat(),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256={}, arms={})
    for arm, job in [('fwd', '29830263'), ('vg', '29830802')]:
        d = a.root / job / 'hlo_0'
        hlo, = d.glob('*.jit_loss_fn.*gpu_after_optimizations.txt')
        seq, = d.glob('*.jit_loss_fn.thunk_sequence.txt')
        meta, = d.glob('*.jit_loss_fn.thunk_metadata.txt')
        result['arms'][arm] = audit(hlo, seq, meta)
        profile = a.root/job/f'{arm}_rank0.json'
        result['arms'][arm]['runtime_sha'] = json.loads(profile.read_text())['model_sha']
        for path in (hlo, seq, meta, profile):
            result['input_sha256'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(result, indent=2))
    for arm, row in result['arms'].items():
        print(arm, 'loops', row['synthesis_loop_count'], 'launches',
              sum(r['kernels'] for r in row['synthesis_kernels_with_loop_descendants']))
    print('SYNTHESIS_HLO_AUDIT_COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    main()
