"""Allocated GPU-hours for an explicit list of owned SLURM jobs (not utilization)."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    ids = a.jobs.read_text().split()
    if not ids or len(ids) != len(set(ids)) or not all(i.isdigit() for i in ids):
        raise ValueError('explicit unique owned job IDs required')
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(ids),
        '--format=JobIDRaw,State,ElapsedRaw,AllocTRES,Account,NodeList'], text=True)
    rows = []
    for line in raw.splitlines():
        job, state, elapsed, tres, account, node = line.split('|')[:6]
        if job not in ids:
            raise ValueError(f'unrequested job: {job}')
        fields = dict(part.split('=', 1) for part in tres.split(',') if '=' in part)
        # Slurm reports both generic gres/gpu and typed gres/gpu:a100; the
        # generic count is the total, so summing both would double-charge.
        gpu = int(fields.get('gres/gpu', 0))
        rows.append(dict(job=job, state=state, elapsed_s=int(elapsed), allocated_gpus=gpu,
                         allocated_gpu_hours=gpu*int(elapsed)/3600, account=account, node=node))
    if set(ids) != {r['job'] for r in rows} or len(rows) != len(ids):
        raise ValueError('missing or duplicate owned accounting rows')
    a.out.with_suffix('.sacct').write_text(raw)
    record = dict(date_utc=datetime.now(timezone.utc).isoformat(), rows=rows,
                  allocated_gpu_hours=sum(r['allocated_gpu_hours'] for r in rows),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.write_text(json.dumps(record, indent=2))
    print('WB_SPEEDY_ALLOCATED_GPU_HOURS', record['allocated_gpu_hours'], flush=True)


if __name__ == '__main__':
    main()
