"""Summarize a one-call nsys SQLite export; fused-source ownership is biased.

Durations sum device kernel intervals, not component wall time. One GPU means
no inter-GPU communication is tested. Unknown library names stay unresolved.
Only exact sanitized HLO instruction symbols match; no substring attribution.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics

from scripts.bench.count_wb_kernel_launches import read_hlo, source_for_frame, component


def reconcile_native(report, path):
    """Independent Nsight report must agree exactly on executions and ns."""
    lines = Path(path).read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith("Time (%),"))
    rows = list(csv.DictReader(lines[header:]))
    executions = sum(int(r["Instances"]) for r in rows)
    nanoseconds = sum(int(r["Total Time (ns)"]) for r in rows)
    if executions != report["kernel_executions"] or nanoseconds != round(report["kernel_sum_s"] * 1e9):
        raise ValueError("native Nsight count/duration reconciliation failed")
    return dict(executions=executions, nanoseconds=nanoseconds, passed=True)


def library_kind(name):
    lower = name.lower()
    if any(token in lower for token in ("nccl", "allreduce", "allgather", "reducescatter")):
        return "communication (name-identified)"
    if any(token in lower for token in ("cufft", "fft", "radix", "stockham")):
        return "FFT (name-identified)"
    if any(token in lower for token in ("cublas", "gemm", "gemv", "cutlass")):
        return "BLAS (name-identified)"
    return None


def hlo_symbols(hlo):
    tables, instructions, _ = read_hlo(hlo)
    # Scatter lowering can remove root/body source metadata while preserving
    # the enclosing while's original operation stack. Only explicit callers
    # count: any unknown/disagreeing caller prevents this fallback.
    membership, callers = {}, defaultdict(set)
    computation = None
    for line in Path(hlo).read_text().splitlines():
        header = re.match(r"^(?:ENTRY )?%(\S+) .*\{$", line)
        if header:
            computation = header[1]
        if line == "}":
            computation = None
        inst = re.match(r"\s*(?:ROOT )?%(\S+) = ", line)
        if not inst:
            continue
        membership[inst[1]] = computation
        for called in re.findall(r"(?:body|condition)=%([^,\s}]+)", line):
            frame, direction = instructions[inst[1]]
            callers[called].add((source_for_frame(tables, frame), direction))
    symbols = defaultdict(set)
    for inst, (frame, direction) in instructions.items():
        source = source_for_frame(tables, frame)
        parents = callers.get(membership.get(inst), set())
        if source == "?" and len(parents) == 1:
            parent_source, parent_direction = next(iter(parents))
            if parent_source != "?":
                source = parent_source + " [enclosing while metadata]"
                direction = parent_direction
        symbol = re.sub(r"[^a-zA-Z0-9_]", "_", inst)
        symbols[symbol].add((source, direction))
    return symbols


def analyze(database, symbols=None):
    symbols = symbols or {}
    db = sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables or "StringIds" not in tables:
        raise ValueError("trace lacks CUDA kernel/StringIds tables")
    strings = dict(db.execute("SELECT id, value FROM StringIds"))
    cols = {r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    if not {"start", "end", "demangledName", "shortName", "deviceId"} <= cols:
        raise ValueError(f"unsupported kernel schema: {sorted(cols)}")
    total_ns = launches = 0
    grouped = Counter()
    instances = Counter()
    short_names = defaultdict(set)
    durations, intervals, devices = [], [], set()
    for start, end, long_id, short_id, device in db.execute(
            'SELECT start, end, demangledName, shortName, deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL'):
        if end <= start:
            raise ValueError("nonpositive kernel interval")
        name, short = strings[long_id], strings[short_id]
        duration = end - start
        grouped[name] += duration
        instances[name] += 1
        short_names[name].add(short)
        total_ns += duration
        launches += 1
        durations.append(duration)
        intervals.append((start, end))
        devices.add(device)
    if not launches or len(devices) != 1:
        raise ValueError("requires nonempty single-GPU trace")
    intervals.sort()
    busy = 0
    start, end = intervals[0]
    for s, e in intervals[1:]:
        if s <= end:
            end = max(end, e)
        else:
            busy += end - start
            start, end = s, e
    busy += end - start
    span = max(e for _, e in intervals) - intervals[0][0]
    durations.sort()
    api_counts = Counter()
    for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
        if table in tables:
            for name_id, n in db.execute(f'SELECT nameId, COUNT(*) FROM "{table}" GROUP BY nameId'):
                name = strings[name_id]
                if "Launch" in name or "Profiler" in name:
                    api_counts[f"{table}:{name}"] += n
    rows = []
    component_ns, library_ns = Counter(), Counter()
    for name, duration in grouped.most_common():
        library = library_kind(name)
        matches = set()
        for short in short_names[name]:
            # nsys shortName is the unmangled kernel symbol; only exact joins.
            matches.update(symbols.get(short, set()))
        if library:
            owner, source, direction = library, "library symbol", "unknown"
        elif len(matches) == 1:
            source, direction = next(iter(matches))
            owner = component(source)
        else:
            owner = "ambiguous HLO symbol" if matches else "unmatched kernel symbol"
            source, direction = "?", "unknown"
        component_ns[owner] += duration
        library_ns[library or "other/unresolved (not proven non-library)"] += duration
        rows.append(dict(name=name, instances=instances[name], short_names=sorted(short_names[name]), duration_s=duration / 1e9,
                         share=duration / total_ns, component=owner, source=source,
                         direction=direction, candidate_sources=sorted(matches)))
    if sum(component_ns.values()) != total_ns:
        raise AssertionError("component reconciliation failed")
    return dict(kernel_executions=launches, distinct_kernel_names=len(grouped),
                kernel_sum_s=total_ns / 1e9, kernel_span_s=span / 1e9,
                kernel_union_s=busy / 1e9, kernel_busy_fraction=busy / span,
                top10_name_share=sum(v for _, v in grouped.most_common(10)) / total_ns,
                top10_invocation_share=sum(durations[-10:]) / total_ns,
                kernel_duration_us={"min": durations[0] / 1e3,
                    "median": statistics.median(durations) / 1e3,
                    "p90": durations[int((len(durations) - 1) * .9)] / 1e3,
                    "p99": durations[int((len(durations) - 1) * .99)] / 1e3,
                    "max": durations[-1] / 1e3}, api_launch_counts=dict(api_counts),
                library_name_share={k: v / total_ns for k, v in library_ns.items()},
                component_kernel_s={k: v / 1e9 for k, v in component_ns.items()}, kernels=rows,
                bias="single innermost source of a fused HLO instruction is not exclusive component ownership; "
                     "missing direct sources use unique explicit enclosing-while metadata when available; "
                     "exact symbols may be compiler-renamed; unknowns retained; library taxonomy is name-based; "
                     "sum of kernel durations is not wall time; one GPU cannot test inter-GPU comm")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database", type=Path)
    p.add_argument("--hlo", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--native-csv", type=Path, required=True)
    a = p.parse_args()
    symbols = hlo_symbols(a.hlo)
    report = analyze(a.database, symbols)
    report["native_reconciliation"] = reconcile_native(report, a.native_csv)
    missing = analyze(a.database, {})
    matched_s = sum(r["duration_s"] for r in report["kernels"] if r["source"] not in ("?", "library symbol"))
    if any(r["source"] not in ("?", "library symbol") for r in missing["kernels"]):
        raise AssertionError("planted missing-source control did not remove attribution")
    report["planted_missing_source_control"] = dict(removed_matched_s=matched_s,
        informative=matched_s > 0, control="withheld symbol table must remove every HLO attribution")
    profile = json.loads(a.profile.read_text())
    captures = [s for s in profile.get("scenes", []) if "captured_call_s" in s]
    if len(captures) != 1:
        raise ValueError("requires exactly one stamped captured scene")
    captured = captures[0]
    report.update(captured_scene=captured["scene"], capture_wall_s=captured["captured_call_s"],
                  unprofiled_warm_s=captured["warm_s"],
                  capture_over_warm_ratio=captured["captured_call_s"] / captured["warm_median_s"])
    report.update(model_sha=profile["model_sha"], date_utc=datetime.now(timezone.utc).isoformat(),
                  profile=profile, input_sha256={str(x): hashlib.sha256(x.read_bytes()).hexdigest()
                      for x in (a.database, a.hlo, a.profile, a.native_csv, Path(__file__),
                                Path(__file__).with_name("count_wb_kernel_launches.py"))})
    a.out.write_text(json.dumps(report, indent=2))
    print("CUDA_TRACE_ANALYSIS_COMPLETE", report["kernel_executions"], a.out, flush=True)


if __name__ == "__main__":
    main()
