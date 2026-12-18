"""XLA kKernel census, adapted from wt_wbcam6/scripts/tmp/_kcount.py.

Not elapsed time: FFT, BLAS and communication thunks are excluded. Fused
kernels inherit one compiler source label. Forward/transpose is a metadata
heuristic, including rematerialization. Conditional counts are upper bounds;
unbounded loops refuse a numerical verdict. Known-loop conditions contribute
an N+1 upper bound; GPU runtimes may omit them or execute only N checks.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def read_hlo(path):
    tables = {k: {} for k in ("FileNames", "FunctionNames", "FileLocations", "StackFrames")}
    inst, trips, section = {}, {}, None
    with open(path) as fh:
        for line in fh:
            s = line.rstrip("\n")
            if s in tables:
                section = s
                continue
            if section:
                m = re.match(r"^(\d+) (.*)$", s)
                if m:
                    i, rest = int(m[1]), m[2]
                    tables[section][i] = (rest.strip('"') if section in (
                        "FileNames", "FunctionNames") else
                        {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", rest)})
                    continue
                section = None
            m = re.match(r"\s*(?:ROOT )?%(\S+) = ", s)
            if not m:
                continue
            sf = re.search(r"stack_frame_id=(\d+)", s)
            op = re.search(r'op_name="([^"]*)"', s)
            inst[m[1]] = (int(sf[1]) if sf else 0,
                          "bwd" if op and "transpose(" in op[1] else
                          "fwd" if op else "unknown")
            t = re.search(r'known_trip_count":\{"n":"(\d+)"', s)
            if t:
                trips[m[1]] = int(t[1])
    return tables, inst, trips


def component(source):
    s = source.lower()
    module = s.split(":", 1)[0]
    if source == "?":
        return "unattributed"
    # Sedimentation owns its leaf routines even when called by MG2/Morrison.
    if "sediment" in s:
        return "sedimentation"
    # ZM's extracted helpers retain their private module names in XLA stacks.
    # Verified imports: convection/zhang_mcfarlane.py -> _zm_dilute/_zm_cam6.
    if "convection/_zm_" in module:
        return "ZM"
    for token, name in (("radiation", "radiation"), ("clubb", "CLUBB"),
                        ("zhang", "ZM"), ("morrison", "MG2/other microphysics"),
                        ("microphysics", "MG2/other microphysics"),
                        ("gravity_wave", "GWD")):
        if token in module:
            return name
    # Surface diagnostics and the learned surface head are loss work, not
    # the physical surface-flux scheme. A function name is not an owner.
    if "atmosphere/physics/surface" in module or module.startswith("core/bulk_flux"):
        return "surface"
    # A generic solver's innermost source cannot establish its caller. CLUBB
    # also uses tridiagonal solves; assigning all timestepping to the dycore
    # would inflate the very cost this campaign is comparing.
    if "tridiag" in s:
        return "shared tridiagonal"
    if "timestepping/" in module and "semi_implicit" not in module:
        return "shared timestepping"
    if "/dynamics/" in module or "grids/gaussian" in module or "timestepping/semi_implicit" in module:
        return "dycore/transforms"
    return "loss/other"


def source_for_frame(tables, fid):
    """Innermost model source in an XLA metadata stack, or explicit unknown."""
    seen = set()
    while fid and fid not in seen:
        seen.add(fid)
        frame = tables["StackFrames"].get(fid)
        if not frame:
            break
        loc = tables["FileLocations"].get(frame.get("file_location_id"), {})
        fn = tables["FileNames"].get(loc.get("file_name_id"), "")
        if "/legoesm/" in fn:
            return fn.split("/legoesm/")[-1] + ":" + tables["FunctionNames"].get(
                loc.get("function_name_id"), "?")
        fid = frame.get("parent_frame_id", 0)
    return "?"


def count(hlo, seq, meta, *, enclosing_loop_source=None):
    tables, inst, trips = read_hlo(hlo)
    annotations, current = {}, None
    for line in Path(meta).read_text().splitlines():
        m = re.search(r'profile_annotation: "([^"]+)"', line)
        if m:
            current = m[1]
        m = re.search(r"thunk_id: (\d+)", line)
        if m:
            if current:
                annotations[int(m[1])] = current
            current = None
        if line == "}":
            current = None

    lines = Path(seq).read_text().splitlines()
    counts, excluded = Counter(), Counter()
    conditional_seen = False

    def indent(s):
        return len(s) - len(s.lstrip())

    def walk(start, end, mult, loop_source=None):
        nonlocal conditional_seen
        if mult == 0:
            return
        i = start
        while i < end:
            s = lines[i]
            m = re.match(r"\s*(\d+): (k\w+)", s)
            if not m:
                i += 1
                continue
            kind, base = m[2], indent(s)
            j = i + 1
            while j < end and (not lines[j].strip() or indent(lines[j]) > base or
                    re.fullmatch(r"\s*(condition|body|true_branch|false_branch|branch_\d+):", lines[j]) or
                    lines[j].strip().startswith("No thunks")):
                j += 1
            inline = re.search(r"profile_annotation=([^,\s]+)", s)
            ann = inline[1] if inline else annotations.get(int(m[1]), "?")
            if kind == "kKernel":
                sf, mode = inst.get(ann, (0, "unknown"))
                counts[loop_source or source_for_frame(tables, sf), mode] += mult
            elif kind == "kWhile":
                if ann not in trips:
                    raise ValueError(f"unknown loop trip count: thunk {m[1]}, {ann}")
                bodies = [k for k in range(i + 1, j)
                          if lines[k].strip() == "body:" and indent(lines[k]) == base + 2]
                if len(bodies) != 1:
                    raise ValueError(f"cannot resolve while condition/body: {ann}")
                b = bodies[0]
                src = source_for_frame(tables, inst.get(ann, (0,))[0])
                owner = (src if src == enclosing_loop_source else loop_source)
                walk(i + 1, b, mult * (trips[ann] + 1), owner)
                walk(b + 1, j, mult * trips[ann], owner)
            elif kind == "kConditional":
                conditional_seen = True
                hdrs = [k for k in range(i + 1, j) if re.fullmatch(
                    r"\s*(true_branch|false_branch|branch_\d+):", lines[k])
                    and indent(lines[k]) == base + 2]
                if not hdrs:
                    raise ValueError("conditional has no recognized branches")
                branches = []
                for h, stop in zip(hdrs, hdrs[1:] + [j]):
                    old_counts, old_excluded = counts.copy(), excluded.copy()
                    walk(h + 1, stop, mult, loop_source)
                    branches.append((counts - old_counts, excluded - old_excluded))
                    counts.clear(); counts.update(old_counts)
                    excluded.clear(); excluded.update(old_excluded)
                best = max(branches, key=lambda x: sum(x[0].values()))
                counts.update(best[0]); excluded.update(best[1])
            else:
                if kind not in ("kCommandBuffer", "kSequential", "kAsyncStart"):
                    excluded[kind] += mult
                walk(i + 1, j, mult, loop_source)
            i = j

    walk(0, len(lines), 1)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("empty kernel census")
    rows = Counter()
    for (src, mode), n in counts.items():
        rows[component(src), mode] += n
    return dict(kernel_upper_bound=total, conditional_upper_bound=conditional_seen,
                known_loop_condition_bound="N+1 checks; actual runtime may omit conditions",
                excluded_thunks=dict(excluded),
                attribution="single compiler source label per fused kernel; no elapsed seconds",
                rows=[dict(component=c, direction=d, kernels=n)
                      for (c, d), n in sorted(rows.items())],
                sources=[dict(source=s, direction=d, kernels=n)
                         for (s, d), n in counts.most_common()])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hlo", type=Path)
    p.add_argument("sequence", type=Path)
    p.add_argument("metadata", type=Path)
    p.add_argument("--profile", type=Path, required=True,
                   help="same-rank profile JSON carrying model, jaxlib and effective flags")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    report = count(a.hlo, a.sequence, a.metadata)
    profile = json.loads(a.profile.read_text())
    report["runtime"] = {key: profile[key] for key in (
        "model_sha", "date_utc", "jax", "jaxlib", "effective_xla_flags",
        "compile_protocol", "persistent_jit_cache_enabled", "job", "process")}
    report["profile_path"] = str(a.profile)
    report["profile_sha256"] = hashlib.sha256(a.profile.read_bytes()).hexdigest()
    report["input_paths"] = [str(x) for x in (a.hlo, a.sequence, a.metadata)]
    report["input_sha256"] = {str(x): hashlib.sha256(x.read_bytes()).hexdigest()
                              for x in (a.hlo, a.sequence, a.metadata)}
    report["probe_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.out.write_text(json.dumps(report, indent=2))
    print("KERNEL_CENSUS_UPPER_BOUND_COMPLETE", report["kernel_upper_bound"], a.out)


if __name__ == "__main__":
    main()
