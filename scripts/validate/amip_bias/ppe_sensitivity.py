#!/usr/bin/env python3
"""PPE sensitivity matrix from the per-member score rows of ``ppe_score.py``.

Reads the campaign manifest (``members.json``: a list of {member, scheme,
param_key, value, production_value, bounds, status}) and one score row per
member (``<scores>/<member>.json``, each carrying ``member_minus_ctl`` per
metric@region).  For every parameter the points are its members (status
ACTIVE, with a score row) plus the control itself, which sits at the
production value with member_minus_ctl = 0.  The LOW end is the point with the
smallest parameter value, the HIGH end the largest; the sensitivity is
high minus low of member_minus_ctl, so a one-sided set (a single x2 member) is
member minus control.

Code version: every score row must carry ``physics_version`` equal to
``ctl_physics_version`` (``ppe_score`` pairs members with the control of
their own physics version, declared in ``ppe_score.PHYSICS_EQUIVALENT``),
and all points of one parameter must share it -- otherwise the lo/hi
difference would mix two models.  A parameter whose members span two
versions is LEFT OUT of the matrix and listed (member, version) in
``mixed_versions.json`` so its older end can be rerun.  The CSV records the
version per parameter.

Writes
  sensitivity.csv  rows = parameters; per metric@region three columns:
                   "<key>" (hi - lo), "<key>|lo", "<key>|hi"
  ranked.json      {metric@region: [[param_key, hi - lo], ...]} sorted by
                   |hi - lo| descending (None values last)

Usage: ppe_sensitivity.py MANIFEST SCORES_DIR OUT_DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

ACTIVE = "ACTIVE"


def load_points(manifest, scores_dir, mixed_out=None):
    """{param_key: {"scheme":..., "points": [(value, member, {key: d})]}} and
    the list of manifest members skipped (with the reason).  Parameters whose
    members ran on different physics versions are dropped; when ``mixed_out``
    is a dict it receives {param_key: [[member, version], ...]}."""
    versions = {}
    params, skipped = {}, []
    for m in manifest:
        if m.get("status") != ACTIVE:
            skipped.append((m["member"], f"status {m.get('status')!r}"))
            continue
        f = pathlib.Path(scores_dir) / f"{m['member']}.json"
        if not f.exists():
            skipped.append((m["member"], "no score row"))
            continue
        row = json.loads(f.read_text())
        if row.get("member") != m["member"]:
            raise SystemExit(f"FATAL: {f} is the row of {row.get('member')!r}")
        # the comparable unit is physics version + run mode (when recorded)
        commit = "/".join(str(x) for x in (row.get("physics_version"),
                                            row.get("run_mode")) if x)
        ctl_commit = "/".join(str(x) for x in (row.get("ctl_physics_version"),
                                                row.get("ctl_run_mode")) if x)
        if not commit or commit != ctl_commit:
            raise SystemExit(f"FATAL: {f}: member physics version {commit!r} "
                             f"vs control {ctl_commit!r}")
        d = {k: r.get("member_minus_ctl") for k, r in row["metrics"].items()}
        if all(v is None for v in d.values()):
            raise SystemExit(f"FATAL: {f} has no member_minus_ctl (scored "
                             "without --ctl?)")
        versions.setdefault(m["param_key"], []).append([m["member"], commit])
        p = params.setdefault(m["param_key"], {
            "scheme": m["scheme"], "production_value": m["production_value"],
            "commit": commit, "points": []})
        if p["production_value"] != m["production_value"]:
            raise SystemExit(f"FATAL: {m['param_key']}: two production values")
        p["points"].append((float(m["value"]), m["member"], d))
    for key, mv in versions.items():
        if len({v for _, v in mv}) > 1:
            del params[key]
            for mem, v in mv:
                skipped.append((mem, f"{key}: members on two physics versions"))
            if mixed_out is not None:
                mixed_out[key] = mv
    for key, p in params.items():
        if p["production_value"] is None:
            raise SystemExit(f"FATAL: {key}: no production value, so the "
                             "control cannot be placed on the parameter axis")
        p["points"].append((float(p["production_value"]), "CONTROL", None))
        values = [v for v, _, _ in p["points"]]
        if len(set(values)) != len(values):
            raise SystemExit(f"FATAL: {key}: repeated parameter value {values}")
    return params, skipped


def sensitivity(params):
    """[(param_key, scheme, lo_point, hi_point, {key: (lo, hi, hi - lo)})]."""
    keys = sorted({k for p in params.values() for _, _, d in p["points"]
                   if d for k in d})
    rows = []
    for pk, p in sorted(params.items()):
        pts = sorted(p["points"], key=lambda t: t[0])
        lo, hi = pts[0], pts[-1]

        def val(pt, k):
            return 0.0 if pt[2] is None else pt[2].get(k)

        cells = {}
        for k in keys:
            a, b = val(lo, k), val(hi, k)
            cells[k] = (a, b, None if a is None or b is None else b - a)
        rows.append((pk, p["scheme"], lo, hi, cells, p.get("commit")))
    return keys, rows


def write_outputs(keys, rows, out_dir):
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    head = ["param_key", "scheme", "physics_version", "lo_member", "lo_value",
            "hi_member", "hi_value"]
    for k in keys:
        head += [k, f"{k}|lo", f"{k}|hi"]
    with open(out / "sensitivity.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for pk, sch, lo, hi, cells, commit in rows:
            line = [pk, sch, commit, lo[1], lo[0], hi[1], hi[0]]
            for k in keys:
                a, b, d = cells[k]
                line += ["" if d is None else d, "" if a is None else a,
                         "" if b is None else b]
            w.writerow(line)
    ranked = {}
    for k in keys:
        r = [(pk, cells[k][2]) for pk, _, _, _, cells, _ in rows]
        r.sort(key=lambda t: (t[1] is None, -abs(t[1]) if t[1] is not None else 0))
        ranked[k] = r
    (out / "ranked.json").write_text(json.dumps(ranked, indent=1))
    return out / "sensitivity.csv", out / "ranked.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("scores_dir")
    ap.add_argument("out_dir")
    a = ap.parse_args(argv)
    manifest = json.loads(pathlib.Path(a.manifest).read_text())
    mixed = {}
    params, skipped = load_points(manifest, a.scores_dir, mixed)
    pathlib.Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(a.out_dir) / "mixed_versions.json").write_text(
        json.dumps(mixed, indent=1))
    for mem, why in skipped:
        print(f"skipped {mem}: {why}")
    if not params:
        raise SystemExit("FATAL: no scored ACTIVE member")
    keys, rows = sensitivity(params)
    csv_path, rank_path = write_outputs(keys, rows, a.out_dir)
    print(f"{len(rows)} parameters x {len(keys)} metric@region -> {csv_path}, "
          f"{rank_path}")


if __name__ == "__main__":
    main()
