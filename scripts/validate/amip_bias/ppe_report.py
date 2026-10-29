#!/usr/bin/env python3
"""One self-contained HTML page for a PPE / arm comparison (numbers only).

Sections
  1. runs        name, code commit (+ dirty flag), every resolved-config leaf
                 that differs from the control (``run_manifest.json``)
  2. maps        the PNGs ``ppe_maps.py`` wrote (inlined as base64)
  3. sensitivity the PNGs ``ppe_sensitivity_plots.py`` wrote, if any
  4. before/after for every run other than the control and every
                 metric@region x observation source in the ``ppe_score.py``
                 rows: control bias, run bias, |ctl| - |run|; rows whose |bias|
                 shrank, sorted by the shrink, plus the count that grew

No external resources: images are data: URIs, no JavaScript.

Usage:
  ppe_report.py --runs CTL [RUN ...] --scores DIR --maps DIR [--sens DIR]
                --out report.html
RUN / CTL are paths relative to $LEGOESM_AMIP_RUNS; score rows are
``<scores>/<basename(run)>.json``.
"""
from __future__ import annotations

import argparse
import base64
import html
import importlib.util
import json
import pathlib
import sys

_spec = importlib.util.spec_from_file_location(
    "regional_bias", pathlib.Path(__file__).resolve().parent / "regional_bias.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def run_info(run):
    """(commit string, flat resolved config) of one run."""
    p = pathlib.Path(rb.ROOT) / run / "run_manifest.json"
    if not p.exists():
        raise SystemExit(f"FATAL: {p} missing")
    m = json.loads(p.read_text())
    commit = m.get("legoESM", {}).get("commit")
    dirty = m.get("reproducibility", {}).get("git_dirty")
    ct = pathlib.Path(rb.ROOT) / run / "code_commit.txt"
    if commit is None and ct.exists():
        commit = ct.read_text().split()[0]
    label = f"{commit}{' (dirty)' if dirty else ''}"
    return label, flatten(m["config"]["resolved_config"])


def config_diff(ctl_cfg, cfg):
    """[(key, control value, run value)] for every differing leaf."""
    keys = sorted(set(ctl_cfg) | set(cfg))
    missing = "<absent>"
    return [(k, ctl_cfg.get(k, missing), cfg.get(k, missing)) for k in keys
            if ctl_cfg.get(k, missing) != cfg.get(k, missing)]


def before_after(ctl_row, row):
    """[(metric@region, source, ctl bias, run bias, |ctl|-|run|)] for every
    pair numeric on both sides."""
    out = []
    for k, r in row["metrics"].items():
        cb = ctl_row["metrics"].get(k, {}).get("bias") or {}
        for src, b in (r.get("bias") or {}).items():
            c = cb.get(src)
            if isinstance(b, (int, float)) and isinstance(c, (int, float)):
                out.append((k, src, float(c), float(b), abs(c) - abs(b)))
    return out


def _img(path):
    data = base64.b64encode(pathlib.Path(path).read_bytes()).decode("ascii")
    name = html.escape(pathlib.Path(path).name)
    return (f'<figure><img alt="{name}" src="data:image/png;base64,{data}">'
            f"<figcaption>{name}</figcaption></figure>")


def _table(head, rows):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r)
                + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def _fmt(x):
    return f"{x:+.4g}" if isinstance(x, float) else str(x)


CSS = """body{font-family:sans-serif;margin:16px;max-width:1500px;
background:#fff;color:#111}table{border-collapse:collapse;font-size:12px;
margin:8px 0}td,th{border:1px solid #bbb;padding:2px 6px;text-align:left}
img{max-width:100%}figure{margin:8px 0}h2{border-bottom:1px solid #999}"""


def build(runs, scores_dir, maps_dir, sens_dir=None, notes=()):
    ctl = runs[0]
    parts = [f"<h1>PPE report: control {html.escape(ctl)}</h1>"]
    parts += [f"<p>NOTE: {html.escape(n)}</p>" for n in notes]
    ctl_commit, ctl_cfg = run_info(ctl)
    rows = [[ctl, ctl_commit, "(control)"]]
    for run in runs[1:]:
        commit, cfg = run_info(run)
        diff = config_diff(ctl_cfg, cfg)
        txt = "; ".join(f"{k}: {c!r} -> {v!r}" for k, c, v in diff) or "none"
        rows.append([run, commit, txt])
    parts += ["<h2>1. Runs</h2>",
              _table(["run", "commit", "resolved-config diff vs control"], rows)]
    parts.append("<h2>2. Maps</h2>")
    mdir = pathlib.Path(maps_dir)
    pngs = sorted(mdir.glob("maps_*.png")) + sorted(mdir.glob("diff_*.png"))
    if not pngs:
        raise SystemExit(f"FATAL: no map PNGs in {mdir}")
    parts += [_img(p) for p in pngs]
    parts.append("<h2>3. Sensitivity</h2>")
    spngs = sorted(pathlib.Path(sens_dir).glob("sens_*.png")) if sens_dir else []
    parts += [_img(p) for p in spngs] or ["<p>no sensitivity figures</p>"]
    parts.append("<h2>4. Before / after (|bias| vs the control)</h2>")
    sdir = pathlib.Path(scores_dir)

    def row_of(run):
        p = sdir / f"{pathlib.Path(run).name}.json"
        if not p.exists():
            raise SystemExit(f"FATAL: no score row {p}")
        return json.loads(p.read_text())

    ctl_row = row_of(ctl)
    for run in runs[1:]:
        ba = before_after(ctl_row, row_of(run))
        shrank = sorted([r for r in ba if r[4] > 0], key=lambda r: -r[4])
        grew = sum(1 for r in ba if r[4] < 0)
        parts.append(f"<h3>{html.escape(run)}: {len(shrank)} shrank, "
                     f"{grew} grew, of {len(ba)}</h3>")
        parts.append(_table(
            ["metric@region", "obs", "control bias", "run bias",
             "|ctl| - |run|"],
            [[k, s, _fmt(c), _fmt(b), _fmt(d)] for k, s, c, b, d in shrank]))
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>PPE report</title><style>{CSS}</style></head><body>"
            + "\n".join(parts) + "</body></html>")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--sens", default=None)
    ap.add_argument("--note", action="append", default=[],
                    help="a line printed verbatim under the title (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    page = build(a.runs, a.scores, a.maps, a.sens, a.note)
    pathlib.Path(a.out).write_text(page)
    print(f"  wrote {a.out} ({len(page) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
