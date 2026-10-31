#!/usr/bin/env python3
"""Comparison of legoESM AMIP test runs: a Markdown section and an HTML page.

Every number comes from an existing instrument; nothing is re-derived here.

* runs table   name, commit (``run_manifest.json`` ``legoESM.commit``), start
               (``experiment_config.json`` start_year / start_day) and length
               (``days``), the ``experiment_config.json`` leaves that differ
               from the control (``ppe_report.flatten`` / ``config_diff``,
               without the ``output.`` section and ``*_dir`` keys), and wall
               time per simulated day = ``results.txt`` "Wall time" (whole job,
               start-up and compilation included) / days; when results.txt has
               none, the last ``wall=<s>s`` in ``slurm-*.out``.
* bias tables  control bias, run bias and run minus control per variable and
               ``regional_bias.REGIONS`` region:
               rsut, rlut, swcre, lwcre, pr, tas, prw, lwp (MAC-LWP), low_cf
               (CALIPSO-GOCCP; final checkpoint, one instant), clt (ESA-CCI)
               from ``ppe_maps.difference`` (cells where control, run and obs
               all carry a value; LAND_ONLY regions land-only via the
               control's sftlf); rsutcs, rlutcs from ``ppe_score.score_run``
               (CERES, clear-sky reference from ``--clearsky-reference``).
* CMIP6 ranks  ``cmip6_ensemble_bias.py`` run once per run (subprocess); its
               CSV is parsed and rank = ``cmip6_ensemble_bias.rank_of`` =
               1 + number of included CMIP6 models whose global area-weighted
               RMS bias is smaller than legoESM's, out of N + 1.
* maps         ``ppe_maps.triplets`` per run and ``ppe_maps.difference`` per
               non-control run, written to ``OUT/maps``; the Markdown links
               to them there (nothing is copied into the docs tree).
* grid         every field is scored on the 5-degree CMOR grid; a run that
               wrote a finer grid is area-weighted-binned onto it by
               ``regional_bias.to_scoring_grid`` and the runs table says so.
* month        ``--month M`` refuses any run whose scored CMOR months are not
               exactly [M], and the section states the month.
* low_cf       needs the run's final checkpoint on ``--mesh``; a run on a
               different MPAS level (cell count) gets n/a, stated in the table.

The Markdown section sits between ``MARK_BEGIN`` / ``MARK_END`` comments in
``--doc``: replaced when present, appended otherwise.

Usage:
  compare_runs.py --runs NAME=RUN_DIR [NAME=RUN_DIR ...] --control NAME
                  --out DIR [--month M] [--doc docs/user-guide/amip.md]
                  [--reuse-cmip6]
RUN_DIR must lie under $LEGOESM_AMIP_RUNS (regional_bias.ROOT).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import html
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys

import numpy as np

_DIR = pathlib.Path(__file__).resolve().parent


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pm = _load("ppe_maps")
pr_ = _load("ppe_report")
ps = pm.ps
rb = pm.rb

MAP_VARS = ("rsut", "rlut", "swcre", "lwcre", "pr", "tas", "prw", "lwp",
            "low_cf", "clt")
CLEAR_VARS = ("rsutcs", "rlutcs")
TABLE_VARS = ("rsut", "rlut", "rsutcs", "rlutcs", "swcre", "lwcre", "pr",
              "tas", "prw", "lwp", "low_cf", "clt")
MARK_BEGIN = "<!-- BEGIN compare_runs.py (generated; do not edit by hand) -->"
MARK_END = "<!-- END compare_runs.py -->"
CMIP6_SCRIPT = _DIR / "cmip6_ensemble_bias.py"


# ------------------------------------------------------------ run metadata
def parse_runs(items):
    """["name=dir", ...] -> {name: dir relative to rb.ROOT} (ordered)."""
    out = {}
    root = os.path.realpath(rb.ROOT)
    for it in items:
        if "=" not in it:
            raise SystemExit(f"FATAL: --runs entry {it!r} is not NAME=DIR")
        name, d = it.split("=", 1)
        rel = os.path.relpath(os.path.realpath(os.path.join(root, d)), root)
        if rel.startswith(".."):
            raise SystemExit(f"FATAL: {d} is not under {root} "
                             "(set LEGOESM_AMIP_RUNS)")
        if name in out:
            raise SystemExit(f"FATAL: run name {name!r} given twice")
        out[name] = rel
    return out


def _json(run, fname):
    p = pathlib.Path(rb.ROOT) / run / fname
    if not p.exists():
        raise SystemExit(f"FATAL: {p} missing")
    return json.loads(p.read_text())


def wall_seconds(run):
    """(seconds, source) of the run's job wall time, or (None, reason)."""
    d = pathlib.Path(rb.ROOT) / run
    res = d / "results.txt"
    if res.exists():
        m = re.search(r"^Wall time:\s*([0-9.]+)s", res.read_text(), re.M)
        if m:
            return float(m.group(1)), "results.txt"
    hits = []
    for log in sorted(d.glob("slurm-*.out")):
        hits += re.findall(r"wall=([0-9.]+)s", log.read_text(errors="replace"))
    if hits:
        return float(hits[-1]), "slurm wall="
    return None, "no results.txt Wall time, no slurm wall="


def settings_filter(key):
    """True for a config leaf that belongs in the settings diff: everything
    but the ``output.`` section and ``*_dir`` keys."""
    return not (key.startswith("output.") or key.endswith("_dir"))


def settings_diff(ctl_cfg, cfg):
    """(changed, new, dropped): [(key, ctl, run)] differing on both sides,
    [(key, run)] absent in the control, [(key, ctl)] absent in the run."""
    rows = [r for r in pr_.config_diff(pr_.flatten(ctl_cfg), pr_.flatten(cfg))
            if settings_filter(r[0])]
    a = "<absent>"
    changed = [r for r in rows if r[1] != a and r[2] != a]
    new = [(k, v) for k, c, v in rows if c == a]
    dropped = [(k, c) for k, c, v in rows if v == a]
    return changed, new, dropped


def cmor_grid_note(run):
    """How the run's CMOR grid reaches the 5-degree scoring grid."""
    import xarray as xr
    fs = sorted((pathlib.Path(rb.ROOT) / run / "cmor" / "Amon").glob(
        "rsut_Amon_*.nc"))
    if not fs:
        raise SystemExit(f"FATAL: {run}: no CMOR rsut")
    with xr.open_dataset(fs[-1], decode_times=False) as d:
        nlat = d["lat"].size
    if nlat == rb.SCORING_NLAT:
        return "5 deg"
    return f"{180.0 / nlat:g} deg, area-weighted binned to 5 deg"


def mesh_matches(run, mesh):
    """True when the run's MPAS level has the mesh file's cell count."""
    g = _json(run, "experiment_config.json").get("grid", {})
    lev = g.get("resolution")
    return (g.get("grid_type") == "mpas" and lev is not None
            and 10 * 4 ** int(lev) + 2 == mesh["lat"].size)


def run_meta(run, ctl_cfg=None):
    m = _json(run, "run_manifest.json")
    cfg = _json(run, "experiment_config.json")
    commit = m.get("legoESM", {}).get("commit") or "?"
    dirty = m.get("reproducibility", {}).get("git_dirty")
    days = cfg.get("days")
    wall, src = wall_seconds(run)
    out = {"run": run, "commit": commit[:10] + (" (dirty)" if dirty else ""),
           "start": f"{cfg.get('start_year')} day {cfg.get('start_day')}",
           "days": days, "wall_s": wall, "wall_src": src,
           "wall_per_day_s": (wall / days if wall and days else None),
           "grid": cmor_grid_note(run), "cfg": cfg}
    if ctl_cfg is not None:
        out["changed"], out["new"], out["dropped"] = settings_diff(ctl_cfg, cfg)
    return out


def diff_text(meta):
    """Every filtered differing leaf; keys absent in the control's config
    (fields its code did not have) are listed as "new"."""
    if "changed" not in meta:
        return "(control)"
    parts = [f"{k}: {c!r}->{v!r}" for k, c, v in meta["changed"]]
    parts += [f"{k}: removed (was {c!r})" for k, c in meta["dropped"]]
    parts += [f"{k}: new = {v!r}" for k, v in meta["new"]]
    return "; ".join(parts) or "none"


# ------------------------------------------------------------------ biases
def map_biases(runs, ctl, mesh, out_dir, month=None):
    """ppe_maps triplets + differences; returns (summary, pngs, months,
    {name: why low_cf is missing})."""
    fields, grid, months, no_lowcf = {}, None, None, {}
    for name, run in runs.items():
        use = mesh if mesh is not None and mesh_matches(run, mesh) else None
        if use is None:
            no_lowcf[name] = "n/a: MPAS level differs from the mesh file"
        mf, mo, lat, lon = pm.model_fields(run, MAP_VARS, use)
        if month is not None and mo != [month]:
            raise SystemExit(f"FATAL: {name} CMOR covers months {mo}; "
                             f"--month {month} scores only [{month}]")
        if months is not None and mo != months:
            raise SystemExit(f"FATAL: {name} covers months {mo}, not {months}")
        if grid is not None and not (np.allclose(lat, grid[0])
                                     and np.allclose(lon, grid[1])):
            raise SystemExit(f"FATAL: {name} grid differs")
        months, grid, fields[name] = mo, (lat, lon), mf
    lat, lon = grid
    of = pm.obs_fields(MAP_VARS, months, lat, lon)
    land = rb._land_mask(runs[ctl], lat, lon)
    regions = list(rb.REGIONS)
    pngs, summary = [], {}
    for name, run in runs.items():
        png, _ = pm.triplets(run, fields[name], of, lat, lon, ["GLOBAL"], out_dir)
        pngs.append(png)
    for name, run in runs.items():
        if name == ctl:
            continue
        png, s = pm.difference(run, runs[ctl], fields[name], fields[ctl], of,
                               lat, lon, regions, out_dir, land=land)
        pngs.append(png)
        summary[name] = s
    return summary, pngs, months, no_lowcf


def clear_biases(runs, ctl):
    """rsutcs / rlutcs rows from ppe_score.score_run, in the
    ppe_maps.difference summary shape."""
    rows = {n: ps.score_run(r)["metrics"] for n, r in runs.items()}
    out = {}
    for name in runs:
        if name == ctl:
            continue
        out[name] = {}
        for var in CLEAR_VARS:
            out[name][var] = {}
            for region in rb.REGIONS:
                c = rows[ctl].get(f"{var}@{region}", {})
                r = rows[name].get(f"{var}@{region}", {})
                cb = next(iter((c.get("bias") or {}).values()), None)
                rbias = next(iter((r.get("bias") or {}).values()), None)
                d = (None if c.get("model") is None or r.get("model") is None
                     else r["model"] - c["model"])
                out[name][var][region] = {"ctl_bias": cb, "run_bias": rbias,
                                          "run_minus_ctl": d}
    return out


def bias_rows(summary, names, region):
    """[[var, ctl bias, run1 bias, run1-ctl, ...]] for one region."""
    def f(x):
        return "n/a" if x is None else f"{x:+.3g}"
    rows = []
    for var in TABLE_VARS:
        first = next((summary[n][var][region] for n in names
                      if var in summary[n]), None)
        if first is None:
            continue
        row = [var, f(first["ctl_bias"])]
        for n in names:
            s = summary[n].get(var, {}).get(region, {})
            row += [f(s.get("run_bias")), f(s.get("run_minus_ctl"))]
        rows.append(row)
    return rows


# ------------------------------------------------------------- CMIP6 ranks
def cmip6_csv(run, out_dir, reuse=False):
    """Path of cmip6_ensemble_bias.py's CSV for ``run`` (runs it unless
    ``reuse`` and the CSV exists).  The script names its files after
    ``--run``, so it is called with the run's basename and
    LEGOESM_AMIP_RUNS = the run's parent directory."""
    out_dir = pathlib.Path(out_dir)
    full = pathlib.Path(rb.ROOT) / run
    base = full.name
    path = out_dir / f"cmip6_rms_{base}.csv"
    if reuse and path.exists():
        print(f"  reused {path}")
        return path
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"log_{base}.txt"
    env = dict(os.environ, LEGOESM_AMIP_RUNS=str(full.parent))
    with open(log, "w") as fh:
        rc = subprocess.run([sys.executable, str(CMIP6_SCRIPT), "--run", base,
                             "--out", str(out_dir)], stdout=fh, env=env,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0 or not path.exists():
        raise SystemExit(f"FATAL: cmip6_ensemble_bias.py failed for {run} "
                         f"(exit {rc}; see {log})")
    return path


def parse_ranks(path):
    """{var: (rank, N+1, legoESM RMS)} from a cmip6_ensemble_bias CSV;
    rank = cmip6_ensemble_bias.rank_of over the 'included' model rows."""
    ce = _load("cmip6_ensemble_bias")
    lego, models = {}, {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["status"] != "included":
                continue
            v, rms = r["variable"], float(r["rms_bias_area_weighted"])
            if r["model"] == "legoESM":
                if v in lego:
                    raise SystemExit(f"FATAL: {path}: two legoESM rows for {v}")
                lego[v] = rms
            else:
                models.setdefault(v, []).append(rms)
    out = {}
    for v, lr in lego.items():
        m = models.get(v, [])
        out[v] = (ce.rank_of(lr, m), len(m) + 1, lr)
    return out


# ------------------------------------------------------------- rendering
def md_table(head, rows):
    esc = [[str(c).replace("|", "\\|") for c in r] for r in [head] + rows]
    lines = ["| " + " | ".join(esc[0]) + " |",
             "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in esc[1:]]
    return "\n".join(lines)


def tables(metas, ctl, summary, ranks):
    names = [n for n in metas if n != ctl]
    run_head = ["run", "commit", "start / days", "wall s per sim day",
                "CMOR grid scored", "settings differing from control"]
    run_rows = []
    for n, m in metas.items():
        w = m["wall_per_day_s"]
        run_rows.append([n + (" (control)" if n == ctl else ""), m["commit"],
                         f"{m['start']} / {m['days']}",
                         "n/a" if w is None else f"{w:.0f}",
                         m.get("grid", "5 deg"), diff_text(m)])
    bias_head = ["variable", f"{ctl} bias"]
    for n in names:
        bias_head += [f"{n} bias", f"{n} - {ctl}"]
    rvars = sorted({v for r in ranks.values() for v in r})
    rank_head = ["run"] + rvars
    rank_rows = [[n] + [f"{ranks[n][v][0]} of {ranks[n][v][1]}"
                        if v in ranks[n] else "n/a" for v in rvars]
                 for n in metas]
    return {"runs": (run_head, run_rows),
            "bias_head": bias_head,
            "bias": {r: bias_rows(summary, names, r) for r in rb.REGIONS},
            "ranks": (rank_head, rank_rows)}


NOTES = (
    "Bias = run minus observation over the cells where the control, the run "
    "and the observation all carry a value (cos-lat weights); rsutcs/rlutcs "
    "over the observation's cells. References: CERES-EBAF (rsut, rlut, CRE, "
    "clear-sky), GPCP (pr, mm/day), ERA5 (tas, prw), MAC-LWP (lwp, ocean "
    "only), CALIPSO-GOCCP (low_cf: model value from the final checkpoint, one "
    "instant, 700-950 hPa max cloud fraction vs lidar 680-1000 hPa), ESA-CCI "
    "(clt). Observations are multi-year climatologies of the run's calendar "
    "month; a 30-day run against them is weather-noise limited -- read the "
    "run-minus-control column.",
    "CMIP6 rank = 1 + number of CMIP6 AMIP models (r1 member each, same "
    "months) whose global area-weighted RMS bias is smaller than legoESM's, "
    "out of N + 1 (cmip6_ensemble_bias.rank_of); albedo = rsut/rsdt.",
    "Wall time per simulated day = whole-job wall time (start-up and "
    "compilation included) / days.",
)


def markdown(tab, ctl, months, figs, date, clear_label, report=None,
             extra=()):
    out = [MARK_BEGIN,
           f"## Test-run comparison (generated {date} by compare_runs.py; "
           "do not edit by hand)", "",
           f"Control: `{ctl}`; scored calendar month(s) {months} only; "
           f"{clear_label}.", ""]
    if report:
        out += [f"Full report (HTML, all figures): `{report}`", ""]
    out += [f"- {n}" for n in NOTES + tuple(extra)] + [""]
    out += ["### Runs", "", md_table(*tab["runs"]), "",
            "### Global biases", "", md_table(tab["bias_head"],
                                              tab["bias"]["GLOBAL"]), "",
            "<details><summary>Regional biases</summary>", ""]
    for r, rows in tab["bias"].items():
        if r == "GLOBAL":
            continue
        out += [f"**{r}**", "", md_table(tab["bias_head"], rows), ""]
    out += ["</details>", "", "### CMIP6 AMIP ranks (global RMS bias)", "",
            md_table(*tab["ranks"]), "", "### Maps", ""]
    for f in figs:
        out.append(f"- [{pathlib.Path(f).name}]({f})")
    out += ["", MARK_END]
    return "\n".join(out) + "\n"


def insert_section(doc_text, section):
    """Replace the marked section of ``doc_text``, or append it."""
    i, j = doc_text.find(MARK_BEGIN), doc_text.find(MARK_END)
    if (i < 0) != (j < 0) or (i >= 0 and j < i):
        raise SystemExit("FATAL: doc has an unmatched compare_runs marker")
    if i >= 0:
        tail = doc_text[j + len(MARK_END):]
        return doc_text[:i] + section.rstrip("\n") + "\n" + tail.lstrip("\n")
    sep = "" if doc_text.endswith("\n\n") else ("\n" if doc_text.endswith("\n")
                                               else "\n\n")
    return doc_text + sep + section


def html_page(tab, ctl, months, pngs, date, clear_label, extra=()):
    t = pr_._table
    parts = [f"<h1>legoESM AMIP test-run comparison</h1><p>generated {date} "
             f"by compare_runs.py; control {html.escape(ctl)}; months "
             f"{months}; {html.escape(clear_label)}</p>"]
    parts += [f"<p>{html.escape(n)}</p>" for n in NOTES + tuple(extra)]
    parts += ["<h2>Runs</h2>", t(*tab["runs"]),
              "<h2>Biases</h2>"]
    for r, br in tab["bias"].items():
        parts += [f"<h3>{html.escape(r)}</h3>", t(tab["bias_head"], br)]
    parts += ["<h2>CMIP6 AMIP ranks (global RMS bias)</h2>",
              t(*tab["ranks"]), "<h2>Figures</h2>"]
    parts += [pr_._img(p) for p in pngs]
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>AMIP run comparison</title><style>{pr_.CSS}</style>"
            "</head><body>" + "\n".join(parts) + "</body></html>")


# -------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR")
    ap.add_argument("--control", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc", default=None)
    ap.add_argument("--month", type=int, default=None,
                    help="refuse runs whose CMOR months are not exactly [M]")
    ap.add_argument("--mesh", default=ps.DEFAULT_MESH)
    ap.add_argument("--reuse-cmip6", action="store_true",
                    help="use an existing cmip6_rms_<run basename>.csv in "
                         "OUT/cmip6/<NAME>")
    rb.add_clearsky_argument(ap)
    a = ap.parse_args(argv)
    rb.set_clearsky_reference(a.clearsky_reference)
    runs = parse_runs(a.runs)
    if a.control not in runs:
        raise SystemExit(f"FATAL: control {a.control!r} not among --runs")
    runs = {a.control: runs[a.control],
            **{n: r for n, r in runs.items() if n != a.control}}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctl_cfg = _json(runs[a.control], "experiment_config.json")
    metas = {n: run_meta(r, None if n == a.control else ctl_cfg)
             for n, r in runs.items()}
    mesh = ps.load_mesh(a.mesh)
    summary, map_pngs, months, no_lowcf = map_biases(
        runs, a.control, mesh, out / "maps", a.month)
    extra = tuple(f"low_cf for {n}: {why}." for n, why in no_lowcf.items())
    for n, s in clear_biases(runs, a.control).items():
        summary[n].update(s)
    ranks, rank_pngs = {}, []
    for n, r in runs.items():
        csv_path = cmip6_csv(r, out / "cmip6" / n, a.reuse_cmip6)
        ranks[n] = parse_ranks(csv_path)
        p = csv_path.parent / f"cmip6_rms_rank_{pathlib.Path(r).name}.png"
        if p.exists():
            rank_pngs.append(p)
    tab = tables(metas, a.control, summary, ranks)
    date = datetime.date.today().isoformat()
    label = rb.clearsky_label()
    page = html_page(tab, a.control, months, map_pngs + rank_pngs,
                     date, label, extra)
    (out / "report.html").write_text(page)
    (out / "summary.json").write_text(json.dumps(
        {"runs": {n: {k: v for k, v in m.items() if k != "cfg"}
                  for n, m in metas.items()},
         "biases": summary, "ranks": ranks, "months": months,
         "clearsky_ref": label}, indent=1, default=str))
    print(f"  wrote {out / 'report.html'} ({len(page) / 1e6:.1f} MB)")
    if a.doc:
        doc = pathlib.Path(a.doc)
        figs = [pathlib.Path(p).resolve() for p in map_pngs]
        sec = markdown(tab, a.control, months, figs, date, label,
                       report=(out / "report.html").resolve(), extra=extra)
        doc.write_text(insert_section(doc.read_text(), sec))
        print(f"  wrote section into {doc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
