"""Read energy_eval.json with physical tracer diagnostics, without another forecast.

Usage: python oceanbench_tracer_report.py PATH [PATH ...] [--metric mae|rmse|bias]
Old receipts retain their energy scores and explicitly report UNMEASURED tracers.
Definitions: docs/ocean/experiments/oceanbench_tracer_report_prereg.md.
"""
import argparse
import json
import math
from pathlib import Path

REGIONS = ("volume", "surface", "coastal_volume", "coastal_surface")
METRICS = ("mae", "rmse", "bias")
SEAM = "2020-12-29"


def tracer_summary(row):
    """Mean of daily statistics and last scored day, never errors of mean fields."""
    if "tracer_errors_daily" not in row:
        return None
    days = len(row["deterministic_daily"])
    if days == 0:
        raise ValueError("empty deterministic window")
    out = {}
    for field in ("T", "S"):
        out[field] = {}
        for region in REGIONS:
            raw = row["tracer_errors_daily"][field][region]
            if any(len(raw[k]) != days for k in (*METRICS, "weight")):
                raise ValueError("tracer diagnostic day count differs from score")
            if any(not math.isfinite(w) or w < 0 for w in raw["weight"]):
                raise ValueError("invalid tracer weights")
            values = {}
            for metric in METRICS:
                series = raw[metric]
                if any(w > 0 and not math.isfinite(v)
                       for w, v in zip(raw["weight"], series)):
                    raise ValueError("nonfinite measured tracer error")
                if metric != "bias" and any(w > 0 and v < 0
                                           for w, v in zip(raw["weight"], series)):
                    raise ValueError("negative absolute tracer error")
                values[metric] = dict(
                    daily_mean=(sum(series) / days if all(w > 0 for w in raw["weight"]) else None),
                    last_day=(series[-1] if raw["weight"][-1] > 0 else None))
            out[field][region] = values
    return out


def summarize(path):
    """Validate the receipt; an unfinished score never produces a campaign mean."""
    path = Path(path)
    if path.is_dir():
        path = path / "energy_eval.json"
    receipt = json.loads(path.read_text())
    rows = receipt["per_date"]
    dates = receipt["protocol"]["dates"]
    if [r["date"] for r in rows] != dates or len(set(dates)) != len(dates):
        raise ValueError("receipt dates differ from protocol or contain duplicates")
    definition = receipt.get("tracer_coastal_definition")
    if any("tracer_errors_daily" in row for row in rows) and (
            not isinstance(definition, str) or not definition.strip()):
        raise ValueError("measured tracer receipt lacks coastal definition")
    days = receipt["protocol"]["deterministic_days"]
    out = dict(path=str(path.resolve()), source=receipt["protocol"].get("source"),
               coastal_definition=definition, status=receipt["status"], n_expected=len(rows), last_day=days, per_date=[])
    for row in rows:
        if row["status"] != "COMPLETE":
            out["per_date"].append(dict(date=row["date"], status=row["status"]))
            continue
        if len(row["deterministic_daily"]) != days:
            raise ValueError("deterministic window differs from protocol")
        if not row["all_fields_finite"] or any(not math.isfinite(row[k])
                for k in ("energy_loss", "deterministic_loss")):
            raise ValueError("nonfinite or failed scoring date")
        out["per_date"].append(dict(date=row["date"], status="COMPLETE",
            energy=row["energy_loss"], deterministic=row["deterministic_loss"],
            tracers=tracer_summary(row),
            tracer_weights=({f: {region: row["tracer_errors_daily"][f][region]["weight"]
                for region in REGIONS} for f in ("T", "S")}
                if "tracer_errors_daily" in row else None)))
    complete = bool(rows) and all(r["status"] == "COMPLETE" for r in rows)
    if receipt["status"] == "COMPLETE" and not complete:
        raise ValueError("COMPLETE receipt has missing dates")
    out["summaries"] = {}
    if receipt["status"] != "COMPLETE" or not complete:
        out["status"] = "UNMEASURED"
        return out
    for label, selected in (("all_dates", out["per_date"]),
                            ("without_2020-12-29", [r for r in out["per_date"] if r["date"] != SEAM])):
        if not selected or (label != "all_dates" and len(selected) == len(rows)):
            continue
        mean = lambda key: sum(r[key] for r in selected) / len(selected)
        energy = mean("energy")
        if label == "all_dates" and not math.isclose(energy, receipt["energy_mean"], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("energy mean differs from per-date scores")
        tracers = None
        if all(r["tracers"] is not None for r in selected):
            tracers = {}
            for f in ("T", "S"):
                tracers[f] = {}
                for region in REGIONS:
                    tracers[f][region] = {}
                    for metric in METRICS:
                        tracers[f][region][metric] = {}
                        for window in ("daily_mean", "last_day"):
                            values = [r["tracers"][f][region][metric][window] for r in selected]
                            tracers[f][region][metric][window] = (sum(values) / len(values)
                                if all(v is not None for v in values) else None)
        out["summaries"][label] = dict(n=len(selected), energy=energy,
                                      deterministic=mean("deterministic"), tracers=tracers)
    return out


def paired_difference(baseline, candidate):
    """Candidate minus baseline, paired by date with identical region weights."""
    if baseline["coastal_definition"] != candidate["coastal_definition"]:
        raise ValueError("paired receipts have different coastal definitions")
    if (baseline["last_day"] != candidate["last_day"] or
            [r["date"] for r in baseline["per_date"]] !=
            [r["date"] for r in candidate["per_date"]]):
        raise ValueError("paired receipts have different dates or day windows")
    rows = []
    for before, after in zip(baseline["per_date"], candidate["per_date"]):
        if before["status"] != "COMPLETE" or after["status"] != "COMPLETE":
            rows.append(dict(date=before["date"], status="UNMEASURED"))
            continue
        if before["tracer_weights"] != after["tracer_weights"]:
            raise ValueError(f'paired region weights differ on {before["date"]}')
        tracers = None
        if before["tracers"] is not None and after["tracers"] is not None:
            tracers = {f: {region: {metric: {window:
                (after["tracers"][f][region][metric][window] -
                 before["tracers"][f][region][metric][window]
                 if after["tracers"][f][region][metric][window] is not None and
                    before["tracers"][f][region][metric][window] is not None else None)
                for window in ("daily_mean", "last_day")} for metric in METRICS}
                for region in REGIONS} for f in ("T", "S")}
        rows.append(dict(date=before["date"], status="COMPLETE",
            energy=after["energy"] - before["energy"],
            deterministic=after["deterministic"] - before["deterministic"], tracers=tracers))
    return dict(baseline=baseline["path"], candidate=candidate["path"], per_date=rows)


def format_row(label, row, metric, window):
    values = [label, f'{row["energy"]:.6g}', f'{row["deterministic"]:.6g}']
    for f in ("T", "S"):
        for region in REGIONS:
            value = None if row["tracers"] is None else row["tracers"][f][region][metric][window]
            values.append("UNMEASURED" if value is None else f"{value:.6g}")
    return " | ".join(values)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--metric", choices=METRICS, default="mae")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    reports = [summarize(path) for path in args.paths]
    for report in reports[1:]:
        report["paired_difference"] = paired_difference(reports[0], report)
    for report in reports:
        print(f'\n{report["path"]} status={report["status"]} source={report["source"]}')
        print(f'{args.metric.upper()}: T [K], S [psu]; volume: area x partial thickness; '
              f'surface: area; coastal definition: {report["coastal_definition"] or "UNMEASURED"}.')
        print(f'Tracers: day {report["last_day"]}. Energy: ten-day statistical score; '
              'deterministic: mean six-day normalized loss (unchanged).')
        header = ["date / summary", "energy", "deterministic"] + [
            f"{f} {region}" for f in ("T", "S") for region in REGIONS]
        print(" | ".join(header))
        for row in report["per_date"]:
            print(format_row(row["date"], row, args.metric, "last_day")
                  if row["status"] == "COMPLETE" else f'{row["date"]} | UNMEASURED')
        print('Campaign summaries are means over dates of per-date statistics; '
              'RMSE is mean of per-date RMS, not period RMS. '
              'daily_mean also averages the daily statistics within each date.')
        for label, row in report["summaries"].items():
            print(format_row(f'{label} n={row["n"]} last_day', row, args.metric, "last_day"))
            print(format_row(f'{label} n={row["n"]} daily_mean', row, args.metric, "daily_mean"))
        if not report["summaries"]:
            print("Campaign means: UNMEASURED (scoring incomplete)")
        if "paired_difference" in report:
            print(f'Paired differences: candidate minus {reports[0]["path"]}; '
                  f'tracers: day {report["last_day"]}; measured region weights checked on '
                  'paired complete dates; historical weights UNMEASURED.')
            print(" | ".join(header))
            for row in report["paired_difference"]["per_date"]:
                print(format_row(row["date"], row, args.metric, "last_day")
                      if row["status"] == "COMPLETE" else f'{row["date"]} | UNMEASURED')
    if args.json_out:
        args.json_out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    print("TRACER_REPORT_DONE")


if __name__ == "__main__":
    main()
