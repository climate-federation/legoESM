# Tracer companion report — 2026-12-31, before implementation or evaluation

Purpose: show physical tracer errors beside the unchanged OceanBench energy score.
No loss, dates, weights, parameters, defaults, data sources or forecasts change.

Read energy_eval.json first: current receipts contain deterministic_daily/loss,
energy_terms/loss and finiteness, but no T/S error statistics. They cannot resolve
surface or coastal errors. Historical receipts must print UNMEASURED for these;
never infer per-date errors from the date-mean eval_fields.npz.

Instrument: in the existing deterministic scoring scan, accumulate per-day T/S
MAE, RMS and signed bias against the same ORAS5 targets and valid IC/target masks.
Volume weights reuse the loss's area x partial-cell thickness. Surface weights
use grid area only at level zero. Coastal cells are wet cells at each level
incident to at least one closed model face (land, bottom topography or explicit
face wall); use volume weights, plus a separate coastal surface area statistic.
No response-dependent selection such as |repaired-old| > 0.05 is allowed.
No global-mean removal for T/S. T errors in K, S in psu (the scoring field units).
Report mean over dates of daily error statistics, and day 6 separately; RMS is
computed per date/day before averaging, never from time-mean fields. Empty
regions are UNMEASURED; nonfinite measured values or incomplete dates must never
produce a complete report. Retain the agreed 32 dates; also print a separately
labelled summary excluding the known 2020-12-29 data seam.

Controls before using the report: unequal thickness and area with hand-computed
MAE/RMS/bias; surface immune to a changed deep error; coastal mask responds to a
closed interior face; positive-weight NaN propagates; excluded NaN has no effect;
empty-region returns NaN; reader rejects missing/partial/nonfinite or mismatched
receipts, and reproduces synthetic known answers and the existing energy score.
These are instrument checks, not a scientific acceptance verdict.

Final science and gradient gates remain exactly those in prereg.txt and brief.md.
