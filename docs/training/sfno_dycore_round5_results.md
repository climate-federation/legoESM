# Round 5 — existing-data CPU interface diagnostics (provisional)

This is a review candidate, not an irreducible prediction-error floor or a
conservation certification. The revised owner target is RMSE <1% of each
field's spread, ideally0.1%, for every variable/level. Persistence percentages
are secondary, retained to answer the original diagnostic question.

## Measurement definitions and availability

The candidate common normalizer is the float64 area-weighted population std
of TARGETS over the same 23 base validation starts as the controlled round2
shifts epoch41 scores, on finite input/target support. It includes spatial,
orographic and between-start variance. This single definition includes w,
whose training-input std is0; training-input std is exported separately.
No substituted/floored std is used. Codex recommends this definition; Claude
and GLM votes remain PENDING. It differs from the training-input normalizer
behind the owner's illustrative numbers. Existing saved RMSE is unchanged,
including its legacy reduction/coverage and historical-provenance limitations.

Reconstruction uses validation positions0,7,14,22, four chronological quartile
starts:1958-02-02T06,1978-03-17T12,1998-06-30T12,2018-12-14T06. They are a
bounded diagnostic sample, not a population skill estimate or matched-N model
comparison. No inference, integration, training or GPU work was performed.

- **Horizontal change reconstruction:** map both saved pressure-level cube
  endpoints to Gaussian384x768 and back, subtract endpoints, compare with the
  original3h change. Existing conservative quadrature and Cartesian wind
  remapping operate in fp64; existing saved endpoints are fp32. CSV records
  physical RMSE, %persistence on the SAME retained support, %base-validation
  spread, global scored area and retained original support. This diagnostic
  map omits an intermediate fp32 cast; serialization/repeat evidence is
  separate. The original source remapper's half-valid-weight rule is reused.
- **Native-column endpoint reconstruction:** actual saved native fp32 endpoint
  fields -> shared13-pressure-level diagnostic -> Gaussian -> cube ->64 native
  column levels, linear in log p without extrapolation. Height is the native
  layer-interface-mean height; winds use the shared order4 geographic column
  view. Errors are binned about the 13 pressures with area*actual layer-dp
  weighting. The CSV includes retained thickness and native-bin std as well
  as the common Gaussian-channel denominator used in the figure.
- The inverse retains the ORIGINAL native pressure coordinates as auxiliary
  information. It does not reconstruct the64 layer masses, full staggered
  D-grid winds or native prognostic geometry from 13 levels. Native-bin support
  differs from the Gaussian model score. Neither this endpoint statistic nor
  the horizontal change residual is a proved conditional prediction-error
  lower bound. No claim that a13-level predictor cannot beat these residuals.
- **Full native 3 h change reconstruction remains UNMEASURED:** native input
  arrays were not saved (only their fp64 hash). The endpoint statistic is not
  substituted for the missing native-change statistic. No ERA5 IC rebuild or
  new pair generation was performed under this existing-stores diagnostic.

## Results and exact figures

The every-channel 1% target is NOT met under the proposed denominator: ps is
1.0705074840250484%; the maximum is w50 at 91.17767267074383%. Examples below
are percentages, not matched-support skill bounds. The endpoint-bin column
uses different spatial/vertical support and N from the model column.

| Channel | Model / spread, N23 (%) | Horizontal change / spread, N4 (%) | Horizontal change / persistence, N4 (%) | Native endpoint bin / Gaussian spread, N4 (%) |
|---|---:|---:|---:|---:|
|ps|1.0705|0.1856|7.0717|not reported|
|z500|2.1429|0.4692|7.9477|3.4830 (proxy)|
|t500|4.1746|0.4978|6.8665|2.8697|
|u850|17.2992|2.5078|10.1954|11.4219|
|v500|19.3521|2.0959|6.4994|8.6703|
|w500|74.1246|10.5688|10.3211|20.2832|
|q300|26.3241|4.8893|13.3528|31.7054|

Post-hoc methodological clarification (no new statistic): for z, the inverse
point interpolant evaluated at native arithmetic mid-pressure estimates the
native interface-mean height. Its residual therefore includes point/mean
quadrature-convention error. Interpret the native z curve as a geometry-decoder
proxy, not a clean height-information-loss estimate; the pressure-level
horizontal z-change statistic compares the same pressure-point representation.

For w500, the proposed target spread is 0.02024746115857142 m/s, versus
training-input std 0; the saved model RMSE is 0.01500834551225477 m/s. Native
endpoint z500 and w500 reconstruction RMSE are 9.68138444390328 m and
0.004106840867263928 m/s, respectively. Their retained thickness fractions
are0.9983377700364697 and0.9982775571245008. Boundary-bin and below-ground
support losses remain explicit in every native CSV row; they are not assigned
zero error or extrapolated. All 79 model/horizontal channels and78 native
column pressure bins, including the other levels, are exported.

Primary figure: `/scratch/b/b381103/duo_era5_pairs/handoff/round5/interface_floor.png`
(and PDF). It separates N23 model, N4 reconstruction and qualified stored-label
repeat disagreement, with 1%/0.1% lines. Exact per-channel tables are
`current_error.csv`, `horizontal_change_roundtrip.csv`,
`native_endpoint_roundtrip.csv` and `repeat_labels.csv` in the same directory.
The figure uses Okabe–Ito colors; physical units appear in CSV and budget axes.

## Existing repeat labels: availability and provenance

The committed inventory read789 existing heat-exact raw store metadata records.
Eight same-native-input-hash/config groups occur on two dates at four shifts,
original vs valyears stores. Six also have exactly equal Gaussian input arrays
and equal target support; two (positive shifts on1958-08-06T12) are refused
from the same-input repeat pool. They are not dropped silently: all candidate
input RMSE/max/mask differences and descriptive uncontrolled target differences
are exported. Qualification is based on comparability, never target error.

Matching recorded native IC SHA/config/source commits and distinct recorded
execution times support repeated-generation interpretation, but legacy stores
lack job/device/software identities. These are nominal-fp64 generation/remap
repeats after fp32 label storage, not a controlled fp32-vs-fp64 experiment.

Across the SIX qualified pairs, all 79 channels have paired RMSE 0 and maximum
absolute difference 0 on scored cells at stored precision. This is a finite
observation, not a population noise bound, proof of no quantization bias, or
an isolated fp32-noise estimate. The two refused positive-shift1958 cases are
kept as uncontrolled comparisons; their input/target differences are not put
through a gate with substituted inputs and are not pooled with the six.

Exact evidence: `label_inventory.json`, `repeat_label_summary.json`,
`repeat_label_pairs.csv`, `repeat_input_differences.csv`,
`repeat_label_input_identity.json`. All 16 candidate Gaussian stores and raw
root metadata/static grids are pinned before/after repeat measurement.

### Unlaunched mixed-precision noise specification

A true precision comparison needs matching source/configuration, certified
initial-state identity (separate initial-cast error), grid/static identities,
season/clock, step counts, NH heat-return/default settings and full software/
device receipts. Existing metadata does not supply a mixed-precision pair.
A later reviewed experiment would retain native and projected outputs BEFORE
fp32 serialization, score per-channel generation difference separately from
cast/remap difference, normalize by the frozen spread and persistence with
explicit common support, and record native dycore dry-mass/energy/lid budgets
for each arm. Replicate identical arms to distinguish repeat variability.
No sqrt2 noise estimator, quantization-spacing-as-noise claim, numerical noise
floor, sample-count/launch/default choice or permission to launch is adopted.

## Native target budgets and emulator proxies

All 23 matched target pairs contain the dycore's existing fp64 budget attrs.
Export per 3 h step dry mass, vapour, native energy, lid-pV, E+lid-pV, internal/
kinetic energy and AAM changes, with original endpoints. These are stored
instrument receipts, not budgets recomputed to fp64 accuracy from fp32 native
snapshots. No source/torque/upstream-KE closure or roundoff verdict is inferred.

For 1958-02-02T06, native dry-mass change is 0 kg; native energy change is
-1.3989143096181391e18 J, lid-pV change+5.186275366390989e16 J, and E+lid-pV
change-1.3470515559745454e18 J. All 23 signed changes and original endpoints
are exported; the nonzero energy changes are not relabelled roundoff closure.

Saved emulator vs target N23 proxy errors: global-mean ps error mean
1.6876243201216583 Pa, max absolute 6.888786486119706 Pa;13-level energy PROXY
error mean -1.811614751649828 W/m2, max absolute 8.01461184892344 W/m2. These
proxy differences are not native conserved-energy or dry-air-mass drifts.

`native_target_budgets.json`; figure `target_budgets.png`/`.pdf` (N23). The
emulator has no native64 output, so its native dry mass and native total energy
changes remain UNMEASURED. Reuse the saved evaluator's N23 global-mean ps error
as a TOTAL-COLUMN-MASS PROXY, and13-level pressure-integral energy PROXY error
in W/m2. Those aggregate errors compare predictions with targets, not native
per-start conserved totals. Per-start emulator proxy errors/predictions are not
saved; do not manufacture a matched native budget or silently lift a13-level
prediction. `conservation_pass=False`. Round4's physical-budget launch HOLD
is unchanged; no hard conservation projection or medium plan was implemented.

## Instrument controls, source and receipts

Registered before measurement and amended before the affected comparisons:
`sfno_dycore_round5_protocol.md`. Probe: `scripts/validate/sfno_round5_controls.py`.
Unit controls: `tests/unit/test_sfno_round5_controls.py`, plus existing remapper
unit tests. No production dycore, model, loss, optimizer, benchmark or defaults
changed. The sole shared-library change factors unchanged directional weight
assemblers into a paired factory using ONE expensive overlap quadrature.

Independent frozen6dc143ea53 factory source SHA256:
`aaf3c223bb254212f19d5d3030b36e337b3ea14989b323231d7ccdfc2d27134c`.
Array-exact comparison of weights/indices/layouts passes for both directions:
C12/nmax2/nsub1 has800 actually uncovered cube cells and exercises inverse-only
fallback; C12/nmax10/nsub6 has none. A1% perturbation of nonzero inverse weights
is rejected in each case. This compares independently loaded pre-refactor
code, rather than only wrappers sharing the new assembler. `factory_equivalence.json`
and `frozen_regrid_6dc143ea53.py` retain the receipts/reference source.

Other controls: weighted/nonconstant/zero-spread support; log-linear inverse,
NaN boundary and nonzero sublevel structure loss; constant and nonconstant
horizontal fields, polar Cartesian vectors vs an actual wrong scalar remap;
duplicate metadata identity and nonzero paired-label perturbation, changed
input and target-mask refusal. Scientific1%/0.1% lines never changed.

Final numerical source 581cdec4a85dc787b0a69494301c708c27e0bde1:
CPU29759220 COMPLETED0:0,35:25;13 tests passed in 59.87 s, independent frozen
factory controls passed, all four endpoints reconstructed, full-byte post
checks and both PNG/PDF figures completed. Python3.14.6, NumPy2.4.4,
JAX0.10.0, xarray2026.4.0; deviceCpuDevice0; runtime native-field dtype guard
passed. As-run probe SHA2564e70694350d125814db8f2ce40bfd1e7ca5e68975e49ad84727a52c58d923fb5.

CPU29757468: metadata inspection COMPLETED9s. CPU29757841: committed label
inventory COMPLETED39s. `slurm_receipts.txt` retains all jobs' states, exits,
wall times and available MaxRSS, including failures and cancellations.
Read-only postflight source51e239d96b: CPU29760425 COMPLETED0:0,15s.
Source/asset digests match; all4 raw/Gaussian native IC/config/time/budget
identities match, all79 exported model RMSE rows equal frozen scores, and
nonzero IC-hash/RMSE mutations are refused. `postflight.json` records these
wiring checks, not a new inference result or independent physics-budget test.
Its queued reservation was reduced from5min/4GiB to2min/2GiB for backfill;
there was no timeout or scientific threshold change.

Preserved failures/changes:
-29757617:9 passed/1 failed36.33s, BEFORE data analysis. Coarse two-pass tilted
 wind error0.0439075451081522 refuted an unsupported0.03 synthetic accuracy
 cap; a stale zero-v assertion was also removed. Preserve the failure; replace
 the cap with a real planted scalar-wind violation, not a relaxed accuracy bar.
-29757822:10 passed in 27.86 s; N23 spread completed; cancelled at the redundant
 serial weight build before native measurements. No result from it is final.
-29758167:12 passed in 29.88 s and frozen factory controls; refused candidate4's
 changed interface inputs before reconstruction. The gate remains intact;
 the final candidate records eligibility and uncontrolled differences.
-29758309:12 passed in 30.51 s, completed30:35 but outputs are SUPERSEDED under
 `superseded_29758309/`. Host T/w/q were still float32 before native second
 moments/pressure interpolation. Source581cdec4a8 promotes immediately,
 asserts all native fields/coordinates float64 and adds a real C12L64 column-
 view dtype control with a nonzero float32-vs-float64 temperature square.
 The fresh29759220 run supplies every final numerical claim above.
-29757559/29757579/29757585: cancelled while pending, zero runtime, during
 pre-measurement layout/availability clarification. Only this task's jobs were
 changed. Original40min/64GiB reservation was reduced for backfill; final
 requested40min/32GiB is orchestration, not a numerical/test-bar change.

All measurements, tests and figures used SLURM CPU. Full-byte base Gaussian
R2 pins checked before use and again after reconstruction; native N4 and
repeat-label bytes checked before/after their measurement. Static/statistics/
score/manifest identities are retained. Software/source/SLURM identity:
`software.json`; output hashes:`artifact_sha256.json`; source metadata/layouts:
`source_inventory.json`, `input_identity.json`. `serialization_consistency.csv`
separates reprojection of saved fp32 native states from saved fp32 labels
originally projected from the live state; it is not isolated generation noise.

Both final PNGs were visually inspected: units, pressure axes, sample counts,
zero-repeat annotations, oracle-coordinate limitation and proxy/UNMEASURED
labels are legible. Exported ps/t500 model RMSE and native target budget rows
are checked against independent frozen/raw receipts in the postflight audit. Independent Claude + GLM review and
spread/inverse/support detail votes remain PENDING; no automatic dual-review
gate exists. No push, PR, launch, native64 medium-spec rewrite or notifications.
