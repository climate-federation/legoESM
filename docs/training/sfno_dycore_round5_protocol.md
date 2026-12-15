# Round 5 registered diagnostic (2026-12-15)

Scope: SLURM CPU, existing pairs/saved scores only. No inference, training,
new dycore integration, GPU pilot, medium-plan edits, production/default edits,
push or PR. This candidate stops for independent Claude + GLM review.

## Questions, measurements and thresholds (registered before measurement)

The revised owner target supersedes persistence as acceptance denominator.
For EVERY channel use the area-weighted population standard deviation of
validation TARGETS pooled over the same 23 base starts as the controlled
round-2 scores, on finite input/target support. This includes spatial and
between-start variance, and defines w even though training input w is zero.
No division by a replaced/floored zero std: undefined channels stay null.
Also export training stats std and persistence ratios as secondary quantities.
Codex proposes this single definition for all channels; Claude/GLM votes pending.
RMSE/spread *100 <1 passes the owner line, <0.1 passes the aspirational line;
>= either line refutes that specific attainment. No aggregate substitutes for
an every-channel verdict. No numerical target is relaxed.

Reuse frozen round-2 shifts epoch41/new_validation scores (N23), with their
historical provenance/coverage limitations. Scores are not rerun or corrected.
Use sorted validation positions 0,7,14,22 (N4) for a bounded reconstruction
sample; compare current-model N23 separately, never claim matched N or a
predictive lower bound. Read existing source metadata to determine availability.

1. Horizontal 3h-change round trip on the saved cube pressure levels:
   map BOTH endpoints cube->Gaussian->cube with existing conservative weights,
   Cartesian-vector wind remapping and MIN_VALID_WEIGHT=0.5. Subtract the
   reconstructed endpoints and compare to their original difference. Report
   per channel area-weighted RMSE, support fraction, %cube persistence and
   %validation spread. Finite support must exist at both endpoints before AND
   after the round trip. Export excluded area. Do not compare unlike masks
   without the support disclosure. This measures a reconstruction residual,
   NOT an irreducible conditional prediction error.
2. Full endpoint native64->pressure13->Gaussian->cube->native64 reconstruction
   where native endpoint fields and geometry allow it. Inverse vertical map:
   linear interpolation in log p with NumPy interp, NaN outside the available
   pressure range (no invented above-top/below-ground data). Native mass
   pressures are derived from stored delp and ptop; height from delz and saved
   surface height. Reuse order4 geographic wind view if feasible, otherwise
   mark native wind reconstruction UNMEASURED rather than substitute D winds.
   Score native reconstruction errors in nearest-log-pressure bins around
   each of the 13 levels, using actual cube area * layer pressure thickness,
   and separately export covered thickness and native target std. This
   native-support statistic has a different support from Gaussian model error;
   label that difference in figure and do not call it a matched skill score.
   Full native 3h-change round trip is UNMEASURED if native input arrays are
   absent: input hashes cannot reconstruct arrays. Never substitute endpoint
   error for an observed change error. Pressure-level horizontal statistic
   above remains available for all fields.
3. Label noise: audit existing settings and input hashes for a true repeat or
   fp32/fp64 paired generation. Same checkpoint inference repeats are NOT label
   repeats. If no pair is available, specification only: future matched input,
   configuration/source identity and native/pressure/remap dtype comparison,
   no launch. fp32 cast spacing is not an observed generation-noise floor.
4. Per 3h step native target dry mass, energy and lid-pV changes from the
   dycore's existing fp64 budget attrs (same instrument as round4). Emulator
   has no native64 state: native emulator dry mass/energy stay UNMEASURED.
   Reuse existing evaluator global-mean ps error and 13-level energy PROXY
   error; label ps as total-column-mass proxy, not dry-air mass. No inference
   or invented native lifting/conservation projection. No conservation pass.

## Instrument checks and provenance

Search/reuse: generator make_sample/pressure_levels/at_pressure/budgets,
remapper build_remap/remap_scalar/remap_wind, conservative inverse weights,
evaluator area_mean/column_energy, round2 content hashes and frozen scores,
round4 CSV/hash/figure helpers. No new equations or model operators.
Tests on CPU SLURM: analytic log-linear inverse interpolation, unsupported
NaN boundaries, nonzero planted sublevel structure lost by the 13-level map,
nonconstant horizontal smoothing control, constant scalar preservation,
wind-vector remap, weighted moments/zero-spread undefined and target-line
classifications. Controls must detect perturbations of nonzero signals.
Record source SHA, script hashes, selected paths/layouts/settings, software,
SLURM receipts and SHA256 of input bytes used and output artifacts. Actual
native fp32 endpoint serialization limits comparisons with fp64 budget attrs;
no fp64-state recovery is claimed. Preserve failures and changes to protocol.

One figure with Okabe–Ito colors, units, sample counts, 1%/0.1% lines;
exact CSV/JSON siblings. Every unmeasured requested quantity remains explicit.
Final figures/results are PROVISIONAL until both independent reviews. No
reviewer execution/vote is fabricated; append a request and STOP.

Pre-measurement clarification: native endpoint reconstruction reprojects the
actual stored fp32 native fields through the shared pressure diagnostic,
rather than treating the saved pressure outputs (made from fp64 state) as an
exact native projection. Export their discrepancy as serialization consistency,
not generation noise. Native target budgets are available as attrs on ALL23
Gaussian stores, so report all23 per-step changes, including E+lid-pV, alongside
N23 emulator proxy aggregates (per-start emulator proxy errors unavailable).
Scan all existing heat-exact raw root metadata for equal input-hash/config
repeat candidates; any duplicate forces explicit paired-label disposition
before a spec-only label-noise conclusion. No pair generation is authorized.
The first pending diagnostic submissions were cancelled before computation
while this inventory/layout clarification was incorporated; preserve receipts.

Control revision BEFORE data analysis (29757617 stopped at pytest, 9 pass/1
fail): the tilted solid-body C12->Gaussian->C12 synthetic u max reconstruction
error was0.0439075451081522, refuting the author's unsupported0.03 accuracy
assertion for a TWO-pass first-order map. This is a retained failed assertion,
not a scientific target-bar pass. Replace that arbitrary synthetic cap with
an actual planted violation: geographic components remapped as scalars in both
directions must have greater analytic solid-body error than the vector path.
Keep nonconstant-loss, constant-preservation, missing-support, log-linear,
weighted-spread and duplicate-identity controls. Owner1%/0.1% lines unchanged.
The failed run did not proceed to any data measurement. Its CPU reservation
was reduced while queued from64 to32 GiB and40 to20 min for backfill; retain
those orchestration changes and the original submission file.

Availability amendment BEFORE repeat-value measurement: committed inventory
CPU29757841 found789 raw metadata records and8 same-IC/config candidate pairs:
two dates(1958-08-06T12,1978-11-19T12) at each of four shifts, each present in
original and valyears stores. Matching input SHA/config/source commits and
different recorded execution times support a repeated-generation comparison;
legacy stores lack independent job/device/software identities. Do not equate
these repeats with an isolated fp32-vs-fp64 generation experiment.

Measure ALL8 existing Gaussian-label pairs, identical input labels/support,
per channel area-weighted RMSE and maximum absolute target difference, pooled
RMSE and %base-validation target spread. Require equal native input hashes,
source/config/time/step and grid/channel identity, distinct paths, fp32 stored
labels; record distinct execution receipts and full-byte pre/post pins.
Planted nonzero label error must register; changing inputs or support refuses
the comparison. No division by sqrt2 or population noise/precision-causality
claim. The mixed-precision experiment remains spec-only if unavailable.

CPU29757822:10 controls passed27.86s; N23 spread pass completed, then cancelled
at the serial overlap build before native measurements. Existing factory
repeated spherical quadrature in both directions. Factor its unchanged
assemblers into a public paired factory using ONE overlap; require array-exact
equality with BOTH existing factories, including inverse fallback isolation.
No physical constant, weighting, quadrature order, fallback, default or
application operator changes. The final job uses the original40min reservation
(32GiB); the earlier20min backfill reduction is not a scientific/test bar.
All final values will be refreshed on that committed candidate. The original
polar test also retained an obsolete zero-v expectation after switching to a
tilted rotation; the revised control compares both actual analytic components.

Pre-final-run factory gate: compare the paired builder to the independently
loaded, frozen6dc143ea53 factory source (not just to refactored wrappers).
C12/Gaussian nmax2/nsub1 must contain actually uncovered cube cells and exercise
the inverse-only fallback; C12/nmax10/nsub6 exercises production quadrature.
Require ARRAY-EXACT equality of both weights/indices/layouts with that frozen
source. A1% perturbation of nonzero inverse weights must make the equality
check fail. This is a mutation control, not a relaxed accuracy threshold.

Refusal disposition BEFORE final repeat-value export: CPU29758167 passed12
tests29.88s and frozen-factory checks, then refused candidate4 (+2 K) because
its Gaussian input arrays differ despite equal recorded native input hashes.
Candidates0–3 had passed that identity check; no pooled repeat result or
native reconstruction was exported. Do NOT relax the exact-input/support gate.
Evaluate all8 candidates, record input RMSE/max/mask differences per channel,
qualify only exact-interface-input/equal-target-support pairs for the pooled
repeat statistic, and export other target discrepancies as UNCONTROLLED
INPUT/SUPPORT diagnostics. Report candidate/qualified/refused counts and
individual identities; no inference to other starts/shifts or a population
noise floor. The planted mismatch-refusal unit test remains unchanged. This
is an availability/comparability disposition, not error-based selection.

Native arithmetic correction BEFORE reliance:29758309 finished and exported
candidate artifacts, now quarantined in `superseded_29758309/`. Source review
found the host column extractor retained native T/w/q float32, so native
second moments squared float32 values before float64 accumulation (and the
shared pressure interpolation could subtract native values in float32).
Promote ALL native column fields to float64 immediately on extraction; assert
field/coordinate dtypes before projection/reduction. Add a direct C12/L64
stored-fp32 fixture exercising the real native column view and dtype guard,
with a nonzero native-temperature square that differs in float32 arithmetic.
Do not treat set_policy alone as promotion of NumPy arrays. Recompute final
results on this committed correction; old curves/tables are superseded, not
fp64 evidence. No owner line or physical model changed. Figure captions also
state retained oracle pressure coordinates and the six/eight repeat scope.
