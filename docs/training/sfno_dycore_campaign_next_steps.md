# SFNO dycore handoff: review plan, 2026-12-15

Status: **PROPOSED / UNREVIEWED**. Codex leads; Claude and GLM review.
Owner brief: `/scratch/b/b381103/duo_era5_pairs/handoff/brief.md`.
No generation, new inference code, medium training, or benchmark launch is
authorized by this plan. No production default is changed.

## Step 1: saved-checkpoint comparison and its boundary

Reuse `scripts/validate/evaluate_sfno_dycore_emulator.py`'s existing scores,
without recalculating, renormalizing, or rounding their RMSE. The companion
`scripts/plot/compare_sfno_dycore_emulators.py` writes a provisional figure,
physical-unit channel table, and source-hashed audit. Launch the plotter and
its tests on a SLURM CPU allocation, never the login node.

Inputs under `/work/bb1596/b381103/duo_era5_pairs/emu_runs`:

| Field | small_gauss384_single | small_gauss384_single_shifts |
|---|---|---|
| Checkpoint recorded in all five scores | epoch_0059.eqx (59) | epoch_0041.eqx (41) |
| Evaluation directory | eval | eval_interim/epoch_0039 |
| Training entries in run.json | 450 | 638 |
| Validation entries in run.json | 23 base starts | 31 base + shifted starts |
| Extra training directories | none | dTm4, dTm2, dTp2, dTp4 |
| Normalization hash | ab95012c9d6de52e316f0aaf95dcef5bb20fed9e8bf8b7b1a3fa0577f3fd8b82 | 27d3eee815ee862ef792911640944ad8cd2ab2f91e1b622b971e70484de1bf92 |

Evidence: each run's `run.json`, and each evaluation's `scores.json` (paths
and hashes recorded by the plotter). The directory label epoch_0039 is not
the checkpoint epoch. The training sample count and normalization differ as
well as duration, so even identical evaluation support establishes only a
saved-model comparison, never a causal estimate of augmentation's effect.

**Do not compare the existing `new_validation` scores.** The evaluator selects
`run["validation"]`, including extra-directory entries; `data` in scores only
names the base directory. Identical `data` fields do not establish identical
samples. No-shift has 23 entries; shifts has 31. See
`scripts/validate/evaluate_sfno_dycore_emulator.py:116` and
`scripts/run/train_sfno_dycore_emulator.py:260`.

The four `val_dT{m4,m2,p2,p4}` sets each record 23 samples in both runs,
identical data paths, persistence RMSE, coverage, inference precision, and
transform environment. Reconstruct their store lists and verify exact
agreement before plotting; mismatches withhold that entire set. Legacy scores
lack sample hashes and source SHA, so historical content identity remains
unverified even where current listings agree. No held-out test years are read.

To finish the unshifted panel after review: score both pinned checkpoints on
the same 23 base-validation stores from the no-shift run manifest. Recommended
minimal route: an immutable held-out directory view used with the existing
`--split all --data` interface. Review the view, source hashes and checkpoint
pinning first; do not mutate a training run's `run.json` or select checkpoints
by the best score per shift. If reviewers require evaluator changes, request
explicit checkpoint and sample-manifest options and per-artifact hashes, then
review that patch before GPU use.

Coverage above one is unresolved: the current evaluator takes `lat_w` directly
from an inference-precision grid, sums a broadcast masked weight array, and
divides by `N * lat_w.sum() * n_lon` (lines 120–144). Neither scores nor
figures correct or clamp this field. Before relying on the instrument, a CPU
control must reproduce this reduction on full and partial nonzero masks using
the actual single-precision weights, compare with float64 accumulation, and
check constant-field RMSE and full-support coverage against known answers.
Report accumulation versus denominator effects separately. Review the claim
and proposed fix before changing reductions; fresh pinned scores may then be
needed. Coverage equality alone is not instrument validation.

## Step 2: branch review request, then PR only after review

Review the complete local branch from merge-base with recorded
`origin/main = 05fafd0f05cee453c43fe8093599d1b3cb3c46cb` through the final
session commit, including inherited physics changes. At handoff the branch
has 83 commits beyond this local reference; its original diff spans 46 files.
This reference has not been fetched and is not asserted to be live main.

Claude and GLM each return APPROVE/HOLD, findings with file:line and explicit
votes on requested details. Record each disposition; unresolved HOLD blocks
the PR and reliance on numbers. Use the external `review_requests.md` as the
queue. No PR creation, push, merge, or branch-history rewrite in this turn.
Before a later PR, query the live base and open fp32 conservation PRs, inspect
reviews and defaults, and request review of any resulting integration diff.
After both approvals the owner authorizes publishing this branch. Mark the
eventual PR COMPLETE only when its whole finished unit is present; never add
tail work to the published PR branch.

## Step 3: proposed 10,000-start campaign and medium model

### Fixed owner direction

FV3 duo cube, nonhydrostatic, physics off, 3 h targets, C192, 64 levels,
energy heat-return closure explicitly selected. Remap to Gaussian 384x768,
13 WeatherBench levels. Deterministic medium SFNO: width 256, 8 blocks.
Keep uniform temperature shifts −4, −2, +2, +4 K in training, 50 starts
per shift, fixed RH and surface pressure, hydrostatic initial heights.

The existing generator settings identify `eta=fv3_l64_gfs`, `dt=150 s`,
`k_split=1`, `n_split=8`, terrain filter iterations 4, `d_con=1`,
`d_con_nh_closure=energy`, and pressure levels
50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000 hPa.
Source: `c192_l64_3h_heat_exact/settings.json`; verify these against resolved
configuration and approved fp32 fixes before freezing the generation manifest.
The generator is currently double precision and stores sample fields in
float32 (`generate_fv3_duo_era5_pairs.py:80`); training/inference precision
does not change that storage limitation.

### Date selection for review, not adoption

Recommend keeping the existing ERA5 source and year split: validation
1958/1978/1998/2018, test 1959/1979/1999/2020, training in the other years
of 1940–2023. Preserve the existing 23 base-validation starts and their four
shifted validation counterparts; freeze test manifests separately, never use
test results for checkpoint choice. The existing constant-stride scheduler
can generate candidate dates but does not itself enforce exact stratified
counts. Do not silently add an unreviewed sampler.

Owner decision required: does “~10,000” mean 10,000 training base starts or
10,000 total starts including validation, test and augmentation? Recommend
10,000 unshifted training starts plus separately counted 200 shifted training
starts and frozen evaluation sets. This is a proposal, not authorization.

With 76 training years, 10,000 starts average about 2.8 days apart. The
previous 1482 h (61.75 day) spacing cannot supply 10,000 across this interval.
Recommend season/year/hour-balanced deterministic selection on the existing
hourly analysis lattice with minimum 48 h separation, subject to owner approval
of what “large gaps / decorrelated” means here. Minimum spacing does **not**
prove independence. Before approval, publish a candidate date manifest,
counts by season/year/hour, minimum and distribution of gaps, missing-source
audit, and a decorrelation diagnostic defined with reviewers. Keep all shifts
of a start in its original split; no near-duplicate date across splits near
year boundaries. Review boundary exclusion width before finalizing dates.
Do not silently remove training shifts because the existing runs have only
47 training starts per shift: “50 starts per shift” must mean 50 genuinely
training-year starts under the proposed manifest.

### Resource budget: planning estimates, not measured medium throughput

Existing generation log
`/scratch/b/b381103/duo_era5_pairs/duo_pairs_t0-29707378_0.out`
reports 1021.2 s for its first sample and 209.2 / 211.3 / 208.5 s for the next
three. Its committed instrument is `generate_fv3_duo_era5_pairs.py`.
Steady 210 s/sample is a planning anchor, not a population estimate.

| Stage | Planning calculation | GPU-hours, excluding queue |
|---|---|---|
| 10,000 base samples | 10,000 × 210 / 3600 | about 583 |
| 200 shifted training starts, if regenerated | 200 × 210 / 3600 | about 12 |
| Compilation / cold ERA5 IO | about 812 s extra per cold generation shard in this log | about 0.23 per shard, variable |
| Remapping | existing remapper, measured pilot required | unmeasured; add separately |
| Medium epoch, crude scaling only | 965 s × (10,200 / 638) × 8 / 3600 | about 34 per epoch |
| Example 42-epoch training budget | 42 × 34 | about 1,440 |

The last two rows are explicitly **unvalidated capacity estimates**. Width
squared × block count gives factor 8 over the small network, but spectral
transforms, validation, IO, and memory do not all scale that way. Source of
965 s is the last existing shifts epoch in
`emu_runs/small_gauss384_single_shifts/metrics.jsonl`; it includes validation.
This is not approval for 42 medium epochs. Optimizer settings, epoch budget,
checkpoint rule, training precision and batch size need review/owner approval.

**Launch blocker:** the crude 34 h/epoch estimate exceeds the current GPU
launcher's 12 h limit. The trainer saves only at epoch boundaries and resumes
at the next epoch (`train_sfno_dycore_emulator.py:307–344`); partial epochs
cannot currently be resumed. Measure an actual medium pilot before choosing
an allocation. If an epoch does not fit, independently review mid-epoch
checkpointing (optimizer state, shuffle position and deterministic reload
parity), or seek an approved allocation/runtime change, before full training.
Do not assume repeated `--resume` jobs recover partial progress.

At five continuously available GPUs, generation's ideal lower bound is about
117 h elapsed; actual shared-queue time is longer. Recheck the user's running
and pending GPU jobs before every submission; five is a shared cap, not five
slots reserved for this campaign. Do not touch other jobs. GPU account
`bb1596_gpu`, partition `gpu`; CPU `bb1596`, partition `compute`.

Review/launch order:

1. Review the science claim, instrument coverage controls, sample manifest,
   resolved configs, storage budget and applicable fp32 conservation fixes.
2. After approval, measure a small representative generation/remap pilot,
   total bytes per raw/remapped sample, nonfinite failures, synchronized timing,
   and native mass/energy/momentum closure. Compilation and IO timed separately.
   Multiply measured bytes by exact planned counts before committing storage.
3. Pilot the medium model on a small training subset after independent code
   review: memory fit, shapes, JIT, finite/nonzero gradients, throughput and
   checkpoint reload parity. No architecture fallback without owner approval.
4. Replace the unvalidated estimates with measured costs; request final launch
   review before arrays and full training. Schedule batches within the shared
   cap, atomic writes and resume checks; record failed starts rather than drop
   them from the sample count. Use existing generator/remapper/trainer launchers.

Each >1 GPU-hour request must pre-register the number it produces, numerical
confirm/refute criteria, and why existing artifacts/CPU cannot answer it.
Those criteria are intentionally pending review here; no production launch
is justified by this document alone.

## Step 4: final speed–accuracy benchmark harness design

Plan only: extend existing instruments rather than create competing budget or
remapping formulas. Search found `bench_fv3_duo_era5_nh_3h.py` (native budgets,
pressure output, synchronized advance timing),
`nh_dycore_conservation_audit.py` (budget canon),
`evaluate_sfno_dycore_emulator.py` (emulator scoring/timing),
`remap_fv3_duo_pairs_to_gaussian.py` (common-grid mapping), and the existing
atmosphere matrix/factory (dycore inventory). No benchmark implementation yet.

Enumerate **every supported atmospheric dycore** from the live factory and
matrix in the review, in both single and double precision. Record each one's
native geometry, resolution, vertical model and hydrostatic/NH capabilities;
unsupported matched-state arms must be explicit, never silently omitted.
The emulator was trained only on FV3 duo NH: another dycore's accuracy relative
to that target is cross-model agreement, not truth accuracy. Owner must approve
the comparison resolution/vertical matching and any external accuracy oracle;
do not make those choices from an approximate cell-count match.

Use the same held-out ERA5 dates, physical initial conditions, 3 h window,
physics-off switches, diagnostics and common evaluation grid for every arm.
State construction is specific to each dycore and needs tests that it
represents the same initial physical fields. Pin all source revisions, model
checkpoints, normalization, manifests and resolved precision policies.
Verify the approved fp32 conservation fixes are on by default for the arms
they apply to; record exclusions with owner disposition. Never mix “training
single,” “inference double,” “reference double” or float32 storage labels.

Report separate timing boundaries:

- Warm resident-state advance/inference, one 3 h physical interval, explicit
  synchronization, repeats and spread; compilation/warmup excluded and reported.
- End-to-end path including input transfer/state construction and output
  projection/remap (their costs reported separately); no direct warm-network
  versus IO-inclusive-dycore speedup.
- GPU count/device/software and GPU-seconds as well as elapsed seconds; fixed
  hardware and contention record. One emulator forward predicts a full 3 h,
  whereas a native model's internal timesteps must all be included.

Accuracy: existing physical-unit area-weighted RMSE by level and variable,
same finite-input/target support for every arm, plus persistence. Report every
failed/nonfinite case, missing-support coverage, and any mask changes; do not
select different favorable supports per model. Keep shifted validation sets
separate. Native total mass, energy, vapour and momentum budgets use native
state and explicit sinks/sources, with controls that fail if a correction is
disabled. The emulator's 13-level energy proxy is not native total energy;
do not call it energy conservation or silently add a budget fixer. Native
conservation cannot be established from the emulator's present output alone.

Deliverables: paired per-sample machine-readable results with hashes, CSV
summaries, Okabe–Ito speed–accuracy plots for single and double precision,
variable/level RMSE profiles with persistence, timing-boundary breakdowns and
separate budget plots. Every figure titles the run and sample count, labels
units and includes exact accompanying numbers. A new measurement needs its
committed instrument, pre-registered statistic and independently reviewed
controls before it is cited. No claim that this benchmark already exists.

## Current review gate

No independent review or detail vote has been received. The plot is a candidate
artifact for review only. Choices in steps 3–4 are proposals, not adopted
settings. No production experiment or default change has been made.
Unverified: historical score sample contents, coverage normalization,
medium throughput/memory, decorrelation, storage cost, live-main/open-PR state,
and the full-dycore matching protocol.
