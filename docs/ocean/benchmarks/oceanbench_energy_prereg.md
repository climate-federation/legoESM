# Energy-score training pilot: preregistration, 2026-12-16

User scope: `/scratch/b/b381103/oceanwb/handoff/brief_energy_train.md`.
Decisions/votes: `handoff/review_requests_energy.md` and independent receipts.
No production-default, solver, physical budget, forcing or physics change.
Only an opt-in terminal timing path is added before any optimizer update.

## Stage 1: resource measurement before training

One A100-80, at most one allocated GPU-hour. Four-member ensemble, zero spinup,
ten-day window, 0.001 K white IC noise, full backprop, fp64, bulk forcing,
1800 s timestep, training years 1993-2017, seed 0. Four sampled training dates
and their pooled IC normalizers, six-day deterministic diagnostics. Initial
parameters are the last run-5 EMA vector, pinned in
`scripts/cluster/ocean_wb/energy_start_ema.jsonl` with source history digest.
First shuffled sample of epoch (last run-5 epoch + 1), including exactly the
statistical-phase fold_in IC key. No training or optimizer state is changed.

Measure actual stat_terms and stat_loss_fn closures: forward compile, cold/warm
forward, gradient compile, cold/warm gradient, compiled argument/output/temp/alias
bytes, JAX device memory snapshots. Each phase saved atomically to
`stat_sample.json`, including SHA/dirty/args/dates/index/epoch/raw params. Outputs
must be finite and fixed-input repeats equal. Scale each term by its initial
value on this one probe sample; this is explicitly NOT training's all-four-date
scale. Preserve failed phase/errors; OOM or timeout is not a successful cost.

Pre-registered launch gate: statistical epoch <=1.0 GPU-h AND whole test
<=12 GPU-h. Compute statistical epoch estimate from four synchronized sample
gradients plus four six-day MAE rollouts and updates. Charge startup gradient
gates, initial four-date forward scaling, compilation/setup, final diagnostics,
probe allocation and all before/after/reference held-out evaluation in total.
N=1 extrapolation is an estimate, never a measured epoch. If missing/failed
measurement or over either limit, STOP and report; no parameter/window/member
shrink, optimizer change or fallback is authorized by this resource probe.

## Stage 2: conditional training and identical held-out comparison

Only after the resource gate and independent Claude+GLM code reviews pass:
one statistical epoch, no preceding deterministic epochs, four samples; fresh
Adam using existing lr=0.01, warmup=min(10,steps-1), EMA=0.99. All deterministic
startup gradients plus statistical access checks before first statistical
update. Full resumable per-epoch checkpoint including scales/Adam state.
Stage-2 evaluation implementation requires separate dual review before launch.

Compare before/after six-day daily deterministic loss and ten-day ensemble
mean/variance/spectral energy terms on the SAME 32 held-out dates, 2018-2022,
as eval5a/eval5b. Pin date list, geometry, masks and pooled normalizers; do not
resample with the ten-day span. Run-5 EMA is the starting control, run-5 final
the reference; preserve every NaN/failure (no nanmean). Use common ensemble keys
and BEFORE term scales across arms; also show raw terms. Daily full-field
finiteness on all 32 dates and all members, separately for 6d and 10d windows.

CONFIRM observed skill gain only if candidate's complete held-out mean of BOTH
six-day deterministic loss and fixed-scale statistical energy loss is strictly
lower than the finite run-5 EMA control, with no candidate blow-up on any date.
Any higher/equal loss REFUTES improvement of that metric. Any candidate blow-up
REFUTES the no-blow-up claim; any missing/incomparable result is UNMEASURED.
Run-5 final's known failing date must be displayed, not dropped to rank skill.
No statistical-significance, long-training, or NEMO-fidelity claim is registered.
Every reported resource/skill claim gets an Okabe-Ito figure with units and a
title identifying run, dates and N. Failed measurements are labeled as failures,
never rendered as zero cost.

## Independent design and stage-1 code review

Codex/Claude/GLM all vote YES on choices A-F in the handoff register: EMA start,
one stat epoch/four samples/default stat configuration, terminal sample probe,
fixed held-out protocol, full cost accounting/failure stop, and access/clean-tree
gates. Receipts: `energy_claude_probe_final_review.md` and
`energy_glm_probe_final_review.md` under the handoff directory. Both APPROVE
stage 1 conditional on a passing CPU receipt before GPU submission; stage 2 is
deferred. Initial Claude HOLD on missing O in the integration test is fixed.
Its speculative GPU repeat objection was discharged via the explicitly offered
alternative: prior A100 job 29759405's `real6.json` has
`gradient_repeat_bitwise_equal=true`; this certifies only that historical
deterministic probe, never the statistical probe's yet-unmeasured repeats.
Actual statistical repeats remain a control that can fail. The direct main
AST test checks terminal return, exact build/forcing arguments, pooled std,
shuffled sample selection and the same fold_in key used by samples_for.
No numerical workload was run on the login node. UNASKED detail choices: none.

Scheduling refinement VOTED YES by Codex/Claude/GLM after the original CPU job
waited in shared/compute without a start estimate: run the SAME CPU pytest
suite inside the one authorized <=1h GPU allocation, before ocean/model
computation. Inline JAX_PLATFORMS=cpu, x64, cacheprovider disabled; probe env
exported only after passing tests, under set -euo pipefail. CPU-validation time
is charged against the same one-hour total, no extra GPU allocation. The inline
passing receipt is authoritative; any failure exits before the model probe.
Only the old PENDING CPU job may be cancelled; a running job is left alone.
Independent exact launcher reviews: `energy_{claude,glm}_cpu_route_vote.md`.
This explicitly supersedes the earlier "receipt before GPU submission"
condition with "receipt before any ocean/model computation"; no model, test
coverage, statistical cost gate or physics change.


## Amendment 2026-12-17 (before any training update)

The energy probe (jobs 29799537, 29823704) scored exactly 0 because every
ensemble member went NaN on day 8 of the ten-day window and the score's square
root mapped NaN to 0 (fixed: NaN now propagates). Single-parameter reset arms
(29829936-43) put the blow-up on horizontal viscosity alone (run-5 EMA 2.72e4;
default 2e5 stable); sweep 29830443-45: 4e4 reaches 26 m/s, 6e4 3.2 m/s,
1e5 <= 1.8 m/s. Votes 3-0 (author, GLM, codex): A_h training range [1e5, 5e5];
start A_h 1.2e5 with the other seven run-5 EMA values (this is the control);
out-of-range values now refused on load; the raw run-5 reference arm is
dropped and its earlier held-out result (eval5a, job 29701914: 6-day mean
0.15407 on 31 dates, 2022-10-17 NaN) is cited as historical only, not part of
the new comparison.

## Stage 2 implementation contract — 2026-12-17, before launch

Scope: `handoff/brief_energy_train_2.md`. The user accepts the approximately
1.1 GPU-h statistical epoch estimate despite the original 1.0 epoch gate.
This exception is specific to this approved pilot; no shared cost gate or
fidelity-bar constant changes. Whole-test allocation remains <=12 GPU-h.
No training/evaluation jobs have been submitted for stage 2 at this review gate.

Detail votes P-U and refinements: `handoff/review_requests_energy.md`,
`claude_votes_energy_stage2{,_followup}.md`,
`glm_votes_energy_stage2_{focused,followup}.md` (all under the external handoff).
Codex implements; independent Claude + GLM review the exact final diff/launchers.
Their generated role headings do not override the recorded CLI transport identity.

The existing trainer's opt-in `--energy-stage2` requires the approved bulk,
fp64, six-day deterministic/four-member ten-day statistical configuration,
all four training samples and one statistical epoch. All deterministic gates
remain. Before the first optimizer update, the actual statistical objective
checks finite loss, every named gradient and daily full-state array finiteness
on ALL four actual epoch samples. A knob must have an exactly nonzero finite
gradient on at least one sample, matching the existing no-inert rule. Failed
gate aborts, names the failure and writes no scales receipt or checkpoint.
The identical first shuffled gate gradient is reused once, with parameter,
sample-object and noise-key identity checks; other training gradients use the
updated parameters. Raw energy terms are auxiliary outputs of the differentiated
objective, recorded per step and per epoch without extra integrations.

Scales are computed at the amended START parameters on all FOUR TRAIN dates,
held in memory until the statistical gate passes, then atomically saved before
updates in `energy_scales.json`. All evaluation arms use these same scales;
raw terms are saved too. The scale receipt records the four dates, noise epoch,
start values, source and gradient maxima. The source must be clean (dirty=0)
before setup and in the log. The epoch checkpoint stores params, full Adam
state/count, EMA, scales and receipt digest, epoch, current/next sample order,
normalizers, resolved arguments/source and deterministic noise recipe.
Resume is at completed-epoch boundaries: replay an interrupted epoch from its
last full checkpoint, or from the pinned start file if no epoch completed.
No mid-epoch persistence claim. Resume validates configuration, permutations
and scale receipt and gates the restored parameters. No automatic retry.

Held-out dates are committed in `scripts/cluster/ocean_wb/energy_eval_manifest.json`:
exactly the same 32 ordered dates as BOTH historical eval5a and eval5b JSONs,
with source and archived geometry file SHA256s. Date choice never depends on
the ten-day span. Evaluation compares current geometry against BOTH archived
depth caps, face walls and layer thicknesses. The historical numerical pooled
std was not saved: its exact historical value remains UNVERIFIED. The unchanged
six-day pooled IC standard-deviation code is reused; all NEW arms must match
normalizers, geometry, model config, dates, source, start values and scales
exactly. No new comparison with historical raw-run skill is registered.

Three arms ONLY: amended START/control (A_h=1.2e5), final raw and final EMA.
`--energy-eval-arm` is terminal and shares the existing trainer's model/score
closures. It emits six daily deterministic losses and ten-day raw energy terms.
Noise is `fold_in(PRNGKey(seed*1000 + heldout_date_index), training_first_epoch)`;
that one recorded epoch is fixed across all three arms. Every state array leaf
is labelled by pytree path and checked daily for every member, including any
spinup; unscored state memory is included. Each date is written atomically,
including NaNs, transient failures and errors. Missing dates stay UNMEASURED,
never zero. Ordinary means propagate NaN; no nanmean or dropped dates. Any
candidate nonfinite state REFUTES no-blow-up even if its score is finite.
The existing strict-lower-both-means/no-blow-up confirmation rule still applies.

Budgeted launcher limits: training 4h, before 2h, final 2h, EMA 2h, sequential
`afterok`, one A100-80 each (bb1596_gpu/gpu), 32 CPUs, original 240G host request.
New allocation maximum 10 GPU-h. Earlier resource probes are charged separately
within <=12; exact accounting is a pre-release requirement. The old probe's
live 96G override is not applied to these new jobs. No push or submission at
this stop. CPU tests and planted-violation/revert checks are prepared but
UNEXECUTED pending release of the pre-sbatch gate; syntax checks are not a
numerical validation receipt. Physics, conserved exchanges/budgets, solver and
production defaults are unchanged. Stage-2 scientific outcomes remain UNMEASURED.

## Amendment 2026-12-18: longer run with an equatorial viscosity boost

The user approved energy-score training with horizontal viscosity raised near
the equator (A_h x (1 + 3 exp(-(lat/5 deg)^2)), existing model option), about
16 GPU-h including held-out scoring before and after. Votes 3-0 (author, GLM,
codex): start and lower bound are run-5 EMA (A_h 2.72e4) and 2.5e4, so the
multiplied value is 1e5 at latitude 0 and 0.99e5 on the rows at 0.5 deg; the boost is a trainer constant, checked on the built
model; 8 epochs instead of 10, because 10 exceed the 12 h job limit and a
resume would exceed the approved cost (estimate 10.8 h training + 3.3 h
scoring). Arms: `before` and `final`; EMA is not scored.

Learning rate 0.01 -> 0.05 (vote 2-1: author and GLM 0.05, codex 0.03), with
warmup 10, EMA 0.99, clipping and schedule unchanged. Over 32 steps 0.01 allows
a raw move of at most 0.16 (A_h +-1 %, A_v about +-25 %), too little for an
11 GPU-h run to learn from; 0.05 allows 0.80 (A_h -5/+10 %, A_v -66/+241 %).
A non-finite loss, gradient or parameter still aborts. Everything else in
the stage 2 contract is unchanged.

Evidence (10-day windows, member 0): without the boost 1999-09-27 goes NaN on
day 8 and 4 other dates stay finite; with it all 5 are finite (peak |u| <= 1.8
m/s). Stability benefit is therefore shown on one date only. Six-day loss on
the 16 run-6 training dates: 0.1520 without the boost, 0.1595 with it, 0.1783
for uniform 1.2e5 (jobs 29857234-37, 29857264-67, 29857285-87).

### 2026-12-19: boost moved inside the divergence and curl

The user asked for the friction to be fixed before launch. The trainer now
selects `A_h_scale_placement="inside"`: grad(A_T div) - k x grad(A_F curl).
On the mean day-6 state of the 16 training dates (run-5 knobs, job 29883407)
the friction's net torque is -0.27 % of gross with the boost inside, -0.79 %
with it outside, -0.31 % with cos(lat) only and -0.34 % for uniform A_h; it
is not zero because the vector Laplacian acts on solid-body rotation.
Kinetic-energy work is -1.70 TW in both boosted forms. The stability and
six-day loss numbers above belong to the outside form. Repeated with the boost
inside (jobs 29884365/69/73/75/76 and 29884378): all 5 dates finite for 10
days, peak |u| 1.42-1.86 m/s (outside 1.38-1.80); six-day loss on the 16
training dates 0.15946 (outside 0.15950). Launch waits for the codex review.

### 2026-12-22: codex review, band-seam fix, committed momentum probe

Codex (CODE REJECT, LAUNCH HOLD) found two defects, both confirmed:
1. The v-face latitude factors (cos, cos^4, equatorial boost, polar cap) took
   each latitude band's own end-cell latitude at band cuts, so a split
   (SPMD/MPI) run disagreed with serial there (equator cut with the 4x boost:
   3 % error in the factor). Fixed: cut faces use the interface latitude from
   the neighbouring band, physical poles keep the old clamp. Serial output is
   byte-identical before and after (all four factors, 180x360, fp32 and fp64);
   a 4-band test matches serial to 1e-12 and fails on the old code. The
   one-GPU training never splits, so the numbers above are unchanged.
2. The torque and work numbers above came from an uncommitted probe. Rerun
   with the committed `scripts/validate/ocean_fidelity/oceanbench_viscosity_momentum.py`
   at 013b6103b5 (output stamps the SHA and input sha256): every value is
   reproduced (torque -0.34 / -0.31 / -0.79 / -0.31 / -0.27 % of gross; work
   -1.91 / -1.46 / -1.70 / -1.46 / -1.70 TW). The earlier numbers were
   computed after the fact, not preregistered.
