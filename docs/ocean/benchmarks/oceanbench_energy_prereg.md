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
