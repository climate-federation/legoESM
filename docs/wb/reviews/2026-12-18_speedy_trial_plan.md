# SPEEDY WB trial preregistration

Owner 2026-12-18: “can you try it? if it is much faster then let us use it”.
Execution only; v9/defaults unchanged, no training, push or merge.
Read handoff5 including Claude notes, CLAUDE.md and docs/speedy_dycore.md.

Stage1 reuses production profile4 FWD29830263/VG29830802 optimized HLO,
thunks and provenance. Reuse count_wb_kernel_launches; inventory synthesis
while nodes through actual metadata, trip counts and sources. CONFIRM a
loop only when an optimized while's stack resolves to synthesis; REFUTE the
FWD-only premise if VG has one too. Kernel counts are conditional static
bounds excluding libraries/communication, never elapsed-time fractions.
There is no finite whole-step wall-time upper bound from those counts alone.
Amdahl's 1/(1-f) applies only to a measured exclusive elapsed-time fraction;
the reduced T31 single-source 1% VG attribution is not production T63 f.

Stage2 reuses speedy_startup/speedy_leapfrog_step, and spectral_rollout's
existing CAM6/radiation/forcing/physics-state code. Explicit opt-in selector;
unknown names raise. Same grid, midpoint L32 sigma, dt1800, physics factory,
115-array initialization, loss, January2015 scene. SPEEDY retains its own
diffusion and leapfrog/RAW scheme, explicitly recorded; constants use the
existing bench_speedy_vs_spectral common-constants configuration.
No second dynamics implementation. Segment chains must preserve both levels,
tracer masses/reservoir, physics memory, radiation cache and clock.

Stage3 whole VG loss from profile_wb_classical, separate cold processes,
same allocation size/pool and input digests, >=5 synchronized warm calls after
first call. Report cold compile, warm min/median/max, finite loss/gradients,
memory, any failures. A timing pair fails if protocols/digests differ, either
arm is nonfinite, or either is missing. No dry-dycore speed used as outcome.
Forecast set is conditional on a defensible <1.1x upper bound or completed
matched timing; unresolved prerequisites are reported, never substituted.

Tests x64 on CPU through SLURM: coupled dry/tracer budget residual, energy
residual, eager/JIT, AD/FD and planted violations. Existing tolerances reused
where available. Instrument source and input hashes stamped in artifacts.
Figures Okabe-Ito, units, SHA/date/n. Final review_requests_6.md verdict first.

Details: Codex YES; Claude/GLM VOTE-PENDING (owner permits pending votes).
SPEEDY common constants, native diffusion, same midpoint L32, reuse existing
gated stateful carry, selector spectral.dycore=spectral_pe|speedy, same
January scene, fresh process and five warm calls: Codex YES, VOTE-PENDING.
Budget before any >1GPUh submission is announced separately. All jobs bb1596,
only owned submissions monitored/altered; wait for terminal outcomes.

## Source-based correction before matched timing

The WB coordinate starts at sigma=0.01 (vertical.py:create_sigma_coordinate),
so the modelled-air inventory is sum(dsigma) int ps/g = 0.99 int ps/g.
The first manufactured test incorrectly used the full column as storage,
and the full-column mass as the water source weight: its 1% source mismatch
was an instrument defect, not established dycore leakage. Correct BOTH
storage and source to the modelled domain; retain the 1e-13 bar. No model
physics changed. Codex YES, VOTE-PENDING. Prior failures remain archived.

**Superseded before execution:** Production policy builds fp32 sigma, while SPEEDY requires fp64 midpoint
geometry. Matched pair will use the probe's existing --fp64 path in BOTH
arms, same fp64 sigma and unmodified fresh fp32-record gate then upcast.
RRTMGP compute_fp32 false in BOTH arms; schemes/parameters remain unchanged.
This is a common precision diagnostic, not a production mixed-precision
speedup claim. No relaxed SPEEDY midpoint guard, reconstructed sigma32
geometry or cache alias. Cold processes, two A100-80 GPUs, 90% pool.
Expected 3/capped 4 allocated GPU-hours for the pair; no other GPU job will
be altered. Codex YES; Claude/GLM VOTE-PENDING. Do not silently fall back to
a different grid, window, physics or trainable set if capacity fails.

## Native-geometry compatibility, before replacing the pending pair

Source inspection identifies the constructor mismatch precisely: it promoted
the interfaces, recomputed midpoint identities in fp64, and compared those
NEW values to stored fp32 full levels. Validate midpoint/thickness identities
in the input dtype using the unchanged 1e-12 guard, then promote the actual
sigma_half, sigma_full and dsigma arrays without reconstructing any entry.
Fp64 valid-coordinate behavior is unchanged. Tests compare all three promoted
arrays exactly and plant real midpoint/thickness violations; the previous
guard must reject the otherwise valid fp32 L32 input.

Use production precision and unchanged RRTMGP compute_fp32 selection in BOTH
matched arms, replacing only the still-pending full-fp64 request. Preserve
same T63/L32, dt1800, six-step adjoint, 12-step forecast, January scene, 115
arrays, physics config and 90% pool/two A100-80 GPUs. Exact stored sigma
arrays and resolved dycore config are stamped; constructor promotion is part
of SPEEDY's fp64 arithmetic, not a geometry replacement. Expected3/capped4
GPUh unchanged. No pending/running job from another session is altered.
Codex YES; Claude/GLM VOTE-PENDING. Full-fp64 measurement is not claimed.

The 1% source-duration observation cannot bound this swap for another reason:
native SPEEDY evaluates the unchanged physics once at n-1 rather than at all
RK stages. Changing the integrator changes coupled physics cost too. A bar on
dycore-labelled kernels is not an exclusive bound on the changed work.

## Conditional forecast protocol (registered before any forecast run)

Reuse evaluations.wb_era5_cases and wb_orchestrator, including their common
1.5-degree grid, cosine-area weights and pressure-level below-ground masks.
Add only explicit opt-in surface pressure (`ps`, Pa), distinct from MSLP;
existing headline defaults remain unchanged. Score T850 [K], Z500 [m], U850
[m/s], q700 [kg/kg], ps [Pa] against ERA5 at6/24/120h for BOTH arms.
Use v9's eval year2020, eight starts `2020-01-01 + k*1092h`, k=0..7,
which covers all seasons and lies on the unchanged6h ERA5 cadence. This
deterministic spacing is a detail vote: Codex YES; Claude/GLM VOTE-PENDING.
Same freshly initialized115-array model (no optimizer update), source,
physics/forcing and full rollout for both arms. Common case fingerprints
must match; no missing or nonfinite case may disappear from the report.
Each case/lead retains finite/blow-up status; nonfinite carry is a blow-up,
SPEEDY's sink/substep violations are separate feasibility failures. No new
physical clipping or blow-up magnitude threshold. Report field extrema too.
Forecast compute budget is stated before submission, conditional on validated
controls and a completed matched timing pair. No forecast submitted yet.

## Failed native feasibility control retained (before diagnostic pair)

29854917 completed controls:17passed,1failed,14deselected; no GPU timing ran.
The actual v9 CAM6 factory closes modelled dry air to5.89e-16 and vapor to
9.40e-16 relative, but reports a positive2.47e-281Pa native sink deficit for
the synthetic all-zero-condensate/number IC. The strict zero-deficit assertion
remains FAILING. No floor, tolerance, xfail, clipping or altered IC is added.
This is not a PASS of the pure-carry feasibility contract, and no deployment
or forecast-skill acceptance is licensed by the mass totals.

The owner's explicit request for a measured VG pair still needs execution.
Record controls_exitcode and continue BOTH timing arms as a COMPUTATIONAL
DIAGNOSTIC when controls fail. Overall allocation/physics gate still exits
FAILED; renderer must label physics acceptance HOLD. This changes what is
measured, not the failed test or its acceptance bar. Do not equate complete
finite application records with passing coupled physics. Codex YES;
Claude/GLM VOTE-PENDING. Expected3/capped4GPUh for replacement, including
CPU controls, with frozen runtime25ecaaa503 and production precision.

Before rerun, extend the real CAM6 control to report dry-proxy external energy
power using jvp of the existing energy diagnostic under the actual physics
and air-mass source; compare eager/JIT and AD/FD through its coupled step.
Keep the failed feasibility assertion after those measurements so it cannot
hide their evidence. Source removal and detached AD remain planted failures.
Forecast set is WITHHELD while the native coupled feasibility gate fails;
this is an explicit prerequisite failure, not the <1.1x Stage1 shortcut.

## CPU allocation scheduling, after isolated AD completed

29856067's isolated AD completed with a finite nonzero derivative. Its45min
allocation also includes setup/FD/parity/budget processes; extending the CPU
allocation to90min was requested but SLURM denied permission. No test timeout,
tolerance, source or GPU budget is changed. Queue a dependent CPU-only follow-up
using the SAME frozen controls checkout and inputs, running only modes without
an exit record if the allocation expires. Retain the original timeout/failure
and each process job stamp. Source/protocol comparison remains mandatory.
Codex YES; Claude/GLM VOTE-PENDING. This does not resolve native feasibility.

## Independent review: all-species accounting and source identity

The independent wiring reviewer found that the actual CAM6 budget only asserted
dry air and vapor, and portable AD/FD comparison omitted model SHA. Extend the
manual budget instrument to report independent inventory/source/reservoir and
residual for EVERY registry species, with its own inventory/source scale and
unchanged1e-13 bar; exactly inactive species require exactly zero. Do not mask
number-species errors under vapor. Retain the strict native zero-deficit check.
A separate CPU-only budget measurement imports the SAME frozenfed3fa1c2a model
from a newer explicitly named instrument. No physics or IC changes. Add model
and native-source stamps to future derivative records and plant a wrong-source
comparison. Existing derivative records remain legacy with externally frozen
provenance; do not relabel them as newly source-stamped measurements.
Codex YES; Claude/GLM VOTE-PENDING. Native feasibility HOLD remains.

## Production sigma storage under the x64 budget instrument

The primary x64 controls construct fp64 sigma; production stores fp32 sigma.
Before making any production-geometry budget claim, run the same synthetic
CAM6 budget under fp64 policy with the actual production fp32-coordinate
recipe, requiring all three sigma arrays to equal the paired setup JSON.
The instrument patches only the coordinate constructor for this check; model,
physics, IC recipe and timestep remain unchanged. Accumulate modelled-air
thickness using native fp64ops.dhs, not a newly fp32-rounded reduction. The
f64-control value is unchanged. Record the setup fingerprint and storage dtype;
keep this separate from the original AD/FD and energy records. This does not
make rounded sigma arrays exact real-arithmetic midpoints after promotion.
Codex YES; Claude/GLM VOTE-PENDING. No default, pair runtime or tolerance change.

## Conditional continuation if the paired allocation expires

The baseline PE arm completed five warm calls. Native SPEEDY tracing/lowering is
still running late in the original2h allocation. If allocation expiry interrupts
it, repeat ONLY the unfinished SPEEDY arm in a fresh cold process, same frozen
25ecaaa503 runtime/probe/deck,2A100-80 GPUs,192GiB host request,90%pool and args.
Do not repeat a completed SPEEDY arm or a terminal model/nonfinite failure.
Request the same node if available; record actual node/job and retain all partial
primary artifacts. Construct a separate matched_pair directory linking the
completed records with original job provenance; strict identity validation still
applies. Expected2/capped4 additional GPUh ONLY if the original arm is unfinished;
no training, physics/default/IC or resource-count/memory change. Codex YES;
Claude/GLM VOTE-PENDING. Native feasibility HOLD remains, no forecast acceptance.

## Forecast withholding superseded: complete the owner's requested diagnostic

The earlier plan withheld forecasts after native feasibility failed. Stage1
has NOT established the owner's <1.1x ceiling, so that would leave Stage3
incomplete. The owner already authorized the matched untrained forecast set.
Run it as a DIAGNOSTIC, retaining failed native feasibility and blow-ups; no
adoption/training acceptance is implied. Use the already registered eight2020
starts spaced1092h, leads6/24/120h, the same frozen25ecaaa503 runtime (without
transform fix), production precision/config,115-array initialization and a
single prepared ERA5 case file for both arms. Prescribed forcing/climatologies
and IC seeding reuse the existing WB case builder. Verify actual timestamps,
stored sigma and input hashes. No new dynamics/scorer implementation.

Reuse full `_roll` carry through12/36/192-step chunks to snapshot6/24/120h in
one forecast, keeping native history, physics/radiation and absolute clock.
Diagnose/regrid with the common WB functions onto1.5deg. Score the requested
five fields with existing cosine-area RMSE, common valid cells where both arms
are finite, and report scorable fraction. Mean RMSE is the mean of EIGHT per-date
RMSEs only when all eight exist; never average survivors as the full result.
Nonfinite carry/diagnostic/physical extrema is a blow-up; exceptions and input
mutation are separate failures. Native sink/substep violations remain separate
failed feasibility. Keep all dates/leads, even if an earlier/other case fails.
No magnitude cap, floor, clipping, repair or dropped-case imputation.

Expected12/capped16 GPUh for the sequential two-arm forecast allocation
(2A100-80 GPUs, up to8h,192GiB host request,90%pool), to be stated again before
submission. CPU case preparation precedes GPU allocation. Codex YES;
Claude/GLM VOTE-PENDING. This supersedes forecast withholding, not its failed
native gate or the owner's no-training/no-default-change instruction.

Forecast instrument independent review (before GPU measurement): fix the
shared diagnostic's FOUR-return API, check full physics/radiation/native carry
finiteness, retain lead-local exceptions, and enforce actual sigma/policy against
prepared cases. Cheap finite run/score-path, wrong API, source/parameter/pool,
missing/duplicate/seasonal-case and survivor-average controls precede GPU use.
The superseded CPU preparation request29859031 was cancelled pending before
any data run; no source is changed under a running snapshot. Codex YES;
Claude/GLM VOTE-PENDING. Production VG reported a nonfinite gradient; it is a
terminal failed arm and is not retimed or repaired for an acceptance claim.

## Real case serialization control, before corrected forecast launch

CPU29859611 completed all eight seasonal cases; model/source/deck/sigma/data
fingerprints are retained. The first GPU forecast launch29860058 failed in27s
BEFORE any model step: default pickle restoration tries to assign immutable
Field slots. Both arms failed identically; these are INSTRUMENT failures, not
weather blow-ups. No loss/gradient repair or physics change is made.

Decode the existing immutable artifact into temporary plain slot records, then
restore actual Fields via their PUBLIC constructor, preserving every metadata
slot and data bit. Do not patch Field.__setattr__, mutate model classes, refetch
ERA5 or rewrite original data. A real-Field roundtrip must preserve leaf hashes,
aux metadata and immutability; default loading and planted data change must fail.
CPU verification compares ALL eight restored payload hashes to the original
prepared hashes before GPU reuse. Use a new explicitly frozen run/merge probe;
preparation provenance remains its original SHA, and both arms use the same new
codec. Source/input/grid/physics/parameter/pool/clock comparisons remain intact.
Codex YES; Claude/GLM VOTE-PENDING. Native VG nonfinite-gradient HOLD unchanged.
Expected12/capped16GPUh for the corrected forecast allocation, restated before
submission; the failed27s allocation remains in total cost.

The codec evidence review also requires frozen evaluation dependencies over the
long job. Archive the committed4662eb4e8c `evaluations/` tree, prefer that package
in BOTH run/merge PYTHONPATHs, and fingerprint its files. `git diff` confirms no
evaluation-file differences from preparation's1f377b3420 snapshot. Model physics
stays frozen25ecaaa503; the standalone corrected run probe and evaluation
snapshot are explicit, immutable inputs. This closes the mutable-instrument
provenance gap without changing metrics, ICs or the original ERA5 artifact.
Codex YES; Claude/GLM VOTE-PENDING.
