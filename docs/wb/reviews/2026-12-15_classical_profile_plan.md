# Classical CAM6 profile preregistration

Model pin: `b3b7586c91a7d9b04924bd39ac9fa5c7ce163dd3`; immutable runtime
snapshot `/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_b3b7586c91`.
Task 1 commits are untouched. Author: Codex. Instrument review: PENDING
Claude + GLM. No training, push, merge, or physics change is authorized here.

## Measurement 2, before 3, before the deck proposal

Extend the existing `wt_wbcam6/scripts/tmp/_probe_wb_colmesh.py`, retaining
the trainer's column mesh and placers. The existing probe is insufficient:
it calls `combined_loss` on a full-adjoint rollout, whereas the current deck
loads a tuple of `(carry, surface targets)` per lead and the trainer calls
`multi_lead_loss(..., adjoint_steps=6)`. Never present its timings as the
current training step. Reuse its compile and synchronized execution method.

Primary measurement: T63, 96 x 192 x 32, v9 unchanged, fp64 policy with
deck-selected fp32 radiation, 16 A100-80 GPUs, one real scene, stage 1
(6 h forecast = 12 model steps, last 6 differentiated). Later curriculum
stages are separate programs; this measurement cannot price the 72 h stage.
Time setup, table warmup, sample-list construction, lazy first/cached sample
read, host-to-device placement, lowering, compilation, first execution and
three warm synchronized executions separately. Run forward and value+gradient
in separate processes to avoid executable memory overlap. Backward increment
is VG minus FWD, explicitly an increment including rematerialization and
different compiler choices, not a directly timed pure backward program.
Print loss, finite/nonzero gradient counts, scalar trainable count, device
and sample shardings, package paths, model pin, probe hash, deck hash, job,
hardware, and flags. No production gradient-access verdict from one scene.

Use the existing `_kcount.py` on XLA dumps as a launch-count attribution,
never as seconds. Rows: dycore/transforms, radiation, CLUBB, ZM, MG2,
sedimentation, GWD, surface, loss/other/unattributed; split forward/transpose
metadata. Preserve unknown counts and report attribution coverage. Static
trip counts and conditional upper bounds must remain labeled; runtime
while-loop counts must not silently default to one. Validate with a tiny
known-loop dump and a planted source/metadata omission before relying on it.
No `jax.profiler` trace: the handoff documents its failure on this program.
Per-component runtime seconds remain UNMEASURED unless a supported runtime
trace resolves them; kernel shares cannot be multiplied by total seconds.

October context (not a controlled speed ratio): the supplied plot's generator
records 541 -> 193 seconds per 12 model steps, 16 GPUs. Its 49/21/8/7 percent
rows are **pre-speedup backward launch shares**, not October 8 runtime shares.
There is no current-code value in that plot. Report configuration differences
and do not call the old and new numbers an isolated merge effect.

Preregistered discriminators: VG <= 193 s confirms that the new program is
at or below the supplied historical timing; VG > 193 s refutes that
descriptive statement. Neither outcome establishes a merge regression or
speedup because the programs and objectives differ.
Backward-launch dominance is confirmed by >50% known attributed launches
marked transpose; <=50% refutes it; incomplete/dynamic counts withhold verdict.
A component is launch-dominant only if its share exceeds every other row
and unattributed share. These are diagnostics, not fidelity/acceptance bars.

Resource plan (estimates, not measurements): first CPU shape/data checks,
then an existing-code single-node GPU pilot only if needed. The exact
16-GPU FWD+VG pair may compile for about 1--2 h per arm based on the old
4,249 s VG compile: approximately 40 GPU-hours total, hard ceiling 64
(two 2 h allocations x 16). This is not a cheap sub-GPU-hour benchmark.
Do not submit it before dual instrument review; state a fresh expected cost
before each submission. CPU cannot establish A100 wall time or GPU thunks.
At most one profiling GPU job at a time; submit only when account-wide running
GPU jobs are below five. Leave other jobs alone.

## Measurement 3

CPU first, no GPU allocation: compare pure dry dycore kernels on the identical
T63 96 x 192 grid and identical 32 midpoint-sigma levels, dt=1800 s, fp64,
same non-rest initial state and constants. Spectral SI uses 3 substeps as v9;
SPEEDY uses its own SI leapfrog and needs two levels. Separate startup from
steady leapfrog; do not time the stateful public `step` as an AD path.
Record lower/compile, warm median, range and value+gradient cost. A ratio
spectral/SPEEDY >1 confirms a cheaper SPEEDY kernel on this CPU case; <=1
refutes it. It is not a full CAM6 training speedup or a GPU extrapolation.
Read the current builders and test the pure integration AD path. CAM6
feasibility must distinguish driver wiring, pure dycore AD, stateful physics
carry, training builder support and a measured coupled gradient. No switch.

## Detail votes

Codex picks: stage-1 exact loss before later stages; separate FWD/VG processes;
three warm repeats; median and range; CPU feasibility before GPU; explicit
unknown launch attribution; no inferred component seconds; retain empty JIT
cache for comparability with the original launcher during the profile.
VOTE-PENDING: Claude / GLM for every pick. No majority is claimed.
Persistent caching for production remains a separate unresolved vote.
Codex pick: dump HLO on rank 0 only, retaining timing/metadata JSON from
every rank; avoid four copies of the large dump. The source census describes
that rank's compiled program. Compile timings include rank 0 dump overhead.
VOTE-PENDING Claude / GLM.

Shared solver ownership: tridiagonal and generic timestepping source labels
remain separate shared rows. In particular, CLUBB's tridiagonal work must not
be assigned to the dycore merely because its innermost source is under
`timestepping/`. Codex pick: withhold component ownership without caller
evidence; VOTE-PENDING Claude / GLM.

## Review gate

The handoff requires: "Every substantive change: review by Claude + GLM before
it is relied on" and "stop for review before launching GPU work on new code."
These include probes. CPU development checks may exercise instruments, but
new instrument output remains provisional until both reviews. If reviews are
unavailable, write `review_requests_2.md` with the exact remaining work and
stop; never fill missing measurement cells with estimates or legacy numbers.

## CPU development corrections (before any GPU submission)

Dry benchmark correction: the first CPU run 29754688 constructed the library
`SpectralPEConfig` directly. Its full-band default is 1.0, whereas the WB
resolver pins 0.667. The raw first result is retained as a **full-band library
case**, not a current-WB dycore measurement. The revised probe obtains its
configuration from the unchanged production `_spectral_pe_config(v9)` helper
and records the deck hash. A separate CPU rerun will write
`cpu_dycore_wb_config.json`; no overwrite of the first measurement. The same
ratio >1 / <=1 discriminator applies. Both have nominal T63 grids and the
same 32 levels; different effective spectral cuts must be disclosed. This
corrects instrument scope, not production dynamics. Codex pick: actual WB
resolver and separate retained full-band case; VOTE-PENDING Claude / GLM.

CPU affinity correction: job 29755292 passed all 11 instrument tests, then
OpenBLAS terminated the benchmark before any timing rows were printed. The
batch shell retained a 256-thread mask despite `cpus-per-task=16`; the old
full-band run had emitted a related thread warning. The benchmark now binds
to 16 available logical CPUs before JAX backend creation, records the mask,
and refuses an impossible request. Codex pick: 16 logical CPUs on both arms;
VOTE-PENDING Claude / GLM. Rerun the same WB configuration/FD gates, no
tolerance or outcome threshold change. Do not mix the unbound old timings
with the bound comparison or interpret their delta as a filter effect.

Final provenance-only rerun: add explicit argv, inherited execution flags,
jaxlib/NumPy versions, timing-helper hash and actual n_max to the same
bound WB comparison. Write `cpu_dycore_wb_stamped.json`, retain earlier raw
files. No change to configurations, timing repeats, FD interval/tolerance,
or the ratio discriminator. Use this fully stamped run as the primary table,
not a selection of the fastest observed timings. Codex pick: full stamps;
VOTE-PENDING Claude / GLM.

The initial profile draft forced `PrecisionPolicy.fp64()`. That does **not**
match the launcher: it only sets `JAX_ENABLE_X64=1`, and the trainer does not
set the precision policy. CPU shape job 29754385 failed before tracing the
loss because the forced policy selected an absent state-cache tag
`wb_states_1c61aad892ba64b7.zarr`. The profile now retains and records the
production policy instead. This supersedes "fp64 policy" in the primary
measurement paragraph; x64 enablement alone must never be reported as that
policy. The independent dry dycore comparison still explicitly uses fp64 on
both arms. No runtime model, cache contents or production precision changed.

Counter correction before use: the initial new counter described N+1 loop
condition executions as exact. That claim is withdrawn in the tool and tests.
The [OpenXLA implementation](https://github.com/openxla/xla/blob/main/xla/backends/gpu/runtime/while_thunk.cc)
has paths that omit known-trip conditions, run N checks for unrolled command
buffers, or run N+1 checks for a true while. That source is not pinned to the
installed jaxlib, so no exact installed-runtime claim follows. The instrument
now reports **kernel upper bounds**, counting at most N+1 conditions, never
exact launch totals. Unknown trips still refuse. An installed-runtime trace
or version-pinned runtime source is needed before claiming exact shares;
the new parser alone cannot establish the registered launch-dominance verdict.

The production-policy rerun (29754689) also refuses an absent cache, now
`wb_states_286b25288d823bca.zarr`. No fallback or cache-tag substitution is
permitted. CPU-only data prerequisite: use the **unchanged snapshot's**
`scripts/data/build_wb_state_cache.py` to initialize and fill the new tag.
A scratch copy of v9 restricts cache coverage to the first training day and
the first existing validation IC (same 2014/2015 data, no model/scoring change).
The profiling run still reads the original v9 file. The temporary deck affects
which records are materialized, not their format or values; the loader's raw
versus cached equality gate remains active. Codex pick: minimum first-day
coverage and one validation IC to use the existing builder unchanged.
VOTE-PENDING Claude/GLM. Do not initialize a full five-year cache for this probe.
