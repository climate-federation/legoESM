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
