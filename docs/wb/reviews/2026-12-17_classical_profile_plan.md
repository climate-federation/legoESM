# Resumed classical profiling preregistration

Runtime snapshot: `/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_7e641f9efd`.
Model SHA: `7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8`. Merge clearance:
`/scratch/b/b381103/nrprof/handoff/review_requests_3.md`, Claude and GLM PASS,
2026-12-17. This replaces the old profile2 runtime pin; old timings are not
measurements of this snapshot. No training, push, merge or production change.

Owner order: task 2 profile, task 3 dry SPEEDY comparison, then task 1 proposal.
Reuse the committed profile2 instruments and their existing sample, curriculum,
finite-value checks, repeats and explicit limitations. Output root:
`/scratch/b/b381103/nrprof/profile4/`. All execution through SLURM, account
`bb1596` as explicitly requested on resumption. Other sessions' jobs untouched.

## Task 2

v9 unchanged, T63 96 x 192 x 32, first stage: one 6 h forecast (12 model
steps), six-step adjoint, one real initialization 2015-01-01 00 UTC, 16
A100-80 GPUs, one process per node on four nodes. This profiles loss and
gradient, excludes optimizer update and the production eight-step gradient
gate; no parameter is frozen. Preserve and record the launcher's production
precision policy with x64 enabled; never substitute an fp64 policy.

Separate fresh FWD and VG processes, first call plus three warm repetitions.
Report rank-wise setup, table warmup, sample-list construction, first and repeat
lazy read, device placement, shape trace, lowering, cold compile and warm
execution seconds. VG minus FWD is an increment including rematerialization
and compiler differences, not a pure backward timer. No later-stage pricing.

C4: apply the pinned runtime's public `NVIDIA_GPU_XLA_FLAGS` and
`set_xla_flags` before the distributed initializer, retaining explicit launcher
overrides. This includes the version-gated fusion-autotuner flag. Do not call
`configure_backend` there: it would initialize devices before distributed JAX.
Stamp the effective pre-initialization XLA string, jaxlib, persistent-cache
state, hashes, argv and model SHA into every rank's runtime/setup/compiled/final
JSON. Runtime sidecars cover HLO dumps, including an early failure. Refuse
subsequent XLA string mutation. Disable persistent JIT caching explicitly with
`jax_enable_compilation_cache=False`, beyond the existing empty legoESM cache
setting. Label compile time **cold, fresh process, no persistent JIT cache**;
shape/lower/build/table phases are separately timed and not in `compile_s`.

Use the existing XLA counter for per-component launch upper bounds, including
unknown direction/source and shared solvers. It cannot measure component
seconds or step-time shares. The supplied old 49/21/7/8 percentages are
backward launch shares (historical generator `nrprof/plots/plot_oct_profile.py`),
not elapsed-time shares. A figure must label them accordingly. Do not multiply
launch shares by wall seconds or relabel them as measured runtime shares.
Component seconds remain unmeasured unless a validated runtime trace exists.
`jax.profiler` is documented unusable for this program; nsys also has a known
silent-missing-collective failure on another lane. Neither is silently treated
as a validated time instrument.

Discriminators unchanged: VG <=193 s confirms only the descriptive comparison
to the historical different program; >193 s refutes that statement. No causal
merge speedup claim. Backward launch dominance requires >50% known attributed
launches marked transpose, but upper bounds/unknown dynamic trips withhold an
exact-runtime verdict. Component dominance requires exceeding every other
component and unattributed share. Missing measurements stay missing.

Before each GPU submission state cost: approximately 20 GPU-hours per arm,
hard cap 32 (16 GPUs x 2 h); pair approximately 40 expected / 64 maximum.
CPU shape preflight and tests precede GPU execution. Only one profile GPU
allocation runs at a time; check account job cap before submission. A checkpoint
or CPU timing cannot establish the requested distributed GPU cost. Four-node
queue delays do not justify substituting a one-node result for 16 GPUs.

## Task 3

Reuse `bench_speedy_vs_spectral.py` on this snapshot, CPU first, 16 bound logical
CPUs, five warm repetitions, dry T63L32, dt 1800 s, both fp64 and common initial
state/constants. Spectral config comes from the unchanged v9 resolver. Retain
different time schemes and effective cutoffs in the comparison table. Stamp
effective flags, jaxlib and the same explicit cold-compile cache policy. The
spectral/SPEEDY forward ratio >1 confirms a cheaper SPEEDY dry CPU kernel;
<=1 refutes it. Perturbation-gradient central FD check remains h=1e-3,
rtol=1e-5, atol=0; report it as that scalar derivative, not a coupled physics
gradient or full-state backward cost. No GPU or full CAM6 extrapolation.
Recheck builder support and pure carry versus mutable driver paths on this
snapshot; a dycore switch is the owner's decision.

## Votes and reporting

Codex votes: preserve profile2 scene/stage/repeats and counter limitations;
apply pinned NVIDIA defaults pre-init; disable persistent cache through JAX's
explicit switch; keep rank sidecars; unchanged dry CPU comparison; use separate
profile4 artifacts; honor explicitly requested account bb1596.
VOTE-PENDING: Claude + GLM for all detail choices. No votes invented.
The owner's 2026-12-17 resumption requests execution now and reviewer votes
later; instrument/results remain provisional until independent review.

The branch deck defect is mechanical: name `kk2000`, the v9 classical factory
pin (`aimip_params.py`, `make_aimip_classical_spectral_physics`), also captured
in `merge3/audit_merged.json`. Do not choose the generic mg default instead.
v9 and runtime snapshot stay unchanged. Normalize that explicit spelling in
the existing sampling-only diff test; keep its remaining assertions.

Every reported result gets an Okabe-Ito figure and table. Titles identify
snapshot SHA, run date and sample count; retain missing cells explicitly.
After tasks 2 and 3, write `handoff/review_requests_4.md` with paths, numbers,
limitations and votes, then STOP. No full-year training or production defaults.

## Owner-held pre-existing check exception — 2026-12-17

Jobs 29823846 and 29823870 failed only at
`tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law`,
which now names only `config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml`.
Their actual pytest summaries were 1 failed / 1 passed and 1 failed / 25 passed.
The thin proposal fix worked; v9's missing explicit spelling predates it.
The owner explicitly requires leaving v9 unchanged and deselecting exactly
that node in the profile checks. No assertion, other check or model setting
changes. Reuse profile_cpu.sbatch for the deck/sampling check and full checks;
resubmit shape only after checks succeed. The all-decks assertion remains an
unpassed known pre-existing, owner-held check, never reported as passing.
Choice: A, exact node deselection. Claude vote A (owner relayed); Codex author
vote A; GLM VOTE-PENDING. Execution authorized now, later independent review.
