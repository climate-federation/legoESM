# SFNO round 6 — mandatory main-merge conflict, stopped for review

Round 6 is **BLOCKED, not completed**. The owner's amendment requires merging
current origin/main first and reporting conflicts for review without silently
hand-resolving them. One file has four conflict blocks. No conflict resolution
or physics change was made. Git merge --abort restored the original clean tree
at `4835715929360ac7fd684ca447f1ecb0dd8bec85` before this documentation change.

Branch: `review/sfno-handoff-20261215`.
Fetched main: `42d7eb86c70bd05d3172e8c695249c68289e2377` (GitHub API agrees).
Evidence root: `/scratch/b/b381103/duo_era5_pairs/handoff/round6/`.
`merge.txt`, `merge_status.txt`, `merge_index.txt`, `merge_conflicts.patch`,
`conflicted_paths.txt` and empty `post_abort_status.txt` preserve the attempt.
Git operations and documentation edits are repository maintenance on the
login node; all numerical work, tests and rendering remain SLURM-only.

## Conflict requiring independent review

File: `packages/core/legoesm/core/fv3_mapz.py`.
Exact Git blobs (not inferred from a moving branch):

| Merge stage | Blob |
|---|---|
| Common base | `0bb20cbac63d56517e7893fe55453be6aabfd6db` |
| Review branch | `f0890f9490d0a9b6902b7c1a4b81a61bd2cc85de` |
| Fetched main | `41306c3d08dadc1d36e7fe080eca5c6d737496b5` |

Four blocks in the saved combined diff concern:

1. `LagrangianToEulerianOut`: branch `w_limiter_removed` versus main's four
   energy/residual/escape budget fields. The branch reports Pa-weighted KE
   and momentum; main reports energy per area in J/m² and momentum per area.
2. The limiter body: branch's output-only before/after w diagnostic versus
   main's default signed local KE-to-internal-energy return, including the
   limiter's pre-escape state and explicit escape diagnostics.
3. Output assembly for those respective fields.
4. The JIT static-argument list: `w_limiter_diag` versus
   `w_limiter_heat_return`.

The saved patch has four `<<<<<<< HEAD` marker blocks, at patch lines9,43,90
and110; these are repository merge metadata, not scientific measurements.
Do not choose one side wholesale: that could discard either the branch's
instrument interface or main's physical heat return. No combination or unit
conversion is implemented here. In the automatic merge, the function signature
accepted both the new heat-return flag and the branch's diagnostic flag; an
automatic signature merge is not a validated resolution of their interaction.

Requested review must cover both the unresolved file and auto-merged consumers
in `fv3_dynamics.py` and `fv3_duo_dynamics.py`. A later resolution must preserve
the requested current-main production behavior, route all diagnostics with
explicit units and static flags, retain fp32/fp64 policy and differentiability,
and demonstrate unchanged prognostics when output-only diagnostics toggle.
It must also retain a planted missing-heat violation and both remap-cycle and
face-batched/face-loop checks. These are review requirements, not passing tests.

## Production configuration versus round-4 control

Production source is the existing, unmodified
`/work/bb1596/b381103/duo_era5_pairs/c192_l64_3h_heat_exact/settings.json`.
The round-4 control did **not** use the exact production configuration.

| Setting | Production generation | Round-4 native control |
|---|---|---|
| Grid | C192 | C12 |
| Native levels / table | 64 / fv3_l64_gfs | 5 / analytic |
| Step | 150 s | 600 s |
| Acoustic n_split | 8 | 2 |
| Terrain filtering | 4 iterations | 1 iteration |
| Start | real ERA5, unshifted | synthetic isothermal, solid rotation |
| Episode | 3 h, 72 steps | one 600 s step |

Both explicitly select `d_con=1` and `d_con_nh_closure='energy'`; k_split=1.
Source anchors on premerge `4835715929`:
`generate_fv3_duo_era5_pairs.py:243-245`,
`test_sfno_round4_controls.py:160`, and
`test_fv3_duo_era5_nh_ic.py:26-49`. No C192 closure or transfer of the C12
result to production is inferred from this source comparison.

## PR2750 budget reuse check

CPU job29761485 retrieved OPEN PR2750's **remote** head
`4d2586dcd25843daec9eb80a3a08941bda989dd9` and diff. The body mentions local
unpublished heads; those were not retrieved or reviewed. Receipts:
`pr2750.json`, `pr2750.patch`, `live_main.json`, `premerge_refs.txt`.

The remote `scripts/matrix/conservation_probes.py::_duo_probe` builds C36
CAM6L32 through the matrix adapter and calls `_duo_pe_energy_fn`. It labels
its NH energy a proxy. The actual consumer on this branch,
`scripts/matrix/run_atmosphere_test_matrix.py:5499-5514`, calls the hydrostatic
energy integral and reconstructs lid height from T/log-pressure: it never
reads w or delz. The retrieved PR patch does not change that matrix module.
Thus its energy path cannot replace a native NH E/lid audit. The PR's mass
scale is sum(delp*area), suited to relative total-air drift, rather than the
branch's dry/vapour kg split. Its dtype, maximum-over-steps, solver identity
and code/configuration checks are useful acceptance controls, not physical
per-arm KE or torque attribution. No second implementation was added.

Keep reusing this branch's existing native integrals:
`bench_fv3_duo_era5_nh_3h.py:73-143`,
`nh_dycore_conservation_audit.py:78-96`, and output-only audit plumbing in
`sfno_round4_controls.py`. PR source mapping is available directly from the
new-file hunk in `pr2750.patch` (line1507 is source line1); `_duo_probe` is
source line1273 onward. This is a static source check, not a numerical
comparison, gate run, merge of PR2750 or certification of that PR.

## Historical figures — context only, no round-6 result

The following **unchanged round-4 figures** identify the observations motivating
round 6. They are not new runs, revised-bar results or production C192 closure.
Exact historical data and failed/superseded receipts remain in the round-4
report and artifacts. No figure is relabelled as a round-6 measurement.

![Historical round4 C12 L5 CPU, one600s step per case: heat application under the OLD relative-only1e-10 bar, including the retained weak-case failure and actual disabled-return violation. No round6 re-score.](/scratch/b/b381103/duo_era5_pairs/handoff/round4/native_heat_control.png)

Portable handoff link: `round4/native_heat_control.png` with PDF sibling.
Historical 20 m/s: requested1.148676301405486e16 J, residual-7288204 J;
80 m/s: requested1.8378737872706662e17 J, residual-8000672 J;
disabled-return control: actual0 J, relative residual1. These remain the
original observations under the old bar. Round4 review approved the new
absolute round-off-aware form; that tool revision and compensated check have
**not run** in this round and do not retroactively change the historical plot.

![Historical round4 C12 L5 CPU,80m/s,one600s step: signed native budget increments; physical source attribution remains missing. No round6 C192 measurement.](/scratch/b/b381103/duo_era5_pairs/handoff/round4/native_budgets.png)

Portable handoff link: `round4/native_budgets.png` with PDF sibling.
Historical dry-mass change512 kg (2.094451043517247e-16 fractional);
energy-plus-lid change-2.1797399965990912e17 J; AAM
change-3.0919941326960083e22 kg m²/s. Operator increments are not independent
physical torques. No conservation pass is inferred.

## Disposition of every round-6 item

| Item | Disposition |
|---|---|
| Mandatory main merge | Attempted; conflict preserved, abort verified clean; review required |
| C192 production full3h, two cases | UNSTARTED behind merge; no closure/fit/runtime claim |
| Per-arm removed KE/heat, filter and physical torques | UNMEASURED; no attribution invented |
| Revised R4-1 bar + compensated re-summation | UNIMPLEMENTED/UNRUN behind merge; approved form retained in request |
| Reduced-resolution legacy multi-arm regression | UNRUN; prior large regression remains UNVERIFIED |
| CPU/GPU parity | SPEC ONLY in sfno_dycore_round6_parity_spec.md; no launch/bounds adopted |

No numerical tests or rendering were run this round; this candidate changes
documentation only. CPU29761485 COMPLETED0:0,1:07 performed network/source
retrieval. CPU29761821 was CANCELLED while PENDING, elapsed0:00, before any
Git operation or test. Git merge/abort subsequently ran as repository
maintenance. The queue job had been unnecessarily used for Git maintenance;
its cancellation is preserved, not described as an executed merge.

No GPU submission, native64 medium-plan rewrite, generation/training/pilot,
benchmark, push, PR or silent conflict resolution follows. No automatic
Claude+GLM gate exists; both reviews are PENDING. Stop for the explicitly
required conflict review, with the remaining round-6 work openly incomplete.
