# FV3 NH consv_te: preregistration and source-contract review

2026-12-16. **HOLD before implementation: two requested contracts conflict.**
This is a source audit and a preregistration, not a measured conservation
result or a completed fixer. No physics, defaults, or production decks changed.

## Baseline and authority

Worktree: `/work/bd1083/b309178/diffESM/legoesm_pg/wt_fv3_consv`.
Branch: `fix/fv3-nh-consv-te`.
Freshly fetched origin/main: `00adb26c3f75b9d7e96d29c6be3c341217ec58c1`.
The requested directory did not exist before creation. Other sessions'
worktrees were only read. No cherry-pick from the unmerged SFNO branch.

Task authority: `/scratch/b/b381103/dycore_conservation/handoff/brief_fv3_consv.md`
and `brief.md`; the pre-code bracket dispute in `review_requests.md` was read.

Local reference source:
`/scratch/b/b381103/fv3_zenodo_8327578/src/atmos_cubed_sphere-symmetryclean/model/`.

| File | SHA256 |
| --- | --- |
| fv_mapz.F90 | 955f33a7e0ea21675e867f1b50dd0da82efbd6fb360a0637b83c5a5af0db3493 |
| fv_dynamics.F90 | f862fb8ab77f3569689e558d2977e5125a2432d9d9f949020c9e5fe8ad7b2870 |

These are source-file pins, **not** verified binary/build pins. A resolved NH
consv_te reference executable/deck and its preprocessor state have not been
established. Do not infer USE_COND or MOIST_CAPPA from a filename. The existing
`scripts/cluster/fv3_native/build_consv_te_oracle.sbatch` generates a
hydrostatic oracle, not the requested NH oracle.

## Search and reuse inventory (read-only)

Searches used `rg -n 'compute_total_energy|consv_te|dtmp'` on
`packages/core/legoesm/core/fv3_{dynamics,mapz}.py`,
`rg -n 'total_energy_2d|energy_fixer|consv_te' tests/grids/test_fv3*`, and
`rg --files scripts tests | rg '(consv|native_energy|energy_budget)'`.

Found reusable JAX and NumPy hydrostatic integrals, `_ke_column_jax`, the
global dtmp reduction, deferred `close_out_pt`, composed driver fixtures,
hydrostatic conditioning probe, and hydrostatic oracle-generation harness.
Both drivers explicitly refuse active NH consv_te. No new implementation
or duplicate energy helper has been written.

Read-only inspection of commit `45cedc8bd4` also found the existing NH
integral `fv3_nh_column_energy` in
`scripts/validate/nh_dycore_conservation_audit.py:78-92`. Its benchmark caller
`scripts/bench/bench_fv3_duo_era5_nh_3h.py:74-141` reports energy and lid_pv
separately. It is unmerged branch code, not silently imported into main.

## Source finding 1: the bracket is right, but application is gated

The pre-step target brackets momentum advection: local reference
`fv_dynamics.F90:355-365` calls compute_total_energy before the dynamics loop;
main `fv3_dynamics.py:698-721` mirrors that placement. This does not establish
that the later temperature correction executes.

In `fv_mapz.F90:975-991`, the hydrostatic correction is unconditional,
the NH USE_COND arm uses moist_cv, and the NH **non-USE_COND** arm updates
temperature only inside `if (.not. adiabatic)` at lines 985-989:

```fortran
if ( .not. adiabatic ) then
   pt(i,j,k) = (pt(i,j,k)+dtmp/cv_air*pkz(i,j,k)) / (1.+r_vir*q(i,j,k,sphum))
endif
```

Main `fv3_dynamics.py:692` sets
`adiabatic_flag = hydrostatic or zvir == 0.0` and passes it into remap at
`:916` (also the sequential face path). Thus dry NH resolves True.
Its enabled moist alternative is explicitly refused with active consv_te
at `:588-606`. **If porting the non-USE_COND oracle arm literally, dry NH
does not apply dtmp.** The current close_out_pt routine has no adiabatic
argument and always applies an enabled correction, so reusing it unchanged
for NH would drop a reference exclusion.

This is a conditional source finding, not a verified production-oracle
preprocessor claim. The actual build branch must be established before a
Fortran parity verdict. Selecting a different adiabatic flag, removing its
guard, or enabling the moist/condensate program is not an implicit detail fix.

## Source finding 2: oracle energy and closed lid budget differ

Reference `fv_mapz.F90:1155-1190` and `:659-687` both form the dry NH column:

```text
e = sum_k delp_k * (cv*T_k + (Phi_k + Phi_{k+1})/2 + w_k^2/2 + K_D,k)
Phi_{km+1} = hs; Phi_k = Phi_{k+1} - g*delz_k
```

Here w is layer-centred, not interface-averaged. K_D is the existing
rsin2/cosa_s D-grid norm. The physical integral is sum(area*e)/g [J].
Neither NH branch adds `ptop*Phi_top`. Reference `:692-714` divides its
energy discrepancy by sum(area*sum_k pkz_k*delp_k) for NH; application uses
cv, not the hydrostatic cp. Therefore, for fixed remapped geometry, the
literal correction restores e, not the lid-inclusive quantity

```text
H = sum_cells area/g * (e + ptop*Phi_top).
```

The benchmark at `45cedc8bd4`, lines 131-141 and 611-617, explicitly reports
this distinction. If e is restored, the remaining change of H is the change
of its lid term. This is an algebraic implication, **not** a measurement of
the C192 run or evidence that its lid change is nonzero. A lid-inclusive
fixer would instead need to target the initial H using the final lid term;
that changes the reference numerator. Do not label it an identical oracle
port. Do not redefine the budget test to omit the requested lid term.

## Required review decisions before implementing either change

1. Establish the exact NH reference build/deck and active preprocessor arm.
   For non-USE_COND dry adiabatic NH, choose whether to preserve the exclusion
   (fixer inert) or authorize a documented departure that actually applies
   the correction. Author recommends reviewing an explicit departure for
   the conservation objective, not silently changing the adiabatic flag.
2. Choose between literal reference e conservation and requested native
   H conservation. Author recommends H, retaining e and lid separately and
   documenting the reference difference. This changes the requested oracle
   contract and needs direction review; no such change is implemented.
3. Determine how the unmerged NH diagnostic and production benchmark are to
   be reused on this main baseline. No d_con changes are in scope and no
   branch content has been imported. Detail votes, test tolerances and
   reproducible reduction semantics remain pending, not fabricated.

Claude and GLM: PENDING independently on all three. No majority is claimed.
The task says to stop for their review; no replacement reviewer was launched.

## Preregistered CPU acceptance, not yet run

All numerical work uses SLURM CPU, account bb1596, partition compute, x64;
the Python interpreter is the handoff's main-checkout .venv interpreter.
Set PYTHONPATH to this worktree's src, every packages/* directory, and root;
print/assert imported namespace and module paths before tests. Login-node
work is limited to reads, edits and git.

After contract review, extend existing fixtures/helpers rather than creating
a second independent dynamics harness. Required tests:

- Match the verified NH Fortran arm if an executable reference exists;
  record source/binary hash, flags, resolved namelist, input fixture and
  tolerance provenance. A formula-only translation is not oracle parity.
- At least ten complete NH steps with consv_te=1: native H residual closes
  to fp64 round-off. Record every step's e, lid, H, dry mass and momentum
  transfer. The identical gate must reject the consv_te=0 arm. If it does
  not reject, the case is a vacuous control, not a pass.
- JIT/eager parity through the actual composed step; check_grads through
  nonzero dtmp; retain dead-band, negative prescribed-flux and unscored
  moist refusals. Any planted defect must fail the relevant budget gate.
- Preserve production defaults. Numeric tolerance and round-off envelope
  require recorded reviewer votes before adoption; none is silently chosen.

## Preregistered GPU comparison: REQUEST ONLY

One C192 L64 production configuration, two arms, 3 h each; the sole changed
resolved field is consv_te (0 versus 1). Confirm if the requested closed
energy rate falls from the handoff's approximately -0.24 W/m2 to absolute
value < 1e-3 W/m2; refute if > 0.01 W/m2. Intermediate values are inconclusive.
The -0.24 value is a handoff baseline, not a result produced in this worktree.
Also report the oracle e rate and lid work separately over the same window.

Candidate existing deck at `45cedc8bd4`:
`scripts/cluster/levante/fv3_duo_era5_nh_3h_6gpu.sbatch` and its benchmark.
It specifies ERA5 2020-01-01T00, fv3_l64_gfs, dt=150 s, k_split=1,
n_split=8, terrain_filter_iter=4; explicitly override resolution to 192 and
hours to 3, not its C384 default. Its existing resource request is bb1596_gpu,
gpu/a100_80, 2 nodes, 6 tasks/GPUs, 16 CPUs/task, 400G/node, 4 h. These are
candidate reused settings, **not an approved or submitted job**. Review the
concrete resolved deck/import plan before submission, respecting the shared
five-job cap and leaving other jobs untouched. No extra parity campaign is
authorized by this request.

This deck and its diagnostic are not on the new main baseline. The review
packet must resolve their reuse and materialize an executable two-arm deck
before it can be approved for submission. No production config/default moves;
the owner's decision about enabling the fixer comes after measurement.

## Current validation and limits

Only source reads and repository setup were performed. No CPU/GPU numerical
job, compiled oracle, pytest result, measured energy drift, or conservation
claim is reported. No numerical figure exists because no measurement ran.
No self-review is counted as independent review. No push, PR or merge.
UNASKED implemented numerical choices: none. UNVERIFIED: actual NH oracle
build flags, production integration behavior, numerical tolerances and all
requested runtime/gradient/budget tests.

## Approved continuation — 2026-12-16 (supersedes source-contract HOLD)

The final section of handoff/review_requests.md records Claude YES / GLM YES
on (A) an explicit default-False adiabatic-heating switch and (B) targeting
H with literal e selectable. Owner now directs implementation and CPU tests,
then a concrete GPU request and STOP. Names chosen for this reviewed API are
`consv_te_adiabatic` and `consv_te_include_lid`; production consv_te stays 0.
Selecting adiabatic heating in emulator generation remains the owner's call.

Reuse: promote only `fv3_nh_column_energy` (45cedc8bd4:78-92) into the core;
retain its formula and reuse the native D-grid KE. No d_con changes imported.
The benchmark/deck is to be reused narrowly for the request, with source pin
and differences explicit; no unmerged physics is pulled into this branch.

GLM response caveat: final heating writes only pt. No delz update follows the
fixer, so the lid is exactly T-independent at that write; the response is
cv*sum(delp*dT), denominator sum(area*pkz*delp), with fixed post-remap geometry.
Test this explicitly against the wrong-cp planted response. The next step's
NH pressure diagnosis recomputes pkz from the updated state as before.

CPU measurement pre-registration: production DCMIP initial state on the
existing C12 L5 test grid, dt=60 s, k_split=1, n_split=2, both consv arms,
10 full steps, dry, production damping unchanged. Record e, lid, H and mass
at all 11 endpoints; heat-on MUST pass H closure, heat-off MUST fail the SAME
gate. Analytic forward-error envelope gamma(m)=m*eps/(1-m*eps), with
m=64*km*step, applied to initial magnitude; finite values required. This is
a proposed conservative rounding envelope, not an empirically tuned bar or
reviewer-approved numeric tolerance. Include analytic nonzero w/terrain/KE
quadrature, cv-response gradients, dead band, default exclusion, JIT/eager,
mass/momentum identity of the fixer's transfer, and existing refusal tests.
No NH binary oracle is verified; formula and runtime checks do not certify
Fortran parity. No numerical results yet.

GPU-deck preparation reuses bench_fv3_duo_era5_nh_3h.py and
nh_from_hydrostatic_bundle/make_nh_delz from 45cedc8bd4. The latter factors the
existing DCMIP NH initialisation, preserving its arithmetic; a same-input
DCMIP conversion identity check covers that reuse. The ERA5 loader itself
is unchanged. Unsupported optional attribution paths are refused. The
benchmark requires all three consv choices explicitly and writes resolved
configs, separate e/lid and H via the fixer's exact integral. This is a
reviewable candidate, not an approved production configuration or GPU run.

The pinned benchmark also requires aam_column_from_layer_mass. Search with
explicit path (diagnostics directories are ignored by default rg traversal)
found the existing _aam_column_pe formula; reuse its 45cedc8bd4 factorisation
and public export, not a second AAM implementation in the benchmark. Add an
analytic nonzero-wind control and a real-IC benchmark/core-H identity test.
This adds no correction or production physics.
