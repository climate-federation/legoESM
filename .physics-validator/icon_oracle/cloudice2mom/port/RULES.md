# ICON cloudice2mom port audit

Oracle source is ICON release-2026.10-public at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
The entry is `microphysics_1mom_schemes.f90:477–610`, calling
`gscp_ice.f90:190–1777`. With both dust arguments absent, lines 590–594
force `ice_nucleation=1`. The standalone driver makes the same call.
Its `wa` input uses the first full-level-sized slice directly. The legoESM
adapter uses the host's resolved full-level vertical velocity.

## ForTress rules

| Rule | Active source and JAX translation |
| --- | --- |
| R1–R13, R15 | Adopt the [graupel rules](../../graupel_1mom/port/RULES.md#rules-fortran-pattern--guard--jax-emission). A top-to-bottom scan carries the ice number predictor, exit flux, and fall speed along with the existing mass fluxes. Next-level ice number is the input value. |
| R14 | The CPU entry of `make_normalized` at `gscp_ice.f90:179` is identity. The port uses that identity for both inventory entries. The OpenACC body at line 168 is uncovered. The scheme itself fails at entry when OpenACC is enabled, lines 504–506. |
| R16 | Keep the original IEEE oracle bits. The independent x86 MXCSR replay banks the sparse, exact differences caused by FTZ/DAZ. Seven ordinary-magnitude `qni` values are downstream of subnormal ice mass in the IEEE oracle. The comparison checks every bit against the corrected reference. |
| R17 | Use gfortran 8.5 `-O0 -ffp-contract=off`. Unkinded default-real operands in the heterogeneous/homogeneous and self-collection sections preserve the compiler's REAL(4) rounding before promotion to REAL(wp). The `-fdefault-real-8` control fails the upstream `qni` tolerance. |
| R18 | The hard comparison uses SSE4.2 without algebraic simplification and replaces exp, atan and cos with glibc calls. Production uses JAX primitives and smooth switches. |
| R19 | At `gscp_ice.f90:855` the Field snow intercept floor is one times the reference intercept. Graupel and one-moment cloud ice use their existing half-reference floor. |

## Votes (2026-12-17)

Votes are author / GLM / Codex.

| Vote | Selection | Votes |
| --- | --- | --- |
| S1 | Dedicated `icon_cloudice2mom` kernel and leaf config. Shared public numerics. | a/a/a |
| S2 | Only dust-free `ice_nucleation=1`. | a/a/a |
| S3 | Exact cell-latitude ramp from `mo_nwp_phy_init.f90:424–431`. | a/a/a |
| S4 | Resolved w from the lane's existing diagnosis. Fail where unavailable. | a/a/a |
| S5 | Fixed `cloud_num` for `qnc`, with aerosol coupling disabled. | a/a/a |
| S6 | Append the option-only named `n_inact` tracer. Refuse lanes missing a named tracer or resolved w. | a/a/a |
| S7 | Pass the existing per-mass `N_i` slot through as `qni` in 1/kg. | a/a/a |
| S8 | Graupel-style synthetic coverage and ICON standalone input, dust absent. | a/a/a |
| S9 | Use the stage 1 AMIP deck with only the scheme changed. | a/a/a |

## Oracle and controls

- `build_run.sh` reuses the stage 1 build's unmodified ICON objects and
  standalone driver. The separate wrapper omits both dust arguments.
  The upstream probtest passed for `cloudice2mom_1`, `_2` and `_3`.
  The wrapper replay compares case `_2` against every field written by the
  driver. Inputs, outputs and coefficient provenance are in `banked/`.
- The ten synthetic fixtures each match 58,800/58,800 values across 20
  output arrays. The real IEEE case matches 179,716/179,840 values. The
  independent FTZ oracle replay matches 179,840/179,840 values.
- Increasing rain evaporation by 1% changes 20,021 normal values on the
  base fixture and makes the oracle gate fail.
- `coverage.sh` recompiles the same source with gcov. The audited bank
  executes INAS deposition, homogeneous nucleation, ice sedimentation and
  surface predictor borrowing. Coverage for `gscp_ice.f90` is 87.89% of
  lines and 43.80% of branches taken, including compiler-generated safety
  checks and deliberately unselected code in the denominator.
- `unchanged_step.py` compares the candidate against main `8cd2c279d2`.
  All 13 shared registries and minimum counts agree. All seven output state
  arrays of a short native MPAS Kessler run are byte-identical.

## RULE 5 and prognostic state

The five widths independently recover their hard switches at zero. To
recover the compiled calculation, set all five to zero and use the
oracle arithmetic checks above. `banked/smooth_gaps.json` stores each
column's normalized gap, with the same field-wise fixture normalization
used by the one-moment audit. The default uses the absolute presence ramp,
temperature ramp, and relative limiter, positive-part and comparison bands.
The geographic latitude mask is exact.

Smooth temperature bands let warm and cold rates coexist. Their common
donors are reserved once before applying the sinks. With positive-part
smoothing, the production update shares the available vapour across
nucleation and deposition and passes the full implicit sedimentation flux
to the next layer. At the surface, predictor borrowing credits the full
reduction in the predictor flux, including its transition band.
The exact ICON hard path can lose small sedimentation fluxes or add water
through a lower bound after independent sinks. The default uses a closed
per-column water ledger with all three precipitation fluxes.

Stage 2 wired the native hydrostatic MPAS loop with sigma and hybrid
coordinates and the SCM with an explicitly supplied full-level w profile.
The Stage 5 Lane support table below records the current coverage.
The state is an advected per-mass tracer with an initial and checkpoint
missing value of zero. It participates in conservative number-tracer
positivity on the native hydrostatic MPAS path. Radiation keeps its
existing hydrometeor inputs.

## UNVOTED DECISIONS

- Pin the ordinary gfortran build for this stage because the preceding
  graupel default-real-8 flag fails the ICON reference for cloudice2mom.
  Use the independently measured FTZ/DAZ patch for the real-input fixture.
- The stage 1 GSAM liquid adjustment brackets the production bridge.
  The raw oracle entry has no saturation adjustment.
- Keep stage 1 width defaults and share competing donor capacity in the
  new smooth branch. Use the host's exact layer mass `dp/g` for the new
  production adapter, consistent with the existing ICON-NH layer-mass
  contract. The raw kernel still accepts the caller's `rho` and `dz`.
- Use the existing MPAS flux-form omega for hybrid coordinates, where the
  Thompson pure-sigma diagnosis raises. Keep that diagnosis for pure sigma.
  The SCM uses its existing subsidence profile interface with an explicitly
  supplied profile.
- Use the shared same-primal quotient derivative for KHL nucleation,
  donor ratios and the snow PSD in cloudice2mom. Ordinary quotient adjoints
  underflowed in the denominators before masking at FP32. The existing
  one-moment snow PSD still uses its original quotient.
- Freeze ICON's fixed self-collection moments as the exact binary64
  values emitted by the compiled initializer. The bank checks the
  coefficients independently for every variant.

## UNCOVERED

- Nucleation arms 0 and 2, prognostic dust aerosol inputs, the inactive
  optimized INAS polynomial, alternate snow-intercept algorithms and
  compile-time switches for one-moment ice, ice fall speed, and relaxed
  deposition. The compiled OpenACC path and verbose error logging are
  outside the CPU physics build.
- An end-to-end production-resolution AMIP integration.
- A production-resolution coupled integration. Stage 5 checks the coupled MPAS entry point on a short run.

## Independent review

The numerical review reproduced a surface ice flux leak in the positivity
band. The corrected calculation credits the actual decrease in predictor
flux to the layer. The planted near-band test detects the former leak.
The wiring review reproduced FP32 NaN adjoints on the 300×12 bank and
verified the same-primal fix. All 3,600 derivatives are finite for each of
temperature, vertical velocity, and activated nuclei. The reviewer also
verified that prescribing stronger ascent in the SCM changes homogeneous
ice nucleation while the activation-memory tracer remains distinct.

The stage 1 head `f25e5f7717` and this port compared byte-for-byte across
76 arrays from the hard and default cloudice and graupel base cases.

## Lane support

Lanes that raise for icon_cloudice2mom (column views, compiled cube/lat-lon pipeline, hybrid spectral PE, ICON-NH, spectral LES) will be wired by the 2-moment SB stage S7, which builds one shared n_inact tracer-carry and continuity-w mechanism (Thompson precedent) for both schemes after #2968 lands (user 2-moment decision: continuity w, every lane). They raise until then.

| Lane | Cloudice2mom |
|---|---|
| Hydrostatic MPAS column loop | Runs with native hybrid omega or Thompson sigma continuity |
| FV3-duo column loop | Raises. The flat column view has no resolved omega or divergence operator in its physics call (`fv3_duo_column.py`, `convection/integration.py`). The FV3 diagnostic exposes Lagrangian pressure tendency without horizontal pressure advection. |
| Lat-lon C-grid and Gaussian spectral column loops | Raises. The column views lack a divergence operator or w input (`latlon_cgrid_column.py`, `spectral_column.py`). |
| Closed standalone FV3-duo (faces, windows and SPMD) | Raises. Its bridge only carries and updates the warm-rain slots (`model_driver.py`). |
| Compiled cube, lat-lon (including MPI/SPMD), and column-grid pipeline adapter | Raises. `physics_pipeline.py` and `compiled_segments.py` have fixed tracer tendency and carry fields through `N_i` and no `n_inact` interface. Thompson’s w is available on supported sigma layouts. |
| Standalone spectral PE (sigma, RK or leapfrog) and SPEEDY | Runs with the spectral Thompson sigma-continuity w diagnosis and grid-space tracer transport. |
| Standalone spectral PE (hybrid) | Raises. `microphysics/integration.py` only diagnoses spectral w with pure-sigma continuity. |
| Plane CompressibleEuler/CRM, including RCEMIP, MPI RCE, GATE and LBA | Runs with prognostic interface w, `PlaneGrid.grid_lat` and option-only slot 9. |
| MPAS CompressibleEuler NH (including moist RCEMIP long runner) | Runs with prognostic interface w, Voronoi latitude and option-only slot 9. |
| Legacy cube nonhydrostatic physics callback | Runs through the factory for a ten-slot state with prognostic interface w and cubed-sphere latitude. The former cube driver core is retired (`run_rcemip_long.py`). |
| Direct nonhydrostatic selections in `ModelDriver` (MPAS, Gaussian spectral, plane and ICON without its column adapter) | Raises. The loop in `model_driver.py` lacks native NH state initialization and tendency routing for these selectors. Use the dedicated driver where available. |
| ICON-NH column loop | Raises. The adapter lacks per-species interface sedimentation fluxes. `component_factory.py` and `icon_nh_column.py` require interface sedimentation fluxes for mass, momentum and energy transfer. |
| Spectral LES (BOMEX, DYCOMS, RICO) and pseudo-incompressible plane adapter | Raises. `spectral_les_moist.py` lacks a latitude input and an activated nuclei slot. |
| SCM | Runs with explicit `SCMForcing.subsidence_w`. Raises without that profile (`scm.py`). |
| SCM RCE campaign API and LES turbulence tuning | Runs with a prescribed w profile, including CRM clear-sky subsidence in the RCE campaign. Case inputs without w raise in `scm.py`. |
| Coupled `run_coupled.py` | Runs on MPAS and sigma spectral PE. Compiled, hybrid spectral and FV3-duo hosts raise for the reasons above. |
| Joint learned physics | Raises. `physics_pipeline.py` has no trained Cloudice2mom output model or nuclei channel. |

MPAS and spectral hosts serialize the tracer by name. SPEEDY also restores
its leapfrog history and reservoir as zero when an earlier checkpoint lacks
`n_inact`. The plane CRM labels packed slot 9 in checkpoints written with
Cloudice2mom. Unlabelled snow number stays distinct and nuclei start from zero.
The MPAS NH and MPI RCE runners initialize their packed state from scratch.

Stage 5 uses the existing Thompson diagnostics for w on spectral and packed
NH paths. LBA uses its case latitude. The RCE campaign passes its explicit
CRM subsidence to the microphysics substeps through the standard SCM w
adapter. The campaign's predefined scheme sweeps keep their selections.

## Open issues (pre-existing, not fixed here)

`model_driver.py` cold-start tracer `Field` units stamp `"kg/kg"` for every tracer except `n_inact` (`N_c`, `N_r`, `N_i`, `N_s` get `"kg/kg"` at init, around line 4913), while the MPAS checkpoint loader stamps them `"1/kg"` (around line 10077). Cold start and restart carry different `Field.units` for number tracers (GLM review 2026-12-20, present on main `8cd2c279d2`).

## OPEN: needs decision

- Choose a source and evaluation time for resolved w on the FV3-duo, lat-lon and spectral column views, and a hybrid-coordinate spectral diagnosis.
- Choose a tracer-carry extension for the compiled/partitioned physics pipeline.
- Choose a source of domain latitude and the option-only tracer layout for spectral LES.
- Provide a conservative multi-species native bridge for closed FV3-duo and interface sedimentation fluxes for the conservative ICON-NH update.
- A joint learned physics variant needs a trained model with the requisite outputs.
- Native NH through `ModelDriver` needs its own state initialization and physics tendency routing.

## PR #2968 review record (stages 1-5, final head cedd30ca53)

Codex lead author; reviewers GLM (glm-5.4) + Claude.
- GLM round 1 (infra diff at 23a48ddd3f): FIX, 7 findings (SCM vs MPAS-only validation; w source via `state.v is None`; model_type "mpas"; cold-start vs restart number-tracer units; kessler_variant only in validate_strict; latitude broadcast/radians; registry count guard). Dispositions checked against the code: F3 and F6 were misreads (GLM agreed), F4 pre-existing on main (logged under open issues), F1/F2/F5/F7 follow existing precedent or are pinned by tests; stage 5 made the lane validation explicit.
- GLM round 2 (cedd30ca53): SHIP, all seven dispositions accepted, no new defects. Non-blocking: pin a test for a CRM load whose slot-9 stamp mismatches (N_s run from an n_inact checkpoint) to confirm slot 9 is refilled from the template.
- Claude (cedd30ca53): SHIP. Read the infra diff (tracers, checkpoint load, lane validation, plane/CRM slot 9, kessler variant dispatch) and the cloudice/graupel refactor; other configurations bitwise unchanged per jobs 11808863 and the stage-2/3/5 main comparisons; all remaining test failures identical on main 8cd2c279d2.
- Gemini tiebreak: not needed (no disputed finding).
- Post-implementation votes W1-W7 (author codex / GLM / Claude; stage-2/3 unvoted decisions): W1 cloudice2mom donor-capacity sharing a/a/a; W2 MPAS dp/g and hybrid omega a/a/a; W3 compiled self-collection constants a/a/a; W4 ICON Kessler smooth default bounds the transfer to available cloud water (ICON's SB autoconversion lacks cloud_num^2, gscp_kessler.f90:432; literal hard form at widths 0) a/a/a; W5 ICON Kessler l_cv default False b/a/a -> a; W6 LHN flux via the half-level slot a/a/a; W7 1e-12 gap floor + FTZ replay a/a/a.

## Merge review, origin/main dee74fbb0e into ad6fa1cc2f (2026-12-20)

Author: codex (resolution record in the PR). Reviewers, one round:
- GLM (glm-5.4): FIX. Findings 1-2: the slot-9 stamp check truncates the
  checkpoint before conservative evaporation and can leave snow mass without
  snow number when a cloudice2mom checkpoint loads into a Morrison-like
  template with reset off. Findings 3, 4, 7: same-scheme n_inact toggle,
  other save sites, residual `sat_pressure` strings. Finding 5: pinned job
  pending. Finding 6: duplicate-constant lint.
- Claude: SHIP. Findings 1-2 are the branch's slot-9 code carried through the
  merge unchanged (absent from `git diff ad6fa1cc^1 ad6fa1cc`); mass slots are
  1-5 by the fixed layout. Recorded as follow-up, not a resolution defect.
  Finding 3 refuted: `has_n_inact = scheme in N_INACT_SCHEMES` at both
  run_rcemip_plane call sites. Finding 4 refuted: one production save site,
  default False. Finding 7 refuted: `git grep -w sat_pressure` is empty.
  Finding 5: pinned job 11871497 on ad6fa1cc2f finished. Finding 6: outside
  the merge.
- gemini: UNAVAILABLE (agy 403 PERMISSION_DENIED on its config fetch). The
  disagreement is unresolved and goes to the coordinator.

Pinned job 11871497 at ad6fa1cc2f: `2 failed, 8713 passed, 8 skipped`. Both
failures are `test_spectral_icon_stage5` parameters. That test passes alone
(`8 passed`, job 11872008) and with its neighbours under -n 4 (`61 passed`,
job 11872043). The failure did not reproduce, and its cause is unknown.

Open follow-up: a cloudice2mom checkpoint loaded into a snow-number scheme with
reset off leaves q_s at slot 4 with N_s zero. Neither the parent code nor the
merge guards this.

### Follow-up fixed (coordinator 2026-12-20: this PR's defect)
A slot-9 stamp mismatch that would keep snow mass (slot 4) with no snow number
now raises unless `reset_condensate` is set. Votes: Q1 raise (a) vs silent
reset (b): codex a, GLM a, Claude a. Q2 `seed_numbers` exempts? (i) no, it seeds
only N_r; (ii) yes, plus N_s seeding: codex i, GLM i, Claude i. Non-vacuity: the
new test fails on the reverted loader with `DID NOT RAISE <class 'ValueError'>`.

Spectral stage-5 failure (RETRACTS the "unexplained flake" record): the file
passed 5/5 alone under -n 4 (job 11872047), but failed again in each of three
full-suite runs (jobs 11872386, 11880651, 11887561). Traceback: XLA
`Failed to materialize symbols` after `releaseMappedMemory failed: Cannot
allocate memory`. Measured cause: one xdist worker reached 64833 memory
mappings against vm.max_map_count 65530, at 13 GB RSS (job 11887561 sampler).
A run with 64 GB memory still crashed a worker on this test (job 11886590), so
the limit is the mapping count, not RAM. Fix: an autouse fixture in that file
calls jax.clear_caches() before and after each test. Votes: file-local (a)
versus repo-wide conftest (b): codex a, Claude a, GLM b.

### Merge review rounds 2-3 (2026-12-20)
Pinned full job 11888012 at d87d1d0c4b: `8743 passed, 8 skipped, 5 warnings`.
The maximum worker memory-mapping count was 49124.
GLM round 3 (final round): FIX. Claude dispositions:
1. "Benign test cannot reach the truncation": refuted. A stamped checkpoint
   loaded with has_n_inact=False takes the mismatch branch whatever the slot
   count. With q_s == 0 it must not raise, so an unconditional raise fails it.
2. "Slot 10 unaccounted": slot 10 is N_g in the fixed layout. n_inact lives
   only at slot 9. An 11-to-10 load drops N_g while keeping q_g through main's
   generic number-slot truncation, which the merge did not change. Open
   follow-up on main, outside this PR.
3. "Unstamped with q_s != 0 unpinned": refuted. The mirror test uses
   `_cloudy`, which fills slots 1-5 including q_s. The 10-slot cloudice2mom
   template has single-moment snow with no snow-number slot, so dropping N_s
   loses nothing it carries.
4. Mapping-count CI guard: suggestion, not taken (not requested).

### Merge review round 4 (GLM, head 4137b9db4d)
GLM: FIX. It ACCEPTED all four round-3 dispositions. New finding 5 (blocking,
in GLM's view): the snow-number raise also fires on a 10-slot target that has
no N_s. Measured against the only caller, the plane driver's
`microphysics_n_tracers` in `run_rcemip_plane.py`: it allocates morrison 11
(N_s at 9), seifert_beheng/p3/thompson/fast_sbm 9, icon_cloudice 5,
icon_cloudice2mom 10, others 3. No template has more than 9 slots without
nuclei except morrison, whose slot 9 is N_s. The raise is therefore correct on
every path the driver can build, and finding 5 is unreachable today. Findings 6
(graupel number) and 7 (a future 11-slot nuclei scheme) are non-blocking;
finding 6 is tracked in issue #3007 on main.

### Snow-number refusal tightened (vote, 2026-12-20)
Options: (1) record unreachability; (2) gate on the target's real snow-number
slot, with a test; (3) leave unmerged. Votes: Claude 2, GLM 2, codex 2.
`load()` now requires `has_snow_number`. The plane driver passes
`n_tracers == 11`: its `microphysics_n_tracers` returns 11 only for
morrison, whose slot 9 is N_s. New test: a stamped cloudy checkpoint loaded
into a 10-slot template with has_snow_number=False does not raise, keeps
q_s and zeroes slot 9. On the old guard it failed with `ValueError: ... snow
mass with no snow number`.

Every caller of rce_checkpoint.load/save, from a repo-wide `git grep`:
- production: scripts/run/run_rcemip_plane.py (load ~2357, save ~2699)
- tests: tests/unit/test_rce_checkpoint.py,
  tests/unit/test_plane_radiation_microphysics.py
- plotter: scripts/plot/plot_rce_checkpoint_budget.py (imports the module
  dynamically)
This settles the earlier UNVERIFIED claim: the plane driver is the only
production caller.

### Merge review round 5 (GLM, head a884327f43): SHIP
Pinned full suite at a884327f43: `8744 passed, 8 skipped, 5 warnings in
1596.35s`; max worker mappings 49491. Non-blocking GLM notes, not acted on:
(1) `has_snow_number = n_tracers == 11` derives layout from a count;
(2) document slot 9's identity in the 10-slot test; (3) restarts that add
nuclei or grow a scheme pad or drop snow/graupel number, added to #3007;
(4) the plotter's has_snow_number source; (5) refusal on roundoff-level q_s.
