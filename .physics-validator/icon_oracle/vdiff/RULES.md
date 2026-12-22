# ICON NWP/AES TTE vertical diffusion

Oracle pinned to ICON release-2026.10-public, commit
`7de853356c97db40d9f57105c58e72c3bf822cb0`. Set `EXPECT_SHA` to the clean
worktree's HEAD when running `scripts/cluster/icon_physics/build_run_vdiff_oracle.sbatch`
to build and publish the bank. `DEV=1` generates a candidate bank in the
build directory. The review-round bank was copied from that directory after
building the pinned ICON source against the working-tree harness. The C ABI
calls the gfortran 10.2.0 CPU code at `-O0 -ffp-contract=off`, in working
precision (binary64). File and extracted span hashes are in
[extract_manifest.txt](banked/extract_manifest.txt). The [bank](banked)
contains one NPZ per column and the [coverage report](banked/coverage.txt).
The instrumented build must reproduce the regular build byte-for-byte before
its coverage is reported.

The [verification record](banked/verification.txt) contains per-routine ULP
results, the failing mutant, the budget result, and the full pytest summary.
The bank covers 18 columns at 3, 10 and 47 levels, including a uniformly warm,
fully saturated liquid cloud. The compiled closure takes the
lower and upper CBL paths 61 and 34 times and the explicit TTE floor 9 times.

The 15 ported routines include the TTE column portion of `vdiff_down` and
the TTE path through `vdiff_tendencies`. All 15 have a direct output or
stage-boundary oracle comparison. The compiled wrapper checks that
`vdiff_up` agrees with the separately called back-substitution and tendency
routines. The port takes profiles from the top down, with at least three
levels, strictly descending positive full-level heights above ground,
positive layer mass and TTE, and strictly increasing pressure. Additional
tracers occupy the final species axis, with zero species supported. The
surface caller supplies unscaled bottom `zfactor`, `pcfm`, `pcfv`,
`pcftotte`, `pcfthv`, `pcfh_tile`, intermediate bottom TTE and variance,
the alternate fixed-flux TTE `jztottevn`, and bottom Ri. The momentum and
upward calls receive `pcfm_tile` explicitly, and the upward call also
receives tile area, convective wind, and roughness.
## Translation rules

| ID | Fortran pattern and source | Guard | JAX emission | Evidence |
|---|---|---|---|---|
| P1 | Scalar expressions, integer powers and explicit parenthesization | gfortran 10.2.0, working precision | Preserve multiply, divide and subtract ordering. Use integer powers for integer Fortran exponents. | 0 ULP on all banked arrays with P2. |
| P2 | `(p0ref / p)**rd_o_cpd` uses the source's reciprocal then product; Louis uses a real exponent. Tetens and the AES knots call EXP/LOG. | CPU x64, `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp` | `_pow`, `_exp`, `_log` use JAX by default. The comparator reuses the AES harness's glibc callbacks to isolate operation-order fidelity. | 0 ULP with glibc. The native backend precision gap is reported below. |
| P3 | Static `iforcing`, `isrfc_type`, water and land tile indices, JSBACH coefficients, and optional momentum fluxes | Both forcing branches, both surface modes, with and without each optional momentum flux. | Static leaf arguments. Zero-based tile indices. `None` omits a tile/flux. | Per-tile RHS and Richtmyer oracle comparisons. |
| P4 | `mo_turb_vdiff_diag.f90:236–266` CPU thermodynamics | AES uses the pinned spline, NWP uses default DWD Tetens coefficients and `ipsat=1`. | Compute only the two needed AES Hermite knots in the original arithmetic order. Share the Tetens vapor-pressure kernel with the ICON graupel ports. | AES and NWP, ice and liquid, extended AES top lookup. |
| P5 | `mo_turb_vdiff_diag.f90:376–415` CBL search and interpolation | At least one strictly positive dry-static-energy difference in the hard oracle's domain. | Hard searches select the same lowest qualifying level and test the same dynamic veto. Smooth comparisons select/interpolate crossings with compact C1 weights. | The lower, upper, and outside-CBL branches execute. Defined fallback and CPU fixed-flux scalar issue below. |
| P6 | `mo_turb_vdiff_diag.f90:513–522` Louis 79 | Unstable interior Ri. | Extend shared `louis_stability_functions(operation_order="icon_vdiff")`. Apply the geometry inside the root and multiply by the reciprocal in ICON order. | `unstable10` 0 ULP. Perturbing the shared factor's port coefficient by 0.1% fails the comparison. |
| P7 | `matrix_setup_elim`, `rhs_setup`, `rhs_elim`, `rhs_bksub` | Seven matrices, two half-level unknowns, separate paired heat/humidity surface rows. | Store pivots and normalized upper entries, scan sequentially in the source direction. Treat the real last row of each variable separately. Initialize reserved entries to +0 in both languages. | All matrix, RHS and back-substitution stages compared, with zero and two extra tracers. |
| P8 | KE dissipation and area-weighted surface roughness sums | Top-to-bottom, tile index order. | Sequential scans preserving Fortran summation order. Ocean roughness diagnostic includes the Charnock and viscous contributions. | Hard tendencies match bitwise. Independent KE reconstruction and column energy budgets. |
| O1 | `mo_turb_vdiff.f90` and `mo_turb_vdiff_diag.f90` depend on the grid and model runtime | Pinned full-file and extracted-span hashes. Whole source for configuration, constants and saturation dependencies. | Verbatim extracts with local module headers and framework stubs. | `extract.py`, bank manifest and matching coverage build. |
| O2 | Global flags, kinds, grid diagnostic types and error reporting | CPU scalar-column fixture, successful lookup. | Framework stubs hold switches and types. The actual `init_satpres_coeffs`, `init_convect_tables`, and solver table init run before a column. | `stubs.f90` and `oracle_wrapper.f90`. |
| O3 | `vdiff_down` source spans :380–413, :460–483, :492–534, :685–735 | TTE branch, one column, surface outputs substituted. | Transcribed glue subtracts ground height, constructs inverse masses, calls compiled `atm_exchange_coeff`, injects surface values including the fixed-flux TTE, scales factor by `tpfac1*dt`, then calls compiled matrix/RHS routines. | Geometry, closure outputs, scaled surface factor and eliminations banked. |
| S1 | Traced MIN/MAX and positive part | Width 0 applies the hard working-precision expression on valid finite inputs. | Core `max_rel`, `min_rel`, `positive_part_rel` and `safe_sqrt`. TTE's root is guarded at 1 and the floor remains in force. | Hard, per-case smooth gap, and limiter gradient tests. |
| S2 | Richardson sign, buoyancy root and absolute value | Ri may cross zero. | Compact sign gates and `abs_tanh` with one Ri scale. The stable buoyancy root uses a C1 step multiplier, and the potential-energy product uses smoothed absolute buoyancy. | Neutral and unstable columns, Ri-gradient test. |
| S3 | Phase, CBL energy/height comparisons, positive ocean fraction | Traced selectors, including fractional land/ice/water inputs. | Reuse `step_rel` and `if_`; the phase transition is centered, ocean presence extends above zero, and CBL uses separate bands measured in J/kg and m. | Isolated per-width gap bank and `check_grads`. |

## Votes (round 1)

| vote | Claude | codex | GLM | result |
|---|---|---|---|---|
| V1-V7, V9, V11 | A | A | A | A |
| V8 defer atm_exchange_coeff3d / diffuse_vert_velocity until PR #2964 | B | B | A (stack) | B |
| V10, V12 | B | B | B | B |

| ID | Decision |
|---|---|
| V1 | Omit `vdftofdc`. No ICON 2026.10 caller. IFS twin `turbulence/ifs_vdf.ifs_tofd_coefficient` uses fixed alpha 27 and `RVDIFTS*PTMST`. |
| V2 | Omit surface exchange, stability and Businger functions. The repository surface layer supplies exchange and fluxes. |
| V3 | Omit horizontal diffusion. The dycore provides shear/deformation via one shared helper from `feat/icon-physics-turbdiff`. |
| V4 | Partial port of the `atm_exchange_coeff3d` column kh/km calculation. |
| V5 | Partial port of the `diffuse_vert_velocity` vertical implicit w solve. |
| V6 | Reuse the shared Louis factor and add the ICON evaluation order when needed for bitwise agreement. |
| V7 | Port ECHAM matrix setup, RHS elimination/back-substitution and Richtmyer conversion locally. |
| V8 | Defer V4 and V5 until AES TMX PR #2964 merges. Reuse TMX `stability_term_classic` and `thomas_solve(operation_order="icon_tdma")` for that work. |
| V9 | Standalone `turbulence/icon_vdiff.py`, this oracle directory, turbulence tests and Slurm build/run script. |
| V10 | Pinned gfortran 10.2.0 CPU oracle at `-O0 -ffp-contract=off`, BIND(C) and ctypes, 0 ULP eager, separate JIT agreement, coverage and a failing mutant. |
| V11 | Smooth default via shared relative limiters, Ri widths and physical presence bands. All widths zero recover the hard form. |
| V12 | Hard oracle, stored per-column default and isolated gaps, and gradient checks for each traced switch class. Static selections preserved. |

## Conservation

The update boundary takes downward sensible heat, specific humidity and
optional momentum fluxes. Positive additional tracer emissions enter the air.
The column budget is `sum(dm * tendency) = -surface_flux` for u, v, qv,
and `+emission` for added tracers. Cloud liquid and ice have zero exterior
flux. The heat output already includes mass and KE loss, so
`sum(heat_convergence) + d/dt sum(dm * KE) = -sensible_heat_flux`.
The test reconstructs KE from updated winds and also checks the reported
dissipation term. The absolute bound for each budget is
`64 * eps(float64) * (sum_k abs(dm_k * x_k) / dt + sum abs(surface fluxes))`,
in the units of its surface flux. The energy inventory sums the magnitudes
of dry static and kinetic energy. The bound applies in both modes to every
column, including the 1e-16 and 1e-13 s probes for the two hard TTE floor arms.

## KNOWN DIFFERENCES

ICON updates ocean z0 inside vdiff_up (Charnock + viscous); in legoESM the
repo surface code owns roughness (user decision 2026-12-20), so that update
is not applied.

The [stored JSON](../../../tests/atmosphere/physics/turbulence/icon_vdiff_smooth_gaps.json)
reports per-case absolute maxima for each output, with each default width
enabled alone and with all widths active. Each field below recovers its ICON
switching behavior at width 0.

| Width | ICON → smooth form | Largest measured isolated gap |
|---|---|---|
| `limiter_rel_width` | Hard shear and Coriolis floors, dynamic height and mixing length caps, CBL merge maxima, AES saturation cap, TTE/variance floors, and roughness speed/floor/cap → operand-relative C1 MIN/MAX. | 0.334 m in mixing length (`neutral47`), 0.107 m²/s in kh (`height47`). |
| `ri_width` | Ri signs, `abs(buoy)`, positive buoyancy root and unstable Louis switch → C1 transitions and tanh absolute magnitude. | 0.133 m²/s in km (`bands47`), 0.044 W/m² in layer heat convergence (`height47`). |
| `temperature_width_K` | Liquid/ice phase switch and AES extension near 400 K → C1 phase blend and smooth upper cap in the extended table. | 137 m²/s in kh and 591 m²/s² in intermediate TTE (`bands47`); 1.61 W/m² in layer heat convergence (`bands10`). |
| `cbl_energy_width` | Lowest level with dry static energy above the bottom value → first-crossing weights and smoothed positive crossing distances. | 0.150 m in CBL height (`bands10`), 0.189 m²/s in kh (`bands47`). |
| `cbl_height_width_m` | Dynamic veto and the lower/upper CBL inequalities → compact C1 comparison bands and a CBL presence weight; the convective length uses a regular expression at zero depth. | 837 m²/s in km and 4.49 W/m² in layer heat convergence (`bands10`), 174 m²/s in kh (`height47`). |
| `presence_width` | Ocean roughness updated at fraction > 0 → C1 band above zero fraction. | 0.617 mm in ocean tile roughness (`bands10`). |

The two bands cases place thermodynamics and CBL geometry near switches on
purpose. With all widths on, the largest intermediate gaps are 918 m²/s in
km (`bands10`), 174 m²/s in kh (`height47`), and 591 m²/s² in TTE
(`bands47`). The largest layer heat convergence gap is 3.12 W/m²
(`bands10`). The budget tests use the same tolerance in both modes.

Hard mode's compiled-reference verdict uses the AES comparator's glibc
callbacks. Native JAX uses backend transcendental implementations, so the
hard-limit native run can differ at the last bits of the closure and amplify
these differences in cancellation-dominated tendencies. JIT agreement is
tested separately against native eager results.

## UNCOVERED

- Grid/framework dispatch, OpenACC paths and 3D Smagorinsky, horizontal and
  surface exchange procedures. The selected scope is CPU TTE column physics.
- ICE/AES spline branches that pass explicit `xi` or request the unused
  derivative output, lookup overflow diagnostics, the other convective-table
  entry points, alternative Tetens coefficients and the compile-time
  Murphy–Koop alternative. The oracle calls the lookup without those options.
- Invalid inputs that trigger solver allocation/setup errors or ICON's CPU
  abort for negative TTE. The standalone API assumes a physically valid column
  and returns the computed TTE.
- If no full-level dry static energy exceeds the surface-layer value, ICON's
  CPU CBL interpolation indexes `klev+1` (:408–411). The standalone port
  returns a zero CBL height. In the prescribed-flux branch :387 reuses the
  CPU loop's last scalar `zcor`; the single-column oracle and the JAX port
  both use the current column value. A multi-column CPU reference exercising
  the stale scalar has no bitwise claim.
- The default ocean roughness floor never binds in the bank. Zero drag has
  a standalone JAX limit test. The two branchless upper-CBL merge maxima
  and the AES saturation cap have output comparisons without isolated arm
  counters. The coverage report lists the instrumented branches and observed
  limiter hits separately.

## Votes (round 2)

| vote | codex | Claude | GLM | result |
|---|---|---|---|---|
| P1 Public data layout | Independent leading columns, top-first profiles, ICON's seven matrix/variable slots, minimum three levels | codex | codex | codex |
| P2 Surface coupling | Explicit unscaled factor and bottom fields, branch-dependent NWP test-case fluxes, zero-based tile indices, independent JSBACH and momentum optionals | codex | codex | codex |
| P3 TTE config fields | ICON namelist defaults, computed derived coefficients and excluded training classification | codex | codex | codex |
| P4 Forcing and saturation | Static `iaes`, NWP default Tetens, AES Hermite knots on demand and static top-height gate | codex | Bake the knot table | codex |
| P5 Compiler math | glibc hooks in the comparator and native JAX in the port | codex | No glibc hooks | codex |
| P6 Relative limiter width | 0.01 | codex | codex | codex |
| P7 Ri width | 0.01, centered kinetic partition, one-sided Louis and stable production weights, C1-scaled buoyancy root | codex | codex | codex |
| P8 Temperature width | 0.1 K centered at freezing and relative extension cap with the same local width | codex | codex | codex |
| P9 CBL widths | 1 J/kg and 1 m with compact crossing and dynamic-veto weights | codex | codex | codex |
| P10 Ocean fraction presence width | 1e-9, one-sided above zero | codex | 1e-9 too narrow | codex |
| P11 Invalid or degenerate data | Zero height for no CBL crossing, per-column Coriolis in fixed-flux mode, finite viscous limit at zero drag, NaN for invalid AES lookup temperature | codex | codex | codex |
| P12 Reserved solver slots | Explicit positive zero in both languages | codex | codex | codex |
| P13 Fixture design | Deterministic columns at two depths with two tracer counts, three tiles, prescribed stresses, frozen/mixed-phase/cloud cases and TTE/CBL edge probes | Add an nlev=3 and a saturated column | Add an nlev=3 and a saturated column | Claude and GLM, implemented in R4 |
| P14 Gap metric | Native JAX maximum absolute gap per case and output, with per-component splitting where units differ | codex | Per-output relative scaling | codex |
| P15 JIT tolerance | rtol 2e-12, atol 2e-11, heat convergence atol 1e-9 W/m² | codex | codex | codex |
| P16 Gradient check | First-order forward/reverse `check_grads`, scaled eps 1e-5, rtol 2e-4, atol 2e-8, relative derivative change 1e-6 and one compiled end-to-end reverse pass | codex | codex | codex |
| P17 Conservation | 64 binary64 eps times inventory over timestep, excluding both TTE-floor cases | Include every case with a flux-scaled roundoff bound | Include every case with a flux-scaled roundoff bound | Claude and GLM, implemented in R5 |
| P18 Coverage policy | gfortran branch instrumentation, observable MIN/MAX arm counts and isolated `unstable10` coefficient mutant | codex | Mutant bank | codex |

## Review record

**GLM round 1 — BLOCK**

| Finding | Disposition |
|---|---|
| 1. Upper-CBL kh merge uses pre-merge km | **REFUTED.** `km_upper = max_rel(km, km_cbl)` feeds `kh_upper = max_rel(kh, km_upper / pr0)` in [`icon_vdiff.py:505–506`](../../../packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_vdiff.py#L505-L506). |
| 2. Dynamic veto lacks smoothing | **REFUTED.** The veto uses `_step` with `cbl_height_width_m` and its dynamic height uses `min_rel`. [`icon_vdiff.py:366`](../../../packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_vdiff.py#L366), [`icon_vdiff.py:439`](../../../packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_vdiff.py#L439). |
| 3. `abs_tanh` extends beyond the nominal Ri band | **OPEN.** Its relative absolute-value bias is `1 - tanh(3)`, about 0.5% at three widths. |
| 7 | Noted. |
| 9. TTE square-root guard | Accepted. The composite is C1 and the hard guard is documented in R6. |
| 11. CBL adjoint conditioning | **OPEN.** The 1 m height band can give a large derivative of km with respect to CBL height. |
| 13 | Noted. |

**Claude round 1**

| Finding | Disposition |
|---|---|
| R1 Unused configuration fields | Fixed. The config and parameter spec retain consumed fields. |
| R2 Oracle build provenance | Fixed. Pinned runs gate the expected HEAD and clean harness and retain the ICON source pin and clean-source check. DEV writes to the build directory. |
| R3 Defaulted physical inputs | Fixed. Callers pass the keyword slots explicitly and use `None` for inactive inputs. The active branches require their physical values. |

## Wiring votes

D13 — superseded: user rule 2026-10-09 (same config/physics/coupling on every grid) overrides the vote; MPAS was stage 1 only.

- **W1 — codex agree (author), Claude agree, GLM agree → adopted.** Use the Sundqvist deck behind `amip_production_l36.yaml`. Its turbulence
  selection includes two CLUBB-only settings, `clubb_prognostic` and
  `clubb_trop_cloud_top_press`, which are omitted to satisfy strict validation.
- **W2 — codex agree (author), Claude agree, GLM agree → adopted.** Before the first land solve, or when no native conductance is handed over,
  use the host fixed-roughness MOST land law for the exchange velocities.
  Keep the last valid solved conductances across held land solves and store
  them with the active run's existing land-window checkpoint data. Pass land
  roughness from the host's existing static roughness diagnostic.
- **W3 — codex agree (author), Claude agree, GLM agree → adopted.** Use the host's pressure and Exner reference for the bulk surface Ri
  approximation, with mean air/skin theta-v in the denominator, stationary
  AMIP surfaces, and the smoothed form of ICON's 1 m²/s² squared-wind floor
  (`mo_turb_vdiff_diag.f90:781,892–905`). The tile blend uses host fractions.
  Use host surface geopotential plus host gravity times height above ground
  for the dry-static-energy transport.
- **W4 — codex agree (author), Claude agree, GLM agree → adopted.** For a prescribed glacier share that replaces land sensible heat, mix the
  glacier's native heat exchange velocity into the land tile by the same
  fraction. Use the preset roughness for bulk laws that supply no roughness.
  GLM's caveat applies when the bridge receives a distinct glacier skin. The
  current AMIP preset supplies the land skin to both shares. The adapter also
  accepts a distinct skin, so it passes separate land and glacier thermal
  contributions and blends the already-evaluated sensible flux by area. The
  glacier share retains the land momentum law because the preset replaces heat only.
- **W5 — codex agree (author), Claude agree, GLM agree → adopted.** Refuse multilayer CLM-ML at configuration time because its surface response
  does not supply native exchange velocities. The two-leaf and SimpleSEB land
  paths export them from their existing solves.


## Votes (lanes)

| vote | codex | Claude | GLM | result |
|---|---|---|---|---|
| L1. Keep a dedicated optional TTE/thermal-variance carry on every host. Active checkpoints require finite floating `physstate_icon_vdiff_state` of shape `(ncol, 2, nlev)`. Other schemes omit it on save and discard it on load. | agree | agree | agree | adopted |
| L2. Hold one column-physics evaluation per full legacy spectral RK step across its stages. The spectral column driver keeps its native operator split. Preserve legacy leapfrog startup and time levels and checkpoint its lagged state, tendencies and precip. The spectral checkpoint also carries the other evolving physics fields and validates the timestep, integrator and schemes. | agree | agree | agree | adopted |
| L3. Hold the structured multilayer land response (heat, water, humidity and conductances) at the radiation cadence with the skin and soil carries. Use zero land heat and water with static-roughness conductances until the first solve on cold start, as on MPAS. | agree | agree | alt | adopted |
| L4. Use Forward Euler for stateful SCM turbulence. Route prescribed heat and moisture into the implicit solver once with `flux_to_closure=True`. SCM is non-restarting and has no checkpoint writer. | agree | agree | agree | adopted |

**L3 condition (GLM).** “zero land heat/water + static-roughness conductances must be cold-start only; an active restart must not take a zero-flux step”

**L3 restart finding.** Structured compiled and per-step NPZ restarts restore
`icon_vdiff_land` (sensible heat, latent heat, water, humidity, and two
conductances) alongside skin and soil. Run setup refuses a missing or malformed
response. [`model_driver.py:3172`](../../../packages/coupler/legoesm/driver/model_driver.py#L3172),
[`model_driver.py:21323`](../../../packages/coupler/legoesm/driver/model_driver.py#L21323),
[`physics_pipeline.py:2357`](../../../packages/coupler/legoesm/driver/physics_pipeline.py#L2357).
A checkpoint before the first scheduled land solve resumes the same cold-start
phase, with no solved response yet. [`compiled_segments.py:3102`](../../../packages/coupler/legoesm/driver/compiled_segments.py#L3102).

MPAS and the other column-loop drivers save and restore the response in the land
window. An incomplete window could previously admit the cold-start fluxes. The
loader now requires the held heat, water, humidity and conductance fields before
accepting an active multilayer checkpoint. [`model_driver.py:9847`](../../../packages/coupler/legoesm/driver/model_driver.py#L9847),
[`model_driver.py:17056`](../../../packages/coupler/legoesm/driver/model_driver.py#L17056),
[`model_driver.py:18219`](../../../packages/coupler/legoesm/driver/model_driver.py#L18219).

The legacy spectral lane, sub-face tiled MPI and the structured operator-split
SPMD lane refuse multilayer land. Runs without multilayer land compute their
surface response from the current boundary state. [`config.py:4841`](../../../packages/coupler/legoesm/driver/config.py#L4841),
[`model_driver.py:7669`](../../../packages/coupler/legoesm/driver/model_driver.py#L7669),
[`model_driver.py:20522`](../../../packages/coupler/legoesm/driver/model_driver.py#L20522).

### Refused interfaces

- Structured Zarr checkpoints. The existing backend cannot round-trip
  stateful physics in the checkpoint's auxiliary arrays.
  [`model_driver.py:9528`](../../../packages/coupler/legoesm/driver/model_driver.py#L9528).

- ICON-NH. The active branch requires a conservative transport for changes
  to moist layer mass and allows only the reported sedimentation path.
  ICON TTE mixes all moist-air variables and its column tendencies do not
  provide the moist transport contract needed by `ICONColumnModel.apply_tendencies`
  and `component_factory._icon_moist_refusals`.
- Nonhydrostatic CD-grid. Its stage callback discards updated PhysicsState.
- Lean FV3-duo. This dynamics and Held-Suarez loop owns no column carry.
  The FV3-duo column driver runs ICON TTE.
- SPEEDY. Its separate physics driver has no TTE carry.
- Coupled ice/lake flux handback. The coupler publishes aggregate fluxes
  without the tile skin state and exchange conductances required by ICON TTE.
- Lat-lon MPI gathered checkpoints. The existing stateful-turbulence
  checkpoint guard in `ModelDriver.save_checkpoint` refuses rank-local
  columns because the writer does not gather or scatter those arrays.
  [`model_driver.py:9367`](../../../packages/coupler/legoesm/driver/model_driver.py#L9367),
  [`model_driver.py:10768`](../../../packages/coupler/legoesm/driver/model_driver.py#L10768).

## Main issues seen

`test_turbulence_lists_cover_every_resolvable_scheme` fails on main at
`050c8a21bd` because the CLI offers `ifs_vdf` and the test's
`_TURBULENCE_SCHEMES` list lacks it. This branch leaves that pre-existing main
issue open. On 2026-12-20, this branch added `icon_vdiff` to the list.

## Remaining routines (stream small-rem, 2026-12-21)

Each of the 15 unported `nwp_vdiff` routines has a voted not-applicable record. Votes: Claude, GLM (glm-5.4) and codex, all `a`, in `/burg-archive/glab/users/pg2328/_codex_icon_review/small-rem/vote1.txt` (codex job 11902664).

| vote | routines | decision |
|---|---|---|
| Q6 | `vdiff_init`, `vdiff_cleanup` (mo_turb_vdiff.f90:109,136), `init_vdiff_solver`, `cleanup_vdiff_solver` (:1216,:1302), `lookup_error_` (mo_turb_vdiff_diag.f90:1322) | N/A framework. Process-global initialization and reference counting, solver index-table allocation (the port uses static indices, rule P7), and lookup-failure abort reporting. No numerics. |
| Q7 | `sfc_exchange_coeff` (mo_turb_vdiff_diag.f90:580), `stability_function_mom`/`_heat`, `businger_mom`/`_heat` (mo_turb_vdiff_sma.f90:1795–1890) | N/A, user decision: surface exchange coefficients, bottom values and roughness come from the repo surface code (round-1 V2). |
| Q8 | `atm_exchange_coeff3d` (:77), `diffuse_hori_velocity` (:1097), `diffuse_vert_velocity` (:1306), `diffuse_scalar` (:1639) | N/A. These are reached only when `turb = VDIFF_TURB_3DSMAGORINSKY` (mo_turb_vdiff.f90:542, :2400). User decision: TTE is the only selectable mode and Smagorinsky is not selectable. Supersedes round-1 V8 ("defer until PR #2964"). Porting them would need a new user mode, which is a user question. |
| Q9 | `vdftofdc` (mo_vdftofdc.f90:24) | N/A. No caller in ICON 2026.10 (round-1 V1). IFS twin `turbulence/ifs_vdf.ifs_tofd_coefficient` differs (alpha 27 fixed, `RVDIFTS*PTMST`). |
