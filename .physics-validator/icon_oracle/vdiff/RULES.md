# ICON NWP/AES TTE vertical diffusion

Oracle pinned to ICON release-2026.10-public, commit
`7de853356c97db40d9f57105c58e72c3bf822cb0`. Build and bank with
`bash scripts/cluster/icon_physics/build_run_vdiff_oracle.sbatch`. The C ABI
calls the gfortran 10.2.0 CPU code at `-O0 -ffp-contract=off`, in working
precision (binary64). File and extracted span hashes are in
[extract_manifest.txt](banked/extract_manifest.txt). The [bank](banked)
contains one NPZ per column and the [coverage report](banked/coverage.txt).
The instrumented build must reproduce the regular build byte-for-byte before
its coverage is reported.

The [verification record](banked/verification.txt) contains per-routine ULP
results, the failing mutant, the budget result, and the full pytest summary.
The bank covers 16 columns at 10 and 47 levels. The compiled closure takes the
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

## Votes

Codex and Claude approved the choices below. GLM was unavailable.

| ID | Decision |
|---|---|
| V1 | Omit `vdftofdc`. No ICON 2026.10 caller. IFS twin `turbulence/ifs_vdf.ifs_tofd_coefficient` uses fixed alpha 27 and `RVDIFTS*PTMST`. |
| V2 | Omit surface exchange, stability and Businger functions. The repository surface layer supplies exchange and fluxes. |
| V3 | Omit horizontal diffusion. The dycore provides shear/deformation via one shared helper from `feat/icon-physics-turbdiff`. |
| V4/V5 | Defer `atm_exchange_coeff3d` and `diffuse_vert_velocity` column portions until the AES TMX PR #2964 merges. |
| V6 | Reuse the shared Louis factor and add the ICON evaluation order when needed for bitwise agreement. |
| V7 | Port ECHAM matrix setup, RHS elimination/back-substitution and Richtmyer conversion locally. |
| V8 | Reuse TMX `stability_term_classic` and `thomas_solve(operation_order="icon_tdma")` in the deferred lane. Omit the horizontal and surface portions. |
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
`64 * eps(float64) * column_inventory / dt`, in the units of its surface
flux. Both hard and smooth modes use the same bound. The 1e-16 and 1e-13 s probes certify the two hard TTE floor arms.
Their cancellation-dominated tendencies are outside the budget test.

## KNOWN DIFFERENCES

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

## Pending votes

- Public data layout — pick leading independent columns and top-first profiles, ICON's seven matrix/variable slot conventions, and three-level minimum. Alternatives are a column-only/vmap API or named per-variable matrix blocks.
- Surface coupling — pick explicit unscaled factor and bottom fields, optional NWP test-case fluxes, zero-based tile indices, independent JSBACH and momentum optionals. Alternatives are surface-layer reconstruction or a single combined boundary API.
- TTE config fields — pick all ICON namelist defaults, computed derived coefficients and excluded training classification for the standalone port. Alternatives are exposed closure tiers with voted bounds, or retain only consumed fields.
- Forcing and saturation — pick static `iaes` boolean, NWP default Tetens, AES Hermite knots evaluated on demand, and static top-height gate. Alternatives are an integer forcing enum, alternate NWP Tetens coefficient option, or a stored AES lookup array.
- Compiler math — pick glibc hooks in the comparator and native JAX in the port. Alternatives are a backend-specific bitwise math implementation or a tolerance-based native comparison.
- Relative limiter width — pick 0.01. Alternatives 0.001 or separate classes for floors and caps.
- Ri width — pick 0.01, centered kinetic partition, one-sided Louis and stable production weights, and C1-scaled buoyancy root. Alternatives 0.001 or separately smoothed terms.
- Temperature width — pick 0.1 K centered at freezing and a relative extension cap with the same local width. Alternatives 0.01 K or a one-sided phase band.
- CBL widths — pick 1 J/kg and 1 m with compact crossing and dynamic-veto weights. Alternatives narrower 0.1-unit bands or a spline reconstruction of the crossing.
- Ocean fraction presence width — pick 1e-9 with a one-sided band above zero. Alternatives 1e-10 or a symmetric band.
- Invalid or degenerate data — pick zero height if no CBL crossing, per-column Coriolis in fixed-flux mode, finite limiting viscous term at zero drag, and NaN for invalid AES lookup temperature. Alternatives are runtime input checks or mirroring the framework aborts.
- Reserved solver slots — pick explicit positive zero in both languages. Alternatives are masking the unfurnished slots or banking sentinels.
- Fixture design — pick the deterministic column families in `fixtures.py`, two depths, two tracer counts, three tiles, prescribed stresses, frozen/mixed-phase/cloud cases, and edge probes for the TTE and CBL switches. Alternatives are ICON SCM profiles or a seeded profile ensemble.
- Gap metric — pick maximum absolute per case and output, measured with native JAX, with per-component splitting where units differ. Alternatives are per-level gaps or normalization by a column reference magnitude.
- JIT tolerance — pick rtol 2e-12, atol 2e-11, and 1e-9 W/m² absolute for cancellation in layer heat convergence. Alternatives are explicit x64 SSE-only JIT tolerance or an input-scale roundoff bound.
- Gradient check — pick first-order forward/reverse `check_grads`, eps 1e-5 on scaled probes, rtol 2e-4 and atol 2e-8, plus a 1e-6 relative derivative-change check and one compiled end-to-end reverse pass. Alternatives are an FD-step sweep or denser band sampling.
- Conservation — pick 64 x64 eps times inventory divided by timestep, with the two cancellation-dominated floor cases excluded from flux budgets. Alternatives are measured physical-unit absolute tolerances or a compensated analytical residual test.
- Coverage policy — pick gfortran branch instrumentation plus observable MIN/MAX arm counts and an isolated coefficient mutant on `unstable10`. Alternatives are a separate branch-instrumented lowering probe or a bottom-pivot mutant.
