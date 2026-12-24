# ICON TKESV turbulence scheme: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_tkesv`, ICON release-2026.10-public 7de853356c, `inwp_turb = 7`:
`src/atm_phy_schemes/mo_turb_tkesv.f90` (5888 lines, 19 routines) and `mo_data_tkesv.f90` (compile-time switches and
constants, no routine). A column turbulence closure with prognostic turbulence kinetic energy (TKE), liquid-water
potential temperature variance `tt`, total-water variance `qq` and their covariance `qt` on half levels, algebraic
fluxes, a statistical cloud scheme for the buoyancy terms, and implicit vertical diffusion of u, v, T, qv, qc.

**State: stages A (compiled oracle, banked fixtures, coverage) and B (hard-form JAX port, bitwise on the whole bank) done.** The port is
`packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_tkesv.py`; the only existing file changed is
`packages/core/legoesm/timestepping/tridiagonal.py` (one new `operation_order`, T8). The smooth differentiable default (stage C) does not
exist yet. Nothing is wired. TKE and the three (co)variances are plain inputs and outputs of the kernel;
surface fluxes, the tile-aggregated lower boundary values `lbc_*`, `tvm`, deformation and divergence are plain inputs
(coordinator note of the scope vote; atmosphere only, user decision 2026-12-23).
The argument `tke` is TKE itself [m2 s-2], not the turbulent velocity scale `sqrt(2 TKE)` that ICON's `turbdiff` / `turbtran` carry
(the interfaces convert, `mo_nwp_phy_init.f90:1741, 1798`).

## Routine table

Every SUBROUTINE / FUNCTION of the scheme's files (`docs/icon_port/schemes/nwp_tkesv.json` is the same table for
machines). "Dead" = not reachable with ICON's compile-time PARAMETER values (`mo_data_tkesv.f90:90-159`:
`l_tkesv`, `l_sflight`, `l_tkmintro`, `l_tkminstr`, `l_tkeshshr`, `l_tkessso`, `l_timesmth_var` true; `l_inilight`,
`l_qtprog`, `l_tclsflx`, `l_tvm_sfcflx` false; `i_lengthtype = iBlackadarN`, `i_sgscld = iBechtold`; all implicitness
factors 1; `k_st = 2`). The values are banked as compiled in `banked/consts.json`.

| line | routine | decision |
|---|---|---|
| 343 | `turb_tkesv` | port |
| 2716 | `init_turb_tkesv` | port |
| 3459 | `init_light_turb_tkesv` | not applicable, dead: called only if `l_inilight` (`mo_nwp_phy_init.f90:1749`) |
| 4489 | `stabfun_tkesv_light` | port |
| 4662 | `cubic_equation` | not applicable, dead: no call site in ICON |
| 4786 | `tridiag` | port |
| 4886 | `coef_tridiag` | port the boundary arms the reached callers pass: upper `'Dirichlet'`; lower `'Dirichlet'` (half and full levels) and `'Neumann'` |
| 5150 | `sgscld_b95` | port |
| 5272, 5404, 5510 | `sgscld_dblgauss`, `sgscld_gauss`, `sgscld_cnb95` | not applicable, dead: `i_sgscld = iBechtold` |
| 5604-5787 | `Rstab3`, `Pstab3a`, `Pstab3b`, `Qstab3`, `QQ3`, `Rstab2_5` | not applicable, dead: called only under `.NOT. l_sflight` (:1528-1855) or from `init_light_turb_tkesv` |
| 5820, 5853 | `Pstab2_5`, `Qstab2_5` | port (called at :3192 in the initialisation) |

Proof that they are dead: the dispatch above, and the coverage build, in which every line of the dead arms inside
`turb_tkesv` is removed by the compiler (no executable line) and no dead routine is entered. Called but not rows of this
scheme: `sat_pres_water`, `spec_humi`, `dqsatdT` (`mo_thdyn_functions.f90:94, 130, 203`), see "Port".

## Port (stage B)

`icon_tkesv.py` holds ICON's arithmetic in ICON's order with ICON's routine names; `init_turb_tkesv` and `turb_tkesv` take and return whole
`(ncol, level)` arrays. Structure that differs from the Fortran, none of it arithmetic: the mean-state part both routines share is one
function (`_column`), the matrix routine works on the solved levels only, levels ICON does not write are not returned (T14).

Search before building (RULE 4), at origin/main 3c03e98cc0: `grep -rln -i -E 'tkesv|ttvar|qqvar|qtvar|mironov|machulskaya|sgscld|cuijpers'
packages src/legoesm tests docs/icon_port` finds nothing, so there was no TKESV code. Pieces of it, each measured on the bank
(`compare_port.py`, options `--mutant repo_...`):

| ICON | repo candidate | measured | used |
|---|---|---|---|
| `sat_pres_water` | `icon_switches.tetens_vapor_pressure` (takes the coefficients) | bitwise, both coefficient sets | yes |
| `spec_humi` | `icon_aes_graupel.icon_aes_specific_humidity` | bitwise | yes |
| saturation coefficients | `icon_graupel.icon_graupel_coefficients` (`itype_satpres` 1, 2; raises on others) | bitwise (`consts.json`, `thermo_sat2`) | yes |
| `dqsatdT` | `icon_aes_graupel.icon_aes_dqsatdT` | bitwise for set 1; set 2 differs (1 kernel array, 25 call outputs), because its coefficients are fixed to set 1 | no, two lines with the coefficients as arguments |
| `tridiag` | `thomas_solve(operation_order="icon_tdma")` | not bitwise: last-bit differences wherever it is used (T8, `t8_last_row`) | extended by the order `"icon_tkesv"` |
| :1868-1911 | `icon_turb_diffusion.tkv_minimum` | last-bit differences on `sweep_tkred` (4 of 18 output arrays) and `sweep_smooth` (5), bitwise on the older files; it also has a molecular floor TKESV lacks | no (T13) |
| MAX, MIN | `icon_switches.fmax_gf10`, `fmin_gf10` | bitwise | yes |

## Oracle

* `prepare.py` writes the compiled variants of `mo_turb_tkesv.f90` from the pinned file; each edit replaces one asserted
  line, so line numbers stay ICON's. `oracle`: only the line `PRIVATE` (:305) also makes the six private routines and two
  constants PUBLIC. All other ICON files are compiled as they are (`git show 7de853356c:<path>`; sha256 in the manifest).
  `stubs.f90` replaces `mo_exception` (`finish` stops the program with an error); it holds no ICON arithmetic.
* `oracle_wrapper.f90`: BIND(C) entries that set ICON's run-time variables (saturation coefficients through
  `init_satpres_coeffs`, the four minimum diffusivities of `mo_turbdiff_config`) and forward the arguments as ICON's
  interfaces pass them (`mo_nwp_turbdiff_interface.f90:888-955`, `mo_nwp_phy_init.f90:1774-1794`).
* `run_oracle.py`: calls on fresh copies, inputs checked unchanged, INTENT(OUT) arrays pre-filled with a payload NaN.
* Job: `scripts/cluster/icon_physics/build_run_tkesv_oracle.sbatch`, gfortran 10.2.0, five builds:

| build | difference | required result |
|---|---|---|
| `oracle` | `-O0 -g -ffp-contract=off` | the banked outputs |
| `r8` | `+ -fdefault-real-8` | control: bitwise equal, except the 15 `turb_tkesv` files with `hdiv /= 0` (see T1) |
| `lit` | literal :794 written in working precision, no flag | bitwise equal to `r8` everywhere, so :794 is the only default-REAL effect |
| `cov` | `+ --coverage` | bitwise equal; line and branch coverage |
| `instr` | MAX, MIN and the masks of MERGE counted in the reached routines, local arrays copied out | bitwise equal; `census.txt`, `trace_*.npz` |

Elements ICON does not write (they keep the sentinel, checked exactly): `tkvm`, `tkvh`, `edr`, `tet_flux`, `vap_flux`,
`liq_flux` at the surface level `ke+1`; `tket_hshr` at levels 1 and `ke+1`; `tkvh` at level 1 in the initialisation if
`tkvm` is absent (:3262). In `kernels.npz`: the solver results above the first solved level (`k <= kst`, fourth entry of
`SOLVES` in `fixtures.py`) and levels 1 and `ke+1` of the stability functions.

## Fixtures (24 columns x 40 levels unless noted; votes A4-A6)

The atmosphere is the ten regime columns of `../turbdiff/fixtures.py` plus fourteen variations (free convection without
shear, neutral layer, strong shear, 12 K and 25 K inversions, tropics-mask edges, strong deformation, accelerating SSO
tendency, deep cloud, very cold and dry, upper jet, `gz0 = 0.01` and `gz0 = 0`, jagged profile). Files in `banked/`:

| file | content |
|---|---|
| `init`, `init_omit1`, `init_omit2`, `init_satpres2` | `init_turb_tkesv`: all, no, one optional output; second saturation coefficient set |
| `init_ri` | dry columns with one nominal Richardson number each below 3 km, -10^4 to 100, no shear above; three other profiles reach the upper clips |
| `init_aligned` | one jump per column along the saturation curve, so the variance of the saturation deficit cancels to round-off of either sign (clips :3333, :3334) |
| `step_01`, `step_02`, `step_30` | `turb_tkesv` in a feedback run of 30 steps of 60 s started from `init` (surface fluxes, density and Exner pressure held fixed) |
| `sweep` | random TKE and (co)variances, including unrealisable covariances, variances above the upper limits, zero variances |
| `sweep_*` | one option changed each: `kstart_moist` 1, no dissipation heating, optional outputs absent (all / the flux group incomplete), no stratospheric minimum, ICON's global minimum diffusivities, second saturation set, dt 360 s, `hdiv = 0`, minimum diffusivities with generic reduction factors (`sweep_tkred`) and the same over smooth land with generic tropics masks (`sweep_smooth`; both added in stage B, votes D1, E1). They store only the inputs they change; `meta.json` names the file with the others |
| `edge` | 12 columns with exact special values: no turbulence at all, dry, calm, Ri = 0, TKE = 1e60, cloud water = 1e-25, covariance without variances, ... |
| `kernels` | direct calls of the saturation functions, `stabfun_tkesv_light`, `sgscld_b95` (exact ties, the 0/1 scheme), `coef_tridiag` + `tridiag` in the five used forms, `Pstab2_5` / `Qstab2_5` |
| `trace_step_02`, `trace_sweep`, `trace_edge` | 82 local arrays of `turb_tkesv` (key `<name>@<first level, 1-based>`), to localise a first divergence |
| `consts.json` | every constant the reached routines read, as compiled (hex) |
| `census.txt`, `coverage.txt`, `minmax_sites.txt`, `manifest.txt` | arm counts per MAX / MIN / MERGE site; gcov; operand order and libm calls; provenance |

Size: 3.6 MB in 32 files.

## Translation rules and their audit records

Span = lines of `mo_turb_tkesv.f90` unless another file is named. "Caught" names the planted one-site change of the port that the bank
rejects (`compare_port.py --mutant`, jobs under Evidence): it shows that the bank can see the rule being broken.

| id | Fortran pattern and span | assumptions (guard) | emission | evidence | known failure conditions |
|---|---|---|---|---|---|
| T1 | `d_m**(1./3.)` (:794), exponent without kind | default REAL is 4 bytes in ICON's build | exponent `float(np.float32(1/3))` | `c_tke`, `c_m`, `b_m` equal the compiled values; caught `t1_exponent` | a build with `-fdefault-real-8` (15 files change) |
| T2 | `EXP(cpd_o_rd*LOG(x))`, `cpd_o_rd = 1/rd_o_cpd` (:915, :972, :1119, :2568, :3054); `EXP(rd_o_cpd*LOG(ps/p0ref))` (:1007, :2199) | `x >= 1e-25` | the same with the `_exp`, `_log` hooks; the factor is 3.4999999999999996, the same double as `cpd/rd` | caught `t2_exner_exponent` (3.5) | XLA's own exp and log differ from glibc's in the last bits (below) |
| T3 | `x**2`, `x**3` (:2085-2094); `c**(-cn2o3)` (:2109) | -O0 object code: products (`__powidf2` for the cube), libm `pow` | `x*x`, `x*x*x` (`(x*x)*x` and `x*(x*x)` are the same number); `_pow` hook | caught `step_t3_cube` (cube through `pow`) | another optimisation level may expand powers differently |
| T4 | `MAX(a, b)`, `MIN(a, b)`, 152 sites with MERGE | no NaN in the domain | `fmax_gf10`, `fmin_gf10` (first operand if strictly larger / smaller, else the second). The operand order can only show on a tie of +0 and -0, so where one operand is the constant 0 the order follows the object code (`minmax_sites.txt`): the variable is returned on a tie at :1283, :2554, :2580, :3333, :4588, :5221, :5227 (`fmax(0.0, y)`), the constant at :2066, :2566 (`fmax(y, 0.0)`) | bank bitwise | the bank does not see this order: swapping :2554 changed no output (job 11933391) |
| T5 | `MERGE(a, b, mask)` with scalar arguments | gfortran 10.2 -O0 evaluates only the selected side (object code of :4579, :5084) | `jnp.where` with a safe argument on the other side: Python loop for `tke2` (:4579), level slices for `hwght(:,1)` (:930, :3002), `rho_fl(:,ke+1)` never indexed (:5047, :5083, :5084), `rcld` and `th_l_th_v` replaced by 1 where not used (:5218, :1449), `exp` of a non-positive argument (:5230) | bank bitwise, all results finite | none known |
| T6 | `+ omimpl*(...)`, `omimpl = 1 - impl = 0`, and the factors `impl` (:5037-5124) | all callers pass `impl = 1`; finite operands | left out (vote P6) | every solve of the bank bitwise, zeros included | a result of exactly -0 plus the term +0 would be +0 in ICON; a non-finite operand would give NaN |
| T7 | `coef_tridiag` (:4886-5133) | half-level fields use `m_coef = m`, full-level fields `m + 1` | `dr*p*coef` left to right; `1 + (pp + qq - lin*dt)`; the wind equation has its own order (:5107); `coef(:,ke+1)`, unset in ICON and unused, is never read | caught `matrix_order`, `neumann_order` | `kstart_moist >= ke`: refused with ValueError (vote P10) |
| T8 | `tridiag` (:4786-4873) | pivots `1 + diffusion > 0` | `thomas_solve(-a, c, -b, f, operation_order="icon_tkesv")`: `"icon_tdma"` with the last row divided by its pivot | caught `t8_last_row` (`"icon_tdma"`) | none in the domain |
| T9 | arrays reused under the same name: `tau_e`, `tkvm`, `diff_sclr` (:2364-2369), `t_tens` (:2526-2541), `q_t`, `th_l` (:2566, :2603) | | new names, or rebinding after the last use | caught `step_old_tau_e` | none known |
| T10 | `ABS((SIGN(1, svar) + 1)*0.5)` (:5212) | reached only by a direct call of `sgscld_b95` | `copysign`; cover and water are 0 when the water is below 1e-25 (:5244) | `kernels.npz`, `cloud` | the sign of a zero `svar` cannot be seen |
| T11 | saturation coefficients, `c5les = c3les*(tmelt - c4les)` | run-time variables | computed in `closure` in the same order | `consts.json`; `thermo_sat1`, `thermo_sat2`; caught `dqsat_two_divisions` | none known |
| T12 | PARAMETERs local to `init_turb_tkesv` (:2793-2803) | not in `consts.json` | `_TKEMAX_INI = 1e2`, `_TTVARMAX_INI = 1e2`, `_TAUMAX_INI = 1e3`, `_RIMAX_INI = 0.95`, `_RIMIN_INI = -1e2`, `_GM2LRG_INI = 1e10`; smoothing always on | the `init*` files reach every one of them (`census.txt`) | none known |
| T13 | minimum diffusivities (:1868-1911) | | ICON's order `((tkred_sfc_h*tkred_sfc)*4e-3)*dz`; the repo's `tkv_minimum` multiplies in another order and has a molecular floor | caught `minimum_order` and `minimum_order_ramp`, only on `sweep_tkred` and `sweep_smooth` | none known |
| T14 | INTENT(OUT) elements ICON never writes | | not returned: `tkvm`, `tkvh`, `edr`, `tet_flux`, `vap_flux`, `liq_flux` have shape `(ncol, ke)` (half levels 1..ke), `tket_hshr` `(ncol, ke-1)` (half levels 2..ke, so element 0 is half level 2) | `compare_port.py` stops if a compared element carries the unwritten mark | a caller must not index these arrays with ICON's level number |

Other planted changes, all caught: `half_level_weight`, `column_gradient_sign`, `deficit_covariance_sign`, `buoyancy_order`, `cloud_tail`, `cloud_tie`,
`stabfun_order`, `stabfun_iterations`, `pstab_term`, `qstab_term`, `step_flux_sign`, `step_filter`, `step_qv_limit`, `init_filter`, `init_discriminant`.

Order of operations worth noting: the stability functions are doubled (scalars, Ri < 0, :1915) and multiplied by 0.4
(momentum, Ri > 0, :1999) before the minimum diffusivities; the TKE equation uses diffusivities of the old TKE, the mean
fields those of the new one; the time filter (factor 0.9, :2677-2688) comes last and rewrites `tke_tens`.

## UNCOVERED (never "passing")

All 890 executable lines of the reached routines run, except:

* :1174, the 0/1 cloud branch inside `turb_tkesv`: unreachable, because `ss >= 1e-25` makes `sig = SQRT(ss) >= 3.2e-13 > 1e-25`.
  The same branch of `sgscld_b95` is covered by the direct calls.
* :2407-2409, an error exit behind a comparison of two literals.
* :5030-5041, upper boundary `'Neumann'` of `coef_tridiag`: no caller passes it. Not ported.

MAX / MIN operands never returned (`census.txt`; dead arms not repeated here):

* :1466, inside the side of a `MERGE` that `l_sflight = .TRUE.` never selects.
* `MAX(Exner, 1e-25)` at :915, :972, :1119, :2568, :3054: would need an Exner pressure below 1e-25.
* :3149 `MAX(Gm2 c^2, 1e-25)`: never, over Richardson numbers from -10^4 to 100 and the shear-free columns.
* :4588 `MAX(discr, 0)`: the negative side needs a negative quadratic form, but with the compiled constants
  `2AB = 0.04668 > cl4S2N2 = 0.04587` it is positive definite. The last term is `Pt >= 0` times
  `1 + c1 N2tau2 + c1 Ctt cs1 S2tau2` (:4585), which stays above 0.50: the equilibrium TKE of the previous iteration bounds
  `N2tau2 >= -2/((7/3) c1 + c2) = -6.35` (:4587-4589), and `c1 = 0.0778`. Only the tie at 0 occurs (arithmetic, not a run).
* :3078, :3180, :3182, :3217, :2634, :5221, :5227: excluded by an earlier clip or by the sign of the argument (:3182 would
  need TKE above 1e52).

How much of the port's arithmetic the bank can see (`compare_port.py --sweep`, jobs 11934146, 11934147, commit a7ff597d49): one at a time, every `+` and `-` was turned into the
other one, every `a*b*c` into `a*(b*c)` and every `a*b/c` into `a*(b/c)`. Of 503 changes 415 are
seen, 2 stop with an error (array sizes) and 86 are not seen.
Not seen, and therefore READ against the Fortran line, not measured:

* the sign between the two terms of `cs1_lt` and `cs2_lt` (`mo_data_tkesv.f90:438-439`): the second term is 0, because `cpts2 = 1`;
* product orders that round alike for the shipped constants (in `closure`, `stabfun_tkesv_light`, `pstab2_5`, `qstab2_5` and the Richardson-number
  polynomials of `init_turb_tkesv`); they would matter if a constant were changed, and then ICON's own result would have to be recomputed;
* `akt*gz0/grav`, `cpd*rho_s*EXP(..)` (:2199), `0.5*(..)*dt/(tau*cpd)` at the lowest level (:2538), `dr_qq*dt*tvm*low_bc/dz_2` (:5107, :5108),
  `tkmmin_strat*MIN(x4, x4i)*fakt` (:1895; exact with ICON's 4.0);
* factors 2, 4, 0.5, 1 and 0 or 1 masks, whose place cannot change a result.

Not exercised: mixed or single precision, OpenACC (the scheme has none), more than one block, ICON's own trajectory (the
feedback run is not coupled to `turbtran` or to the surface scheme), NaN inputs (ICON defines no behaviour for them), optimised compiler flags,
and `kstart_moist >= ke`: `tridiag` would then start at the last level and read `beta(ke-1)`, which it never set (:4836-4859).

## Votes (author Claude / GLM / codex; majority of three)

Prompt `vote_a.md`, answers `vote_a_glm.out` and `vote_a_codex.out` (job 11932121) in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_tkesv/`. (a) is the author's pick.

| id | decision | votes | result |
|---|---|---|---|
| A1 | whole ICON files, one visibility edit, stub `mo_exception` (a) / sha-checked spans (b) | a/a/a | a |
| A2 | `-fdefault-real-8` control with an exact list of files that must differ, plus the literal control (a) / record differences only (b) | a/a/a | a |
| A3 | extra instrumented build: MAX / MIN / MERGE census and local arrays (a) / none (b) | a/a/a | a |
| A4 | regime columns, 30-step feedback run at 60 s, random sweep, edges, direct calls (a) / random states only (b) | a/a/a | a |
| A5 | nine option variants on the sweep (a) / defaults only (b) | a/a/a | a |
| A6 | exact edge values including TKE = 1e60, no NaN inputs (a) / leave the `tau` clip UNCOVERED (b) | a/a/a | a |
| A7 | payload-NaN prefill of INTENT(OUT) arrays (a) / zero fill (b) | a/a/a | a |
| A8 | 8 routines ported, 11 dead ones not; only the used boundary arms of `coef_tridiag`; repo saturation helpers if bitwise (a) / all arms (b) | a/a/a | a |
| A9 | variants store what they change, bank below 6 MB (a) / self-contained files (b) | a/a/a | a |
| A10 | file names (a) / other (b) | a/a/a | a |

Choices made while building, voted afterwards (`vote_b.md`, `vote_b_glm.out`, `vote_b_codex.out`, job 11933081):

| id | decision | votes | result |
|---|---|---|---|
| B1 | two extra initialisation files, `init_ri` and `init_aligned` | a/a/a | kept |
| B2 | fixture numbers: seed 20261224, 30 steps, the 14 special columns, bulk surface fluxes, tile contrasts of the `lbc_*` inputs | a/a/a | kept |
| B3 | the r8 control names the files that must differ (13, now 15) | a/a/a | kept |
| B4 | `-g` in all builds | a/a/a | kept |
| B5 | 82 local arrays banked for three cases (1.1 MB) | a/a/a | kept |
| B6 | an empty bank fails unless `FIRST_BANK=1` | a/a/a | kept |
| B7 | the known never-executed lines are listed in `run_oracle.py`, any other one fails | a/a/a | kept |
| B8 | the PARAMETERs local to `init_turb_tkesv` are in rule T12, not in `consts.json` | a/a/a | kept |
| B9 | `kstart_moist >= ke`, a single level and optimised flags stay not exercised | a/a/a | kept |

Stage B, first round (`vote_c.md`, `vote_c_glm.out` = queue file `nwp_tkesv_voteC_1`, `vote_c_codex.out`, job 11933280):

| id | decision | votes | result |
|---|---|---|---|
| P1 | one module `turbulence/icon_tkesv.py`, ICON's routine names | a/a/a | kept |
| P2 | new `operation_order` `"icon_tkesv"` of `thomas_solve` instead of a private solver | a/a/a | kept |
| P3 | reuse `tetens_vapor_pressure` and `icon_aes_specific_humidity`, write only the derivative | a/a/a | kept |
| P4 | port TKESV's own order of the minimum diffusivities, measure `tkv_minimum` | a/a/a | kept |
| P5 | return only the levels ICON writes (T14) | a/a/a | kept |
| P6 | leave out the implicitness factors (all 1) and the terms they make zero | a/a/a | kept |
| P7 | leave out the unreachable branch :1174 | a/a/a | kept |
| P8 | `IconTkesvConfig` for the closure constants and namelist variables, module constants for numerical limits | a/a/a | kept |
| P9 | ICON's optional inputs are required, its diagnostics always returned | a/a/a | kept |
| P10 | ValueError for an unknown saturation set and for `kstart_moist >= ke` | a/a/a | kept |
| P11 | comparison without tolerance or exemption, glibc hooks, fixed XLA flags | a/a/a | kept |
| P12 | `tests/atmosphere/test_icon_tkesv_oracle.py` with subprocess comparison, planted changes, constants | a/a/a | kept |

Second round (`vote_d.md`, `vote_d_glm.out` = `nwp_tkesv_voteD_1`, `vote_d_codex.out`, job 11933440):

| id | decision | votes | result |
|---|---|---|---|
| D1 | bank one more variant of the sweep, `sweep_tkred` | a/a/a | done |
| D2 | keep TKESV's own order if `tkv_minimum` is not bitwise there (a) / in any case (b) | a/a/b | not bitwise: own order |
| D3 | `init_turb_tkesv(tke_sfc=...)` instead of ICON's INOUT array, of which only that level is read | a/a/a | kept |
| D4 | literals of `turb_tkesv` without a namelist entry are module constants, not config fields | a/a/a | kept |
| D5 | the test file runs the comparison once and 12 planted changes on the group that shows them | a/a/a | kept |

Third round (`vote_e.md`, `vote_e_glm.out` = `nwp_tkesv_voteE_1`, `vote_e_codex.out`, job 11933794):

| id | decision | votes | result |
|---|---|---|---|
| E1 | bank one more variant of the sweep, `sweep_smooth` | a/a/a | done |
| E2 | list the product orders no fixture shows as "read, not measured" | a/a/a | under UNCOVERED |
| F1 | (`vote_f.md`, `vote_f_glm.out` = `nwp_tkesv_voteF_1`, `vote_f_codex.out`, job 11934132) other numbers in the two variants: with `tkred_sfc` = 0.37 two product orders round alike at 138 of 140 heights, with 0.43 they differ at 43 of 118 | a/a/a | done |
| E3 | keep `compare_port.py --sweep` as an instrument outside the test suite | a/a/a | kept; codex: count changes that stop with an error separately, done |
Gaps the voters named. Done: the surface TKE is seeded; one incomplete optional group (`sweep_omit2`, `init_omit2`); the
sub-range `i_start = 4, i_end = ncol - 3` (checked in every run: inside bitwise equal to the full call, outside untouched);
the four consistency checks (:831-869) each stop a subprocess; accelerating SSO work (column 16). Refuted: "`hdiv = 0` does
not isolate the literal" (GLM): `c_tke` enters only through `wert = fakt*hdiv` (:2092) and `sweep_hdiv0` is bitwise equal
in the r8 build. Recorded above as not exercised: optimised flags, `kstart_moist >= ke`.

## Review record of the harness

Round 1 (codex at bd11c582c7, job 11932763, `review_a1_codex.out`: FIX; GLM at 13f4c0a000, gates only, `review_a1_glm.out`: FIX). Each finding was measured:

| finding | measurement | action |
|---|---|---|
| codex: the instrumented build called `MERGE` through a function, which evaluates both sides: `rho_fl(:,ke+1)` read past the buffer (:5084), unset `hwght`, `tke2` read; rule T5 said ICON does the same | object code of :4579 and :5084: a branch, only the selected side is evaluated. Right on all three | the mask is counted, `MERGE` stays the compiler's; T5 rewritten. The banked outputs never came from this build |
| codex: trace files compared only where both directories have them | right | `--traces` requires the same, complete set |
| codex: `--r8` accepts any change in an allow-listed file | right (hidden only by the literal control) | inputs must be equal except in the two feedback files, `tke_new` must differ, no missing key; planted input change rejected |
| codex: direct solver and stability calls only need some unwritten element | right | exact unwritten levels required |
| codex: the coverage gate accepts lost lines | right for a first run | any never-executed line outside the list under UNCOVERED fails |
| codex: T10, the sign of a zero `svar` is not visible in the output | :5244 resets cover and water | T10 rewritten |
| codex: `init_ri` columns do not have one Richardson number; `edge` column 5 had cloud water above `kstart_moist` | right | text corrected; cloud water only from `kstart_moist` down, `edge.npz` and `trace_edge.npz` re-banked |
| GLM: an empty `banked/` turns the reproduction gates off | right | fails unless `FIRST_BANK=1` |
| GLM: two empty provenance streams would compare equal | cannot happen with a written manifest | number of source hashes checked anyway |
| GLM: a dropped case, a dropped gcov file, a lost constant would pass; `lit` could be built with the r8 flag; key order | refuted: the bank fixes the file set, a missing gcov file returns 1, constants are compared as the union of keys, the log prints `source=lit flags='-O0 -g -ffp-contract=off'` with a library hash different from r8, the list is sorted | none |

Round 2 at 10ece98542 (codex job 11932950, `review_a2_codex.out`: **SHIP**, four RISK and four NIT lines). Shape and dtype changes now fail the
r8 control; `FIRST_BANK` must be exactly 1; T7, T10, T12, the positivity argument of :4588 and the list of unwritten kernel levels were
completed from its lines; evidence and handoff brought up to date. GLM on the gates at 8eedaf3abc (`vote_b_glm.out`): **SHIP**, its round-1 findings resolved. GLM on the rules (`review_a3_glm.out`): FIX, three BUG lines. T6 now says "finite operands"; T8 now
says that the port must divide; the third was the letter `dt` used twice in the prompt (time step and temperature contrast), not in the files.
Its RISK lines were checked: `d_m` is `REAL(wp)` (:793), the source writes `EXP(cpd_o_rd*LOG(..))`, Python reproduces the folded `c_tke`, `c_m`
and `b_m` bit for bit, and `c_eps_var`, `l2N2` do not change inside the iteration loop (:4574-4589). Re-check with these answers: **SHIP**.

## Evidence (stage A)

Logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_tkesv/`, build output in
`/burg-archive/glab/users/pg2328/_icon2_build/nwp_tkesv/out/<job>/` (libraries `build_*/liboracle.so`, planted failures `controls.log`).

| job | commit | decisive lines |
|---|---|---|
| 11932336 | 515c07ef93 | source of the banked files: `RESULT fixtures fix_oracle: 20 calls + kernels, 2248362 bytes; problems: none`, `ORACLE_JOB_DONE` |
| 11932858 | 13f4c0a000 | after review round 1; source of the current `edge.npz`, `trace_edge.npz`, `census.txt`, `coverage.txt`, `manifest.txt`. Ended in `ORACLE_JOB_FAILED` because these five differed from the older bank, as intended by the fixture change: `edge.npz: 2 differ: in_qc out_qv_tens`; all other gates passed |
| 11932993 | 8eedaf3abc | last run, with the current bank in the tree: `RESULT compare-r8 fix_oracle vs fix_r8: 388/564 arrays of 21 files equal, BITWISE except exactly the expected files`; `RESULT compare fix_lit vs fix_r8: 564/564 arrays of 21 files equal, BITWISE`; the same line for `fix_cov` and `fix_instr` against `fix_oracle`; nine `RESULT planted failure (...): rejected`; four `RESULT guard ...: stops the run`; `RESULT coverage of the 11 routines called dead: none entered, 434 executable lines never executed`; `RESULT coverage: never-executed lines outside the known unreachable ones: none`; `RESULT compare bank vs banked: 810/810 arrays of 24 files equal, BITWISE`; `ORACLE_JOB_DONE` |

## Evidence (stage B)

Logs in the same directory; the comparison runs with `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`, x64, glibc `exp`,
`log`, `pow` through the hooks of the port, jax 0.9.1.

| job | commit | decisive lines |
|---|---|---|
| 11933365 | c6427ac1d9 | first run of the port, on the bank of stage A: `RESULT port-vs-oracle (hard, libm=True, mutant=None): 403/403 arrays, ALL BITWISE`. No mismatch had to be localised |
| 11933389-91 | 8edfc21e8b | 24 planted changes and two repo helpers on the whole bank: 19 of 26 caught. Not caught: four that do not change the arithmetic (`(x*x)*x`, `a+b`, `4*(k*d)`, `cpd/rd`) and the sign of a zero (T4), all five replaced by real changes; and `minimum_order` and the repo's `tkv_minimum`, a blind spot of the bank (votes D1, E1, F1) |
| 11933388 | 8edfc21e8b | XLA's own `exp`, `log`, `pow` instead of glibc's: 141/403 bitwise; largest relative difference per output 2.8e-11 (`t_tens`, near-zero tendencies; 6.3e-16 K/s absolute), 1.4e-11 (`qv_tens`), 7e-15 (`tkvm`), 3.7e-15 (`tke_new`) |
| 11934144 | a7ff597d49 | the port on the final bank: `RESULT port-vs-oracle (hard, libm=True, mutant=None): 439/439 arrays, ALL BITWISE`, `EXIT=0` |
| 11934145 | a7ff597d49 | `tests/atmosphere/test_icon_tkesv_oracle.py`: `40 passed` |
| 11934148-50 | a7ff597d49 | the 25 planted changes and the two repo helpers of the reuse table, each on the whole bank: 27 of 27 `NOT BITWISE`, exit status 4 |
| 11934146-47 | a7ff597d49 | `--sweep`, all 8 parts: 503 changes, 415 seen, 2 stop, 86 not seen (list under UNCOVERED) |
| 11934151 | a7ff597d49 | oracle job on the final bank: `RESULT compare-r8 fix_oracle vs fix_r8: 408/608 arrays of 23 files equal, BITWISE except exactly the expected files`; `lit` against `r8`, `cov` and `instr` against `oracle`: `608/608 ... BITWISE`; `RESULT compare bank vs banked: 854/854 arrays of 26 files equal, BITWISE`; `ORACLE_JOB_DONE`. The runs that made the two new files (11933448, 11933799, 11934134) ended in `ORACLE_JOB_FAILED` only because the bank did not hold them yet; all older `.npz` files came out with identical bytes |
| 11933801 | c19f22ace4 | existing solver tests with the new `operation_order`: `114 passed` |
| 11933802 | c19f22ace4 | ICON TMX tests, bitwise users of `"icon_tdma"`: `38 passed` |

The first run (11932241) ended in `ORACLE_JOB_FAILED` on one gate of the harness itself: the wrapper of the `lit` build reported the
constants of the unedited source. Each variant now carries its own copy; the arrays were bitwise equal in both runs.

## HANDOFF

* Branch `feat/icon2-nwp_tkesv`. Last commit that changed code, harness or bank: a7ff597d49 (compare 11934144, tests 11934145, oracle 11934151). Later commits are records only, unless this line says otherwise.
* Done: stage A (oracle, bank, coverage) and stage B: the port `turbulence/icon_tkesv.py`, `thomas_solve(operation_order="icon_tkesv")`,
  `port/compare_port.py`, `tests/atmosphere/test_icon_tkesv_oracle.py`, two more oracle variants, votes P1-P12, D1-D5, E1-E3, F1. Evidence above.
* Next: stage C, the smooth differentiable default.
  1. Switch sites: `census.txt` lists all 152 MAX / MIN / MERGE sites with the operand counts; the plain IFs on traced state are :1153, :1442, :1447, :1874
     (roughness; `l_pat` is static) in `turb_tkesv` and :5209, :5219, :5224, :5244 in `sgscld_b95` (:1147 is not ported, vote P7). In the port they are the
     calls of `fmax`, `fmin` and `jnp.where`; selections by level (`moist`) and the height ramps of `minimum_diffusivities` depend on the grid only.
  2. The hard form already keeps unselected branches finite (`sigma`, `th_l_safe`, `exp` of a non-positive argument), except `sqrt` of 0
     (`-bvf` in the length scale, `discr`, the initialisation's Richardson-number root for Ri > 0.95, NaN in the unselected side) and
     `tke / tke2`: check them under reverse mode.
  3. The closure constants are plain Python floats of `IconTkesvConfig`; `closure(cfg)` is written so that they can be traced (read, not run) except `itype_satpres`
     and the static test `tkhmin_strat > 0 or tkmmin_strat > 0`.
  4. Not there yet, on purpose: `__physics_contract__`, `__param_spec__`, the widths, the flags in `docs/icon_port/schemes/nwp_tkesv.json`. Until then the rule checks of
     the brief are red for this module in exactly two places, `test_physics_contracts.py` (no contract) and `test_param_specs.py` (no spec), and in
     `test_no_formula_reimpl[exner_potential_temperature]`, known red on main (job 11933803, c19f22ace4: `3 failed, 15524 passed, 4 skipped`).
  5. After any change of the port or the bank run `compare_port.py` and the test file; `--mutant`, `--only`, `--sweep` are described in its docstring.
* Open votes: none.

### OPEN FOR COORDINATOR

* Wiring (not started, not needed for the port): the scheme needs three new prognostic half-level fields (`tt`, `qq`, `qt`) and the tile-aggregated
  boundary values `lbc_*`; a model-state change needs the user's agreement.
