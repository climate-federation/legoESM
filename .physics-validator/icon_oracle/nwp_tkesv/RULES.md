# ICON TKESV turbulence scheme: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_tkesv`, ICON release-2026.10-public 7de853356c, `inwp_turb = 7`:
`src/atm_phy_schemes/mo_turb_tkesv.f90` (5888 lines, 19 routines) and `mo_data_tkesv.f90` (compile-time switches and
constants, no routine). A column turbulence closure with prognostic turbulence kinetic energy (TKE), liquid-water
potential temperature variance `tt`, total-water variance `qq` and their covariance `qt` on half levels, algebraic
fluxes, a statistical cloud scheme for the buoyancy terms, and implicit vertical diffusion of u, v, T, qv, qc.

**State: stages A (compiled oracle, banked fixtures, coverage), B (hard-form JAX port, bitwise on the whole bank), C (smooth
differentiable default, its tests, contract and parameter spec) and D (review by codex and GLM) done; the findings of the first independent audit (stage E, at 7c1b0872ab) are settled.** The port is
`packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_tkesv.py`; existing files changed:
`packages/core/legoesm/timestepping/tridiagonal.py` (one new `operation_order`, T8) and one line in
`packages/ml/legoesm/training/param_collector.py` (`SPEC_MODULES`). Nothing is wired. TKE and the three (co)variances are plain inputs and outputs of the kernel;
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

**What "bitwise" means here.** Everywhere in this file, in the module and in the tests, "the port is bitwise equal to ICON" holds under one condition: float64,
glibc's `exp`, `log`, `pow` put into the module's three hooks, and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`. The module as shipped uses
XLA's own functions and default flags. Then 95 of the 439 arrays are still bitwise (job 11937648, 4601e76fc3); the largest relative difference of an element, over all calls,
is 2.4e-14 for the new TKE, 1.9e-14 for the diffusivities and 2.4e-12 for the new (co)variances. The tendencies differ by at most 2.2e-14 K/s, 1.2e-16 m/s2 and 4.8e-19 1/s (absolute,
because many are 0 to round-off; without the file `edge`, which holds a column with TKE = 1e60). `rcld` in `init_aligned`, where the variance cancels, differs by up to 7.9e-13 kg/kg.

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

## Switches (stage C)

Every test, MAX and MIN on the model state that can act (68) has a C1 smooth form, the default; the guards that cannot act stay exact and are listed below. With the four width fields of `IconTkesvConfig` at 0
(`ICON_TKESV_HARD_LIMIT`) the port is ICON's hard form, bitwise under the condition named under "Port". Defaults: `limiter_rel_width`, `positive_part_rel_width`,
`comparison_rel_width` 0.01 (relative, as in the ported ICON turbdiff), `presence_width` 1e-9 kg/kg (as in the ICON microphysics ports).
Forms, all from `core.smooth` / `icon_switches`; outside its band every one returns ICON's value exactly:

* **max, min**: `max_rel`, `min_rel`, band `|a-b| < 0.01*(|a|+|b|)/2`; at a tie MAX is 0.25 % high, MIN 0.25 % low. MIN of two zeros is its first operand, with that operand's
  derivative (`icon_switches.min_tie_first`, J11): vapour added to dry air stays vapour.
* **step**: weight 0 for `x <= 0`, 1 above `0.01*size`, cubic between; the two sides are blended with it. Without another entry in the table the size
  is the sum of the magnitudes of both sides. **S** = `|bvf_T, bvf_q, 1e-6 s-2 + S2|`, the two parts of `bvf` and the shear, in s-2.
* **size of a sum** (`_size`, votes H1, J7): the root of the sum of the squares of its terms, written `|a, b, ..|` in the table. A sum of magnitudes has a kink where one
  term goes through 0, which reaches the result if it happens inside the band. It is scaled by its largest term, so that squares of small numbers do not underflow in float32
  (J12). The other sizes are sums of magnitudes (variance of the saturation deficit, `|q1| + q_crit`,
  the two Richardson-number tests, both sides of a comparison, MAX or MIN): there a term that can change sign is 0 only outside the band or at its lower end, where the size
  has no influence.
* **positive part**: 0 for `x <= 0`, `x` above `0.01*size`, `x*t*(2-t)` between, `t = x/(0.01*size)`.
* **floor F** (`_floored`): for a quantity whose square root is taken too: `sqrt_rel(x)^2` inside the band, so `x` and `sqrt(x)` are both C1; then
  max with 1e-25.

One row per switch, i.e. per call of a switch helper in the module (68). The gap is the largest `|smooth - hard|` over the levels of a column, relative
to the column's largest `|hard|`, with only this switch smooth; columns are those of the calls `init`, `init_ri`, `init_aligned`, `step_01`,
`step_02`, `step_30`, `sweep`, `edge` and 2304 planted ones (`planted` in `port/smooth_gaps.py`: banked columns with one input, or a small group of inputs, varied, for the
switches the bank does not reach inside their band; ICON itself was not run on them). Source: job 11938966, `tests/atmosphere/icon_tkesv_smooth_gaps.json`.

| lines | ICON form | smooth form | width field | largest gap with this switch alone (column, output) |
|---|---|---|---|---|
| 986, 1012 | `MAX(variance of the saturation deficit, 1e-25)` | floor F, size of its three terms | positive part and limiter | 6.0e-02 (step_30 23, `rcld`) |
| 5219 | `q1 > 0` | step, size `\|q1\| + q_crit` | comparison | 7.3e-03 (saturation 32, `qc_tens`) |
| 5221, 5227 | `MAX(0, clc_diag*(1+q1/q_crit))` | positive part | positive part | 6.4e-03 (cloud 35, `qv_tens`) |
| 5221, 5227 | `MIN(1, ..)` of the cover | min | limiter | 5.3e-03 (cloud 56, `tke_tens`) |
| 5222 | `q1 >= q_max` | step | comparison | 3.5e-08 (cloud 5, `tet_flux`) |
| 5224 | `q1 > q_crit_exp` | step | comparison | 1.1e-02 (cloud 27, `qv_tens`) |
| 5228 | `q1 <= -q_crit` | step | comparison | 3.7e-08 (cloud 35, `qv_tens`) |
| 5243 | `MIN(q_l_sgs, q_t)` | min | limiter | 2.9e-06 (cloud 79, `tke_tens`) |
| 5244 | cover or water `< 1e-25`: both 0 | step of total water, 1e-25 .. 1e-9 kg/kg | presence | 1.0e+00 (dry 2, `qv_tens`) |
| 1153 | `q1 < 0` (buoyancy factor `f_ng`) | step, size `\|q1\| + q_crit` | comparison | 1.4e-02 (saturation 3, `qc_tens`) |
| 1155 | `q1 > q_crit_exp` | step | comparison | 2.6e-04 (cloud 1, `qv_tens`) |
| 1170 | `MIN(f_ng*cover, 1)` | min | limiter | 2.1e-02 (step_30 18, `tke_tens`) |
| 1226, 3090 | `-bvf > 0`: dissipation constant 0.219 or 0.165 | step, size S | comparison | 8.4e+00 (step_30 5, `tke_tens`) |
| 1283 | `SQRT(MAX(-bvf, 0))` | C1 root of the positive part, size S | positive part | 2.3e+00 (step_30 5, `tke_tens`) |
| 1442, 1447 | `Pt < 1e-25`: Pt and both covariances reset | step of `Pt - 1e-25`, size `\|three terms of Pt\|` | comparison | 4.2e-02 (cloud 56, `tt_new`) |
| 4589 | `MAX(tkemin, tke2)` | max | limiter | 4.9e-08 (step_30 6, `tt_new`) |
| 4610 | `MAX(tke, tke2)` | max | limiter | 1.0e-03 (sweep 20, `tkvh`) |
| 4611 | `MIN(tke/tke2, 1)` | min | limiter | 8.4e-04 (sweep 20, `tkvh`) |
| 1874 | `gz0 < 0.01` | step | comparison | 1.0e+01 (gz0 near 0.01 17, `tke_tens`) |
| 1876 | `MIN(1, ..)` | min | limiter | 2.0e-04 (gz0 near 0.01 14, `tkvm`) |
| 1878 | `MIN(1, ..)` | min | limiter | 6.5e-05 (gz0 near 0.01 29, `tkvh`) |
| 1880 | `MIN(1, ..)` | min | limiter | 1.6e-03 (reduction 88, `tet_flux`) |
| 1881 | `MIN(1, ..)` | min | limiter | 5.4e-04 (reduction 145, `qt_new`) |
| 1883, 2090 | `MAX(S2, 1e-6)` | max | limiter | 1.9e-04 (shear 238, `tkvh`) |
| 1883, 2090 | `MAX(-bvf, 1e-5)` | max | limiter | 9.3e-05 (cloud 113, `tket_hshr`) |
| 1884 | `MAX(0.01, ..)` | max | limiter | 4.1e-06 (step_01 8, `vap_flux`) |
| 1884 | `MIN(2.5, ..)` | min | limiter | 5.5e-03 (reduction 0, `tke_tens`) |
| 1885 | `MAX(0.01, ..)` | max | limiter | 1.3e-05 (step_01 8, `qq_new`) |
| 1885 | `MIN(2.5, ..)` | min | limiter | 6.7e-04 (shear 314, `tkvh`) |
| 1894 | `MAX(0.25, SQRT(xri))` | max | limiter | 7.3e-07 (shear 275, `tkvm`) |
| 1894 | `MIN(1.5*x4, ..)` | min | limiter | 9.3e-04 (shear 304, `tke_tens`) |
| 1895 | `MAX(val1, ..)` | max | limiter | 1.2e-05 (shear 316, `tkvm`) |
| 1895 | `MAX(val2, ..)` | max | limiter | 2.3e-04 (shear 314, `tt_new`) |
| 1915 | `Ri < 0`: scalars times 2 | step, size S | comparison | 1.8e+00 (step_02 12, `qv_tens`) |
| 1922 | `MAX(diff_sclr, val2)` | max | limiter | 5.6e-03 (shear 298, `tet_flux`) |
| 1954 | interpolated cloud water `< 1e-25` | step, 1e-25 .. 1e-9 kg/kg | presence | 4.1e-01 (edge 5, `qv_tens`) |
| 1999 | `Ri > 0`: momentum times 0.4 | step, size S | comparison | 6.6e+01 (step_30 5, `tke_tens`) |
| 2003 | `MAX(val1, ..)` | max | limiter | 6.8e-04 (reduction 25, `tet_flux`) |
| 2066 | `MAX(0, SSO work)` | positive part, `\|four products, tke/tau, 1e-6 s-2 * tkvm\|` (votes J1, J10) | positive part | 9.9e-03 (step_30 5, `tke_tens`) |
| 2091 | `MAX(0.01, ..)` | max | limiter | 3.9e-06 (shear 188, `tket_hshr`) |
| 2091 | `MIN(5, ..)` | min | limiter | 7.0e-04 (step_01 12, `tket_hshr`) |
| 2091 | `MAX(1, 0.2*tke)` | max | limiter | 1.9e-03 (step_02 12, `tket_hshr`) |
| 2113 | `MAX(tke, stress**..)` at the surface | max | limiter | 2.6e-03 (step_30 5, `tke_tens`) |
| 2364 | `MAX(tke, 1e-25)` | floor F, `\|tke, dt*source\|` | positive part and limiter | 2.6e+00 (sweep 9, `liq_flux`) |
| 2367 | `MAX(val1, ..)` | max | limiter | 2.9e-03 (shear 294, `u_tens`) |
| 2369 | `MAX(val2, ..)` | max | limiter | 1.3e-03 (shear 184, `tkvh`) |
| 2480 | `MAX(tt, 1e-25)` | floor F, `\|tt, dt*source\|` | positive part and limiter | 1.0e+00 (edge 4, `tt_new`) |
| 2480 | `MIN(tt, 3e3)` | min | limiter | 1.7e-03 (variance cap 104, `tt_new`) |
| 2481 | `MAX(qq, 1e-25)` | floor F, `\|qq, dt*source\|` | positive part and limiter | 1.0e+00 (edge 4, `qq_new`) |
| 2550 | `MAX(tke, 5e-5)` | max | limiter | 9.8e-04 (gz0 near 0.01 20, `tke_tens`) |
| 2550 | `MIN(tke, 3e3)` | min | limiter | 2.0e-02 (TKE cap 97, `liq_flux`) |
| 2554 | `MAX(qv, 0)` | positive part, `\|qv, dt*div, result\|` | positive part | 8.4e-03 (edge 4, `qc_tens`) |
| 2566 | `MAX(qc, 0)` | positive part, `\|qc, dt*div, result\|` | positive part | 5.0e-04 (cloud 73, `t_tens`) |
| 2580 | `MAX((qt-qs)/(1+..), 0)` | positive part, `(qt+qs)/(1+..)` | positive part | 2.5e-01 (step_01 13, `qc_tens`) |
| 2580 | `MIN(.., qt)` | min | limiter | 2.2e-03 (sweep 8, `qv_tens`) |
| 2632 | `MAX(tet_flux, ..)`, diagnostic | max, band `\|a-b\| < 0.01*\|a, b, 1e-6 s-2 * tkvm\|/2` (votes J2, J9) | limiter | 8.2e-04 (step_02 20, `tet_flux`) |
| 3038 | `qc > 1e-25`: cover 1 | step, 1e-25 .. 1e-9 kg/kg | presence | 1.0e+00 (thin cloud 0, `tke`) |
| 3106 | `MAX(S2, 1e-25)` | max | limiter | 0: band 1e-27 wide, no column enters it |
| 3147 | `Ri > 0.95`: no turbulence | step in `0.95*S2 + bvf` (below 0.95), blends TKE | comparison | 4.6e-01 (init_ri 20, `tke`) |
| 3151 | `Ri < -100`: free convection | step in `bvf - 100*S2`, blends TKE | comparison | 9.6e-01 (Ri near -100 31, `tt`) |
| 3154 | `MAX(tke, 5e-5)` | max | limiter | 1.7e-04 (weak shear 13, `tkvm`) |
| 3183 | `MIN(tau, 1e3)` | min | limiter | 3.2e-04 (time scale near 1000 s 15, `tkvh`) |
| 3217 | `MIN(tke, 100)` | min | limiter | 1.0e-03 (shear 85, `tke`) |
| 3218 | `MAX(tt, 1e-25)` | max | limiter | 0: band 1e-27 wide, no column enters it |
| 3218 | `MIN(tt, 100)` | min | limiter | 2.8e-04 (jump 21, `tt`) |
| 3219 | `MAX(qq, 1e-25)` | max | limiter | 0: band 1e-27 wide, no column enters it |
| 3333 | `SQRT(MAX(variance, 0))` | C1 root of the positive part | positive part | 1.0e+00 (init_aligned 0, `rcld`) |
| 3334 | `MAX(rcld, 1e-25)` | max | limiter | 0: band 1e-27 wide, no column enters it |

How to read the large numbers. `tke_tens`, `u_tens` of `step_30 5` are tendencies of a nearly steady column, so a changed diffusivity in one near-neutral
layer is many times the largest tendency; `tkvm` itself changes there by 0.705 of the column's largest value. `sweep 9` has TKE of 1e3 to 1e7 m2 s-2 and
`edge 4` TKE = 1e60, both above the cap of the scheme. `init_aligned` is built so that the variance cancels to round-off. All switches together,
median over the 24 columns: `tkvm` 0 to 2.7e-5, `tkvh` 0 to 3.8e-5, `tke_new` 0 to 4.3e-5 in the time steps and the random sweep. The largest gap of all is `tke_tens` 79
in `step_30 5`.

Where a size vanishes together with what it is compared with, the band closes and a kink would be left. The drag and `tet_flux` therefore count one more quantity in their
size (votes J1, J2, J9). At zero water or zero variance the band closes too, but there only one side is a possible state. Not a switch, and unchanged: the length of the surface
stress vector, `SQRT(umfl_s**2 + vmfl_s**2)` (:2109), has its cusp at zero stress. It reaches the result only if the surface TKE is 0 as well (G12, J8); ICON's surface scheme
passes at least `0.5*(tkesecu*vel_min)**2` = 5e-5 m2 s-2 (`turb_utilities.f90:1368, 1534`).

At an exact tie the steps are 0 for `x <= 0`. Where ICON's test includes the tie (`Ri = 0.95` at :3147, interpolated cloud water of exactly 1e-25 at :1954, `q1 = q_max` at :5222,
where both sides agree) the default therefore takes the other side; for cloud water this is the gap of `edge 5` above.

Kept exact at the default (vote G9), because they cannot act on states the scheme produces, or act at TKE = 0 only:

| lines | test | reason |
|---|---|---|
| 915, 972, 1119, 2568, 3054 | `MAX(Exner, 1e-25)` | an Exner pressure below 1e-25 does not exist |
| 1284, 3180 | `MAX(SQRT(tke), 1e-25)` | acts below TKE = 1e-50, i.e. at 0. A time step returns at least 0.9 times 5e-5 above the surface; the initialisation at least 3.75e-5 (1-2-1 filter next to a surface value of 0). A caller may pass 0: the value is ICON's, the derivative of the square root there is 0 (G12) |
| 1288, 3182 | `tau < 1e-25` -> 300 s | needs TKE above 1e46; the scheme caps it at 3e3 |
| 1436 | `MAX(S2, 1e-25)` | only the sign of Ri is used, and the smooth form tests `bvf` instead |
| 3149 | `MAX(Gm2 c^2, 1e-25)` | Gm2 is at least 0.027 for Ri from -100 to 0.95, where it is used (arithmetic); never in float64 for Ri from -1e4 to 100 (`census.txt`, `init_ri`). In float32 ICON's form of the root can lose all digits near Ri = 0.00925; the default uses another form (below) |
| 3217 | second `MAX(tke, tkemin)` | already limited at :3154; `max_rel` twice would raise the floor |
| 3078 | `MIN(cover, 1)` | an interpolation of numbers <= 1 |
| 4588 | `MAX(discr, 0)` | positive definite (UNCOVERED, below); the root gets derivative 0 at 0 |
| 5209-5213 | 0/1 cloud scheme for `rcld <= 1e-25` | `rcld >= 3e-13` when called from `turb_tkesv` |

Independent of the state, therefore exact: level selections (`kstart_moist`, `k_st`, first and last level), height ramps (:1891-1893, :2088), tropics
masks, `l_pat > 0`, the sign of `tkhmin_strat`, `tkmmin_strat`, `ltmpcor`, all `MERGE` of `coef_tridiag`.

Differences in structure at the default, none of them at width 0: the two Richardson-number limits of the initialisation are tested without division
(`0.95*S2 + bvf > 0` = "the closure applies", `bvf - 100*S2 > 0` = "free convection") and blend the TKE, not `Gm2` = 1e10; the closure's root is evaluated only
where its weight is not 0, because it has a pole at Ri = 0.955. Its root is `(num - r)/(2 den)` in ICON, which reads 0/0 at Ri = 0.00925 (`den` = 0); where `num > 0`
the default takes the same root as `2 k2/(num + r)` (J14). Reset of Pt: all three quantities go to a consistent triple
(`1e-25*(dry, wet)/(dry^2+wet^2)`), ICON's own formula has a pole at Pt = 0. No clearing of the exponential cloud tail (cover below 4e-13).

Invariants: diffusivities stay above their minima (`max_rel >= max`), cover in [0, 1] and `Pt = dry*thlthv + wet*qtthv` (both tested on 4000 random states), qv and
qc >= 0 (tested on the columns of `step_*`, `sweep`, `edge` and the planted ones), and condensation conserves qv + qc. Weakened: inside its band the positive part of qv or qc removes up to 4/27 of the band. Column water after one step minus
what the surface flux leaves (job 11938966, `RESULT water`): ICON's hard form up to -9.4e-3 kg/m2 of 48 in the time steps (`step_02`, column 18), 2.6 kg/m2 of 2.6 in `sweep`
(column 17, random covariances) and -16 of 17 in `edge` (column 4, TKE = 1e60); the default differs from it by at most
3.4e-5 kg/m2 in the three time steps, 6.0e-4 in `sweep`, and 0.89 in `edge` column 5 (qc = 1e-25 everywhere, where ICON's `MAX(qc, 0)` creates 1.5 kg/m2).

Tests (`tests/atmosphere/test_icon_tkesv_smooth.py`; the hard limit is `test_icon_tkesv_oracle.py`): the recorded gaps are measured again under fixed XLA flags, per
call, output and column (each field alone on 8 calls, all fields on 22) and per switch; `check_grads` (order 2, both modes) of each switch at up to 6 points
of these columns inside its band; `check_grads` of both routines on two calls each; finite reverse-mode derivatives with respect to every input in every column of `init`,
`init_ri`, `init_aligned`, `step_*`, `sweep`, `edge` and the planted ones (default options; the option variants have no derivative test); one-sided slopes of an exactly
neutral layer, of the orographic drag where all its terms or one of them vanish (with and without TKE at the level), of `tet_flux` in calm neutral air and of Pt where the
covariance changes sign; vapour added to dry air; float32 state on five calls and in a dry column without TKE (type kept, values and derivatives finite); jit against eager; budgets, signs, rest state.
The input columns of `planted` use numpy's `10**u` and `sqrt`, whose last bit may depend on the processor (vote K11). The gaps are compared to 1e-6 relative; all 155 tests pass with
numpy's default settings (job 11939936) and with its AVX-512 loops off (job 11939939), which stands in for GitHub's machines.
The set of switches is found by running the port with instrumented helpers, and compared with a count of the helper calls in the source. Every comparison in the module, and every
call named `fmax`, `max`, `maximum`, `where`, `clip`, `sign`, `cond` or the like (names in the test) outside a helper's hard form, is compared with a list in the test. A new switch
therefore fails a test unless it is written with a function of another name.

Two defects these tests found while the forms were built, both fixed: the size S as a sum of magnitudes has a kink where the humidity gradient is 0, inside the band in a
well-mixed layer (one-sided slopes 1 % apart, job 11935780); two switches with the same source text shared one row.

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

Of the 903 executable lines of the reached routines 890 run (`banked/coverage.txt`: 528 + 188 + 38 + 21 + 83 + 26 + 3 + 3); the 13 others are:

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
seen, 2 stop with an error (array sizes) and 86 are not seen. The recurrence of the solver is in `thomas_solve` (core) and not in this count; the planted change `t8_last_row` is its control.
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

Stage C, first round (`vote_g.md`, `vote_g_codex.out`, job 11934808; `vote_g_glm.md`, `vote_g_glm.out` = queue file `nwp_tkesv_voteG_2`). GLM was asked after codex, about the
version with codex's changes to G2, G5, G9 and G10; the author changed to codex's side on these.

| id | decision | votes | result |
|---|---|---|---|
| G1 | width fields and defaults, `ICON_TKESV_HARD_LIMIT` | a/a/a | done |
| G2 | size for the sign of `bvf` includes `1e-6 + S2` | a/a/a | done, refined by H1 |
| G3 | floor F for variances and TKE | a/a/a | done |
| G4 | size of a result of a solve: old value + dt*abs(net source) | a/a/a | done |
| G5 | Pt: blend to a consistent triple (codex) instead of covariances times the weight | b/b/b | codex's form |
| G6 | cloud scheme and `f_ng`: blend neighbouring pieces, sizes in units of q1 | a/a/a | done |
| G7 | initialisation: blend TKE, tests without division | a/a/a | done; codex: floored S2 in both tests |
| G8 | condensation: positive part, size `(qt+qs)/(1+..)` | a/a/a | done |
| G9 | guards that cannot act stay exact, but `MAX(S2, 1e-25)` of :3106 goes through max | b/b/b | codex's form |
| G10 | cloud clearing (:5244): step of total water instead of ICON's test | b/b/b | codex's form |
| G11 | everything else max / min with the limiter width; `gz0 < 0.01` with the comparison width | a/a/a | done |
| G12 | SQRT of exactly 0: derivative 0 | a/a/a | done |
| G13 | recorded gaps: arms, calls, normalisation, one table | a/a/a | done |
| G14 | closure constants "excluded" in `__param_spec__` until wiring | a/a/a | done |

(b in G5, G9, G10 is the form described in the row.) Checked and not adopted: GLM on G5, "0/0 when dry = wet = 0": `wet` is at least 0.6 theta > 0. GLM on G7, "the two tests imply
opposite signs": they are different statements, `Ri < 0.95` and `Ri < -100`, both with `Ri = -bvf/S2`.

Second round (`vote_h.md`, `vote_h_codex.out`, job 11935831; `vote_h_glm.out` = `nwp_tkesv_voteH_1`):

| id | decision | votes | result |
|---|---|---|---|
| H1 | size S as a root of squares, no kink at zero humidity gradient | a/a/a | done |
| H2 | gap and `check_grads` per switch, not only per width field | a/a/a | done; codex: show both fields of floor F, keep equal texts apart |
| H3 | planted columns for switches the bank does not reach in their band | a/a/a | done |
| H4 | four floors at 1e-25 tested on the helper only | a/a/a | done |
| H5 | settings of `check_grads` for the routines | a/a/a | done; codex: exactly neutral layer tested separately |
| H6 | gaps up to 1e-12 not stored, tolerance 1e-6 relative, 1e-12 absolute | a/a/a | done |
| H7 | contract `conserves: ["none"]` | a/a/a | done; codex: residuals of ICON and of the smoothing given separately |

GLM on H5: relative changes do not move an input that is 0, so `check_grads` says nothing about TKE = 0. Right: there the derivative is 0 by convention (G12), and the test over all
columns checks that the derivatives with respect to the inputs themselves are finite.

Third round, the fixed numbers of the tests that no earlier vote named (`vote_i.md`, `vote_i_codex.out`, job 11937652; `vote_i_glm.md` with the test file, `vote_i_glm.out` =
`nwp_tkesv_voteI_1`). "Measured" is from jobs 11937530 (`margins.py`), 11937531 and 11937532 (the derivative tests with 10 and 100 times smaller bounds) at 4601e76fc3.

| id | decision | votes | result |
|---|---|---|---|
| I1 | `check_grads` of each switch alone (order 2, both modes, eps 1e-7, values of size 1): keep atol 1e-6, rtol 1e-3 (a) / 1e-7, 1e-4 (b). Measured: all 68 pass with 1e-8, 1e-5 too | b/b/b | tightened. The bounds of the whole routines (H5) pass 10 times smaller, 2 of 4 calls fail 100 times smaller: unchanged |
| I2 | "inside the band": weight between 1e-4 and 1 - 1e-4, or a difference above 1e-9 of the value; up to 6 points per call | a/a/a | kept |
| I3 | exactly neutral layer: error of one-sided quotients < 0.02 at step 1e-9 and < 0.2 of the error at 1e-8 (+ 1e-6). Measured with seeds 3, 4, 5: 1.7e-4 to 6.5e-3 | a/a/a | kept; GLM: measure again if the seed changes |
| I4 | jit against eager: rtol 1e-9 and atol 1e-12 of the largest value (a) / atol only (b). Measured: 2.1e-13 of the largest value | a/a/b | kept; codex: the rtol admits differences 1000 times larger near the largest values than the atol alone |
| I5 | direct tests on a made-up column; at rest abs(`t_tens`) < 5e-11 K/s (a) / 1e-14 K/s (b), measured 9.5e-16. The rest as it was: budgets to 1e-9 (5e-13, 2e-11, 2e-12), variance > 1e-6 K2 (8.6e-3), qv and qc >= -1e-15 of the largest value (-1.7e-19) | b/b/b | 1e-14 |
| I6 | seeds: `PRNGKey(0)`, `PRNGKey(1)`, `default_rng(3)`; solver test `default_rng(0)`, 40 systems of 12 unknowns, 1e-12; subprocess limit 900 s | a/a/a | kept |
| I7 | ranges of the planted columns (`planted` in `port/smooth_gaps.py`) | a/a/a | kept; codex: several vary a group of inputs, text corrected |
| I8 | 12 planted changes in the committed test, the 14 planted defects of the smooth form run once in a throwaway tree | a/a/a | kept |

Stage D (`vote_j.md`; `vote_j_glm.out` = `nwp_tkesv_voteJ_1`; codex J1-J6 in `review_D2_codex.out`, job 11938506, J7-J9 in `review_D3_codex.out`; GLM on J9 in `review_D3_glm.out`; J10-J13 in
`review_D4_codex.out` and `review_D4_glm.out`; J14 in
`review_D5_codex.out` and `review_D5_glm.out`):

| id | decision | votes | result |
|---|---|---|---|
| J1 | size of the positive part of the orographic drag: its two terms plus the dissipation `tke/tau` (a) / the two terms alone, with a kink where the wind or the tendency goes through 0 (b) / plus a constant (c) | a/a/a | done |
| J2 | the kink of the diagnostic `tet_flux` in exactly calm and neutral air is recorded (a) / removed (b) | a/b/b | removed |
| J3 | Richardson number of the cold start through the repository's `stable_div`; a float32 test of type and finiteness on `init`, `init_ri`, `step_01`, `step_30`, later `init_aligned` too (a) / no statement on float32 (b) | a/a/a | done |
| J4 | the harness files are loaded by path under names of their own, `run_oracle.py` imports `prepare` only where it uses it (a) / generic names (b) | a/a/a | done |
| J5 | a list in the test of the choices written without a switch helper (a) / a weaker sentence here (b) | a/a/a | done; GLM: a longer list needs a review |
| J6 | settings of the new tests: slopes where a term vanishes with the bounds of I3 (0.02, 0.2, 1e-6 at steps 1e-8, 1e-9; measured 2.0e-3 and a ratio of 0.1); 4000 random states, seed 3, `Pt` identity to rtol 1e-9, atol 1e-12 (measured 1.4e-17), rtol 1e-9 alone where Pt is at its floor | a/a/a | kept; codex: add the crossing of one term, done |
| J7 | sizes with a term of either sign: root of the sum of squares (a) / sum of magnitudes (b); replaces the form voted in G4 | a/a/a | done; codex: Pt too, done; GLM: scale it for float32, done (J12) |
| J8 | cusp of the stress vector's length at zero stress and zero surface TKE: recorded (a) / replaced (b) | a/a/a | recorded |
| J9 | the further quantity in the size of `tet_flux`: 1e-6 s-2 times `tkvm`, the production by the smallest shear the scheme distinguishes (a) / the dissipation `tke/tau`, as first built (b). Measured: with (b) the gap of `tet_flux` is 1.3e5 in `sweep 9` (TKE 1e3 to 1e7 m2 s-2; job 11938830), with (a) 8.2e-4 (`step_02 20`) | a/a/a | (a) |

| J10 | the size of the drag counts 1e-6 s-2 times `tkvm` too, because the dissipation is 0 at a level without TKE (a) / it does not (b) | a/a/a | done |
| J11 | smooth MIN of two zeros: the first operand, as the ICON microphysics ports do (a) / the second, as the compiled MIN (b); same value | a/a/a | done |
| J12 | `_size` scaled by its largest term, length scale through `stable_div` (a) / plain (b); same values to the last bits, bitwise at the hard limit | a/a/a | done |
| J13 | settings of the tests of round 3: slopes at steps 1e-11 and 1e-12 m s-2 for the level without TKE, Pt with variances of 5.025e-26 at steps 1e-6 and 1e-7 of 1e-25, bounds of J6; dry float32 column with a surface flux of 1e-24 kg m-2 s-1; cloud slope exactly 0 (measured: slope errors at most 8.1e-4 of the full slope) | a/a/a | kept |

| J14 | the root for Gm2 of the cold start in the default form without cancellation, `2 k2/(num + r)` where `num > 0`; ICON's form at the hard limit (a) / ICON's form everywhere (b). Test: 50 columns with Ri 0.0090 to 0.0095, float32 against float64 to rtol 1e-5 (measured 5.9e-7, with ICON's form 2.2e-3) | a/a/a | done |

The audit (stage E) found that numbers of the fixture generator and of some test inputs were in no vote. Two votes followed, over `fixtures.py`, `run_oracle.py`, `port/smooth_gaps.py` and the two test
files as committed: K (`vote_k_body.md`; `vote_k_codex.out`, job 11940091; `vote_k_glm.out` = `nwp_tkesv_voteK_1`) and L, which corrects and completes the text of K (`vote_l_body.md`; `vote_l_codex.out`, job 11940148;
`vote_l_glm.out` = `nwp_tkesv_voteL_1`). a = keep as committed, b = change. The text below is the corrected one. Columns and full levels are 0-based, level 0 = top; U(a..b) = uniform, 10^(a..b) = log-uniform,
z = height above ground.

| id | numbers | votes | result |
|---|---|---|---|
| K1 | `special`, `surface`, `grid`: 24 columns x 40 levels, random streams [20261224, 0], [.., 1], [.., 2] for `special`, `sweep`, `kernels`. Columns 10 to 23 start from regime columns 1, 0, 5, 2, 1, 3, 5, 8, 3, 6, 1, 0, 9, 3. 10: no wind, below 1 km T = lowest T + 3 K - 12 K/km z. 11: below 2 km T = 290 K x Exner, qv 5e-3. 12: u = 40 sin(z/1500 m), v = 25 cos(z/900 m) m/s. 13: above 1 km T + 12 K, qv x 0.1. 14: `trop_mask` 0.5, `innertrop_mask` 0.3, `tkred_sfc` 0.3, `tkred_sfc_h` 0.5. 15: `l_hori` 2500 m, `hdef2` = (1e-3 U(0.2..1.2))^2, `hdiv` = 4e-4 N(0,1). 16: SSO tendency 3e-5 s-1 x wind. 17: T - 25 K exp(-z/100 m). 18: 0.8 to 6 km saturated, qc 1e-3 (0 elsewhere), then T - 1 K/km z below 6 km. 19: T at most 225 K, qv 1e-8. 20: u + 60 exp(-((z - 14 km)/2.5 km)^2), `innertrop_mask` 0. 21: `gz0` 0.01, `l_pat` 50 m. 22: `gz0` 0. 23: T + N(0,1) K, u, v + 2 N(0,1) m/s, qv x U(0.5..1.3). Surface: wind at least 0.1 m/s; drag coefficient (0.4/ln(z1/max(gz0/g, 1e-5 m)))^2 at z1 = half the lowest layer; transfer velocity of heat and vapour + 1e-3 m/s; 9.8e-3 K/m; tile contrasts 0.05 + 0.6 land K and 1e-5 + 3e-4 land kg/kg; factor 0.5 in `lbc_tq`, `lbc_qt`; TKE at the surface max(3.3 cd wind^2, 1e-4). Density from the ideal gas law; `rdz` as ICON computes them, the two half levels it does not read from the first and last layer | a/a/a | kept |
| K2 | `sweep`: TKE 10^(-4.6..1.5) m2/s2, `tt` 10^(-6..1) K2, `qq` 10^(-14..-6), covariance U(-1.2..1.2) sqrt(tt qq), surface TKE max(own, 1e-4) x U(0.2..5). Columns 5, 17, 18, 20: qq = tt/180^2 x 10^(-0.2..0.2), covariance factor U(-1.2..-0.9). 7: tt = qq = 0. 8: tt 10^(3..6). 9: TKE 10^(3..7). 12: qq 10^(-8..-4). 19: qq 10^(-16..-6) | a/a/a | kept |
| K3 | `edge`: 12 columns from sweep columns 0, 3, 1, 5, 0, 18, 5, 4, 2, 19, 3, 0. 0: tke = tt = qq = qt = 0. 1: qv, qc, qq, qt, `qv_s`, vapour flux and its `lbc_*` 0. 2: wind, `hdef2`, `hdiv`, stresses, `tvm`, SSO 0. 3: Exner 1, T 300 K, qv 5e-3, qc 0, rho 1.15, dp0 1000 Pa at all levels. 4: TKE 1e60. 5: qc = 1e-25 from `kstart_moist` down, 0 above. 6: tt = qq = 0, qt = -1e-6. 7: TKE 5e-5. 8: scalar surface fluxes and all `lbc_*` 0. 9: `hdef2` 0, `hdiv` = abs(hdiv) + 1e-6. 10: `gz0` 0.01, `l_pat` 50 m. 11: tt = qq = 1e-25, qt 0 | a/a/a | kept |
| K4 | `ri_profiles`: Ri = -1e4, -101, -99, -30, -10, -3, -1, -0.3, -0.1, -0.03, 0, 0.03, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.7, 0.9, 0.94, 0.96, 3, 100; heights, Exner, `gz0` of column 1; N2 = 5e-5 s-2 with the sign of Ri (0 at Ri = 0, shear 0.01 s-1 there), shear sqrt(N2/Ri) below 3 km, theta = 300 exp(N2/g z), rate at most 1e-5 m-1 in magnitude; dry, v = 0. Columns 1 and 12: shear 0.5 s-1, nominal N2/S2 -101 and 0.1 (column 1's rate is clipped at -1e-5 m-1; column 12: theta = 300 + 0.7 K/m min(z, 100 m)). Column 2: theta 390 K above full level 30, 300 K from there down, wind 60 m/s above, 0 below | a/a/a | kept |
| K5 | `aligned`: heights and `gz0` of column 1, Exner 1, jump above full level 30; T below 255 to 303 K, jump 0.4 to 6 K, both evenly spaced over the 24 columns; qv 1e-3 below, u 8 m/s above and 0 below, v = qc = 0 | a/a/a | kept |
| K6 | `kernels`. Saturation: T 180 to 330 K at 301 points x p 1e3, 2e4, 6e4, 1.013e5 Pa. Stability functions, 48 x 26: `bvf` 10^(-9..-2) of either sign (probability 0.5), row 0: 0; S2 10^(-9..-1), row 1: 0; length 10^(-1..2.3) m; Pt 10^(-12..1); TKE 10^(-5..2), row 2: 0; dissipation constant 2.75^-1.5 for bvf < 0, else 3.33^-1.5. Cloud scheme, 640 states as 32 x 20: `rcld` 2^-10 with `svar` = q1 x 2^-10, q1 = 0, -0, -2, -1.6, 1.6, and the next double to either side of `svar`; `rcld` 0, 1e-25 and the next double with `svar` 0, -0, 1e-4, -1e-4, 1e-26; then `rcld` 10^(-9..-2), q1 U(-6..4), the last 20 U(-80..-50); `q_t` 1e-2 in the first 30, else 10^(-9..-5) (probability 0.2) or 10^(-3..-1.7). Solver, 16 x 24: layers U(10..900) m, thickest on top, rho = 1.2 exp(-z/8 km), diffusivity 10^(-5..3), field N(0,10), source N(0,0.01), linear term -10^(-5..0), lower value N(0,1), upper N(0,10), `tvm` 10^(-4..-1), dt 60 s, first solved level 5 for qc and 1 for the four others. `Pstab2_5`, `Qstab2_5`, 400 pairs: x = U(-3..3) 10^(-4..3), y 10^(-5..4), first two (0, 0), (0, 1) | a/a/a | kept |
| K7 | options and `run_oracle.py`: dt 60 s, saturation set 1, minimum diffusivities 0.75, 0.75, 0.75, 4.0, `kstart_moist` at 22.5 km (ICON's defaults); variants: `kstart_moist` 1; omitted outputs 1, 2; stratospheric minima 0, 0; 0.6, 0.75, 1.0, 1.5; set 2; dt 360 s; `hdiv` 0. Sub-range check `i_start` 4, `i_end` ncol - 3. Mark of unwritten elements: quiet NaN 7FF8DEADBEEF0001. Planted failures of the gates: one unit in the last place at column 3, level 7 (`out_t_tens` and, for the r8 gate, `in_t` of `sweep`); first +0 of `edge` `out_qc_tens` made -0; `edge.npz` deleted; NaN at column 2, level 5 of `t_tens`; `tke_new` at 0, 0 left unwritten; no trace files; two equal runs given to the r8 gate | a/a/a | kept |
| K8 | `planted` in `port/smooth_gaps.py` (I7 named the ranges), copies x banked columns. Initialisation: shear 8 x all 24 of `init_ri`; weak shear 128 and time scale 32 x `init_ri` 10; Ri near -100 64 x `init_ri` 0; jump 512 x `init_ri` 2; thin cloud 32 x `init` 1. Step: shear 64 x `step_02` 0, 1, 3, 6, 20; cloud 128 and saturation 64 x `sweep` 18; thin cloud 32 x `sweep` 1; dry 32 x `sweep` 19 (qq 1e-7, qt 0); reduction 128, over smooth land 32, gz0 near 0.01 16 x `step_02` 1, 6 (`l_pat` 50 m in the last two); TKE cap 128 x `sweep` 8 (tt 1, qt 0); variance cap 256 x `sweep` 8 (TKE 0.1, tt 1 elsewhere, level 1 varied, qt 0); drag 32 x `step_02` 12 (u-tendency 3e-5 s-1 x u, abs(v) at least 0.1 m/s). Values evenly spaced at midpoints, order permuted by powers of 5. Gaps stored with 9 digits | a/a/a | kept |
| K9 | `test_icon_tkesv_smooth.py`: 4000 random states: q1 U(-6..6), sigma 10^(-7..-3), total water 10^(-9..-2); tt U(0..1), moisture part / heat part of Pt U(0.8..1.2), covariance factor U(-1.05..-0.95), weights 1.01 and U(100..400); Pt between 1e-25 and 0.01 of its size must occur. One-sided slopes: wind 1 m/s, tendency crossing 0 or, for one term alone, starting at -1e-6 m/s2 with the other varied; T = 300 K + e z; "full slope" = the larger change of the output for e = +-1e-3, divided by 1e-3; level 10 without TKE; Pt with weights 1 and 200. Vapour added at level 10. Cold start: 40 layers of 100 m, shear 0.01 s-1, gz0 0.1, surface TKE 1. Made-up column (I5): also dp0 1000 Pa, `l_hori` 10 km, ps 1e5 Pa, `t_g` 300 K, `kstart_moist` 2, no dissipation heating; flux test qv 1e-3, u 5 m/s, heat flux 20 and -50 W/m2, vapour flux 1e-5 and -4e-5 kg/m2/s, `tvm` 0.01 and 0.02 m/s; signs checked without the two outer levels at either end. jit against eager on `init`, `step_02`. Refused widths: -0.1, NaN, True | a/a/a | kept |
| K10 | `test_icon_tkesv_oracle.py`: 439 arrays expected; single-bit test on 1, 0, 2 with -0, 5e-324, the number after 2, a missing column, float32, an unwritten element; refused: saturation set 3, `kstart_moist` = number of levels, no `hdiv` (`kstart_moist` 6), and in a direct call of `coef_tridiag` grid 3 and boundary type "neumann" (2 columns, half-level heights 5 to 0 m, source and linear term 0, the other arrays 1); right-hand side of the solver test N(0,1) | a/a/a | kept |
| K11 | the input columns of `planted` use numpy's float64 `10**u` and `sqrt`, whose last bit may depend on the processor; the gaps are checked to 1e-6 relative. Keep and write it down (a) / build the inputs without numpy's functions and record the table again (b) | a/a/a | written under "Switches", Tests |
| K12 | largest change of `tkvm` in the time steps, 0.704876657 (`step_30` 5): written as 0.705 here, in the docstring and in the pull request (a) / 0.70 (b) / 0.71 left in the docstring (c) | a/a/a | done |
| L1 | codex's corrections of the ballot K, which described five places wrongly: nominal N2/S2 in K4; drawn signs and neighbours of `svar` in K6; moisture over heat part in K9; the arrays in K10. The ballot L itself said of the last one that the boundary values are 0 (a); right is: source and linear term 0, boundary values 1 (b, codex; the author changed to it) | b/a/b | codex's form, text above |
| L2 | numbers the ballot K left out: 32 x 20 cloud states (K6); solver calls as (grid 1 half / 2 full levels, lower boundary 1 Dirichlet / 2 Neumann): TKE (1, 1), variance (1, 2), scalar (2, 2), qc (2, 2), wind (2, 1); `sweep_noltmpcor` `ltmpcor` 0; `sweep_smooth` `gz0` 5e-3 m2/s2 and `l_pat` 50 m (E1) with the reduction factors 0.43, 0.71 and masks 0.45, 0.85 of F1; direct calls start at level 2 (stability functions) and 1 (cloud scheme); ICON's four consistency checks are reached with omit = 11 to 14 on the initial atmosphere with tt = qq = qt = TKE; the listing of MAX / MIN sites prints the 8 instructions before each; exit status 4 of `compare_port.py` for a completed comparison that is not bitwise | a/b/a | kept; GLM (b): name the first solved levels too, which K6 does |

Review round 8 found settings that were still in no row. The numeric literals other than 0 to 3 of `run_oracle.py`, `prepare.py`, `compare_port.py`, `smooth_gaps.py` and the two test files were then listed with Python's
tokenizer and compared with the votes (`fixtures.py` is K1 to K7, line by line); M names what was left (`vote_m_body.md`; `vote_m_codex.out`, job 11940182; `vote_m_glm.out` = `nwp_tkesv_voteM_1`). Statements of that ballot corrected here: where the buffer sizes are set, which slope tests look at which levels, 3000 characters per stream (codex); `SWEEP` has no entry for `tridiag` (GLM).

| id | decision | votes | result |
|---|---|---|---|
| M1 | votes A to M are about the files as committed at 7300d925b5, whole: `fixtures.py`, `run_oracle.py`, `prepare.py`, `oracle_wrapper.f90`, `stubs.f90`, `port/compare_port.py`, `port/smooth_gaps.py`, `build_run_tkesv_oracle.sbatch`, `test_icon_tkesv_oracle.py`, `test_icon_tkesv_smooth.py`. The rows describe them; a setting in these files that no row spells out is kept by this vote | a/a/a | kept |
| M2 | named in no row before. `compare_port.py`: the texts of the 25 planted one-site changes (`MUTANTS`; names under "Translation rules"), among them the exponent 3.5 for cpd/rd, one iteration fewer for the equilibrium TKE, the filter 0.25, 0.5, 0.25 summed in another order, a cube as pow(x, 3); the two repo helpers put in the port's place; the groups of the bank on which `--sweep` looks for each function's changes (`SWEEP`; `tridiag` is not in it, because the recurrence is in `thomas_solve`). `test_icon_tkesv_oracle.py`: the unwritten element of the single-bit test is [0, 1]; failure messages show the last 3000 characters of either stream. `test_icon_tkesv_smooth.py`: the slope tests of vanishing terms leave out the first and the last output level, and look at level 10 alone without TKE; the slope test of the neutral layer looks at all levels; the fall of TKE at rest is tested on half levels 1 to ke - 1. `stubs.f90`: buffers for 256 registered arrays and 400 MAX / MIN / MERGE sites, names of 24 characters. `prepare.py`: line numbers of ICON's file, checked against its text | a/a/a | kept |
| M3 | job 11939936 ran with numpy's default settings (its log does not record the state of the AVX-512 loops), job 11939939 with them off | a/a/a | text under "Switches" corrected |

### Choices of this branch

ASKED: none. VOTED: A1-A10, B1-B9, P1-P12, D1-D5, E1-E3, F1, G1-G14, H1-H7, I1-I8, J1-J14, K1-K12, L1, L2, M1-M3, all above with their three votes. UNASKED: none.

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

## Review record of the pull request (stage D)

Prompts and answers: `review_D<round>_codex_prompt.md`, `review_D<round>_codex.out`, `review_D<round>_glm*.md`, `review_D<round>_glm*.out` in the log directory of the scheme.

Round 1 at 6167fcfb88. Codex (job 11938162): **FIX**. GLM in two parts, module (queue file `nwp_tkesv_reviewD1_1`): **SHIP** with four NIT lines; tests and record
(`nwp_tkesv_reviewD1_2`): **FIX**.

| finding | measurement | action |
|---|---|---|
| codex BUG: the size of the positive part of the orographic drag vanishes with the drag, so a kink stays where the wind or the tendency goes through 0 | right, read from the formula; with the old size the new test fails (`drag_size_of_two_terms`, job 11938497) | size = the two terms plus the dissipation `tke/tau` (J1); gap of the switch alone 3.1e-4 -> 9.9e-3 |
| codex BUG: in float32 the derivative of the cold start with respect to the wind is not finite in calm air (1e-25 squared underflows) | right: `init_ri` columns 2, 10, 12 and all of `init_aligned`; every other call finite in all columns except `sweep` 8 and `edge` 4, whose values overflow (job 11938246) | `stable_div`, same value; float32 test (J3) |
| codex BUG: the harness left `compare_port`, `fixtures`, `run_oracle` in `sys.modules`, so another scheme's test in the same session got the wrong module | right: `test_cumastrn_invariants_can_fail` fails after `test_icon_tkesv_smooth.py` (job 11938247) | loaded by path under own names (J4); a test checks that no generic name and no path entry stays |
| codex RISK: "the scheme keeps TKE >= 5e-5" does not hold after a cold start next to a surface TKE of 0, or for a caller who passes 0 | right: 3.75e-5 from the 1-2-1 filter (arithmetic) | reason rewritten here and in the docstring |
| codex RISK: a direct call of `sgscld_b95` still jumps at a standard deviation of 1e-25 | right; `turb_tkesv` never passes less than 3.2e-13 | said in `nwp_tkesv.json` |
| codex NIT: "every column" of the derivative test leaves out the option variants | right | text names the calls |
| GLM RISK: the default widths of the module are not compared with the recorded ones | refuted: `smooth_gaps.DEFAULT` is read from `IconTkesvConfig`; a changed default fails (`width_limiter`, job 11936236) | none |
| GLM RISK: a MAX or `where` written without a helper would escape the list of switches | right | test with the list of all such expressions (J5) |
| GLM NIT: no test of the cover range and of the `Pt` identity | right | test on 4000 random states (J6) |
| GLM NIT: at an exact tie the step takes the other side than ICON's `<=` and `.NOT. <` | right, measure zero | recorded under "Switches" |
| GLM NIT: docstring: minima hold for `turb_tkesv` only; `MAX(S2, 1e-25)` and the `gz0` blend were missing | right | added |
| GLM NIT: no job named for "red on main" | job 11932861 (82d235ac1b, log `mainC4-11932861.log` of `nwp_slowphys_interface_postproc`) | named under Evidence |
| own: the docstring gave 5.8 as the largest gap; it is 79 (`tke_tens`, `step_30 5`) | gap table | corrected |

Round 2 at 974cf27988. Codex (job 11938506): **FIX**, findings 2 to 6 of round 1 settled. GLM's review request was withdrawn unsent when the head moved; it voted (`vote_j_glm.out`).

| finding | measurement | action |
|---|---|---|
| codex BUG: the size of the drag was a sum of magnitudes, with a kink where one of the products goes through 0 inside the band | right, the class of H1; with sums the new test fails (`drag_size_of_magnitudes`, job 11938922) | all sizes with a term of either sign are roots of a sum of squares now (J7) |
| codex BUG: zero surface TKE and zero surface stress: slope of the stress vector's length | right, but this is the length of a vector, not a switch, and its derivative at 0 was voted (G12); ICON's surface TKE is at least 5e-5 | recorded (J8) |
| codex RISK: the list of choices without a helper misses the module's own helpers and functions of other names | right | helpers included, more names, the sentence here says what the test finds |
| codex NIT: Richardson interval of :3149 | right | corrected |
| codex vote J2: `tet_flux` should be C1 too | GLM the same | done; the first size (dissipation) made a gap of 1.3e5 in `sweep 9`, replaced (J9) |

Round 3 at 1b247e8fa4. Codex (job 11938934): **FIX**; votes J7 to J9. GLM (`nwp_tkesv_reviewD3_1`): **FIX** for one RISK, refuted; the earlier
findings settled; vote J9.

| finding | measurement | action |
|---|---|---|
| codex BUG: the size of the Pt test was still a sum of magnitudes; with variances of 5e-26 the covariance changes sign inside the band | right; with the sum the new test fails (`pt_size_of_magnitudes`, job 11939007) | root of squares there too |
| codex BUG: MIN(cloud, total water) at 0, 0 hands the derivative to the total water, so vapour added to dry air would become cloud | right for a dry column without TKE (with TKE a non-gradient flux of order 1e-27 keeps the total water off 0); the new test fails without the rule (`min_of_two_zeros`, job 11939007) | `min_tie_first` (J11) |
| codex BUG: the squares in `_size` underflow in float32; a solved vapour of -1e-25 then stays negative | right; the new test fails with plain squares (`plain_squares`, job 11939007) | scaled by the largest term (J12) |
| codex RISK: at zero interior TKE the dissipation is 0 and the drag keeps its kink; the denominator of the length scale is 1e-23 there | right; `drag_without_shear_floor`, `plain_length_quotient`, job 11939007 | J10, J12 |
| codex NIT: docstring sizes, half width of the `tet_flux` band | right | corrected |
| GLM RISK: the test of `tet_flux` cannot fail, because T = 300 K at all heights is stable, not neutral | refuted: the made-up column has Exner function 1 everywhere, so the potential temperature is T; the test fails without the third quantity (`tet_flux_band_closes`, job 11938922) | none |
| GLM NIT: `init_aligned` is missing in the float32 test | right | added |
| GLM NIT: a new size written with `abs` would escape | right | `abs` is in the name list now |

Round 4 at 246116a5bc. Codex (job 11939011): **FIX**, findings of round 3 settled; votes J10 to J13. GLM (`nwp_tkesv_reviewD4_1`): **SHIP**, no finding; the same votes.

| finding | measurement | action |
|---|---|---|
| codex BUG: the root for Gm2 of the cold start reads 0/0 at Ri = 0.00925, inside the equilibrium branch; float32 can lose all digits near it | right; 50 columns across the point, float32 against float64: ICON's form differs by up to 2.2e-3 there, no NaN (job 11939056); the new test fails with it (`icons_root_at_the_default`, job 11939057) | other form of the same root at the default (J14): 5.9e-7 |
| codex NIT: 3.4e-5 kg/m2 is the difference of the whole budgets, not what the two clips remove | right | docstring corrected |

Round 5 at 7730f888ed. Codex (job 11939084): **SHIP**, two NIT lines: ICON's quotient was still evaluated at the default before it was replaced (now in the `else` arm), and
9e-3 kg/m2 in the docstring rounds 9.37e-3 down (now 9.4e-3). GLM (`nwp_tkesv_reviewD5_1`): **SHIP**, one NIT line: the comment in the code said "loses all
digits" where that is only possible (reworded). Both voted J14 a. Commit 8241c70cc0 makes these three changes and fills the cells that were open.

Round 6 at 8241c70cc0, on that difference only. Codex (job 11939142): **SHIP**, no finding. GLM (`nwp_tkesv_reviewD6_1`): **SHIP**, one NIT line: the evidence table named no job for the head. The
jobs of 8241c70cc0 and 7c1b0872ab are in the table now.

Round 7 at 7c1b0872ab, on one line (an import `compare_port.py` did not use, removed). Codex (job 11939609): **SHIP**. GLM (`nwp_tkesv_reviewD7_1`): **SHIP**. No finding.

Independent audit (stage E) of 7c1b0872ab: no defect in the port, the oracle bank, the smooth default, the tests or the JSON; not passed because of three points in this file.

| finding | measurement | action |
|---|---|---|
| numbers of the fixture generator and of some test inputs are in no vote, although this file said "UNASKED: none known" | right | votes K and L over the five files; nothing had to change |
| "All 890 executable lines .. run, except" | right: 890 lines run and 13 do not (job 11938316, `banked/coverage.txt`) | corrected under UNCOVERED |
| `tkvm` "0.71" | right: 0.704876657 in the committed table, measured again in job 11939936 | 0.705 here, in the docstring and in the pull request (K12) |
| note: `planted` builds its columns with numpy's `10**u` | right; 155 tests pass with numpy's AVX-512 loops off (job 11939939) | kept, written under "Switches" (K11) |
| note: rounds 6 and 7 were only in `verdicts.txt`; no own run without AVX-512 loops | right | above; jobs under Evidence |

Round 8 at 7300d925b5, on the difference from 7c1b0872ab only. Codex (job 11940168): **FIX** for one RISK. GLM (`nwp_tkesv_reviewD8_1`): **SHIP**, one NIT line.

| finding | measurement | action |
|---|---|---|
| codex RISK: "UNASKED: none" is too strong: two planted changes of `compare_port.py` (exponent 3.5, one iteration fewer), the element [0, 1] of the single-bit test and the levels the slope tests leave out are in no vote | right | vote M |
| codex NIT: the log of job 11939936 does not say that numpy's AVX-512 loops were on | right | "default settings" (M3) |
| GLM NIT: no job numbers for the head in the evidence table | right for a commit that names itself | the jobs of 7300d925b5 are in the table now |

Round 9 covers the commit of this text, which changes this file only. Its verdicts are in `verdicts.txt` and in the pull request, because they are given on that commit.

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

## Evidence (stage C)

Logs in the same directory. In stage C the code of the module was last changed in 4601e76fc3 (two import lines re-wrapped; its arithmetic in 72b4182ee6). af6f63f78d changes two bounds in
`test_icon_tkesv_smooth.py` (votes I1, I5), notes in `nwp_tkesv.json` and this file. The commits after it change one sentence of the module docstring and this file; the first four
jobs of the table ran again on it (`compare`, `tests`, `testo`, `checks` logs with the highest numbers, and the final report of the stage).

| job | commit | decisive lines |
|---|---|---|
| 11937725 | af6f63f78d | hard limit: `RESULT port-vs-oracle (hard, libm=True, mutant=None): 439/439 arrays, ALL BITWISE`, `EXIT=0` |
| 11937726 | af6f63f78d | `tests/atmosphere/test_icon_tkesv_smooth.py`: `139 passed` |
| 11937727 | af6f63f78d | `tests/atmosphere/test_icon_tkesv_oracle.py`: `40 passed` |
| 11937728 | af6f63f78d | rule checks of the brief: `1 failed, 15528 passed, 4 skipped` (the failure named below); ruff `All checks passed!` |
| 11937729, 11937776 | af6f63f78d | users of `SPEC_MODULES` (parameter collector, bounds, config loader, CLUBB and classical specs): `3 failed, 114 passed`. The three are in `test_param_collector.py` and come from the branch's old base: modules missing from the registry (none is this one) and two CLUBB parameters. Green on newer main (fce314a316, job 11937524 of another scheme: all 37 tests of the file pass) |
| 11937730 | af6f63f78d | users of `thomas_solve` (solver tests, CLUBB solve, ICON TMX): `193 passed, 1 skipped` |
| 11937383 | 4601e76fc3 | hard limit: `RESULT port-vs-oracle (hard, libm=True, mutant=None): 439/439 arrays, ALL BITWISE`, `EXIT=0` |
| 11937384 | 4601e76fc3 | `tests/atmosphere/test_icon_tkesv_smooth.py`: `139 passed` |
| 11937385 | 4601e76fc3 | `tests/atmosphere/test_icon_tkesv_oracle.py`: `40 passed` |
| 11937386 | 4601e76fc3 | rule checks of the brief: `1 failed, 15528 passed, 4 skipped` (the failure named below); ruff `All checks passed!` |
| 11937648 | 4601e76fc3 | the module as shipped (XLA's functions, default flags), hard limit: `95/439 arrays, NOT BITWISE`; sizes under "Port" |
| 11937530-32 | 4601e76fc3 | margins of the fixed bounds (votes I): `72 passed` with 10 times smaller, `2 failed, 70 passed` with 100 times smaller derivative bounds |
| 11937185 | 4dfbed0775 | hard limit of the module with the switches in it: `RESULT port-vs-oracle (hard, libm=True, mutant=None): 439/439 arrays, ALL BITWISE` |
| 11937186 | 4dfbed0775 | `tests/atmosphere/test_icon_tkesv_smooth.py`: `139 passed` (10 minutes, below 8 GB) |
| 11937187 | 4dfbed0775 | `tests/atmosphere/test_icon_tkesv_oracle.py`: `40 passed` |
| 11937188 | 4dfbed0775 | rule checks of the brief: `1 failed, 15528 passed, 4 skipped`; the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`: `dcmip2008/inertio_gravity_3_2.py` line 72 and `dcmip2012/gravity_wave_3_1.py` lines 119, 128, 133, 169, files this branch does not touch and whose named lines are the same on origin/main fce314a316 |
| 11937160 | 4dfbed0775 | source of `icon_tkesv_smooth_gaps.json`; byte-identical to the tables of jobs 11936212 (1091466932) and 11936089 (72b4182ee6) |
| 11936216-18 | 1091466932 | the 25 planted changes and two repo helpers of stage B, whole bank: 27 of 27 `NOT BITWISE`, exit status 4 |
| 11936236, 11936240, 11937138, 11937373 | 1091466932, 95e1fe8a2d, 4dfbed0775 | planted defects in a throwaway tree, each with the test that must fail: another width, a smooth form changed by 1e-3, a switch left hard, the size S with its kink, a lost derivative (of floor F, of a step), a bare SQRT at TKE = 0, a dissipation constant that jumps, an operation that differs under jit, wrong sign of the vapour flux, of the drag and of the buoyancy production, no clip of qv, shear production at rest: all 14 fail their test. The sign of the buoyancy production passed the first version of its test, which now also compares TKE |
| 11935382, 11935780 | b0982a4a95, b081f9cb62 | finite differences against the derivative per input: on the join of a C1 step the error falls linearly with the step size; a kink (slopes 1 % apart at any step size) led to vote H1 |

Not done: ICON's own answer on the planted columns; the accuracy of single precision (stage D tests type and finiteness, and one narrow accuracy case, J14).

## Evidence (stage D)

| job | commit | decisive lines |
|---|---|---|
| 11937856-59 | 6167fcfb88 | the head stage D started from: `439/439 arrays, ALL BITWISE`; `139 passed`; `40 passed`; rule checks `1 failed, 15528 passed, 4 skipped` |
| 11938246 | 6167fcfb88 | float32 probe over the calls of the gap table: the default has non-finite derivatives in `init_ri` 2, 10, 12 and `init_aligned` (wind), non-finite values in `sweep` 8 (temperature variance 1e3 to 1e6 K2) and `edge` 4 (TKE = 1e60) only. Repeated at 1b247e8fa4 (11938924, `init*`, `step_*`, `sweep`): `sweep` 8 only |
| 11938247, 11938498 | 6167fcfb88, 974cf27988 | another scheme's test after this one's in the same session: `1 failed, 1 passed`, then with five other files `95 passed` |
| 11938316 | 1a1df55d76 | oracle job with the edited `run_oracle.py`, source of the current `manifest.txt`: `RESULT compare bank vs banked: 854/854 arrays of 26 files equal, BITWISE`; the controls as before; `ORACLE_JOB_DONE` |
| 11938966 | 59b0a51ab9 | source of `icon_tkesv_smooth_gaps.json`; the table measured again at 4926e33e36 (11939031) is the same |
| 11938497, 11938922, 11938970, 11939007, 11939057 | 974cf27988 to 4926e33e36 | planted changes for the tests of stage D, 19 in all, each fails its test in its last run (`inconsistent_triple` and `min_of_two_zeros` passed the first version of their tests, which were changed) |
| 11938925 | 1b247e8fa4 | the module with XLA's functions and default flags, hard limit: `95/439 arrays`, as before |
| 11939134-37 | 8241c70cc0 | `439/439 arrays, ALL BITWISE`; `155 passed`; `40 passed`; rule checks `1 failed, 15528 passed, 4 skipped` (the failure named under stage C) |
| 11939140-41 | 8241c70cc0 | the 25 planted changes of the hard form and two repo helpers, whole bank: 27 of 27 `NOT BITWISE` |
| 11939138-39 | 8241c70cc0 | users of the two shared files: parameter collector, bounds, installed-package tests `4 failed, 60 passed`; solver tests and ICON TMX `113 passed`. The same four fail on main at 82d235ac1b (job 11932861), which differs from this branch's base 3c03e98cc0 in three files, none of them related |
| 11939604-07 | 7c1b0872ab | `439/439 arrays, ALL BITWISE`; `155 passed`; `40 passed`; rule checks `1 failed, 15528 passed, 4 skipped` |
| 11939934-37 (audit) | 7c1b0872ab | the same four again: `439/439 arrays, ALL BITWISE`; `40 passed`; `155 passed`; `1 failed, 15528 passed, 4 skipped` |
| 11939938, 11939939 (audit) | 7c1b0872ab | numpy's AVX-512 loops off (`INDICATOR .. 0.350248`): `40 passed`, `155 passed` |
| 11939952 (audit) | 7c1b0872ab | the module with XLA's functions and default flags, hard limit: `95/439 arrays`; the largest differences are those under "Port" |
| 11940156, 11940158-59 | 7300d925b5 | `439/439 arrays, ALL BITWISE`; `155 passed`; `40 passed`. The rule checks (11940160) were cancelled unfinished on an overloaded node; they run on the last commit |
| 11940157 | 7300d925b5 | XLA's functions and default flags, hard limit: `95/439 arrays`, the sizes under "Port" |
| 11940161-62 | 7300d925b5 | users of the two shared files: `4 failed, 60 passed` (the same four); `113 passed` |
| 11940164-65 | 7300d925b5 | numpy's AVX-512 loops off: `40 passed`, `155 passed` |
| (last) | the commit of this text | changes this file only; the runs on it are in `verdicts.txt` of the log directory and in the pull request |

## HANDOFF

* Branch `feat/icon2-nwp_tkesv`. Stages A to D done: module `turbulence/icon_tkesv.py` (smooth default, `ICON_TKESV_HARD_LIMIT`, contract, spec), `SPEC_MODULES` line after
  `clubb`, `"icon_tkesv"` in `thomas_solve`, `port/compare_port.py`, `port/smooth_gaps.py`, `tests/atmosphere/test_icon_tkesv_oracle.py`, `tests/atmosphere/test_icon_tkesv_smooth.py`
  with `icon_tkesv_smooth_gaps.json`, routine flags in `docs/icon_port/schemes/nwp_tkesv.json`. Votes A to M.
* Review: rounds and answers under "Review record of the pull request"; head, answers and jobs of the last round in `verdicts.txt` of the log directory. The first audit (stage E) found
  three wrong or missing statements in this file; they are settled (votes K to M). The pull request (3090) is open and waits for the second look of the auditor and the coordinator.
* The commit 9684d91446 carries only the message "x" by mistake: it holds the loading of the harness files under own names (J4).
* Points to look at first: the switches kept exact at the default (list under "Switches", vote G9); the size S of the stratification and the large gaps it causes in near-neutral
  layers; `_theta_v_variance`, whose reset of Pt at the default is another formula than ICON's; gaps on planted columns are smooth minus hard port, not minus ICON.
* After any change of a switch: `python smooth_gaps.py --record tests/atmosphere/icon_tkesv_smooth_gaps.json` under the fixed XLA flags (3 minutes), then the tables here and
  in the module docstring. The numbers of `compare_port.py --sweep` under UNCOVERED belong to stage B (a7ff597d49); run now it also lists the terms that only the smooth form uses
  as "not seen", because it compares the hard limit.
* Open votes: none. No throwaway tree is left.

### OPEN FOR COORDINATOR

* Wiring (not started, not needed for the port): the scheme needs three new prognostic half-level fields (`tt`, `qq`, `qt`) and the tile-aggregated
  boundary values `lbc_*`; a model-state change needs the user's agreement.
* Three properties of ICON's scheme itself, reproduced by the hard limit and not changed: (1) the divergence of the non-gradient flux (:1982) is not weighted with density while
  the implicit diffusion is, so the column water budget does not close (up to 9.4e-3 kg/m2 per 60 s step in the banked steps, job 11937160); (2) the free-convection TKE of the
  cold start (Ri < -100, :3151) is 5.0 times what the equilibrium formula gives at Ri = -100 (arithmetic with the compiled constants, 185 against 37 in units of l^2 S2/c^2), a
  factor equal to `cptrio`; possibly a slip in ICON; (3) the upper boundary value of qv is total water (:2227), which matters only with cloud water in the top layer.
