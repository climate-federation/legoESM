# ICON NWP slow-physics interface post-processing: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_slowphys_interface_postproc`. What this is: the arithmetic ICON 2026.10 applies in its
*interface* routines around three schemes that are already converted in this repository (Tiedtke-Bechtold
convection, sub-grid orography and non-orographic gravity-wave drag, cloud cover). The schemes themselves
are not touched; their outputs are plain inputs here. Standalone kernel, nothing is wired.

Oracle: ICON release-2026.10-public, commit 7de853356c, files
`src/atm_phy_nwp/mo_nwp_conv_interface.f90`, `mo_nwp_gw_interface.f90`, `mo_nwp_cldcov_interface.f90`.
Status (2026-12-24): compiled oracle and fixtures (stage A) finished; hard-form JAX port
`packages/atmosphere/legoesm/atmosphere/physics/icon_slowphys_interface.py` bitwise on every fixture (stage B);
smooth differentiable default, gap table, gradient tests (stage C); final review of the whole diff (stage D);
independent audit and its corrections (stages E and R).

## What "bitwise" means here

"Bitwise" for the port means in this whole file: the hard form (all widths 0), fp64, on a CPU, under
`XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"` (no fused multiply-add, no algebraic rewrites); the only
transcendental, `EXP` in the SSO limit profile, runs on the host through the C library's `exp`, which gfortran calls too. Without the
condition it is not true. With XLA's default flags, i.e. the module as a user gets it, the same comparison gives `RESULT hard port:
146/173 items bitwise` (job 11937538, node g055): the 14 constants (one item), conv_pre 24/24, sso 24/24, conv_post 47/56, cldcov 10/14, gwd 40/54 (that
entry is the existing `wms_drag`, not this module). The differences are round-off (job 11937699, node g064, Xeon Gold 6226R, `probe_R1.py` in the log
directory; under the fixed flags the same script finds none):

| output | cells that differ | largest absolute difference | over the array's largest value | of the cell itself |
|---|---|---|---|---|
| `ddt_temp_pconv` | 266 of 2989 | 3.5e-18 K/s | 2.7e-16 | 5.8e-14 |
| convective tendencies of qv, qc | 11 and 6 of 2989 | 2.1e-22 kg m-3 s-1 | 1.6e-16 | 7.3e-16 |
| `con_gust` | 3 of 128 | 1.8e-15 m/s | 1.8e-16 | 3.1e-16 |
| `qv_tot`, `qc_tot`, `qi_tot` | 17, 12, 12 of 2302 | 4.3e-19 kg/kg | 9.2e-17 | 9.3e-15 |
| `ddt_u_gwd` (`wms_drag`) | 67 of 5405 | 3.1e-33 m/s2 | 6.2e-32 | 1.3e-13 |

Every other output of this module stays bitwise there. Another CPU or a GPU can differ in other cells: not measured.

## Scope

One row per SUBROUTINE / FUNCTION of the three files (also `docs/icon_port/schemes/nwp_slowphys_interface_postproc.json`):

| routine | file:line | decision |
|---|---|---|
| `nwp_convection` | conv:69 | port the interface arithmetic (blocks below); the rest is framework |
| `nwp_gwdrag` | gw:52 | port the SSO part; the non-orographic part is already in the repo; precipitation sum not ported |
| `nwp_cldcov_init` | cldcov:98 | not applicable - configuration copy and OpenACC guards, no arithmetic |
| `nwp_cldcov` | cldcov:130 | port the reset above `kstart_moist` plus the sanity-check call; the scheme selection is static and left to wiring |
| `nwp_cldcov_sanity_check` | cldcov:512 | port (whole routine) |

Block by block, with what the oracle compiles (`extract.py` copies these line ranges byte for byte):

| ICON lines | content | in the oracle | decision |
|---|---|---|---|
| conv :188-192 | `lfocvd = alf/cvd`, `lvocvd`, `lsocvd`, `cpdocvd = cpd/cvd`, `ticeini = 256.15` | `conv_const.inc` | port |
| conv :284-347 | surface-flux seam (`inwp_turb = 0`: fixed -4.79846e-5 kg/m2/s and -17 W/m2; otherwise `qhfl_s`, `shfl_s` passed through), zero above `kstart_moist`, `z_omega_p = -0.5 (w(k) + w(k+1)) rho grav`, `z_dtdqv = ddt_tracer_adv(qv) + ddt_tracer_turb(qv)`, `z_dtdt = radsw + radlw + turb + dyn`, `z_dtdt_sv`, `z_plitot = qc + qi` | `conv_pre.inc`, entry `oracle_conv_pre` | port (vote Q2) |
| conv :349-362 | `ddt_u_pconv`, `ddt_v_pconv`, `rain_con_rate_3d`, `snow_con_rate_3d` set to zero before `cumastrn` | no | assignment of zero, no arithmetic; already in `convection/_icon_faithful.py` (`ptenu`, `ptenv`, `pmflxr`, `pmflxs` zero-initialised) (vote R8) |
| conv :388-390 | `ldshcv = .TRUE.` | no | already in `_icon_faithful.py` (`ldshcv=jnp.ones`) |
| conv :394-495 | stochastic convection (seeds, halo averages, cloud ensemble pointers) | no | out by scope vote V2e |
| conv :541-546 | SPPT pointer for cumastrn | no | out by scope vote V2f |
| conv :565-648 | `CALL cumastrn` | no | converted already (`nwp_tiedtke_bechtold`) |
| conv :654-814 | one contiguous block: `ddt_temp_pconv = (z_dtdt - z_dtdt_sv) cpd/cvd` (:660-666); detrained ice to liquid where the ice tendency is positive and T > 256.15 K, with its latent heat (:676-699); SBM branch `inwp_gscp == 8`, two arms on `ldetrain_conv_prec` (:721-757); rain / snow split of the surface convective precipitation (:761-769); convective gust (:775-791); running maxima `lpi_con_max`, `mlpi_con_max`, `lfd_con_max` (:794-812) | `conv_post.inc`, entry `oracle_conv_post` | port (vote Q1); which pieces the kernel offers is settled in stage B (see OPEN FOR COORDINATOR 1, 2) |
| conv, `#ifdef __MSGWAM` blocks | gravity-wave source coupling | not compiled (the macro is not defined in the oracle build) | not applicable |
| gw :117-129 | `ssolim(jk)`: 0.05 m/s2 up to a nominal full-level height of 20 km, `0.05 exp(-1e-4 (zf - 20000))` above, from `vct_a` and `nshift_total` | `gw_ssolim.inc`, entry `oracle_sso_post` | port |
| gw :151-178 | `CALL sso` | no | converted already (`nwp_sso_lott_miller`) |
| gw :180-205 | SSO tendencies: top layer x 0.125, then `SIGN(MIN(ssolim(jk), ABS(x)), x)` | `gw_sso_post.inc`, same entry | port (this is what the SSO port's record D7 left out) |
| gw :219-231 | `ztot_prec_rate` = sum of four surface precipitation rates, `pgelat` = latitude | no | not ported: the only consumer is the `lozpr` branch of `gwdrag_wms`, which the repo's `icon_wms` does not have (vote Q3, 2:1) |
| gw :234-253 | `CALL gwdrag_wms` | no | converted already (`nwp_gwd_orr_ern_bechtold`) |
| gw :255-277 | non-orographic tendencies: top layer x 0.125, `SIGN(MIN(0.05, ABS(x)), x)` | `gw_gwd_post.inc`, entry `oracle_gwd_post` | ALREADY PORTED in `gravity_wave_drag/ifs_wms.py::wms_drag` (`top_layer_factor`, `tendency_cap_m_s2`); the oracle only proves that these lines are the ones that port was matched to (vote Q9, evidence below). Nothing is converted twice |
| gw :281-304 | SPPT perturbation of both drags | no | out by scope vote V2f |
| cldcov :98-127 | `nwp_cldcov_init` | no | not applicable |
| cldcov :229-240 | above `kstart_moist`: `tot_cld(qv) = qv`, `tot_cld(qc) = tot_cld(qi) = clc = 0` | `cldcov_reset.inc`, entry `oracle_cldcov` | port (vote Q4) |
| cldcov :243-432 | `SELECT CASE (inwp_cldcover)`: static selection among the cloud schemes, no arithmetic of its own | no | not part of this kernel (the selected scheme's output is its input). The schemes of cases 0, 1, 3, 5 are converted as separate functions in `clouds/icon_cloud_cover.py` (`icon_cloud_cover_simple`, `icon_cldcov_koe`, `icon_cover_cosmo`); case 4 (`cloud_diag`) is scheme `nwp_cloud_diag_fsd`. The repo has no dispatcher over `inwp_cldcover` (codex round 5); choosing a scheme is wiring |
| cldcov :269-275 | `tfac = foealfcu(T)` | no | not ported here - replaced by repo `legoesm.atmosphere.physics._ifs_thermo.foealfcu`, the converted ICON function; given ICON's native constants (`icon_thermo()`, triple point 273.16 K) it is compared with the compiled `mo_cufunctions.foealfcu` by the convection oracle (`tiedtke_bechtold/oracle_wrapper.f90:134`, `port/compare_port.py:38`, bank `foe_foealfcu`, 18024 temperatures) (vote R9) |
| cldcov :278-305 | inversion height index or its default `nlev` | no | `inversion_height_index` belongs to scheme `nwp_util_phys`; the default is in `icon_cloud_cover.py` (`kcinv = nlev`) |
| cldcov :420 | `tot_cld(qi) = 0` in the `cloud_diag` arm (`inwp_cldcover = 4`) | no | belongs to that arm (scheme `nwp_cloud_diag_fsd`); for this kernel it is an input condition |
| cldcov :434-447 | `CALL nwp_cldcov_sanity_check` | `cldcov_call.inc`, same entry | port |
| cldcov :449-500 | ART dusty cirrus, FSD call | no | ART not compiled; FSD is scheme `nwp_cloud_diag_fsd` |
| cldcov :512-571 | `nwp_cldcov_sanity_check` | generated module `slowphys_icon_x` | port |
| mo_util_phys :140-154 | `nwp_con_gust` (called at conv :787) | generated module `slowphys_icon_x` | compiled verbatim for the oracle; the port is that of scheme `nwp_util_phys` (OPEN FOR COORDINATOR 3, closed) |

## The oracle harness

| id | what | how |
|---|---|---|
| O1 | ICON lines that sit in modules which cannot be compiled (they USE the patch, the NWP state types, ART, mtime) | `extract.py`: the sha256 of each ICON file is pinned; the line ranges of the table above are written byte for byte to `*.inc`; `nwp_cldcov_sanity_check`, `nwp_con_gust` and the PARAMETER line `zcldlim` (mo_atm_phy_nwp_config.f90:256) go verbatim into module `slowphys_icon_x`; the sha256 of every span is in `banked/extract_manifest.txt` (vote Q5) |
| O2 | framework objects the lines refer to (`p_prog%w`, `prm_diag%tot_cld`, `atm_phy_nwp_config(jg)%inwp_gscp`, `kstart_moist(jg)`, `vct_a`, `p_patch%nshift_total`, tracer indices) | `stubs.f90`: derived types with ICON's component names and declared kinds, ALLOCATABLE storage only, no arithmetic. One block (`jb = 1`), one domain (`jg = 1`), `i_startidx = 1`, `i_endidx = nproma = ncol`. Arrays are (column, level, block[, tracer]); tracer slots qv, qc, qi, qr, qs = 1..5 (vote R3) |
| O3 | `oracle_wrapper.f90` | five BIND(C) entries plus `oracle_constants`. It declares locals with ICON's names and kinds, copies the C arrays into the stubs and back, sets the loop bounds, and `#include`s the spans in ICON's execution order. It types no arithmetic |
| O4 | real ICON modules compiled whole | `mo_kind`, `mo_granules_kind`, `mo_granules_phys`, `mo_physical_constants` (constants `grav`, `alf`, `alv`, `als`, `cvd`, `cpd`, `tmelt`, `rd`) |
| O5 | `set_acc_host_or_device` (called by the sanity check) | the shim of the sso_cosmo oracle, `../sso_cosmo/shims/mo_fortran_tools.f90`, reused, not copied (vote Q6) |
| O6 | cells ICON's lines never write | the Python driver prefills every pure output with NaN and asserts the exact set of NaN cells afterwards (vote Q7). Unwritten by ICON: `z_dtdt_sv` above `kstart_moist` (never read: the post-processing loops start at `kstart_moist`), `z_qhfl` / `z_shfl` at levels 1..nlev (only level nlev+1 is set). INOUT state gets seeded "before" values banked as inputs, and the driver asserts what must stay untouched (vote R2): everything above `kstart_moist` in `ddt_temp_pconv` and the tracer tendencies; the qv, qr, qs tendency slots outside the SBM branch; the running maxima when their flag is off. Exception (codex, stage D): `ssolim` is a local array of ICON's routine that the wrapper copies out afterwards, so the prefill does not guard it; the driver checks its range and its order instead. ICON's loop :120-128 assigns every level, and the port, which computes the profile on its own, matches all eight banked profiles bitwise |
| O7 | `lcompute_lpi`, `lcompute_lfd` | ICON derives them from `SIZE()` of optional output fields (conv :256-260); the oracle takes two flags (vote R6) |
| O8 | builds | gfortran 10.2.0: `-O0 -ffp-contract=off` (banked), the same plus `-fdefault-real-8` (control), the same plus `--coverage`. `scripts/cluster/icon_physics/build_run_slowphys_oracle.sbatch`; it refuses a dirty tree, a wrong commit or a modified ICON `src` |
| O9 | index guards | ICON reads `temp(jc, mtop_con(jc))` in every column that re-partitions ice, `temp(jc, k950)` in every column, and the wind levels `k` and `k - 1` of `k850`, `k950` where `ktype == 1`; an index outside the arrays there is undefined behaviour. `run_oracle.py` stops before the compiled call unless `1 <= mtop_con <= nlev` in the re-partitioning columns and `2 <= k850, k950 <= nlev` in every column. The second condition is ICON's own floor (mo_nwp_phy_init.f90:1385-1387) and stricter than the reads need: `k950 = 1` with `ktype /= 1` is defined in ICON and not in the fixtures (codex round 4). Non-convective columns of the convection bank carry `mtop_con = -1`, which ICON never reads |

## Translation rules found so far (Fortran pattern, guard, JAX emission)

Read off the extracted lines and the banked numbers; stage B confirms each one by the bitwise comparison and
revises it on the first counterexample. The graupel table (`../graupel_1mom/port/RULES.md`) and aes_tmx T2
(gfortran 10.2 MIN / MAX) apply as well.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| S1 | `MAX(0._wp, x)`, `MIN(1._wp, x)`, `MIN(0._wp, x)`, `MAX(zcldlim, s)`, `MIN(ssolim(jk), ABS(x))`, `MAX(a_max, a)`: 18 sites | gfortran 10.2 -O0 emits one `minsd` / `maxsd` per site; which Fortran operand is the destination differs per site. The order changes the result ONLY on a (+0, -0) pair or a NaN; a tie of equal non-zero values gives the same bits either way (codex round 2). `banked/minmax_sites.txt` is the disassembly of all 18 sites of the banked library | `icon_switches.fmin_gf10 / fmax_gf10(p, q)` with `p` read per site from that listing. Observable on the bank at four sites only, where finite inputs can produce a signed-zero pair (vote R10): the liquid clip :555 returns +0.0 for an argument of -0.0 (`cldcov_synth` column 13, cloud kept, 17 cells), i.e. `p = x`, and the running maxima return the NEW value on a zero tie (`conv_post_synth`: `MAX(-0.0, +0.0) = +0.0` for lpi and lfd, `MAX(+0.0, -0.0) = -0.0` for mlpi), i.e. `p` = the stored maximum. At the other 14 sites no input whose intermediate values stay finite gives such a pair, so there the order is read from the disassembly: eight have a positive constant or limit as one operand (`MIN(1, .)` at :680, :764, :787, `zcldlim` at :554, the limits of the four drag sites); at the other six the operand compared with 0.0 is never -0.0: a temperature minus a non-zero reference (:681, :764, :765), a difference of two roots, which are never -0.0 (the gust), a sum whose first term is such a temperature difference (:680; a sum is -0.0 only if both terms are), and `qi_tot` plus its share, where inside ICON's IF `qi_tot = -0.0` makes the share +0.0 (:556). The port evaluates :556 in every cell: with `qi_tot = -0.0` and the limiter idle its `fmax_gf10` does see (-0.0, +0.0), and `limit` then discards the result (GLM D8). (Until round D7 this rule gave the reason "differences of finite numbers never return -0.0". That is false in general, `(-0.0) - (+0.0) = -0.0`, codex D7; none of the six sites forms it.) Finite inputs that overflow on the way do reach it: winds of 1e200 m/s make `nwp_con_gust` form Inf - Inf = NaN, and `MAX(0, NaN)` then depends on the order (codex round 3); no fixture does that |
| S2 | `SIGN(MIN(lim, ABS(x)), x)` | real(8); SIGN copies the sign bit, also of -0.0 | `jnp.copysign(fmin(...), x)`. Banked evidence: `sso_synth_low` column 1 (all inputs -0.0) returns -0.0 in every cell, column 0 (+0.0) returns +0.0 |
| S3 | `0.05_vp*EXP(-1.e-4_vp*(zf-20000._vp))` | real(8) at -O0 calls glibc `exp`; `zf` depends on the static vertical grid only | glibc `exp` hook for the bitwise comparison; no smoothing (static geometry, RULE 5 out of scope) |
| S4 | `- 4.79846_wp*1.e-5_wp` | product of two literals, folded as one IEEE product | emit `-(4.79846 * 1.0e-5)`, not the literal -4.79846e-5: the banked value is -4.798460000000001e-05 (`conv_pre_tb_l137_turb0`, `out_z_qhfl`) |
| S5 | `u_850**2`, `v_850**2` in `nwp_con_gust` | integer power 2, gfortran lowers to `x*x`; `SQRT` is correctly rounded | `x * x`, `jnp.sqrt` |
| S6 | loops `jk = kstart_moist(jg), nlev` | 1-based | slice `[:, kstart - 1:]`; above it: zero (`z_omega_p`, `z_dtdqv`, `z_dtdt`, `z_plitot`), untouched (state) or unwritten (`z_dtdt_sv`) as banked |
| S7 | `temp(jc, mtop_con(jc))`, `temp(jc, k950)`, `u(jc, k850)`, `u(jc, k850 - 1)` | 1-based index arrays; guard O9 | `jnp.take_along_axis(a, (idx - 1)[:, None], axis=1)` |
| S8 | in-place updates inside the IF at conv :679-697 | the three statements all use the ice tendency before it is scaled | compute `wfac` and the old ice tendency once; `qc += wfac ti`, `dT -= ((lfocvd wfac) ti) / rho`, `ti = (1 - wfac) ti` |
| S9 | SBM branch conv :725-739 / :745-753 | temperature increment uses the tendencies before they are zeroed; `qv + qc + qi (+ qr + qs)` summed left to right; `(lvocvd qc - lvocvd qr - lsocvd qi - lsocvd qs) / rho` as written | same order; the branch is a static selection on `inwp_gscp`, `ldetrain_conv_prec` |
| S10 | sanity check :550-566 | sequential: the limiter (:553-558) updates `qc_tot`, `qi_tot`, `qv_tot`; the removal test (:561) uses the updated values; `qv + qc + qi - qc_tot - qi_tot` left to right; `(qv_tot - 0.1 qv)` formed twice with the same operands | same order with `where` on the same conditions |
| S11 | `t_2m - (tmelt + 1.5_wp)`, `radsw + radlw + turb + dyn`, `-0.5_wp*(w(k)+w(k+1))*rho*grav` | parentheses and left-to-right association as written | keep the grouping (the 24 x 20 synthetic input fixture mixes magnitudes from 1e-12 to 1e-3 so a re-association shows) |
| S12 | constants | ICON's `mo_physical_constants` as the compiled oracle returns them: `banked/fixtures/meta.json` "constants" (grav 9.80665, alv 2.5008e6, als 2.8345e6, alf 333700, cpd 1004.64, cvd 717.5999999999999, rd 287.04, tmelt 273.15; `lfocvd` 465.0222965440357, `cpdocvd` 1.4000000000000001, `ticeini` 256.15, `zcldlim` 1e-8) | ICON constant set already in the repo (`R_d_icon`, `g_icon`, ...); derived values folded with the same IEEE operations; a constant that divides is read from a traced value (XLA turns `x / literal` into `x * (1 / literal)`, cloud_cover vote W2) |

## Switches and their smooth default (RULE 5, stage C)

Width fields of `IconSlowphysConfig` (0 = ICON's hard form, `ICON_SLOWPHYS_HARD_LIMIT` = all 0): `detrainment_width` 1e-12 kg m-3 s-1,
`presence_width` 1e-9 kg/kg, `temperature_width_K` 0.1 K, `limiter_rel_width` 0.01, `positive_part_rel_width` 0.01. The hard limit is
bitwise with the oracle on all 39 calls, 25 of this module and 14 of the non-orographic drag (jobs below). "Largest gap" is |smooth - ICON| over the fixture's largest value of
the named output, from `tests/atmosphere/icon_slowphys_interface_smooth_gaps.json` (measured under the fixed XLA flags above), on the in-band
oracle fixtures (`conv_post_band`, `cldcov_band`, `cldcov_band_eps`) unless another fixture is named. Every row with a width field has the three tests
(hard limit, recorded gap, `check_grads` at the default) in `tests/atmosphere/test_icon_slowphys_interface_oracle.py`
(`SITES`; the two signs of the SSO cap, the three running maxima and the two clips are separate entries there: 19 for the 15 rows with a width). A fourth test scans the whole band of
each site, both edges included, and finds no jump of value or slope at the default and the jump of the hard form.

| site | ICON form | smooth form | width field | largest gap | invariant broken |
|---|---|---|---|---|---|
| conv :679 | `ti > 0` gate of the re-partition | weight `step_rel(ti)`, blended with `if_` | `detrainment_width` | 6.3e-7 of `ddt_qi` | none (qc + qi kept) |
| conv :679 | `T > 256.15` | kept exact: `wfac` and its slope are 0 there (vote C3) | - | 0 | none |
| conv :680 | `MIN(1, 0.25 (T - 256.15))` | `min_rel` | `limiter_rel_width` | 2.5e-3 of `ddt_qi` | none (<= 1) |
| conv :680 | `MAX(0, sum)` = `wfac` | `positive_part_rel`, scale 1 | `positive_part_rel_width` | 1.4e-3 of `ddt_qi` | none |
| conv :681 | `MIN(0, T(mtop_con) - 256.15)` | minus the positive part of the opposite | `temperature_width_K` | 3.5e-3 of `ddt_qi` | none (<= 0) |
| conv :764 | `MAX(0, T(k950) - tmelt)` | `positive_part_rel`, absolute band | `temperature_width_K` | 2.8e-2 of snow, 9.4e-3 of rain | none (rain + snow kept) |
| conv :765 | `MAX(0, t_2m - (tmelt + 1.5))` | same | `temperature_width_K` | 2.8e-2 of snow, 9.4e-3 of rain | none |
| conv :764 | `MIN(1, product)` = `convfac` | `min_rel` | `limiter_rel_width` | 2.8e-3 of snow (`conv_post_synth`, column 19) | none (<= 1, snow >= 0) |
| mo_util_phys :152 | `MAX(0, V850 - V950)` | `positive_part_rel`, scale V850 + V950 | `positive_part_rel_width` | 1.7e-2 of the gust (`conv_post_tb_l32`, column 13) | none |
| conv :787 | `MIN(1, 0.5 z_ddspeed)` | `min_rel` | `limiter_rel_width` | 2.5e-3 of the gust | none |
| conv :798, :800, :809 | `MAX(stored, new)` | stored + `step_rel` x (new - stored) | `limiter_rel_width` | 5.0e-3 of each maximum | none (never decreases, never above the true maximum) |
| gw :200, :202 | `SIGN(MIN(ssolim, ABS(x)), x)` | `max_rel(min_rel(x, lim), -lim)` | `limiter_rel_width` | 2.5e-3 (`sso_synth_low`, `sso_synth_nest`); 7.1e-4 on the SSO bank | none (<= the limit) |
| cldcov :553 | `qv_tot < 0.1 qv` | `max_rel(qv_tot, 0.1 qv)`; the condensate gives the difference | `limiter_rel_width` | 2.5e-3 of `qv_tot` | floor kept; total water: below, "Water" |
| cldcov :553 | which cells the limiter acts on, `qv_tot < qv_new` in the port | kept exact: the shares are 0 with continuous slope at its edge while the condensate is >= 0 (vote W10; job 11937699: value jump 0 of both condensates and 2e-19 kg/kg of vapour, which is rounding; slope jumps below 1e-7) | - | 0 | none; a negative condensate would jump to 0 there, as in ICON's IF |
| cldcov :554 | `MAX(zcldlim, qc_tot + qi_tot)` | `max_rel` | `limiter_rel_width` | 2.8e-6 of `qi_tot` | total water: below, "Water" |
| cldcov :555, :556 | `MAX(0, qc_tot + ...)`, `MAX(0, qi_tot + ...)` | `clip_q` = `positive_part_rel`, scale = sum of the terms | `positive_part_rel_width` | 4.8e-4 of `qc_tot`, `qi_tot` | total water short by up to 0.3 % of that phase inside the band (vote C6; ICON's clip adds water when it binds) |
| cldcov :561 | `qc_tot + qi_tot < zcldlim` | weight `step_rel(zcldlim - sum)`, blended with `if_` | `presence_width` | 0.97 of the cover (`cldcov_synth` column 8, one float below the threshold, where the smooth form keeps nearly the whole cloud; the fixture's largest cover is in another cell); at most 1e-8 kg/kg of condensate, which in `cldcov_band_eps` (clouds near 1e-8 kg/kg) is 8.1e-3 of `qv_tot`, 1.36 of `qc_tot` and 2.05 of `qi_tot` | none (water kept) |

What the smooth form does not keep (codex, stage D round 1; each measured by a test):

- Water of the diagnosed cloud. Short by up to 0.3 % of a phase's condensate inside the band of the clips (vote C6). And up to 3e-11 kg/kg more than
  ICON creates, for condensate below about 1.01 `zcldlim` (the band of the floor ends at 1.01005 `zcldlim`): where the floor of cldcov :554 exceeds the condensate, a phase that is (nearly) absent is charged a
  part of the vapour deficit, the clip at zero refuses it, and that water appears. ICON does this below `zcldlim` (2.8e-10 kg/kg in
  `cldcov_synth`, column 3). The smooth floor, up to 0.25 % above ICON's between 0.99 and 1.01 `zcldlim`, adds at most 2.5e-11; the smooth vapour
  limiter, up to 2.5e-4 qv above ICON's, adds at most 2.8e-12 (at its tie qv <= condensate / 0.9). Examples with ICON at 0: qv = `qi_tot` = 1e-8:
  2.494e-12; qv = 5e-9, `qi_tot` = 4.5e-9: 6.875e-13. `test_smooth_cloud_check_creates_a_little_water_near_zcldlim` has both and 400000 random
  cells (largest surplus 2.15e-11; 2.17e-11 to 2.33e-11 with three other seeds, job 11937699); `test_invariants_of_the_default` has the fixtures.
  The bound is a statement for fp64 (vote W12). In fp32 the rounding of total water is larger: 1.54e-9 kg/kg is the largest
  value in 400000 random cells with vapour between 1e-6 and 1e-2 kg/kg (job 11937699), and the same for ICON's hard form in fp32. That is a sample, not a
  bound: codex (D10) gives a cell with four rounding errors that add up to 2^-29 = 1.86e-9 kg/kg.
- Slopes inside a one-sided band. The form starts with slope 0 and meets ICON's value at the end of the band, so its slope must exceed
  ICON's in between: up to 4/3 times for `positive_part_rel` (t(2 - t) x; 1.336 for the clips, whose scale moves with x), 27/16 = 1.69 times for `step_rel(x) x` (the ice-tendency gate, the
  running maxima). For 0 < `ddt_qi` < 1e-12 kg m-3 s-1 and `wfac` > 16/27 the returned ice tendency can fall while the input rises
  (codex: slope 0 instead of ICON's 0.2 at `ddt_qi` = 5e-13, `wfac` = 0.8). No realistic fixture cell lies in that band (vote C2).
- Both operands exactly 0. The relative bands of `max_rel`, `step_rel` and `positive_part_rel` close there; the value is ICON's, the
  function keeps a corner and AD returns a finite convention. Running maxima at stored = new = 0: derivative 1 for the stored
  value, 0 for the new one (ICON's MAX at the tie: the reverse). Clip of an absent phase while the vapour limiter acts: the derivative of
  the clip's argument, by `icon_switches.clip_q`, the helper the microphysics ports use for `MAX(0, q + dq)` (vote U1; stage C had the plain
  positive part, derivative 0; the values are the same). It is a convention, not always the slope of a phase that appears: the clip's own
  band can lower that slope (codex D3: 0.0075 instead of 0.01 where 1 % of the condensate remains).
  `test_zero_operands_have_a_finite_derivative`.

Not smoothed: `ktype == 1` and the indices `mtop_con`, `k850`, `k950` (integers without gradient, vote C10): the gust
still jumps when the convection scheme changes type. The wind speed `SQRT(u**2 + v**2)` keeps its cone at zero wind: value 0 with
derivative 0 there (`safe_sqrt_nan`, which leaves a NaN wind NaN, vote U5) instead of a NaN derivative. Two comparisons of real values stay
exact in the default, `T > 256.15 K` (vote C3) and `qv_tot < qv_new` (vote W10): both separate two equal values. The second one does so only while
the scheme's condensate is not negative; with -1e-7 kg/kg of liquid the value jumps by 1e-7 at the edge (job 11937699), as in ICON. The seven
cloud fixtures (four of them outputs of ICON's cloud schemes) hold no negative condensate. State-independent, ported exactly: `inwp_turb`, `inwp_gscp`, `ldetrain_conv_prec`, the two lightning flags, `kstart_moist`, `zf <= 20000` (grid).

### Audit record of the rules (stage B)

The comparison `port/compare_port.py` (job 11931945 on commit 7be6249160, fp64, `XLA_FLAGS="--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp"`, node g058) gave `RESULT constants: 14/14 of the oracle's values bitwise in the
port` and `RESULT hard port: 161/161 items bitwise (36 fixtures, entries conv_pre, conv_post, sso, gwd, cldcov)` on the
first run, so no rule had to be revised. "Evidence" names the banked arrays that exercise the rule; "caught by" the
one-site mutant that breaks it (`--mutant`, exit 4).

| rule | source span | assumptions | evidence (bitwise) | caught by | known failure conditions |
|---|---|---|---|---|---|
| S1 | conv :680-681, :764-765, :787, :798-809; gw :200, :202; cldcov :554-556; mo_util_phys :152 | gfortran 10.2 -O0 operand order as in `banked/minmax_sites.txt` | all arrays; signed zeros at :555 (`cldcov_synth`) and at the running maxima (`conv_post_synth`) | `post_max_order`, `cld_max_order` | 14 sites: order only read from the disassembly; another compiler or a NaN may differ |
| S2 | gw :200, :202 | real(8) | `sso_*`: `ddt_u_sso`, `ddt_v_sso` (signed zeros in `sso_synth_low`) | `sso_top` (the factor before it) | none known |
| S3 | gw :119-127 | static heights, host evaluation | `sso_*`: `ssolim` | direct test of the values | `vct_a` cannot be a traced array |
| S4 | conv :290 | product of two literals | `conv_pre_tb_l137_turb0`: `z_qhfl` | - | none known |
| S5 | mo_util_phys :152 | finite squares | `conv_post_*`: `con_gust` | - | winds above about 1e154 m/s overflow, as in ICON |
| S6 | conv :310-346, :660-757; cldcov :229-240 | `kstart_moist` static, 1-based | fixtures with `kstart_moist` 1, 3, 4, 5, 6, 44 | - | none known |
| S7 | conv :681, :764, :782-785 | 1-based index arrays | `conv_post_*` | direct test of the clipping | an index outside 1..nlev where ICON reads: ICON undefined, port returns the edge level |
| S8 | conv :679-697 | all three updates use the old ice tendency | `conv_post_*`: tendencies | `post_latent` | none known |
| S9 | conv :721-757 | static branch | `conv_post_synth_sbm`, `conv_post_synth_sbm_detrain` | - | none known |
| S10 | cldcov :550-566 | sequential updates | `cldcov_*` | `cld_sum`, `cld_max_order` | none known |
| S11 | conv :321-346, :765 | grouping as written | `conv_pre_*` (sums), `conv_post_*` (:765, `rain_con_rate`, `snow_con_rate`) | `pre_sum` | XLA's default passes re-associate and fuse: as shipped the module differs from ICON by round-off, at most 2.7e-16 of the array's largest value (section "What "bitwise" means here") |
| S12 | mo_physical_constants, conv :188-192 | folded as IEEE operations | the 14 constants | - | none known |

RULE 4 search (`grep -rniE` over the `*.py` files of `packages/` and `src/`, repeated 2026-12-24): `ticeini|256\.15|wfac`
hits only ocean code named `wface`; `sanity_check|qv_tot` one docstring of `icon_cloud_cover.py`; `ssolim|20000\.` the SSO
port's note that this limit is not ported, and unrelated heights; `con_gust|gust` gustiness floors of surface-flux
code and the downdraft speed of the convection port (this kernel's input `z_ddspeed`), not the 850 - 950 hPa gust; `convfac|snow_con` nothing of this kind. Reused: `fmax_gf10` / `fmin_gf10`
(`icon_switches.py`), `IconCloudCoverConfig.zcldlim`, the ICON constants of `legoesm.constants`, and
`ifs_wms.wms_drag` for the non-orographic lines.

## Fixtures (votes Q8, Q10, Q11, R2, C13)

39 oracle calls (36 of stage A, three "band" calls added in stage C), inputs (`in_*`) and outputs (`out_*`) in `banked/fixtures/<name>.npz`, switches and
sources in `meta.json`; 0.9 MB in total. Arrays [column, level], level 0 = model top.

- Realistic inputs are outputs of the compiled ICON schemes already banked in this repository: the convection
  bank `tiedtke_bechtold/banked/fixtures` (N40_L32 16 x 32, N40_L137 5 x 137, N40_STRESS 3 x 32: cumastrn's
  tendencies, `ktype`, `kctop`, surface rain / snow flux, downdraft speed, `k950`), the SSO bank
  `sso_cosmo/banked/fixtures` (l90_default, l90_strong 14 x 90, l60_enhanced 7 x 60, raw `dudt` / `dvdt` at
  factors 1 and 8), all 13 fixtures of `gwd_wms/banked/fixtures`, and `cloud_cover/banked/fixtures`
  (koe_base at `kstart_moist` 1 and 5, cosmo_base, simple_gridscale, 32 x 14).
- What those banks lack is built by `run_oracle.py` and banked as input: `rho = p / (rd T)`, `k850` by the rule of
  mo_nwp_phy_init.f90:1368-1387, `t_2m = T(lowest level) + seeded offset in [-3, 3] K`, seeded `w` and
  radiation / turbulence tendencies, `vct_a` = the SSO fixture's own half-level heights
  (`top ((ke - i) / ke)**expo`, 75 km and 1.8 for 90 levels, 30 km and 1.5 for 60; checked against the bank's
  full-level geopotential), seeded "before" values of INOUT state.
- Synthetic seeded columns (24 x 20 for convection and cloud cover, 12 x 20 and 12 x 8 for the drags) put
  cells on both sides of every switch and on exact ties: T = 256.15 and its next float, 0.25 (T - 256.15) = 1,
  `wfac` sum exactly 0, ice tendency 0 and -0.0, `convfac` factors 0 / inside (0, 1) / product exactly 1,
  `z_ddspeed` 0 / 0.7 / 2.0, equal 850 and 950 hPa winds (`k850 = k950 = 2`), |tendency| = cap and its two
  neighbours, top-level 0.4 (x 0.125 = 0.05), +0.0 and -0.0 columns, a full-level height of exactly 20000 m,
  `nshift_total = 3`, `qc_tot + qi_tot = zcldlim`, `qv_tot = 0.1 qv` (found by search), zeros of opposite sign
  at the three running maxima and a `qc_tot = -0.0` column in the limiter (vote R10). Synthetic stress, not
  climate.
- Band columns (vote C13, job 11932215): `conv_post_band` (32 x 8, three columns per switch site), `cldcov_band` (6 x 3)
  and `cldcov_band_eps` (4 x 3) sit inside the smoothing bands of the port's default, each column in the band of one
  switch only, except: columns 27-29 of `conv_post_band` have the three running maxima in their bands (separate inputs and
  outputs), its columns 30 and 31 are in no band, and column 3 of `cldcov_band` has both clips in their band (4 only the liquid one,
  5 only the ice one). The 36 older files are byte-identical in that run and the oracle library has the same sha256.
- Static switches, over all fixtures (`meta.json`): `inwp_turb` 0 (realistic, `conv_pre_tb_l137_turb0`) and 1;
  `inwp_gscp` 1 and 8, `ldetrain_conv_prec` on (both only in the synthetic SBM fixtures); the lightning flags
  off and on: `lcompute_lpi` on in `conv_post_tb_stress`, `conv_post_synth`, `conv_post_synth_sbm_detrain`, `conv_post_band`,
  `lcompute_lfd` in the same without `conv_post_synth_sbm_detrain`; `kstart_moist` 1 and 4 (synthetic), 3, 5,
  6 and 44 (realistic); `nshift_total` 0 and 3 (synthetic).
- No NaN or Inf inputs: ICON defines no handling for them here. The only NaN the oracle receives sits in array
  slots ICON must not read (rain / snow flux above the surface level); every output cell ICON writes is
  asserted finite, and the unwritten cells of O6 are asserted to be exactly the NaN cells.
- Correction to the premise of vote Q10: the liquid clip `MAX(0, qc_tot + ...)` (:555) DOES bind with
  non-negative inputs when `qc_tot + qi_tot < zcldlim`, because the floor in the denominator of `zf_ice`
  detaches the two shares (column 3 of `cldcov_synth`: qv 1e-9, `qc_tot` 3e-9, `qi_tot` 2e-9; codex pointed at the
  same case). The ice clip (:556) binds when `0.9 qv + qc + qi` is negative; columns 4 and 5 carry such cells
  (qc = -1e-9 at qv = 1e-10; qi = -1e-12 at qv = 0). With exactly zero available water it can also bind by
  rounding alone (codex round 3: `qc_tot` = 18 x 2^-20, `qi_tot` = 7 x 2^-20 gives a pre-clip ice value of
  -8.5e-22, checked with numpy); no fixture relies on that. The vote's choice (add the cells) stands.

## Evidence (stage A)

All jobs: gfortran 10.2.0, glibc 2.28, Xeon Gold 6226R; logs in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_slowphys_interface_postproc/oracle-<job>.log`.

| job | commit | what it shows |
|---|---|---|
| 11922633 | 70eb8b6210 | first build; 363/363 arrays bitwise between the builds |
| 11922680 | d50990cede | after review round 1; first bank |
| 11922685 | a797bd1270 | that bank rebuilt on another node (g064 against g207): 364/364 items bitwise against the committed files |
| 11922733 | b6c874499f | after review round 2 and vote R10 (signed-zero cells): THE BANKED RUN (node g207) |
| 11922750 | 60f9cc96f1 | the banking commit rebuilt on another node (g064): `RESULT compare fix_oracle vs fixtures: 364/364 items (arrays of 36 files + meta.json) BITWISE equal` |
| 11922769 | 8bd474e6dd | the same gates after review round 3: 364/364 items bitwise against the committed bank; `RESULT negative control: compare exits 4 on exactly the flipped array` |
| 11922778 | d3d17e305d | THE LAST CODE COMMIT of stage A (node g064), after review round 4: `RESULT compare fix_oracle vs fix_r8: 364/364 items ... BITWISE equal`, `RESULT compare fix_oracle vs fixtures: 364/364 items ... BITWISE equal`, `RESULT negative control: compare exits 4 on exactly the flipped array`, census 38 sites, coverage total 0 |

Decisive lines of job 11922733 (the banked run):

- `RESULT fixtures .../fix_oracle: 36 calls banked, 0.91 MB; problems: none`
- `RESULT compare fix_oracle vs fix_r8: 364/364 items (arrays of 36 files + meta.json) BITWISE equal`.
  The `-fdefault-real-8` library is byte-identical to the oracle library (`banked/manifest.txt`: `lib_oracle`
  and `lib_r8` have the same sha256 d08dd5cd1b40...): the flag changes no generated code. (The compiled
  `mo_kind.f90:111-112` does hold two unsuffixed `1.0` PARAMETERs, in an inquiry function nothing calls.)
- `RESULT compare fix_oracle vs fix_cov: 364/364 items ... BITWISE equal`
- `RESULT negative control: compare fails on exactly the flipped array: RESULT compare fix_oracle vs fix_flip:
  363/364 items (arrays of 36 files + meta.json) NOT bitwise`
- `RESULT gwd span vs gwd_wms bank (out_tenu_post / out_tenv_post): 26/26 arrays bitwise equal`: lines gw :255-277,
  extracted here by script, applied to the raw tendencies of the 13 fixtures of the earlier gwd_wms bank, give
  that bank's post-processed tendencies. `ifs_wms.wms_drag` was matched bitwise against those (inventory row
  `gwdrag_wms`), so the non-orographic factor and cap are already ported and are not converted again.
- `RESULT census fix_oracle: 38 sites (expected 38); sites with an arm never taken: none` (`banked/census.txt`)
- `RESULT coverage total: 0 uncovered lines / source branches in the extracted ICON code` (`banked/coverage.txt`)

Size of the effects on the realistic fixtures (numpy on the bank; these fixtures are identical in jobs 11922680 and 11922733): the ice-to-liquid
re-partition changes 12 of 512 cells (convection bank L32), 3 of 685 (L137), 10 of 96 (STRESS); the SSO cap
changes 8 (l90_default) and 21 (l90_strong) of 1260 u-tendency cells at factor 1, none on 60 levels (top at
30 km); the sanity check changes `qc_tot` in 22 of 448 cells after the Koehler scheme and 106 of 384 after the
COSMO scheme and removes the cover in 18 and 98 cells.

Stage C runs (`compare_port.py` and `smooth_gaps.py` under the flags of `../GAP_TABLES.md`):

| job | commit | what it shows |
|---|---|---|
| 11932215 | a36f071be5 | the oracle with the three band calls: `RESULT fixtures ...: 39 calls banked, 0.92 MB; problems: none`, `RESULT compare fix_oracle vs fix_r8: 404/404 items ... BITWISE equal`; its only failed gate is "fresh run vs banked", because the new files were not banked yet |
| 11932320 | dea4fa5168 | after banking: `RESULT compare fix_oracle vs fixtures: 404/404 items (arrays of 39 files + meta.json) BITWISE equal`, `SLOWPHYS_ORACLE_JOB_DONE` |
| 11932321 | dea4fa5168 | the smooth code at the hard limit: `RESULT hard port: 173/173 items bitwise (39 fixtures, ...)`; the gap table |
| 11932511 | 5dc52f92dd | the same comparison again, 173/173; the seven one-site mutants of the hard form each exit 4 |
| 11932759 | 57f714b66b | the scheme's test file: `81 passed` |
| 11932760 | 57f714b66b | 13 mutants of the SMOOTH form in a throwaway tree (`mutants_smooth.py` in the log directory: hard MIN / MAX / temperature band / clip / limiter at the default, another band, scale or maximum, water not returned, plain square root): `RESULT smooth mutants: 13/13 caught` |

Stage D runs:

| job | commit | what it shows |
|---|---|---|
| 11933149 | 5aa14499d5 | the harness of the reviewed head built again: 404/404 items bitwise against the bank |
| 11933400 | 22181b7cd4 | 173/173 hard limit, seven hard mutants exit 4, `102 passed`; sizes behind the test tolerances (`probe_grad.py` in the log directory): smallest derivative 0.21, smallest relative distance to the hard derivative 2.0e-4, largest finite-difference error 1.3e-8 |
| 11933399 | 22181b7cd4 | 9 mutants for the tests added in stage D (`mutants_D2.py` in the log directory: slope kink at the upper and at the lower edge of a band, linear ramp, value jump, floor of the ice share hard or too high, two wrong forms at zero operands, plain square root in fp32): `RESULT stage D mutants: 9/9 caught by the test meant for them` |
| 11933500 | b556ff8e7f | the harness after the review: 404/404 items bitwise against the bank (oracle, r8, coverage builds), negative control, `RESULT census fix_oracle: 43 sites (expected 43); sites with an arm never taken: none` (now `banked/census.txt`), coverage total 0 |
| 11933831, 11933829 | ed64233e70 | after the two kernel changes (`clip_q`, `safe_sqrt_nan`): 173/173 hard limit, `102 passed` with the unchanged gap table; `RESULT stage D mutants: 3/3 caught by the test meant for them` |
| 11934133, 11934164 | b4089886c2 | `102 passed`; 173/173 hard limit, seven hard mutants exit 4 |
| 11934013 | b4089886c2 | five slope-kink mutants of the floor and the clips: `RESULT stage D mutants: 5/5 caught by the test meant for them`; the band scan per site: one-step over two-step change at most 0.502 at the default, 1.00 for the hard form |
| 11935304, 11935305 | de531aa926 | the last commit that changes the kernel or the harness: oracle rebuilt, 404/404 items bitwise against the bank, 43 census sites, coverage total 0; 173/173 hard limit, seven hard mutants exit 4, `102 passed` |
| 11935310 | de531aa926 | four mutants for the last tests (vapour limiter hard, floor hard or twice as wide, short height array accepted): `RESULT stage D mutants: 4/4 caught by the test meant for them` |
| 11937165, 11937166 | 6f26dcbba9 | the head the audit read: oracle rebuilt, 404/404 items bitwise against the bank, 43 census sites, coverage total 0; 173/173 hard limit, seven hard mutants exit 4, `102 passed` |
| 11937435, 11937537 | 6f26dcbba9 | the audit's own one-site breaks of the port (hard and smooth form): 4/4 and 2/2 caught |
| 11937538 | 6f26dcbba9 | the audit's comparison with `XLA_FLAGS` unset: `RESULT hard port: 146/173 items bitwise` |
| 11937699 | 6f26dcbba9 | stage R, `probe_R1.py`: size of that round-off per output, the sizes behind votes W1 to W12, the water bound in fp32 |

An earlier version of the gradient tests stood on exact MIN / MAX ties and missed the mutant "hard MIN at the default" (job
11932519): there the derivative 1/2 of `jnp.minimum` equals the central difference. The tests now stand beside the tie.

## UNCOVERED

Not reached by any fixture, therefore neither "passing" nor banked:

- No line or source branch of the extracted ICON code is on this list (gcov, job 11922733: all executed). gcov reports
  untaken branches only on two header lines of `nwp_cldcov_sanity_check` (`slowphys_icon_x.f90:27-28`); these
  are gfortran's own branches for the assumed-shape dummies, not branches of the source.
- `__MIXED_PRECISION` builds (`vp` = single for `ddt_temp_pconv`, the SSO / GWD tendencies, `ssolim`,
  `ddt_temp_dyn`): the oracle is ICON's default double-precision build (vote R7).
- Partial blocks (`i_startidx > 1` or `i_endidx < nproma`), more than one block or domain, OpenACC. In ICON the
  zeroing above `kstart_moist` at conv :311-318 runs over `1..nproma`; so do the resets that are not in the
  oracle (:353-361, which stops at level nlev and leaves the surface slot of the two flux profiles to
  cumastrn, and the ART / ComIn tracer resets :368-371, :516-519). The computing loops of the extracted spans
  run over `i_startidx..i_endidx`; a JAX kernel has no padding columns (vote R1).
- Smooth default: the gaps and gradients are measured in fp64; in fp32 only dtype and finiteness (of values and gradients) are tested. The
  water bound of the cloud check does not hold in fp32 (codex D6 and D7; size in section "Switches", vote W12).
- XLA's default flags: compared with the oracle twice (jobs 11937538, 11937699), not in a test; other CPUs and GPUs not at all.
- The operand order of 14 of the 18 MIN / MAX sites: only a NaN distinguishes it, and no fixture feeds or
  produces one (rule S1).
- `inwp_turb` values other than 0 and 1 (all of them take the same `CASE DEFAULT`).
- Tracer index layouts other than qv, qc, qi, qr, qs = 1..5.
- NaN and Inf inputs. Refused by the driver (O9): `mtop_con` outside 1..nlev in a re-partitioning column
  (undefined behaviour in ICON) and `k850`, `k950` outside 2..nlev (ICON's floor is 2; `k950 = 1` in a column
  without penetrative convection would be defined in ICON and is not exercised).
- Everything listed "no" in the Scope table: stochastic convection, SPPT, MSGWAM, gw :219-231, ART.

## Votes (Claude / GLM / codex; majority wins)

Round 1, before the harness was written (prompts and answers:
`icon_port_jobs/scope2/nwp_slowphys_interface_postproc/voteA_*`; codex job 11922615):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | whole post-processing block conv :654-814 in the oracle (A) or only the three default-on pieces (B) | A | A | A | A |
| Q2 | whole input block conv :284-347 (A) or only the loop :321-346 (B) | A | A | A | A |
| Q3 | gw :219-231 precipitation sum and latitude: include and convert (A) or not ported, consumer branch absent (B) | B | B | A | B |
| Q4 | `nwp_cldcov`: reset above `kstart_moist` + sanity-check call as one entry (A) or driver not applicable (B) | A | A | A | A |
| Q5 | sha-checked extraction into include files (A) or hand copy with a diff script (B) | A | A | A | A |
| Q6 | `set_acc_host_or_device`: shim (A) or build fortran-support (B) | A | A | A | A |
| Q7 | unwritten cells: NaN prefill kept in the bank (A), zero-initialise (B), bank written slices only (C) | A | A | A | A |
| Q8 | fixtures: realistic from the upstream banks + designed synthetic (A) or synthetic only (B) | A | A | A | A |
| Q9 | GWD lines gw :255-277: include and gate against the gwd_wms bank (A) or leave out (B) | A | A | A | A |
| Q10 | negative qc / qi stress cells for the two clips (A) or list the arms UNCOVERED (B) | A | A | A | A |
| Q11 | `vct_a` from each SSO fixture's own grid + synthetic nest / 20 km tie (A) or a real ICON table (B) | A | A | A | A |
| Q12 | numpy census of the MIN / MAX / SIGN arms, failing the job on an empty arm (A) or gcov only (B) | A | A | A | A |

Round 2, decisions that came up while the harness was written and reviewed (prompts and answers:
`voteB_questions.md`, `reviewA1_codex_*`, `reviewA2_*`):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | partial blocks: add `i_startidx` / `i_endidx` and a fixture (A) or full blocks, UNCOVERED (B) | B | B | B | B |
| R2 | INOUT "before" values: seeded, banked, untouched parts asserted (A) or zeros (B) | A | A | A | A |
| R3 | tracer slots fixed at 1..5 (A) or indices passed in (B) | A | A | A | A |
| R4 | census gate fails the job on any empty arm (A) or prints only (B) | A | A | A | A |
| R5 | negative control of the comparison in the build job (A) or none (B) | A | A | A | A |
| R6 | lightning switches as two flags (A) or emulated `SIZE()` test (B) | A | A | A | A |
| R7 | default double precision only, mixed precision UNCOVERED (A) or a mixed-precision arm now (B) | A | A | A | A |
| R8 | zero resets conv :349-362: add to the oracle (A) or record "already in the repo seam" (B) | B | B | B | B |
| R9 | `tfac = foealfcu(T)`: compile again here (A) or "replaced by repo `_ifs_thermo.foealfcu`" (B) | B | B | B | B |
| R10 | signed-zero pairs at the MIN / MAX sites that can receive them: add cells and rebank (A) or state "unobservable on the bank" (B) | A | A (answered after the cells were banked; HTTP 429 before) | A | A |

Round 3, the design of the hard-form port, voted before any code was run (`voteD_*`; codex job 11922866; the prompt
calls these items S1 to S15, here B1 to B15 so that they are not taken for the translation rules S1 to S12). All
three voters chose the same letter on every item.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | home: one module `physics/icon_slowphys_interface.py` (A), three modules (B), inside `convection/` (C) | A | A | A | A |
| B2 | one function per oracle entry (A) or one per piece plus thin composers (B) | B | B | B | B |
| B3 | INOUT fields above `kstart_moist` passed through (A) or zeros (B) | A | A | A | A |
| B4 | unwritten cells: compared as "exactly the expected NaN set", not returned (A), NaN (B), zeros (C) | A | A | A | A |
| B5 | SSO limit profile on the host with the C library's `exp` (A) or as a JAX function (B) | A | A | A | A |
| B6 | `nwp_con_gust` implemented here now, one copy kept at the merge (A), or left out (B) | A | A | A | A |
| B7 | `zcldlim` from `IconCloudCoverConfig` (A), own constant (B), argument (C) | A | A | A | A |
| B8 | level index clipped into range (A), JAX default (B), one-hot (C) | A | A | A | A |
| B9 | non-orographic lines: 13 fixtures through `wms_drag`, the synthetic one through the same two smooth calls (A), 13 only (B), a second function (C) | A | A | A | A |
| B10 | mutants by source replacement inside `compare_port.py` (A), worktree only (B), a kernel argument (C) | A | A | A | A |
| B11 | contract with `differentiable: False` in stage B (A), `True` (B), none (C) | A | A | A | A |
| B12 | one array per species (A) or one tracer array (B) | A | A | A | A |
| B13 | constants as module-level floats (A) or a traced dict (B) | A | A | A | A |
| B14 | `kstart_moist` 1-based (A) or a 0-based start (B) | A | A | A | A |
| B15 | ICON's integer selectors, default arm for other values (A), booleans (B), validated integers (C) | A | A | A | A |

Round 4, the smooth default (`voteE_*`, 2026-12-24; codex job 11932080), voted before the code was written:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | config holds only widths, the ICON family's names and defaults (A), one width per site (B), ICON's coefficients too (C) | A | A | A | A |
| C2 | gate `ddt_qi > 0`: own width 1e-12 kg m-3 s-1 (A), `presence_width` 1e-9 (B), relative band (C), hard (D) | A | A | A | A |
| C3 | `wfac`: outer MAX with scale 1, `T > 256.15` kept exact (A), an extra 0.1 K step (B), scale = sum of terms (C) | A | A | A | A |
| C4 | rain / snow factor: 0.1 K bands (A) or 0.01 K (B) | A | A | A | A |
| C5 | vapour limiter: `max_rel`, floor kept (A), or positive part of the deficit (B) | A | A | A | A |
| C6 | clips: positive part, shortfall recorded (A), or shortfall returned to vapour (B) | A | A | B | A |
| C7 | removal: band below the threshold (A) or above it (B) | A | A | A | A |
| C8 | running maxima: step-weighted update (A) or `max_rel` (B) | A | A | A | A |
| C9 | SSO cap: nested `min_rel` / `max_rel` (A) or literal SIGN (B) | A | A | A | A |
| C10 | `ktype` and level indices exact (A) or a real-valued weight (B) | A | A | A | A |
| C11 | gust: scale V850 + V950, `safe_sqrt` (A) or scale 1 m/s (B) | A | A | A | A |
| C12 | gap table per field, fixture, output and column (A) or one number per column (B) | A | A | A | A |
| C13 | switches without a column in their band: new oracle fixtures (A), port only (B), "no gap" (C) | A | A | A | A |
| C14 | gradient test per switch site (A) or per width field (B) | A | A | A | A |

Codex on C8: repeated calls still converge upward to the true maximum (true up to rounding: an increment below one unit in the last
place is lost, codex stage D round 1; they never pass it). Codex on C11: a zero
derivative at calm wind alone does not make the speed C1 (true; stated above).

Round 5, choices of stage C that had not been voted (T) and choices of stage D (U) (`reviewD*_codex_*`, `reviewD*_glm_*`):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| T1 | `check_grads` order 1, forward and reverse, eps 1e-4, tolerance 1e-5 (A) or 1e-6 (B) | B | B | B | B |
| T2 | gradients taken 0.15 unit beside the banked cell (A) or elsewhere (B) | A | A | A | A |
| T3 | the derivative must exceed 1e-3 (A) or 0.1 (B) in the site's unit | B | B | B | B |
| T4 | smooth and hard derivative differ by more than 1e-6 (A) or 1e-4 (B) relative | A | B | A | A |
| T5 | invariants: qc + qi 1e-20 kg m-3 s-1, rain + snow 1e-14 relative, cloud water shortfall 3.0e-3 of the condensate, with a floor of 1e-18 kg/kg that only codex's copy of the question named (voted again, W5) (A) or tighter (B) | A | A | A | A |
| T6 | jit against eager 1e-12 relative plus 1e-13 of the array maximum (A) or other (B) | A | A | A | A |
| T7 | band fixtures at 0.25 / 0.5 / 0.75 of the one-sided bands and at -0.5 %, 0, +0.5 % around the ties (A) or other (B) | A | A | A | A |
| U1 | clips of the diagnosed phases where the phase is absent: `clip_q` of the microphysics ports (A) or the plain positive part, derivative 0 (B) | A | A | A | A |
| U2 | water created near `zcldlim`: record, test and bound it, the bound then being 2.5e-11 (A) or change the form (B); the raised bound is W1 | A | A | A | A |
| U3 | ice-tendency gate with slope up to 1.69: record it (A) or `positive_part_rel`, slope up to 1.33 (B) | A | A | A | A |
| U4 | band scan: +-2 units, 4001 points, one-step over two-step change below 0.6 at the default and above 0.9 for the hard form (A); the same with the :554 switch isolated and non-finite samples refused (B) | B | B | B | B |
| U5 | wind speed: `safe_sqrt_nan`, a NaN wind stays NaN, as on `feat/icon2-nwp_util_phys` (A), or `Switches.sqrt`, which turns it into 0 in the smooth mode (B) | A | A | A | A |
| U6 | running maxima at stored = new = 0: record and test the derivative of the stored value (A) or special-case it here (B) | A | A | A | A |
| U7 | `vct_a` shorter than the levels need: `ValueError` in the kernel's host function (A) or NumPy's silent broadcast (B); codex was asked only in round 6 (W11), after having raised the point in D5 | A | A | A (W11) | A |

Claude's picks T1 and T3 were made after reading codex's reasons (the measured margins); the others before. GLM was asked U4 as "keep or
change" on the revised form and kept it. No file held GLM's answers to round 4 (C1 to C14), so it was asked again in stage D with the code in
view: A on all fourteen (`reviewD1_glm_smooth_answer.txt`).

Round 6, settings the independent audit found without a vote (stage R; `voteR_*`; codex job 11937742; sizes measured before the vote, job 11937699,
`probe_R1.py`). None of them had been put to a vote; W1 replaces the bound of U2, which round D5 had raised on its own:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| W1 | upper bound of the water created beyond ICON: 3.0e-11 kg/kg (A; analytic worst case 2.81e-11, largest seen 2.33e-11 in 4 x 400000 cells) or 2.85e-11 (B) | A | A | A | A |
| W2 | its random cells: seed 0, 400000 cells, five species log-uniform in 1e-12 to 1e-7 kg/kg, each absent in one third (A) or other (B) | A | A | A | A |
| W3 | the largest surplus must also exceed 2.0e-11, so that a changed form is noticed (A) or no lower bound (B) | A | A | A | A |
| W4 | surplus at most 1e-21 above 1.0101e-8 kg/kg of condensate (A; band edge 1.01005e-8, measured 1.3e-23) or other (B) | A | A | A | A |
| W5 | floor under the shortfall of 3.0e-3 of the condensate: 1e-18 kg/kg on the fixtures, 1e-21 on the random cells (A; measured need 0) or none (B) | A | A | A | A |
| W6 | two worked examples: ICON's own surplus below 1e-23 and the formula to 1e-6 relative (A) or to 1e-12 (B; measured 7e-14) | A | A | B | A |
| W7 | zero operands: derivative 0.5 to 1e-12 (measured 0), value over amount at 1e-9 kg/kg to 1e-5 (measured 5.6e-6, a real curvature) (A) or other (B) | A | A | A | A |
| W8 | SSO limit profile against its formula: 1e-15 relative (A) or exact equality (B; measured 0) | A | A | B | A |
| W9 | band scan: grid offset 3.3e-4; at cldcov :554 the available water lowered by 2.3e-10 kg/kg; total water read at the two clips (A) or other (B) | A | A | A | A |
| W10 | `qv_tot < qv_new` in the default form: exact and recorded (A), dropped, so that a negative condensate is always set to 0 (B), a smooth weight (C) | A | A | A | A |
| W11 | U7 asked again, for codex: short height array raises `ValueError` (A) or broadcasts (B) | A | A | A | A |
| W12 | the water bound in fp32: stated for fp64 only, with the measured fp32 rounding (A) or the redistribution rewritten for fp32 (B) | A | A | A | A |
| W13 | other probe settings of the test file: cells and units of `SITES`; a recorded gap exceeds 1e-12; sums normalised with 1e-300 (vjp) and 1e-30 (fp32); fp32 on `conv_post_band`, `sso_synth_low`, `cldcov_band`; rejected width -1.0; level index probes -1 and 99 (A) or other (B) | A | A | A | A |
| W14 | oracle driver: seeds 1, 2, 3, 20 to 22, 30 to 32, 40 to 42, 50, 11 and the draw ranges of its generators; SSO height table to 1e-12 relative + 1e-6 m2/s2; `ssolim` in (0, 0.05] and non-decreasing downward; exactly 43 census sites (A) or other (B) | A | A | A | A |

Every setting stays as it was: W6 and W8 were 2 to 1 (codex preferred the tighter value; GLM: exact equality would pin the C library's `exp`). Asked for
anything missing (W15), codex and GLM named only requirements without a tolerance (exact bounds on the vapour floor, the running maxima and the SSO limit, exact
derivatives at zero operands and calm wind, a non-zero VJP, equal clipped level indices, exact counts), the gap tolerances of CLAUDE.md RULE 5 and the index guards O9.

Decisions named by the voters and taken over without a separate vote because they were forced by the method
(all three agreed in substance): constants only from the compiled `mo_physical_constants`; conv :188-192
extracted verbatim; the index guards O9; `nwp_cldcov_init` classified as configuration.

## Review record

| round | commit | codex | GLM | outcome |
|---|---|---|---|---|
| 1 | 70eb8b6210 | FIX, 6 findings (job 11922635) | no answer (HTTP 429) | all six acted on, see below |
| 2 | b0ffb55543 | FIX, 2 of the 6 half done + 8 new (job 11922714) | no answer (HTTP 429) | all acted on, see below |
| 3 | 60f9cc96f1 | FIX: 3 of the round-2 items incomplete + 2 statements in this file (job 11922751) | no answer (HTTP 429) | all acted on, see below |
| 4 | 8bd474e6dd | FIX: round 3 resolved, 2 new (job 11922770) | no answer (HTTP 429) | both acted on, see below |
| 5 | d3d17e305d | FIX: round 4 resolved, 2 statements of this file wrong (job 11922779) | no answer (HTTP 429) | both corrected, see below |
| 6 | fbda3b1c13 | FIX: round 5 resolved, 2 wordings wrong (job 11922791) | SHIP on the one entry it saw (cloud cover), see below | both wordings corrected in the commit that adds this row; NOT re-reviewed |

Review status at the end of stage A: NOT CONVERGED within the six rounds the brief allows. Codex said FIX in
every round; the item count went 6, 10, 5, 2, 2, 2, and since round 4 every item is a statement of this file or
of the routine-table notes, not the oracle, the fixtures or a gate ("The reviewed span boundaries, wrapper
argument order, kinds, ranks, initialization and execution order otherwise agree with ICON", round 1; "The
banked job's comparison, coverage and census summaries agree with its log", round 3). GLM reviewed only the
cloud-cover entry of the wrapper (SHIP); its three remarks concerned lines the excerpt did not show
(`IMPLICIT NONE` is at `oracle_wrapper.f90:20`; `nproma` and the tracer indices come from `stubs.f90`; ICON
declares `qv`, `qc`, `qi` INTENT(IN) at cldcov :524-527). It confirmed that "reset, then check, with the
scheme output passed in" equals ICON's "reset, scheme, check" (disjoint level sets).

Codex round 1, each finding measured before acting:

1. "`tfac = foealfcu(T)` (cldcov :269-275) is left out and the cloud-cover bank feeds a linear ramp." Held as a
   scope gap in the table, not as a missing conversion: `_ifs_thermo.foealfcu` is the converted function and
   the convection oracle compares it with the compiled one (`tiedtke_bechtold/oracle_wrapper.f90:134`,
   `port/compare_port.py:38`). Recorded in the Scope table and the routine table (vote R9). The linear ramp
   in `cloud_cover/fixtures.py:72` is an arbitrary INPUT of that oracle, not a claim about `foealfcu`.
2. "The zero resets conv :353-361 and `tot_cld(qi) = 0` at cldcov :420 are outside the spans." True; both are
   assignments of zero. Recorded in the Scope table (vote R8); the wrapper comment that said the dispatch
   writes only levels `kstart..nlev` was wrong for `CASE (4)` and is corrected.
3. "The census uses `np.hypot`, ICON squares, adds and takes the root." Adopted (census only; no banked number
   changed: `compare` of job 11922633 against 11922680 is 364/364 bitwise).
4. "Index guards report after the compiled call and lack upper bounds." Adopted: hard stop before the call (O9).
5. "`compare` ignores meta.json." Adopted.
6. "gcov failures are swallowed and an empty coverage report passes." Adopted: gcov errors, a span without an
   executed line, a never-executed line or an untaken source branch fail the job.

Codex round 2 (on b0ffb55543), each measured:

1. meta.json was compared after decoding, so `True` equals `1`. Adopted: bytes.
2. gcov's `=====` lines were not counted as uncovered. Adopted.
3. Rule S1 claimed that ties expose the operand order. Wrong for equal non-zero values: only a (+0, -0) pair or
   a NaN does. Rule rewritten; vote R10 added signed-zero cells; the banked outputs now show the order at the
   four sites that can receive such a pair.
4. "five BIND(C) entries": six with `oracle_constants`. Corrected.
5. The 850 hPa index rule was cited as mo_nwp_phy_init.f90:1366-1386; the loop and its floor are :1368-1387. Corrected.
6. "identical libraries, so no literal lacks a kind suffix" overclaimed (`mo_kind.f90:111-112`). Statement narrowed.
7. The partial-block note missed the second full-width loop conv :353-361. Added.
8. The routine note of `nwp_cldcov_init` attributed `icldscheme`, `clc_diag`, `q_crit` to the repo's
   `IconCloudCoverConfig`; grep finds none of them there. Note corrected.
9. The negative control accepted any failure of the comparison, also a crash. Adopted: exactly the planted line.
10. An empty census passed. Adopted: the site count is fixed (38).

Codex round 3 (on 60f9cc96f1; it confirmed the signed-zero cells and the census counts 2, 2, 1, 17), each measured:

1. Rule S1 said no finite input can expose the order at the other 14 sites. Counterexample confirmed with
   numpy: winds of 1e200 overflow to Inf - Inf = NaN inside `nwp_con_gust`. Rule narrowed to finite intermediates.
2. The partial-block note still missed the ART / ComIn resets conv :368-371, :516-519. Added.
3. The negative control accepted a crash that happens after the summary line, and a mismatch of array names.
   `compare` now exits 4 for "difference found" (a crash exits otherwise), every difference line ends in
   `NOT bitwise`, and the control requires status 4 with the planted line as the only difference.
4. "every output is asserted finite" contradicted the NaN cells of O6. Reworded.
5. "the ice clip binds only for negative available water": false by rounding at exactly zero water (their
   example reproduced: pre-clip value -8.5e-22). Reworded.

Codex round 4 (on 8bd474e6dd; "All five round-3 findings are resolved"), each checked against the source:

1. O9 called every `k850` / `k950` outside 2..nlev undefined behaviour. ICON reads level `k - 1` only where
   `ktype == 1` (conv :776-787) and `temp(k950)` everywhere (:764). O9 and UNCOVERED reworded; the guard itself
   stays (it is ICON's own floor).
2. `compare` printed a wrong "equal / total" count when the array names of a file differ (the exit status was
   right). Fixed: such a file counts as one item.

Codex round 5 (on d3d17e305d; "Both round-4 findings are resolved"), each checked with grep:

1. The Scope table credited `icon_cloud_cover.py` with the scheme dispatch. It holds the schemes as separate
   functions and no dispatcher over `inwp_cldcover` (only `icon_cloud_cover_simple` takes 0 or 5). Corrected,
   also in the routine table.
2. OPEN FOR COORDINATOR 7 said the 273.15 / 273.16 K difference of the liquid fraction is recorded in
   `icon_cloud_cover.py`. It is not; the item now states it as an unmeasured finding.

Codex round 6 (on fbda3b1c13; "Both round-5 findings are resolved"):

1. The Fixtures section listed the arms of the static switches under the synthetic columns although several
   are realistic fixtures. Now a separate bullet that says which is which (read from `meta.json`).
2. The routine note of `nwp_cldcov_init` said CASE (1) calls the converted Koehler initialisers. It calls
   `nwp_cldcov_koe_driver_init` (mo_nwp_cldcov_koe_driver.f90, not one of this scheme's files). Note corrected.

### Review of the hard port (stage B)

| round | commit | codex | GLM | outcome |
|---|---|---|---|---|
| B1 | b78aa626e8 | SHIP, 2 RISK + 4 NIT (job 11931973) | SHIP on each of its three parts: SSO limit and cloud check, convection post-processing, convection inputs (pasted code, `reviewB_glm_answer.txt`) | all codex items acted on, below |

Codex B1, each checked first: (1) `np.stack` would promote a float32 species to float64 before the bitwise comparison:
true, the stacks now refuse any cast (`NO_CAST`). (2) `gwd_synth` repeats the two smooth calls of `wms_drag` instead of
calling it: true and intended (vote B9), so that fixture is no regression test of `wms_drag`; the other 13 are.
(3) The docstring said the convection port returns `k850`: it does not; corrected. (4) The contract missed the lightning
fields: added, units from mo_nwp_phy_state.f90:5171-5339. (5) Four line numbers of the audit table: corrected. (6) The mutant
test accepted a subset of the expected arrays: it now asks for exactly them.

GLM B1: (1) a signed zero at the liquid clip that survives to the output must be in a fixture: it is (`cldcov_synth`
column 13, mutant `cld_max_order` fails on it). (2) NaN inputs are not compared: UNCOVERED, as listed. (3)
`nshift_total > 0` needs coverage: `sso_synth_nest` has 3. (4) "ICON's `MAX(0, T(k950) - tmelt)` returns NaN for a NaN
temperature, the port 0": refuted by the disassembly (`banked/minmax_sites.txt`, `maxsd` with the difference as destination: a
NaN gives the source, 0), which is what `fmax_gf10(x, 0)` does. (5) "Are both `inwp_gscp` and `ldetrain_conv_prec` arms and the
active gust branch in the fixtures?" Yes: `conv_post_synth_sbm`, `conv_post_synth_sbm_detrain`, census line `conv_post :787`.
(6) "`full_like(qhfl_s, ...)` floods every half level if the flux arrives as [ncol, nlev+1]": the inputs are the surface values,
[ncol], as documented; no check added. (7) "`z_dtdt_sv` is not returned": it equals the returned `z_dtdt` on every level ICON
writes (vote B4), stated in the docstring of `IconConvInputs`.

### Final review (stage D)

The agents who wrote this section did not write the code. Prompts and answers: `reviewD*`, `reviewR*` in the log directory. The verdicts on
the final head and any remark in them cannot be in the commit they judge: they are quoted in the pull request and in `verdicts.txt`.

| round | commit | codex | GLM | outcome |
|---|---|---|---|---|
| D1, smooth form | fb11b878b9 | FIX: 3 BUG, 3 RISK, 1 NIT (job 11933274) | SHIP on the code of 5302444674: no BUG, 4 RISK, 4 NIT | below |
| D1, harness | 22181b7cd4 | FIX: 2 BUG, 2 RISK, 1 NIT, none of them a wrong banked number (job 11933392) | FIX on the code of b556ff8e7f: 1 BUG, 3 RISK, 5 NIT | below |
| D2 | c8b83d0ee8 | FIX: 2 BUG, 1 RISK, 1 NIT (job 11933804) | - (one answer per file, see D1) | below |
| D3 | 980e9f95d1 | FIX: 1 BUG (a statement on a derivative), 1 RISK, 1 NIT (job 11933932) | - (one answer per file, see D1) | below |
| D4 | b4089886c2 | FIX: 1 BUG (the same statement), 1 NIT, no finding on code or tests (job 11934163) | - (one answer per file, see D1) | below |
| D5 | 57265f31cf | FIX: 1 BUG (a statement on 7e-13 kg/kg of water), 1 RISK, 1 NIT; "no wrong banked number, unsupported refutation or new executable smoothing blocker" (job 11935145) | SHIP on the code of de531aa926, smooth form and harness: no BUG, no RISK, no NIT | below |
| D6 | f551c74914 | SHIP: no BUG, 1 RISK (fp32 rounding, covered by UNCOVERED), 2 NIT (job 11935762) | FIX on RULES.md (six of its parts; code, tests and harness unchanged since its SHIP): 1 BUG, 3 NIT | below |
| D7 | 6f26dcbba9 | SHIP: no BUG, 1 RISK (the fp32 rounding of D6), 1 NIT (rule S1) (job 11937169) | SHIP on the head: no BUG, no RISK, 1 NIT (no job cited for the last change of a test) | below |
| E, independent audit | 6f26dcbba9 | - | - | code, oracle, bank and tests passed; seven issues, all in records and claims, below |
| D8 | 63d2cc5363 | SHIP: no BUG, no RISK, 2 NIT (job 11938027) | FIX: no BUG, no RISK, 5 NIT; "issues 1-7 are settled" | below |
| D9 | c78e21b3ed | SHIP: no BUG, no RISK, 3 NIT (job 11938232) | - (its request was moved to the next commit before it was sent) | below |
| D10 | b6193e3bac | SHIP: no BUG, no RISK, 1 NIT (job 11938333) | - (moved once more, as above) | below |

Codex D1, smooth form, each checked first:

1. "Relative widths collapse at zero; the blanket C1 claim is false." True. Docstring and switch section now state it, a test pins the
   derivatives. For the two clips this stage first answered "behaviour of the shared helpers"; that was wrong: the microphysics ports have
   `icon_switches.clip_q` for exactly this case (derivative 1 of the argument where the band is empty). The clips now use it (vote U1), which
   gives codex's 0.5. The running maxima are recorded (vote U6).
2. "Smoothing can create water where ICON conserves it": reproduced, 2.494e-12 kg/kg in their example. Bounded, stated, tested
   (U2; the bound was widened to 3e-11 in round D5).
3. "The gate's slope overshoots": true and unavoidable for a one-sided form that meets ICON's value at the band edge. Stated with its size (U3).
4. "`rho` = 0 in an inactive cell poisons reverse gradients": refuted as a case. Air density is positive; ICON divides by it too.
   "fp32 loses a wind of 1e-24 m/s": ICON's single-precision square underflows alike. The fp32 test now also checks the gradients.
5. "Interior checks miss edge slopes; a dropped `SITES` entry goes unnoticed; the water check has no upper bound": adopted (band scan,
   count of 19 sites, upper bound).
6. "Repeated updates need not converge in floating point": the sentence on vote C8 now says "up to rounding".
7. Provenance in HANDOFF: rewritten at the end of the stage.

Codex D1, harness, each checked first:

1. "Band columns 27-29 and column 3 of `cldcov_band` are in more than one band; 30 and 31 in none": true, statements corrected here and in
   the two docstrings. The clip gradients now use columns 4 and 5, where only that clip is in its band. No fixture changed.
2. "The NaN prefill does not guard `ssolim`": true, stated in O6 with the evidence that covers it.
3. "The census merges u and v": adopted, 43 sites instead of 38. Every arm is taken by each component.
4. "Lightning flags summarised wrongly": corrected from `meta.json`.

Codex D2 (on c8b83d0ee8; it confirmed the five harness items, the unchanged kernel code and the logs), each checked first:

1. "The surplus bound is false below `zcldlim`, where ICON's own floor adds 4e-11": true of the wording, the bound is on what the smooth form adds.
   Corrected in the docstring and here; the test already compared with ICON's surplus.
2. "The scan of cldcov :554 crosses the limiter :553, not the tie of the MAX": true (limiter on only above 1.003 `zcldlim` in that column).
   The scan now lowers the available water of that cell to 0.98 `zcldlim`, so that only the MAX is crossed.
3. "A NaN slope would be dropped silently": true; the scan asserts finite values and slopes.
4. "4/3 holds at a fixed scale; use 16/27": stated.

Codex D3 (on 980e9f95d1; "all four previous findings are addressed", "both kernel changes are sound"):

1. "The derivative of `clip_q` is not the right derivative where 1 % of the condensate remains": true, the statement is qualified.
2. "The quoted 102 passes predate the new scan": the scan on that commit is job 11933930 (table above).
3. "HANDOFF names an old commit": rewritten.

Codex D4 (on b4089886c2; "I found no remaining scan or executable-kernel blocker", all 19 scans isolate their switch):

1. "`1 - deficit / condensate` ignores the smooth floor (0.900249 instead of 0.9 near `zcldlim`)": true, the formula is no longer stated.
2. "ICON's clip does not add water inside the positive band": true, the docstring now says where water is added (negative argument).

Codex D5 (on 57265f31cf), each checked first:

1. "The smooth vapour limiter with the clip of an absent phase creates 6.9e-13 kg/kg well below `zcldlim`": true. All statements on water are
   replaced by one bound for the sum of both effects, 3e-11 kg/kg above ICON's own surplus, tested on 400000 random cells.
2. "`icon_sso_tendency_limit` broadcasts a height array that is too short": true, it now raises `ValueError` (vote U7), with a test.
3. "Every row has the three tests" includes the exact temperature gate: corrected.

GLM D1, smooth form (it re-derived the slopes at both band edges, the factors 4/3 and 27/16, the bounds 0.3 % and 2.5e-11 kg/kg, and wfac's zero
slope at 256.15 K; "no false statement"):

1. "`limit = qv_tot < qv_new` is a hard test on traced state, harmless, not named in the docstring": named there now.
2. "`test_every_switch_has_a_recorded_gap` never runs the port": true and intended, its docstring says what it checks. "The gap test rewrites the
   golden table": refuted, it writes to a temporary directory (`conftest.py::_IconGaps`).
3. "T5 is 0.24 % above the analytic worst case; the 2.0e-4 site is close to 1e-4": no action, the threshold in use is 1e-6 (vote T4).
4. "The smooth gust is -0.0 for negative shear": true, equal in value. "`test_level_index_outside_the_column_is_clipped` compares index -1 with
   99": refuted, it compares -1 with 1 and 99 with 20.

GLM D1, harness ("the oracle itself is sound"):

1. BUG "columns 6-8 of `conv_post_band` are also in a band of the test T > ticeini": refuted. The port keeps that test exact (vote C3); the request
   had not said so. The docstring of the fixture says it now.
2. "The tracer order may differ in SBM runs": refuted as a risk for the numbers. The lines address the species by name (`iqv` ... `iqs`), the
   kernel takes one array per species (vote B12).
3. "conv, sso and cldcov are not anchored to an external bank, a swapped slot would be banked": the port computes every output from the banked
   inputs by name, without the wrapper, and agrees bitwise; the wrapper's argument order was checked by both reviewers.
4. "`ssolim` is one local array without a guard" (also codex): the driver now requires it to be in (0, 0.05] and non-decreasing downward.
5. "No check of the length of `vct_a`": added. "A NaN constant would be banked": the port compares all 14 bitwise.
6. "Columns 0-2 of `cldcov_band_eps` sit on the limiter's tie": refuted, vapour there is 1e-6 against a threshold of 1e-7.

GLM D5 (on the code, tests and harness of de531aa926; asked for its verdict on both parts): "no refutation fails"; the bound of 3e-11 kg/kg re-derived
(2.81e-11); both new driver checks right; nothing to change.

Round D6. GLM read six parts of this file: "the edge of the band is 1.005 / 0.995" was meant as a quotient (1.01005) and reads as two edges: reworded. Its
NITs (two gaps without the name of the output, the count of 19 entries for 15 rows, a sentence on full coverage under UNCOVERED) are corrected.
Codex: the comment "NumPy would broadcast" did not fit the array of that test: the test now uses the array of its round 5 example, which NumPy
broadcasts silently.

Round D7, open remarks and how each was settled in stage R:

1. Codex RISK "separate rounding of redistributed vapour and ice can exceed the water bound by one ULP in fp32": true, and larger than one ULP of
   the bound: 1.54e-9 kg/kg in the worst of 400000 random cells with realistic vapour, in ICON's hard form as well (job 11937699). The bound is now stated for fp64 only, in the
   docstring, here and under UNCOVERED (vote W12). No change of code.
2. Codex NIT "differences of finite numbers never return -0.0 is false in general": true, the reason in rule S1 is replaced by one per site.
3. GLM NIT "no job is cited on 6f26dcbba9 for the two-line test change": job 11937166 ran the test file on that commit, `102 passed`.

Independent audit (stage E) of 6f26dcbba9, jobs 11937388 to 11937391, 11937435, 11937537 to 11937539, 11937623. It built the oracle again, reran tests, comparison
and rule checks and broke the port at six sites (each caught). Its issues and what stage R did:

1. "Bitwise is claimed without its condition; with `XLA_FLAGS` unset it is 146 of 173": true. Section "What "bitwise" means here", the module
   docstring, the routine table and the pull request now name the condition and the measured round-off.
2. "Test settings are neither voted nor listed; the water bound was raised from 2.5e-11 to 3e-11 without a vote": true. Votes W1 to W9, W13, W14; all settings confirmed.
3. "Codex was never asked U7": true. Asked as W11: A.
4. "The pull request gives 0.25 % for the diagnosed vapour, the table 0.8 %, and hides 1.36 and 2.05 for liquid and ice": true. The switch table, the
   docstring and the pull request now carry these numbers of `presence_width`.
5. "The red tests are out of date and one name is wrong": true. Corrected under HANDOFF.
6. "Round D7 and its remarks are not recorded": they are now, above.
7. "`qv_tot < qv_new` is a hard comparison at the default without a vote": true. Vote W10; it has its own row in the switch table.

Round D8 (on the corrections after the audit; both reviewers checked the numbers against the logs), every remark is true and is corrected here:

1. Codex and GLM: "value jump 0" in the row of W10 holds for the condensates; the vapour differs by 2e-19 kg/kg, the step of the input. Stated.
2. Codex: "up to 0.97 of its cover" confuses the gap, normalised with the fixture's largest cover (0.995), with the fraction a cell keeps: just below 1e-8 kg/kg a cell
   keeps nearly its whole cover. Reworded in the routine table, the docstring and the switch table.
3. GLM: 1.5442e-9 kg/kg must not be rounded down in "up to". Now given as what it is, the largest value of a sample (see D10).
4. GLM: two reasons in rule S1 were not exact (:556 outside ICON's IF, the sign of the first term at :680): replaced.
5. GLM: the entry counts of job 11937538 add up to 145 of 172: the constants are the missing item, named now.

Round D9, codex (on c78e21b3ed), three NITs on the draft of the pull request, all true: 14 of the 39 calls belong to the non-orographic drag (now said in the docstring,
here and in the pull request); "up to 0.97" is 0.974 and the ice gap 2.05 (pull request, routine table); "keeps cloud water + ice" is a statement on the
re-partition, the SBM branch hands both to vapour as ICON does (docstring and pull request now say that the smoothing does not change the sum).

Round D10, codex (on b6193e3bac): the fp32 number is the maximum of a sample and not a bound, with a counterexample of 1.86e-9 kg/kg: true, reworded in the docstring, here and in
the pull request.

Found by stage D itself: the recorded gap of `MIN(1, convfac)` is 2.8e-3 of the snow rate (`conv_post_synth`), not 2.5e-3. The surplus of
`cldcov_synth` caused by ICON's floor is 2.8e-10 kg/kg (column 3); the 9.1e-10 seen there belong to a column with negative total water. The first
form of the band scan had two holes, found with its mutants (job 11933929: one of three missed) and by printing its numbers per site (job
11933989): a kink exactly on a grid point is halved by AD's mean slope at a tie, so the grid now avoids round numbers; and the scans of the two
clips also crossed the removal of thin cloud, so they now read total water, which the removal does not change.

## OPEN FOR COORDINATOR

1. Constant-pressure against constant-volume heating. ICON's interface returns `ddt_temp_pconv` multiplied by
   `cpd/cvd` (conv :664) and the re-partition latent heat with `alf/cvd` (:686), because its dynamical core
   integrates at constant volume. The repo's ICON convection seam keeps constant-pressure tendencies
   (`_icon_faithful.py:9-10`). The kernel gives ICON's values; `icon_conv_temperature_tendency` is a separate function, so a
   lane can leave the factor out, but the latent heat of the re-partition would then need `alf/cpd`. A wiring question.
2. The SBM branch (`inwp_gscp == 8`, conv :721-757) is converted with the rest (a static branch of ten lines). The repo
   has no ICON SBM microphysics that would consume it.
3. Closed 2026-12-24 after both merges (vote B6): `nwp_con_gust` (mo_util_phys.f90:140) had a copy here, `icon_nwp_con_gust`. It is removed;
   `icon_conv_gust` calls `icon_nwp_util_phys.nwp_con_gust` (same formula, scale and width) with this config's `positive_part_rel_width`.
   One difference: at zero wind on both levels `clip_q` returns the argument itself; value and derivative are 0 there in both, because the derivative of the wind speed is 0.
4. The SSO port's record D7 (`icon_sso.py:71-72`, `sso_cosmo/port/RULES.md:104, :118`: "interface x0.125 +
   ssolim not ported") is to point at `icon_sso_interface_post`. That edits an existing file's docstring: not done here.
5. gw :219-231 (total precipitation rate, latitude) is not ported (vote Q3, codex dissenting): it only feeds a
   branch of `gwdrag_wms` the repo does not have.
6. The SSO cap profile needs the nominal half-level heights `vct_a`. No ICON production table is in the repo;
   the kernel takes the heights as an input, the fixtures use the SSO oracle's own grids.
7. Finding, existing code, nothing changed here: `nwp_cldcov` :273 feeds the Koehler scheme `foealfcu(T)`, a
   quadratic ramp between 235.16 K and 273.16 K (ICON `rtt` = 273.16, mo_cuparameters.f90:956, :1552-1558). The
   repo's lane seam `icon_cloud_cover.koe_liquid_fraction` ramps between `T_freeze - 38` = 235.15 K and
   273.15 K. I found no measurement of that 0.01 K shift against ICON (the numbers in `icon_cloud_cover.py`
   :740-742 compare the smooth and the hard form of the repo's own function; codex round 5).
8. The review of the stage A harness did not converge in its six rounds; it was repeated in full in stage D (section "Final review").

## HANDOFF

Stages A to E and R (corrections after the audit) are done except the merge. Branch `feat/icon2-nwp_slowphys_interface_postproc`, pushed; pull request to `main`, not merged
(the coordinator merges). Trees: edit `/burg-archive/glab/users/pg2328/_icon2_nwp_slowphys_interface_postproc_edit`, job
`/burg-archive/glab/users/pg2328/_icon2_nwp_slowphys_interface_postproc_job`. Log directory:
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_slowphys_interface_postproc/` (`voteA`-`voteE`, `reviewA*`, `reviewB*`,
`voteR*`, `reviewD*`, `reviewR*`, `auditE*`, `verdicts.txt`, `run_compare.sh`, `run_gaps.sh`, `probe_R1.py`, `mutants_smooth.py`, `mutants_D2.py` to `mutants_D6.py`, `probe_grad.py`, `probe_scan.py`, `mk_glm.py`).

What exists:

- Kernel `packages/atmosphere/legoesm/atmosphere/physics/icon_slowphys_interface.py`: `icon_conv_interface_inputs`,
  `icon_conv_interface_post` (and its pieces), `icon_sso_tendency_limit`, `icon_sso_interface_post`, `icon_cldcov_sanity_check`,
  `icon_cldcov_interface_post`, `IconSlowphysConfig`, `ICON_SLOWPHYS_HARD_LIMIT`. Nothing calls it.
- Pre-existing files changed on this branch: `packages/ml/legoesm/training/param_collector.py`, one line (module registered
  after `icon_turb_utilities`). Everything else is new.
- Oracle bank of 39 calls; `port/compare_port.py` (hard form and mutants), `port/smooth_gaps.py` (gap table);
  `tests/atmosphere/test_icon_slowphys_interface_oracle.py`, `tests/atmosphere/icon_slowphys_interface_smooth_gaps.json`;
  `docs/icon_port/schemes/nwp_slowphys_interface_postproc.json` (4 routines ported, 1 not applicable).

Proof. The last commit that changes the kernel or the harness is de531aa926. After it only this file changed and, in round D6, one test (the short
height array).

- job 11935305 on de531aa926: `RESULT hard port: 173/173 items bitwise`, seven one-site mutants exit 4, `102 passed` (the scheme's test file);
- job 11935304 on de531aa926: the oracle rebuilt, 404/404 items bitwise against the bank, 43 census sites, coverage total 0;
- job 11935306 on de531aa926, the ten rule-check files of brief section 4: `1 failed, 15524 passed, 4 skipped`; the failure is
  `tests/test_no_formula_reimpl.py::test_no_canonical_formula_reimpl[exner_potential_temperature]`;
- job 11932762 on 57f714b66b, ten more repository-wide scans: `4 failed, 674 passed, 1 skipped` (three in
  `tests/unit/test_param_collector.py`, one in `tests/unit/test_installed_package_imports.py`); none names this scheme;
- job 11932861 on 82d235ac1b, a commit of `main` newer than this branch's base 5aee8e3658: the same five tests fail there;
- stage R on 63d2cc5363 (the text after the audit): job 11938023 `RESULT hard port: 173/173 items bitwise`, seven mutants exit 4, `102 passed`; job 11938022 oracle 404/404;
  job 11938024 with XLA's default flags 146/173 and the round-off of the table above; job 11938025 rule checks `1 failed, 15524 passed, 4 skipped`; job 11938026 `4 failed,
  48 passed`, the failures being those named here;
- on c78e21b3ed jobs 11938225 (oracle), 11938226 (tests), 11938227 (default flags), 11938228 (rule checks) and 11938229 gave the same numbers;
- job 11937623 on the newer `origin/main` fce314a316: `2 failed, 88 passed`. The three failures of `test_param_collector.py` come from the branch's old base
  (seven modules of other schemes were not registered; #3052 repaired it) and are green on that main. Still red on it: `test_no_canonical_formula_reimpl[exner_potential_temperature]` and
  `test_installed_package_imports.py::test_no_new_tests_imports_in_production[scripts]`.

Stage R changed no operation of the kernel, no test setting, no fixture and no gap, only text: the docstrings of the module and of its test file, one contract
string, one comment, the routine table and this file. The runs on the final head are listed in `verdicts.txt` and in the pull request. Not run: the full test suite.

Next: a second independent audit or the merge, by the coordinator. To refresh the gap table after a change of a smooth form:
`run_gaps.sh` in a job, copy the JSON next to the test, state the reason.

Open votes: none (78 decisions, Q1 to W14, each with three votes, U7 and W11 being one; tables above). UNASKED: none. Set by rule, not by vote: the gap table's 1e-6 relative and
1e-12 absolute (CLAUDE.md RULE 5) and the requirement of exact equality wherever a test has no tolerance. OPEN FOR COORDINATOR: the eight items above.
