# ICON NWP physics utilities (mo_util_phys.f90) - ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_util_phys`. Source: ICON release-2026.10-public, commit 7de853356c,
`src/atm_phy_nwp/mo_util_phys.f90` (944 lines, 12 routines): 10 m gust formulas, humidity helpers,
the convective tracer-tendency update with clipping (`tracer_add_phytend`), and the inversion-height
index. This file is the record of the port. **Stage A (this stage) built the compiled oracle and
banked its fixtures; no JAX code exists yet.** Standalone kernels only: nothing is wired into a
model, and ICON's water clip must not replace or be inserted into any host fixer (coordinator note).

## Oracle

ICON's own Fortran, compiled with gfortran 10.2.0 `-O0 -ffp-contract=off` as ICON builds it (no real
promotion), driven from numpy through ctypes.

| piece | what | how |
|---|---|---|
| `mo_util_phys.f90` | all 12 routines | compiled WHOLE from the pinned tree, sha256 checked (`extract.py`) |
| mo_kind, mo_granules_kind, mo_granules_phys, mo_physical_constants, mo_lookup_tables_constants, mo_impl_constants(_grf), mo_thdyn_functions, mo_nwp_tuning_config | kinds, constants, `sat_pres_water/ice`, the three gust tuning variables | real ICON files, compiled whole |
| fortran-support `mo_iconlib_kind.F90`, libiconmath `mo_math_constants.f90` | `pi` for `set_qnc/qnr` | real files of the externals at ICON's gitlinks (f15d8eb5, a66ba16b), no cmake (W10) |
| `set_qnc`, `set_qni`, `set_qnr`, `set_qns` | callees of `tracer_add_phytend` (mo_2mom_mcrph_util.f90:2202-2258) | copied byte for byte into a generated module of the same name; file and span sha256 in `banked/extract_manifest.txt` (V3) |
| `stubs.f90` | framework modules (types `t_patch`, `t_nh_prog/diag/metrics`, `t_nwp_phy_diag/tend`, run/physics/ART config variables, `get_indices_c`, `finish`, `assign_if_present`, `get_mean_crystal_mass`, `apply_ls_forc_nudge_qv`) | storage and loop bounds only, no arithmetic (V1, V2, V4, V5) |
| `oracle_wrapper.f90` | BIND(C) entries | copies arguments into that storage, sets configuration, calls; no arithmetic |
| `fixtures.py`, `run_oracle.py` | inputs; runner, comparisons, coverage and MAX/MIN listings | numpy + ctypes only |
| `scripts/cluster/icon_physics/build_run_nwp_util_phys_oracle.sbatch` | the job | builds `oracle`, `r8` (`-fdefault-real-8`), `cov` (`--coverage`) |

Preprocessor state: `__NO_ICON_LES__`, `_OPENACC` and `__LOOP_EXCHANGE` undefined (W11). The first
matches ICON's default configure (LES enabled, configure:3302-3308); the last only swaps the loop
ORDER of the two rel-hum field routines; none changes a computed value.

Start-up state the oracle must set (found by the first job, 11922650: relative humidity came out
Inf at 4083 of 4096 points): ICON's saturation-pressure coefficients are module VARIABLES of
`mo_granules_phys` (:43-54), zero until `init_satpres_coeffs(itype_satpres_coeffs)` runs
(mo_atmo_nonhydrostatic.f90:331). The wrapper makes that call (`oracle_init_satpres`); the humidity
fixtures are banked for both coefficient sets (1 = DWD, namelist default; 2 = IFS) (X1).

## Scope: the 12 routines (votes V8.1-V8.5; `docs/icon_port/schemes/nwp_util_phys.json`)

| line | routine | decision |
|---|---|---|
| 71 | `nwp_dyn_gust` | port |
| 116 | `calc_ustar` | port |
| 140 | `nwp_con_gust` | port |
| 166 | `virtual_temp` | not ported - replaced by repo `legoesm.thermo.density_temperature`; the difference is to be measured on `banked/virtual_temp.npz` (see OPEN 5) |
| 263 | `swdir_s` | port |
| 280 | `rel_hum` | port (percent, Exner input, ICON Tetens curve; neither inputs nor curve are those of `thermo.relative_humidity`) |
| 310 | `rel_hum_ifs` (PRIVATE) | port, with the optional `MIN(100, rh)` clip of its field routine as an argument |
| 346 | `compute_field_rel_hum_wmo` | not applicable - block and level loop over the elemental `rel_hum` |
| 425 | `compute_field_rel_hum_ifs` | not applicable - block and level loop over `rel_hum_ifs` (its clip moves into the kernel) |
| 517 | `vap_pres` | not ported - replaced by repo `legoesm.thermo.vapor_pressure_from_specific_humidity`; difference to be measured on `banked/humidity.npz` (see OPEN 5) |
| 546 | `tracer_add_phytend` | port as a standalone kernel |
| 848 | `inversion_height_index` | port |

No routine of this file is surface-model code (user decision 2026-12-23: atmosphere only); the
corrected convective rain and snow rates are plain outputs of the kernel.
Callees outside the file: `set_qnc/qni/qnr/qns` are already ported in the repo
(`_icon_2mom.py`, routines.csv:215-218) and `get_mean_crystal_mass` returns `zxiconv`, which the
repo computes in `icon_graupel.py:469`; the port takes it as an argument (V4).
`apply_ls_forc_nudge_qv` (src/atm_phy_les/mo_ls_forcing.f90:1373) is NOT part of this scheme (OPEN 1).

## Rules found so far (stage A: from reading the source and from the oracle; emissions are for stage B)

The NWP graupel table (`../graupel_1mom/port/RULES.md`) and the AES TMX rules T1, T2, T4
(`../aes_tmx/RULES.md`) apply. New for this file:

| id | Fortran pattern | guard | JAX emission (to implement) |
|---|---|---|---|
| U1 | `REAL :: lapse_lim`; `lapse_lim = grav/cpd*2._wp`; `dthetadz > lapse_lim` (:873, :881, :920) | default REAL = single precision in ICON's build | the threshold is `float(np.float32(2 g/cpd))` = 0.019522715359926224, NOT the double 0.01952271460423634; evidence: `inversion_f32edge` (4 columns between the two values) gives `k_inversion` 30,30,30,30 in the oracle and 27,25,21,16 in the `-fdefault-real-8` build (every job since 11922670) |
| U2 | `set_qni = qi / 1e-10` (mo_2mom_mcrph_util.f90:2221) | default-REAL literal | already in the repo as `_icon_2mom._QNI_DIV` (float32 value); evidence: `set_qn.npz out_qni` differs in the r8 build at 4094 of 4096 points |
| U3 | `sat_pres_water/ice` read `c1es, c3les, c3ies, c4les, c4ies` | module variables set by `init_satpres_coeffs(itype)` | coefficient set is a config input (`itype_satpres`, as in the repo's ICON microphysics configs); public helper `icon_switches.tetens_vapor_pressure(exp, c1es, c3, c4, tmelt, t)` |
| U4 | `IF (temp > t3) ... ELSE IF (temp < (t3-23._wp)) ... ELSE` blend with `t_i = 250.16_wp` (:319-333) | `t3-23._wp` = 250.16000000000003, one ulp above the PARAMETER `t_i` = 250.16 | branch limit is the computed `t3 - 23`, the blend uses `t_i`; fixture rows at both values and their neighbours (`humidity.npz`, columns 0-3, levels 31-42); NEITHER strict comparison is observable: at `temp == t3-23` the blend weight is ~1e-30 and the result equals the ice branch bit for bit; at `temp == t3` the weight is exactly 1 and `e_ice + (e_water - e_ice)` returns the water value bit for bit (the subtraction is exact; measured: `rh_ifs == rh_wmo` at all 4 points with T = t3, job 11922849) |
| U5 | `MAX(a,b)`, `MIN(a,b)` on reals: 20 sites (11 `tracer_add_phytend`, 6 `nwp_dyn_gust`, 1 each `calc_ustar`, `nwp_con_gust`, `compute_field_rel_hum_ifs`) | gfortran 10.2 -O0, one `maxsd`/`minsd` per site, operand order chosen per site (aes_tmx T2) | `icon_switches.fmax_gf10/fmin_gf10(p, q)` with `p` read per site from `banked/minmax_sites.txt` (objdump of the oracle object); where an input can show the order: `tracer_add_phytend` (column group 6 gives `rho*q + dt*tend` = -0.0, and the rain/snow rates are 0.0 and -0.0). In the gust formulas the -0.0 rows do NOT show it: the winds are squared, so every MAX/MIN operand there is +0.0 or positive (codex, round 6); the order at those six sites, at `calc_ustar` and `nwp_con_gust` has to come from the disassembly alone |
| U6 | `pres = p0ref * EXP((cpd/rd)*LOG(p_ex))` | `cpd/rd` folded by the compiler | glibc `exp`/`log` hooks; fold `cpd/rd` in Python as one IEEE division |
| U7 | `u**2`, `((temp - t_i)/(t3 - t_i))**2` | integer exponent 2 | `x*x` (gfortran expands; RULE 6 trap) |
| U8 | `zrhox_clip(jc,jk) = zrhox_clip + MIN(0, zrhox(jc,jk,jt))` over `jt = 1..5`; `zwtr_clip_rate(jc)` summed over `jk = kstart_moist..kend` | sequential sums, fixed order (qv, qc, qi, qr, qs; top to bottom) | ordered Python loop over the five tracers / levels (aes_tmx T4), never `jnp.sum` |
| U9 | `z_qsum` of `virtual_temp`: starts at 0, adds qc, qr, qi, qs, qg, qh in THAT order (:195-218, :233-241) | only the arguments present | if the repo helper replaces it, the caller forms `q_cond` in this order |
| U10 | loops run `jc = i_startidx..i_endidx`, `jk = kstart_moist..kend`; ART tracers from `jk = 1` (:741) | elements outside are not written | kernel returns its input there; fixtures pre-fill pure outputs with sentinels (-999.0, -777) and give INOUT fields distinct incoming values. Elements of INTENT(OUT) dummies that Fortran leaves undefined (`temp_v` rows above `npromz_c` in the last block, `k_inversion`/`k_ent_zone` outside the column range) must be MASKED in the port comparison (codex, W8) |
| U11 | tracer indices `iqv..iqs = 1..5`, `iq_start = MAX(1, MAXVAL(conv_list)+1) .. iqm_max`, `iqni .. ininact`, `iqbin(1..132)` | 1-based, layout set by `init_tracer_settings` (mo_advection_utils.f90:362-528) | 0-based slices built from the fixture's `set_*` indices (stored 1-based) |
| U12 | `inversion_height_index`: bottom-up search with carried state (`dthetadz(1:3)`, `lfound_inversion`, `lbelow_zmax`), outputs are level indices | level `jkbot` is never used in a gradient; `MAX(MIN(jk+1,jkbot),1)` never binds with `jkbot = nlev` | `lax.scan` from `jk = jkbot-3` down to `jktop+1`; outputs 1-based ICON level indices in the fixtures (rebasing is a stage-B vote) |
| U13 | `IF ( idx > 0 .AND. idx /= iqv ... ) CALL finish(...)` (:674-675) and the false branch of the last `ELSEIF ( idx == iqs )` (:709) | `conv_list` only ever holds iqv, iqc, iqi, iqr, iqs | dead code, not emitted |
| O1 | routines in a module with unbuildable deps (`mo_2mom_mcrph_util`: mo_mpi, netcdf) | verbatim span, sha256 checked | `extract.py` |
| O2 | framework types and config modules | no arithmetic | `stubs.f90` |
| O3 | whole-file compile of the scheme file | file sha256 pinned | `extract.py` checks, the sbatch compiles the tree file |

Not rules yet, only leads for stage B: `swdir_s` divides by `1 - albedo` (no guard in ICON; fixtures
stop one ulp below 1); `nwp_dyn_gust` uses `MERGE(fr_oce, 0, itune_gust_diag >= 3)` and a
`SELECT CASE` on a static integer (state-independent: port exactly); `MERGE(MIN(100, rh), rh, lclip)`
on a static logical.

## RULE 5 switches to smooth in stage C (identified, not implemented)

Branches on traced model state: `MAX(0, .)`/`MIN(., .)` of the gust formulas (uadd_sso, offset for
itune 2, gust_nonlin, mtn_lim, tcm floor, convective shear); the three temperature branches of
`rel_hum_ifs` and its optional clip; every `MAX(0, .)`/`MIN(0, .)` of `tracer_add_phytend`
(clip, borrow from vapour, rain, snow; ART; extra mass / number / bin clipping) and the `>= 1e-20`
steps inside `set_qnr/set_qns` (repo port). Smoothing the clip breaks the exact water bookkeeping
of the routine (clipped mass moves to vapour, then rain, then snow): that gap has to be recorded
per case. `inversion_height_index` returns integer indices chosen by comparisons on traced state
(OPEN 3).

## Fixture design (votes V10, W1-W14, X1-X3)

Synthetic, seeded (numpy `default_rng`), no NaN or Inf anywhere (ICON defines no NaN handling
here; the job refuses to write a file with a non-finite output). Keys: `in_*` inputs, `set_*`
settings, `out_*` oracle outputs. Level index 0 = ICON `jk = 1` (model top); all indices stored in
a fixture are ICON's 1-based values. 28 files, 4,522,635 bytes; with the four text files
`banked/` is 4,539,085 bytes (job 11922867).

| file | routine(s) | content |
|---|---|---|
| `gusts.npz` | `nwp_dyn_gust`, `calc_ustar` | 4096 points (winds to 40 m/s, half of them light; tcm 0-0.02 straddling the 5e-4 floor; fr_oce 0, 1 and fractions; mtnmask 0-1) with 39 special rows: zeros and -0.0, ff10m exactly on the offsets 6/10/12/16 and offset+10, uadd_sso = 0 two ways / negative / exactly 6, tcm at 0 and one ulp around 5e-4, base_gust exactly at lim, 1.5 lim, 2 lim (ustar = 0), axis-aligned winds. 11 outputs: itune_gust_diag 1-4 x tune_gustsso_lim 100 and 20 (factor 8, the namelist default), itune 0 and 5 (no range check in ICON; W1), and factor 7.25 (W2) |
| `con_gust.npz` | `nwp_con_gust` | 4096 points, 10 special rows (zeros, equal speeds, both signs of the shear) |
| `humidity.npz` | `rel_hum`, `rel_hum_ifs`, both field routines, `vap_pres` | one (64, 64) block = 4096 points (T 180-320 K with a band in the mixed-phase interval, qv 1e-7-0.03, Exner 0.3-1.02); threshold temperatures in columns 0-3 (U4); for each coefficient set 1 and 2: elemental `rel_hum`, wmo field, ifs field with `opt_lclip` absent / false / true, and a sub-range case (levels 3-10, columns 3-59) for both field routines |
| `swdir.npz` | `swdir_s` | 4096 points, albedo 0-0.95 plus 0, 0.999999 and 1-2^-53, signed-zero fluxes |
| `virtual_temp.npz` | `virtual_temp` | (16, 20, 2 blocks), last block filled to `npromz_c` = 13; the five argument sets of ICON's callers (mo_initicon.f90:1091-1131); `set_written` marks the elements ICON defines |
| `set_qn.npz` | the four callees | 4096 arguments: 1e-30-1e-2 of both signs, +-0, exactly 1e-20 and its two neighbours (W6) |
| `phytend_<case>.npz` (18) | `tracer_add_phytend` | 32 columns (SBM: 8) x 20 levels, pdtime 600 s (one case 1 s), dt_loc = pdtime/4, `lcalc_acc_avg` on except in one case. The cases carry 0, 1 or 2 extra tracers after the last moisture / number tracer (ICON allows TKE, CO2, ... there), 10 % of their values negative, which must come back untouched. Cases: `gscp1`, `gscp1_detrain`; `gscp2_kstart5_noacc` (`kstart_moist` 5, accumulation off); `gscp2_detrain`; `gscp2_twomom_layout_detrain_partial` (`inwp_gscp` 2 on the gscp 4 index layout, as in a nested run: the mass clip must reach hail, the numbers must not be clipped; columns 3..28); `gscp3` (2 extra tracers, zxiconv = 130*(1e-4)^3); `gscp3_twomom_layout_detrain_zxiconv2_kstart5_partial` (`inwp_gscp` 3 on the gscp 4 index layout (ICON takes the layout of the highest scheme of all domains, mo_advection_utils.f90:384); twice the zxiconv, W5; columns 1..27); two-moment: `twomom` (gscp 4, no extra tracer: the array ends at `ininact`), `twomom_detrain_dt1` (pdtime 1 with the exact 1e-20 arguments of `set_qnr/qns`), `twomom_lwf_detrain_kstart5` (gscp 7 and its layout, W14; 2 extra), `twomom_gscp4_lwf_layout_detrain_partial` (gscp 4 on the gscp 7 layout); SBM (gscp 8, 132 bins, W3): `sbm_detrain_kstart5_partial` (`l2moment` false, convection and detrainment on, columns 2..6 of 8) and `sbm_l2moment_noconv` (convection off); convection off: `noconv_gscp3_kstart5_partial` (columns 1..27), `noconv_twomom_detrain_art` (`ldetrain_conv_prec` on, which must not matter; ART on, which must still run); ART: `art1_kstart5_partial` (both switches, 1 of the 2 stored tracers, `kstart_moist` 5, columns 3..28), `art_noconvtr` (`lart` without `lart_conv`), `art_lartoff` (`lart_conv` without `lart`). Columns come in 8 groups: nothing to clip / hydrometeors over-consumed and vapour absorbs it / vapour itself negative with rain large / rain exhausted, snow reduced / both exhausted / exact cancellation `rho*q + dt*tend == 0` / signed zeros / everything over-consumed with some negative vapour coming in. Tiny negative "transport noise" in every tracer but qv (in qv too in the three cases without convection), clearly negative numbers, non-zero initial accumulators, `prec_con` not equal to rain + snow on input, distinct incoming values of the two corrected rates (they are INOUT); `ddqz_z_full` varies with level and column; the convective tendencies (all five slots, qv..qs) are non-zero in every case |
| `inversion.npz` | `inversion_height_index` | 64 columns, 30 levels to 20 km, 8 engineered types (none; one sharp layer; strong only below 100 m; strong only above 3000 m; two inversions; sub-threshold layer pushed over by cloud water; 3-layer zone; noisy), full and partial (3..59) column range |
| `inversion_shallow.npz` | same | grid top 2500 m so the search reaches `jktop`; `jktop` 1 and 4 |
| `inversion_exact.npz` | same | 17 columns with exact arithmetic (Exner 1, qc 0, levels at exactly 100 m and 3000 m above the base, 128 m spacing, dyadic temperature steps): `z(jk+1) == 100 + zsurf` and +-1 m, plateau ties and 2^-30 K asymmetries, `z(jk) == 3000 + zsurf` and +-1 m, the two controls just outside the float32/float64 gap, none / one / two inversions, strong layers the search never tests, and a first candidate that fails only because the layer below it (the initial `dthetadz(1)`) is stronger |
| `inversion_f32edge.npz` | same | 5 columns whose only strong gradient lies in (double, float32] of 2g/cpd (U1): four at the midpoint, one exactly ON the float32 value, where the strict `>` decides |

Layouts not banked: gscp 5 and 6 (same code lines, other index values).
The `sbm_l2moment_noconv` case is an explicit fixture setting, not an ICON production state: ICON leaves
`l2moment` unset for gscp 8 (mo_atm_phy_nwp_config.f90:361-373; static storage, so .FALSE. in a
gfortran build).

Gates inside the oracle job that judge the fixtures and the harness, not ICON (X2; they are
`gate()` calls that `python -O` cannot switch off): the 17 exact columns give the `k_inversion`
they were built for (0,28,0,0,26,27,6,0,6,27,0,0,21,21,0,0,0 with 0 = none); every
`tracer_add_phytend` case with convection has its column groups in the intended branch of the
rain/snow correction (8 untouched, 4 rain reduced, 4 rain gone and snow reduced, 4 both gone of
32 columns, the other 12 being the zero / cancellation / over-consumption groups; 6/4/4/4 on the
partial range 3..28 and 8/4/4/4 on 1..27; 1/1/1/1 in the 8-column SBM case on 2..6), with no
empty group; nothing is
written outside the column range or above `kstart_moist` (tracers, accumulators, ART tracers,
corrected rates: all keep their incoming bytes); number tracers are clipped only with
`l2moment` or `inwp_gscp` 3; the extra tracers come back bit for bit; the ART loop changes level 1 and the
bottom level of each of its `nconv_tracer` tracers, no tracer after them, and runs only with
`lart` and `lart_conv`; the accumulators move with `lcalc_acc_avg` and stay
without; without convection the mass tracers are only clipped, whatever `ldetrain_conv_prec` says; elemental `rel_hum` equals the wmo
field routine bitwise; absent `opt_lclip` equals `.FALSE.` bitwise; the clipped field is 100
exactly where the unclipped one exceeds 100 and untouched elsewhere; sub-ranges write exactly
their levels and columns; `virtual_temp` with qv = 0 and no condensate returns temp bitwise;
above t3 `rel_hum_ifs` equals `rel_hum` at every point and below t3-23 it differs at every point
with vapour; without convection negative vapour goes in and none comes out (the last clip starts
at qv); itune 0 equals itune 1 and itune 5 does not; the factor-7.25 and coefficient-set-2 outputs differ
from their defaults; setting qc to zero changes `k_inversion` (8 of 64 columns); `jktop` 1 and 4
differ (25 of 64 columns in `k_ent_zone`).

## Evidence (job 11922867, commit d060e2cd47, node g064, log `icon_port_jobs/scope2/nwp_util_phys/oracle_11922867.log`)

- Fixtures written: `RESULT fixtures 28 files written to .../out/11922867/fix_oracle, 4522635 bytes in total`.
- Promotion control: `RESULT compare-r8 BITWISE on every array of 28 files except the 7 expected
  default-REAL differences, all present and nowhere else`. The 7 are exactly the two default-REAL
  sites U1 and U2, and the gate PREDICTS both builds there, byte for byte (each site is one IEEE
  operation): `set_qn/out_qni` is the argument divided by float32(1e-10) unpromoted and by the
  double 1e-10 promoted (4094 of 4096 differ: every non-zero argument); the `iqni` slice of
  `out_tracer` in the four cases with `l2moment` and convection is
  `MAX(0, qni + pdtime*tend_qi/literal/rho)` with the respective literal wherever the ice tendency
  is not zero inside the written region (`twomom` 247 of 640 elements differ,
  `twomom_detrain_dt1` 255, `twomom_lwf_detrain_kstart5` 209,
  `twomom_gscp4_lwf_layout_detrain_partial` 205); `inversion_f32edge` gives `k_inversion`
  30,30,30,30,30 (none) and `k_ent_zone` 5,5,6,5,5 (last level above 3000 m) unpromoted and
  27,25,21,16,27 (the level below the strong layer) in both outputs promoted. Every other tracer
  slice and every other array is bitwise. **The promoted build cannot be bitwise at these two
  sites; the port has to match the unpromoted (ICON) build.**
- Coverage build equals the oracle: `RESULT compare BITWISE on every array of 28 files`.
- The gates can fail: `RESULT selftest 10 planted failures rejected, clean pairs accepted` (plain
  comparison: one bit flipped in `gusts/out_ustar`, a missing file; r8 comparison: the same two,
  listed arrays made identical, a wrong promoted `k_inversion`, a wrong promoted `k_ent_zone`,
  wrong promoted `qni` values of `set_qn`, a `qni` change where the ice tendency is zero, all but
  one promoted `qni` element put back to the unpromoted value).
- Libraries: `lib_oracle 6dfb3cea...c08603` (the same bytes in every job from 11922666 on: the
  build is reproducible), `lib_r8 48dddefc...8157a` (differs, as it must); glibc 2.28, Xeon Gold
  6226R (`banked/manifest.txt`, with a content sha256 per fixture file).
- Banked files reproduced on the commit that contains them: see HANDOFF.

## UNCOVERED (gcov -b of the coverage build, `banked/coverage.txt`)

`RESULT coverage mo_util_phys.f90.gcov: 2 lines never executed, 10 executed lines with a never-taken branch`;
`RESULT coverage mo_2mom_mcrph_util.f90.gcov: 0 lines never executed, 0 ...`.

| where | what | why |
|---|---|---|
| :675 (line), :674 (branch) | `CALL finish("Not valid update from convective parameterization for two-moment scheme")` | dead code: `conv_list` holds only iqv, iqc, iqi, iqr, iqs (U13) |
| :709 (branch) | false outcome of the last `ELSEIF ( idx == iqs )` | dead for the same reason |
| :831 (line: the call statement :819-831), :818 (branch) | `CALL apply_ls_forc_nudge_qv(...)` under `IF (is_ls_forcing)` | single-column large-scale forcing and nudging, default off, routine in another file: NOT COVERED and not in scope (OPEN 1) |
| :166, :346, :425, :848, :849 (branches on the SUBROUTINE lines), :373, :463 (`elev = UBOUND(out_var,2)`) | compiler-generated checks on assumed-shape descriptors and automatic-array extents (stride 0, negative extent) | no source-level branch; cannot be reached with valid arrays |

Not exercised although not visible to gcov: more than one block in `tracer_add_phytend`,
`inversion_height_index` and the two field routines (their block loop is framework; the stub
`get_indices_c` returns one stored range for every block); `jkbot < nlev` in
`inversion_height_index` (both ICON callers pass `nlev`), so the clamps `MAX(MIN(jk+1,jkbot),1)`
never bind; tracer layouts of gscp 5 and 6; `inwp_convection` values other than 0 and 1 (the routine only
tests `== 0`; mo_nwp_phy_nml.f90 documents no other value); `opt_rlstart`/`opt_rlend` of the field routines
(refinement-control bounds, framework); albedo exactly 1 in `swdir_s` (division by zero in ICON);
any NaN or Inf input.

## Votes (author Claude / GLM / codex; majority wins)

Prompts and raw answers: `icon_port_jobs/scope2/nwp_util_phys/vote{1,2,3}_*`. Batch 1 was written
by an earlier, stopped run of this stage; its facts F1-F6 were re-checked in the source before use.

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | compile `mo_util_phys.f90` whole with storage-only stubs (a) / extract routines (b) | a | a | a | a |
| V2 | local stubs for mo_exception / mo_fortran_tools (a) / build fortran-support (b) | a | a | a | a |
| V3 | set_qn*: byte-for-byte spans (a) / whole real module with netcdf (b) | a | a | a | a |
| V4 | get_mean_crystal_mass: stub, zxiconv is a fixture input (a) / build the 1-moment chain (b) | a | a | a | a |
| V5 | LES call compiled, unreached, stub aborts, UNCOVERED (a) / `-D__NO_ICON_LES__` (b) | a | a | a | a |
| V6 | reach the ART and SBM branches (a) / leave UNCOVERED (b) | a | a | a | a |
| V7 | oracle without promotion; float32 edge fixture; r8 control bitwise except a must-differ list (a) / differences only recorded (b) | a | a | a | a |
| V8.1 | port nwp_dyn_gust, calc_ustar, nwp_con_gust, swdir_s, tracer_add_phytend, inversion_height_index | yes | yes | yes | yes |
| V8.2 | virtual_temp: replaced by `thermo.density_temperature`, difference measured (a) / port (b) | a | a only if the difference is exactly 0, else b | a | a (2:1 when the difference is not 0; OPEN 5) |
| V8.3 | vap_pres: replaced by `thermo.vapor_pressure_from_specific_humidity` (a) / port (b) | a | as V8.2 | a | a (2:1; OPEN 5) |
| V8.4 | rel_hum and rel_hum_ifs: port both as ICON kernels (a) / replace rel_hum (b) / replace both (c) | a | a | a | a |
| V8.5 | the two field routines: not applicable, clip becomes a kernel argument (a) / separate kernels (b) | a | a | a | a |
| V9 | compile the real mo_nwp_tuning_config, wrapper sets the three variables (a) / shim (b) | a | a | a | a |
| V10 | fixture design of batch 1, plus: albedo 0 and near 1, exact inversion heights, non-zero accumulators (codex); signed-zero swdir rows, axis-aligned winds, Exner = 1 (GLM) | yes | yes + | yes + | yes with all additions |
| V11 | partial column ranges: not exercised (a) / exercised (b) | b (the prompt of the stopped run showed a) | a | b | b |
| W1 | bank itune_gust_diag 0 and 5 (a) / 1..4 only (b) | a | a | a | a |
| W2 | tune_gust_factor 8 only (a) / one extra output with 7.25 (b) | b | b | b | b |
| W3 | gscp 8: bank l2moment false and true (a) / false only (b) | a | a | a | a |
| W4 | SBM cases with 8 columns (a) / 32 (b) | a | a | a | a |
| W5 | zxiconv: ICON's value only (a) / plus a second value (b) | a | b | b | b (twice the value) |
| W6 | direct sweep of set_qn* (a) / only through tracer_add_phytend (b) | a | a | a | a |
| W7 | r8 gate: listed items must differ, everything else bitwise, two planted self-tests (a) | a | a | a | a |
| W8 | partial ranges and sentinels as described (a) / other (b) | a | a | b: bank sentinels only for defined storage, mask unwritten INTENT(OUT) elements | a; codex's masking recorded as U10 |
| W9 | banked layout and key names (a) | a | a | a | a |
| W10 | mo_iconlib_kind and mo_math_constants from the pinned externals, no cmake (a) / retyped pi (b) | a | a | a | a |
| W11 | preprocessor state (a) | a | a | a | a |
| W12 | inversion fixtures as described (a) / change (b) | a | a | b: one uniform 128 m grid cannot hold both exact heights | a; the exact grid is irregular (levels at 100 and 3000 m, 128 m spacing between), which is what codex asked for |
| W13 | pdtime 600 s, 1 s for the threshold case, dt_loc = pdtime (a) | a | a | a | a for pdtime; dt_loc changed to pdtime/4 in review round 4 (author) so that the two cannot be confused; the routine reads dt_loc only in the unreached LES call |
| W14 | layouts: gscp 5, 6, 7 not banked (a) / add gscp 7 (b) | b | b | b | b |
| X1 | humidity for both saturation coefficient sets (a) / set 1 only (b) | a | a | a | a |
| X2 | fixture-design and harness-identity checks as hard gates (a) / print only (b) | a | a | a | a |
| X3 | one (64, 64) humidity block through field and elemental routines (a) / plus a (16, 20) block (b) | a | a | a | a |

Voters' extra points and what was done: zxiconv pinned to ICON's formula and stored in the fixture
(GLM); r8 control run over all fixtures incl. ART/SBM (GLM); lim = 20 paired with every itune 1-4
(GLM); accumulations checked with non-zero initial values (codex); ART together with
`kstart_moist` 5 (codex); the first level above 3000 m and both inversion outputs covered (codex);
pdtime 1 for the 1e-20 arguments (codex); planted non-exempt discrepancy (codex); l2moment cases
assert no unset number index (GLM); gscp 5/6 recorded as unbanked in the manifest (GLM); gates not
as `assert`, non-empty column groups, point-wise clip check (codex, vote 3; all three were real and
are fixed); constructed gradients re-checked after the actual subtraction and division (codex;
asserts in `fixtures.py`); "itune out of range has no `finish()`" (GLM asked: confirmed, G1).

## Review record

### Stage A round 1 (codex, commit 9c0d44d8a1, job 11922686): FIX, four findings, all about the gates; no oracle output was wrong

1. The r8 gate asked only for "some difference" in each listed array, so a wrong promoted result or
   a third promotion-sensitive site inside a listed array would have passed, and it used numerical
   inequality for the region check (a flipped sign of zero would escape). HELD. Fixed: each listed
   item now states where the difference must be and where it may be (see Evidence), byte-wise.
2. The expected differences were derived from the files present, so a missing file passed; the
   failed job 11922650 had indeed printed success for 2 files and 0 differences. HELD. Fixed: the
   file inventory (27) and the number of expected differences (8) come from the case tables.
3. Gates and comparisons include elements of INTENT(OUT) dummies that Fortran leaves undefined
   (`temp_v` above `npromz_c`, `k_inversion`/`k_ent_zone` outside the column range). True as a
   statement about the standard; with the pinned compiler they are untouched in all three builds
   (every job). NOT changed (vote W8, 2:1: bank the sentinels; a compiler that wrote there would be
   noticed, which is wanted for a pinned oracle); the elements are now marked (`set_written`, the
   stored ranges) and rule U10 tells the port comparison to mask them.
4. "ifs equals wmo somewhere" was satisfied by points without vapour. HELD. Fixed: equality is
   required at every point above t3, inequality at every cold point with vapour.

The author's own finding in the same round: no fixture had negative vapour without convection, so
a port whose last clip skipped qv would have matched; fixed in `fixtures.py` with a gate.
Checks 1, 2 and 5 of the review (wrapper/stub semantics and argument mapping, state read but not
set, routine table) came back OK; codex found no further default-REAL site reached by the fixtures
(the Murphy-Koop literals of mo_thdyn_functions are unreachable with `ipsat = 1`).

### Stage A round 2 (codex, commit 3864a4c91b, job 11922716): FIX, three findings, again about the gates

1. The r8 gate still accepted wrong promoted VALUES as long as they differed in the right places
   (a `k_ent_zone` of 1,1,1,1; arbitrary `qni`; all but one changed element put back). HELD. Fixed:
   the gate predicts both builds exactly (see Evidence); job 11922726 confirmed the prediction on
   the previous fixture set, 11922768 on the current one.
2. The planted wrong promoted inversion (29,30,30,30) was rejected by the "must differ" check, not
   by the value check it was aimed at. HELD. Fixed: each of the ten plants now fails only its own
   check.
3. The virtual-temperature gate checked the first block and the unwritten tail only. HELD. Fixed:
   every argument set is compared with the mask of written elements.
Round-1 dispositions were accepted (finding 3's non-fix "reasonable with mandatory downstream
masking"); wrapper, stubs, state and the routine table OK again.

### Stage A, GLM on the `tracer_add_phytend` fixtures (routine and fixture description pasted; same commit range): FIX, seven points

Held and fixed in `fixtures.py` (job 11922768): only one case had a partial column range, so the
range of the two-moment, ice-number (gscp 3), bin and ART loops was not shown (now five partial
cases); `ldetrain_conv_prec` was never on without convection (now `noconv_twomom_detrain`); the
ice-number scheme and the bin scheme never ran without convection (now `noconv_gscp3`,
`sbm_noconv`); no case had `lart` off with `lart_conv` on (now `art_lartoff`).
Did not hold, the settings were only missing from the description GLM saw: accumulation is on in
17 of 18 cases, also without convection and on a partial range, and `prec_con` differs from rain +
snow on input; `ddqz_z_full` varies with level and column (a negative thickness is not a valid
input and stays untested); the ART tracers get tendencies at every level, so the levels above
`kstart_moist` change; the convective tendencies are non-zero in the cases without convection.
These case-table changes were made on the reviewer's findings (author and GLM agree; codex saw
them in round 3).

### Stage A round 3 (codex, commit 740fd2c831, job 11922772): FIX, five findings: switches still coupled, gates too loose

1. `kstart_moist` was 1 in every gscp 3, SBM and no-convection case, and no no-convection case had
   a partial range. HELD. Fixed in the case table (see the fixture row).
2. The number clip could run to the end of the tracer array unnoticed because the array always
   ended at `ininact`. HELD. Fixed: one extra tracer after the last moisture / number tracer in
   every layout, with a gate that it comes back bit for bit.
3. gscp 3 never ran with detrainment and ART never with convection off. HELD. Fixed
   (`gscp3_detrain_zxiconv2_kstart5_partial`, `noconv_twomom_detrain_art`); the author added an ART
   case with fewer tracers than are stored (`art1_kstart5_partial`).
4. The outside-range gate left out the corrected rain and snow rates, and the ART gate accepted a
   change anywhere in levels 1-4. HELD. Fixed (sentinels outside the columns; level 1 and the
   bottom level of every ART tracer).
5. The predicted promoted values were compared numerically, so a flipped sign of zero passed. HELD.
   Fixed: byte comparison (job 11922789 confirms the predictions byte for byte).
Wrapper, stubs, state, the 12 routine rows and the round-2 fixes were found OK.

### Stage A round 4 (codex, commit 875a4416b1, job 11922800): FIX, four findings, all "a wrong port could still match"

1. The index layout always followed the case's own `inwp_gscp`; in a nested run ICON uses the
   layout of the highest scheme of all domains. HELD (a configuration ICON allows). Fixed:
   `twomom_gscp4_lwf_layout_detrain_partial`.
2. The partial ranges were symmetric, so `i_endidx` followed from `i_startidx`. HELD. Fixed:
   3..ncol-4 and 1..ncol-5, also in the humidity sub-range and the inversion partial case.
3. With exactly one extra tracer the end of the number clip still followed from the array size.
   HELD. Fixed: 0, 1 or 2 extra tracers.
4. No column sat exactly on the float32 lapse-rate limit, where the strict `>` decides. HELD.
   Fixed: fifth column of `inversion_f32edge` (unpromoted: no inversion; promoted: found).
The round-3 fixes, wrapper, stubs, state and routine table were found OK. In the same round the
author made dt_loc differ from pdtime (see W13).

### Stage A round 5 (codex, commit 7357f2d46d, job 11922828): FIX, two fixture findings and one correction; "no wrong banked reference identified"

1. The initial lower gradient `dthetadz(1)` never decided a column (a port starting it at zero
   matched). HELD. Fixed: column 16 of `inversion_exact` (oracle: no inversion).
2. Every gscp 3 case used its own layout (`iqni` 6); with a two-moment child domain ICON gives the
   gscp 3 domain the two-moment layout (`iqni` 8). HELD. Fixed:
   `gscp3_twomom_layout_detrain_zxiconv2_kstart5_partial`.
3. Correction: this file said the strict `>` at `t3` in `rel_hum_ifs` was observable. It is not.
   HELD, measured (see U4) and corrected.
Wrapper and state, the r8 gate and inventory, the 12 routine rows and the round-4 fixes: OK.

### Stage A, GLM round 2 on the `tracer_add_phytend` fixtures (description of commit 7357f2d46d): FIX, three points

1. The bin scheme with `l2moment` off ran only without convection. HELD. Fixed: the two SBM cases
   are now `sbm_detrain_kstart5_partial` (convection and detrainment on, `l2moment` off) and
   `sbm_l2moment_noconv`.
2. `inwp_gscp` 7 was no longer set by any case. HELD. Fixed: `twomom_lwf_detrain_kstart5`.
3. "Detrainment never meets snow." Did not hold: qs is tracer 5 in every layout and every
   detrainment case applies the qr and qs tendencies.
GLM found the loop bounds pinned.

### Stage A round 6 (codex, commit 06751309b1, job 11922856): FIX, two fixture findings and one correction; "no wrong compiled reference identified"

1. A one-moment domain of a nested run (gscp 2 parent, two-moment child) carries the two-moment
   layout: the mass clip must reach hail and the numbers must not be clipped. HELD. Fixed:
   `gscp2_twomom_layout_detrain_partial`, with a gate that its negative numbers survive.
2. Both corrected rates came in as the same sentinel, so "preserved" could not be told from
   "sentinel written" or "fields swapped". HELD. Fixed: distinct incoming values, banked as inputs.
3. Correction: rule U5 said the -0.0 rows of the gust fixtures show the MAX/MIN operand order;
   the winds are squared first, so they cannot. HELD, corrected; three line references of U1
   corrected (873, 881, 920).
Wrapper, stubs and state, the promotion control (7 predicted differences, 10 rejected plants), the
round-5 fixes and the routine table: OK.

### Where the reviews stand

Codex: six rounds, each ending in FIX; this was the limit, so the stage is formally NOT CONVERGED.
What the rounds found: no error in a banked oracle output, in the wrapper, the stubs or the
state in any round; 20 findings about gates that were too weak or fixture cases that did not tell
two ports apart, all fixed (one, round 1 no. 3, answered by vote W8 and a mask), and two
corrections of this file. The fixes of round 6 have not been seen by codex (jobs 11922867 and
the verification job named in HANDOFF show them running).
GLM: two rounds on the `tracer_add_phytend` fixtures, both FIX, all points that held fixed; a
third request was refused five times by the service (HTTP 429, rate limit), so the last fixture
set has no GLM verdict. GLM did not review the wrapper code (it cannot read files and the
service was rate-limited for most of the stage).
## OPEN FOR COORDINATOR (not decided here)

1. `apply_ls_forc_nudge_qv` (src/atm_phy_les/mo_ls_forcing.f90:1373-1432): `tracer_add_phytend`
   calls it when `is_ls_forcing` (single-column / LES large-scale forcing with humidity nudging,
   default .FALSE.). It is in another file, outside this scheme, and is compiled out of reach in
   the oracle. Leaving it out is a scope decision.
2. The `-fdefault-real-8` control is bitwise everywhere EXCEPT at two default-REAL sites of the
   Fortran (U1 `lapse_lim`, U2 the `1e-10` of `set_qni`), where it must and does differ. The port
   will match ICON as built (float32 values at those two sites). If the promoted behaviour were
   wanted instead, that would be a difference from ICON.
3. `inversion_height_index` returns integer level indices selected by comparisons on traced state.
   RULE 5 asks for a smooth default at such switches, but an integer index has no smooth form;
   what stage C delivers for this routine (hard only with the reason recorded, or an additional
   continuous diagnostic) is a design decision.
4. `tracer_add_phytend` is the routine whose clip the coordinator note keeps out of every host
   fixer. Its smooth default (stage C) will not conserve water exactly; the size is measured then.
5. V8.2 / V8.3: GLM accepts replacing `virtual_temp` and `vap_pres` by the repo helpers only if the
   measured difference is exactly zero. It will not be zero (read from the constants, not yet
   measured): the repo's `R_d` is 287.05, ICON's `rd` 287.04, `R_v` is 461.51 in both, so the
   factor of qv is 0.6077687 in `thermo.density_temperature` and 0.6078247 in ICON (9.2e-5
   relative), and `epsilon` differs by 3.5e-5 relative in the vapour-pressure helper.
   The brief's rule (reuse repo thermodynamic helpers and measure the difference) and the 2:1 vote
   say "replace"; stage B measures the number on the banked fixtures.

## HANDOFF

Stage A is complete (oracle, controls, banked fixtures, this record); nothing of stages B-E exists.

- Branch `feat/icon2-nwp_util_phys`, pushed. Harness commits, oldest first: 35e175e11d, 66bcaca565,
  b6d2462ff8, b06fc3f604, 40430eeb9d, 13da4ecd6e, c2f3ebb645, ee112c1591, 1ad2242bf7, d060e2cd47
  (the banked data come from the last one, job 11922867); the commit that adds the banked data
  and this text follows it (the stage's final answer names the head and the job that reproduced
  the banked files on it).
- Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_util_phys_edit`, job tree
  `/burg-archive/glab/users/pg2328/_icon2_nwp_util_phys_job`, build output
  `/burg-archive/glab/users/pg2328/_icon2_build/nwp_util_phys/out/<job id>/`, logs, vote and
  review prompts and answers `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_util_phys/`
  (`jobids.txt` lists every job of this stage).
- Run the oracle: `sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<full sha>
  scripts/cluster/icon_physics/build_run_nwp_util_phys_oracle.sbatch` (about 15 s). It rebuilds the
  three libraries, regenerates all fixtures, runs every gate, and compares the fresh oracle outputs
  with `banked/`; the lines to look for are `RESULT compare-r8 BITWISE ... all present and nowhere
  else`, `RESULT selftest 10 planted failures rejected`, the last `RESULT compare BITWISE on every
  array of 28 files` (fresh against banked) and `ORACLE_JOB_DONE`.
- Done, with the proving lines (job 11922867): see Evidence. Earlier runs, for the record:
  11922650 (failed: humidity Inf, saturation coefficients not initialised); 11922666, 11922670,
  11922703, 11922768, 11922789, 11922823, 11922849 (complete; each superseded by the next fixture
  set); 11922684, 11922715, 11922726, 11922771, 11922799, 11922827, 11922855 (each reproduced the
  then banked set bitwise on the commit that held it).
- Reviews: codex 6 rounds (limit reached, last verdict FIX, its findings fixed, not re-reviewed);
  GLM 2 rounds (FIX, fixed; third round refused by the service). See "Where the reviews stand".
  Stage B should start with one codex and one GLM look at the final fixture set.
- Next (stage B, hard port): one JAX module (search first, RULE 4: the scout found no existing
  code for gusts, swdir_s, the IFS blend, the inversion index or tracer_add_phytend), bitwise
  against every `out_*` here, reading `set_*` for the configuration (tracer indices are ICON's
  1-based values and must be taken from `set_*`, never derived from `inwp_gscp`: three cases run a
  scheme on another scheme's layout). Start with the pointwise kernels (gusts, con_gust, swdir,
  rel_hum for both coefficient sets, reusing `icon_switches.tetens_vapor_pressure`), then
  `inversion_height_index` (U1, U12), then `tracer_add_phytend` (U5, U8, U10, U11; reuse the repo's
  `set_qn*` ports and check them alone on `set_qn.npz` first). Derive the MAX/MIN operand order
  per site from `banked/minmax_sites.txt` (U5). Measure and record the differences of the two
  replaced routines (OPEN 5). The comparison must mask the undefined INTENT(OUT) elements (U10:
  `set_written` of `virtual_temp.npz`, the stored column ranges of the inversion files) and needs
  a one-site mutant control.
- Open votes: none. Votes stage B will need: 0-based or 1-based level indices returned by the
  inversion kernel (U12); whether the port accepts `itune_gust_diag` outside 1..4 as ICON does
  (W1) or raises (repo dispatch rule); module name and location.
- OPEN FOR COORDINATOR: items 1-5 above.
