# ICON NWP physics utilities (mo_util_phys.f90) - ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_util_phys`. Source: ICON release-2026.10-public, commit 7de853356c,
`src/atm_phy_nwp/mo_util_phys.f90` (944 lines, 12 routines): 10 m gust formulas, humidity helpers,
the convective tracer-tendency update with clipping (`tracer_add_phytend`), and the inversion-height
index. This file is the record of the port. Stage A built the compiled oracle and banked its
fixtures, stage B the hard-form JAX port (`packages/atmosphere/legoesm/atmosphere/physics/
icon_nwp_util_phys.py`), stage C its smooth default, stage D the final review; see the sections below. Standalone
kernels only: nothing is wired into a model, and ICON's water clip must not replace or be inserted
into any host fixer (coordinator note).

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
| 166 | `virtual_temp` | not ported - replaced by repo `legoesm.thermo.density_temperature`; at most 2.9e-4 K apart on `banked/virtual_temp.npz` ("Stage B", OPEN 5) |
| 263 | `swdir_s` | port |
| 280 | `rel_hum` | port (percent, Exner input, ICON Tetens curve; neither inputs nor curve are those of `thermo.relative_humidity`) |
| 310 | `rel_hum_ifs` (PRIVATE) | port, with the optional `MIN(100, rh)` clip of its field routine as an argument |
| 346 | `compute_field_rel_hum_wmo` | not applicable - block and level loop over the elemental `rel_hum` |
| 425 | `compute_field_rel_hum_ifs` | not applicable - block and level loop over `rel_hum_ifs` (its clip moves into the kernel) |
| 517 | `vap_pres` | not ported - replaced by repo `legoesm.thermo.vapor_pressure_from_specific_humidity`; at most 3.5e-5 apart, relative, on `banked/humidity.npz` ("Stage B", OPEN 5) |
| 546 | `tracer_add_phytend` | port as a standalone kernel |
| 848 | `inversion_height_index` | port |

No routine of this file is surface-model code (user decision 2026-12-23: atmosphere only); the
corrected convective rain and snow rates are plain outputs of the kernel.
Callees outside the file: `set_qnc/qni/qnr/qns` are already ported in the repo
(`_icon_2mom.py`, routines.csv:215-218) and `get_mean_crystal_mass` returns `zxiconv`, which the
repo computes in `icon_graupel.py:469`; the port takes it as an argument (V4).
`apply_ls_forc_nudge_qv` (src/atm_phy_les/mo_ls_forcing.f90:1373) is NOT part of this scheme (OPEN 1).

## Rules (found in stage A from the source and the oracle; the audit record of stage B is below)

The NWP graupel table (`../graupel_1mom/port/RULES.md`) and the AES TMX rules T1, T2, T4
(`../aes_tmx/RULES.md`) apply. New for this file:

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| U1 | `REAL :: lapse_lim`; `lapse_lim = grav/cpd*2._wp`; `dthetadz > lapse_lim` (:873, :881, :920) | default REAL = single precision in ICON's build | the threshold is `float(np.float32(2 g/cpd))` = 0.019522715359926224, NOT the double 0.01952271460423634; evidence: `inversion_f32edge` (4 columns between the two values) gives `k_inversion` 30,30,30,30 in the oracle and 27,25,21,16 in the `-fdefault-real-8` build (every job since 11922670) |
| U2 | `set_qni = qi / 1e-10` (mo_2mom_mcrph_util.f90:2221) | default-REAL literal | already in the repo as `_icon_2mom._QNI_DIV` (float32 value); evidence: `set_qn.npz out_qni` differs in the r8 build at 4094 of 4096 points |
| U3 | `sat_pres_water/ice` read `c1es, c3les, c3ies, c4les, c4ies` | module variables set by `init_satpres_coeffs(itype)` | coefficient set is a config input (`itype_satpres`, as in the repo's ICON microphysics configs); public helper `icon_switches.tetens_vapor_pressure(exp, c1es, c3, c4, tmelt, t)` |
| U4 | `IF (temp > t3) ... ELSE IF (temp < (t3-23._wp)) ... ELSE` blend with `t_i = 250.16_wp` (:319-333) | `t3-23._wp` = 250.16000000000003, one ulp above the PARAMETER `t_i` = 250.16 | branch limit is the computed `t3 - 23`, the blend uses `t_i`; fixture rows at both values and their neighbours (`humidity.npz`, columns 0-3, levels 31-42); NEITHER strict comparison is observable: at `temp == t3-23` the blend weight is ~1e-30 and the result equals the ice branch bit for bit; at `temp == t3` the weight is exactly 1 and `e_ice + (e_water - e_ice)` returns the water value bit for bit (the subtraction is exact; measured: `rh_ifs == rh_wmo` at all 4 points with T = t3, job 11922849) |
| U5 | `MAX(a,b)`, `MIN(a,b)` on reals: 20 sites (11 `tracer_add_phytend`, 6 `nwp_dyn_gust`, 1 each `calc_ustar`, `nwp_con_gust`, `compute_field_rel_hum_ifs`) | gfortran 10.2 -O0, one `maxsd`/`minsd` per site, operand order chosen per site (aes_tmx T2) | `icon_switches.fmax_gf10/fmin_gf10(p, q)` with `p` read per site from `banked/minmax_sites.txt` (objdump of the oracle object); where an input can show the order: two sites of `tracer_add_phytend` only, the clip of the convective tracers (column group 6 gives `rho*q + dt*tend` = -0.0) and the last clip (measured in stage B by swapping one site at a time, job 11932127; the rain and snow rates 0.0 and -0.0 do NOT show it, corrected). In the gust formulas the -0.0 rows do NOT show it: the winds are squared, so no MAX/MIN operand there is ever -0.0, and a zero one is +0.0 (codex, round 6); the order at those six sites, at `calc_ustar` and `nwp_con_gust` comes from the disassembly. The port has 17 call sites (the limiter helpers serve several ICON sites), 16 of them mirror an ICON site; NaN inputs confirm the order at the 13 of these where it can matter. The 17th, the MIN of the snow remainder, feeds only `water_residual` and has no ICON order to match (stage B audit record, U5) |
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

## RULE 5 switches as identified in stage A (what was done: "Stage C")

Branches on traced model state: `MAX(0, .)`/`MIN(., .)` of the gust formulas (uadd_sso, offset for
itune 2, gust_nonlin, mtn_lim, tcm floor, convective shear); the three temperature branches of
`rel_hum_ifs` and its optional clip; every `MAX(0, .)`/`MIN(0, .)` of `tracer_add_phytend`
(clip, borrow from vapour, rain, snow; ART; extra mass / number / bin clipping) and the `>= 1e-20`
steps inside `set_qnr/set_qns` (repo port). Smoothing the clip breaks the exact water bookkeeping
of the routine (clipped mass moves to vapour, then rain, then snow): that gap has to be recorded
per case. `inversion_height_index` returns integer indices chosen by comparisons on traced state
(OPEN 3).

## Fixture design (votes V10, W1-W14, X1-X3, B7, F12, F14)

Synthetic, seeded (numpy `default_rng`), no NaN or Inf anywhere (ICON defines no NaN handling
here; the job refuses to write a file with a non-finite output). Keys: `in_*` inputs, `set_*`
settings, `out_*` oracle outputs. Level index 0 = ICON `jk = 1` (model top); all indices stored in
a fixture are ICON's 1-based values. 28 files of stage A, 4,522,635 bytes (job 11922867), and
five band files of stage C: the 33 committed files have 4,545,802 bytes in total (4,545,815 in job 11932244, before
`band_phytend.npz` was replaced by the one of job 11933002); the 28 keep their content hashes.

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

| `band_gusts`, `band_con_gust`, `band_humidity`, `band_phytend`, `band_inversion` (stage C, votes B7 and F12; 23 kB) | the same entries | one group of four columns per smoothing switch, placed at nominally 10, 33, 60 and 90 % of the one-sided 1 % bands (or at -80, -30, 10 and 60 % of the half width of the two-sided ones, which since vote T1 include the booked clips of `band_phytend`: job 11933002, `band_phytend.npz` alone changed), quiet otherwise; `set_switch` names the switch of each column. `rh_cap` is a sweep of 24 vapour values across 100 %. ICON has no bands: these are ordinary hard outputs |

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
any Inf input, and NaN outside the probe of the operand order (`port/probe_operand_order.py`).

## Votes (author Claude / GLM / codex; majority wins)

All votes are recorded in the tables of this file; the raw answers are kept in `icon_port_jobs/scope2/nwp_util_phys/`
(`vote{1,2,3}_*`). Batch 1 was written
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

### Outcome of the stage A reviews, with what later stages settled

Codex: six rounds, each ending in FIX; this was the limit, so the stage is formally NOT CONVERGED.
What the rounds found: no error in a banked oracle output, in the wrapper, the stubs or the
state in any round; 20 findings about gates that were too weak or fixture cases that did not tell
two ports apart, all fixed (one, round 1 no. 3, answered by vote W8 and a mask), and two
corrections of this file. The fixes of round 6 (job 11922867) were
confirmed by codex in the review of stage B.
GLM: two rounds on the `tracer_add_phytend` fixtures, both FIX, all points that held fixed; a
third request was refused five times by the service (HTTP 429, rate limit), so the last fixture
set has no GLM verdict. GLM did not review the wrapper code (it cannot read files and the
service was rate-limited for most of the stage).

## Stage B: hard-form port

Module `packages/atmosphere/legoesm/atmosphere/physics/icon_nwp_util_phys.py`; comparison
`port/compare_port.py` (`--jit`, `--mutants`, `--sites`); tests `tests/atmosphere/test_icon_nwp_util_phys.py`.

Search before building (RULE 4), over `packages` and `src`: `add_phytend|phytend|inversion_height|swdir|
direct_down|convective_gust|wind_gust|friction_velocity(` finds no 10 m gust diagnostic, no tracer update of
this kind and no inversion search (`simple_lw_inversion_height` is the DYCOMS isoline of 8 g/kg total
water). Reused: `icon_switches` (`fmax_gf10`, `fmin_gf10`, `Switches`, `clip_q`, `if_`,
`tetens_vapor_pressure`), `core.smooth`, `profile_metrics.safe_sqrt_nan`, ICON's saturation coefficients and
`rdv` from the public `icon_cloud_cover_constants`, the `set_qn*` constants from the public
`icon_2mom_constants`.

"Bitwise" in this file means: x64, the fixed XLA flags and glibc's `exp` / `log`, both named below. Evidence (commit
c5cc5b74c0): `RESULT port-vs-oracle hard, jit=False: 205 arrays of 32 files, 205 BITWISE, 0
differ` (job 11932303), the same with `jit=True` (11932304), `RESULT mutants 7 of 7 caught in exactly the
expected files` (11932305). Flags: x64, `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`, glibc
`exp` / `log` hooks. The first run of the port (11932082, commit fe2b865936) was already bitwise on the 188
arrays of stage A, so no rule needed a repair.

As shipped, i.e. hard widths but JAX's own `exp` / `log` and no XLA flags (`compare_port.py --shipped`, job 11937695, commit
1b0ad4ab7b): eager 184 of 205 arrays bitwise, largest difference 7.8e-16 of the element. Under `jit` 88 of 205 bitwise,
all differences below 6.4e-16 of the array's largest value (per tracer in the tracer arrays), the largest 2.4e-12 of the
element itself (in a corrected snow rate); 853 tracer elements where ICON gives exactly 0 are not 0 but below 3.1e-16 of
that tracer's largest value. No level index differs. Probable cause under `jit`: XLA fuses multiplications and additions (not measured).

Not compared: columns outside the stored column range (the port has no column range, vote A4; ICON's own
restraint there is an oracle gate), `virtual_temp.npz` and `out_vap_pres` (replaced routines, below).

Audit record per rule:

| rule | source span | assumption | evidence | known failure condition |
|---|---|---|---|---|
| U1 | :873, :881, :920 | default REAL is single precision | mutant "lapse limit in double" changes exactly `inversion_f32edge` | an ICON built with `-fdefault-real-8` |
| U2 | mo_2mom_mcrph_util.f90:2221 | as U1 | mutant "set_qni divides by the double 1e-10" changes exactly `set_qn` and the four cases with `l2moment` and convection | as U1 |
| U3 | :293, :325-330 | `ipsat` = 1 (Tetens) | `humidity.npz` for both coefficient sets, bitwise | `ipsat` 2 (Murphy and Koop) is not ported |
| U4 | :319, :324-333 | `t_i` and `t3-23` one ulp apart | mutant "t_i = t3-23" changes exactly `humidity` | none known |
| U5 | 20 sites | gfortran 10.2 `-O0` | order read from `minmax_sites.txt`, `p` = destination register; checked by codex (all 20); by data at 2 of the 16 call sites that mirror an ICON site with ordinary numbers (job 11932127), at 13 of them with NaN inputs run through ICON's library (`port/probe_operand_order.py`, jobs 11937381 and 11938873: 59 of 59 arrays equal to ICON); at the other 3 (`offset`, `gust_nonlin`, `mtn_lim`) either order gives the same result. The port's 17th call site, the MIN of the snow remainder, feeds only `water_residual`, has no ICON counterpart and is not compared | another compiler or `-O2` may choose another order; visible only for signed zeros and NaN |
| U6 | :291, :322 | glibc `exp`, `log` | bitwise with the hooks; XLA's own functions differ by round-off | without the hooks |
| U7 | all `**2` | expands to `x*x` | bitwise | none |
| U8 | :619-667 | sequential sums | bitwise; order qv, qc, qi, qr, qs and top to bottom (`lax.scan`) | none |
| U9 | :195-241 | routine replaced | difference measured, below | - |
| U10 | all loops | levels above `kstart_moist` untouched, ART loop from level 1 | bitwise on the `kstart5` cases; `test_levels_above_k_start_keep_their_input` | the caller must slice partial column blocks itself |
| U11 | indices | static 0-based positions (`IconPhytendSetup`), `None` = absent | bitwise on all layouts, incl. the three nested ones | layouts of gscp 5, 6 not banked; array sizes are not checked: the caller must pass arrays that hold every position and count of the setup (tracers, bins, convective species, `nconv_tracer` ART tracers), as in ICON (vote F11) |
| U12 | :848-942 | `jktop <= jkbot - 3` (ICON would read above `jktop`): `ValueError` | bitwise on 4 stage A inversion files + the band file; results stay ICON's 1-based indices | NaN profiles |
| U13 | :674-675, :709 | dead code | not emitted | - |

Replaced routines, measured on the fixtures (job 11932303): `thermo.density_temperature` differs from ICON's
`virtual_temp` by at most 2.9e-4 K (1.101e-6 relative, all five argument sets), `thermo.
vapor_pressure_from_specific_humidity` from `vap_pres` by at most 0.17 Pa (3.5e-5 relative). Both come from
`R_d` 287.05 against ICON's `rd` 287.04. For information only: the repo's `thermo.relative_humidity` (another
saturation curve) differs from `rel_hum` by up to 19.3 % relative over 180-320 K.

Different from ICON on purpose (votes A5, A6): `itune_gust_diag` outside 1..4 raises `ValueError` (ICON runs
on: 0 acts as 1, 5 as 1 with the ocean shift; the arithmetic of both is still compared bitwise through the
private `_dyn_gust`); `inwp_gscp` outside ICON's own namelist range -1..9 raises, as in ICON.

### Review at the end of stage B

codex, commit de68dd3bbd, job 11932152: FIX, two findings about the port and two about the harness; operand
order of all 20 sites, the statement-by-statement comparison, the inversion loop, the masks and the two open
findings of stage A round 6 confirmed.
1. `inwp_gscp` was limited to 0..8 (vote A6); ICON's namelist allows -1..9 (mo_nwp_phy_nml.f90:478). HELD,
   fixed, test with -1, 0, 9.
2. ART switched on with `nconv_tracer` 0 and no ART arrays raised; ICON's loop runs zero times. HELD, fixed,
   test.
3. The mutant control accepted any subset of the `phytend_*` files. HELD: exact file names now.
4. An empty comparison would have counted as bitwise. HELD: it is an error now.
GLM: its answer came through the shared queue during stage D, see "Stage D", GLM round 1.

### codex on the smooth forms (stage C, with votes 5 and 6)

Job 11932916, commit ddd95e2c99: the default still had a hard clip where only vapour's own tendency acts. HELD: two-sided
booked clips with the band of vapour's original terms (commit d3c737a923), test `test_vapour_through_zero_has_no_kink`.
Job 11932984, commit b5ec79fdc3: FIX, three points.
1. A sum of magnitudes as band scale has a kink where one of vapour's three terms passes zero inside the band
   (derivatives 0.49875 and 0.50125). HELD: Euclidean norm (commit c306cd3c77), third case of the same test.
2. Water is created where vapour is exhausted and no rain or snow can pay. HELD, a property of the form voted (T1): bounded
   by test and recorded in "Stage C".
3. The tests missed both. HELD: tests added. Vapour can exceed its first kept part: true, vapour is a payer, not bounded.
Not changed: bands collapse where ALL terms are zero (S2), the cone at zero wind (vote A10).
Commit c306cd3c77 and later ones were reviewed in stage D.

### Votes of stages B and C (author Claude / GLM / codex; prompts and answers `vote4_*`, `vote5_*`, `vote6_*`)

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| A1 | one module `physics/icon_nwp_util_phys.py` (a) / three modules by process (b) | a | a | a | a |
| A2 | inversion level indices 1-based as the consumer `icon_cloud_cover.kcinv` (a) / 0-based (b) | a | a | a | a |
| A3 | tracer positions 0-based in a static NamedTuple (a) / 1-based (b) | a | a | a | a |
| A4 | column range left to the caller (a) / arguments of the port (b) | a | a | a | a |
| A5 | `itune_gust_diag` outside 1..4: `ValueError` (a) / accept (b) | a | b | a | a, with 0 and 5 still compared through the private kernel (codex) |
| A6 | `inwp_gscp` outside the legal range: `ValueError` (a) / accept (b) | a | a | a | a; the range is ICON's -1..9 (review) |
| A7 | `set_qn*`: four formulas in the new module, constants from `icon_2mom_constants()` (a) / refactor `_icon_2mom.py` (b) / retype (c) | a | b | a | a |
| A8 | saturation coefficients from `icon_cloud_cover_constants` (a) / another private table (b) | a | a | a | a |
| A9 | `t3`: new constant (a) / existing `constants.T_triple_ifs` (b) | b | b | b | b |
| A10 | `SQRT(u**2+v**2)`: `safe_sqrt_nan` (a) / `jnp.sqrt` (b) | a | a | a | a |
| B1 | smooth clip: book the remainder `x - pos` (a) / a second smooth function (b) | a | a | a | a |
| B2 | last clips: absolute band `presence_width` (a) / relative to the value itself (b) / other (c) | a | a | a | a |
| B3 | `q >= 1e-20` in `set_qnr/qns`: the ramp `_icon_2mom.py` uses (a) / other (b) | a | a | a | a |
| B4 | `rel_hum_ifs`: smooth the `t3` end only (a) / both ends (b) | a | a | a | a |
| B5 | inversion: hard integers only (a) / additionally smooth level weights (b) | b | b | b | b |
| B6 | one config with the five shared widths, tunables excluded pending tiers (a) / one per kernel (b) | a | a | a | a |
| B7 | band columns: new fixtures through the compiled oracle (a) / built in the test (b) | a | a | a | a |
| T1 | booked clips: two-sided C1 minimum, vapour's band from its original terms (a) / one-sided as in B1 (b) | a | a | a, with a differentiable band scale (done) | a |
| S1 | band of the inversion's height tests: relative to height above ground + limit (a) / to absolute heights (b) | a | a | a | a |
| S2, as first asked (vote 5) | band scale of every `MAX(0, x)` with `x` a sum or difference: the sum of the magnitudes of the terms of `x` (a) / other (b) | a | b: Euclidean norm of the terms, as `_split` | b: a regularised sum of the magnitudes with a positive floor | the sum and not the norm, 2:1; the floor was asked again, next row. What each kind of clip uses was then settled one by one: booked water clips the norm (vote T1 with codex's correction: the sum has a kink where one term passes 0), ART the sum (E1), gusts the sum (E2) |
| S2, as asked again (stage D) | relative bands where all terms are 0: collapse, derivative 1, as `clip_q` does (a) / a positive floor (b) | a | a | b, then a (stage D, round 3) | a: a floor would put 1/8 of it into every empty cell, taken from vapour |
| S3 | `jktop > jkbot-3` or `jkbot > nlev`: ValueError (a) / no check (b) | a | a | a | a |
| S4 | missing number positions, unknown species: ValueError (a) / no check (b) | a | a, also for `zxiconv` and `iqbin` (done) | a | a |
| S5 | test tolerances: 1e-13 of the turnover, 1e-12 jit, 1e-5 check_grads, 1e-9 weights (a) / change (b) | a, then b | a, if the independent simulation is deterministic (it is) | b: `rtol=0` for the weights | b |
| S6 | JSON flag `differentiable` of `inversion_height_index`: true (a) / false (b), its note naming the weights | a, then b: the integers cannot carry a gradient | b | b | b |

codex's extra points: the relative band vanishes where all terms are zero (B1): there `clip_q` keeps value 0
with derivative 1, as in the other ICON ports; snow exhaustion is not paid for (B1): as in ICON, tested; "none
found" and the entrainment base need separate weights (B5): done.

## Stage D: final review

### Round 1 (codex, commit 6262706b4a, job 11933239): FIX

1. The water bound written in stage C (and the author's first correction of it) is too small: cloud water consumed
   exactly, with no vapour, rain or snow, creates 0.125 % of cloud water's own norm. HELD. The bound now counts every
   clip on the way; new test over all columns of all files and 400 random columns near exhaustion.
2. Water created by the clip, and removed by the smooth last clip, was recorded in prose but not accounted for (RULE 0).
   HELD. The kernel returns `water_residual`; the budget closes with it in every column at both widths (vote D1).
3. In float32 the squares in the norm underflow for terms below 1e-19 kg/m3, and the smooth clip turns into the hard one.
   HELD. The largest term is taken out of the norm. (`jnp.hypot` was tried first and gives NaN gradients in float32
   below 1e-19: job 11933332.) New test: slope at exact cancellation for terms from 1e-30 to 1e-1, float32 and float64.
4. The booked part can round to a positive number one rounding error inside the upper join. HELD, clipped at 0, test.
5. "NaN is silently excluded from the booked deficit." True. For the five tracers ICON's compiled code does the same
   (`MIN(x, 0)` with a NaN first operand returns 0, `MAX(0, x)` returns NaN). For the payers it does not (round 2: ICON's
   MIN there hands the NaN on to rain and snow, and its last MAX turns a NaN vapour into 0). NaN input is outside what
   ICON defines; the default keeps a NaN visible in the quantity itself and books nothing. NOT changed, said in `_split`.
6. No gradient test had ice, snow or a spectral bin inside its band. HELD: tests with all five species, rain and snow
   inside their bands at once (sharpened in round 2); the last clip of a mass tracer, a number and two bins against the
   formula.
7. "Four comparisons" of the inversion search are five. HELD, corrected.
codex confirmed: no C1 form is non-negative and conserving at the exhaustion of the last payer; only one line of an
existing file changes; units; the logs of stage C.
The author's own finding: the import-boundary check had been listed as passed; it is SKIPPED in this environment
(`import-linter not installed`, job 11933238).

### Round 2 (codex, commit 8a3ea685d0, job 11933757): FIX; round 1 closed except the points below

1. The guard of round 1 (`jnp.minimum(neg, 0)`) halves the derivative where the booked part rounds to exactly 0, just
   below the upper join (float32, 2^-14 of the band). HELD. `_split` now writes the parabola from the join,
   `(W/2 - |x|)^2 / (2 W)`; test: slope of the parabola down to 1e-6 (float32) and 1e-13 (float64) of the join.
2. NaN rule stated too broadly. HELD, text corrected (round 1, point 5).
3. The new gradient test could miss a hard clip of ice (a hard clip passes finite differences away from its kink), rain
   and snow were not in their bands together, and two swapped bins went unseen. HELD. The slope of every clip is now
   tested element by element inside the band (`test_slope_of_every_clip_inside_its_band`, condensates against the
   closed formula), rain and snow are built inside their bands, the bins get different values.
4. Of the 132 spectral bins 33 are condensation nuclei, not water. HELD, corrected.
codex found units, signs, level ranges, the bound and all other kernels right.

Note on `check_grads`: JAX multiplies the tolerances it is given by the number of output elements (`_assert_numpy_close`),
so 1e-5 means at most 1e-5 times that number on outputs normalised to 1; the slope test above is the sharp one.

### Round 3 (codex, commit e955af38d6, job 11933933): SHIP

Two risks and a wording were taken up all the same: a hard first clip of vapour alone would have passed (the created
amount is now compared with its closed value to 1e-9, which contains that clip), only the first and last spectral bin
were tested (now all 132 and all numbers), "no square underflows" (only the largest cannot). codex changed its vote S2
to (a): a floor of the band would put 1/8 of it into every empty cell, taken from vapour.

### Round 4 (codex, commit 36d14a729c, job 11934403): SHIP

It re-checked GLM's operand-order point in the disassembly and refuted it, and asked for the full set of bins (done) and
one correction of this file (done).

### Round 5 (codex, commit ee07389ce1, job 11936174): FIX, text only, "no physics change required"

1. The largest loss of the last clip was given for the 600 s fixtures only. HELD, the 1 s value is added below.
2. The check of the bin positions accepted 132 times the same one. HELD, they must differ; tested.
It found all answers to GLM right and the comparison logs of the commit complete.

### Round 6 (codex, commit b4d61089d8, job 11936272): FIX, text only

Asked to compare every number of the record with the logs and the gap table, it named: the inversion weights differ by 1
at NEAR ties, not at ties; four rounded values of the switch table (1.2e-3 m/s, 0.14 %, twice 1.1e-5 kg/kg); 15, not 16,
different tree mutants in stage C; gusts can be negative for negative tuning factors. All HELD, corrected.

### Round 7 (codex, commit 102501c1a0, job 11937184): SHIP

### GLM round 1 (request `reviewBC_4`: the Fortran and the whole module of commit ca9a2b39a9): FIX

1. "BUG: the operand order of MAX / MIN is inconsistent from site to site, so some site cannot match; `u_env = NaN` gives
   a NaN gust in ICON and a finite one here." Did NOT hold. The order is what gfortran 10.2 compiled, and it does change
   from site to site: for `uadd_sso` the disassembly has `maxsd 0, difference` (address 7463 in `minmax_sites.txt`), which
   returns 0 for a NaN difference, as the port does; `MIN(0, zrhox)` is `minsd 0, zrhox` (152d), the last vapour MAX has
   the quotient first (1959), ART the sum (2fae). -0.0 rows are in the fixtures (rule U5).
2. "RISK: `exp(log(x) / 4)` may differ from ICON's power." Did NOT hold: ICON writes `EXP(LOG(x) * 0.25)`
   for rain and `EXP(LOG(x) * (1/(1+bms)))` for snow (mo_2mom_mcrph_util.f90:2235, :2253), and
   `set_qn.npz` is bitwise at 4096 points.
3. `zxiconv` missing for `inwp_gscp` 3 gave a TypeError, and `inwp_gscp` 8 without bins skipped ICON's bin clip
   silently. HELD: both raise ValueError now, tested; 8 needs all 132 positions (codex, round 4).
4. The band of the ART clip uses the sum of the magnitudes of its two terms, `_split` the Euclidean norm; "harmless
   (neither term can be 0 inside the band) but inconsistent". True; vote E1.
GLM found the payment chain, the level and tracer ranges, the number update, ties, `jktop` > 1, `jkbot` < nlev, the
random-search property of the inversion weights and the cold end of `rel_hum_ifs` right.

### GLM round 2 (request `reviewD_2`: the Fortran and the whole module of commit d5fca5738b): FIX

It found the hard form, the residual, the slopes of the clip and the inversion weights right. Its findings:
1. "BUG: with two equal gradients of 0 the band of the peak test is empty, 0/0 gives NaN weights." Did NOT hold: the
   shared step (`core.smooth.step_rel`) divides only inside a non-empty band and returns 0 for `x <= 0`; the request had
   described it without that guard. New test with an exactly neutral column (`test_neutral_column_has_no_inversion`).
2. "BUG: `tune_gust_factor` = -300 makes the band of the `mtn_lim` clip negative and `mtn_lim` 0 instead of 1." Did NOT
   hold: a negative band gives the hard form (measured with factors -300 and -30: gust -415.779 and -33.941 m/s at the
   default and at the hard limit, job 11936159).
3. "RISK: the band of `set_qnr/set_qns` is 1e-9 kg/m3, far above ICON's threshold 1e-20." True, chosen in vote B3 as in
   the repository's two-moment port, and recorded: switch table and gap table (up to 9.1e2 per kg).
4. "RISK: that 99 bins hold the same water is not provable from the file." Evidence added above (ICON recomputes qc and
   qr from the bins).
5. The argument on C1 forms excludes "neither creates nor destroys", not "creates nothing". HELD, wording corrected here
   and in the module.

### GLM round 3 (request `reviewD_4`, commit 102501c1a0): FIX; accepts how rounds 1 and 2 were settled

1. "BUG: four sites (`uadd_sso`, `offset` of itune 2, vapour's last MAX, ART) have the data as first operand; a Fortran
   `MAX(0., y)` must compile like the others, so for NaN ICON returns NaN there and the port 0." Did NOT hold, now
   MEASURED on ICON's compiled library with NaN inputs (`port/probe_operand_order.py`, job 11937381): all 59 compared
   output arrays of the port equal ICON's (5010 NaN among them), and swapping the operands at `uadd_sso`, at vapour's MAX or at the ART
   MAX makes them differ. gfortran 10.2 at `-O0` does place the operands differently from site to site. At `offset` the
   order cannot matter: its argument is never NaN, because `uadd_sso` returns 0 for a NaN.
2. "RISK: at d1 = d3 = 0, d2 = 1e-12 the band of the peak test collapses and the weight flips." Did NOT hold: the peak
   test counts only where the gradient exceeds the lapse limit of 0.0195 K/m, so its corner at 0 is never live. Measured:
   wiggles from 1e-12 to 1 K on a neutral column change no weight (job 11937382).

### Round 8 (codex, commit 8dfeca05d1, job 11937477): FIX, text only, "no kernel or test changes needed"

1. The 5060 NaN of the operand-order probe include 50 in `vap_pres`, which is not compared; the 59 compared arrays hold
   5010. HELD, corrected above.
2. The draft of the pull request attributed the probe to the head commit; it ran on ac20451421. HELD, corrected there.
It confirmed that the probe is not vacuous, that the peak test acts only through the lapse limit, and the logs of the commit.

### GLM round 4 (request `reviewD_5`, commit 8dfeca05d1): SHIP

It accepts the measured operand order and the lapse-limit argument, and re-derived the index maps, both scans and the
water budget. One NIT: ART convection switched on without its arrays gave a TypeError. Fixed (ValueError, vote F10), test.

### Before the final round: open points settled in one go

- The coordinator asked: water conservation is a hard rule; if a form of the smooth vapour clip without any creation exists at
  the same smoothness, use it, else record the bound under Known limits. Answer (vote F1, 3:0): a C1 form that is
  non-negative and conserving does not exist (argument in "Stage C"). One that never creates exists, but it destroys water
  (up to 4/27 of the band where the present one creates at most 1/8), or hands the loss to rain in columns without convective
  rain. So the two-sided form stays, every amount it creates or removes is returned in `water_residual`, and the bound with the
  largest measured values stands under Known limits of the pull request.
- Acceptance numbers of the tests that no vote had named: votes F2 to F9, with the measured margins (job 11937585, 203
  passed). No value was changed. GLM called F4 the thinnest margin (3.6 times).

### Round 9 (codex, commit e91784b173, job 11938029): FIX, text only, "no further kernel or test changes needed"

It found the new check, the settings F2 to F9 and the eight logs of the commit right. HELD and corrected: the fixture points of
the humidity gradient are levels 10:20 of column 10, not level 10; two bounds of the as-shipped comparison were rounded down;
the section "Choices" now says which votes ratified numbers that were already in the tests.

### GLM round 5 (request `reviewD_6`, commit e91784b173): SHIP

1. RISK: ART arrays with fewer tracers than `nconv_tracer` are sliced silently: fewer tracers are updated than asked, without
   an error. True. ICON has the same precondition and does not check it either (it would read outside the array). Documented
   at rule U11, for every array size, instead of checked (vote F11).
2. NIT: the bound for the 853 tracer elements that are 0 in ICON is not shown. Did NOT hold: the second measure of `shipped()`
   divides by that tracer's largest value, so it includes them (3.028e-16 over all tracer elements).
3. NIT: a sign of zero alone makes an array "not bitwise" without a printed line. True; `--shipped` is a measurement, its
   count of bitwise arrays is the strict one.

### Round 10 (codex, commit 030fe252c0, job 11938112): FIX for one sentence of the pull request; GLM round 6 (`reviewD_7`): SHIP

codex: the draft said "the port keeps ICON's numbers and returns that amount", which holds at the hard limit only; the residual
is the net water of the port's own clips, with what the smoothing adds. HELD, corrected there. Its RISK, that ICON does not
slice an array that is too small but reads outside it, is taken over above. GLM's NIT: the pull request now says that the
as-shipped numbers belong to the hard widths.

### Round 11 (codex, commit 3f51900814, job 11938244): FIX, two sentences

The pull request named "more than one block" as not covered for all routines; `virtual_temp` runs with two (HELD, the draft names
the routines now). The water paragraph of "Stage C" still said "keeps ICON's numbers" without the hard limit (HELD, corrected).
The author then read this file for sentences that later stages had overtaken: the two replaced routines were still "to be
measured" in the scope table (measured in stage B), OPEN 2 was in the future tense, two notes named reviews as open that later
rounds have done.

### Round 12 (codex, commit fc53c00440, job 11938368): SHIP; GLM round 7 (`reviewD_9`, the same commit): SHIP

Two remarks on this file, open then and settled after the audit: OPEN 1 said "compiled out of reach" (codex: the conditional
call is compiled, the switch stays .FALSE.), and a heading named the end of stage A over a text that later stages had
updated (GLM). GLM's third, on the pull request ("adds" -> "adds or removes"), was taken over at once.

### Independent audit (stage E, commit fc53c00440): not passed, for this file and one sentence of the pull request

It re-ran the verification set and the oracle build, tried seven tree mutants of its own (11938875: all caught) and found no
defect in the port, the tests, the bank, the docstrings or the JSON; both test files also pass with numpy's AVX-512 loops off (11938863: 203
passed). Three points, all HELD, all in the record:
1. Rule U5 counted 16 call sites; the cited log lists 17, four of them not observable. The 17th, the MIN of the snow remainder,
   came with `water_residual` after the first count (job 11932127). Corrected at U5, in the probe's docstring and in the pull
   request.
2. "UNASKED: none known" was not true: the design of the band fixtures had never been put to a vote (B7 asked only whether to
   make them). Vote F12. The author then searched the fixtures, the probe and the module for more choices of this kind:
   votes F13, F14 and F15. All were ratified unchanged.
3. The vote table did not show the question first asked as S2, nor GLM's dissent. Added; the scale of the gust clips, which no
   vote had covered, is vote E2.
Two remarks: the size of the bank (4,545,802 bytes, not the 4,545,815 of an earlier job), and the two open remarks of round 12.

### Round 13 (commit dd049b1f3a, the repairs above): codex, job 11939055, FIX; GLM round 8 (`reviewD_10`), FIX; texts only

codex, two sentences and two wordings, all HELD and corrected. Rule U5 said that no MAX/MIN operand of the gust formulas is negative; at
zero wind with itune 1 `0.2 (ff10m - offset)` is -2 (what matters is that none is -0.0). The seven controls of the comparison were called one-site
changes; the one named "MAX operands swapped" swaps every MAX at once (pull request, two docstrings). The first S2 question was
about sums and differences, and codex's answer to it a regularised sum. The positions in the bands are nominal. codex searched the
fixtures, scripts, tests and module for further choices without a vote and found none that matters.
GLM withdrew both dissents of vote 10 after recomputing the eight gaps. Its new points:
1. "BUG: the largest water created by the smoothing with a 600 s step is at least 3.6e-7, not 1.8e-7: the rain columns of
   `band_phytend` have no vapour, so nobody pays." Did NOT hold: snow pays. In columns 16 to 19 the recorded gaps of rain and
   snow are equal to round-off and that of `water_residual` is 0; the smoothing creates water in columns 20 to 23 only, at most 1.795e-7 kg/m2/s (gap table;
   job 11938872 on fc53c00440: "band_phytend dt 600: ... default minus hard ... max 1.795e-07").
2. NIT: U5 claimed the 17th call site as confirmed. HELD, corrected with codex's first point.

### Round 14 (commit 872f3d4eac): codex, job 11939558, FIX for one word; GLM round 9 (`reviewD_11`): SHIP

Both noted that the gaps of rain and snow compared in round 13 are equal to round-off, not exactly; codex also that the -2 belongs
to itune 1. HELD, corrected above. GLM accepts the refutation of its point on created water.

### Round 15 (commit 252b7e4a03): codex, job 11939602, FIX for one number; GLM round 10 (`reviewD_12`): SHIP

codex: "at most 1.7946e-7" is false, the value is 1.79463e-7. HELD. The author then checked every bound of this file, the pull request
and the module's docstring for rounding in the wrong direction. Five more had been rounded down and are corrected here: 1.101e-6
(relative difference of the virtual temperature), 19.3 % (relative humidity), 1.63e-3 (ICON's own created water), 1.14e-10
(removed by the last clip), 9.1e2 (numbers). "Within 0.5 % of exhaustion" did not say of what; it is the norm of the terms of the
balance (here, in the pull request and in the module's docstring; no statement of the module changed).

### Round 16 (commit 607a46b6ac): codex, job 11939679, SHIP; GLM round 11 (`reviewD_13`): SHIP

One NIT of GLM: the module's docstring gave the largest gap of the numbers as "9e2 per kg", this file "up to 9.1e2" (measured:
901.187). Settled after the second audit: the docstring and the pull request say "up to 9.1e2" too.

### Second independent audit (stage E, commit 607a46b6ac): not passed, for one job number in this file

It re-ran the verification set (jobs 11939895 to 11939904) and tried changes at five further sites of the port (11939907,
11939932), each caught by at least one test. Its points:
1. "Stage C" named job 11933025 for the committed gap table; the file is the output of job 11933418 (the log of 11933025 has no
   line with `water_residual`, that of 11933418 has 20). HELD, corrected. Compared again: the 4368 values both tables have agree to
   7e-15 relative, the new one has 254 more, all of `water_residual`.
2. `__physics_contract__["idealized_test"]` credited `test_icon_nwp_util_phys.py` with the recorded gaps, `check_grads` and the
   water closure, which are in `test_icon_nwp_util_phys_smooth.py`. HELD, both files are named now.
3. Remark: column 9 of `inversion_exact` reaches a weight gap of 1 too. HELD, corrected with the heights in "Stage C".
4. Remark: `test_water_created_beyond_icon_is_bounded` passes with a booked band 1.5 times too wide. True, said in "Stage C"; the
   test stays as it is (vote F16).
5. Remark: the NIT of round 16. Settled.
The repair changes this file and strings of the module (docstring, contract), no statement of the module, no test, no banked file.

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | band of the ART clip: sum of the two magnitudes, as `clip_q` is called in the other ICON ports (a) / Euclidean norm as in `_split` (b) | a | b, then a | a | a |
| D1 | water the clips create where nobody can pay: (a) two-sided form, bound recorded / (b) one-sided, loses instead / (c) other | c: two-sided form plus `water_residual` as an output | c | c, the same | c |
| E2 | band scale of the five gust clips `MAX(0, x)`: the plain sum of the two terms, none of which is negative for ICON's tuning values, so that the sum has no kink (a) / Euclidean norm (b) | a | a | a | a |
| F1 | under the coordinator's rule above: keep the two-sided form with `water_residual`, bound under Known limits (a) / a one-sided form that creates nothing and destroys water (b) / other (c) | a | a | a | a |

In F2 to F9: keep every number of the row (a) / change (b); measured margins in brackets.

| id | acceptance numbers and settings of the tests | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F2 | recorded gaps: rtol 1e-6, atol 1e-12, the same columns, floor 0 (RULE 5) [2.9e-15]; at least 4 band columns per switch, whose gap is exactly that of the switch's own width and 0 for the others; all switches of the band files present; of the humidity sweep only the columns inside the band | a | a | a | a |
| F3 | gradient per switch: `check_grads` order 1, both modes, eps 1e-4 of a step across the band (table `SWITCHES`), atol = rtol = 1e-5 on outputs normalised by their largest derivative [passes at 1e-6]; finite and non-zero in every band column, more than 1e-5 relative away from the hard derivative in at least 3; `swdir_s`, `rel_hum`: order 2, rtol 1e-4, 10 fixture points (`swdir` 20:30; `humidity` column 10, levels 10:20, 0-based), `rel_hum` in relative steps, 10 K and the logarithm [1e-6] | a | a | a | a |
| F4 | jit = eager rtol 1e-12, atol 1e-300, 7 files [2.8e-13]; repo helpers against `virtual_temp`, `vap_pres`: recorded largest differences to rtol 1e-5 [6.4e-8] | a | a | a | a |
| F5 | water: budget with the residual to 1e-13 of the column's turnover, 19 files and 400 random columns (seed 7, within 1 % of exhaustion, 1e-6 to 1e-3 kg/kg, payers rain / both / snow) [4.0e-16]; a residual above 1e-12 in every file [3.4e-11]; created beyond ICON between -1e-13 and the bound + 1e-13, above a tenth of the bound in more than 20 of the 400; closed to 1e-13 wherever ICON is, 3 files, at least 8 columns each [24, 25, 40; 2.2e-16] | a | a | a | a |
| F6 | booked clip alone: 20000 points -4..8 rounding errors around the joins (seeds 3, 4, 5; scales 1e-6 to 1), signs exact; slope below the upper join (1000 points, seed 6) to 4 eps [0]; at exact cancellation rtol 1e-5, terms 1e-30 to 1e-1, both precisions [1.2e-8]. Slopes in the bands: 12 columns (seed 11, payers within 0.3 %), condensates rtol 1e-9 for less than 0.49 of the band [1e-14], at least 20 elements per species, vapour in 0.02..0.98 for less than 0.45 % of the norm, rain and snow in 0.05..0.95; `check_grads` 6 columns, eps 3e-10, atol = rtol = 1e-5 [1e-7]; last clip at 0.1 to 0.6 of its band, level 10, rtol 1e-12 [3.4e-16]; no negative mass, no payer above its input | a | a | a | a |
| F7 | kink, 3 cases: derivatives at +-1e-9 of vapour's mass differ by more than 0.9 in the hard form [1.00], by less than 1e-5 in the smooth one [1.4e-7]; nobody can pay: ICON closed to 1e-14 [0], created amount rtol 1e-9 [0], at 25 points from -3 % to 3 % between -1e-14 and 1.01 of it, below 1e-14 outside 0.75 % [1.000000; 0] | a | a | a | a |
| F8 | inversion weights: 200 random columns (seed 5, noise 0.3 K), widths 0, 1 %, 50 %, atol 1e-9 against the simulation [5.6e-16], sum 1 to 1e-14 [3.3e-16], non-negative, more than 5 different indices; neutral column of 12 levels, 4000 to 20 m, 300 K: exact | a | a | a | a |
| F9 | named by codex as missing from F2 to F8: 205 of 205 arrays and 7 of 7 mutants exact, 1800 s time limit of the subprocess; the lists of settings that must raise and of schemes that take the plain path (-1, 0, 9, ART without tracers); finite gradients on 9 files, float32 on 4, `jktop` 4 in the jit test | a | a | a | a |
| F10 | ART convection on without `conv_tracer`, `conv_tracer_tend`: ValueError as in S4 (a) / leave the TypeError (b) | a | a | a | a |
| F11 | sizes of the caller's arrays: document the precondition at rule U11 (a) / check the ART arrays only (b) / check all (c) | a | a | a | a |
| F12 | band fixtures as in `fixtures.py` (`band_*`): four columns per switch at nominally 0.1, 0.33, 0.6, 0.9 of a one-sided band and at -0.8, -0.3, 0.1, 0.6 of the half width of a two-sided one, all else quiet; gusts: winds 4, 5, 9 m/s, `tcm` 2e-3; humidity: `t3` +- 0.05 K at qv 3e-3, 24 vapour values 0.0128 to 0.0140 at 290 K, Exner 0.97; tracer update: 44 columns, 6 levels, 600 s, two-moment layout with detrainment and ART, `rho` 0.8, `dz` 250 m, the switch on level index 3; inversion: the exact 128 m grid (a) / change (b) | a | b: `rain_max0`, `snow_max0` miss their bands (did not hold, below) | a | a |
| F13 | operand-order probe: NaN in 50 points of each input of `gusts`, `con_gust`, `humidity` (not `pres`) and, one per column on level index 10, in `gscp1_detrain`, `gscp3`, `art1_kstart5_partial`, `twomom_detrain_dt1` (five tendencies, qv, qc, qs, the last mass tracer, the last number tracer or, in the two cases without numbers, qv once more, both rates, one ART tracer and its tendency) (a) / change (b) | a | b: plant the last array element instead (did not hold, below) | a | a |
| F14 | stage A fixtures as banked where they went beyond V10, W12, W13: seeds 11 to 16, 21, 22, 1000 + case number, and what review rounds 1 to 6 asked for (18 tracer-update cases instead of 14, nested layouts, 0 to 2 extra tracers, asymmetric ranges, `dt_loc` = `pdtime`/4, distinct incoming corrected rates, clearly negative numbers, a 17th exact inversion column, a 5th on the float32 limit) (a) / change (b) | a | a | a | a |
| F15 | names and results: `IconNwpUtilPhysConfig`, `ICON_NWP_UTIL_PHYS_HARD_LIMIT`, `IconPhytendSetup`, `IconConvPrecip`, one `set_qn(cfg, species, q)`, `rel_hum_ifs(..., clip=False)`, `inversion_level_weights`; `tracer_add_phytend` returns `(tracer, precip, conv_tracer, water_residual)`, the last in kg/m2/s, positive = created; contract "conserves: none" (a) / change (b) | a | a | a | a |
| F16 | `test_water_created_beyond_icon_is_bounded`: leave the bound as it is, the sum over all clips, because three other tests catch the wrong band it misses, and say here how loose it is (a) / tighten it (b) | a | a | a | a |

GLM's two dissents in this batch, measured (the votes stand as cast, 2:1):
- F12: "the deficit of `rain_max0` and `snow_max0` is `rho` times smaller than the rate it is held against, so the columns sit 25 %
  off, outside the band". Did NOT hold: `ddt_tracer_pconv` is a tendency of the partial density (kg/m3/s, :622), no `rho` enters.
  The recorded gaps of these eight columns are those of columns at -0.79, -0.30, 0.10 and 0.59 of the half width: rain 1.87e-8,
  2.18e-7, 3.59e-7, 7.35e-8 kg/m2/s, snow half of that, equal to `(W/2 - |x|)^2 / (2 W)` in all seven digits compared.
- F13: "`ininact` is never the last number tracer; a swapped MAX of the last clip escapes the probe". Did NOT hold: ICON's numbers
  are `iqni .. ininact` (:771), what follows is never touched by the routine, and the swapped MAX of the last clip is
  noticed by 3 of the 4 tracer-update files (job 11938873, line 455). True: in the two cases without numbers the plant falls on qv
  a second time; the row says so now.

## Stage C: smooth default

The five width fields of the ICON ports (`IconNwpUtilPhysConfig`), all 0 = `ICON_NWP_UTIL_PHYS_HARD_LIMIT`
= ICON. Gaps: `|default - hard|` per column, `tests/atmosphere/icon_nwp_util_phys_smooth_gaps.json` (written by
`port/smooth_gaps.py`, job 11933418 on commit fe03bf1a33; it adds the entries of `water_residual` to the table of job 11933025,
whose values it repeats to 7e-15 relative). "Band" is the largest gap on the four or more band columns of that switch, "all" the
largest on the 26 stage A files that have a switch (28 without `virtual_temp`, which is not ported, and `swdir`).

| site (mo_util_phys.f90) | ICON | smooth form | width | band | all |
|---|---|---|---|---|---|
| `uadd_sso` :88 | `MAX(0, V_env - V_1)` | C1 positive part, band 1 % of `V_env + V_1` | positive_part_rel_width 0.01 | 1.5e-2 m/s | 0.24 m/s for all gust switches together (`gusts`) |
| `offset`, itune 2 :95 | `MAX(0, 6 - uadd_sso)` | same, band 1 % of `6 + uadd_sso` | positive_part_rel_width | 1.3e-3 m/s |  |
| `gust_nonlin` :103 | `MIN(2, 0.2 (ff10m - offset))` | C1 minimum, band 1 % of the mean | limiter_rel_width 0.01 | 1.8e-3 m/s |  |
| `gust_nonlin` :103 | `MAX(0, .)` | C1 positive part, band 1 % of `0.2 (ff10m + offset)` | positive_part_rel_width | 2.7e-3 m/s |  |
| `mtn_lim` :105 | `MIN(1, 2 - base/lim)` | C1 minimum | limiter_rel_width | 3.0e-2 m/s |  |
| `mtn_lim` :105 | `MAX(0, .)` | C1 positive part, band 1 % of `2 + base/lim` | positive_part_rel_width | 8.9e-2 m/s |  |
| `calc_ustar` :125 | `MAX(tcm, 5e-4)` | C1 maximum | limiter_rel_width | 1.1e-4 m/s in u*, 1.2e-3 m/s in the gust | 3.6e-4 m/s in u* |
| `nwp_con_gust` :152 | `MAX(0, V_850 - V_950)` | C1 positive part, band 1 % of the sum | positive_part_rel_width | 1.8e-2 m/s | 6.9e-2 m/s |
| `rel_hum_ifs` :324 | `IF (temp > t3)` | weight of the blend uses a C1 `MIN(T, t3)`, band +-0.05 K | temperature_width_K 0.1 | 9.0e-6 % RH | 1.6e-6 % RH |
| `rel_hum_ifs` clip :499 | `MIN(100, rh)` | C1 minimum, band +-1 % | limiter_rel_width | 0.20 % RH | 0.14 % RH |
| tracer clip :625, :628 | `MAX(0, rho q + dt tend)`, `MIN(0, .)` booked | booked part = C1 minimum with 0 over +-0.5 % of the norm of the two terms, kept part = the rest (`_split`: `neg = MIN(0, x) - (W/2 - |x|)^2 / (2 W)`; the norm has its largest term taken out, whose square then cannot underflow in float32) | positive_part_rel_width | 2.9e-7 kg/kg (qc 2e-4); vapour 1.1e-5 kg/kg (of 8e-3) | 2.7e-5 kg/kg (`twomom`), all five booked clips together |
| vapour deficit :655-656 | `MIN(0, rho q_v)`, `MAX(0, .)` | same, norm of vapour's two original terms and the clipped mass | positive_part_rel_width | 1.1e-5 kg/kg vapour, 3.8e-6 kg/m2/s rain | as above |
| rain :663-664 | `MAX(0, rain + clip)`, `MIN(0, .)` | same, norm of rate and clip | positive_part_rel_width | 3.6e-7 kg/m2/s, taken from snow | 1.5e-5 kg/m2/s; 2.9e-4 for a time step of 1 s |
| snow :665 | `MAX(0, snow + rest)` | same | positive_part_rel_width | 1.8e-7 kg/m2/s, created | 1.6e-5 kg/m2/s; 3.8e-4 for a time step of 1 s |
| ART tracers :744 | `MAX(0, c + dt tend/rho)` | C1 positive part, band 1 % of the two terms | positive_part_rel_width | 3.0e-10 kg/kg (of 1e-7) | 1.8e-9 |
| last clip, mass :761 | `MAX(0, q)` | C1 positive part, absolute band 1e-9 | presence_width 1e-9 | 1.5e-10 kg/kg | 1.5e-10 kg/kg |
| last clip, numbers :774 and bins :787 | `MAX(0, n)` | same | presence_width | 1.5e-10 per kg | as above |
| `set_qnr` :2234 (mo_2mom_mcrph_util) | `IF (qr >= 1e-20)` | C1 ramp over 1e-20 .. 1e-20 + 1e-9 kg/m3 | presence_width | 80 per kg | 68 per m3 (`set_qn`); 9.0e2 per kg where rho is small (`twomom_detrain_dt1`) |
| `set_qns` :2252 | `IF (qs >= 1e-20)` | same | presence_width | 13 per kg | 11 per m3 |
| inversion :920 | `dthetadz > lapse_lim` | C1 step above the limit, band 1 % of the sum | comparison_rel_width 0.01 | weight 0.97 | weight 1.0 |
| inversion :920 | `z > 100 + zsurf` | C1 step, band 1 % of (height above ground + 100) | comparison_rel_width | weight 0.97 |  |
| inversion :933 | `z > 3000 + zsurf` | C1 step, band 1 % of (height above ground + 3000) | comparison_rel_width | weight 0.97 |  |
| inversion :922 | `d2 > d3`, `d2 > d1` | C1 steps, band 1 % of the sum | comparison_rel_width | weight 0.97 each |  |

State-independent, ported exactly: `SELECT CASE (itune_gust_diag)`, `MERGE(fr_oce, 0, itune >= 3)`,
`MERGE(MIN(100, rh), rh, lclip)`, every scheme and layout switch of `tracer_add_phytend`, level ranges.
No switch: `swdir_s`, `rel_hum`, `set_qnc`, `set_qni`, the accumulations.
Cold end of `rel_hum_ifs` (`T < t3-23`): left as in ICON; the squared weight joins the ice curve with zero
slope, so it is C1 already (vote B4). The `SQRT` of a wind speed has a cone at zero wind; its derivative there
is taken as 0 (value unchanged, vote A10).

What the smoothing does to invariants:
- Water in `tracer_add_phytend`. RULE 0 of this repository asks for a closed budget with every clip routed to an
  explicit sink or source. ICON's routine does not do that: what vapour, rain and snow cannot pay is created silently
  (up to 1.63e-3 kg/m2/s on the fixtures with a 600 s step, job 11933393), and so is what
  the last clip adds to negative transport noise. The port RETURNS the net water its own clips create or remove as a fourth
  result, `water_residual` [ncol, kg/m2/s, positive = created]: at the hard limit, where its numbers are ICON's, that is
  ICON's silent amount; at the default it also contains what the smoothing adds or removes (next points). Water after = water before + tendencies + residual, to
  1e-13 of the terms, in every column of the 19 tracer-update files and of 400 random columns near exhaustion, at both
  widths (`test_water_budget_closes_with_the_residual`; vote D1).
- What the smooth default changes in that residual. In every split `pos + neg = x`, `neg <= MIN(0, x)`,
  `pos >= MAX(0, x)`: what a nearly exhausted tracer keeps is paid by vapour, then rain, then snow, so the default
  closes wherever ICON closes and somebody can pay (`test_water_closes_wherever_it_closes_in_icon`); rain and snow
  never gain (`test_smooth_clip_signs`). Where nobody can pay, water is created beyond ICON's own amount: at least 0, at
  most 0.125 % of the norms of the terms of EVERY clip on the way, i.e. `dz/dt` times the norms of each convective
  tracer's two terms and of vapour's as payer, summed over the levels, plus the norms of rain's and of snow's terms
  (`test_water_created_beyond_icon_is_bounded`, all columns; the first text of stage C named vapour's terms only, codex
  showed with cloud water alone that this is too small). The bound adds up every clip and is loose for a single one: a booked band
  1.5 times too wide passes that test, bands 3 and 10 times too wide fail it. What catches the factor 1.5 is the exact amount
  in `test_water_created_when_nobody_can_pay_is_bounded`, `test_slope_of_every_clip_inside_its_band` and the recorded gaps of
  `band_phytend` (second audit, jobs 11939907 and 11939932; vote F16). The creation happens only where such a balance is within
  0.5 % of zero, measured by the norm of its terms. Largest on the fixtures: 1.8e-7 kg/m2/s (`band_phytend`, 600 s) and 9.8e-3 kg/m2/s (`twomom_detrain_dt1`, 1 s step, a column that
  consumes several tracers exactly; ICON creates up to 7.2e-2 in that file).
- Why no C1 form is free of both creation and loss there. Follow one column along a path that exhausts the last payer; `W` = water left for it, `T(W)` =
  water after the clip. Non-negative output gives `T >= 0`; closing where ICON closes gives `T = W` for `W >= 0`, so
  `T(0) = 0` with slope 1 on the right, and `T >= 0` for `W < 0` makes the slope on the left <= 0: a kink. A C1 form must
  therefore create near `W = 0` (this one, 1/8 of the band), lose (a one-sided positive part, 4/27 of the band), or go
  negative; booking the excess elsewhere in the column moves the kink there or replaces ICON's own creation. Confirmed
  by codex (stage D, round 1) and GLM (round 2: a one-sided form exists that creates nothing, but it destroys up to
  4/27 of the band). Creating and losing break the same rule; all three votes keep the two-sided form, whose clips never
  let rain or snow gain, and return the amount (D1).
- First version (until commit ddd95e2c99, vote B1 one-sided): with only vapour's own tendency at work the first split
  recombined exactly and the second one, whose band had shrunk to the result, was a hard clip. Found by codex.
- The later clips of transport noise (mass tracers without convective tendency, numbers, bins) remove at most
  1.5e-10 kg/kg (or 1.5e-10 per kg) from values between 0 and 1e-9; for the mass tracers `water_residual` contains it
  (negative, per column up to 1.14e-10 kg/m2/s on the fixtures with a 600 s step and 3.6e-8 with the 1 s step, job
  11933393). Numbers and ART tracers are not water. Of the
  132 spectral bins 99 (water, snow, graupel) are size distributions of the same water, ICON recomputes qc and qr from them
  (mo_sbm_main.f90:831-867), and 33 are condensation nuclei; ICON clips them separately, and what that creates in the
  bins is not in the residual.
- Energy: moving clipped cloud water, rain or snow into vapour changes no temperature, in ICON and here. ICON hands this
  routine no temperature; the latent heat of the clipped mass is therefore not booked anywhere (OPEN 6).
- ICON accumulates the UNcorrected convective rates (:800-812): accumulated precipitation is larger than what the
  corrected rates deliver by the water taken from rain and snow (OPEN 6).
- No tracer or rate becomes negative, and no gust with ICON's (positive) tuning values.
- `inversion_level_weights`: a gradient that exceeds the limit or its neighbour by next to nothing gets a weight near 0
  where ICON's strict comparison decides fully, so the weight gap reaches 1, to within 7e-9, in such columns: `inversion_exact`,
  0-based columns 4 and 5 (the temperature step of the neighbouring layer 2^-30 K smaller) and 9 (the limit exceeded by 2^-20
  of itself). A height just above its limit does the same: 0.9992 for a level 1 m above the 3000 m limit (`inversion_exact`
  columns 7 and 16, `inversion_f32edge` column 2). At exact equality both forms say no and there is no gap. This is the nature of an index and has no smaller smooth form.

## Choices

VOTED: every row of the vote tables above (V1-V11, W1-W14, X1-X3, A1-A10, B1-B7, T1, S1-S6, D1, E1, E2, F1-F16). Most numbers of
F2 to F9 were in the tests, and the choices of E2 and F12 to F15 in the module, the fixtures and the probe, before they were
voted on; the votes ratified them unchanged. Prescribed by the house rules
(CLAUDE.md RULE 5, port brief): the gap tolerances, the relative width 0.01, `check_grads` at the default. UNASKED: none
known.

## OPEN FOR COORDINATOR (not decided here)

1. `apply_ls_forc_nudge_qv` (src/atm_phy_les/mo_ls_forcing.f90:1373-1432): `tracer_add_phytend`
   calls it when `is_ls_forcing` (single-column / LES large-scale forcing with humidity nudging,
   default .FALSE.). It is in another file, outside this scheme. The oracle compiles the conditional call, but
   `is_ls_forcing` stays .FALSE. and the called routine is a stub that aborts, so it never runs. Leaving it out is
   a scope decision.
2. The `-fdefault-real-8` control is bitwise everywhere EXCEPT at two default-REAL sites of the
   Fortran (U1 `lapse_lim`, U2 the `1e-10` of `set_qni`), where it must and does differ. The port
   matches ICON as built (float32 values at those two sites). If the promoted behaviour were
   wanted instead, that would be a difference from ICON.
3. `inversion_height_index` returns integer level indices selected by comparisons on traced state. Vote B5
   (3:0): the integer routine stays as ICON has it, and `inversion_level_weights` gives the differentiable
   form (weights per level, one-hot at ICON's index for width 0). Whether `icon_cloud_cover` should one day
   take weights instead of `kcinv` is a wiring decision. The JSON row says differentiable false for the
   integers and names the weights (vote S6).
4. `tracer_add_phytend` is the routine whose clip the coordinator note keeps out of every host fixer. ICON's clip
   creates water when vapour, rain and snow cannot pay; the port returns the amount (`water_residual`). A lane that ever
   uses the routine has to book it (see "Stage C"). The question about a creation-free smooth form is answered in vote F1.
5. V8.2 / V8.3: GLM accepted replacing `virtual_temp` and `vap_pres` by the repo helpers only if the measured
   difference is exactly zero. Measured: 2.9e-4 K and 3.5e-5 relative, from `R_d` 287.05 against ICON's 287.04.
   The brief's rule and the 2:1 vote stand: replaced.
6. Two more properties of ICON's routine that a coupled budget would have to handle: no latent heat for the water the
   clip moves between species, and accumulated convective precipitation from the uncorrected rates.
7. `nwp_con_gust` also exists on branch `feat/icon2-nwp_slowphys_interface_postproc`; the coordinator decided that the
   copy in this branch stays.

## HANDOFF

Stages A to D are complete. Two independent audits (stage E, commits fc53c00440 and 607a46b6ac) found errors in the records only; they
are closed ("Stage D", the two audit sections). Next: the audit's look at this repair, then the coordinator merges. The final
verdicts, with the commit they were given on, are in `icon_port_jobs/scope2/nwp_util_phys/verdicts.txt`; a commit cannot name its own review.

- Branch `feat/icon2-nwp_util_phys`, pushed. Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_util_phys_edit`,
  job tree `..._job`, oracle build output `/burg-archive/glab/users/pg2328/_icon2_build/nwp_util_phys/out/<job id>/`,
  logs, prompts and answers `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_util_phys/` (`jobids.txt`
  lists every job; `submit.sh <label> "<command>" ...` pushes, moves the job tree and submits).
- Files: the module `packages/atmosphere/legoesm/atmosphere/physics/icon_nwp_util_phys.py`, its registration in
  `param_collector.SPEC_MODULES`, `port/compare_port.py`, `port/smooth_gaps.py`, `port/probe_operand_order.py`, `tests/atmosphere/
  test_icon_nwp_util_phys.py`, `test_icon_nwp_util_phys_smooth.py`, `icon_nwp_util_phys_smooth_gaps.json`, the
  oracle harness and `banked/`, `docs/icon_port/schemes/nwp_util_phys.json`.
- Run the oracle: `sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<full sha>
  scripts/cluster/icon_physics/build_run_nwp_util_phys_oracle.sbatch` (about 15 s); look for the last `RESULT
  compare BITWISE on every array of 33 files` and `ORACLE_JOB_DONE` (job 11933934 on commit e955af38d6: a fresh
  build gives the 33 banked files bit for bit).
- Port against oracle: `compare_port.py <banked>` with the flags in its docstring, `--jit`, `--mutants`,
  `--sites`, `--shipped`; `probe_operand_order.py <liboracle.so>` for the operand order with NaN inputs. New gap table after any
  change of a smooth form: `smooth_gaps.py <banked> <out.json>`.
- Proof (`verify.sh` in the log directory submits the whole set, `verdicts.txt` lists the jobs of the final commit):
  - port against ICON: 205 of 205 arrays bitwise, eager and jit; 7 of 7 mutants of the comparison;
  - both test files pass, also with numpy's AVX-512 loops off (`../nocpu.sbatch`); tree mutants, one edited site each, all caught by the test named for them: 19 of the booked
    clip, the last clip and the residual (11933986, script `mutants4.py`); stage C: 14 other sites (11932633) and the
    gradient path of `rel_hum` (11932863);
  - contracts, param specs, inline coefficients, private imports, dispatch, strict validation 865 passed; constants 7315
    passed; saturation and formula re-implementation 7339 passed, 1 failed; reachability, collector, undefined names 42
    passed, 3 failed, 1 skipped (import boundaries: import-linter is not installed here).
  The 4 failures (`test_no_canonical_formula_reimpl[exner_potential_temperature]` and
  `test_spec_modules_matches_gate_annotated_set`, `test_seeded_values_recover_defaults`,
  `test_as_dict_respects_declared_finite_bounds` of `test_param_collector.py`) are the same 4 on the branch's base
  commit 5aee8e3658 (11932840): the first fails on main too, the three collector failures come from the branch's old base and
  are fixed on newer main (fce314a316). This module is annotated and registered, so it adds nothing to the drift.
- The module as shipped (JAX's `exp` / `log`, no XLA flags): `compare_port.py --shipped`, `--jit` (11937695, "Stage B").
- OPEN FOR COORDINATOR: items 1-7 above.
