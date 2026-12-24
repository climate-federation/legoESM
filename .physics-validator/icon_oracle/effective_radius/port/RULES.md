# ICON NWP effective radius port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `atm_phy_schemes/mo_reff_main.f90`
(`init_reff_calc`, `one_mom_reff_coefficients`, `two_mom_reff_coefficients_for_gscp3`,
`reff_coeff_monodisperse_spherical`, `mapping_indices`, `mapping_indices_gscp3`,
`calculate_ncn`, `one_mom_calculate_ncn`, `calculate_reff`, `combine_reff`, `set_max_reff`),
`mo_reff_types.f90`, and for the ice number `mo_cpl_aerosol_microphys.f90`
(`ice_nucleation_cooper` / `_demott`, `ncn_from_tau_aerosol_speccnconst_dust`); one-moment
parameters from `microphysics_1mom_init` (gscp modules). Shims (vote E5, `../shims/`):
`mo_atm_phy_nwp_config` (`zcldlim = 1e-8`), `mo_parallel_config` (`nproma`, unused),
`mo_2mom_mcrph_driver` (`two_mom_reff_coefficients` calls `finish`; never reached, microph_param
4-9 not ported). gfortran 8.5.0 `-O0 -ffp-contract=off -ffree-line-length-none`, WITHOUT
`-fdefault-real-8` (ICON's gcc configs do not pass it, vote F1), plus a `--coverage` build
(bitwise equal) and a `-fdefault-real-8` control (differs only through the single-precision
literals). Wrapper `../oracle_wrapper.f90`; build and gates
`scripts/cluster/icon_physics/build_run_reff_oracle.sbatch`.
Port: `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_effective_radius.py`.
Bitwise configuration: x64, glibc `exp` / `log` / `pow` via the `_exp` / `_log` / `_pow` hooks,
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules

The graupel ports' tables (`../../graupel_1mom/port/RULES.md` R1-R16,
`../../aes_muphys/port/RULES.md` A1-A6) and the cloud-cover rules C8-C10
(`../../cloud_cover/port/RULES.md`) apply, with:

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| E-R1 | unsuffixed real literal (`1.0e-8`, `5e-5`, `1E-6`, dust `pi`, `ln 2`) | ICON build, no `-fdefault-real-8` | `float(np.float32(lit))` (vote F1). Evidence: the real8 control differs exactly in the fixtures that read them (d101_qi, x_qi_101_rlimits, x_qi_demott_tegen, x_qr_dsd2); mutant `qcrit` fails |
| E-R2 | `GAMMA`, real `**` in the static coefficient init | runtime libm call at -O0 | glibc `tgamma` / `pow` via ctypes on the host (vote E9) |
| E-R3 | `r_dust**3` of a PARAMETER | compile-time fold (MPFR) | `Fraction(x)**3` rounded once |
| E-R4 | `mapping_indices*` index lists | `n_ind(k)`, `indices(ic,k)` over `is:ie`, `k_start:k_end` | 0/1 weight (bool at the hard limit) over the same range (vote E7) |
| E-R5 | `ncn = 0.0` whole array, then mapped cells | calculate_ncn | `where(weight, value, 0)` |
| E-R6 | unmapped cells of `reff` untouched | calculate_reff | `where(weight, new, reff_in)` |
| E-R7 | `isnow_n0temp` (PARAMETER 2), `lsuper_coolw` (local `.true.`, never set) | compile-time constants | only the reachable branch ported (vote E4); the others UNREACHABLE |
| E-R8 | `return_fct = .FALSE.` / `finish` | static options and field presence | `ValueError` at init or call (votes E6, F4); e_* fixtures check port raises exactly where ICON fails |
| E-R9 | unset `reff_coeff(3:4)`, `ncn_coeff`, `ncn_param_incloud` | options that never set them | pinned to 0 in wrapper and port (vote E10); never read on the supported paths (bitwise coef readback) |
| E-R10 | `LOG` / divisions of traced inputs | unmapped cells may hold 0 | `sw.safe` (identity at the hard limit) so the unselected branch gives no NaN gradient |

## Evidence

- Hard limit vs oracle: 55 fixtures (18 ICON-driver init_reff_calc calls for icalc_reff 1, 2, 3, 101;
  26 option variants incl. a column / level sub-range; 7 `return_fct = .FALSE.` cases; combine_reff
  and set_max_reff on two ranges each) ALL BITWISE incl. the static coefficients and options read
  back from `t_reff_calc`; the e_* cases raise exactly where ICON fails. Jobs 11794065, 11794115
  (banked, head c80415fac2). Oracle vs coverage build 316/316 arrays bitwise; real8 control
  308/316 (c_full: the qcrit tie; d101_qi, x_qi_101_rlimits, x_qr_dsd2: the 1e-8 eps;
  x_qi_demott_tegen: dust pi / ln 2), as E-R1 predicts.
- Mutant controls (job 11794115): `qcrit` (5e-5 as double) and `pow` (x**y as exp(y log x)) NOT
  bitwise, rc 4. An `eps` mutant was considered and dropped (vote H2).
- Coverage (gcov -b -c, `../banked/coverage.txt`, job 11794115): every computational line of
  `mo_reff_main.f90` executed except the UNREACHABLE ones of E-R7 (:331 `znimax = 150e3`,
  :392-396 `isnow_n0temp = 1`, :424 constant n0) and the message / error-text lines. UNCOVERED
  arms: `CASE DEFAULT` / `finish` arms of the option SELECTs (:120, :136, :181, :324; the port
  raises), the PRESENT/ASSOCIATED tests of absent optionals, and `lsuper_coolw` false (:328).
  In `mo_cpl_aerosol_microphys.f90` only `ice_nucleation_cooper`, `_demott` and
  `ncn_from_tau_aerosol_speccnconst_dust` are ported and executed; the rest of the module
  (aerosol-microphysics coupling) is out of scope. The dust profile's `z > z0` arm is
  unreachable with ICON's `z_ifc` ordering (`z < hhl <= z0`), so UNCOVERED by construction.

## KNOWN DIFFERENCES

1. RULE 5 smooth default vs hard limit, per fixture column, stored in
   `tests/atmosphere/microphysics/unit/icon_effective_radius_smooth_gaps.json`.
   Gap = max over output arrays (reff, ncn; combine: q1, reff1, clc; set_max: q, reff) of
   max |soft - hard| / max |hard| over the fixture. Largest per field (job 11794115; the cell
   printed by `smooth_gaps.py`): presence 0.82 (`x_gscp3_gs0_noqtot` ncn: q = 1.027e-8 is
   0.27e-9 above the gscp3 floor 1e-8, inside the 1e-9 band; ncn 1.65e6 vs 9.52e6);
   comparison 0.82 (`c_full` / `c_part` q1: constructed reff2 = 1.004e-5 inside the band of
   `reff_2 > 1e-5`; merged q 2.0e-4 vs 1.1e-3), 0.13 on the gscp3 `q vs 0.5 qtot` split;
   limiter 1.4e-3 (reff at the r_max clamp); temperature 1.0e-4 (snow at T = t0);
   positive part 0 (unused, vote H5). All fields: 78 columns with a gap, max 0.82. The
   fixtures put cells inside every band on purpose; the size on real ICON input is not
   measured. Strict tests (`>`) are exactly ICON's at a tie (band on the far side, rules C8-C10);
   the strict absence `q < 1e-6` (grid_scope 2 mapping) is 1 at an exact tie (ICON 0), rule C9.
   Hard limit recovered by `ICON_REFF_HARD_LIMIT` (all five width fields 0).
2. Wiring (`CloudConfig.r_eff_scheme = "icon_nwp"`, `--cloud-r-eff-scheme icon_nwp`, deck
   `config/amip/amip_production_icon_reff.yaml`; default `"repo"` unchanged; votes WR1-WR10):
   ICON's `icalc_reff` 1/2 recipe for cloud water and ice on the radiative condensate and cloud
   fraction `compute_cloud_properties` builds, plus `set_max_reff` on the radiative paths. vs
   ICON's driver: rain, snow and graupel are NOT combined into the radiative phases (ICON
   `icpl_rad_reff = 1` does; no rain / graupel input there); cells with total q <= 1e-6 keep the
   repo radius (ICON: 0, clamped by its optics); the number is the lane's droplet number (ICON:
   `acdnc`) with ICON's clc scaling only for an in-cloud number, else ICON's constant
   `cloud_num`. `icalc_reff` 101 (RRTM) and 3 (gscp3) are ported but not wired (101 needs land /
   glacier fractions, WR10).
   Ice radius restated in the optics' bulk-density convention (WR14) so the RRTMGP table reads
   ICON's solid-ice diameter; the optics TABLE is the repo's, not ICON's ecRad Fu-IFS, and
   ICON's ecRad-interface clamp of re_ice to [5, 99] um is not ported (the table's own range
   clip applies). ICON's Fu ice radius stops at 38.35 um (its x_max), so the 99 um ice cap
   never binds; the liquid 30 um cap binds for few droplets (test: 5e6 /m3).
   Inside the 1e-9 presence band the blended factor does not keep q / reff exactly (hard
   form exact). Not wired, so not changed: the dust profile's zero denominator at an
   interface of exactly 12 km (ICON divides there too), combine / set_max `k_end` (ICON's
   driver passes the bottom level).

## Votes (2026-12-16; author / GLM glm-5.4 / codex low effort; files in
`/burg/glab/users/pg2328/_icon_oracle_build/reff_votes/`)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | new module `microphysics/icon_effective_radius.py` | A | A | A | A |
| E2 | reuse `icon_graupel_coefficients`, add `zami`, `zbms`, `cloud_num` keys | A | A | A | A |
| E3 | microph_param 4-9 raise (two-moment coefficients not ported) | A | A | A | A |
| E4 | snow n0: only `isnow_n0temp = 2` | A | A | A | A |
| E5 | three shim modules, rest compiled from ICON | A | A | A | A |
| E6 | `return_fct = .FALSE.` paths raise ValueError | A | A | A | A |
| E7 | one function per ICON routine, weights instead of index lists | A | A | A | A |
| E8 | smooth classes: presence / comparison / limiter as listed in the module docstring | A | A | A | A |
| E9 | glibc tgamma / pow for the static coefficients | A | A | A | A |
| E10 | pin unset coefficients to 0 | A | A | A | A |
| F1 | primary oracle without `-fdefault-real-8`; float32-rounded literals | A | A | A | A |
| F2 | `_poly_n0s` made public `poly_n0s` | A | A | A | A |
| F3 | snow temperature clamp on `temperature_width_K` (as graupel) | A | A | A | A |
| F4 | accept microph_param 1, 2, 3, 100, 101; others raise | A | A | A | A |
| F5 | `IconReffConfig` = the five widths; coefficients from `IconGraupelConfig` | A | A | A | A |
| F6 | synthetic 32 x 14 fixtures: driver calls + one variant per option + ties + sub-range | A | A | A | A |
| H1 | fixture reff starts at 0 (ICON driver's "Clean values") | A | A | A | A |
| H2 | mutants `qcrit` and `pow` | A | A | A | A |
| H3 | fixture cells inside the combine / set_max bands | A | A | A | A |
| H4 | gradient tests also on combine_reff and set_max_reff | A | A | A | A |
| H5 | keep the unused `positive_part_rel_width` field; zero-gap assert | A | A | A | A |
| WR1 | `CloudConfig.r_eff_scheme` in compute_cloud_properties + ExperimentConfig / CLI / validate_strict plumbing | A | A | A | A |
| WR2 | droplet number = lane's n_cloud (ICON acdnc branch) else constant cloud_num; no double clc scaling | A | A | A | A |
| WR3 | q / qtot / clc from the radiative condensate and cloud fraction (grid_scope 0 reads only the total) | A | A | A | A |
| WR4 | rain / snow / graupel combination not wired (KNOWN DIFFERENCE) | A | A | A | A |
| WR5 | set_max_reff on radius AND radiative water path | A | A | A | A |
| WR6 | smooth default; `icon_reff_hard_limit` selects ICON's hard form | A | A | A | A |
| WR7 | committed arm deck + test that the option equals the direct port call | A | A | A | A |
| WR8 | available on every lane running compute_cloud_properties; nothing selects it by default | A | A | A | A |
| WR9 | uncomputed cells (q <= 1e-6) keep the repo radius | A | A | A | A |
| WR10 | `icon_rrtm` (101) not offered (needs land / glacier fractions) | A | A | A | A |
| WR11 | wiring input guards stay hard: `max(T, 1)` for rho, `max(q, 0)`, `clip(clc, 0, 1)` (as the surrounding repo code; the q kinks sit where ICON's presence weight is ~0; the clc clip is live at clc = 1 in fully cloudy cells, where ICON's in-cloud number scaling reads clc: one-sided derivative there, codex review 2) | A | A | B (smooth: clip kink at cf = 1) | A |
| WR12 | gradient test (presence_width, combine): the largest-gap column holds a cell at the qcrit tie inside the 1e-9 band, where the smooth form is only C1; single-eps `check_grads` (eps 1e-7, rtol 1e-3) misses by 2.4e-3 rel (O(eps) truncation, job 11794517). Kept: the FD-step sweep of the JVP (error <= 1e-2 and falling >= 5x per decade), the VJP checked as its transpose, finite-gradient and derivative-carried asserts; only `check_grads` skipped there | A | A | A | A |
| WR13 | CMIP clwvi / clivi feed pins `r_eff_scheme = "repo"` with its other radiative factors (published path = mass, not ICON's capped radiative water); test at the cap, mutant job 11794823 | A | A | A | A |
| WR14 | ICON's Fu ice radius is solid-ice (rhoi 917, mo_reff_main:163/499) and goes to ecRad unchanged; the repo's RRTMGP table is read at 2 r rho_cloud_ice / rho_ice: restate ICON's radius as r_ICON rho_ice / rho_cloud_ice before it is blended with the repo radius (`icon_nwp_cloud_reff(ice_radius_factor=)`; uncomputed cells keep the repo radius exactly, codex review 2); B pass unchanged (45 % small at 500); C convention flag through the optics (codex review 1 finding) | A | A | (finding) | A |
| WR15 | droplet number into ICON = the number after the repo's `n <= 1` 'unspecified' sentinel -> `Nc_default` resolution (what the repo radii read); B the raw lane number (codex review 1) | A | A | B (finding) | A |

WR2 as implemented: ICON's `ncn_param_incloud` multiplies an IN-CLOUD number by clc to make it
grid-mean (q is grid-mean); the vote text described the guard the other way round. Applied for
an in-cloud lane number and for `cloud_num`, skipped for a grid-mean tracer (GLM confirmed in
vote 5). WR3: with `grid_scope = 0` and a total present ICON reads only the total, so no
separate tracer is passed.

## Review record

(pending)

## Review record

- Round 1 (head d16a5ec1e4): GLM FIX: CMIP mass-path feed carried the cap factor (fixed, WR13),
  units in the driver docstring; n_cloud units, the per-phase `ncn3d` and 0/0 concerns checked
  and refuted (n_cloud is 1/m3; the code tests `calc is liq`; calculate_reff divides by
  ncn + eps). Codex FIX: ice radius convention (WR14, fixed), sentinel number (WR15, kept),
  VJP not checked against the swept JVP (added: <ct, J v> = <J^T ct, v>), the FD criterion
  wording (corrected: >= 5x per decade, not second order), band / unwired items recorded
  above. Not changed: compare_port's negative-fixture stage check (MEDIUM, harness).
  The option test had never run green: it asserted a capped ice cell that cannot exist (fixed).
- Round 2 (head 614f9178c2): GLM SHIP. Codex FIX: the WR14 factor also scaled the repo
  fallback radius (fixed: applied to ICON's radius before the blend; test asserts uncomputed
  cells keep the repo radius exactly), WR11 live clc = 1 kink (recorded). Not changed: a
  test through the RRTMGP lookup itself (the conversion there is existing repo code).
  `cloud_r_eff_scheme` classified EXPECTED_VALIDATED in the validate_strict coverage ratchet.
- Round 3 (head 2f9323fd22): GLM SHIP. Codex: `fac == 1.0` was a Python test on a value
  that traces when `rho_cloud_ice` is tuned (fixed: unconditional multiply; jit + grad test
  through the option). Deferred: an interior-weight blend check at a non-default ice density
  (no fixture ice cell sits inside the presence band) and a test through the RRTMGP lookup.
- Round 4 (head f344149b98, review of the fix diff 2f9323fd22..f344149b98): **codex SHIP**
  (log /burg/glab/users/pg2328/_icon_oracle_build/reff_review/codex_r4_out.txt), **GLM SHIP** (MCP reply transcribed to /burg/glab/users/pg2328/_icon_oracle_build/glm_final_review_866f1b9ef7_f344149b98.txt; GLM's
  earlier SHIPs at 614f9178c2 and 2f9323fd22). Tests at f344149b98: 671 passed (job
  11795124). Later commits change only this record.
