# ICON aerosol / cloud-droplet-number coupling — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_aerosol_cloud_number_coupling`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, `src/atm_phy_schemes/mo_cpl_aerosol_microphys.f90` (1735 lines,
sha256 5923c0bc...8c5bde, 20 routines). What it does: turns aerosol into the cloud droplet number used by
microphysics, convection, cloud cover and effective radius. Aerosol number comes either from the four Tegen
550 nm optical depths with an assumed vertical profile, or from 11 CAMS mixing ratios; the activated number
comes from a Segal & Khain (2006) table (log-linear in aerosol number, linear in updraft, mode radius and
width); a 2-D `cloud_num` and a 3-D profile with a stratocumulus factor follow. The file also holds the ice
nuclei number after Cooper and DeMott and a dust preparation for ICON-ART.

Status: stages A to C done, stage D (review by codex and GLM, then the pull request): see HANDOFF. Compiled
oracle and fixtures (A); JAX port, bitwise at the hard limit (B); smooth differentiable default with recorded gaps
and gradient tests (C). Two existing files change: `packages/ml/legoesm/training/param_collector.py` (one line, the
registration of the new module) and `icon_effective_radius.py` (six private names made public, no value and no
expression changed, votes D1, D2). Nothing calls the port: standalone kernels, no wiring.

## Scope: the routine table

`docs/icon_port/schemes/nwp_aerosol_cloud_number_coupling.json` has one row per routine; its flags say what the
tests of this branch prove.

| decision | routines |
|---|---|
| ported here, 12 | `nccn_lookupcreate_segalkhain_4D` (:217), `nccn_lookupcreate_segalkhain_2D` (:653), `interpol_nccn_segalkhain_4D` (:711), `interpol_nccn_segalkhain_2D` (:769), `specccn_segalkhain_cams` (:1059), `specccn_segalkhain_simple` (:1191), `ncn_from_tau_aerosol_speccnconst` (:1333), `calc_cdnc_from_cloud_num` (:1682), and the four thin dispatchers `init_cloud_num_cdnc` (:90), `update_cloud_num` (:144), `calc_cloud_num_cdnc` (:178), `lookupcreate_segalkhain` (:701) (vote A1i) |
| already ported, not ported again, 3 | `ice_nucleation_cooper` (:1553), `ice_nucleation_demott` (:1583), `ncn_from_tau_aerosol_speccnconst_dust` (:1455): they are the `icon_<routine>` functions of `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_effective_radius.py` (private there until vote D2), bitwise there against this module built with gfortran 8.5 (`../effective_radius/port/RULES.md`); that oracle exercises them only through `mo_reff_main`. In ICON they are also called from `mo_nwp_gscp_interface.f90:350-410`. This oracle adds direct gfortran 10.2 calls of the three (vote A1iii), and `port/compare_port.py` finds the existing functions bitwise equal to them at the hard limit (votes B12, D2) |
| not applicable, dead code, 4 | `specccn_segalkhain` (:816) with its CONTAINed `height_profile_simple` (:1028) and `height_profile` (:1038), and `ncn_from_tau_aerosol` (:1224). `specccn_segalkhain` and `ncn_from_tau_aerosol` have no caller anywhere in `src/` at the pinned commit (grep of the names over `src/` and of every `CALL` inside the module); `height_profile_simple` is called only from inside the dead `specccn_segalkhain` (:928-1005), `height_profile` from nowhere. Same convention as the inventory rows "N/A dead code (RV2)". No fixtures (vote A1iv) |
| not applicable, ICON-ART only, 1 | `aerosol_prepare_inas_dust` (:1620): called only inside `#ifndef _OPENACC / #ifdef __ICON_ART` for `icpl_aero_ice == 3` with ICON-ART dust tracers (`mo_nwp_gscp_interface.f90:367-383`); the repository's cloudice2mom port has no external-dust arm. The coordinator confirmed "not applicable" on 2026-12-24; the oracle banks fixtures for it so a later port needs no new oracle (vote A1v) |

Facts about reachability in ICON, read from the callers (they matter for wiring, which is not part of this work):
- `lookupcreate_segalkhain` runs once if `icpl_aero_gscp > 0` or `icpl_aero_conv > 0` (`mo_nwp_phy_init.f90:984-985`).
- `init_cloud_num_cdnc` is called from `mo_nwp_phy_init.f90:2125-2133` only when `icpl_aero_gscp` is 1 or 2 or
  `icpl_aero_conv == 1`, so its constant arm (`get_cloud_number`, 200e6) is not reached from there.
- `calc_cloud_num_cdnc` has one call site, gated on `icpl_aero_gscp == 2` (`mo_nh_interface_nwp.f90:1011-1026`),
  so its `icpl_aero_gscp == 1` arm is not reached from there. `calc_cdnc_from_cloud_num` is called directly
  at `mo_nh_interface_nwp.f90:1725` and `mo_nwp_aerosol.f90:532`.
- The land / lake floor `MAX(175.e6, cloud_num)` and the month interpolation of the Tegen optical depths are
  in the callers (`mo_nwp_phy_init.f90:2096-2138`, `mo_nh_interface_nwp.f90:1718-1721`), not in this file.

## The oracle

Harness (this directory): `oracle_wrapper.f90` (BIND(C) entries that only forward to ICON's routines or copy
module data out; its DO loops call ICON's scalar routines once per element; no arithmetic), `oracle.py`
(ctypes; copies in, checks that INTENT(IN) arrays are unchanged and that every array has the shape the
routine declares), `fixtures.py` (seeded inputs), `run_oracle.py` (`fixtures`, `compare`, `coverage`), job
file `scripts/cluster/icon_physics/build_run_aerosol_cloud_number_oracle.sbatch`.

What is compiled (gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28):
- ICON's own files, unmodified: `mo_kind`, `mo_impl_constants` (for `n_camsaermr = 11`), and the whole
  one-moment microphysics chain up to `microphysics_1mom_schemes` (for `get_cloud_number`); `mo_exception`
  and `mo_fortran_tools` from fortran-support f15d8eb5 built by cmake; `mo_math_constants` from iconmath
  a66ba16b. No shim (vote A3; the chain compiled with gfortran 10.2 at the first attempt).
- The scheme module: ICON's file with blank line 21 replaced by ONE statement `PUBLIC :: lookupt_2D,
  lookupt_4D, ltab4D, ltab2D, nccn_lookupcreate_segalkhain_4D, nccn_lookupcreate_segalkhain_2D,
  interpol_nccn_segalkhain_4D, interpol_nccn_segalkhain_2D, ice_nucleation_cooper, ice_nucleation_demott`
  (vote A2: the tables and the lookup routines are PRIVATE). The job checks the file sha256, that line 21 was
  blank, and that every other line is identical. Replacing the blank line instead of adding a line keeps
  ICON's line numbers in the coverage listing.

The numbers in this section are those of stage A (43 calls). Stage C appended nine calls (vote C1, see
"Fixture design"): job 11932049 (commit d69b781857, `oracle_11932049.log`; its last gate failed, as it must, because the bank did not hold the new calls yet) wrote the 52-call bank, in which
the 43 older `.npz` files and the four listings came out byte-identical to the banked ones, and job 11932059
(node g064, commit 1621bcb8df) reproduced the new bank with every gate passing: 106/106 output arrays equal for
cov, r8k and the bank; r8 differs in exactly the 25 arrays tagged beforehand; 0 of 4 listings differ.

Four builds and what the job requires of them. The first bank came from job 11922632 (node g006, commit
49e378efcb); the quoted lines are from `icon_port_jobs/scope2/nwp_aerosol_cloud_number_coupling/oracle_11922632.log`.
Jobs 11922643 (node g064, e1989ad5ba), 11922676 (g006, c38e01fdc0), 11922700 (g064, 4b0f907ed8) and 11922710
(g064, 74b91e9c8f, the last commit that changes harness code) printed the same four lines and found their
fresh outputs equal to the bank: `RESULT compare fix_oracle vs fixtures: 94/94 output arrays bitwise equal ->
BITWISE` (`oracle_11922710.log`). The first submission, job 11922630, stopped at its own literal-count gate
before building (GNU diff folded an unchanged blank line into a hunk and gave 49 lines for 48 edits; the
count is done line by line since).

| build | flags / source | gate | result |
|---|---|---|---|
| oracle | `-O0 -ffp-contract=off` | 43 calls banked, all outputs finite | `43 calls banked, 543120 bytes; non-finite or bad outputs in: none` |
| cov | + `--coverage` | bitwise equal to oracle | `fix_oracle vs fix_cov: 94/94 output arrays bitwise equal -> BITWISE` |
| r8 | + `-fdefault-real-8` | the arrays that differ must be exactly the outputs tagged `sp` in `fixtures.py` | `72/94 output arrays bitwise equal; arrays that differ: 22, arrays tagged single-precision literal: 22 -> SP SET MATCHES` |
| r8k | r8 flags on a copy in which 48 literal lines carry an explicit kind 4 (`banked/literals_r8k.txt`) | bitwise equal to oracle | `fix_oracle vs fix_r8k: 94/94 output arrays bitwise equal -> BITWISE` |

Why two `-fdefault-real-8` controls (vote A4). This module has unsuffixed real literals, which are single
precision in ICON's build and become double under `-fdefault-real-8`. So the plain control is not bitwise
equal: it differs in 22 of 94 arrays by at most 6.5e-8 relative, and those 22 are exactly the arrays
predicted in advance (the outputs that such a literal reaches; an inexact literal need not change an output,
see below). The r8k control gives 48 literal lines an explicit single kind and is bitwise equal on all 94
arrays.
Together: for the banked calls, pinning the 48 lines of `banked/literals_r8k.txt` removes every effect of
the default real kind, so on those inputs no other literal's precision matters. The list is sufficient, not
minimal (the five `sulfrac = 1.0` lines are exact in both kinds, and most `r2` values are clipped to the
table range before use), and it says nothing about code or inputs the fixtures do not execute (codex and GLM,
review round 1). The job checks that the edit touches exactly the listed lines, that each edited line has
one of the four expected forms (`name(j) = <number>_4`, `lsigs(j) = LOG10(<number>_4)`, the `pi` and the
`z1oe_rho` lines) and that removing its single `_4` gives back the original line. Planted on the sources of
job 11922676 and rejected: a `_4` in the comment of line 1097, `sulfrac_4(4)`, `sulfrac(1_4) = 1.0`.

The job also checks that its gates can fail: the plain bitwise comparison must reject the r8 build and the
literal-set gate must reject the r8k build, each with its verdict line (a crash does not count); and it
compares the fresh outputs with `banked/fixtures` (case list, `meta.json` as text, key sets, inputs, shapes,
dtypes, bytes) and the four banked listings byte for byte with the fresh ones. A commit without banked fixtures fails unless
`FIRST_BANK=1`. `run_oracle.py compare` was shown to reject seven planted changes of a copy of the bank
(one output moved by 1 ulp, an output stored as float32, `+0.0` replaced by `-0.0`, a changed input, an
extra key, an edited `meta.json`, a missing file): each returned 1 with its verdict line.

Instrument check (printed by `run_oracle.py fixtures`, not a gate): on the 1200 non-zero nodes of the 4-D
table the compiled interpolation returns MIN(table value, N_CN) to 6.33e-15 relative, the 120 zero nodes
return exactly 0, and the default 2-D table equals the 4-D slice at (r2, lsigs) = (0.03, 0.3) to 3.26e-15.
This shows the wrapper passes r2, lsigs, N_CN and w in the right order.

Banked (`banked/`, 631,194 bytes in total): `fixtures/*.npz` (52 files; `in_*` = every argument as passed,
`out_*` = every INOUT buffer read back) with `fixtures/meta.json`, `manifest.txt` (ICON and library commits,
compiler, flags, glibc, CPU, sha256 of the four libraries, of the harness files and of every fixture),
`coverage.txt`, `literals_r8k.txt`, `minmax_sites.txt`, `libm_calls.txt`.

## Fixture design (votes A5, A6, A9)

Inputs are synthetic and seeded (`numpy.random.default_rng`). Columns: 16 columns x 12 levels; heights from a
stretched grid over surface heights between 0 and 4500 m (0, 100, 500, 1500, 2000, 2900, 3000, 3500, 4500). Pressure, density and height are
smooth made-up profiles, not a model atmosphere: the routines take them as independent arguments.

| cases | compiled entry | what they reach (counts from the banked files) |
|---|---|---|
| `tables` | `lookupcreate_segalkhain` | 4-D table 3x5x8x11 with axes and spacings; 2-D table for r2_fix, lsigs_fix |
| `create2d_0..4` | `nccn_lookupcreate_segalkhain_2D` | (lsigs, r2) on a table corner, on the upper corner, inside, below and above the table |
| `interp4d_random` (600 points), `_nodes` (1320), `_edges` (1056) | `interpol_nccn_segalkhain_4D` | r2 below / above the table (158 / 143 random points), lsigs below / above (55 / 94), N_CN below 5e7 (277) and above 6.4e9 (119), w below 0 (74) and above 5 (144); every table node; N_CN = 0, 1e-18, 0.5, 1, neighbours of 5e7 and 6.4e9; w = 0, 0.05, 0.25, neighbours of 0.5 and 5. Results: exactly 0 (the `nccn < 2e-8` reset) in 74 / 120 / 344 points, clipped to N_CN in 196 / 49 / 247, in between in 330 / 1151 / 465 |
| `interp2d_random` (600), `_grid` (437), `_custom` (600) | `interpol_nccn_segalkhain_2D` | the same on the default 2-D table and on a table built for (lsigs, r2) = (0.37, 0.026) |
| `specccn_simple_full`, `_sub` | `specccn_segalkhain_simple` | 64 values of N_CN incl. the table nodes, 0, 0.5, 1, 1e6, 3e7, 1e12; 21 results on the 10e6 floor, 43 above; a column sub-range (28 cells left unwritten) |
| `ncn_tegen_full`, `_lowest`, `_sub` | `ncn_from_tau_aerosol_speccnconst` | layer mid-height below / equal to / above z0 (27 / 1 / 164 cells); surface above 3000 m (3 columns) and exactly 3000 m (2); a column with no aerosol (N_CN = 0), sea salt only, sulfate only; ICON's own call (lowest level only: 9 columns in the lower arm, 7 in the upper); a column and level sub-range |
| `specccn_cams_full`, `_sub`, `_single` | `specccn_segalkhain_cams` | mixing ratios 1e-13..1e-8 and exact zeros (228 of 2112), w below 0.05 (33 cells), exactly 0.05 (12), above 5 (36); results on the floor (39 / 130 / 111 cells) and above; column sub-range with `kend < ke` (cells outside the range hold the floor: the two whole-array `MAX` statements act on them); `_single`: one species per column (codex, vote A6) |
| `cdnc_default`, `cdnc_sc7`, `cdnc_sc7_sub` | `calc_cdnc_from_cloud_num` | `tune_sc_eis` = 1000 (ICON default) and 7; inversion gate true in 1 / 7 columns; `kc_inv = nlev` (2 columns); pressure ratio exactly 0.925 (1); `eis` exactly `tune_sc_eis` (1 each); `0.8 pres_sfc / pres` below 1 (80 cells), exactly 1 (16), between (32), exactly 8 (16), above 8 (48); `cloud_num` below / equal to / above 50e6 (3 / 2 / 11 columns); `pres >= pinv` true in 3 / 19 cells incl. exact ties; a column sub-range |
| `init_g{1,0,2,3}_c{0,1}` (8) | `init_cloud_num_cdnc` | the Tegen arm (3 option pairs), the CAMS arm (2), the constant arm (cloud_num = 2e8 in all 16 columns), and the two pairs for which ICON writes nothing; columns 2..15 of 16 |
| `update_cloud_num_full`, `_sub` | `update_cloud_num` | whole range and sub-range of an existing `cloud_num` |
| `calc_g1`, `calc_g2`, `calc_g0`, `calc_g3` | `calc_cloud_num_cdnc` | both arms and two values for which ICON writes nothing |
| `cooper`, `demott` | `ice_nucleation_cooper`, `_demott` | 64 temperatures 180..300 K incl. 273.15; dust numbers 1e2..1e9 and 0, 1, 1e12, 1e15: 5 results on the 1e-7 floor, 24 on the 1e7 cap, 35 inside |
| `dust`, `dust_inverted` | `ncn_from_tau_aerosol_speccnconst_dust` | optical depths 1e-5..0.5 and 0: results on the floor 1 (70 / 55 cells), on the cap 1e5 (63 / 65), inside (59 / 72). `dust_inverted` passes the two interface heights swapped, which ICON never does: 164 cells take the `z > z0` arm, 58 of them with an unsaturated result (vote A9; that arm is UNCOVERED in the effective-radius oracle) |
| `inas_dust_full`, `_sub` | `aerosol_prepare_inas_dust` | optical depth above / equal to / below `aod_crit` = 0.2; sub-range |
| added in stage C (vote C1, `fixtures.py` `band_cases`, own random generator): | | exact ties the first 43 calls do not discriminate, and inputs inside every band of the smooth default |
| `interp4d_tiny`, `interp2d_tiny` (30 points) | both lookups | N_CN = 5e-9 .. 3e-8 around the reset, incl. exactly 2e-8 and its lower neighbour; N_CN = 0.995 .. 1.01 at 6 and 40 mm/s, where MAX(LOG(ncn), 0) shows in the result |
| `interp4d_bands`, `interp2d_bands` (55 points) | both lookups | updraft 0 .. 6 mm/s; 39 points with nccn within 1 % of ncn |
| `specccn_simple_bands` (64) | `specccn_segalkhain_simple` | activated number within 2 % of the 10e6 floor |
| `specccn_cams_bands` | `specccn_segalkhain_cams` | columns 1-6 number per kg within 2 % of the floor, 7-11 updraft within 1.2 % of 0.05 m/s, 12-16 levels within 1 % of each other |
| `specccn_cams_floor` | `specccn_segalkhain_cams` | no aerosol, `kend` = 2: every cell on the floor, up to one rounding of `(10e6*rho)/rho` |
| `cdnc_bands` (20 columns, `tune_sc_eis` = 7) | `calc_cdnc_from_cloud_num` | pressure ratio 0.925 exactly and up to 0.95, `eis` 7 .. 7.15, `kc_inv = nlev` under a strong inversion, both limits of the pressure factor, `cloud_num` at 50e6 |
| `ncn_tegen_tie` | `ncn_from_tau_aerosol_speccnconst` | lowest layer mid-height exactly z0 = 3000 m in all 16 columns |

Pre-call content of the output buffers is `-999.0` (vote A5; `cloud_num` of `update_cloud_num` holds 200e6, and the
profile routine's `cloud_num` is real input) and is banked as `in_<name>`; cells ICON does not write come back with it. For buffers that are INTENT(OUT) in ICON (`ncn` of the Tegen profile,
`cloud_num` of the two activation routines, `cdnc` / `cloud_num` of `init_cloud_num_cdnc`, `cdnc` of
`calc_cloud_num_cdnc`) the unwritten cells are undefined by the Fortran standard: the banked `-999.0` there
records what gfortran 10.2 did (nothing), it is not an ICON result (codex, vote A5). Stage B decides what
the port returns there.

Excluded, because ICON defines no result: negative or NaN aerosol numbers, optical depths or mixing ratios
(`LOG` of a negative number), `kc_inv` outside 1..nlev (ICON would read out of bounds), density 0 (0/0 in the
CAMS routine), a surface at `zmax` = 12000 m or above (the height integral of both Tegen profiles is 0 at 12000 m and
negative above), and all three dust modes zero with the optical depth above `aod_crit` in
`aerosol_prepare_inas_dust` (0/0). N_CN = 0 IS included: `LOG(0) = -Inf`, then `MAX(-Inf, 0) = 0`.

## Translation rules (pattern, guard, emission) and their audit record

Stage A stated these from the source, the controls and the disassembly; stage B's bitwise comparison confirmed
them (no rule had to be revised; the evidence per rule is in the second table). The rule tables of
`../effective_radius/port/RULES.md` (E-R1 unsuffixed literals, the `cube_folded` constant), of
`../graupel_1mom/port/RULES.md` and aes_tmx T2 (`MAX`/`MIN` operand order) apply.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| L1 | unsuffixed real literal assigned to or combined with `REAL(wp)`: `pi = 3.141592653589793` (:1360, :1479), `z12 / 0.693147180559945286` (:1399, :1503), `sulfrac(j) = 0.1 / 0.59`, `aermpm(j) = 8.46885913E-17 ...`, `r2(j) = 0.1992 ...` (:1097-1136) | ICON's build has no `-fdefault-real-8`; evidence: controls r8 (differs) and r8k (bitwise) | the single-precision value widened to double, `float(np.float32(lit))`. The 48 lines are listed in `banked/literals_r8k.txt`. Trap: the decimal must be rounded to single ONCE (as gfortran does); going through a double first can differ in rare cases, so check each constant through `specccn_cams_single` |
| L2 | `lsigs(j) = LOG10(1.9)` ... (:1138-1148) | single-precision argument, folded at compile time: `banked/libm_calls.txt` has no `log10` call in `specccn_segalkhain_cams` | the correctly rounded single-precision log10 of the single-precision argument, widened to double; a constant, not a run-time call |
| L3 | unsuffixed literals that are exact in single precision: `3.0 / (4.0*pi)`, `0.5 * (hhl + ..)`, `2.0*eps`, `nccn = 0.0`, `sulfrac = 1.0` | value identical in both kinds; evidence: r8 control bitwise on all interpolation fixtures | plain double constants |
| L4 | PARAMETER expressions (`z1oe_eff`, `beta_ext*rho*r**3`, `sdust_art` with `EXP`, `LOG`) | folded at compile time (no call in `libm_calls.txt`); an integer power of a PARAMETER is rounded once | `icon_effective_radius.cube_folded`, imported (vote D1); `x**3` at run time would be two multiplications |
| T1 | `LOG`, `EXP` of run-time values: 3 `log` + 1 `exp` call sites in each interpolation routine, `x3 = LOG((/5e7, .../))` in the table creation (a RUN-TIME call, `libm_calls.txt`: `nccn_lookupcreate_segalkhain_4d: log 1`), `EXP(ltab2D%x1(i))` in the 2-D creation, 5 `exp` in the Tegen profile, `exp` + `pow` in DeMott, `exp` in `calc_cdnc_from_cloud_num` | glibc 2.28 at -O0 | the glibc hooks of the existing compare scripts; the table axes can also be checked against `tables.npz` |
| T2 | `MAX(a, b)`, `MIN(a, b)` on reals | gfortran 10.2 -O0: one `maxsd` / `minsd` per site, operand order chosen per site (`banked/minmax_sites.txt`, 36 sites) | `icon_switches.fmax_gf10 / fmin_gf10` with the operands in the order of the disassembly; matters only for NaN and signed zeros |
| T3 | `FLOOR(x) + 1` then integer `MIN` / `MAX` | disassembly: truncation plus one adjustment for negative non-integers; integer MIN / MAX are conditional moves | `jnp.floor(x)` as integer, then clamp; 1-based table index -> 0-based |
| T4 | `MAX(...)**2` in `calc_cdnc_from_cloud_num` (:1723) | no `pow` call in that routine (`libm_calls.txt`) | `x * x` |
| T5 | whole-array statements: `qnc = MAX(qnc, qnc_min*rho)`, `qnc = MAX(qnc/rho, qnc_min)` (:1179-1182), `nscale(:)`, `z0(:)`, `cloud_num = cloud_num_const` (:133) | they act on ALL cells, also outside `istart:iend` and above `kend` | no mask on these statements; loops `DO i = istart, iend` / `DO k = kstart, kend` become 0-based slices |
| T6 | `specccn_segalkhain_cams` reads `w(i,k)` (the upper interface of layer k), never `w(i,kp1)`; `qc` and `hhl` are arguments it does not use (the `IF (qc >= eps)` is commented out) | :1171 | `w[:, :ke]`; keep the unused arguments out of the arithmetic |
| T7 | `MAXVAL(qnc(i,:))` (:1186) | over all `ke` levels, also those above `kend` that hold the floor | `jnp.max(qnc, axis=level)` |
| T8 | `interpol_nccn_segalkhain_4D(ltab, r2, lsigs, ncn, wcb, nccn)` | argument order r2, lsigs, N_CN, w | keep it; the instrument check above guards the oracle side |
| T9 | `pres(jc, kc_inv(jc))` (:1711) | `kc_inv` is a 1-based level, evaluated for every column | gather at `kc_inv - 1` |
| T10 | `LOG(ncn)` with `ncn = 0` | `-Inf`, then `MAX(., 0) = 0`: defined in ICON | value: the same in JAX; the derivative there is a stage-C matter |
| T11 | `get_cloud_number` | `gscp_data.f90:86`, `cloud_num = 200.00e+06_wp`; fixture `init_g0_c0` returns 2e8 | the constant `cloud_num` the repository's ICON ports already hold (RULE 4), not a new one |
| O1 | PRIVATE module data and routines | one PUBLIC statement on blank line 21, checked by the job | oracle only |
| O2 | INTENT(OUT) cells ICON does not write | undefined by the standard | banked pre-call value, compiler-specific (see fixtures) |

Evidence. "Compare" = `compare_sweep_11932060.log` (commit 1621bcb8df) and `compare_hard_11932175.log` (after the
smooth form was added, a33b73e3e7): `50 fixtures compared, 102 output arrays, 2 fixtures not ported
['inas_dust_full', 'inas_dust_sub']: ALL BITWISE`. "Mutant" = the one-site change of `port/mutant_sweep.py`
or `compare_port.py --mutant` that breaks the rule and is caught (`mutant_sweep_11932061.log`).

| rule | source span | assumption | evidence that it is right, and that a violation would show | known failure condition |
|---|---|---|---|---|
| L1 | :1097-1136, :1360, :1399 | ICON's build does not promote default reals | compare; mutant `pi64`; literal sweep: each of the 46 literals of the ported routines moved by one float32 step, 37 change a banked output | the other 9 are the mode radii r2 of species 1-6, 8, 9, 10: they lie outside the table range and are clipped, so no input can show their last digit |
| L2 | :1138-1148 | gfortran folds LOG10 with correct rounding | compare; mutant `log10f` (LOG10(2.24) one float32 step too large) | none known |
| L3 | :763, :1415, :1440 | value exact in both kinds | r8 control bitwise on every lookup fixture | none |
| L4 | :1364-1403 | an integer power of a PARAMETER is rounded once | compare on the four `ncn_tegen_*` calls | a run-time cube would need two multiplications |
| T1 | all EXP / LOG sites | glibc 2.28 `exp`, `log` | compare with the glibc hooks; without them the results differ in the last digits | another libm |
| T2 | 36 sites of `banked/minmax_sites.txt` | operand order as emitted at -O0 | compare | only NaN or signed zeros could show a wrong order; ICON defines no such input here, so the order is taken from the listing, not tested |
| T3 | :740-750, :796-799 | cell index >= 1 after the clamp | compare; `interp*_nodes`, `_edges`, `_tiny` | FLOOR replaced by truncation is an equivalent mutant (not caught): the only negative argument is LOG(ncn) below the first axis value, and MAX(.., 1) then gives cell 1 for both (codex checked both lookups) |
| T4 | :1723 | `x**2` is one multiplication | compare | none |
| T5 | :1179-1182, :133 | whole-array statements ignore the loop range | compare on `specccn_cams_sub`, `init_g0_c0`; pytest `test_cells_icon_does_not_write_keep_the_callers_values` | none |
| T6 | :1171 | `w(i,k)` is the upper interface | compare; mutant `cams_lower_w` | none |
| T7 | :1186 | MAXVAL over all levels | compare; mutant `cams_maxval_range`, caught only by `specccn_cams_floor` (one rounding step) | none |
| T8 | :711 | argument order r2, lsigs, ncn, w | compare; instrument check of the oracle | none |
| T9 | :1711 | `kc_inv` inside the column | compare; mutants `cdnc_kcinv_le`, `cdnc_pinv_gt` | `kc_inv` outside 1..nlev: ICON reads out of bounds. The port raises where the value is known (vote D3); under jit an index past the last level acts as "no inversion", with a NaN derivative with respect to the surface pressure in the smooth form, and a negative one counts from the surface (job 11933045). ICON never passes such a value: `k_inversion` starts at nlev (`mo_nwp_phy_state.f90:1342`) and is limited to 1..nlev (`mo_util_phys.f90:890, 924`) |
| T10 | :745, :795 | LOG(0) = -Inf, then MAX(., 0) | compare on N_CN = 0 | the derivative: solved in the smooth form (below) |
| T11 | :133, `gscp_data.f90:86` | the ICON graupel port's `cloud_num` is 200e6 | compare on `init_g0_c0`; pytest | a change of that default would show in both |
| T12 (stage B) | :754-757, :802-803 | sums and products of the interpolation associate left to right, `a*b*c` = `(a*b)*c` | mutants `assoc4d`, `assoc2d` | XLA's algebraic simplifier reorders them: the comparison runs with `algsimp` off |
| T13 (stage B) | :1150-1172 | the 11 species are added in the order 1..11, starting from 0 | mutant `cams_species_order` | none |

Stage A's list of switches on values that can be model state: in the interpolation
`MAX(LOG(ncn), 0)`, the `FLOOR` cell index in N_CN and w, `MAX(wcb, 0)`, `MIN(nccn, ncn)`, the reset
`IF (nccn < 2e-8) nccn = 0` (r2 and lsigs are constants in every live call, so their clips are static);
in the CAMS routine `MAX(ncn_j, 1e-18)`, `MAX(w, 0.05)`, the two floors on `qnc`, `MAXVAL` over the column;
`MAX(cloud_num, 10e6)` in the simple activation; in `calc_cdnc_from_cloud_num` the gate
`pres/pres_sfc > 0.925 .AND. eis > tune_sc_eis`, `MAX(1, MIN(8, 0.8 pres_sfc/pres))`, `MIN(cloud_num, 50e6)`
and `MERGE(.., pres >= pinv)`. Static (to port exactly): the integer options of the dispatchers, `kc_inv`,
and in the Tegen profile `z0 = MAX(3000, surface height)` and `IF (z <= z0)`, which depend on grid heights only.

## The port (stage B)

Module: `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aerosol_cloud_number.py`, one function per
ICON routine, named `icon_<routine>` (votes B1, B2). Search before writing (RULE 4), over `packages`,
`src/legoesm` and `scripts` (case-insensitive file lists):
- `specccn|segal|interpol_nccn|nccn_`: `_icon_2mom.py` (the two-moment scheme's Segal-Khain table: another ICON
  file, other low-number entries, linear in N_CN, a 3x5x129x11 table), `_icon_2mom_setup_ext.py` (its setup),
  `thompson_wrf_tables.py` (WRF's activation table). None usable here.
- `ncn_from_tau|aerosol_speccn` and `ice_nucleation_cooper|ice_nucleation_demott`: `icon_effective_radius.py` only
  (the three routines already ported).
- `cdnc_from|calc_cdnc|wfac_strat|tune_sc_eis`: `arg_activation.py`, `prognostic_aerosol.py`, `physics_state.py`
  (the Abdul-Razzak-Ghan activation, another scheme) and `icon_cloud_cover.py` (`tune_sc_eis` in another formula).
Reused: `icon_switches` (gfortran 10.2 MAX / MIN, `Switches`, `if_`, `and_`), `core.smooth`,
`icon_graupel_coefficients` for the 200e6 of `get_cloud_number` (vote B10), the AES graupel comparison's glibc hooks.

Interface: output buffers are arguments holding the pre-call values and come back with exactly ICON's cells
replaced (vote B3); 0-based, end-exclusive ranges and 0-based `kc_inv` (vote B4); constants and tables are
passed as traced arguments (votes B7, B15); arguments ICON never reads are not in the signatures (vote B16);
option values ICON does not document raise `ValueError` (vote B9).

Controls: 16 one-site mutants (`port/mutant_sweep.py`): 15 caught, 1 equivalent (T3). With the 43 fixtures of
stage A, 7 were not caught (`mutant_sweep_11922893.log`); that is why vote C1 added the nine calls. Three more
mutants run inside the pytest (`pi64`, `reset0`, `log10f`), and one test checks that the comparison rejects an
output of the wrong dtype.

## The smooth default (stage C)

`IconAerosolCloudNumberConfig` holds three widths, all 0.01 (vote C2); `widths=None` uses them;
`ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT` (all 0) is ICON's form (vote C3). "Size at the default" is the largest
change of the recorded gap table when that one site is put back to its hard form
(`port/mutant_sweep.py`, `mutant_sweep_11932230.log`: 12 of 13 sites caught); gaps are |smooth - ICON| / max |ICON| of the output array.

| site (ICON line) | ICON form | smooth form | width field | size at the default | bound kept |
|---|---|---|---|---|---|
| lookup :745, :795 | `MAX(LOG(ncn), 0)` | positive part, band 0.01 ln 2; LOG taken of 1 for ncn <= 1 (finite derivative at 0) | positive_part_rel_width | 8.4e-4 | >= 0 |
| lookup :749, :798 | `MAX(wcb, x4(1))`, x4(1) = 0 | positive part, band 0.01 * 0.5 m/s | positive_part_rel_width | 1.6e-3 | >= 0 |
| lookup :761, :807 | `MIN(nccn, ncn)` | C1 minimum | limiter_rel_width | 1.9e-3 | never more droplets than aerosol |
| lookup :763, :809 | `IF (nccn < 2e-8) nccn = 0` | one-sided C1 step above 2e-8 | comparison_rel_width | 3.2e-8 | 0 below 2e-8 |
| simple :1214 | `MAX(cloud_num, 10e6)` | C1 maximum | limiter_rel_width | 2.4e-3 | not below 10e6 |
| CAMS :1171 | `MAX(w, 0.05)` | C1 maximum | limiter_rel_width | 3.4e-4 | not below 0.05 m/s |
| CAMS :1179 | `MAX(qnc, 10e6*rho)` | C1 maximum | limiter_rel_width | 2.9e-6 (0.25 % of the floor itself; the array holds much larger numbers) | not below 10e6 per kg |
| CAMS :1186 | `MAXVAL(qnc(i,:))` | C1 maximum folded over the levels from the top (depends on the level order) | limiter_rel_width | 7.6e-3 | between 1 and (2+w)/(2-w) = 1.01005 times the maximum |
| profile :1711 | `pres(kc_inv)/pres_sfc > 0.925` | one-sided C1 step above 0.925 | comparison_rel_width | 0.53 | factor 1 below the threshold |
| profile :1711 | `eis > tune_sc_eis` | one-sided C1 step above the threshold | comparison_rel_width | 0.34 | factor 1 below the threshold |
| profile :1723 | `MIN(8, 0.8 pres_sfc/pres)` | C1 minimum | limiter_rel_width | none visible | <= 8 |
| profile :1723 | `MAX(1, ..)` | C1 maximum | limiter_rel_width | 4.8e-3 | >= 1 |
| profile :1724 | `MIN(cloud_num, 50e6)` | C1 minimum | limiter_rel_width | 2.9e-4 | background <= cloud_num |

No invariant of ICON is broken: the activated number stays <= the aerosol number, `cloud_num` and `qnc` stay
>= 10e6, no number becomes negative (`test_bounds_the_smooth_default_keeps`). What does change: where the
table value IS the aerosol number (low number, strong updraft) the result comes out 0.25 % low (where the lookup exceeds
the aerosol number by more than 1.01 % the cap is exact), and a column whose levels all sit on
the floor reports up to 1.0 % more than 10e6.

The smoothed `MIN(8, ..)` has no recorded gap and its site mutant is NOT caught: it enters as EXP(1 - 64) =
4e-28, below the rounding of the background number (lowering the 8 to 7.5 changes no bit of any profile,
`test_upper_limit_of_the_pressure_factor`). The same test therefore lowers the limit to 2, where the profile shows this
line, and checks value and derivative at the tie; it fails when this MIN is put back to its hard form (job 11933169).

Hard at every width, with the reason and the test: tables (constant data, C4); cell index and the r2 / lsigs clamps
(continuous interpolation, constants in every live call, C5; the derivative jumps at table nodes, so the
gradient tests evaluate 0.1-0.4 % off the nodes); `MAX(ncn_j, 1e-18)` (cannot reach the output, C9,
`test_the_log_guard_cannot_reach_the_output`); the second and third floor of the CAMS routine (bind only by rounding, C10,
`test_the_floors_after_the_first_bind_only_by_rounding`); `pres >= pres(kc_inv)`, `pres >= pres_sfc` (index
test, C13, `test_the_inversion_level_comparison_is_an_index_test`; precondition: full-level pressures
strictly increasing downward and below the surface pressure, as in every ICON column; a level AT the surface pressure is
scaled even with the gate closed, in ICON and in the port, and there the profile jumps); the grid-height tests of the Tegen profile (C15); `kc_inv < nlev` and the option dispatch
(integers).

Tests per switch: hard limit bitwise (`test_icon_aerosol_cloud_number_oracle.py`); recorded gap per fixture column
(`test_icon_aerosol_cloud_number_smooth.py`, table `icon_aerosol_cloud_number_smooth_gaps.json`, 1e-6 relative, 1e-12
absolute, same non-zero columns); gradient at the default on the columns built for the site (central differences,
`check_grads`, VJP different from that of the port in which only this site is hard). DeMott's and the dust routine's switches are
`icon_effective_radius.py`'s; they are included in the table at the same widths. No banked
point lies in the band of their caps and floors (1e7, 1e-7; 1e5, 1), so these have a test with inputs placed there
(`test_limits_of_the_ice_and_dust_numbers`).

## UNCOVERED (coverage build of job 11922632, unchanged in job 11932059, `gcov -b -c`, `banked/coverage.txt`)

The coverage build returns bit-identical outputs, so this listing comes from a run that gave the banked
results. Routines to port and the three already ported: every executable line was executed except the ones
below; every source-level IF had both outcomes except the unreachable one at :1161 (with the IF nested in it
at :1162).

| where | what | why |
|---|---|---|
| :1161-1166 `specccn_segalkhain_cams` | the `IF (ignore_hydrophobic)` arm (5 lines) | UNREACHABLE: `ignore_hydrophobic` is a local variable initialised `.FALSE.` and never assigned |
| :740, :743, :750 (4-D), :799 (2-D) | one outcome of the branch inside `FLOOR` (the adjustment for a negative non-integer argument; disassembly: `cvttsd2si, cvtsi2sd, comisd, jb`) | UNREACHABLE: the argument is `>= 0` after the clip. The same branch at :747 / :796 (N_CN) has both outcomes |
| :1186 | inside `MAXVAL`: the paths for a NaN element and for an empty array | not exercised: no NaN input (ICON defines none), `ke >= 1` |
| :228-239, :670-679, :217, :653 | compiler-generated branches of `ALLOCATE` and of array assignment to allocatable components (allocation failure, reallocation) | no source-level condition |
| :1682 | compiler-generated descriptor checks of the assumed-shape arguments | no source-level condition |
| :215 | presence test of the OPTIONAL argument `ncn` of `calc_cloud_num_cdnc` | the wrapper always passes `ncn`, as ICON's only call site does |
| :1735 | `END MODULE`, reported by gcov as a line | not code |
| :1620-1621 `aerosol_prepare_inas_dust` (not applicable) | compiler-generated descriptor checks only; all its lines and both outcomes of `aod > aod_crit` were executed | no source-level condition |

Value-level outcomes of `MAX` / `MIN` (one instruction, invisible to gcov) are in the fixture table above.
Not distinguishable there: at :1182 and :1186 the second operand (`qnc_min`, `cloud_num_min`) can only win on
equality, because the line before already imposed the same floor.
Not exercised and not ported: the four dead routines (46 lines never executed) are not called by the oracle.
Values the fixtures cannot discriminate in the port: the last digit of the 9 clipped mode radii (L1), the value 8 of
`MIN(8, ..)` (it enters as EXP(1 - 64)), MAX / MIN operand order (T2).

## Votes (author / GLM / codex; majority wins)

Prompt and answers: `icon_port_jobs/scope2/nwp_aerosol_cloud_number_coupling/votes/` (`vote_A.md`,
`vote_A_glm.out`, `vote_A_codex.out`, codex job 11922612).

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| A1i | the four thin dispatchers: A port with fixtures per arm / B not applicable, glue | A | A | A | A |
| A1iii | the three routines already ported: A rows say so, plus direct gfortran 10.2 fixtures / B no new fixtures | A | A | A | A |
| A1iv | dead code: A not applicable, no fixtures / B fixtures anyway / C port | A | A | A | A |
| A1v | `aerosol_prepare_inas_dust`: A propose not applicable (coordinator decides), bank a fixture / B no fixture / C port now | A | A | A | A |
| A2 | private access: A one PUBLIC statement in a checked copy / B public entries only / C span extraction | A | A | A | A |
| A3 | dependencies: A real ICON modules, shim only if the chain fails to compile / B shim `get_cloud_number` | A | A | A | A (no shim was needed) |
| A4 | `-fdefault-real-8`: A plain r8 gated on the predicted set of arrays, plus r8k gated bitwise / B only the first / C plain r8 listed, not gated | A | A | A | A |
| A5 | pre-call content of unwritten buffers: A -999.0 / B 0.0 / C NaN | A | A | A | A |
| A6 | fixture list: A as proposed / B with changes | A, then B | A | B | B: A's list plus codex's additions (exact ties of both `wfac` limits, one CAMS species per column; the others it named were already in the list) |
| A7 | file names and locations as in this directory | A | A | A | A |
| A8 | bank `minmax_sites.txt` and `libm_calls.txt`: A yes / B no | A | A | A | A |
| A9 | direct dust fixture with swapped interface heights to execute `z > z0`: A include, flagged / B exclude | A | A | A | A |

Notes the voters attached, and what was done with them: codex A4 "predict per output, clipping can mask
promotion" (done: the tag is a list of output arrays per case); codex A5 (recorded under fixtures and O2);
codex A8 "distinguish emitted call sites from executed calls" (`libm_calls.txt` lists emitted call sites; its
header says so); codex A1iv "height_profile_simple is transitively dead" (the row says so).
Implementation details inside voted options: the PUBLIC statement replaces blank line 21 instead of being
added as a new line (A2: the vote text said "one inserted line"; the difference keeps ICON's line numbers);
`libm_calls.txt` also lists `malloc` / `free` / `memcpy` call sites.

Stage B. Prompts and answers `votes/vote_B*.{md,out}` (codex jobs 11922764, 11922809).

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | module home: A `microphysics/icon_aerosol_cloud_number.py` / B clouds / C two modules | A | A | A | A |
| B2 | names: A `icon_<routine>` / B descriptive | A | A | A | A |
| B3 | cells ICON leaves unwritten: A optional buffer, 0 / B error / C compute all / D buffer is a required argument | D | D | D | D |
| B4 | indices: A 0-based, end-exclusive, `kc_inv` minus 1 / B ICON's | A | A | A | A |
| B5 | single-precision pi, ln 2 and the cube helper: A declared again in the new module, dedupe candidate / B via `icon_reff_constants` / C wait | A | A | A | A |
| B6 | the 1320 table values: A tuple block in the module / B data module / C file | A | A | A | A |
| B7 | table container: A NamedTuples / B dicts | A | A | A | A |
| B8 | EXP / LOG: A module hooks, also in the table creation / B ctypes on the host | A | A | A | A |
| B9 | undocumented option values: A unchanged buffers / B ValueError / C ValueError for every no-op | B | B | B | B |
| B10 | the 200e6 constant: A from the ICON graupel port / B new constant | A | A | A | A |
| B11 | comparison controls: A in-script mutants and a tree mutant / B tree only / C script only | A | A | A | A |
| B12 | the three routines already ported: A compared through their private functions in the validator script / B public route / C not compared | A | A | A | A |
| B13 | `aerosol_prepare_inas_dust`: A not now, named in the verdict / B now | A | A | A | A |
| B14 | test file: A `tests/atmosphere/test_icon_aerosol_cloud_number_oracle.py` / B other | A | A | A | A |
| B15 | constants: A one traced dict / B closed over | A | A | A | A |
| B16 | arguments ICON never reads: A left out / B kept | A | A | A | A |
| B17 | `qnc` buffer of the CAMS routine (every cell overwritten): A no argument / B kept | A | A | A | A |
| B18 | mutant `eps2` is vacuous: A `reset0` / B `log10f` / C both / D new fixtures | C | C | C | C (the gap it left, the factor 2 of the reset, is closed by C1) |

Stage C. Prompts and answers `votes/vote_C*.{md,out}` (codex jobs 11931964, 11932185).

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | 7 mutants not caught: A nine more oracle calls, the 43 files byte-identical / B record as UNCOVERED | A | A | A | A |
| C2 | width fields: A the three used ones / B the family's five | A | A | A | A |
| C3 | interface: A `widths=None` = smooth, hard limit by dict / B separate functions | A | A | A | A |
| C4 | 2-D table creation: A always hard / B smooth | A | A | A | A |
| C5 | cell index, r2 / lsigs clamps: A keep / B smooth nodes | A | A | A | A |
| C6 | `MAX(LOG(ncn), 0)`, `MAX(wcb, 0)`: A positive part, scale = table spacing / B scale 1 / C hard | A | A | A | A |
| C7 | `MIN(nccn, ncn)`: A C1 minimum / B hard | A | A | A | A |
| C8 | the reset: A one-sided C1 step / B hard | A | A | A | A |
| C9 | `MAX(ncn_j, 1e-18)`: A hard, cannot reach the output / B smooth | A | A | A | A |
| C10 | CAMS floors: A only the first smooth / B all three | A | A | A | A |
| C11 | MAXVAL: A fold of the C1 maximum / B hard / C p-norm | A | A | A | A |
| C12 | inversion gate: A blend the outcomes / B blend pinv | A | A | A | A |
| C13 | `pres >= pres(kc_inv)`: A exact, index test / B C1 step in pressure | A | A | A | A |
| C14 | pressure factor limits, `MIN(cloud_num, 50e6)`, `MAX(cloud_num, 10e6)`, `MAX(w, 0.05)`: A C1 / B hard | A | A | A | A |
| C15 | Tegen `MAX(3000, zs)`, `z <= z0`: A exact, grid heights / B smooth as the dust twin | A | A | A | A |
| C16 | tests: A separate file, gap table, check_grads, site mutants / B other | A | A | A | A |
| V17 | proposal to make `MIN(8, ..)` hard again: withdrawn by the author after codex pointed out that its derivative is visible to autodiff; C14 stands | A, then B | B | B | B (C14 unchanged) |

Stage D. Prompts and answers `review/D1_*`, `D2_*` (codex jobs 11933085, 11933283; GLM through the queue, `review/D1_glm.out`).

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | single-precision pi and ln 2, exact-cube helper: A declared in both modules / B public names in `icon_effective_radius.py`, imported here / C moved to `icon_switches.py` | B | B | B | B (replaces B5) |
| D2 | the three routines ported earlier: A private names stay, both proofs named in the rows / B public `icon_<routine>` names, the comparison calls those / C new wrappers with `widths=` | A, then B | B | B | B |
| D3 | `kc_inv` outside the column: A left, documented / B clipped / C raises where the value is known | A | C | C | C |
| D4 | gradient test of the profile's limiters: A one site per limiter / B joint | A | A | A | A |
| D5 | per-site gradient test, smallest difference that counts: A 1e-6 of the largest derivative / B another value | A, then B 1e-3 | B 1e-3 | A | B, 1e-3 (author's vote changed by the measurement of round 1, GLM) |

## Review record

Stage A put the harness before both reviewers in four rounds (the SHIP round on the final commit of the
whole scheme belongs to stage E). Result: codex SHIP and GLM SHIP on commit 74b91e9c8f. Prompts and answers: `icon_port_jobs/scope2/nwp_aerosol_cloud_number_coupling/review/`.

Round 1, commit e1989ad5ba. GLM part 1 (wrapper against the ICON signatures, ctypes order, optional
arguments, kinds, shapes): no defect, SHIP. GLM part 2 and codex (job 11922644) on the gates: FIX. Every
finding was checked before any change:

| finding | by | checked | outcome |
|---|---|---|---|
| a control credited any non-zero exit, also a crash | both | read the job file: true | the controls now require exit 1 and the verdict line |
| `compare` crashes when bytes differ but values compare equal (`-0.0` / `+0.0`) | both | planted `-0.0` in a copy of the bank: the old code raised on an empty selection | fixed; the planted case now returns NOT BITWISE |
| a wrong dtype or shape of a tagged output could pass the `--sp` gate as a "difference" | codex | read the code: true | structure mismatches are a separate, always fatal class; planted float32 output is rejected by both modes |
| the banked comparison ignored the bank's `meta.json` and extra keys; a missing bank only printed a notice | codex (blocker), GLM | read the code: true | `meta.json`, key sets and the case list are compared; a missing bank fails unless `FIRST_BANK=1`; the four listings are compared too |
| cleanliness checks pass if `git status` itself fails | codex | read the code: true (`[ -z "$(failing command)" ]`) | `clean()` returns failure when git fails |
| "48 edited lines" was a count only | GLM | true | the job checks the line numbers and that each edit is one appended `_4` |
| RULES.md: "reached only through mo_reff_main" and "no caller" read as statements about ICON; completeness and "every IF had both outcomes" overstated | both | true as worded | reworded in Scope, The oracle, UNCOVERED |
| the banked job predates the controls and the banked comparison | codex (note) | true for job 11922632 | jobs 11922643, 11922676, 11922700 and 11922710 ran them |

Round 2, commit c38e01fdc0. GLM: all four of its findings closed, no new hole, SHIP (three notes: the
literal-set control passes on any mismatch, which is safe because the positive r8k gate exists; the ICON
cleanliness check uses the pathspec `src`; the listing comparison would pass on two empty files). Codex
(job 11922677): its findings 2, 3, 4, 5 closed, FIX for three:

| finding | checked | outcome |
|---|---|---|
| `meta.json` compared as parsed JSON accepts `true` for `1` and `-0.0` for `0.0` (codex: blocker) | true for Python equality; the scalars are also in the `in_*` arrays, which are compared by bytes, so no banked number depended on it | compared as text now |
| the `_4` check accepted a `_4` inserted in a comment; "cannot be bitwise equal wherever a literal is inexact" overstated | planted both: the old check accepted a `_4` in the comment of line 1097 | position check added (see The oracle); sentence reworded |
| the listing comparison dropped the header lines and would pass on two failed `grep`s | true as written | headers no longer carry the job id (it is in `manifest.txt`); the four listings are compared whole and must be non-empty. The headers of the two banked disassembly listings were rewritten accordingly; their bodies are unchanged |

Round 3, commit 4b0f907ed8. Codex (job 11922701): round-2 findings on `meta.json` and the listings closed,
FIX for two: the `_4` position check still accepted a suffix on the integer subscript (`sulfrac(1_4) = 1.0`;
true: planted and accepted by that version), now replaced by the four line forms above; and the new header
of `libm_calls.txt` said every absent intrinsic was folded, which is wrong for inline ones (MIN, MAX, FLOOR,
integer powers): header rewritten. GLM could not be reached in this round (rate limit); it reviewed the
same diff together with the round-3 fix in round 4.

Round 4, commit 74b91e9c8f. Codex (job 11922711): both round-3 findings closed, no new contradiction with
the source, the manifest or the log, SHIP. GLM (rounds 3 and 4 in one answer): `meta.json` as text, the four
line forms, the whole-file listing comparison and the header all closed, no new hazard, SHIP. The commit
after 74b91e9c8f changes this file only (job ids and this record).

No finding of any stage A round concerned the wrapper, the fixtures, the tags or the banked arrays; through stage A the
banked `.npz` files, `meta.json`, `manifest.txt`, `coverage.txt` and `literals_r8k.txt` stayed those of job 11922632
(49e378efcb). The present bank and manifest are those of job 11932049 (d69b781857, stage C, nine calls added).

Stage B, round 1, commit 4054cae22f. Codex (job 11922864): no translation error in the twelve routines, FIX for
three weaknesses of the evidence, all closed in a16249b12d and 1621bcb8df:

| finding | checked | outcome |
|---|---|---|
| the comparison accepted any float dtype | true as written | the oracle's dtype is required; a planted float32 output must be rejected (pytest) |
| the exact 0.925 tie could not detect `>` for `>=` (its `cloud_num` hides the factor) | mutant sweep on 43 fixtures: 7 of 16 not caught, this one among them | nine new oracle calls (vote C1); 15 of 16 caught, the last one equivalent |
| the pre-call buffers of the fixtures are uniform, so untouched cells are tested weakly | true | pytest with distinct values per cell; mutant `simple_fill_pytest` |
| docstring: "every real comes from the constants dict" | true, overstated | narrowed |

Round 2, commit 1621bcb8df. Codex (job 11932092): round-1 findings closed, equivalent-mutant claim right for both
lookups, no translation error left; FIX for the mutant tool only: any failing pytest counted as "caught", and
the port could have been picked up from another checkout. Both fixed in a33b73e3e7 (named assertion required;
the module must lie in the script's own worktree); codex (job 11932185) on a33b73e3e7: both closed, SHIP.
GLM (shared queue, `review/review_B3_glm.{md,out}`, hard port of 1621bcb8df against the Fortran): no translation error,
the equivalent-mutant claim right for both lookups and all four FLOOR arguments, V17 = B, SHIP. Its two remarks do not hold:

| remark | checked | outcome |
|---|---|---|
| the operands of six MAX / MIN are swapped, so a NaN input would pass where ICON returns the constant | `banked/minmax_sites.txt`: gfortran loads the constant into the destination (`maxsd %xmm1,%xmm0`, xmm0 = constant), which returns the SOURCE operand for a NaN; the port has the compiled order, not the source order (rule T2) | no change |
| `ignore_hydrophobic = .TRUE.` is not modelled | the flag is a local variable, initialised `.FALSE.` and never assigned (:1161) | unreachable, listed under UNCOVERED |

Stage D. The verification set was run first, on commit 65e8915658 (jobs 11932985-88): all fixtures bitwise, 9 and 215
tests passed, rule checks `1 failed, 15526 passed` (the failure is `test_no_formula_reimpl[exner_potential_temperature]`,
red on the merge base too, job 11932351).

Stage D, round 1, commit 21c4e3a0fc. Codex (job 11933085): no operand, sign or unit error found; FIX for:

| finding | checked | outcome |
|---|---|---|
| the test of `MIN(8, ..)` also holds for the hard form (`0 < g[1] < g[2]`) | true: at the tie gfortran's MIN picks the second operand, whose derivative is positive and smaller than the one 2 % away | the test lowers the limit to 2 and compares value and derivative at the tie; it now fails for the hard form (job 11933169) |
| the gradient test of a site hardens every site of its width field, so another site can satisfy it | true (CAMS floor, updraft, cap and column maximum share one field) | the reference is the port with only that site hard, from `mutant_sweep.SITES`; all 16 sites of this module differ (job 11933155) |
| the exactness of `pres >= pres_sfc` needs pressures strictly below the surface pressure; a fixture holds a tie | true; the port equals ICON there (bitwise), but the profile jumps | the precondition is stated in the docstring and above |
| "fully activated aerosol is 0.25 % low" holds only where the lookup equals the aerosol number, not where it exceeds it | true | reworded in the docstring and above |
| "the inversion gate never opens" contradicts the fixture with a planted 1500 K; HANDOFF named one changed file, three had changed | true | reworded |

Round 2, commit b6563ab9c2. Codex (job 11933283): round-1 findings closed, renames change no value or order; FIX for:

| finding | checked | outcome |
|---|---|---|
| the "dust cap" gradient site is not the cap: its only column with a gap has the surface at exactly 3000 m, i.e. the height limiter of the dust routine | true (gap table: `dust_inverted` point 107, 3.9e-8) | site removed; a test places DeMott's and the dust routine's caps and floors in their bands, value and derivative |
| OPEN item 1 quoted the counts of the first bank | true | 25 of 106 and 106 of 106 (job 11932059) |
| the cap is exact from 2.01/1.99, not 1.01 | true | "1.01 %" |

Round 3, commit 44f9083753. Codex (job 11933431): round-2 findings closed (the new limit test fails for all four hard
limits, job 11933437), no new finding in the port, SHIP with four remarks on wording, all taken over after that commit:
the pre-call values, the manifest's job, the list of votes, the header of the smooth tests; and one on ICON itself: a
surface at 12000 m makes the height integral of the Tegen profiles 0 (now under "Excluded").

GLM, round 1 (queue, `review/D1_glm.out`; smooth form and its tests as of 334a2ab0df): the smooth form checked term by term
without a finding (bands, sides, bounds, column fold, hard sites), votes D1-D5, FIX for:

| finding | checked | outcome |
|---|---|---|
| nothing measures the rounding that the 1e-6 of the per-site gradient test must exceed | measured (job 11934697): hardening a site moves the VJP by 5.9e-3 (`wfac_max`) to 1.0 of the largest derivative; an unchanged copy of the port by 0 | threshold 1e-3 (vote D5); the unchanged copy is a test of its own |
| columns with a recorded gap of 0 would make the per-site test vacuous | the table holds no zero (2230 entries, smallest 3.6e-20): only non-zero gaps are stored | no change |
| the constant arm, the arm `gscp = 0, conv = 1` and the pass-through values may be missing from the 50 calls | they are there: `init_g0_c0`, `init_g0_c1`, `init_g3_*`, `calc_g0`, `calc_g3` (the excerpt sent to GLM did not list them) | no change |
| the docstring's list of exact operations leaves out the guard of the LOG | true | added |
| nowhere stated that `cloud_num` is per m^3 on one path and per kg on the other | it is in the contract; ICON does the same | repeated in the docstring |

Own findings of this stage: this file claimed that the port clamps a `kc_inv` outside the column; measured (job
11933045), it did not (rule T9 corrected; it raises now, vote D3). Single precision (job 11933003): all outputs and gradients of the
smooth default are finite on four fixtures; values agree with double precision to 1e-5 of the largest value.

**After stage E: a control that depended on the processor.** On GitHub's AMD machine (no AVX-512) the port was bitwise on all
102 arrays, but `test_mutant_is_caught[log10f]` failed: the mutant took numpy's float32 log10, which is one step off for 2.24
with AVX-512 only, so without it the "broken" port was the right one and nothing could be caught. The mutant now sets that one
step itself (the same value as before on AVX-512 machines). The port, the bank and the gaps are unchanged.

## OPEN FOR COORDINATOR

1. The plain `-fdefault-real-8` control is not bitwise equal and cannot be for this file (single-precision
   literals); the stage's wording asked for "bitwise equal". Delivered instead (vote A4, 3 of 3): the plain
   control differs in exactly the 25 predicted arrays of 106, and a second `-fdefault-real-8` build with the 48
   literals pinned to single precision is bitwise equal on all 106 (job 11932059; 22 of 94 in stage A's first bank). Accept or ask for something else.
2. Settled by the coordinator on 2026-12-24: `aerosol_prepare_inas_dust` (ICON-ART only) and the four dead routines stay
   not applicable. Fixtures `inas_dust_full`, `_sub` are banked for a later port.
3. Settled by vote (D1, D2): the constants declared twice, and the rows proven only through private functions.
4. Not in this file, so not in these kernels: the land / lake floor `MAX(175.e6, cloud_num)` and the month
   interpolation of the Tegen optical depths (both in ICON's callers). They are wiring inputs.
5. For the wiring decision: with ICON's default `tune_sc_eis` = 1000 K the inversion gate needs an inversion stronger than
   1000 K, which no atmosphere has (the fixture opens it with a planted 1500 K), and on ICON's
   Tegen path the lookup's input is climatology, not state. Pressure must increase downward (C13).

## Choices made

VOTED (tables above): A1i-A9, B1-B18, C1-C16, D1-D5; V17 withdrawn, so vote C14 stands.
UNASKED: none known. Dictated by the brief or the repository, not choices: gfortran 10.2, `-O0 -ffp-contract=off`, the
build directory, the scheme-table format, standalone kernels, the 0.01 width, the gap tolerance (1e-6 relative,
1e-12 absolute), the anchor of the `SPEC_MODULES` line. Sizes, seeds and sample values of the synthetic inputs are
inside A6 and C1; the sample points of the gradient tests (0.1-0.4 % off the fixture values) follow from C5.

## HANDOFF

- Branch `feat/icon2-nwp_aerosol_cloud_number_coupling`, pushed. Edit tree
  `/burg-archive/glab/users/pg2328/_icon2_nwp_aerosol_cloud_number_coupling_edit`, job tree `..._job` (detached; Slurm
  jobs read only this one). Logs, prompts, answers and job ids:
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_aerosol_cloud_number_coupling/`.
- Stage A (oracle): done. Job 11932059 on 1621bcb8df, `ORACLE_JOB_DONE`, every gate passing on the 52-call bank.
- Stage B (hard port): done. `50 fixtures compared, 102 output arrays, 2 fixtures not ported [...]: ALL BITWISE` in job
  11932060 (1621bcb8df) and, after the smooth form was added, in job 11932414 (88d82267df); codex SHIP (job 11932185).
  GLM SHIP on the hard port (`review/review_B3_glm.out`).
- Stage C (smooth default): done on 88d82267df (jobs 11932414-18).
- Stage D (review): rounds 1 to 3 (codex) and 1 (GLM) are closed, see "Review record". Codex answered SHIP in round 4
  (06fd2ba270, job 11934884); its remark on an extra tolerance in the control of the gradient test is taken over (the control
  uses the voted 1e-3). The final round runs on the commit that holds this sentence, so its result cannot stand here: head,
  answers, verification jobs and both verdicts go to `verdicts.txt` in the log directory and into the pull request.
- To re-run (from the job tree at a pushed commit, `icon_port_jobs/scope2/run.sbatch <job tree> <sha> "<command>"`), with
  `X="XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'"` and `K` = this directory:
  - `$X python $K/port/compare_port.py $K/banked/fixtures --libm --literal-sweep` (under 2 minutes)
  - `$X python $K/port/mutant_sweep.py $K/banked/fixtures` (about 5 minutes; 27 of 29 caught is the expected result: `floor_trunc` is
    equivalent, `wfac_min` has no visible effect at ICON's limit)
  - `python -m pytest -q tests/atmosphere/test_icon_aerosol_cloud_number_oracle.py` (2 minutes) and
    `..._smooth.py` (4 minutes)
  - a change of a smooth form or width: re-measure with `$X python $K/port/smooth_gaps.py $K/banked/fixtures <out.json>`
    and copy the result to `tests/atmosphere/icon_aerosol_cloud_number_smooth_gaps.json`
  - the oracle: `sbatch --export=ALL,WT=<job tree>,EXPECT_SHA=<sha> -o <log>
    <job tree>/scripts/cluster/icon_physics/build_run_aerosol_cloud_number_oracle.sbatch` (2 minutes)
- Next: stage E (independent audit), then the coordinator merges.
- Open votes: none. OPEN FOR COORDINATOR: items 1, 4 and 5 above (2 and 3 are settled).
