# ICON aerosol / cloud-droplet-number coupling — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_aerosol_cloud_number_coupling`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, `src/atm_phy_schemes/mo_cpl_aerosol_microphys.f90` (1735 lines,
sha256 5923c0bc...8c5bde, 20 routines). What it does: turns aerosol into the cloud droplet number used by
microphysics, convection, cloud cover and effective radius. Aerosol number comes either from the four Tegen
550 nm optical depths with an assumed vertical profile, or from 11 CAMS mixing ratios; the activated number
comes from a Segal & Khain (2006) table (log-linear in aerosol number, linear in updraft, mode radius and
width); a 2-D `cloud_num` and a 3-D profile with a stratocumulus factor follow. The file also holds the ice
nuclei number after Cooper and DeMott and a dust preparation for ICON-ART.

Status: STAGE A DONE (compiled oracle, fixtures, controls, coverage). No JAX code exists yet. Nothing
existing in the repository was changed.

## Scope: the routine table

`docs/icon_port/schemes/nwp_aerosol_cloud_number_coupling.json` has one row per routine (all flags false).

| decision | routines |
|---|---|
| to port, 12 | `nccn_lookupcreate_segalkhain_4D` (:217), `nccn_lookupcreate_segalkhain_2D` (:653), `interpol_nccn_segalkhain_4D` (:711), `interpol_nccn_segalkhain_2D` (:769), `specccn_segalkhain_cams` (:1059), `specccn_segalkhain_simple` (:1191), `ncn_from_tau_aerosol_speccnconst` (:1333), `calc_cdnc_from_cloud_num` (:1682), and the four thin dispatchers `init_cloud_num_cdnc` (:90), `update_cloud_num` (:144), `calc_cloud_num_cdnc` (:178), `lookupcreate_segalkhain` (:701) (vote A1i) |
| already ported, not ported again, 3 | `ice_nucleation_cooper` (:1553), `ice_nucleation_demott` (:1583), `ncn_from_tau_aerosol_speccnconst_dust` (:1455): they are `_cooper`, `_demott`, `_dust` of `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_effective_radius.py`, bitwise there against this module built with gfortran 8.5 (`../effective_radius/port/RULES.md`); that oracle exercises them only through `mo_reff_main`. In ICON they are also called from `mo_nwp_gscp_interface.f90:350-410`. This oracle adds direct gfortran 10.2 calls of the three (vote A1iii) |
| not applicable, dead code, 4 | `specccn_segalkhain` (:816) with its CONTAINed `height_profile_simple` (:1028) and `height_profile` (:1038), and `ncn_from_tau_aerosol` (:1224). `specccn_segalkhain` and `ncn_from_tau_aerosol` have no caller anywhere in `src/` at the pinned commit (grep of the names over `src/` and of every `CALL` inside the module); `height_profile_simple` is called only from inside the dead `specccn_segalkhain` (:928-1005), `height_profile` from nowhere. Same convention as the inventory rows "N/A dead code (RV2)". No fixtures (vote A1iv) |
| not applicable, PROPOSED, 1 | `aerosol_prepare_inas_dust` (:1620): called only inside `#ifndef _OPENACC / #ifdef __ICON_ART` for `icpl_aero_ice == 3` with ICON-ART dust tracers (`mo_nwp_gscp_interface.f90:367-383`); the repository's cloudice2mom port has no external-dust arm. Leaving physics out is the coordinator's call, so it is listed OPEN; the oracle banks fixtures for it so a later port needs no new oracle (vote A1v) |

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

Four builds and what the job requires of them. The banked files come from job 11922632 (node g006, commit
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
Together: for the 43 banked calls, pinning the 48 lines of `banked/literals_r8k.txt` removes every effect of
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

Banked (`banked/`, 586,024 bytes in total): `fixtures/*.npz` (43 files; `in_*` = every argument as passed,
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

Pre-call content of INOUT buffers is `-999.0` (vote A5) and is banked as `in_<name>`; cells ICON does not
write come back as `-999.0`. For buffers that are INTENT(OUT) in ICON (`ncn` of the Tegen profile,
`cloud_num` of the two activation routines, `cdnc` / `cloud_num` of `init_cloud_num_cdnc`, `cdnc` of
`calc_cloud_num_cdnc`) the unwritten cells are undefined by the Fortran standard: the banked `-999.0` there
records what gfortran 10.2 did (nothing), it is not an ICON result (codex, vote A5). Stage B decides what
the port returns there.

Excluded, because ICON defines no result: negative or NaN aerosol numbers, optical depths or mixing ratios
(`LOG` of a negative number), `kc_inv` outside 1..nlev (ICON would read out of bounds), density 0 (0/0 in the
CAMS routine), and all three dust modes zero with the optical depth above `aod_crit` in
`aerosol_prepare_inas_dust` (0/0). N_CN = 0 IS included: `LOG(0) = -Inf`, then `MAX(-Inf, 0) = 0`.

## Translation rules found so far (pattern, guard, emission)

These are what stage A can state from the source, the controls and the disassembly. Each is to be confirmed
by stage B's bitwise comparison; a mismatch revises the rule. The rule tables of
`../effective_radius/port/RULES.md` (E-R1 unsuffixed literals, the `_cube_folded` constant), of
`../graupel_1mom/port/RULES.md` and aes_tmx T2 (`MAX`/`MIN` operand order) apply.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| L1 | unsuffixed real literal assigned to or combined with `REAL(wp)`: `pi = 3.141592653589793` (:1360, :1479), `z12 / 0.693147180559945286` (:1399, :1503), `sulfrac(j) = 0.1 / 0.59`, `aermpm(j) = 8.46885913E-17 ...`, `r2(j) = 0.1992 ...` (:1097-1136) | ICON's build has no `-fdefault-real-8`; evidence: controls r8 (differs) and r8k (bitwise) | the single-precision value widened to double, `float(np.float32(lit))`. The 48 lines are listed in `banked/literals_r8k.txt`. Trap: the decimal must be rounded to single ONCE (as gfortran does); going through a double first can differ in rare cases, so check each constant through `specccn_cams_single` |
| L2 | `lsigs(j) = LOG10(1.9)` ... (:1138-1148) | single-precision argument, folded at compile time: `banked/libm_calls.txt` has no `log10` call in `specccn_segalkhain_cams` | the correctly rounded single-precision log10 of the single-precision argument, widened to double; a constant, not a run-time call |
| L3 | unsuffixed literals that are exact in single precision: `3.0 / (4.0*pi)`, `0.5 * (hhl + ..)`, `2.0*eps`, `nccn = 0.0`, `sulfrac = 1.0` | value identical in both kinds; evidence: r8 control bitwise on all interpolation fixtures | plain double constants |
| L4 | PARAMETER expressions (`z1oe_eff`, `beta_ext*rho*r**3`, `sdust_art` with `EXP`, `LOG`) | folded at compile time (no call in `libm_calls.txt`); an integer power of a PARAMETER is rounded once | reuse `icon_effective_radius._cube_folded` and its dust constants (same values); `x**3` at run time would be two multiplications |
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

Switches on values that can be model state (leads for stage C, nothing decided here): in the interpolation
`MAX(LOG(ncn), 0)`, the `FLOOR` cell index in N_CN and w, `MAX(wcb, 0)`, `MIN(nccn, ncn)`, the reset
`IF (nccn < 2e-8) nccn = 0` (r2 and lsigs are constants in every live call, so their clips are static);
in the CAMS routine `MAX(ncn_j, 1e-18)`, `MAX(w, 0.05)`, the two floors on `qnc`, `MAXVAL` over the column;
`MAX(cloud_num, 10e6)` in the simple activation; in `calc_cdnc_from_cloud_num` the gate
`pres/pres_sfc > 0.925 .AND. eis > tune_sc_eis`, `MAX(1, MIN(8, 0.8 pres_sfc/pres))`, `MIN(cloud_num, 50e6)`
and `MERGE(.., pres >= pinv)`. Static (to port exactly): the integer options of the dispatchers, `kc_inv`,
and in the Tegen profile `z0 = MAX(3000, surface height)` and `IF (z <= z0)`, which depend on grid heights only.

## UNCOVERED (coverage build of job 11922632, `gcov -b -c`, `banked/coverage.txt`)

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
| :1620-1621 `aerosol_prepare_inas_dust` (proposed not applicable) | compiler-generated descriptor checks only; all its lines and both outcomes of `aod > aod_crit` were executed | no source-level condition |

Value-level outcomes of `MAX` / `MIN` (one instruction, invisible to gcov) are in the fixture table above.
Not distinguishable there: at :1182 and :1186 the second operand (`qnc_min`, `cloud_num_min`) can only win on
equality, because the line before already imposed the same floor.
Not exercised and not ported: the four dead routines (46 lines never executed) are not called by the oracle.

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

No finding of any round concerned the wrapper, the fixtures, the tags or the banked arrays; the banked
`.npz` files, `meta.json`, `manifest.txt`, `coverage.txt` and `literals_r8k.txt` are unchanged since job
11922632 (the manifest therefore lists the harness file checksums of that commit, 49e378efcb; the later
commits changed gates, headers and this file only).

## OPEN FOR COORDINATOR

1. The plain `-fdefault-real-8` control is not bitwise equal and cannot be for this file (single-precision
   literals); the stage's wording asked for "bitwise equal". Delivered instead (vote A4, 3 of 3): the plain
   control differs in exactly the 22 predicted arrays, and a second `-fdefault-real-8` build with the 48
   literals pinned to single precision is bitwise equal on all 94 arrays. Accept or ask for something else.
2. `aerosol_prepare_inas_dust` (ICON-ART only): proposed "not applicable". Fixtures `inas_dust_full`, `_sub`
   are banked; say "port" and stage B includes it.
3. Dead code (`specccn_segalkhain` with its two contained functions, `ncn_from_tau_aerosol`) is marked not
   applicable under the inventory's existing convention. Say so if it should be ported anyway.
4. The three routines already ported live as private functions `_cooper`, `_demott`, `_dust` (with the
   constants `_DUST_PI`, `_DUST_LN2`, `_cube_folded`) in `icon_effective_radius.py`. The Tegen profile to
   port needs the same two constants. Reusing them from a new module means either making those names public
   in the existing module (a change to an existing file, no change in behaviour) or declaring the two values
   a second time. The brief forbids changing existing code, the repository forbids private cross-module
   imports and duplicated constants: this needs a ruling before stage B writes the module.
5. For the same three routines, their rows in this scheme's table can only get `oracle_match` from a
   comparison of the existing private functions with the new direct fixtures; that comparison script would
   import private names (in a validator script, not in a package). Confirm that is acceptable.
6. Not in this file, so not in these kernels: the land / lake floor `MAX(175.e6, cloud_num)` and the month
   interpolation of the Tegen optical depths (both in ICON's callers). They are wiring inputs.

## Choices made in stage A

VOTED (three votes each, table above): A1i, A1iii, A1iv, A1v, A2, A3, A4, A5, A6, A7, A8, A9.
UNASKED: none known. Dictated by the brief, not choices: gfortran 10.2, `-O0 -ffp-contract=off`, the build
directory, the scheme-table format, standalone kernels. Sizes and seeds of the synthetic inputs (16 x 12
columns, 600-point batches, the listed edge values) are inside A6.

## HANDOFF

- Branch `feat/icon2-nwp_aerosol_cloud_number_coupling`, pushed. Edit tree
  `/burg-archive/glab/users/pg2328/_icon2_nwp_aerosol_cloud_number_coupling_edit`, job tree
  `..._job` (detached). Logs, vote files and job ids:
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_aerosol_cloud_number_coupling/`.
- Done in stage A. Proof: job 11922710 at commit 74b91e9c8f (the last commit that changes harness code; the
  branch head differs from it in this file only), log `oracle_11922710.log`:
  - fixtures written: `RESULT fixtures .../fix_oracle: 43 calls banked, 543120 bytes; non-finite or bad outputs in: none`
  - coverage build equal: `RESULT compare fix_oracle vs fix_cov: 94/94 output arrays bitwise equal -> BITWISE`
  - `-fdefault-real-8` with the 48 literals pinned equal: `RESULT compare fix_oracle vs fix_r8k: 94/94 output arrays bitwise equal -> BITWISE`
  - plain `-fdefault-real-8`: `72/94 output arrays bitwise equal; arrays that differ: 22, arrays tagged single-precision literal: 22 -> SP SET MATCHES`
  - the gates can fail: `RESULT control: the bitwise comparison rejects oracle vs r8 (72/94 output arrays bitwise equal -> NOT BITWISE)` and `RESULT control: the sp gate rejects oracle vs r8k (SP SET MISMATCH ...`
  - the bank is what the job produces: `RESULT compare fix_oracle vs fixtures: 94/94 output arrays bitwise equal -> BITWISE`, `RESULT banked text: 0 of 4 banked listings differ from this run`
  - coverage: `RESULT coverage total over the routines to port: 6 lines never executed, 24 executed lines with an untaken branch` (all explained under UNCOVERED)
  - last line `ORACLE_JOB_DONE`. The banked files themselves were written by job 11922632 (commit 49e378efcb).
- Reviews of the harness: codex SHIP (job 11922711) and GLM SHIP, both on 74b91e9c8f, after four rounds
  (Review record). Banked data: 586,024 bytes (`du -sb banked`).
- To rebuild: commit, push, check out that commit in the job tree, then
  `sbatch --export=ALL,WT=<job tree>,EXPECT_SHA=<sha> -o <log> <job tree>/scripts/cluster/icon_physics/build_run_aerosol_cloud_number_oracle.sbatch`
  (under 2 minutes of run time). The job compares its fresh outputs with `banked/fixtures` and fails if they moved. Build
  output: `/burg-archive/glab/users/pg2328/_icon2_build/nwp_aerosol_cloud_number_coupling/out/oracle_<job>/`
  (full disassembly and gcov files are there, not banked).
- Next, stage B (hard port): one JAX module for the 12 routines to port. Before writing it: RULE 4 search for
  the module's home (the repository has no port of these routines; `_icon_2mom.py` holds a DIFFERENT
  Segal-Khain table from another ICON file), a vote on names / location / what the port returns in cells
  ICON leaves unwritten, and the coordinator's answer to OPEN items 2, 4, 5. Then compare bitwise on all 43
  fixtures with the glibc hooks and the XLA flags of the brief, with a one-site mutant.
- Open votes: none. OPEN FOR COORDINATOR: the six items above.
