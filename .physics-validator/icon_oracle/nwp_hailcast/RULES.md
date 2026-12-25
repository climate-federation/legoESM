# ICON hail growth model HAILCAST — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_hailcast`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/diagnostics/atmosphere/mo_diag_hailcast.f90` (1135 lines, sha256 04d9fc6b...7b13a5; Adams-Selin and Ziegler 2016, MWR 144, 4919-4939).
An output diagnostic: five hail embryos are followed through the updraught of one column and melted below the cloud; nothing feeds back
on the model state.

Status: stage A (compiled oracle, banked fixtures, controls, coverage) is done. Stage B (hard-form port) has not started. `## HANDOFF` at the end is what
the next stage reads first.

## Scope: the routine table

`docs/icon_port/schemes/nwp_hailcast.json`, 8 rows (vote H12).

| routine (line) | what it computes | decision |
|---|---|---|
| `hailstone_driver` (72) | cloud base, frozen water, adiabatic liquid water, start level of each embryo; the 5 s time loop of the stone; melting below cloud; the largest diameter so far [mm] | port the column arithmetic; the loops over blocks and columns are not applicable |
| `TERMINL` (572) | fall speed from the Best number [m/s] | port |
| `VAPORCLOSE` (628) | saturation vapour density over the stone minus that of the air [kg/m3] | port |
| `MASSAGR` (676) | mass from cloud water, cloud ice and vapour, density of the new layer, new diameter | port |
| `HEATBUD` (895) | heat budget: temperature of a dry stone, water fraction of a wet one, change of regime | port |
| `BREAKUP` (1002) | shedding of surface water above 0.2 g | port |
| `MELT` (1030) | melting below cloud with the wet-bulb temperature of the mean layer | port |
| `compute_field_dhail` (`src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90:5478`) | passes its arguments on to `hailstone_driver` with `wdur_min_hailcast` (900 s) | not applicable: no arithmetic of its own (read, :5478-5496) |

RULE 4 search (`packages`, `src`, `scripts`, `docs`): `hailcast|hail_growth|hailstone` finds only the merged consumer
`atmosphere/physics/microphysics/icon_hail_radar_diagnostics.py` (`icon_compute_hail_statistics`: takes the five diameters, column x 5, "m or mm") and its records.
`def .*(terminal_velocity|wet_bulb|wetbulb|dew_?point|ventilation)` finds `icon_cape_parcel._wet_bulb_C` and `icon_dewpoint_water`, `kessler._terminal_velocity`,
`sdm/kernels.terminal_velocity_*`, `fast_sbm/diffusional_growth.ventilation_factor`: other formulas, none is what these routines compute.
ICON's constants are in `legoesm.constants`: `g_icon` 9.80665, `R_d_icon` 287.04, `R_v` 461.51, `L_v_icon` 2.5008e6, `L_s_icon` 2.8345e6 (alf = als - alv); the bank holds ICON's values
in `constants.npz`. The melting point of this file is 273.155 K, not ICON's `tmelt`.

## The oracle

| file | role |
|---|---|
| `mo_diag_hailcast.f90` | ICON's file, compiled whole and unchanged (sha-checked) |
| `stubs.f90` | patch, state types, tracer numbers, nproma, and four names that ICON's USE list has but no routine uses; no arithmetic |
| `oracle_wrapper.f90` | `icon_hailcast_oracle`: one entry for `hailstone_driver`, one for the constants; `hc_trace`: receives the traced values |
| `trace.py` | copy of ICON's file with 5 inserted lines; without them the copy is the pinned file, checked |
| `fixtures.py`, `run_oracle.py` | inputs; `fixtures`, `trace`, `compare`, `mutant`, `coverage` (loads `Layout` and `same` from `../nwp_opt_diag_hail_radar/run_oracle.py`, vote H8) |
| `mutants.txt` | 52 planted one-line changes of ICON's file |
| `scripts/cluster/icon_physics/build_run_hailcast_oracle.sbatch` | builds and runs everything; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `fixtures/*.npz` (inputs `in_*`, results `out_*`), `trace/*.npz`, coverage, call and MIN/MAX listings, manifest |

gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28. ICON's own files: `mo_kind`, `mo_granules_kind`, `mo_granules_phys`, `mo_physical_constants`, `mo_impl_constants`,
`mo_impl_constants_grf`, `mo_loopindices`; `mo_math_constants` and `mo_lib_loopindices` from iconmath a66ba16b, `mo_iconlib_kind` from fortran-support f15d8eb5.

The six growth routines are PRIVATE in ICON's module. The build makes their symbols global in the object file (`objcopy --globalize-symbol`, vote H2) and
`run_oracle.py` calls them directly with ICON's argument lists; the source is not touched.

Run: `sbatch --export=ALL,WT=<job worktree>,EXPECT_SHA=<full sha>[,FIRST_BANK=1] scripts/cluster/icon_physics/build_run_hailcast_oracle.sbatch` (about 1 minute).
With `FIRST_BANK=1` it writes a new bank to its output directory. Any edit of a harness file needs a new bank: the manifest holds their hashes.

## Undefined reads (vote H3, H4)

If the temperature of the embryo (265.155 K for embryos 1 and 2, 260.155 K for 3 to 5) is not met between two levels, ICON reads `WFZLP` and `VERH`, which it never set:
at the first use they hold whatever the memory held, later the last values of the embryo or column before. This happens when the whole column is on one side of the
temperature (neither is set), and when a level has exactly that temperature: `WFZLP` is then the pressure of that level, the test `WFZLP .GT. pres(kk-1)` is false, and `VERH` and the level stay unset.

The `trace` build measures it: before each embryo all 54 real variables that ICON's OpenACC directives call PRIVATE (:274-282) get 0, NaN or 1e30. In the cases `storm`, `regime` and
`levels65` the diameters and every traced step are bitwise independent of that value and equal to the unchanged file's; in the case `undefined` 12 of 20 embryos are reported as dependent.
`undefined.npz` therefore holds inputs only, and `trace_undefined.npz` the three poisoned results: they show the defect and are never a reference.
With 0 in the memory the too cold columns (0, 1) give no hail, the columns with a level exactly at the temperature (2, 3) give the embryo itself, slightly melted (4.9 to 9.9 mm); with NaN or
1e30 both give no hail. Vote H4 for the port: an embryo without a start level gives no hail (diameter 0, the stored value stays).

## Fixtures (votes H5, H6, H7)

Seeds 20261225 (routines) and 20261226 (columns). The inputs in the bank are what counts: the job replays them.

| case | size | content |
|---|---|---|
| `terminl` | 600 points | D 2e-5 to 0.3 m, stone density 100 to 900, air density 0.2 to 1.35 kg/m3, 200 to 310 K; neighbouring doubles of D around Best numbers 550, 1800, 3.45e8, two each |
| `vaporclose` | 600 | stone 225 to 273.155 K, air 200 to 305 K, both regimes |
| `massagr` | 600 | dry and wet growth, with and without water, ice and vapour; neighbours around each limit of the Reynolds number (20, 65, 200, 6000, 20000) and of the Stokes number (1e-12, 0.1, 0.4, 10) in each class; the temperature limits; soaking up to 900 kg/m3; points where the fit of the impact velocity is negative |
| `heatbud` | 600 | what `massagr` returned for the points above; one in five with small steps in the wet regime; stones with nothing collected at water fractions 0, 1e-6 and its neighbour, 1; dry stones at the melting point |
| `breakup` | 600 | masses 0.2 g to 1 kg; 30 points no stone can have (water fraction above 1, negative mass), the only way to the two limits of the water fraction |
| `melt` | 600 | layer 262 to 308 K, 600 to 1000 hPa; half of the points near saturation, where the wet-bulb iteration goes on; negative and zero depth |
| `storm` | 60 columns x 40 levels | random soundings, updraughts 5 to 65 m/s for 901 to 3500 s, terrain to 1500 m, noise on T, qv and w; 20 columns with stored diameters |
| `regime` | 32 x 40 | one regime each: updraught time at 900 s, its neighbour, 0, and around the cap of 2000 s (columns 0-5); loss through the top (6, 7); stones above 0.254 m (8, 9); high terrain (10, 11); cloud down to the ground (12-14); no cloud (15, 16); no melting level (17); weak or no updraught (18, 19, 21, 22); sawtooth water profile (20); embryo temperature met going up into a warm nose (23); levels exactly at 242.155 and 235.155 K (24, 25); only ice, only water (26, 27); cloud base above the lower start level (28); ground above the start level, an inconsistent input (29); a warm deep dry cloud where the stone turns to water (30, 31) |
| `levels65` | 12 x 65 | smooth soundings on another number of levels |
| `undefined` | 4 x 40 | see above |

Tracers are ICON's order qv, qc, qi, qr, qs, qg; rain and graupel are never read and hold NaN. Every driver case also runs with a threshold of 1500 s instead of 900 s
(`out_dhail_wdur_min_2`), in a second block layout with NaN in all inputs outside the loop range, and a second time in the same process: bitwise equal, or nothing is written.

`trace/`: per column the cloud base level and height, liquid and frozen water profiles (`out_col`: base level, base height, liquid(nlev), frozen(nlev)); per embryo the start values (`out_start`), the number of steps
(`out_nstep`) and the end values (`out_end`: d fw z p ldepth vt tlayer player rlayer; the last three are 0, the poison, if `MELT` was not called); every step (`out_step`, 21 quantities, order in `run_oracle.STEP`) of the 9 columns
listed in `out_step_columns`. The longest life of a stone in the bank is 670 steps of 1440.

## Controls

Banking run: job 11949316 (commit ee8d726d33), log `oracle-11949316.out` in the build directory. Replay of the committed bank: see HANDOFF.

| control | line of the log |
|---|---|
| fixtures written | `RESULT storm: 60 columns, 60 active; two block layouts and a repeated call BITWISE; diameters 4.126 to 72.3 mm`, the same for `regime` (32) and `levels65` (12) |
| `cov`: with coverage counters | `120/120 arrays bitwise equal -> BITWISE` |
| `chk`: bounds, loop, memory and pointer checks | `120/120 arrays bitwise equal -> BITWISE` |
| `r8`: default reals promoted | `120/120 arrays bitwise equal -> BITWISE`: no single-precision literal |
| `trace`: unset variables 0, NaN, 1e30 | `storm`, `regime`, `levels65`: `BITWISE`; `undefined`: 12 embryos `-> DETECTED` |
| planted changes | `RESULT mutants: 52 of 52 planted changes change an output` |
| size | `RESULT bank: 2188456 bytes` |

Three changes do not show in the diameter; they are recorded here instead of tested (vote H9):
- 235.155 K as the cold limit of the water profile, `.GT.` against `.GE.`: exactly at the limit the fraction is -0.4 or 0, both give the model's cloud water. The planted change left all outputs equal in job 11949263. It
  could only show if the cloud base itself had that temperature and were supersaturated over water, with the embryo above it.
- Dropping the exit of the time loop for a melted stone (:499): 0 of 6000 random warm deep columns change (job 11949305). It shows in the number of steps, which the traces hold.
- Dropping the test for a stone of water (:520): 1 of the same 6000 columns changes (0 against 0.6 mm), because `MELT` usually gives 0 as well.

## Translation rules for stage B

| rule | Fortran pattern | guard | what to write |
|---|---|---|---|
| T1 | `x**2._wp`, `x**3._wp`, `x**0.5_wp`, `10._wp**Y` | gfortran 10.2 -O0, real(8), real exponent | every one is a call of glibc `pow` (24 in `massagr`, 10 in `terminl`; `banked/libm_calls.txt`), not `x*x`, not `sqrt` |
| T2 | `LOG10`, `LOG`, `EXP`, `SIN` | the same | glibc `log10`, `log`, `exp`, `sin` |
| T3 | constant expressions: `alv/rv`, `(0.60_wp)**(0.333333333_wp)`, `PI*1000._wp*3.E8_wp`, `T0 - 273.155` | all operands constant | folded at compile time, each operation rounded once |
| T4 | `MIN(TSCELSIUS, -1.E-6_wp)` (:822) | one site, `banked/minmax_sites.txt` | `minsd` with the constant as source: the variable if it is smaller, else the constant (NaN gives the constant) |
| T5 | search for the pressure level: rising stone from `LEV` upwards, falling or resting stone from `LEV-1` downwards | `kk .GT. 1 .AND. kk .LE. nlev` is tested before every look | first `kk` with `pres(kk-1) < P <= pres(kk)`; a falling stone with `LEV = 2` is never looked up and counts as outside; without a hit `LEV` and `VERH` keep their old values |
| T6 | `IFOUT == 1` sets `sec = TAU` in the NEXT step, which still runs in full with the old `LEV` and `VERH`, no updraught and no cloud | | the state freezes after a step that ends with `sec >= TAU`, not before |
| T7 | `a + (b - a)*VERH` with `a = 0.5*(z(k)+z(k+1))` | | the half sums are formed three times; keep the order |
| T8 | time loop of 1441 passes, `IF (sec .lt. TAU)` | sec grows by 5 | at most 1440 working steps; `lax.scan` of 1440 with a frozen state (vote H10) |
| T9 | wet-bulb loop of `MELT` | at most 11 passes | leaves after the pass in which the change is relatively LARGER than 1e-4 (see below) |
| T10 | `MASSAGR`, wet growth: water first soaks into the stone (`GM`, `DENSE` change), then the new layer is added | order of the statements :851-888 | keep the order |

## Places that look wrong in ICON (the port follows ICON; reported to the coordinator)

Read in the source by the author of stage A; "measured" names the evidence.

1. :366, :493. The height of the stone is above ground, the height of the cloud base above sea level. Over terrain the stone stops far above the cloud base. Measured: `regime` column 10 (ground at
   3000 m, cloud base at 3354 m above sea level) ends the flight 3249 to 3342 m above ground.
2. :320-345. Unset variables are read if the embryo temperature is not met ("Undefined reads"). Measured.
3. :1087. The exit test of the wet-bulb iteration is the wrong way round: it leaves the loop when the change is still large.
4. :719-723. The Reynolds number of growth and heat budget multiplies metres and m/s with g/cm3 and divides by g/(cm s): 1e4 too small. Measured: at most 0.5 to 8.6 in the nine columns whose steps
   are banked (stones up to 5 cm), so the classes above 20 are practically never used, and the ventilation is up to about 100 times too weak.
5. :961-984. The heat budget mixes units in the same way: by unit count the conduction term is 10 times too large and the vapour term 1000 times too small for a dry stone; the melting
   arm above 0 degC (:982-985) has no time step, and its vapour term has the opposite sign of the arm below 0 degC (:978-980). By unit count only, not by an experiment.
6. :757-760. Vapour adds mass when the vapour density over the stone is larger than in the air (evaporation) and is cut to 0 when it is smaller (deposition), the reverse of the comment in :668.
7. :226. The liquid fraction falls over 5 K, but the range is 7 K (242.155 to 235.155 K): between 237.155 and 235.155 K it is negative and the profile falls back to the model's cloud water.
8. :786-817. Just above a Stokes number of 0.1 the fits of the impact velocity are negative, and the density of the new layer becomes NaN (five points of `massagr`). Hidden by 4: it needs a Reynolds number above 20.
9. :195, :203, :493. A column without cloud but with an updraught time above the threshold returns the embryos themselves as hail (5 to 10 mm). Measured: `regime` columns 15 and 16.

## UNCOVERED

Coverage of the fixtures (gcov, `banked/coverage.txt`, job 11949316): every executable line of the seven routines runs. Branches never taken:

| line | branch | why |
|---|---|---|
| :72, :73, :383 | allocation checks of automatic arrays; loop arithmetic for a negative or zero step | compiler code, the step is the constant 5 s |
| :298, :973 | embryo number other than 1 to 5; growth regime other than 1 or 2 | cannot occur |
| :401 | time not above 0 | the time is at least 5 s there |
| :730, :788, :797, :806, :809, :815, :825, :951 | the last test of a chain that covers all numbers is false | only with NaN |

Not in the bank: a stone that is still in the air after 7200 s (the longest flight lasts 670 of 1440 steps); values of `TS`, `FW` or `D` that are NaN on input.

## Votes

Batch H (2026-12-25): Claude / GLM / codex, majority wins. GLM's and codex's answers in full: one line per item, reasons shortened here.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| H1 compile ICON's file whole and unchanged, stand-ins only for the framework | a | a (extraction invites drift) | a | whole file |
| H2 private routines: a) make the symbols global in the object file, b) edit PRIVATE, c) only through the driver | a | a | a | a |
| H3 columns that read unset variables: a) bank three poisoned results, never a reference, b) leave out | a | a | a | a |
| H4 what the port returns there: a) no hail, b) NaN, c) start at the nearest level | a | a | a | a; the case of a level exactly at the temperature is asked again, H13 |
| H5 fixtures: a) enough, b) add | a, then b | b (wdur_min not 900 s, another number of levels) | b (wdur_min not 900 s) | b: every case also with 1500 s, case `levels65` |
| H6 NaN of `MASSAGR`: a) keep the points, the port must be NaN there, b) leave out | a | a (NaN-ness, not its bits) | a | a |
| H7 every step banked: a) for some columns, b) for all | a | a | b (cheap, finds the first difference) | a |
| H8 `Layout`, `same`: a) loaded from the hail and radar unit, b) copied | a | a | a | a |
| H9 planted changes must show; those that cannot are recorded | a | a (verify it) | a | a, evidence under "Controls" |
| H10 loop of the port: a) `lax.scan` of 1440 steps, frozen after the exit, b) shorter bound as a setting, c) `while_loop` | a | a | a | a |
| H11 file of the port: `atmosphere/physics/microphysics/icon_hailcast.py` | a | a | a | a |
| H12 `compute_field_dhail`: not applicable, passes arguments on | a | a | a | a |

Taken from the brief, not voted: names of files and directories, compiler flags, the r8 and coverage builds. Taken from ICON: `wdur_min` = 900 s, five embryos.

## Review record of stage A

Round 1 (codex and GLM on the commit with the bank): pending.

## HANDOFF

Branch `feat/icon2-nwp_hailcast`. Trees: `_icon2_nwp_hailcast_edit`, `_icon2_nwp_hailcast_job`. Logs, prompts, answers: `icon_port_jobs/scope2/nwp_hailcast/` (`push.sh` commits, pushes and moves the job tree).

Done: harness, bank (job 11949316, `ORACLE_BANKING_RUN_DONE`, 52 of 52 planted changes, three control builds bitwise), votes H1 to H12.
Next: replay of the committed bank (`ORACLE_JOB_DONE`), review round 1 of the harness by codex and GLM, vote H13. Then stage B.

OPEN FOR COORDINATOR: the list "Places that look wrong in ICON".
