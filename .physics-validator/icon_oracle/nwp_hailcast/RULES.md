# ICON hail growth model HAILCAST — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_hailcast`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/diagnostics/atmosphere/mo_diag_hailcast.f90` (1135 lines, sha256 04d9fc6b...7b13a5; Adams-Selin and Ziegler 2016, MWR 144, 4919-4939).
An output diagnostic: five hail embryos are followed through the updraught of one column and melted below the cloud; nothing feeds back
on the model state.

Status: stage A (compiled oracle, banked fixtures, controls, coverage) and stage B (hard-form port, bitwise) are done. Stage C (smooth default) and stage D (reviews)
are done: `## Stage C: smooth default`. `## HANDOFF` is at the end.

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
| `mutants.txt` | 53 planted one-line changes of ICON's file |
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

The `trace` build measures it: before each embryo all 54 real variables that ICON's OpenACC directives call PRIVATE (:274-282) get a chosen value.
- Cases `storm`, `regime`, `levels65`, with NaN, 0 and 1e30: every embryo has a start level, the diameters are bitwise those of the unchanged file, and all traced values (profiles, start, steps, end) do
  not depend on the value. The layer means of an embryo that never reaches `MELT` are never set by ICON; they are left out of the comparison and stored as NaN.
- Case `undefined`, with 0 and 1 (finite values only: a NaN start opens further unset reads inside `MASSAGR` and `HEATBUD`): 12 of 20 embryos have no start level, the diameter of 5 of them changes. In the too cold
  columns (0, 1) both values give no hail, because the stone starts at almost no pressure and counts as lost through the top; in the columns with a level exactly at the temperature (2, 3) the result is
  the embryo itself, slightly melted, by an amount that depends on the memory.

`undefined.npz` holds inputs only; `trace_undefined.npz` holds the two results to show the defect. They are never a reference for the port; the replay of the bank does compare them, because the values put in are fixed.

Votes for the port: an embryo whose temperature is never met gives no hail: diameter 0, the stored value stays (H4). If no pair of levels qualifies but one level has exactly the temperature, the embryo starts at that level,
which is the limit from both sides (H13).

The local variables of the growth routines are covered by the `chk` build, which presets every local variable to a signalling NaN: all fixtures stay bitwise equal.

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
| `storm` | 60 columns x 40 levels | random soundings, updraughts 5 to 65 m/s for 901 to 3500 s, terrain to 1500 m, noise on T, qv and w; snow between 0 and 4 times half the cloud ice, level by level; 20 columns with stored diameters |
| `regime` | 34 x 40 | one regime each: updraught time at 900 s, its neighbour, 0, and around the cap of 2000 s (columns 0-5); loss through the top (6, 7); stones above 0.254 m (8, 9); high terrain (10, 11); cloud down to the ground (12-14); no cloud (15, 16); no melting level (17); weak or no updraught (18, 19, 21, 22); sawtooth water profile (20); embryo temperature met going up into a warm nose (23); levels exactly at 242.155 and 235.155 K (24, 25); only ice, only water (26, 27); cloud base above the lower start level (28); ground above the start level, an inconsistent input (29); a warm deep dry cloud where the stone turns to water (30, 31); snow without cloud ice (32); a level exactly at the embryo's temperature and a proper crossing above it, which ICON takes (33) |
| `levels65` | 12 x 65 | smooth soundings on another number of levels |
| `undefined` | 4 x 40 | see above |

Tracers are ICON's order qv, qc, qi, qr, qs, qg; rain and graupel are never read and hold NaN. Every driver case also runs with a threshold of 1500 s instead of 900 s
(`out_dhail_wdur_min_2`), in a second block layout with NaN in all inputs outside the loop range, and a second time in the same process: bitwise equal, or nothing is written.

`trace/`: per column the cloud base level and height, liquid and frozen water profiles (`out_col`: base level, base height, liquid(nlev), frozen(nlev)); per embryo the start values (`out_start`), the number of steps
(`out_nstep`) and the end values (`out_end`: d fw z p ldepth vt tlayer player rlayer; the last three are NaN if `MELT` was not called); every step (`out_step`, 21 quantities, order in `run_oracle.STEP`) of the 9 columns
listed in `out_step_columns`. The longest flight in the bank is 669 steps of 1440.

## Controls

Banking run: job 11949791, `ORACLE_BANKING_RUN_DONE`. Replay of the committed bank: job 11949796, `ORACLE_JOB_DONE`. Logs: `_icon2_build/nwp_hailcast/logs/oracle-<job>.out`.

| control | line of the log |
|---|---|
| fixtures written | `RESULT storm: 60 columns, 60 active; two block layouts and a repeated call BITWISE; diameters 4.136 to 73.1 mm`, the same for `regime` (34) and `levels65` (12) |
| `cov`: with coverage counters | `120/120 arrays bitwise equal -> BITWISE` |
| `chk`: bounds, loop, memory, pointer checks; locals preset to signalling NaN | `120/120 arrays bitwise equal -> BITWISE` |
| `r8`: default reals promoted | `120/120 arrays bitwise equal -> BITWISE`: no single-precision literal; the library is even byte for byte the same |
| `trace` | the three regular cases `-> BITWISE`: diameters equal to the unchanged file's, traced values independent of the unset variables, the columns that ran are those above the threshold, layer means set where `MELT` is due, diameters follow from the traced end, fall speed and vapour difference of 15947 traced steps recomputed by ICON's routines; `undefined`: `AS EXPECTED` |
| planted changes | `RESULT mutants: 53 of 53 planted changes change an output`; read by the author and codex, not gated: none of them makes a result depend on an unset variable |
| coverage | a line of the seven routines that never runs fails the job |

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

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_hailcast.py` (vote H11): `icon_hailcast` for the driver, one public function per growth routine
(`terminal_velocity`, `vapour_density_difference`, `mass_growth`, `heat_budget`, `shed_water`, `melt_below_cloud`). Reused: `icon_switches.fmin_gf10`; ICON's constants from
`legoesm.constants`. RULE 4 search for this stage: `git grep -nE "hailcast|hailstone|wet_bulb|def _find_level|def .*interp.*pressure"` in `packages/`: the consumer
`icon_compute_hail_statistics`, `icon_cape_parcel._wet_bulb_C` (Egger/Joss formula, another one) and nothing that computes these routines.

`port/compare_port.py` compares it with the bank under `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`, x64, and glibc's `exp`, `log`, `log10`, `pow`, `sin` as host
callbacks. "Bitwise" in this file always means under these conditions. It compares the results of the six routines (eager and jit), the diameters with both thresholds, and from `trace/`
the column profiles, start values, number of steps, end values, and all 21 quantities of every step of the traced columns.

Audit record of the rules, evidence = the job lines under "Evidence of stage B":

| rule | source span | assumption (guard) | what the port writes | fails if |
|---|---|---|---|---|
| T1, T2 | all routines | real(8), glibc | `_pow(x, 2.0)`, `_exp` ...: module hooks, `jnp` functions by default | another libm: the module as shipped differs in the last bits |
| T3 | :598, :653, :702, :724, :772, :944 | constants only | Python doubles, same order of operations | a kind other than real(8) |
| T4 | :822 | second operand constant | `fmin_gf10(tsc, -1e-6)` | another compiler for NaN or signed zeros |
| T5 | :419-446 | pressure may be non-monotone | `_find_level`: all pairs tested at once, the first in ICON's search direction by `argmax`; a falling stone with ICON's `LEV = 2` finds nothing | - |
| T6, T8 | :383-395, :493-508 | 5 s step, 7200 s limit | `lax.scan` of 1440 passes; a stone with `time >= 7200` keeps its whole state | another step or limit: `_N_STEPS` must follow |
| T7 | :212, :344-353, :390 | half sums are the same three times | full-level height and wind formed once per column, `a + (b - a)*frac` | - |
| T9 | :1079-1090 | at most 11 passes | 11 passes, a column that has left the loop keeps its value | - |
| T10 | :855-888 | - | soaked water first, then the layer | - |
| T11 | :195-206 | first test `kk > KBAS` going up | cloud base = lowest level with cloud, the top level if there is none | - |
| T12 | :212-256 | recursion upward from the cloud base | `lax.scan` over levels, 0 below the base; the spacing is divided out above the base only | - |
| T13 | :397-404 | time only grows | `CLOUDON` is not stored: it is `time < updraught time` | a time that could decrease |
| T14 | :527-540 | sum downward from the cloud base, from 0 | ordered sum by `lax.scan` over the levels, 0 above the base | - |
| T15 | :317-341 | vote H4, H13, B2 | lowest pair ICON's two tests accept; else the level with the temperature; else no flight | ICON's result there is undefined |

| T16 | :507-508 | `TS` changes only in `HEATBUD`, once per step | `TSm1` is not stored: when a step begins it is the temperature of the stone | another place that changes `TS` |

One-site mutants of the port: `compare_port.py --mutants` changes one operation at a time, 27 sites, each must stop being bitwise. Two changes are not visible in the bank (job 11949939; vote C5): the limits 20, 65, 200
of the Reynolds number in the impact velocity moved by 1e-12 relative, and the limit `TSCELSIUS <= -5` moved by 1e-9 K, which matters only where the argument of the fit is below -1.6. Two others changed no
diameter (job 11949961): the history of the stone's temperature (T16, exact), and the test for a stone of water (see "Controls": `MELT` usually gives 0 as well).

Left out because nothing uses them (vote B3): `PC`, `ESATW`, `RHOOMGW`, the first `RE` in `TERMINL`, argument `DENSA` of `HEATBUD`.

### Evidence of stage B

Logs: `icon_port_jobs/scope2/nwp_hailcast/cmp_<job>.log`, commit 0e7bf0ca98 unless named.

| job | line |
|---|---|
| 11949930 | `RESULT port-vs-oracle (hard, libm=True): 6 cases, 46 arrays, 46 BITWISE, 0 differ` (the six routines, 600 points each, eager and jit) |
| 11949931 | `levels65: 42 of 42 arrays BITWISE, 48669 values` |
| 11949937 | `storm: 42 of 42 arrays BITWISE, 162141 values` |
| 11949938 | `regime: 42 of 42 arrays BITWISE, 144532 values` |
| 11949962, commit 4cccb846be | module as shipped (XLA's own functions, default flags), no gate: all diameters within 4.01e-14 relative of ICON's; single results of the routines differ more where a point sits on a threshold (fall speed 0.9 %, density of the new layer 2e-4) |
| 11950007, commit 76bc789937, all cases again | `RESULT port-vs-oracle (hard, libm=True): 9 cases, 172 arrays, 172 BITWISE, 0 differ` |
| 11950008, 76bc789937 | `RESULT mutants: 27 of 27 noticed; survived []` |
| 11950009, 76bc789937 | test file: `9 passed in 298.37s` |
| 11950011, 76bc789937 | `pytest --collect-only tests/atmosphere`: `14693/14747 tests collected (54 deselected)`, no error |

## Places that look wrong in ICON (the port follows ICON; reported to the coordinator)

Read in the source by the author of stage A; "measured" names the evidence.

1. :366, :493. The height of the stone is above ground, the height of the cloud base above sea level. Over terrain the stone stops far above the cloud base. Measured: `regime` column 10 (ground at
   3000 m, cloud base at 3354 m above sea level) ends the flight 3249 to 3342 m above ground.
2. :320-345. Unset variables are read if the embryo temperature is not met ("Undefined reads"). Measured.
3. :1087. The exit test of the wet-bulb iteration is the wrong way round: above 0 degC it leaves the loop when the relative change is still larger than 1e-4 and goes on when it is small. Below 0 degC the quotient is
   negative and all 11 passes run. Measured: the planted change `wet_bulb_exit` (never leave) changes the diameters.
4. :719-723. The Reynolds number of growth and heat budget multiplies metres and m/s with g/cm3 and divides by g/(cm s): 1e4 too small. Measured: at most 0.5 to 8.8 in the nine columns whose steps
   are banked (stones up to 5 cm), so the classes above 20 are practically never used. sqrt(RE) in the ventilation is 100 times too small; at a true
   Reynolds number of 1e4 the vapour fit gives 1.04 where it should give 64, the heat fit 1.05 where it should give 68.
5. :961-984. The heat budget mixes units in the same way: by unit count the conduction term is 10 times too large and the vapour term 1000 times too small for a dry stone; the melting
   arm above 0 degC (:982-985) has no time step, and its vapour term has the opposite sign of the arm below 0 degC (:978-980). By unit count only, not by an experiment.
6. :757-760. Vapour adds mass when the vapour density over the stone is larger than in the air (evaporation) and is cut to 0 when it is smaller (deposition), the reverse of the comment in :668.
7. :226. The liquid fraction falls over 5 K, but the range is 7 K (242.155 to 235.155 K): between 237.155 and 235.155 K it is negative. Above the cloud base the
   profile then falls back to the model's cloud water; at the cloud base itself the negative value stays (if the air there is above saturation, `RBAS .GT. RSA`).
8. :786-817. Just above a Stokes number of 0.1 the fits of the impact velocity are negative. For a stone at or below -5 degC, or a small ratio, the density of the new layer is then the
   power 0.44 of a negative number, NaN (five points of `massagr`); for a warmer stone the exponential fit gives the upper bound. Hidden by 4: it needs a Reynolds number above 20.
9. :195, :203, :493. A column without cloud but with an updraught time above the threshold ends the flight in the first step and returns the embryos almost unchanged. Measured: 5, 7.5, 5, 7.5, 10 mm in `regime` columns
   15 and 16, whose mean layer is too cold to melt them.
10. :240-254. Above the cloud base the adiabatic water is multiplied by the layer spacing and the profile is divided by it afterwards, except at the cloud base itself; the fallback to the model's
    cloud water (:246) is not multiplied but is divided, so it is too small by the layer spacing in metres.

11. :507-508, :961-964. `TSm1` is set to the new temperature at the end of a step, so the next step mixes the present temperature (weights 0.6 and 0.2) with that of ONE earlier step (0.2), not with
    "two passed time steps" as the declaration (:118) says. Read in the source; measured: storing the old `TS` instead of `TSm1` changes no diameter of `levels65` (job 11949961).
12. :1056-1074. First guess of the wet bulb in `MELT`: `b / LOG(a*eps/(r*p))` is a dew point in K, used as degC, and `gamma` is in Pa/K beside `delta` in hPa/K, so the guess is about the temperature of the air.
    With item 3 the loop then ends after its first pass: the wet bulb that melts the stone is 0.3 to 4.6 K above the converged one, and a stone of 20 mm ends 0.006 to 0.11 mm smaller; with the units repaired
    the first pass is within 0.3 K. Measured with the formulas alone: six layers of 283 to 303 K with 4 to 12 g/kg, 2500 m deep, 22 m/s (author, 2026-12-28).

## UNCOVERED

Coverage of the fixtures (gcov, `banked/coverage.txt`, job 11949791): every executable line of the seven routines runs. Branches never taken:

| line | branch | why |
|---|---|---|
| :72, :73, :383 | allocation checks of automatic arrays; loop arithmetic for a negative or zero step | compiler code, the step is the constant 5 s |
| :298, :973 | embryo number other than 1 to 5; growth regime other than 1 or 2 | cannot occur |
| :401 | time not above 0 | the time is at least 5 s there |
| :730, :788, :797, :806, :809, :815, :825, :951 | the last test of a chain that covers all numbers is false | only with NaN |

Not in the bank: a stone that is still in the air after 7200 s (the longest flight lasts 669 of 1440 steps); values of `TS`, `FW` or `D` that are NaN on input.

## Votes

Batches H (2026-12-25, H1 to H12 before the bank, H13 with review round 1): Claude / GLM / codex, majority wins. GLM's and codex's answers in full: one line per item, reasons shortened here.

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
| H13 a level exactly at the embryo's temperature: a) no hail, b) start at that level | b | b (the limit from both sides) | b (after ICON's search went on without finding another crossing) | b |

Batch B (stage B, 2026-12-25; B1 to B8 asked together with the first version of the port, commit 0e7bf0ca98). Claude / GLM / codex:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 ICON's literals: a) module constants, only `wdur_min_s` in the config, b) closure-like ones (gain 1.2, cap 2000 s, 0.2 g of water, embryos) as config fields too | a | a (literals of the source, not the namelist) | b (house rules) | a |
| B2 the levels enclose the embryo's temperature but rounding makes the start pressure that of the upper level: a) start at the level nearest in temperature, b) no hail | a | a (matches H13) | a (rounding should not suppress an embryo) | a |
| B3 values ICON computes and never uses: a) left out, b) kept | a | a | a | a |
| B4 time loop: a) scan of 1440 passes, state frozen after the exit, columns below the threshold frozen from the start | a | a | a | a |
| B5 name and arguments of `icon_hailcast`, returns `dhail` (..., 5) in mm: a) as written, b) other | a | a | a | a |
| B6 comparison: a) bitwise per value, NaN equals NaN, layer means where ICON set them, `undefined` against H4 and H13 only | a | a | a | a |
| B7 content of the test file: a) as proposed, b) also a crossing hidden by rounding (B2) | b | a (complete) | b | b |
| B8 chain with `icon_compute_hail_statistics`: a) maximum and mean, b) also the standard deviation | b | a | b | b |

Batch C (tests of stage B, 2026-12-25, commit 4cccb846be). Claude / GLM / codex:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 module as shipped (XLA's own functions) against the banked diameters, measured 4.0e-14 relative: a) 1e-9, b) 1e-12 | b | b (25 times the measured value; 1e-9 hides drift) | b (25 times the measured value) | b |
| C2 start height with the temperature of the start level moved by 1e-7 K: a) 1e-3 m, b) 1e-4 m (expected 1.5e-5 m) | b | b | b | b |
| C3 plausibility bounds: an embryo that starts at a level has more than 1 mm at the ground; largest diameter of `levels65` between 1 and 254 mm: a) keep, b) drop | a | a (catches m against mm) | a | a |
| C4 mutants run with 700 passes of the time loop (longest banked flight 669), after the unchanged port was bitwise with them: a) keep | a | a | a | a |
| C5 the two limits that the bank does not see: a) record | a | a | a | a |

Taken from the brief, not voted: names of files and directories, compiler flags, the r8 and coverage builds. Taken from ICON: `wdur_min` = 900 s, five embryos.

## Review record of stage A

Round 1, commit d2e0691757. codex (job 11949346): FIX, seven findings, all accepted:

| finding | settled |
|---|---|
| BUG: two planted changes of the ventilation limits left `AE`, `AH` unset, so they could be noticed for the wrong reason | replaced by changes of the coefficients (`ventilation_middle`, `heat_middle`); the author found a third of the kind (`re_200`), replaced by `impact_fast` |
| BUG: the control of the case `undefined` passed if any embryo moved, the poisoned variable itself counted | the 12 embryos without a start level and the 5 whose diameter changes must be exactly the lists in `fixtures.py` |
| BUG: the end values were not compared, and only diameters are compared with the unchanged file | end values are compared (layer means only where `MELT` ran); the diameters must follow from the traced end; two traced quantities are recomputed by ICON's routines; the claim is worded accordingly |
| BUG: NaN poison opens unset reads inside the growth routines | `undefined` uses 0 and 1; the `chk` build presets the local variables of all routines |
| RISK: coverage gate could pass with a routine that never ran | every line of every routine must run |
| RISK: snow was always half the cloud ice | varied level by level, one column with snow only, planted change `frozen_snow_as_ice` |
| NIT: ventilation claim, cloud base and fallback of the water profile | reworded, item 10 added to the list of doubtful places |

GLM (request nwp_hailcast_reviewA1_1, saw the harness but not `fixtures.py`): FIX, vote H13 b.

| finding | settled |
|---|---|
| BUG: nine INOUT arguments of `MASSAGR` go in as NaN, "GM1 = GM is the first act", so results would be NaN | refuted: `GM`, `GMW`, `GMI`, `DGMW`, `DGMI`, `DI`, `ANU`, `RE`, `AE` are assigned before any use (:694-752, `GM` at :736); measured: with NaN going in all results are finite except `D` and `DENSE` at 5 of 600 points |
| BUG: NaN results and an unused second threshold are printed, not judged | both fail the job now: NaN at exactly the 5 known points and no infinity; the second threshold must change columns, and only those with an updraught time between the two |
| RISK: swapped arguments of equal shape in the wrapper | a swap of temperature and pressure leaves no embryo a start level, which fails; the columns that ran must be those with `wdur` above the threshold (new check, terrain against `wdur`) |
| RISK: coverage gate; end values not compared | settled with codex's findings; the untaken branches are listed under UNCOVERED |
| RISK: integers, `DD`, `tk_embryo` are not poisoned; step buffer without a bound check | `DD`, `tk_embryo`, `IFOUT`, `kk`, `ITYPE`, `CLOUDON` are set before the first use for every embryo (:286-314, :375-377); the time loop has 1441 passes, the size of the buffer |
| RISK: item 3 of the doubtful places is not measured | the planted change `wet_bulb_exit` changes `MELT`'s results |

Round 2, commit 02053163e1. codex (job 11949393): FIX.

| finding | settled |
|---|---|
| BUG: the `chk` build still ran the case `undefined` with NaN in the unset variables, result discarded | the case is no longer run outside `trace` |
| RISK: the planted change `no_negative_water_cut` makes the cloud water negative, the impact velocity stays unset | replaced (`negative_water_cut`: cut to 1e-4 instead of 0). ICON itself reads the unset value if the cloud water is negative, but multiplies it with a NaN, so the result does not depend on it |
| RISK: whether `MELT` ran was inferred from its own output | taken from ICON's conditions (:517-522), and compared with where the layer means are set |
| NIT: six of the ten doubtful places need qualification | reworded |

Round 3, commit d77395c721. codex (job 11949788): FIX, everything earlier settled but two gates.

| finding | settled |
|---|---|
| BUG: the NaN gate counted NaN results instead of naming the points, and an infinity would have passed | the indices are compared, separately for `D` and `DENSE`; an infinity fails |
| BUG: the gate of the second threshold had only the upper bound | a changed column must have an updraught time above 900 s and at most 1500 s |

GLM (request nwp_hailcast_reviewA3_1, commit d77395c721): SHIP. Four remarks: layer means that ICON never sets are masked before the comparison (now said under "Undefined reads"); the NaN gate compares counts (the same
finding as codex's, settled); that no planted change leaves a variable unset has no gate (now worded as read, not measured); "never a reference" means for the port, the replay does compare the file (now said).
GLM has not seen the two gates that changed after d77395c721; codex has (round 4).

Round 4, commit 776857bc2b. codex (job 11949797): SHIP. No findings.

UNASKED in stage B (probe settings of tests and one simplification; the next vote can take them): the stored diameters are raised by 1e-3 mm in the test of `undefined`; the three-level column of the test of B2; the sizes of
the 27 mutant changes; `TSm1` is not stored (exact, T16).

## Remarks of the voters on the code of stage B

Asked for with the votes; this is not the review of stage D.

| who, on what | remark | settled |
|---|---|---|
| GLM, port at 0e7bf0ca98 | BUG: `base_height` is above sea level, `z` above ground; subtract the topography | refuted as a difference from ICON: ICON compares the two (:366, :493), item 1 of the doubtful places; `storm` has terrain up to 1500 m, `regime` up to 3000 m, and all steps and end heights are bitwise |
| GLM, the same | BUG: a stone outside the levels gets one more full pass | refuted: ICON does that (:395 sets the time, the pass goes on), rule T6; the number of steps is bitwise, and the mutant `last_step` changes diameters |
| codex, port at 0e7bf0ca98 (job 11949936) | no bug found by reading | - |
| codex, tests at 4cccb846be (job 11949985) | the number of mutants was taken from the table it checks | the test names 27 |
| codex, the same | the continuity test passes with constant heights or embryos that never start | the three must start, and the heights must be ordered |
| GLM, the same (request nwp_hailcast_voteC_1) | an empty table of mutants would pass; the continuity test does not check that the embryo moves | both settled with codex's findings: 27 is written in the test, and the three start heights must be strictly ordered |
| codex, the same | maximum, mean and deviation do not see a permutation of the embryos | the diameters are compared one by one |

## Stage C: smooth default

`IconHailcastConfig()` is the differentiable form, `ICON_HAILCAST_HARD_LIMIT` (all widths 0) is ICON. What differs, by how much, and what is not smooth, is in the module docstring. Files: `port/smooth_gaps.py` writes
`tests/atmosphere/icon_hailcast_smooth_gaps.json` (every embryo of the three driver cases, every element of the growth routines, 46 synthetic windows, one per switch, and three windows next to the places where ICON has NaN); `tests/atmosphere/test_icon_hailcast_smooth.py`.

Beyond a weight per IF, three things are carried or summed: the growth regime is a weight from 0 to 1; the stone ends in parts, over the steps in which it passes the cloud base; the column is worked out for every level that can be the
cloud base and averaged.

Facts met on the way:

- The bank is bitwise with the exp, log, log10, pow and sin of glibc 2.28 (the machine of stages A and B). glibc 2.39 differs in last bits, so the comparison must run on a python linked to 2.28.
- With `--xla_disable_hlo_passes=algsimp` the compiler of jaxlib 0.9.1 crashes (segmentation fault) on this module when the column is a constant of the program under `vmap`. The gap script therefore passes whole arrays, without `vmap`,
  and computes no derivatives; the tests take derivatives with XLA's own flags.
- ICON leaves the wet-bulb loop of `MELT` after its first pass where that pass ends above 0 degC, although the converged value can be below: the start of melting then depends steeply on temperature. The default is C1 there too, but over 0.05 K.
- The hard form has derivatives that are NaN; in single precision in most columns of the bank. The default has none.

Evidence (second machine; python 3.11, jax 0.9.1, numpy 2.4.3, glibc 2.28):

| check | result |
|---|---|
| `port/compare_port.py banked` after all changes for stage C | `RESULT port-vs-oracle (hard, libm=True): 9 cases, 172 arrays, 172 BITWISE, 0 differ` |
| `--mutants` | 27 of 27 noticed (nine runs of three) |
| 34 one-site changes of the smooth form (bridge, bands moved below the threshold, parts not reduced or forgotten, ice lost in shedding, regimes swapped, unsafe power, liquid fraction above 1, dew point without humidity, hard switches put back, default width, checks removed) | 34 of 34 make the test file fail; four passed at first, for which tests were added or tightened |
| test files `test_icon_hailcast_smooth.py`, `test_icon_hailcast_oracle.py` | `184 passed` |
| rule checks of the repository, on the merge with main 2ea55eff7a | `19541 passed, 3245 skipped` |
| `ruff check src packages scripts tests --select E9,F63,F7,F82` | `All checks passed!` |

GLM WAS NOT AVAILABLE for stages C and D (its tool does not exist on this machine; it read the finished module on 2026-12-28, last section before HANDOFF). A local model, Inkling 2 Mini, voted and reviewed in its place. It is weaker than GLM; the reviews below should be read with that in mind.

Vote D, stage C, before the code was written (the author's column written before the other answers were read):

| item | Claude | Inkling | codex | result |
|---|---|---|---|---|
| D1 end of the flight at the cloud base: a) C1 over one step, mean of the end states, b) a narrow band, c) linear crossing | a | a | a (the rest of a stone ends in the last state, so that the parts add up to 1) | a |
| D2 end of the updraught and the 900 s threshold: a) C1 over one step, b) exact | a | a | a (blend with the stored diameter) | a; which side of 900 s: E1 |
| D3 growth regime: a) a weight, b) a bool | a | a | a (complete wet and dry updates) | a |
| D4 fits by Best, Reynolds and Stokes number, ratios: a) `comparison_rel_width` 0.01 | a | a | a | a |
| D5 temperature limits: a) 0.1 K | a | a | a | a |
| D6 MIN, MAX: a) `limiter_rel_width` 0.01; clips at 0: `positive_part_rel_width` 0.01 of the size of the terms | a | a | a (one removed mass gives diameter and water fraction) | a |
| D7 cloud base: a) mean over the possible bases, weights above 1e-12 kg/kg, b) exact pick, c) weights below 1e-12 | a | a | c | a |
| D8 cube root at zero mass: a) C1 bridge, b) clip only | a | a | a (also for the ice diameter at landing) | a; landing: E5 |
| D9 exit of the wet-bulb loop: a) a weight "still running", b) exact | a | a | a (without dividing by the new value) | a |
| D10 start level, model top, all water in flight, 7200 s, interpolation: a) stay exact, listed as NOT SMOOTH, b) also smooth the end and the loss as water | a | a | b | a; the end and the loss as water at landing are smooth |
| D11 points where ICON's density is NaN: a) 100 kg/m3, b) NaN | a | a | a | a |
| D12 collection efficiency of ice: a) smooth in temperature, b) exact | a | a | a | a |

codex and Inkling named switches missing from the list (adiabatic water against `qc`, trigger of the rime density, ice in the layer, liquid fraction): all are smooth in the code; launch and ground `z > 0` are listed as NOT SMOOTH.

Vote E, stage C, on the places where the code differs from the text of vote D, each after a measurement:

| item | Claude | Inkling (two answers) | codex | result |
|---|---|---|---|---|
| E1 900 s threshold: a) the ramp starts at 900 s and ends 5 s above, so that exactly 900 s keeps the stored diameter as in ICON, b) it ends at 900 s | a | b (the reason given argues for a), a | a | a |
| E2 wet stone turns dry: a) band relative to the terms of the water balance, b) relative to the threshold | a | a | a | a; its size: vote F in round 6 below |
| E3 water and ice collected: a) the presence band is on the concentration in the air, b) on the collected mass | a | a | a | a |
| E4 start of melting: a) band in temperature, b) relative to the terms, which vanish together there | a | a | a | a |
| E5 ice diameter at landing: a) the power with slope 0 at 0, because such a stone counts as a drop anyway, b) the bridge of `MELT` | a | a | a | a |
| E6 stored diameter: a) hand-over that never exceeds the true maximum, b) smooth MAX, which creeps upward call after call (1 % measured) | a | a | a | a |
| E7 argument of the warm density fit kept in -3 to 10: a) hard corners, b) C1 joints | a, then b | a (names the corner as a risk) | b | b: the corner was confirmed by measurement |
| E8 tolerances of the tests: a) as proposed, b) the ties at 900 s tested on their own, windows over both joints of a band | a, then b | a | b | b |

Review of stage D:

| round, from | remark | outcome |
|---|---|---|
| 1, 2, codex (FIX) | height above ground compared with height above sea level; units and time step in the warm heat budget; negative cloud water at a base between 235.155 and 237.155 K | ICON's own arithmetic, bitwise; on the list "Places that look wrong in ICON" and now in the module docstring |
| 2, codex | BUG: the band at the end of the flight closes for a rising stone | confirmed; the band is the way of one step in either direction; window `rising_through_the_cloud_base` |
| 2, codex | BUG: parts of a stone averaged mass and water fraction, which loses water | confirmed; mass, water and volume are added; `test_parts_of_a_stone_add_up` |
| 2, codex | BUG: NaN derivative without humidity | confirmed, fixed, tested |
| 2, codex | BUG: hard corner of the argument of the warm fit at -3 | confirmed (vote E7), C1 now, tested |
| 2, codex | BUG: the docstring said the flight ends with the updraught | corrected |
| 2, codex | BUG: no windows for the density switch at -5 degC and the limit just below 0 degC; the regime was stored as 0 or 1 in the gap table | windows and tests added; the table keeps partial weights |
| 2, codex | RISK: window of the 2000 s cap inside its band; columns at 900 s left out of the derivative test | window 1970 to 2030 s, both joints and those columns tested on their own |
| 2, Inkling (two parts, no verdict) | weights of the cloud bases, parts of a stone, ties at thresholds, division by an updraught time of 0 | refuted: the weights and the parts add up to 1 (tested), ties are ICON's `<`, inactive columns get 2000 s |
| 3, codex (FIX) | BUG: slope at humidity 0 taken with the dew point of humidity 1 | confirmed (6 %), fixed |
| 3, codex | BUG: liquid fraction up to 1.005 in the band at 242.155 K | confirmed; never above 1 now; the largest gap of `storm` fell from 0.57 to 0.22 mm |
| 3, codex | BUG: a relative band is empty where both numbers are 0 (soaking) | true for every relative band of the shared helpers; listed under NOT SMOOTH |
| 3, codex | BUG: the exit between the two uppermost levels was not listed | listed |
| 3, codex | BUG: diameter of a stone from parts was the mean diameter | the diameter of the added volume now |
| 3, codex | BUG: rime switches where ICON has NaN had no gradient test | added |
| 3, Inkling (no verdict) | the test in flight for "all water" is hard | listed under NOT SMOOTH |
| 4, codex (FIX) | BUG: single-precision slope NaN at humidity 1e-20; infinite slope at fall speed 0 | both reproduced, fixed, tested |
| 4, codex | BUG: the end of the flight below the lowest full level was not listed | listed |
| 4, codex | BUG: three windows next to ICON's NaN without a recorded gap; two tests that could not fail | recorded (`PARTIAL` in the gap script); the tests fail now when the fix is taken out |
| 5, codex (FIX) | BUG: the key test of the gap file did not know the new windows | fixed |
| 5, codex | BUG: fall speed 0 in `melt_below_cloud` | documented: only an embryo that never started has it, and nothing uses its result (checked, values and derivatives) |
| 5, codex | NIT: mass = density x volume left out the points where ICON has NaN | checked there too for the smooth form |
| 6, codex (FIX) | BUG: the scale `fw + abs(left - fw)` of the water-fraction band has a corner in the band and closes the band for a stone that has just turned wet (`fw` = 0) | confirmed, 528 steps of the banked flights start so; new scale: the water plus a/(1 + a), a = share of the stone that the heat conducted at 1 K melts in one step (vote F: Claude A, codex A, Inkling A); window `first_water` |
| 6, codex | BUG: with `comparison_rel_width` alone at 0 the regime was tested on the clipped fraction | the unclipped one now, the same bits in the hard form; tested |
| 6, codex | BUG: no window for the ratio test of the wet-bulb loop | added; ICON's jump there is 1e-8 mm |
| 7, codex (FIX) | BUG: the clip at 1 lost the digits of a small water fraction in single precision | fixed, tested |
| 7, codex | BUG: no window for the cloud test above the cloud base | added |
| 7, 8, codex | RISK: with only `positive_part_rel_width` at 0 the two literals 0.333333333 and 0.33333333 give a jump of 1e-8 relative at 0.2 g of water | left: ICON's own shedding |
| 7, codex | NIT: a stone between the two uppermost levels ends its flight, it is not lost | docstring corrected |
| 7, Inkling (FIX) | the scale closes if the conductivity is 0 | refuted: its fit is 0 at -315 degC |
| 8, codex (FIX) | BUG: a sentence in the docstring of the C1 test | corrected |
| 8, Inkling | **SHIP** | none |
| 9, codex (FIX) | three docstrings: "a quarter" is "about a quarter"; derivative for a regime handed over as exactly 0 or 1; the gap script did not describe `PARTIAL` | corrected; no code changed |
| 10, codex (on the diff since round 9) | **SHIP** | none |
| author, after round 10, on a GPU | the derivative with respect to cloud water where there is none differed between GPU and CPU by up to 2e-4 (double precision): a wet stone of 900 kg/m3 has no room but a rounding error, whose sign chose the branch of `MIN(DGMW, room)` | a stone within 8 roundings of its mass of being full counts as full; vote G |
| 11, codex (FIX) | BUG: the jump of the derivative now sits at 8 roundings | inherent in a minimum of two numbers that vanish together, listed as NOT SMOOTH; settled by vote G |
| 11, Inkling (FIX) | the new test does not check the mass gained nor the derivative with respect to density; wording of "10 % to 200 %" | both added; reworded |
| 12, codex | **SHIP**, vote G: A | none |
| 12, Inkling (FIX, only LOW, no vote) | where do the 8 roundings come from | measured, below |

Vote G, a stone of 900 kg/m3 without cloud water: A) full within 8 roundings, B) as before, the rounding error decides, C) water enters with a weight that rises over a band of the room: no corner, but
stones fill up more slowly than in ICON, in every wet flight.  Claude A, codex A: **A**.  Measured over all steps of `storm`, `regime` and `levels65` (371000 stones and steps, 123477 of them full): the room of a full stone is at most
8 machine epsilons of its mass, and in double precision no other room is below 1e5 epsilons.  The diameters move by at most 7e-14 mm.  Before, 38 embryos of 530 had a derivative that jumped when the inputs moved by 1e-16 (by up to 1 % of its
largest value); two of them, in the column of `regime` with a level at exactly the start temperature (NOT SMOOTH, first item), still do and jump by more; the other 36 do not any more.

GPU (RTX 5090, jax 0.10.0) against CPU, the three driver cases, difference relative to the largest value: diameters at most 3e-14 in double precision (6e-13 mm) and 2e-5 in single precision (6e-4 mm), default and hard form;
derivatives with respect to temperature, cloud water and wind at most 3e-10 in double precision, 2e-2 in single precision.

How local the derivative is (double precision, change of the derivative relative to its largest value in the column, per embryo; range over the three cases and the three inputs):

| inputs moved by | median | 90 % | 99 % |
|---|---|---|---|
| 1e-5 of their values | 4e-4 to 9e-3 | 0.013 to 0.19 | 0.11 to 2.2 |
| 1e-4 | 4e-3 to 0.11 | 0.11 to 1.3 | 0.7 to 5.8 |
| none, but single precision | 8e-5 to 5e-3 | 5e-3 to 0.05 | 0.02 to 0.95 |

Single precision costs less than a change of the inputs by 1e-5: the bands crossed by a flight are narrow, not the arithmetic poor.

## Check on main of 2026-12-27

Codex, on the merge with main: `positive_part_rel_width` above 1 lets the clip of the water fraction at 1 reach a fraction of 0, so that a frozen stone gets water without heat (0.25 at width 2).
Fixed: such widths are refused, as in `icon_tmx.py`, `icon_les_metric.py` and `icon_sppt.py`; test `test_widest_clip_leaves_a_frozen_stone_frozen`.
Second round: at width 1 a fraction of 0.5 still becomes 0.625. This is the C1 bridge of the clip itself, at most 4/27 of the width (0.0015 at the default, only above a fraction of 0.99);
it cannot be 0 for a smooth clip. Recorded as a known difference in the docstring, with its size tested.
Third round: in a full stone (900 kg/m3) the repair of round 11 also caught NEGATIVE cloud water, which ICON takes out of the pores: density stayed 900 and the diameter shrank (0.056 mm in one step of
the example). Fixed, the rule holds for collected water >= 0 only; test `test_negative_cloud_water_acts_as_in_icon`. Fourth round: off a dry stone such water is a layer of 500 kg/m3 in ICON, 100 in the default; fixed over the `presence_width` below 0, so that the density of the layer is C1; same test. The hard form now also keeps a stored NaN, with ICON's own comparison.

## GLM on the finished module, 2026-12-28

On the merge with main eddb47e475. GLM (glm-5.4) read `icon_hailcast.py` in six pieces of at most 15 KB, each with the definition of every helper and with the ICON lines it translates, to compare term by term.
The first piece had been read without the ICON lines on 27 December (head 8459fcc28b, same code), and again beside them on 28 December.

| piece | verdict | findings |
|---|---|---|
| `heat_budget`, `_fraction`, `shed_water`, `_either` | CLEAN, twice | two low remarks of the first reading, no change: `shed_water` in the hard form expects water above the limit, as ICON's caller tests; `per_kelvin` has the scale of the freezing arm |
| `terminal_velocity`, `vapour_density_difference`, `melt_below_cloud` | CLEAN | none |
| `mass_growth`, `_ventilation`, `_impact_velocity`, `_rime_density` | CLEAN | none |
| `_column` | CLEAN | three low remarks, no change: `base` stays ICON's level, only the comparison with the traces reads it; saturation is infinite where the pressure of a level equals the vapour pressure to the last digit; the derivative of `cumprod` must be free of divisions, as it is (110 banked columns finite) |
| `_layer_means`, `_start` | two medium remarks, answered in the commit of this line; GLM's reply: text of PR 3135 | (1) "an embryo whose crossing rounding hides must give no hail": no change, this is vote B2; GLM's column starts within 0.03 m and 0.0013 Pa of each other in x64 and x32, without B2 only x64 would give hail. (2) An unused pair with two equal pressures gave NaN slopes (0/0): the denominator is guarded, test `test_start_has_finite_slopes_beside_two_equal_pressures` |
| `_find_level`, `_step`, `_fly`, `_landing`, `_larger`, `icon_hailcast` | CLEAN | none |

Checks of the author on the same commit (x64 and x32 = session with and without 64-bit numbers):

| check | result |
|---|---|
| test files of the module | `181 passed` (smooth form) and `9 passed` (bitwise, 172 arrays), both with `JAX_ENABLE_X64=1` and `=0` |
| columns whose derivative is not finite, of the 110 banked ones, `undefined` included, reverse mode | ICON's form 110, the default 0, in x64 and in x32 |
| 16 variants of one banked column in which little or no hail grows (updraught 0 s or 900 s, no cloud, no vapour, calm, downdraught, too warm, too cold, isothermal, thrown out of the top, ground at 9000 m, larger stored value, model top at 0.1 hPa, humidity 1e-20 at every level) | value and derivative finite in x64 and x32; derivative exactly 0 where no embryo starts; diameters within 0.06 mm of ICON's form (0.11 mm where hail grows) |
| fall speed near the ground, 5, 10, 20, 50 mm | 7.2, 11.4, 18.1, 28.6 m/s; a sphere of drag 0.6: 9.0, 12.8, 18.1, 28.6 |
| saturation vapour density over ice at 273.155 K | 4.85 g/m3 |
| derivative of the default in single against double precision, nine inputs, change relative to the embryo's largest slope (`storm`, `levels65`) | median 1e-3 to 5e-3, 90 % 0.015 to 0.05; largest 15, where the slope is next to nothing (5e-5 mm per kg/m3 of air density, one embryo of `storm`), and 5.8 among larger slopes: the fifth embryo of the fourth column of `levels65` has slopes 2 to 7 times too large in single precision (reason: "How local the derivative is" above) |
| the same column in double precision, derivative with respect to ice at the six levels with the largest slopes, against central differences | equal within 2e-6 |

## HANDOFF

Branch `feat/icon2-nwp_hailcast`. Trees: `_icon2_nwp_hailcast_edit`, `_icon2_nwp_hailcast_job`. Logs, prompts, answers: `icon_port_jobs/scope2/nwp_hailcast/` (`push.sh` commits, pushes and moves the job tree;
job ids in `jobs.txt`).

Stage A done: harness, bank (job 11949791, `ORACLE_BANKING_RUN_DONE`, 53 of 53 planted changes, control builds bitwise), replay (job 11949796, `ORACLE_JOB_DONE`), votes H1 to H13, review rounds 1 to 4 (codex: SHIP on 776857bc2b; GLM: SHIP on d77395c721).

Stage B: the port, `port/compare_port.py` and `tests/atmosphere/test_icon_hailcast_oracle.py` are written; every banked array is bitwise (172 of 172, job 11950007 on 76bc789937; later commits change only this file; jobs under "Evidence of stage B").
Votes B1 to B8 and C1 to C5 are in the tables; no vote is open.

Stages C and D: `## Stage C: smooth default`. No vote is open. The module is standalone: nothing calls it.

OPEN FOR COORDINATOR: the list "Places that look wrong in ICON".
