# ICON upper-atmosphere ion drag, molecular diffusion, friction, and the arithmetic around them - ForTress rules (CLAUDE.md RULE 6)

Scheme key `upatmo_drag_diffusion_inputs`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/upatmo/physics/`. The sha256 of every file and of every copied span is in `banked/extract_manifest.txt`.

Status: **stages A to D done, and the repair after the first independent audit** (D: review of the whole branch and pull request): compiled oracle; a JAX port whose hard form (ICON's branches as they are) is bitwise equal to the bank under the two conditions
named in "The port"; the smooth differentiable default with its recorded gaps, physics contract and parameter spec. Nothing is wired.

What the code does, on (column, level) arrays with level 1 at the model top:
- `iondrag`: wind tendencies by ion drag, a 2x2 semi-implicit system per cell with a drag part and a Lorentz (Hall) part (Hong and Lindzen
  1976, three solar activities), and the heat from the lost kinetic energy (Joule heating);
- `vdf_mol`: molecular diffusion of temperature, u, v and tracers, one tridiagonal solve each; viscosity 1.87e-5 (T/273.15)^0.69, Prandtl number 0.72
  for temperature, time weight 1.5 (over-implicit), no flux at the two ends of the level range;
- `fric_heat`: heat from the same viscosity acting on the vertical wind shear, with an optional part from the temperature gradient (off by default);
- the interface: dry air mass and heat capacity; N2 as the rest of the other gases, volume mixing ratios and column amounts; gravity with the
  deep-atmosphere factor; the factor that weakens the standard short-wave heating above 70 km; the sum of all temperature tendencies; the Exner
  pressure tendency; the update of water vapour with a clip at zero.

ICON uses all this only when its upper-atmosphere physics is switched on (off by default), from 75 km (diffusion), 80 km (ion drag) and 85 km (friction)
upwards (`mo_upatmo_impl_const.f90:248-250`).

## Scope: the routine table

`docs/icon_port/schemes/upatmo_drag_diffusion_inputs.json`, one row per routine.

| routine | file:line | decision |
|---|---|---|
| `iondrag` | iondrag:81 | port |
| `vdf_mol` | vdfmol:72 | port |
| `fric_heat` | fric:25 | port |
| `update_diagnostic_variables` | diag:62 | port the arithmetic: :288-338, :349-353, :457-469, :518-520, :537-562 |
| `init_upatmo_phy_nwp` | setup:49 | port the arithmetic: :187-194, :208-220, :227-240 |
| `finalize_upatmo_phy_nwp` | setup:330 | not applicable: status flags |
| `nwp_upatmo_interface` | interface:93 | port the arithmetic: :963-1035, :1153, :1161-1198 |
| `nwp_upatmo_update` | interface:1439 | port the water vapour update :1817-1851 (vote A12) |

`mo_upatmo_interface.f90` holds no routine. Constants the spans use come from `mo_upatmo_phy_config.f90` (:1397-1453 molar-mass factors, :1057-1138
coupling factor) and `mo_upatmo_phy_chemheat.f90` (:57-59 the 70 and 80 km of the efficiency ramp and its minimum 0.23), copied the same way.

Left out: time interpolation of external gas data, `o3_pl2ml` (already ported as `ozone_icon_nwp.o3_pl2ml`), the sums of the wind and vapour
tendencies (interface:830-855, :1065-1081, vote A2: a caller adds the arrays), cell-to-edge interpolation, halo exchange, two-state
storage, dates, messages. The kernels of the radiation group are the schemes `upatmo_nlte_co2_o3_ir` and `upatmo_rad_srbc_euv_no`.

Search for existing code (RULE 4), edit tree at 20e33182ee, 2026-12-24:
- `grep -rnIl -i -E "iondrag|ion.?drag|joule.?heat|hong.{0,8}lindzen|vdf_?mol|upatmo|deepatmo" packages src scripts tests --include=*.py`: three files,
  all "friction drag" or an ocean script. No ion drag, no upper-atmosphere code.
- Molecular viscosity: a constant viscosity option of two dynamical cores (`les/compressible_euler_plane.py`, `gcm/compressible_euler.py`, off by default)
  and a constant in `hines.py:99`. No temperature-dependent column scheme.
- Tridiagonal solver: `legoesm.timestepping.tridiagonal.thomas_solve`, used by the ported ICON turbulence. Its default order (`"normalised"`) is ICON's here
  (rule T6): stage B uses it, the comparison is bitwise.
- Constants: `M_air_ecrad` and `M_gas_ecrad` hold ICON's amd, amo3, amco2; `M_o2_icon`, `N_A_icon`, `R_d_icon`, `g_icon`, `T_freeze` exist. Missing in
  `legoesm/constants.py`: ICON's argas 8.314472, amo 15.9994, amno 30.0061398, amn2 28.0134; cpv 1869.46 is private in `icon_aes_graupel.py`. Stage B added
  `R_gas_icon` (the same line as on the branch `upatmo_rad_srbc_euv_no`), `M_o_icon`, `M_no_icon`, `M_n2_icon`, `c_pv_icon`.
- Stage B, at bbedc2e373: `grep -rnI "def .*(viscosity|sutherland)"` in packages: ocean only; `"def .*(dry_mass|layer_mass|column_density|number_density|vmr)"`: global masses of the dynamical cores, the
  half-layer ozone column of the Cariolle scheme, unit conversions of radiation: none is this arithmetic; `exner.{0,20}tend` one file (`scm_forcing.py`), another equation; running sums: two private helpers
  (`ozone_icon_nwp._running_sum`, `mynnedmf_wrf._cumsum_seq`), not importable (vote B15). MAX and MIN are `icon_switches.fmax_gf10`, `fmin_gf10`; the glibc hooks are those of `aes_muphys/port/compare_port.py`.

## The oracle

| file | role |
|---|---|
| `extract.py` | checks the sha256 of 16 ICON files and copies 21 line spans byte for byte into include files |
| `stubs.f90` | storage types with ICON's component names, no arithmetic |
| `oracle_wrapper.f90` | BIND(C) entries: ICON's names for the C arrays, loop bounds of one block, optional arguments; two loops over the gases; no arithmetic |
| `fixtures.py` | the synthetic cases (numpy only) |
| `run_oracle.py` | `fixtures`, `sensitivity`, `facts`, `compare`, `coverage` |
| `scripts/cluster/icon_physics/build_run_upatmo_drag_oracle.sbatch` | builds and runs everything; ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `fixtures/<case>.npz`, `fixtures/meta.json`, `manifest.txt`, `extract_manifest.txt`, `facts.txt`, `coverage.txt`, `minmax_sites.txt`, `libm_calls.txt` |

gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28. The three kernels, `mo_upatmo_impl_const.f90`, `mo_turb_vdiff_params.f90` and the constants modules are
compiled unmodified; `mo_math_constants.f90` is iconmath a66ba16b, the commit ICON pins.

## Fixtures

In a file: `in_*` = arguments as passed, `out_*` = results. Index arguments are 1-based. When `meta.json` lists `calls` for a case, ICON was called once
per label with these changes to `in_*`, and `out_*` has one row per label in that order. Every output starts as -999 (error codes too): the kernels
return 0 outside their level and column range, the interface spans leave the caller's -999 there (checked cell by cell in every run).
Note ICON's names: `pvom` is du/dt, `pvol` is dv/dt.

| case | calls | content |
|---|---|---|
| `constants` | - | option numbers, 21 constants, the factors of the six gases, the three coupling factors, as compiled |
| `iondrag_columns` | 6 | 24 columns x 45 levels, 0 to 400 km, latitudes -86 to 86 degrees; 3 solar activities x steps of 300 and 1800 s |
| `iondrag_edges` | 5 | 11 latitudes (0, -0, both sides of 90 degrees, near 0) x 21 heights (0 to 2000 km, the heights of the drag table, both neighbours of 55 km) x humidity 0 and 0.04; zero and signed winds; steps 0.001, 300, 1e5 s |
| `iondrag_options` | 16 | 8 x 10; ten level and column ranges, invalid activity, with and without error code |
| `iondrag_55km` | 3 | exactly 55 km: ICON's 0/0. **Hard form only**; compare where the result is NaN, not which NaN (vote A6) |
| `vdfmol_columns` | 3 | 24 x 45, 60 to 400 km, 2 tracers; steps 60, 300, 1800 s |
| `vdfmol_edges` | 3 | 9 x 12: uniform profiles, one hot layer, 100, 273.15 and 3000 K, humidity 0, 0.04 and 0.5, still air; steps 0.001, 300, 1e5 s |
| `vdfmol_options` | 12 | the ten ranges of `iondrag_options` |
| `vdfmol_one_tracer`, `_no_tracer`, `_klev2`, `_klev1` | 1 each | ICON's own tracer count, none, two levels, one level (ICON returns zeros) |
| `vdfmol_small_pivot` | 10 | the second of three columns has a vanishing pivot in the T or u equation, first or later level (negative molar mass, step solved for with + - * / sqrt): error code and what ICON leaves behind for all columns |
| `fric_columns`, `fric_edges`, `fric_klev2`, `fric_klev1` | 3 each | heat-diffusion option absent, off, on |
| `fric_options` | 21 | the ten ranges, with and without the option |
| `air_columns` | 9 | `kstart_moist` absent, -3, 0, 1, 20, 44, 45, 99; cloud water and ice also above that level, where ICON ignores them; humidity up to 0.97 |
| `gas_signed_zero`, `qv_update_signed_zero` | 1 each | added in stage B, review round B1: layers without mass and negative N2, so that amounts of -0 appear, also in the first layer; humidity and tendency of -0, where the clip decision `mv < -dmv` meets equality |
| `gas_columns`, `gas_klev1` | 2, 1 | six gases; sums above 1 (negative N2), N2 exactly 0, N2 only, layers without mass; the N2 input slot is noise ICON must overwrite |
| `setup_ramp` | 3 | 70 and 80 km with both neighbouring doubles, inside, below, above; chemical heating on and off; shallow and deep gravity |
| `merge` | 8 | twelve random tendency fields over five decades, some cancelling; each group on or off, different level ranges |
| `exner` | 10 | temperature and vapour, one of them, none; the three coupling options; level ranges |
| `qv_update` | 8 | 12 columns named in `fixtures.py`: conserving, clipped, not conserving, dry, below the floor, exactly at the clip; one call with only the column whose layers are all exactly at the clip (ICON does not count that as clipped) |
| `chain` | 1 | 8 x 30: one composed step with ICON's hand-over from routine to routine; all intermediate results are banked |

The columns are synthetic air (hydrostatic, 0.032 Pa at 100 km, half of them with deep-atmosphere gravity), not a climatology. Random inputs are rounded to 7
digits; edge values are exact; the banked inputs are what counts.

Size: 29 files in `fixtures/`, 1.12 MB banked in total, 140 compiled calls (the constants and the composed step count as one each).

## Controls

Job 11943248, commit d204707448; log `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_drag_diffusion_inputs/oracle_11943248.log`,
last line `ORACLE_JOB_DONE`. "Bitwise" here means equal bytes, without any condition.

| control | decisive log line |
|---|---|
| coverage build | `compare fix_oracle vs fix_cov: 106/106 output arrays bitwise equal -> BITWISE` |
| `init` build: local variables preset (signalling NaN, -99999, .TRUE.), array bounds checked | `compare fix_oracle vs fix_init: 106/106 ... -> BITWISE`: these presets show no banked result that depends on an unset variable |
| `r8` build: `-fdefault-real-8` | `compare fix_oracle vs fix_r8: 106/106 ... -> BITWISE`; the two libraries have the same hash (`224c8d73ef00e208`): there is no single-precision literal in the compiled code |
| committed bank | `compare fix_oracle vs fixtures: 106/106 ... -> BITWISE`; `banked manifest: fixture, harness and oracle library hashes agree with this run`; `banked text: 0 of 5 banked listings differ` |
| one changed bit; a truncated coverage listing | `control: the comparison sees one changed bit in one cell`; `control: a truncated gcov file is rejected` |
| each real input times 1 + 1e-6, pairs of inputs swapped, `kstart_moist`, ice dropped | `sensitivity: 79 of 79 changes are visible -> ALL SEEN; the N2 input slot is not read` |
| level and column ranges | `options: 23 calls with a level or column range equal ICON on the cut-out sub-array` (bitwise; calls without a restriction are compared too, but not counted) |
| cells outside the loops, error codes, finite results | checked in every call of every build; a difference stops the run |
| closures that do not use a port; each stops the job when it fails | `facts iondrag: kinetic energy change + heat <= 2.2e-16 of the largest change` (limit 1e-12); `facts vdf_mol: column sum of (layer mass x tendency) <= 4.3e-09 of the sum of absolute values` (limit 1e-6); the factor 2 of finding F6 (limit 1e-6); NaN in all 27 cells at 55 km; ICON's flag for the clip is 0 when every layer is exactly at the clip |
| repeated call | `iondrag_columns: first call vs repeated as the last call: BITWISE` |
| a failed gate stops the job | seen for real in job 11942482: `GATE FAILED: facts`, last line `ORACLE_JOB_FAILED` |

The bank was made by job 11942656 (`FIRST_BANK=1`, commit 3210f12949) and again, with the two signed-zero cases, by job 11943247 (48b0a5a102); the files of the other 26 cases are byte for byte the same. An edit of a harness file needs a new bank, because the manifest holds their hashes.

Plausibility (medians over the synthetic columns, 300 s, `banked/facts.txt`): ion drag 0.015 m/s/day between 80 and 120 km, 280 between 120 and 160 km, 1850 above 250 km, with 0.0003, 35
and 220 K/day of Joule heating; molecular diffusion changes the temperature by 1.6 K/day between 1e-3 and 0.1 Pa and by 1700 K/day between 1e-5 and 1e-3 Pa, friction by 0.2 and 120 K/day.

## Findings about ICON (facts, no change made)

Measured numbers are in `banked/facts.txt` (printed by `run_oracle.py facts`).

- **F1 Ion drag does not stop when its start height is above the model top.** `mo_nwp_upatmo_interface.f90:360-364` says that ICON passes levels 1 to 0 in that
  case and every process returns zeros. `vdf_mol` and `fric_heat` do. `iondrag` clamps the end level to 1 (`iondrag:160`) and returns only if start > end, so
  it computes the top layer: 8 of 8 columns get a tendency.
- **F2 The Lorentz term is only usable high up.** It is 0/0 where the geopotential is exactly 55 km times gravity (all 27 values of each tendency are NaN),
  negligible between 30 and 80 km, and its coefficient grows by orders of magnitude per kilometre below that (7e-4 1/s at 26 km, 9e-3 1/s at 25 km from the formula, normal activity),
  so the implicit step takes most of the wind away: one step leaves less than half of the speed up to 25.0 to 25.3 km (300 s, low to high activity) or 25.7 to 26.0 km (1800 s) at latitudes 0.7 and 1.5, 1.4 to 1.5 km lower at latitude 0.01, and at least 99 % above 27.1 km (looked at up to 100 km).
  The term is zero at the equator (`port/ion_drag_low_levels.py`, job 11948345; far down it leaves a third, 1 - 1/1.5, because of the time weight). In the bank the median share left is 0.35 to 0.38 between 23 and 25 km and 0.89 to 0.96 between 25 and 27 km for 300 s, 0.33 and 0.43 to 0.57 for 1800 s. The median wind tendency on the synthetic columns is 2300 m/s/day between 20 and 30 km and 3200 m/s/day below. ICON's default start height is 80 km; the namelist allows a lower one.
- **F3 Humidity enters the Joule heating twice.** `iondrag:231` divides by `(1 + vtmpc2 q) cp`, but the caller passes `cp = cpd + (cpv - cpd) q`
  (interface:423, diag:325), which is already `cpd (1 + vtmpc2 q)`. At the humidity of these heights this is nothing (0.0009 % at q = 1e-5).
- **F4 `fric_heat` with the heat-diffusion option uses the wind for the temperature at the lowest level** (`fric:146`, compare :141), and the option's unit is wrong: it
  adds K^2 where the frictional part has m^2/s^2. Off by default (`mo_upatmo_nml.f90:417`). Ported as it is.
- **F5 Dead error branches.** v and the tracers use exactly the matrix of u, so their small-pivot branches in `vdf_mol` can never be taken.
- **F6 The water vapour update does not conserve water vapour.** After the clip, ICON spreads the column sum of the changes, `sum_dmv`, over the layers. Its comment
  (`interface:1782`) subtracts it, the code (:1848) adds it, so the column changes by 2 x `sum_dmv` instead of 0 (for a column with less vapour than the floor of
  2.2e-13 kg/m2 the factor is between 1 and 2). Measured: a conserving tendency that
  removes 1.5 times the vapour of one layer (clipped): +15.1 % of the column vapour; a tendency that adds 10 % and is not clipped: +20.0 %; one that is neither conserving
  nor free of clips: -137 %, and the new humidity is negative. A conserving tendency without a clip changes nothing beyond round-off, and that is what `vdf_mol` delivers.
- **F7 PLAUSIBLE, not confirmed: the Hall part of the ion drag turns the wind the wrong way.** ICON uses the dip angle atan(-2 tan(latitude)) (`iondrag:204`), so in the
  northern hemisphere an eastward wind gets a southward push, the same sense as the Coriolis force (10 of 10 cells). The Hall force J x B with J = sigma_H b x (V x B) and
  a field that points down in the north gives a northward push. Largest Hall coefficient: 3.4e-5 to 6.2e-5 1/s at 137 km. codex worked out the
  same direction independently. Hong and Lindzen's paper was not at hand, so their sign convention is unknown.
- **F8 Ion drag sees too large a height in a deep atmosphere.** It takes geopotential above ground / gravity as the height above ground (surface at sea level assumed here). With ICON's deep-atmosphere terms the geopotential is g0 z / (1 + z/a)
  (`mo_vertical_grid.f90:2515`) and gravity g0 / (1 + z/a)^2, so the quotient is z (1 + z/a): 1.3 % too high at 80 km, 4.7 % at 300 km.
- **F9 Single precision** (the port; ICON runs in double). Ion drag, measured with `port/ion_drag_low_levels.py` (job 11948345: every 0.1 km from 5 to 100 km, every 1 km to 400 km; steps of 300 and 1800 s,
  three activities, latitudes 0.01, 0.7 and 1.5, wind (80, -35) m/s, gravity 9.80665; heights are geopotential / gravity). Every height given is the highest one at which the failure occurs, a range is over the activities; it depends on step, wind, gravity, latitude and result, and below it not every cell fails. All numbers that are not finite are NaN, none is infinite. With h the Hall coefficient, 1e19 1/s at about 12 km and 1e49 1/s at the ground, and w = 1.5 dt h:
  - *NaN* up to 12.5 to 12.7 km (300 s) or 12.6 to 12.9 km (1800 s): h w u overflows in the numerator (3.4e38). This limit depends on the wind;
  - *exactly 0 without a warning* above that, up to 12.9 to 13.0 km (300 s) or 13.3 to 13.4 km (1800 s): 1 / (1 + w^2) falls below the smallest normal number, 1.2e-38, and counts as 0. The right tendency takes two thirds of the wind away in one step. The formula for h alone, in plain Python (`hall_formula.log` in the log folder), gives the same heights to 0.1 km
    (at most 13.0 and 13.4 km for the zeros, 12.7 and 12.9 km for the NaN). In the bank's `iondrag_columns` du/dt is wrongly 0 in 15 of 6480 cells, at 12.5 to 13.1 km, and NaN in 411, at 1.4 to 12.6 km;
  - *derivatives fail where the wind tendencies are right*: those of all three results by gravity and geopotential are NaN up to 18.8, 20.1 and 21.4 km (low, normal and high activity, reverse mode). This is not the Hall term but the drag table: exp(-s) of its highest layer, s = (height - c) / (d height + e),
    overflows for -s > 88.7, which is below 18.8, 20.1 and 21.4 km. The drag itself is right, exp(-inf) = 0; its derivative is 0 times infinity. The step, the wind and gravity do not matter. Forward mode multiplies exp(-s) by the change of s first, so the product overflows a little higher: up to 19.4 to 22.0 km for the derivative by gravity (a change of 1 m/s2; job 11947329 lists the inputs one by one). The derivatives of the wind tendencies are more than 1 % off themselves up to 22.7 km (and once higher, see below); where they are finite and the value is right, the error is never above
    1 % of the largest derivative of the same tendency (for relative changes of the inputs) in the same cell. In forward mode the derivatives by u, v, qv and cp are NaN up to 18.8 to 21.4 km as well when tangents of all inputs are given (0 times infinity). In reverse mode those of the heating are wrong up to 13.4 to 13.9 km, half a kilometre above the zeros. In the bank: du/dt finite and its derivative by geopotential NaN in 28 to 45 of 1080 cells per call, up to 21.1 km.
    Above 23 km one of 19260 derivatives of dv/dt by gravity and geopotential is more than 1 % off itself, at 59.9 km, where it is 5.5e-4 of the largest one, and none of du/dt;
  - *Joule heating* is a small difference of large terms where only the Hall part acts: between 29.0 and 67.9 km cells with at most 4.3e-13 K/s are more than 1 % off, 0 or slightly negative (-1.2e-17 K/s), and the error of derivatives of the heating exceeds 1 % of the largest one up to 66.5 km.

  A guard of the table alone was tried in the throwaway tree, `_exp(jnp.minimum(-s, 20.0))`: every result stays bitwise ICON's (job 11947933, 295 arrays), and the derivatives are finite above 13.7 km, but WITHOUT A WARNING wrong up to 18.4 km (300 s) or 18.9 km (1800 s), by more than 1 % of the largest (job 11947934):
  there 1 / det^2 with det about w^2, which the derivative of 1 / det needs, falls below the smallest normal number (`hall_formula.log`: up to 18.4 and 18.9 km). NaN is the better answer, so this guard is not in the port (vote R5); only together with a cap on the Hall coefficient (vote R1, option B) would it make float32 right there.
  In `iondrag_options` (75 to 400 km) the ion drag is accurate to 9e-6 of the column's largest value. Documented and not guarded: votes S7, R1 and R5. In float64 the values and derivatives of every banked cell and of the whole scan are finite.
  The diffusion forms (new - old) / dt, so its error is the rounding of the field itself over dt. On `vdfmol_columns` this is up to 3e-4 of the column's largest value, 4e-5 K/s for a step of 60 s.
  On `vdfmol_edges`, whose nearly uniform columns have next to no tendency, the error is all there is: up to 0.49 K/s for a step of 0.001 s (job 11943271). A uniform profile gets 1.5e-7 to 4e-6 of the field
  per step down to 1e-10 Pa and 1e-5 at 1e-11 Pa (job 11945130, 300 s). In still thinner air the 1 of the matrix is lost next to the diffusion part: that part is at most 2.0e6 in the bank for 300 and 1800 s (lowest pressure 6e-11 Pa), and 3e7 at 1e-12 Pa;
  the error there is 2e-4 to 7e-4 of the field per step, a quarter of it at 1e-15 Pa, and all of it in codex's two layers at 2e-13 Pa. In double precision the same happens beyond 1e16, below about 1e-21 Pa.
  Derivative of the clip in single precision: one layer of 1 kg/m2 that keeps 1 % of its vapour, 300 s, powers of ten of the humidity (job 11944031): both modes right from 1e-6 to 1e-34 kg/kg; forward NaN and reverse right at 1e-35; both
  finite and wrong, 1.00 dt for 1.26 dt, at 1e-36 and 1e-37 (the log prints derivatives divided by dt), where the tendency itself (3e-39 1/s and less) is below the smallest normal number, 1.2e-38, and the layer counts as unchanged.

## Translation facts

Read from gfortran's own expression trees (`-fdump-tree-original`, directory `tree/` of the oracle job) and the object listings in `banked/`.

| id | Fortran pattern | site | what the compiler evaluates |
|---|---|---|---|
| T1 | `a * b * c`, `a + b - c` | everywhere | left to right as written; only the two operands of a product or a sum are swapped |
| T2 | `(3.5 * x)**3` | iondrag:217 | `__powidf2(y, 3)` = y * (y * y), the same bits as (y * y) * y |
| T3 | `x**2` | iondrag:222, fric:136, :144, :149, setup:213 | x * x |
| T4 | `SUM(za(:) * EXP(zb(:) * zcons4(:)))` | iondrag:214 | running sum from 0 in table order, then times 5e-10 |
| T5 | `-_wp * TAN`, `-zdrag * zaux3 * u`, `-zcoef * zdrag * ...` | iondrag:204, :224-227 | the minus sign goes in front of the finished product: matters only for the sign of a zero |
| T6 | `zgam = zinvpr * zc / zbet`, `zbet = zb - zinvpr * za * zgam`, `zut = (zr - zinvpr * za * zut_above) / zbet` | vdfmol:259-270 | `(zinvpr * zc) / zbet`, `zb - (zinvpr * za) * zgam`; every division is by the pivot, no reciprocal is stored. u, v, tracers: the same without `zinvpr` |
| T7 | right-hand side | vdfmol:227-236, :298-307 | inside: weight * (three terms); the two end levels are written differently, `(1 + w * zlb) * x + w * zlc * x_next`: not the same rounding |
| T8 | `zla = -zrwp * (zg * zhh)` inside, `-zrwp * zg * zhh` at the last level, `zlb(1) = zrwp * zg * zhh` | vdfmol:193-203 | inside and end levels associate differently |
| T9 | `1.87E-5 * EXP(0.69 * LOG(inv_tmelt * T)) * g * rho` | vdfmol:183, fric:98 | glibc `log` and `exp`; `inv_tmelt` = 1/273.15 is a rounded constant, not a division by 273.15 |
| T10 | `0.5 * inv_Pr * (a + b) * g / cp` | fric:135 | the constants are folded first: (a + b) * 0.69444444444444442 * g / cp |
| T11 | `1 - fac * MIN(1, MAX(0, scale * (z - 70 km)))` | setup:236 | `maxsd`, then `minsd`; `scale` = 1/10000 and `fac` = 1 - 0.23 are rounded constants |
| T12 | `mass2mol = factor / 10`, `mass2mol * gas * mdry` | diag:520, :542 | the division by ten is a rounded number of its own |
| T13 | Exner tendency | interface:1165, :1180, :1192 | three different orders: `(k * ex) * (cpl * dT / T + dq / (b + q))`, `k * ex * cpl * dT / T`, `k * ex * dq / (b + q)`, with k = rd/cpd and b = 1/vtmpc1 rounded constants |
| T14 | sum of the tendencies | interface:976, :1022 | running sum from 0 in ICON's order: diffusion, friction, Joule; Schumann-Runge, non-LTE, extreme UV, NO, chemical, `(effrsw - 1) * (cvd/cpd) * sw`, `(sclrlw - 1) * (cvd/cpd) * lw` |
| T15 | `dt * ddt_qv * airmass`, `dmv + mv * sum_dmv / mv_tot` | interface:1828, :1848 | `(dt * ddt) * airmass`; `(mv * sum) / total`; the sum takes the unclipped change first and then the correction `- (mv + dmv)` |
| T16 | level range | iondrag:153-164, vdfmol:134-146, fric:64-76 | static; a range is ICON on the cut-out layers alone (checked on 23 calls, bitwise) |

Run-time library calls: `tan`, `atan`, `sin`, `exp` (iondrag), `exp`, `log` (vdf_mol, fric_heat). `iondrag_edges` holds negative zeros in its results.

The branches on traced state are listed under "The smooth default".

## The port (stage B, hard form)

| file | role |
|---|---|
| `packages/atmosphere/legoesm/atmosphere/physics/icon_upatmo_drag_diffusion.py` | `icon_ion_drag`, `icon_molecular_diffusion`, `icon_friction_heating`; `icon_dry_air_mass_and_cp`, `icon_n2_mass_mixing_ratio`, `icon_gas_columns`; `icon_upatmo_gravity`, `icon_shortwave_efficiency`; `icon_total_temperature_tendency`, `icon_exner_tendency`, `icon_vapour_update`; `IconUpatmoDragConfig`, `UpatmoTendencies` |
| `packages/core/legoesm/constants.py` | five new constants: `R_gas_icon`, `M_o_icon`, `M_no_icon`, `M_n2_icon`, `c_pv_icon` |
| `port/compare_port.py` | the comparison with the bank; `--mutants` the planted changes, `--measure` the hard form with XLA's own functions |
| `port/fresh_columns.py` | the same comparison against the compiled library on columns that are not in the bank; needs the library of the oracle job |
| `port/ion_drag_low_levels.py` | no verdict: down to which height the ion drag is usable (what one step leaves of the wind, F2; float32 against float64, values and derivatives, F9) |
| `tests/atmosphere/test_icon_upatmo_drag_diffusion_oracle.py` | runs both parts of `compare_port.py` and pins the number of arrays and left-out calls of every case; pivots, options, level ranges, tracer structures, leading dimensions, dtype |

Differences of interface, none of them arithmetic (votes B3 to B5, B8 to B13):
- options are strings in `IconUpatmoDragConfig` with ICON's namelist defaults (normal activity, isochoric coupling, no heat from conduction). An unknown one raises ValueError in every function that takes the
  configuration, also for an empty level range; ICON returns zeros and an error code, or no error if the range is empty;
- level ranges of the three kernels are ICON's: static integers from 1, both included, moved into the grid, so F1 stays. The loops of the interface are not clamped in ICON: a range with first > last does nothing,
  a level outside the grid raises ValueError (Fortran would leave the array);
- the column range is not ported. Where a loop of the interface leaves a level alone, the Exner tendency of the port is 0 and the humidity is unchanged;
- not ported: ICON's error return for a small pivot, its flag "a clip took effect" (used for a message only), the constant field of the molar mass (`constants.M_air_ecrad`), the initial 1 of the long-wave factor;
- tracers are any pytree of arrays, not a trailing axis; an Exner tendency from neither input raises ValueError (ICON leaves the array alone).

What "bitwise" means here: the same bytes in float64, +0 and -0 different, a NaN where ICON has a NaN (payload not compared), no tolerance and no exception, under two conditions: glibc's `exp`, `log`, `sin`, `tan`, `atan` in the
five hooks of the module, and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`. The case `chain` is one composed step in which every routine gets what the port, not the bank, computed before.

### Rules as applied, with their audit records

Spans are in the T table above. "Caught" = planted changes of `compare_port.py --mutants` that break the rule and are seen by the bank.

| rule | assumption (guard) | emission | caught | fails if |
|---|---|---|---|---|
| T1 | no reassociation | parentheses only where Fortran has them; `algsimp` off | the changes named "product order", "as a product", "as a quotient", "order ..." | XLA's algebraic simplifier is on: last bits differ |
| T2, T3 | small integer powers are products at `-O0` | `y * y * y`, `x * x` | `gravity: factor to the first power` | - |
| T4 | three table entries, positive terms | Python loop in table order from 0 | `ion drag: table summed in reverse` | - |
| T5 | | the minus sign on the first factor: same bits as on the product, also for zeros | `ion drag: sign of the drag`; `iondrag_edges` holds negative zeros | the result is NaN (sign not compared) |
| T6 | pivots of order 1, so that the solver's `+ 1.2e-38` is lost | `thomas_solve(a, b, c, d)` in its default order, with `a = 1/Pr * za`, `c = 1/Pr * zc` | `diffusion: Prandtl number missing in the upper band` | the default order of `thomas_solve` is changed: the comparison sees it |
| T7, T8 | at least two levels in the range | the first and the last row written out, the others in one array expression | `first row` and `last row associated as the others`, `right-hand side of the first row written as inside` | - |
| T6 to T8 for u, v, tracers | 1/1 and products with 1 are exact | the same function with a Prandtl number of 1 | `Prandtl number in the wind equation`, `in the tracer equation` | - |
| T9 | temperature > 0 | `_exp(0.69 * _log(1/273.15 * T))` | `viscosity: division by the freezing point` | XLA's `exp`, `log`: last bits |
| T10 | | `0.5 * (1/Pr) * (k + k')`, `1/Pr * k` at the ends | `Prandtl factors of the ends and the inside swapped` | - |
| T11 | `maxsd`, `minsd` with the constant as destination | `fmin_gf10(1, fmax_gf10(0, x))` | `efficiency: no lower end`, `no upper end` | - |
| T12 | | `N_A / M / 10` as Python floats | `gas: masses of O2 and O swapped`, `gas: product order` | - |
| T13 | which inputs are present is static | three expressions | `exner: order with temperature only`, `with humidity only`, `coupling factor dropped` | - |
| T14 | group ranges are static | running sum in ICON's order | `sum: order of two terms`, both `level range ... ignored` | - |
| T15 | | `lax.scan` adding the change first, then subtracting the clipped part | `vapour: sum of the clipped changes`, `clipped part not in the column sum`, `product order` | - |
| T16 | range known when the function is traced | slices; 0 outside | the four `levels` and `loop` changes, F1 among them | a range that depends on traced data |
| T17 (new) | the first layer is copied, the others are added level by level (diag:552-561) | `lax.scan` that starts from the first layer, not from 0, and not `jnp.cumsum` | `gas: jnp.cumsum` (1266 of 6480 values differ, by at most 1.4e-15), `gas: sum from 0 instead of the first layer` (a first amount of -0 would become +0) | - |

An equal sign in the clip (`mv <= -dmv` for `mv < -dmv`) changes no number: at equality the clipped change is the change itself. Only the sign of a zero tells the two apart (`vapour: clip at equality`, case `qv_update_signed_zero`).

### Evidence

Logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_drag_diffusion_inputs/`.

| job | what | decisive line |
|---|---|---|
| 11943343 (commit 34a7bf0064) | `compare_port.py BANK --mutants`, fixed XLA flags, glibc | `RESULT port-vs-oracle: 295 arrays compared, 5 calls refused, 8 calls with ICON's error return left out, 0 differences -> ALL BITWISE` |
| same | planted changes, one at a time | `RESULT mutants: 64 of 64 planted changes are seen -> ALL SEEN` |
| 11943344 (34a7bf0064) | the test file, which runs both again | `40 passed` |
| 11943346 (34a7bf0064) | the test file with numpy's AVX-512 loops off (stands in for GitHub's machines) | `INDICATOR np.log10(float32 2.24) = 0.350248`, `40 passed` |
| 11943248 (d204707448) | the oracle job with the present bank | `RESULT compare fix_oracle vs fixtures: 106/106 output arrays bitwise equal -> BITWISE`, `ORACLE_JOB_DONE` |
| 11943347 (34a7bf0064) | the rule checks of the porting brief | `3 failed, 15684 passed`: physics contract and parameter spec of the new module (both come in stage C, vote B20), and `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red on main as well |

Until the end of stage B later commits changed this file only. The same comparison on later commits: evidence of stages C and D.

The 295 arrays: 3 of constants, 78 of ion drag, 96 of diffusion, 33 of friction, 18 + 16 + 9 of the inputs, 8 + 9 + 9 of the interface, 16 of the composed step. The 5 refused calls are 4 with an invalid activity and the Exner call
without inputs; the 8 left out are the calls of `vdfmol_small_pivot` in which ICON stops at a vanishing pivot (vote A15).

### The hard form with XLA's own functions

`compare_port.py --measure`: XLA's own functions, default flags, no pass or fail (jobs 11943103 on e23ce04612 and 11943271 on aea3ad5146, the same numbers). "Relative" = largest difference divided by the largest value of the same column.

| cases | float64, relative | float32, relative | float32, not finite |
|---|---|---|---|
| ion drag, columns from 0 to 400 km | 1.7e-14 | useless near the ground (F9) | 1230 of 19440, all below 12.6 km; 48 more are exactly 0 and ICON's are not (15 of du/dt, 18 of dv/dt, 15 of the heating; job 11947959, F9) |
| ion drag, 75 km and up (`iondrag_options`) | 7.9e-15 | 8.6e-6 | none |
| diffusion, columns: temperature; wind and tracers | 1.3e-12; 3.2e-14 | 2.8e-4; 2.6e-5 | none |
| friction | 6.5e-16 | 2.0e-6 | none |
| gravity, efficiency, sum, Exner tendency | 2.2e-16 | 3.2e-7 | none |
| air, gases, vapour update | 0 | 2.9e-7 | none |

`vdfmol_edges` is not in the table: its uniform columns have no tendency but round-off (differences up to 9.1e-10 K/s where the hot columns reach 3e4 K/s). `iondrag_edges`: 3.0e-15 in float64.

## The smooth default (stage C)

`IconUpatmoDragConfig` holds three widths and one setting. All 0 / False = `ICON_UPATMO_DRAG_HARD_LIMIT` = ICON's form, the one compared with the bank.

| switch | site | ICON | default | field | largest recorded gap | invariant broken |
|---|---|---|---|---|---|---|
| ends of the short-wave ramp | setup:236, `icon_shortwave_efficiency` | `MIN(1, MAX(0, x))`, x = (height - 70 km) / 10 km | `smooth_min_c1(smooth_max_c1(x, 0, w), 1, w)`: a parabola over the band of x of width w around each corner, ICON outside | `efficiency_ramp_width` 0.01 = 100 m | 9.6e-4 of the factor (bank, exactly 70 km); 2.7e-3 (probe at 79.99 km, where the factor is 0.23) | none: the factor stays between 0.23 and 1 and falls with height |
| clip of the vapour a layer has left | interface:1831-1834, `icon_vapour_update` | `IF (m < -dm) dm = -m`, and `sum = sum - (m + dm)` | what is kept of x = m + dm is `positive_part_rel(x, \|m\| + \|dm\|, w)`: 0 for x <= 0, x from b = w (\|m\| + \|dm\|) on, x t (2 - t) with t = x / b between; x minus the kept part goes into ICON's sum | `positive_part_rel_width` 0.01 | 9.4e-3 (probe `clip`); on the bank 7e-18, far below what is stored: there only layers at rounding distance from the corner are inside the band | a conserving tendency no longer conserves when a layer is inside the band: the column loses twice the shortfall (between once and twice next to or below the floor), at most 8/27 b = 0.6 % of that layer's vapour (probe `clip_conserving`: gap 2.5e-3). Humidity from the clip is never negative and never above ICON's |
| floor of the column vapour | interface:1841, `icon_vapour_update` | `IF (total < eps) total = eps` | `max_rel(total, eps, w)`: C1 where total is within 1 % of eps, exact outside | `limiter_rel_width` 0.01 | 1.8e-4 (probe `column_floor`); 0 on the bank | none (a guard of a division; eps = 2.2e-13 kg/m2) |
| 0/0 of the Hall term at 55 km (a singular point, not a branch) | iondrag:215-217, `icon_ion_drag` | `(3.5 x)**3 / (EXP(s x) - 1)`, x = geopotential - 55 km g, s = 3.5e-6 | `3.5**3 / s * x**2 * z / expm1(z)`, z = s x, with z / expm1(z) = 1 - z/2 at z = 0 | `hall_expm1` True | 8.8e-15 of a column's largest tendency (rounding); at 55 km ICON has NaN and the default the limit | none |

Not smoothed: level ranges, options and `kstart_moist` (static); ICON's error return for small pivots (not ported, coordinator note, vote A15); the failures of the ion drag in float32 below 23 km (F9, votes S7, R1 and R5).
There is no other branch on state. The calls that could hide one, `grep -nE "where|maximum|minimum|clip|fmax|fmin|max_rel|smooth_|<|>"` on the module: the lines of the four rows above, the options and level ranges,
`jnp.where` around z = 0. The solver has one of its own: `thomas_solve` replaces a pivot smaller than 1.2e-38 by that number. No pivot is below 1 (conditions in the module's docstring), so it cannot act unless rounding has
already lost the 1 (F9); it is code of the repository that other schemes use, and it stays as it is.

A layer with no vapour and no change sits on the corner of the clip with an empty band. Value 0, derivative that of ICON's unclipped side (vote S4, the rule of `icon_switches.clip_q`): a dry layer can gain vapour.
The derivative of `m * sum / total` is formed by `core.smooth.stable_div`: with the plain quotient the forward derivative lost a term to underflow in float32 for a column at the floor
(found by the comparison with 60 digits, job 11943820: off by 0.46 where the largest slope is 2.1). The value is the same, bit for bit.

| file | role |
|---|---|
| `port/smooth_gaps.py` | the gap table: every banked call of the three functions, the composed step, and five synthetic probe columns, each inside the band of one switch; each field alone and all together |
| `tests/atmosphere/icon_upatmo_drag_diffusion_smooth_gaps.json` | the table, one number per result and column: largest abs(smooth - ICON's form) over the levels / the column's largest abs(ICON's form), stored above 1e-11 |
| `tests/atmosphere/test_icon_upatmo_drag_diffusion_smooth.py` | recorded gaps; values and derivatives against the same formulas redone with 60 digits at the joins and inside every band and around 55 km, float64 and float32, in float64 also for widths 0.001, 0.2 and 1; `check_grads` in every probe column, for every function and for the composed step; finite values and derivatives for every banked call of a single routine that has a result (float32: `iondrag_columns` and `iondrag_edges` on their levels above 23 km only, vote R3); water budget, range and signs; jit against eager |
| `port/smooth_mutants.py` | planted faults in a throwaway tree: each must fail the tests named with it |

### Evidence, stage C

Logs in the same folder. All on 06d28f138b, the last commit of stage C that changed code or tests.

| job | what | decisive line |
|---|---|---|
| 11944576 | `compare_port.py BANK --mutants` at the hard limit, fixed XLA flags, glibc | `295 arrays compared, 5 calls refused, 8 calls with ICON's error return left out, 0 differences -> ALL BITWISE`, `64 of 64 planted changes are seen -> ALL SEEN` |
| 11944577 | the gap table made again | `smallest gap above the floor 1e-11: 7.709e-07, largest one below: 8.841e-15`, `GAP TABLE IDENTICAL` |
| 11944579 | tests of the smooth default | `236 passed, 2 skipped` (the two: ion drag in float32 below 75 km, F9) |
| 11944578 | tests of the hard form | `40 passed` |
| 11944581 | both test files with numpy's AVX-512 loops off | `INDICATOR np.log10(float32 2.24) = 0.350248`, `276 passed, 2 skipped` |
| 11944582 | `smooth_mutants.py`, planted faults of the smooth form in a throwaway tree | `RESULT smooth mutants: 24 of 24 seen as recorded` |
| 11944583 | the rule checks of the porting brief, `test_param_collector`, `test_param_bounds_agree`, `test_no_bare_latent_heat` | `1 failed, 19151 passed`: the one is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red from the branch's old base |
| 11944580 | lint | `All checks passed!` |

## UNCOVERED

The port: the calls with ICON's error return; NaN inputs; float32 is measured, not compared. No banked column lies inside the band of the floor, and inside the band of the clip only layers at rounding distance from its corner: the gaps of these two come from the synthetic probe columns.
Nothing was run on a GPU.

The oracle: `banked/coverage.txt`: every line of the spans and of `iondrag` and `fric_heat` was executed. In `vdf_mol` 16 lines cannot be reached: the small-pivot branches of v (:383-384, :391-392, :403-404,
:411-412) and of the tracers (:452-453, :460-461, :472-473, :480-481), finding F5. The remaining untaken branches are the tests around those lines and checks the compiler adds:
ALLOCATE and DEALLOCATE (vdfmol:151-156, :215, :497, :499, fric:89, :154, :156) and a second presence test inside `MAX(1, opt_...)` (iondrag:154, :160, vdfmol:135, :141, fric:65, :71).

Never exercised in the oracle: NaN inputs; a level range inside `vdfmol_small_pivot`; negative pressure or temperature.

## Votes

Stage A, 2026-12-24. One prompt with the facts, Claude / GLM / codex (jobs 11942381 and 11942416); majority wins.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| A1 whole blocks of the temperature sum and the Exner conversion (A), or only the radiation lines and one Exner case (B) | A | A | A | A |
| A2 sums of the wind and vapour tendencies: leave out, as in the coordinator's list (A), or port (B) | A | B | A | A |
| A3 bank the water vapour update before the coordinator decides (A), or wait (B) | A | A | A | A |
| A4 molar-mass and coupling factors from ICON's own lines (A), or typed (B) | A | A | A | A |
| A5 bank the four reachable small-pivot returns, list the others as unreachable (A), or all uncovered (B) | A | A | A | A |
| A6 exactly 55 km: separate file "hard form only" (A), or a precondition (B) | A | B | A | A |
| A7 two tracers, plus a call with one (A), or one only (B) | A | A | A | A |
| A8 controls as proposed (A), or changed (B) | A | B | B | B: sensitivity only for inputs that can matter, checks of what must not change (cut-out ranges, zeros, conservation), inputs and hashes banked, processor and library recorded. GLM also wanted to drop the r8 build; kept, it is binding for all schemes and codex wanted every build |
| A9 fixtures as proposed (A), or changed (B) | A | B | B | B: irregular layers, separate virtual temperature, varying gravity and molar mass, cloud water at the `kstart_moist` boundary, cancelling sums, several grid sizes, mixed columns in the small-pivot case, invalid activity, humidity near 1 |
| A10 names of the job file, the directory and the entries (A) | A | A | A | A, with codex's `qv_update` |
| A12 port the water vapour update (A), or "not applicable" (B); Claude's vote is the coordinator's | A | A | A | A: the hard form keeps ICON's plus sign; no corrected sign as an option or default |
| A13 limits that stop the job: vdf_mol column sum 1e-6 of the sum of absolute values, factor 2 of F6 off by 1e-6 (A), or others (B) | A | A | A | A |
| A14 free numbers of the synthetic columns in `fixtures.py` (seeds, layer spacing, 0.032 Pa at 100 km, amplitudes, sizes, steps) as they stand (A), or changed (B) | A | A | A | A, codex: plus the edge cases of its review, done |
| A15 stage B compares only the `vdfmol_small_pivot` calls without an error and states ICON's error return as not ported (A), or ports it (B) | A | A | A | A |
| A16 limit of the energy closure of `iondrag`: 1e-12 (A), 1e-14 (B), 1e-6 (C); codex job 11942893 | A | A | A | A |

A13 to A15 were asked as V13 to V15 in the review of the harness, A16 as V16 after it. Open question A11, "what would let a wrong port pass": both asked for a composed column with ICON's hand-over between the routines: case `chain`. codex also asked for planted
mutations of signs, indices, masks and order: they belong to stage B, where there is a port to change.

Stage B, 2026-12-24, asked with the facts before the port was committed, Claude / GLM / codex (job 11943023). Every item had two of three votes when the port was committed, except B17 and B20, which waited for GLM.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 one module `physics/icon_upatmo_drag_diffusion.py` (A), or kernels under `turbulence/` and a second module (B) | A | A | A | A |
| B2 spelled-out function names (A), or ICON's with a prefix (B) | A | A | A | A |
| B3 level range of the kernels as in ICON, F1 kept (A), or repaired (B) | A | A | A | A |
| B4 loops of the interface: empty range does nothing, a level outside the grid raises (A), or clamp (B) | A | A | A, look for the empty range first | A, with that |
| B5 options in a config, ICON's defaults, ValueError for unknown ones (A), or arguments (B) | A | A | A | A |
| B6 tunable floats: only the smallest short-wave efficiency 0.23 (A), also Prandtl number and viscosity (B), none (C) | A | A | A | A |
| B7 `thomas_solve` in its default order if bitwise (A), or an own sweep (B) | A | A | A | A |
| B8 small-pivot return not ported (A), or a flag (B) | A | A | A | A |
| B9 tracers as a pytree (A), or a trailing axis (B) | A | A | A | A |
| B10 named result (A), or tuples (B) | A | A | A | A |
| B11 one function per gas, N2 separately (A), or six gases in one array (B) | A | A | A | A |
| B12 molar-mass field, initial long-wave factor and clip flag not ported (A), or returned (B) | A | A | A, but keep a way to test the clip test | A; an equal sign there changes only the sign of a zero, see above |
| B13 one function for the sum with a range per group, None = off; Exner without inputs raises (A), or other (B) | A | A | A | A |
| B14 names and places of the five constants, the private copy in `icon_aes_graupel.py` left alone (A), or other (B) | A | A | A | A |
| B15 `jnp.cumsum` if bitwise at 45 levels, else a small scan in the module (A), or promote an existing helper (B) | A | A | A, the scan in any case | A: not bitwise (job 11943050), so the scan |
| B16 no tolerance; exceptions: NaN by place at 55 km, the calls with an error return, invalid activity raises (A), or other (B) | A | A | A | A |
| B17 the proposed planted changes (A), or more (B) | A | B | B | B: all additions of both, 62 in total, 64 after the review |
| B18 file names (A) | A | A | A | A |
| B19 print the port as shipped in float64 and float32 (A) | A | A | A | A |
| B20 table flags ported, oracle_match, tested true, differentiable false; contract and spec in stage C (A), or contract and spec now (B) | A | A, name the two red checks | B | A |

Open question B21, "what would let a wrong port pass": codex: skipped calls, mistakes in the translation of arguments, broadcasting, intermediate results taken from the oracle: so the test pins the counts, shapes and dtypes are compared, and
`chain` uses the port's own results. GLM: option combinations that are not in the bank (all three couplings, the conduction option and nine level ranges are) and what hides behind the left-out calls.
Facts the voters disputed: GLM's "zlb > 0, so the diagonal is below 1" overlooks that `zhh = 1 / (p(k-1) - p(k))` is negative (vdfmol:176); `test_every_pivot_of_the_diffusion_is_at_least_one` measures the pivots.
codex is right that positive viscosity alone is not enough: the docstring names all conditions. GLM's "vdf_mol reads outside its arrays for the range 1 to 0" overlooks the return in vdfmol:146. GLM's doubt about amno: the literal is ICON's (`mo_physical_constants.f90:60`).

Stage B, choices met while building, asked together with review round B1, Claude / GLM / codex (job 11943203).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 running sum by `lax.scan` in the module (A), or `jnp.cumsum` and a tolerance (B) | A | A | A | A |
| C2 test numbers: seed 0, leading dimensions against flat arrays to 1e-12 relative, time limit 1500 s, pivots on the 24 banked diffusion columns for steps of 60, 1800 and 1e5 s (A), or other (B) | A | A | A, pivots in the solver's order, check that they are finite | A, with that |
| C3 unknown options refused by every function that takes the configuration (A), or only where an option is used (B) | A | A | A | A |
| C4 fixed constants, not fields: vapour floor, 70 and 80 km, the ion-drag table (A), or some as fields (B) | A | A | A | A |
| C5 dtype of the inputs; single precision documented, not guarded (A), or a guard now (B) | A | A | A | A |
| C6 Exner tendency 0 outside its level range (A), or NaN (B) | A | A | A | A |
| C7 no clip flag; the equal sign named in this file (A), or the flag after all (B) | A | A | A, and plant the case with zeros | A, with that |
| C8 `--measure` reports finite cells and counts the others (A), or other (B) | A | A | A | A |

Stage C, the smooth default, 2026-12-24, Claude / GLM / codex (job 11943761). Every item but S9 and S11 had two of three votes when the code was committed; GLM's answer came last and decided those two.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| S1 smooth both ends of the short-wave ramp, because the height follows temperature on legoESM's grids (A), or keep it exact, as the height is fixed in ICON (B) | A | A | A | A |
| S2 `efficiency_ramp_width` 0.01 of the 10 km, an absolute band (A), or another value (B) | A | A | A | A |
| S3 clip: `positive_part_rel(m + dm, abs(m) + abs(dm), 0.01)`, the clipped part goes into ICON's sum (A), scale abs(m) alone (B), other (C) | A | A | A | A |
| S4 a layer with m = dm = 0 has the derivative of the unclipped side (A), or 0 (B) | A | A | A | A |
| S5 floor of the column vapour by `max_rel`, `limiter_rel_width` 0.01 (A), or hard (B) | A | A | A | A |
| S6 Hall term as `x**2 z / expm1(z)`, setting `hall_expm1` (A), only the value at x = 0 replaced (B), NaN kept (C) | A | A | A | A |
| S7 overflow of the Hall term in float32 documented (A), or the exponent capped (B) | A | A | A | A |
| S8 `ICON_UPATMO_DRAG_HARD_LIMIT`; legal widths 0 or up to 1 (A), or other (B) | A | A | A | A |
| S9 gap table: one number per result and column, stored above 1e-11, probe columns (A), or other (B) | A | A | B: store every column, also zeros, 55 km apart | A; 55 km has its own test. `smooth_gaps.py` prints the gaps next to 1e-11 on either side: 7.7e-7 and 8.8e-15, so nothing real is dropped; since round C1 it stops if a gap lies between 1e-13 and 1e-11 |
| S10 `shortwave_efficiency_min` listed as excluded in the parameter spec (A), or trainable now (B) | A | A | A | A |
| S11 test numbers: `check_grads` step 1e-6, tolerances 1e-6; against 60 digits 1e-13 and 1e-10 (float64), 1e-5 and 1e-3 (float32); eager against jit 1e-12 (A), or other (B) | A | A | B: relative steps, tolerances per dtype, independent references, derivatives asserted at the singular points | A; what codex asks for is in the tests. Measured: 3.6e-16 and 8.1e-14, 1.4e-6 and 2.7e-5 |
| S12 file names (A) | A | A | A | A |

Asked in review round C2, Claude / GLM / codex (job 11944068).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| S14 float32: the forward derivative of the clip is NaN for about 1e-35 kg/kg inside the band: said in the docstring (A), or an own custom derivative (B) | A | A | B | A |
| S15 `smooth_gaps.py` stops if a gap lies between 1e-13 and 1e-11 (A), or other (B) | A | A | A | A |
| S16 numbers of the property tests: 0.25 % of the floor to 1e-12; 4/27 of the clip's band to 1e-3 on 4001 changes, bounds to 1e-21 at a humidity of 1e-6; water budget 1e-9 (default) and 1e-14 (ICON's form); 55 km against its neighbours 1 m2/s2 away 1e-6; error of the ramp 1e-9; the derivative in a probe column differs from the hard form's by more than 1e-3; random pattern with seed 0 (A), or other (B) | A | A | A | A |

Asked last, on what was built without a vote, before the stage was closed (codex job 11944908).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| S17 `scheme_key` "atm.icon_upatmo_drag_diffusion.IconUpatmoDragConfig", as the neighbouring module does (A), "atm.turb..." (B), other (C) | A | A | A | A |
| S18 test choices: widths 0.001, 0.2, 1 against 60 digits; `check_grads` of the vapour update on the bank's 10 s call (with the 256 s step some layers keep exactly nothing, a corner where difference quotients are off by 3e-5); five probe columns; 24 planted faults (A), or other (B) | A | A | A | A |
| S19 one `kernel()` in `compare_port.py` for the bitwise comparison and the derivative tests (A), or a second builder in the tests (B) | A | A | A | A |

Open question S13, "which branch did we miss, what would let a wrong smooth form pass": both found no other branch in the port. codex: test joins, slopes, other widths and a conserving column inside the band on their own, not only by
recorded gaps. GLM: independent bounds (0.77 w / 8, 4/27 of the band, 0.25 % of the floor) and both joins of every band. All are in the test file. Both corrected the author on the band of S5: about 1 % of eps on either side, not 0.5 %.

Stage D, the review of the whole branch, 2026-12-24, asked in round D1, Claude / GLM / codex (job 11945078).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 test numbers no earlier vote named: a dry layer's derivative to 1e-12 relative; the smallest short-wave factor within 1e-15 of 0.23 on 24001 heights from 69 to 81 km; "outside the band" means t > 1.001 for the clip and more than 1.02 % from the floor; the 60-digit formulas are differentiated with steps of 1e-20 of an input, 1e-30 at 0 (A), or other (B) | A | A | A | A |
| D2 a test of its own that a traced width is refused, and a planted fault for it (A), or only the comment corrected (B) | A | A | A | A |
| D3 the comparison on columns outside the bank stays a measurement cited by job number (A), or is committed (B) | B | A | B: with the library as an argument and an exit status | B: `port/fresh_columns.py`. Claude proposed A and voted B, because the repository's rule is to commit a probe whose number is quoted |

What was added after round D1, asked in round D2, Claude / GLM / codex (job 11945413).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| E1 settings of earlier tests without a vote: the scale of the derivative comparison is at least 1; probes just outside the bands at 50.5 and 70 m from 70 and 80 km, a layer that keeps 2.5 % of its vapour, columns of 0.985 and 1.015 floors; ranges of the synthetic columns of the interface tests (200 to 900 K, winds up to 90 m/s, humidity 1e-7 to 1e-5, layers of 1e-4 to 1e-3 Pa) (A), or other (B) | A | A | A | A |
| E2 float32: `iondrag_columns` and `iondrag_edges` tested on their levels above 75 km (A), or other (B) | A | A | A | A; replaced by R3 (23 km) |
| E3 `port/fresh_columns.py`: 1000, 2000 and 3000 added to every seed, cases with unchanged inputs left out and named, one planted change as control (A), or other (B) | A | A | A | A |
| E4 `test_gradient_of_the_composed_step`: the hand-over written out once more in the test; the banked numbers within 1e-9 of the largest value at the hard limit; `check_grads` with step and tolerances 1e-6, seed 0 (A), or other (B) | A | A | A | A |
| E5 single precision: the diffusion below about 1e-12 Pa and the derivative of the clip below 1e-34 kg/kg are documented limits (A), or guarded (B) | A | A | A, documented accurately | A |

Repair after the first independent audit (stage E), 2026-12-25, Claude / GLM / codex (R1 to R4: job 11947494). The prompts gave the measurements of F9.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| R1 float32 below 23 km, now that the zeros and the failing derivatives are known: documented with heights and conditions (A), or a smooth cap on the exponent of the Hall coefficient at the default (B), other (C) | A | A | A: "a smooth cap would introduce new physics far outside ICON's intended operating range" | A |
| R2 the points of the test against 60 digits, which no earlier vote listed: ramp at 60, 69.95, 69.96, 70, 70.04, 70.05, 75, 79.95, 79.99, 80, 80.05, 90 km; clip at changes of 0.5, -0.5, -0.98, -0.99/1.01, -0.985, -0.995, -0.9999, -1, -1.0001, -1.5 times the vapour of the middle layer (humidity 2e-6, 3e-6, 1e-6, masses 1, 2, 0.5 kg/m2, 100 s, the other two layers 0.1 and 0.2), clipped layers (-0.99, 0.3, -0.997), a conserving change in the band, a negative layer; column at 0.3, 0.985, 0.995/1.005, 0.995, 1, 1.005, 1.005/0.995, 1.5 floors, clip and floor at 1.003 floors; ion drag (80 and -35 m/s, 1e-4 kg/kg, gravity 9.5, cp 1005, 300 s, latitude 0.7) at 55 km plus 0, +-1e-6, +-0.5, +-1e2, +-1e4, +1e6, -1.5e5 m2/s2 (A), or other (B) | A | A | A | A |
| R3 the float32 test of finite derivatives runs the two ion-drag cases from 23 km up instead of 75 km (measured, job 11947461: `iondrag_columns` fails from 18 km up and passes from 20 and 23 km up; a level is kept only if all its cells lie above the limit, so its lowest cell is at 24.2 km then; `iondrag_edges` has no level between 1 and 26 km); one more point against 60 digits at 25 km, both precisions, tolerances of S11; two planted faults must be seen by them (A), or leave the tests (B), other (C) | A | A | A: 23 km is an empirical margin, not a guarantee | A |
| R4 `port/ion_drag_low_levels.py` is committed, with the settings in its first lines and "wrong" = more than 1 % off (A), or only cited by job (B), other (C) | A | A | A | A |
| R5 R1 asked again, because its prompt blamed the Hall term for the failing derivatives and the cause is the drag table (F9; codex job 11947963): no guard, the cause documented (A); `exp(min(-s, 20))` in the table, and the then silently wrong derivatives above 13.7 km, up to 18.9 km, documented (D); that and the cap on the Hall coefficient (E); other (C) | A | A: the guard's only gain is a band of finite but wrong derivatives, "the worst failure mode for an AD consumer" | A: "the table guard exposes silently wrong gradients" | A |
| R6 the float32 test of finite derivatives asserts that at least 40 levels are left above 23 km (measured: 40 of 45 and 40 of 44) (A), or other (B) | A | A | A | A |

## Review record

### Stage A

**Round 1**, both reviewers on commit b69baec257, 2026-12-24. codex (job 11942617): FIX. GLM: SHIP. Everything measured or read before it was changed or refused.

| from | finding | result |
|---|---|---|
| codex BUG | the conservation check of `vdf_mol` skips a field when one column has no tendency (0/0, and `max` ignores NaN) | fixed: such a column stops the job; the numbers did not change |
| codex BUG | F6: the factor is 1 + mv_tot / max(mv_tot, eps), not always 2 | text corrected; row 5 (dry) shows the factor 1 |
| codex RISK | the test that ICON does not read the N2 input slot could not fail, the wrapper had already overwritten the slot | fixed in the wrapper: the slot reaches ICON's lines; the test passes |
| codex RISK | the energy closure of `iondrag` was only printed; one infinity per array passed at 55 km | both stop the job now |
| codex RISK | no cell with N2 exactly 0 | fixed: 45 cells |
| codex RISK | a clip flag set at equality would hide behind the other columns | call `row_7_alone`; ICON's flag is 0 there |
| codex RISK | F8 holds for a surface at sea level only | text corrected |
| codex NIT | the count of the cut-out comparisons held calls without a range | 23 counted instead of 32 |
| GLM R1 | results might start from 0, so a port that adds to its input could pass | refuted: every output starts from -999 (`run_oracle.py:93`; only the humidity of `qv_update` and the given gas profiles go in as inputs), and ICON's lines set them to 0 themselves (`iondrag:138-140`, interface:966) |
| GLM R2 | the call with an invalid activity and no error code goes on behind a stubbed abort | refuted: ICON returns zeros there and does not abort (`iondrag:189-191`) |
| GLM NIT | memory not freed in two entries; level numbers of the temperature unset in `oracle_qv_update` | no change: local allocatable arrays are freed on return; the span reads only the numbers of the vapour (`interface:1825`, :1846) |
| GLM NIT | in `fric_options` the call `all_absent` has the heat-diffusion option on | no change: the name means "no range given"; the calls `*_no_heatdiff` are the ones without the option |
| GLM NIT | compare the 55 km case by where it is NaN | already the rule (vote A6) |

Both reviewers worked out F7 themselves and find ICON's direction reversed for a positive Hall conductivity; it stays PLAUSIBLE until the paper has been read.

**Round 2**, the changes of round 1 only, commit eb8d5b843c, 2026-12-24. codex (job 11942804): SHIP. GLM: SHIP. No BUG.

| from | finding | result |
|---|---|---|
| codex NIT | the HANDOFF still said "twice" for every column; "every output starts from -999" was too broad | both sentences corrected |
| GLM RISK | the conservation check stops the job for any field whose column has no tendency, also a legitimate one (constant tracer) | kept on purpose: the inputs are fixed, and a column without a tendency proves nothing |
| GLM NIT | the 23 counted cut-out comparisons hold empty ranges, and miss ranges in `jcs` only | refuted: `check_cut` returns 0 before the comparison when no cell is inside, and compares the number of columns `jce - jcs + 1` |
| GLM NIT | the bank cannot have shrunk with one more call | refuted by the file sizes: `gas_columns.npz` went from 296958 to 289291 bytes, the cells that are 0 now compress better |

### Stage B

**Round B1**, commit e6d2d52d3b, 2026-12-24. codex (job 11943203): FIX. GLM: SHIP. Both compared the port with the Fortran term by term and found no wrong sign, order, index or constant but the first line below.

| from | finding | result |
|---|---|---|
| codex BUG | the running sum of the gas amounts starts from 0, ICON copies the first layer: a first amount of -0 becomes +0 | confirmed by the compiled code (new case `gas_signed_zero`), fixed |
| codex RISK | the pivot test computes `(a c) / pivot`, the solver `a (c / pivot)`; Python's `min` can pass over a NaN | fixed, and the pivots must be finite |
| codex RISK | the comparison sets every option itself, so wrong defaults would pass | test of the defaults against the lines of ICON's namelist |
| codex RISK | `icon_exner_tendency` divided on all levels and cut afterwards: a zero temperature outside the range gives NaN gradients | fixed: the inputs are cut first; with a gradient test |
| codex NIT | F6 is not "twice" for a column below the floor | docstring corrected |
| codex NIT | name of the factor 10, cv/cp missing in a docstring, `iondrag:229` for :231, "every call" in the test header | corrected |
| codex NIT | an equal sign in the clip shows in the sign of a zero | text corrected, case `qv_update_signed_zero` and a planted change added |
| GLM RISK | `icon_shortwave_efficiency` takes the configuration but does not check it | fixed, tested |
| GLM RISK | the factor of the entropic coupling, the conduction option, `kstart_moist`, the clip and level ranges may not be in the bank | refuted: all are (table of fixtures; the three factors are banked as compiled in `constants`) |
| GLM RISK | comparing finite cells only hides a wrong NaN | refuted: the comparison looks at every cell and the place of every NaN; only `--measure`, which gives no verdict, counts them apart |
| GLM RISK | the tests do not run the path with glibc | refuted: they run `compare_port.py` in a subprocess |
| GLM NIT | the solver adds 1.2e-38 to the first pivot, ICON does not | named under rule T6 |
| GLM NIT | the port is stricter than ICON for levels outside the arrays | added to the docstring |
| GLM NIT | the clip flag is dropped | votes B12, C7 |
| own | the control of the running sum, planted as `x + 0.0`, was not seen (jobs 11943249, 11943267): under jit XLA folds `x + 0.0` to `x` and keeps -0, also with `algsimp` switched off (job 11943300, submitted with the two XLA flags of the comparison); numpy and JAX without jit give +0 | planted as the code before the fix, a scan that starts from 0. Second cause: a jitted function of the module keeps the program compiled before the change of a helper (job 11943310: `planted, caches kept: {}`); `plant` clears JAX's caches |

**Round B2**, the changes of round B1 only, commit aea3ad5146. codex (job 11943272): FIX. GLM: SHIP.

| from | finding | result |
|---|---|---|
| codex BUG | with one level the new running sum scans zero levels, which JAX refuses without jit | fixed: one level is returned as it is; the same for an empty range of the vapour update; tested under `jax.disable_jit` |
| codex RISK | the pivot test takes the smallest pivot per level before it asks for finite ones, so an infinite pivot could pass | fixed: every pivot is checked |
| GLM NIT | does `icon_total_temperature_tendency` check the configuration? | it takes none |
| GLM NIT | "about 13 km" against 12.6 km | corrected |
| GLM NIT | the evidence table cites older jobs | updated |

**Round B3**, the changes of round B2 only, commit 34a7bf0064. codex (job 11943348): SHIP. GLM: SHIP. No BUG, no RISK.

| from | finding | result |
|---|---|---|
| codex NIT | the log of the probe with `x + 0.0` does not print its XLA flags | they stand in the submit line of the job (`sacct -j 11943300 -o SubmitLine`); said in the table above |
| GLM NIT | an empty range with first > last + 1 might miss the guard of the vapour update | no: `_loop_levels` gives the same empty slice for every range with first > last; (1, 0), (5, 2) and (9, 8) are tested |
| GLM NIT | a column with no level at all raises | not a use of these functions; no change |
| GLM NIT | the row of the rule checks cites an older commit | updated |

### Stage C

**Round C1** (codex, job 11944016, commit e2193de626: FIX) and **round C2** (codex, job 11944068, commit 024b4a07d7: FIX; GLM, the whole of stage C at 024b4a07d7: FIX). Neither found a wrong value, sign or slope of the default in float64.

| from | finding | result |
|---|---|---|
| codex BUG, C1 and C2 | in float32 the forward derivative of the clip can overflow | confirmed for one layer of 1 kg/m2, 300 s (job 11944031): NaN at 1e-35 kg/kg, right from 1e-34 on; in the docstring with its condition (vote S14). This row said "reverse mode right everywhere": wrong below 1e-35, see round D1 |
| codex BUG | "loses twice the shortfall" is too strong for a column next to the floor | docstring and switch table corrected |
| codex RISK | the points meant to be the joins of the floor's band were outside it | now 0.995/1.005 and 1.005/0.995; `test_floor_of_the_default` measures the 0.25 % |
| codex RISK, GLM RISK | a gap of the two Hall forms below the storage limit passes unseen, the docstring said 1e-14 | `smooth_gaps.py` stops above 1e-13 (vote S15), the docstring says 1e-13 |
| codex NIT | 9.6e-4 is below the true 9.625e-4 | 9.63e-4 |
| GLM RISK | a traced width is not refused by a ValueError, and not tested | refuted: `validate_smoothing_width` refuses whatever is not a Python number; test added |
| GLM RISK | two planted faults were not seen by one of the tests named | that test has columns just outside the bands now; all are seen (Evidence) |
| GLM NIT | `shortwave_efficiency_min` is not checked, -2 would turn the heating around | no change: ICON's own parameter, no driver sets it |
| GLM | the 60-digit formulas repeat the port's smooth form, so they check the arithmetic, not the choice | true; the choice is the vote's, its size is in the gap table |

**Round C3**, the changes of round C2 only, commit 06d28f138b. codex (job 11944584): SHIP. GLM: SHIP. No BUG, no RISK.

| from | finding | result |
|---|---|---|
| codex NIT, GLM NIT | the refused width in the test is a jax array, not a tracer, although the comment says "also a traced one" | settled in stage D (vote D2): `test_a_traced_width_is_refused` uses a tracer |
| GLM NIT | the 1e-13 of the two Hall forms stands in the docstring and in `smooth_gaps.py` | no change: the script prints what it measures |
| GLM | the float32 limit between 4e-35 and 1e-34 kg/kg comes from the formula, not from a measurement | true; the docstring says which humidities were measured |

### Stage D

The whole branch, by both reviewers and once more term by term by the agent of this stage, who had not written the code.

**Round D1**, commit 634ff9127c, 2026-12-24. codex (job 11945078): FIX. GLM (two requests, module and tests): FIX. No difference between the Fortran and the port was found by any of the three; the arithmetic of the module did not change in this stage.

| from | finding | result |
|---|---|---|
| codex BUG | in float32 the 1 of the diffusion matrix can be lost: two layers at 2e-13 Pa, uniform wind of 1 m/s, 300 s give -1/300 m/s2 instead of 0; `thomas_solve` has a hard guard for pivots below 1.2e-38, this file said it had none | confirmed (job 11945130). F9, the module's docstring and "Not smoothed" now give the condition (float32: thinner than about 1e-12 Pa for 300 s; the bank goes down to 6e-11 Pa) and name the guard. Not guarded: vote E5 |
| codex BUG | the derivative of the clip in float32 is wrong in both modes at 1e-36 and 1e-37 kg/kg; the text said "right in reverse mode at every humidity" | confirmed in the old log (11944031): text corrected, F9 |
| codex RISK | derivatives of the default and of ICON's form were divided by different numbers before they were compared | fixed: both by ICON's largest value; the smallest difference in a probe column is 0.044 (limit 1e-3) |
| codex RISK | `assert_array_equal` takes -0 for +0 outside the bands | fixed: bytes are compared |
| codex RISK, GLM BUG | "every banked column" was too much: two float32 cases were skipped whole, the composed step and two calls of `vdfmol_small_pivot` left out | fixed: no case is skipped as a whole any more, the ion drag runs in float32 on its levels above 75 km, and the two calls of `vdfmol_small_pivot` with a result (`columns_1_1`, `no_error`) are in; calls without a result in ICON are left out and counted; `test_gradient_of_the_composed_step` is new; the sentences say what is covered |
| codex RISK | F9's 3e-4 for the diffusion holds for `vdfmol_columns` only; `vdfmol_edges` shows 0.49 K/s | confirmed, F9 and docstring rewritten |
| codex RISK | the comparison on fresh columns was not in the repository and ended with status 0 even after a difference | `port/fresh_columns.py` (vote D3); cases with unchanged inputs are left out and named |
| codex NIT | gap of the clip on the bank is 7e-18, not 0; stale sentence about the last commit; some test settings without a vote | corrected; votes E1 to E4 |
| GLM BUG | `clip_q` gets the array `left` as its argument `hard`; if that were a flag the default would be hard inside the band | refuted: `hard` is the form for a width of 0 and is not used otherwise (`icon_switches.py:163-166`); the 60-digit test at -0.995 gives the smooth value. The argument is `None` now, so that nobody has to wonder |
| GLM BUG | `kstart_moist` = 0 gives one layer without cloud water, not none | refuted: ICON does the same, `MAX(1, MIN(opt_kstart_moist, nlev))` (diag:288-292), 0 stands for an absent argument only; banked as `kstart_0`. Docstring clearer |
| GLM RISK | the factor of the entropic coupling is not shown | refuted: `cpd / cvd` in `mo_upatmo_phy_config.f90`, banked as compiled in `constants` and used in the call `entropic` of `exner` |
| GLM RISK | reverse mode NaN in float32 at ordinary humidity | refuted, a misreading of the sentence that codex found wrong; rewritten |
| GLM RISK | numpy's AVX-512 switch does not reach XLA | the comparison with the bank runs with `--xla_cpu_max_isa=SSE4_2`; both test files also passed with `--xla_cpu_max_isa=AVX2` (job 11945077) |
| GLM NIT | the height where the Hall term overflows depends on the step | the steps are named |
| GLM NIT | string and logical options are missing in the parameter spec; `tracers` and the deep-atmosphere factor in the contract | spec: no change, it lists numbers only; contract completed |
| GLM NIT | with one level ICON would read an array it has not allocated | refuted: ICON returns before (`fric:76`, `vdfmol:146`); banked as `*_klev1` |
| GLM NIT | an inert `hall_expm1` in the test outside the bands; "other widths" are tested in float64 only | removed; text corrected |

**Round D2**, commit 41a4bc934b. codex (job 11945413): FIX. GLM: FIX. Both found the findings of round D1 settled, except for texts and one test.

| from | finding | result |
|---|---|---|
| codex BUG | at 1e-36 kg/kg the wrong derivative of the clip in float32 does not come from the band, which is still a normal number (2e-38), but from the tendency, -3e-39 1/s | right: docstring and F9 say so now |
| codex RISK | "1e-7 to 4e-6 of the field" lacks its pressure: 1e-5 at 1e-11 Pa | the condition, down to 1e-10 Pa, is in the docstring and F9 |
| codex RISK | the 9e-6 of the ion drag in float32 was measured on `iondrag_options` | the case is named |
| codex NIT | the restriction to 75 km holds for two cases; ICON's ion drag starts at 80 km | texts corrected |
| GLM RISK | the test of finite derivatives could run no call at all for `vdfmol_small_pivot` and still pass | two of its ten calls do run (the other eight are ICON's error returns); the test counts the calls now and fails if one is missing |
| GLM NIT | "nothing is skipped any more", "(float32: the ion drag above 75 km only)" can be misread | rewritten |

**Round D3**, commit 9e2bd59a92, with the text of the pull request. codex (job 11946002): FIX. GLM: SHIP.

| from | finding | result |
|---|---|---|
| codex BUG | "1.00 for 1.26" in the docstring and in F9 are derivatives divided by dt; the log says so | corrected: 1.00 dt for 1.26 dt |
| codex RISK | the evidence cited a merge with `main` made before the last test was added, and AVX2 does not reach the comparison with ICON | the merge was made again on f0fbc0ebac; the row on AVX2 says what it covers |
| codex, GLM | sentences of the pull request: which cases the as-shipped differences come from, the floor and negative humidity in F6, conditions of the limits in float32, start heights, skipped tests | rewritten |

**Round D4**, commit c825e0b2e9. codex (job 11946164): SHIP. GLM: SHIP. Remarks on sentences of the pull request only (which square overflows, the retained share of the vapour, what "jit against eager to 1e-12" means, the 54 deselected tests).

### Stage E and the repair

**First independent audit**, commit c825e0b2e9, 2026-12-25: failed on written claims and one missing vote. It ran the comparison, the tests, the rule checks and the oracle job again (all green) and found no error in the float64 arithmetic, the tests, the bank or the harness.

| finding of the audit | result |
|---|---|
| in float32 the ion drag is not only NaN: just above the NaN cells the tendencies are exactly 0 without a warning, and far above them the derivatives by geopotential and gravity are NaN or wrong while the values are right (jobs 11946557, 11947129, 11947141) | confirmed, measured again with a committed script (`port/ion_drag_low_levels.py`, job 11948345): F9 and the docstring now give the limits. At gravity 9.80665 those of the values lie 1.4 km higher than in the audit's scan at 9.5 (zeros up to 13.0 instead of 11.6 km for 300 s, 13.4 instead of 12.0 km for 1800 s). New: the derivatives fail in the drag table, not in the Hall term, so a cap on the Hall coefficient alone would not repair them; in forward mode those by the other inputs fail too; small Joule heating between 29 and 68 km is rounding error. Documented, not guarded: votes R1 and R5. The float32 tests reach down to 23 km now: vote R3 |
| "takes most of the wind away below 30 km" is about 5 km too high | confirmed: half of the speed is gone in one step below 25 km (300 s) or 26 km (1800 s). F2 has the numbers, the docstring is corrected |
| the points of the test against 60 digits were in no vote | right: vote R2 lists them |
| four sentences of the pull request | corrected |

**Round F1**, commit 09741dba5d, only the difference since c825e0b2e9. codex (job 11948251): FIX. GLM: SHIP. No finding concerns the module's code.

| from | finding | result |
|---|---|---|
| codex BUG | "below about 25 km" needs a condition: the Hall term is zero at the equator | right: said in the docstring and F2; the script prints the height per latitude (23.6 to 23.8 km at latitude 0.01, 300 s) |
| codex BUG | the docstring gives the highest failures of several calls as if the whole range below failed in every call | right: it now says what the heights are and what they depend on; the limit of the heating's derivatives names its measure |
| codex BUG | with the guard that was tried, derivatives are finite above 13.7 km, not at it; the overflow up to 21.4 km does not explain the 22.0 km of forward mode | right: corrected; forward mode multiplies by the change of s before it can cancel |
| codex RISK | the script prints 0 km for an activity without a failure, says "below 23 km" for "up to", and does not tell NaN from infinity | fixed; all are NaN |
| GLM RISK | "passes at 20 km" does not fit a NaN at 20.1 km in the bank | the test drops a level as soon as one of its cells is below the limit: said in vote R3 |
| GLM RISK | no source for the 48 zeros and for "about 1 km higher" | both given; it is 1.4 km |
| codex NIT, GLM NIT | which case fails at 18 km; "at least 99 %"; where "the values are right" does not hold for the heating; 66.5 instead of 67 km | corrected |
| codex, GLM | sentences of the pull request: mechanism of the zeros, conditions | corrected |

**Round F2**, commit 7893fa4fc9, only the difference since 09741dba5d. codex (job 11948364): FIX. GLM: SHIP. Both found the findings of round F1 settled.

| from | finding | result |
|---|---|---|
| codex BUG | the docstring calls 22.7 km the highest failure, but one derivative of dv/dt at 59.9 km is more than 1 % off itself as well | right: it is named, as in F9 |
| codex NIT | the exponential itself overflows only up to 21.4 km, up to 22 km it is its forward derivative | said in the docstring |
| GLM NIT | gravity is missing among the things that move the heights; "25 km" is 25.3 km | corrected |
| GLM RISK | the rule checks ran before the last change of a docstring | the ones a docstring can touch ran on 7893fa4fc9; the whole set runs again on the final head (`verdicts.txt` in the log folder) |
| codex, GLM | sentences of the pull request | corrected |

The last round, on the head that carries this text, is recorded in the pull request and in `verdicts.txt`.

### Evidence, stage D

Logs in the same folder. On f0fbc0ebac unless another commit is named. After it only this file and two lines of the module's docstring changed (round D3).

| job | what | decisive line |
|---|---|---|
| 11945776 | `compare_port.py BANK --mutants` at the hard limit, fixed XLA flags, glibc | `295 arrays compared, 5 calls refused, 8 calls with ICON's error return left out, 0 differences -> ALL BITWISE`, `64 of 64 planted changes are seen -> ALL SEEN` |
| 11945783 and 11945786 | `fresh_columns.py`, seeds + 1000, 2000, 3000; the control | `fresh columns: 810 of 810 arrays bitwise`; with a planted change `268 of 270` |
| 11945777 | the gap table made again | `smallest gap above the floor 1e-11: 7.709e-07, largest one below: 8.841e-15`, `GAP TABLE IDENTICAL` |
| 11945778, 11945779 | tests of the hard form; of the smooth default | `40 passed`; `244 passed`, none skipped |
| 11945781 | both test files with numpy's AVX-512 loops off | `INDICATOR np.log10(float32 2.24) = 0.350248`, `284 passed` |
| 11945789 | both test files with XLA code for AVX2, as on a processor without AVX-512; the comparison with ICON inside the first file sets its own flags (SSE4.2) in any case | `284 passed` |
| 11945802 | `smooth_mutants.py` in a throwaway tree | `RESULT smooth mutants: 25 of 25 seen as recorded` |
| 11945792 | `compare_port.py --measure` | the table "The hard form with XLA's own functions" |
| 11945797 | the rule checks of the porting brief, `test_param_collector`, `test_param_bounds_agree`, `test_no_bare_latent_heat` | `1 failed, 19151 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red from the branch's old base |
| 11946083, 11946084 | f0fbc0ebac with `main` (c297279173) merged in a throwaway tree (local commit 4a04e56795): both test files; the rule checks | `284 passed`; `19181 passed, 3234 skipped`, no failure |
| 11945795 | all tests under `tests/atmosphere` collected in one process | `12776/12830 tests collected (54 deselected)`, no error; the 54 are left out by the repository's own pytest settings |
| 11945780 | lint | `All checks passed!` |

### Evidence, repair

On a01317f731, the last commit that changed a test. After it only this file, the module's docstring and `port/ion_drag_low_levels.py` changed (rounds F1 and F2; on 7893fa4fc9 the comparison, both test files, lint, `tests/test_no_undefined_names.py`, the physics contracts and the constants check ran again: jobs 11948361 to 11948363, `ALL BITWISE`, `286 passed`, `7586 passed`). The module's code is unchanged since stage D (`git diff c825e0b2e9` on it: docstring only).

| job | what | decisive line |
|---|---|---|
| 11947949 | `compare_port.py BANK --mutants` at the hard limit, fixed XLA flags, glibc | `295 arrays compared, 5 calls refused, 8 calls with ICON's error return left out, 0 differences -> ALL BITWISE`, `64 of 64 planted changes are seen -> ALL SEEN` |
| 11947956 and 11947957 | `fresh_columns.py`; the control | `fresh columns: 810 of 810 arrays bitwise`; with a planted change `268 of 270` |
| 11947950 | the gap table made again | `GAP TABLE IDENTICAL` |
| 11947951, 11947952 | tests of the hard form; of the smooth default (two more than before: 25 km in both precisions) | `40 passed`; `246 passed` |
| 11947954 | both test files with numpy's AVX-512 loops off | `INDICATOR np.log10(float32 2.24) = 0.350248`, `286 passed` |
| 11947958 | both test files with XLA code for AVX2 | `286 passed` |
| 11947955 | `smooth_mutants.py` in a throwaway tree; "ICON's Hall term" and "Hall term: linear in height" must now fail the two extended tests as well | `RESULT smooth mutants: 25 of 25 seen as recorded` |
| 11948345 (0cb5e32566) | `ion_drag_low_levels.py` | F2 and F9; `0 infinite; in float64 0` |
| 11947959 | `compare_port.py --measure` | the table "The hard form with XLA's own functions" |
| 11947961 | the rule checks, as in stage D | `1 failed, 19151 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red from the branch's old base |
| 11948244, 11948245 | 09741dba5d with `main` (d0fafe8865) merged in a throwaway tree (local commit 1c0baa226a): both test files; the rule checks and `tests/test_no_undefined_names.py` | `286 passed`; `19215 passed, 3237 skipped`, no failure |
| 11947960 | all tests under `tests/atmosphere` collected in one process | `12778/12832 tests collected (54 deselected)` |
| 11947953, 11948230 | lint; `tests/test_no_undefined_names.py` | `All checks passed!`; `2 passed` |

## HANDOFF

Branch `feat/icon2-upatmo_drag_diffusion_inputs` (from origin/main 20e33182ee). Edit tree `/burg-archive/glab/users/pg2328/_icon2_upatmo_drag_diffusion_inputs_edit`,
job tree `..._job`; logs, prompts and answers in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_drag_diffusion_inputs/` (`jobs.txt` holds the job ids).
Scripts there: `ship.sh` commits, pushes and moves the job tree; `run.sh <name> "<command>"` submits a job on it; `finalsC.sh [mut]` submits the whole set of stage C (with `mut` also the planted faults, in a throwaway tree `..._mut`
that has to be created first and removed afterwards); `submit.sh`, `wait_oracle.sh`, `take_bank.sh` belong to the oracle job.

**Stages A to D are done, and the repair after the first independent audit**; the proof is in the Evidence tables, the reviews are in the Review record. `glm.sh <file> <name_n>` puts a request into the shared GLM queue;
the throwaway tree `..._mut` is removed. Next is the second independent audit, of the head named in `verdicts.txt` in the log folder; the coordinator merges.
`test_no_canonical_formula_reimpl[exner_potential_temperature]` is red from the branch's old base and green after a merge of `main` (job 11948245).

OPEN FOR COORDINATOR:
- F6: ICON's water vapour update changes the column by twice the clipped change (once if the column was dry) instead of not at all (plus sign in :1848 against its own comment). Ported as it is; a corrected form is a user decision at wiring time.
- F7 (PLAUSIBLE): the Hall part of the ion drag may have the wrong sign. The port copies it. Worth a look at Hong and Lindzen (1976) before anybody wires it.
- F1, F2, F3, F4, F8, F9 matter at wiring time: the level range must not start above the model top, not reach below 80 km without thought (in float32 not below 23 km at all), and the heat capacity passed to `iondrag` holds the humidity already.
- The smooth clip of the vapour update breaks a conservation that ICON has: a conserving tendency that leaves a layer with less than about 2 % of its vapour loses up to 0.6 % of that layer's vapour (voted S3; matters only if somebody wires it).
- A wiring needs a model top above 75 km, gas profiles, and a deep-atmosphere factor (1 in legoESM).

UNASKED: none (votes A1 to A16, B1 to B20, C1 to C8, S1 to S19, D1 to D3, E1 to E5, R1 to R6).
