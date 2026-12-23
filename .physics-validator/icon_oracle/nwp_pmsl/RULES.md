# ICON mean sea level pressure (nwp_pmsl) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage A done** (compiled oracle, banked fixtures). No JAX code exists yet. The section
`## HANDOFF` at the end is what the next stage reads first.

Oracle: ICON release-2026.10-public `7de853356c`, `src/atm_phy_nwp/mo_nh_diagnose_pmsl.f90`
(sha256 `c7e025d4…218336`), compiled WHOLE with gfortran 10.2.0 `-O0 -ffp-contract=off`. It holds the
three routines of the scheme. The level indices and weights two of them need are produced in ICON by
three routines of another file, `src/atm_dyn_iconam/mo_nh_vert_interp.f90`, which cannot be compiled
alone; they are copied byte for byte with a sha256 per span (`extract.py`,
`banked/extract_manifest.txt`) and compiled too, so ICON's own code makes the coefficients.
`mo_exception` and `mo_fortran_tools` are the real fortran-support library (`f15d8eb5`); three
configuration modules are stubs that hold variables only (`stubs.f90`). `oracle_wrapper.f90` forwards
arguments (BIND(C)) and contains no arithmetic.

What ICON does with these routines: they run only when the output field `pres_msl` is requested
(`mo_pp_tasks.f90:1131-1201`), selected by the namelist switch `itype_pres_msl` (default 1 = GME,
`mo_io_nml.f90:250`). They read model state and write one 2-D diagnostic; nothing feeds back.

## Scope

| ICON routine (file:line) | what it computes | decision |
|---|---|---|
| `diagnose_pmsl_gme` (mo_nh_diagnose_pmsl.f90:69) | `itype_pres_msl = 1`: Trenberth/GME reduction from the lowest full level, lapse rate 6.5 K/km, corrections below 255 K and above 290.5 K | port |
| `diagnose_pmsl_ifs` (:199) | `itype_pres_msl = 3` (IFS), `4` (IFS_CORR), `5` (DWD): IFS `ppmer` reduction from a temperature interpolated to a start height above ground | port |
| `diagnose_pmsl` (:332) | `itype_pres_msl = 2` (SAI): three analytical integrations of the hydrostatic equation through `zpbl1` and `zpbl2` above the lowest level | port |

Not rows of this scheme (other file), but compiled in the oracle and banked as outputs:
`start_idx_diff_threshold` (mo_nh_vert_interp.f90:89), `prepare_extrap` (:1040),
`prepare_extrap_ifspp` (:1151). They turn height fields into the level index and weight per column
(`kextrap`, `wfac_extrap`, `zextrap` for the IFS family; `kpbl1`, `wfacpbl1`, `kpbl2`, `wfacpbl2` for
SAI). Whether they are ported with this scheme is OPEN FOR COORDINATOR (vote Q10: all three voters
recommend porting them); the oracle supports both answers.

Outside the kernels: ICON's caller smooths the result horizontally (`cell_avg` with `c_bln_avg`,
`mo_pp_tasks.f90:1210`) before it becomes `pres_msl`. That is a grid operator of the caller, not part
of these routines, and is not in the oracle.

RULE 4 search (stage A, for the record of the later port): `grep -rnIE "pmsl|pres_msl|Trenberth|ppmer"
packages src/legoesm --include=*.py` finds no sea level pressure method; `sea.?level.?pres|\bpsl\b|hypsometric`
finds only readers of forcing data and one host-side numpy formula,
`packages/coupler/legoesm/driver/diagnostics.py:1406-1411` (`p_s * exp(phis / (R_d * T_lowest))`). Nothing to
extend; nothing existing is changed by this branch.

## Harness

| file | role |
|---|---|
| `extract.py` | byte-for-byte spans of mo_nh_vert_interp.f90 (lines 65-68, 89-127, 1040-1138, 1151-1256), file sha256 pinned, span sha256 printed |
| `stubs.f90` | `mo_parallel_config` (nproma), `mo_initicon_config` (zpbl1, zpbl2), `mo_io_config` (itype_pres_msl): variables only |
| `oracle_wrapper.f90` | BIND(C) entries; each forwards to one ICON routine with the arguments of ICON's caller (`mo_pp_tasks.f90:1143-1195`); `oracle_constants` hands ICON's `grav`, `rd`, `dtdz_standardatm` to the fixture generator |
| `fixtures.py` | the five fixture cases (numpy only) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `aborts`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_pmsl_oracle.sbatch` | builds and runs everything; needs `EXPECT_SHA`, a worktree at that commit without local changes, a harness directory with committed files only, and the five banked fixtures; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `<case>.npz` (inputs `in_*`, settings `set_*`, ICON outputs `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Four builds of the same sources: `oracle` (`-O0 -ffp-contract=off`), `r8` (+ `-fdefault-real-8`),
`cov` (+ `--coverage`), `chk` (+ `-fcheck=all`). The oracle build writes the fixtures; the other three
rerun the same inputs and must give bitwise equal files. Run it with

    sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
        scripts/cluster/icon_physics/build_run_pmsl_oracle.sbatch

Build output goes to `/burg-archive/glab/users/pg2328/_icon2_build/nwp_pmsl/out/pmsl_<job>/`.

## Fixture design

One row per column; level index 0 = model top; `nlev` full levels, `nlev+1` half levels whose last
entry is the surface height. Inputs: `in_z_ifc`, `in_z_mc`, `in_temp`, `in_tempv`, `in_pres`,
`in_pres_sfc`, `in_label` (text per column). Settings: `set_zpbl1`, `set_zpbl2` (ICON namelist,
defaults 500 and 1000 m), `set_z_target`, `set_extrapol_dist` (ICON's caller passes 0 and -500 m),
`set_nproma`. Outputs: `out_pmsl_gme`, `out_pmsl_ifs` (method 3), `out_pmsl_ifs_corr` (4),
`out_pmsl_dwd` (5), `out_pmsl_sai` [Pa].

Which inputs the routines read (from the source): GME reads `temp` and `pres` at the lowest full
level, `pres_sfc`, and the surface height; IFS reads `temp` at levels `kextrap` and `kextrap+1`,
`pres_sfc`, the surface height; SAI reads `tempv` at `kpbl1`, `kpbl1+1`, `kpbl2`, `kpbl2+1` and the
lowest level, `pres` and `z_mc` at the lowest level.

Level indices are banked exactly as ICON has them: 1-based, in `1..nlev-1` (vote Q12).

| case | columns x levels | coefficients | purpose |
|---|---|---|---|
| `icon_default` | 43 x 30 | ICON's (`out_kextrap_ifs`, `out_zextrap_ifs`, `out_wfac_extrap_ifs`, the same with `_dwd`, `out_kpbl1`, `out_wfacpbl1`, `out_kpbl2`, `out_wfacpbl2`) | plausible columns, ICON settings |
| `icon_alt` | 32 x 22 | ICON's | other seed, `zpbl1/zpbl2 = 300/800`, `z_target = 100`, `extrapol_dist = -300` |
| `thresholds` | 268 x 6 | hand-set (`in_kextrap`, `in_wfac_extrap`, `in_zextrap`, `in_kpbl1`, `in_wfacpbl1`, `in_kpbl2`, `in_wfacpbl2`) | every arm of the per-column IFs except GME's last ELSE (reached by `nan_probe` only); exact ties with neighbours on either side. The `method < 3` abort is not a column case: it runs in its own process |
| `free_random` | 200 x 12 | hand-set, random | wide ranges: T 190-330 K, terrain -500..8500 m, 10 % of the columns within 0.3 mm of sea level, weights for `kextrap` in [-0.5, 1] |
| `nan_probe` | 17 x 6 | hand-set | 15 columns with one NaN input each, 2 finite twin columns (hard limit only) |

`icon_*` (recipe of vote Q17): half-level heights above ground `h_j = d1 j + (top - d1 nlev)(j/nlev)^3`,
top 23 km, lowest layer `d1` 6-380 m so the lowest full level is about 3-190 m above ground; full levels are
midpoints; `T(h) = max(T_strat, T0 + G h) + A exp(-h/H)`; `tempv = temp + U(0,3) K exp(-h/2500 m)`;
`p_sfc = 101325 Pa exp(-terrain/8000 m)(1 + U(-0.03, 0.03))`, `p = p_sfc exp(-h/8000 m)`. The first 19
columns are designed (terrain -420, -50, 0, 1e-5, 0.5, 30, 400, 800, 1499.999, 1500, 1500.001, 1750,
1999.999, 2000, 2000.001, 3000, 4500, 6000, 250 m with surface air 215-318 K), the rest random in the same
ranges. In `icon_default`, column 2 (label `special_02:height ties`, terrain exactly 0) has hand-set
lowest half levels 0, 20, 280, 740, 1280 m: its full levels are exactly 10 m (DWD start height: ICON
returns the fallback, weight 0), 150 m (IFS start height: weight 1), 510 m and 1010 m (lowest full
level + zpbl1, + zpbl2: weight 1) (vote Q20). ICON's weights in `icon_default` range from -0.47 to
0.97 (DWD) and -0.11 to 1.0 (IFS): a negative weight is ICON's extrapolation below the lowest level
when that level is above the start height.

`thresholds` (labels say which routine a column is built for; all five outputs are banked for every
column). With `p_sfc = p(nlev)` the GME surface temperature equals `temp(nlev)` exactly; with weight 1
and `zextrap = 0` the IFS surface temperature equals `temp(kextrap)`; with weights 1 the SAI
temperatures equal `tempv(kpbl1)`, `tempv(kpbl2)`. Ties built, each with a neighbour on either side:
surface temperature 255.0 and 290.5 K for GME at terrain 800 m and -300 m and for IFS at 800, -300,
+0, -0 and 4000 m; GME sea-level temperature exactly 290.5 K with the surface colder (800 m) and,
below sea level (-300 m), warmer; IFS `|vtgrad| = 1e-4` exactly; SAI gradient clamps at exactly -8e-3
and -5e-3 K/m; lowest level at exactly +-zpbl1, +-3 zpbl1 and at `-extrapol_dist`; the SAI limits
255.65 and 290.65 K; the 298.15 K cap (its neighbours are two ulp away in the input, because the sum
formed before the `MIN` lies where doubles are twice as far apart); SAI `|vtgrad_up_out| = 1e-4` exactly. Not ties but
ladders: GME terrain +-0, +-1e-5, +-1e-4, +-1.5e-4, +-1.6e-4, +-2e-4, +-1 m at 250, 280 and 300 K
(at 250 and 280 K `|ztmsl - ztstar| = 1e-6` falls between 1.5e-4 and 1.6e-4 m; at 300 K ICON sets the
two temperatures equal, :149-151, and the difference is zero); IFS terrain +-5e-5 .. +-1e-3 m around
`MAX(1e-4, |z|)`. `|vtgrad_pbl_in| = 1e-4` cannot be hit with temperatures above 128 K and
`zpbl1 = 500` (the temperature difference would have to be within 3.4e-18 K of 0.05 K, the spacing of
doubles there is 2.8e-14 K or more); the columns use the two differences next to it that 280 K allows
(spacing 5.7e-14 K).
`fixtures.py` builds each tie by repeating ONLY the compared operand (+ - * / in ICON's order, never
exp/log) and asserts that the repetition hits the tie with a neighbour on either side (vote Q19).
That says how the column was built; which arm ICON took is claimed only from the gcov counts below.

`nan_probe` (vote Q18): GME `temp(nlev)` (once with terrain 0), surface height, `pres_sfc`,
`pres(nlev)`; IFS `temp(kextrap)`, `temp(kextrap+1)`, `wfac_extrap`, `zextrap`; SAI `tempv(kpbl2)`,
`wfacpbl2`, `tempv(kpbl1)`, `tempv(nlev)`, `z_mc(nlev)`, `wfacpbl1`; plus two finite twin columns
with the SAI gradient clamped at -8e-3 and at -5e-3.

Block layouts (votes Q3, Q11, Q25): ICON works on blocks of `nproma` columns. Every case is run
three times, in blocks of 16 with a shorter last block, as one block, and with every column alone in
its block; the per-column outputs must be bitwise equal or nothing is written. Padded input slots
hold NaN (indices: the most negative int32), output buffers are pre-filled the same way, and the
padding ICON sets is checked (pressure 0, index `nlev`, weight 0.5) wherever the 16-column layout has
padding: 5 slots in `icon_default`, 4 in `thresholds`, 8 in `free_random`, 15 in `nan_probe`, none in
`icon_alt` (two full blocks). The `zextrap` padding is never set by ICON and is neither checked nor
banked (vote Q26). No fixture file is written unless every case passed all of this.

Banked size: 218,815 bytes for the five `.npz` files, 232,552 bytes with the text records.

## Translation rules found so far

These are what the Fortran requires; stage B confirms each against the banked outputs.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| P1 | `DO jb / DO jc = 1, nlen` over blocks; `pres_out(:,nblks) = 0`, `pmsl_out(nlen+1:nproma,jb) = 0` | blocks are storage only: outputs bitwise equal for three layouts (job log, `== 1 block of N == N blocks of 1: BITWISE`) | one vectorised column kernel; no blocks, no padding |
| P2 | `x(jc,nlev,jb)`, `z3d_in(jc,nlevp1,jb)`; level 1 = top | 1-based; `nlev` = lowest full level, `nlevp1` = surface half level | `x[..., -1]` |
| P3 | `w*T(jc,k) + (1-w)*T(jc,k+1)` with an integer `k` per column | `k` 1-based in `1..nlev-1`; `w` may be exactly 0 or 1 and may be negative | gather levels `k-1` and `k` (0-based); keep ICON's form: two products, one sum |
| P4 | `EXP`, `LOG` | real(8), `-O0`: calls of glibc `exp`, `log` | the glibc hooks of the existing compare scripts |
| P5 | `MAX`/`MIN`, five sites | gfortran 10.2 `-O0`: one `maxsd`/`minsd` per site, operand order chosen by the compiler (`banked/minmax_sites.txt`): `:300 MAX(1e-4, ABS(z))` = `(ABS(z) > 1e-4) ? ABS(z) : 1e-4`; `:410 MAX(v, -8e-3)` = `(-8e-3 > v) ? -8e-3 : v`; `:411 MIN(v, -5e-3)` = `(-5e-3 < v) ? -5e-3 : v`; `:446 MIN(298.15, x)` = `(298.15 < x) ? 298.15 : x`; `:447 MAX(248.15, x)` = `(248.15 > x) ? 248.15 : x` | `icon_switches.fmax_gf10(p, q)` / `fmin_gf10(p, q)` with `p` = the operand before `?` above |
| P6 | `SIGN(MAX(1e-4, ABS(z)), z)` | `z = -0.0` gives the negative sign (columns with terrain `-0.0` are banked) | `jnp.copysign` |
| P7 | `IF / ELSE IF / ELSE` on real comparisons | operators exactly as written: all strict (`<`, `>`) except `tsfc_mod >= t_high` (:291; by the source a `>` there would change the IFS columns with exactly 290.5 K at 800 and 4000 m, which a mutant in stage B can show); with NaN every comparison is false and the last ELSE runs | `jnp.where` chain in ICON's order (hard form) |
| P8 | `zrg = 1/grav`, `zthird = 1/3`, `zlapse*rd*zrg*(...)`, `zlapse*zrg*geop_sfc`, `-grav/(rd*vtgrad)*LOG(...)` | evaluated left to right as written; `zrg` is a run-time division | same association order |
| P9 | `IF (method < 3) CALL finish(...)` | static integer; any `method >= 3` is accepted and all but 3 behave as 4 | raise at entry on the static value |
| P10 | module variables `zpbl1`, `zpbl2`; arguments `z_target`, `extrapol_dist`; literals 255.0, 290.5, 255.65, 290.65, 298.15, 248.15, 1e-4, 1e-6, -8e-3, -5e-3, 6.5e-3 | namelist defaults 500, 1000 (`mo_initicon_nml.f90:276-277`); caller constants 0, -500 (`mo_pp_tasks.f90:1088-1089`) | config fields and module-level constants |
| P11 | `rd`, `grav`, `dtdz_standardatm` | `mo_granules_phys.f90:15-16`, `mo_physical_constants.f90:163`; the oracle prints `grav=9.80665 rd=287.04 dtdz_standardatm=-0.0065` | `constants.g_icon`, `constants.R_d_icon` exist; `dtdz_standardatm` has no repo constant yet |
| O1 | routines of a module that cannot be compiled alone | verbatim span, sha256 checked | `extract.py` |
| O2 | configuration modules | variables only, no arithmetic | `stubs.f90` |

Measured facts the port can rely on (banked fixtures, job in HANDOFF):
- Methods 4 and 5 are the same kernel: with the same coefficients `out_pmsl_dwd` is bitwise equal to
  `out_pmsl_ifs_corr` (cases `thresholds`, `free_random`, `nan_probe`). In the `icon_*` cases they
  differ only through the coefficients (`prepare_extrap_ifspp` starts from 10 m instead of 150 m
  below 1500 m terrain, blended up to 2000 m).
- Method 3 differs from method 4 in 19 of the 43 `icon_default` columns, by up to 2998 Pa (the
  `tmsl_mod = tmsl` line, :294-296).
- A NaN in any input a routine reads gives NaN in that routine's output and leaves the other
  routines finite (17 probe columns). In particular a NaN `tempv(kpbl2)` is NOT replaced by a clamp
  value at :410-411 (`RESULT nan_probe sai:tempv(kpbl2)=nan: pmsl_sai NaN, bitwise equal to no twin`).

Switches on model state, as leads for the smooth default of stage C (nothing is decided here):
GME `ztstar < 255`, `ztmsl > 290.5` with `ztstar > 290.5`, `|ztmsl - ztstar| < 1e-6`; IFS the
three-way choice of `tsfc_mod`, the three-way cap of `tmsl_mod`, `|vtgrad| > 1e-4`; SAI the two
gradient clamps, the limits 255.65 / 290.65 with the 298.15 cap, and three `|gradient| > 1e-4`
formula switches. Tests that depend on heights only (terrain, lowest level, `zpbl`, `extrapol_dist`)
and the method number are grid-static: GME `|zrg*geop_sfc| > 1e-4`, IFS `SIGN(MAX(1e-4,|z|), z)`,
SAI `|zdiff|` against `zpbl1` and `3 zpbl1`, `zdiff > extrapol_dist`.

## Evidence

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_pmsl/oracle_<job>.log`; build
output: `/burg-archive/glab/users/pg2328/_icon2_build/nwp_pmsl/out/pmsl_<job>/`. All jobs ran on Intel Xeon
Gold 6226R nodes, glibc 2.28, python 3.11.15, numpy 2.4.3 (the `cpu`, `glibc` and `python` lines of each log;
`banked/manifest.txt` is the record of job 11922742).

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11922657 | 9cc25f6383 | first build, two block layouts (node g064) | `ORACLE_JOB_DONE`; its five fixture sha256 are the ones banked later |
| 11922687 | 3009b04858 | wrote the banked fixtures (node g006) | `case thresholds: 268 columns x 6 levels, 17 blocks of 16 (last 12) == 1 block of 268 == 268 blocks of 1: BITWISE; 5 outputs, non-finite: []` (and the same line for the other cases); `RESULT compare .../fix_oracle vs .../fix_r8: BITWISE`, likewise `fix_cov`, `fix_chk`; `ORACLE_JOB_DONE` |
| 11922708 | cb9657cd50 | verification with the fixtures committed (node g006) | `RESULT compare <job tree>/.physics-validator/icon_oracle/nwp_pmsl/banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; the three control compares `BITWISE`; `ORACLE_JOB_DONE` |
| 11922742 | 4285ec8141 | after review round 1: rewrote `thresholds` (two columns of the 298.15 K cap), other four cases unchanged (node g064) | `case thresholds: 268 columns x 6 levels, 17 blocks of 16 (last 12) == 1 block of 268 == 268 blocks of 1: BITWISE; 5 outputs, non-finite: []`; `RESULT compare .../fix_oracle vs .../fix_r8: BITWISE`, likewise `fix_cov`, `fix_chk`; `INFO regenerated fixtures differ from the banked ones (not a gate): 2 arrays, thresholds`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11922754 | 3c3b80a044 | verification of the committed files after the rewrite (node g207) | `RESULT compare <job tree>/.physics-validator/icon_oracle/nwp_pmsl/banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; the three control compares `BITWISE`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11922785 | a2d69b33ab | rerun after review round 2 (tighter gates; node g006) | same lines as job 11922754; `RESULT [oracle] abort ifs_method_2 (mo_nh_diagnose_pmsl.f90:247-250): rc=1, ICON message found -> DIED AS EXPECTED`; `ORACLE_JOB_DONE` |
| 11922802 | ad4b9d6705 | rerun after review round 3 (job file without the bootstrap exemption; node g006) | `RESULT compare <job tree>/.physics-validator/icon_oracle/nwp_pmsl/banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; the three control compares `BITWISE`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11922846 | c5c17deda2 | rerun after review round 5 (job file without `DEV` and `BUILD_ONLY`; node g006) | `RESULT compare <job tree>/.physics-validator/icon_oracle/nwp_pmsl/banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; the three control compares `BITWISE`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11922896 | 7cef83bb28 | rerun after review round 6 (the job file as it is now; node g006) | `RESULT fixtures 5 cases written to .../pmsl_11922896/fix_oracle`; `RESULT compare .../fix_oracle vs .../fix_r8: BITWISE`, likewise `fix_cov`, `fix_chk`; `RESULT compare <job tree>/.physics-validator/icon_oracle/nwp_pmsl/banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |

- Fixtures written: `RESULT fixtures 5 cases written to .../pmsl_11922742/fix_oracle`, `fixture bytes 218815 total`
  (the banked files: `thresholds.npz` from job 11922742; the other four have the same sha256 in jobs
  11922657, 11922687, 11922708 and 11922742; `banked/manifest.txt` is the one of job 11922742).
- `-fdefault-real-8` control: bitwise equal. The log also shows `built oracle: 956cc251c555424c` and
  `built r8: 956cc251c555424c`: the two libraries are the same bytes, so the equality of their outputs
  holds by construction. It shows that the compiled code does not depend on the default REAL kind; it
  does not show that the sources hold no default-kind literal (`mo_kind.f90:111-112` has two, both
  exactly representable).
- `-fcheck=all` control: bitwise equal, no run-time error: no fixture reads out of bounds.
- Coverage (`cov` build, all five cases in three layouts plus the abort runs): kernels
  `Lines executed:100.00% of 114`, `Taken at least once:80.77% of 104`; helpers
  `Lines executed:100.00% of 65`, `Taken at least once:83.16% of 95`; `RESULT uncovered: 36 entries`.
  The numbers are the same in every later job of the table. gcov counts of job 11922708: GME :162 6 times (2 probe columns x 3 layouts); the two arms of the four
  formula switches: IFS 3895 / 1146 (:304 / :307), SAI step 1 1653 / 27, step 2 1641 / 39, step 3 1632 / 48.
- Abort paths, each in its own process, in the `oracle`, `cov` and `chk` builds:
  `RESULT [oracle] abort ifs_method_2 (mo_nh_diagnose_pmsl.f90:247-250): rc=1, ICON message found -> DIED AS EXPECTED`,
  `RESULT [oracle] abort control ifs_method_3_control (same call with method 3): rc=0 -> RETURNED`,
  `RESULT [oracle] abort prepare_extrap_no_kpbl (mo_nh_vert_interp.f90:1133-1136): rc=1, ICON message found -> DIED AS EXPECTED`,
  `RESULT [oracle] abort control prepare_extrap_control (same call without the NaN height): rc=0 -> RETURNED`.
- Reproducibility: jobs 11922657 (node g064), 11922687 and 11922708 (node g006) wrote fixture files with
  the same five sha256 (`fixture ...` lines of each log); job 11922742 (node g064) changed only
  `thresholds.npz`, on purpose, and job 11922754 (node g207) wrote the same five files as 11922742.
- Not measured here: any JAX result. Nothing in this stage imports JAX.

## UNCOVERED

Measured by gcov on the `cov` build (`banked/coverage.txt`, `banked/uncovered.txt`; the list is
generated, every never-taken branch outcome and unexecuted line of the six routines).

The three routines of the scheme: every executable line ran (114 of 114) and every arm of every
source-level IF ran. 20 branch outcomes were never taken; all 20 sit on the `SUBROUTINE` statement
lines (69; 199-201; 332-333), one per assumed-shape dummy argument (5 + 7 + 8): gfortran's entry
code for an array descriptor with stride 0. They have no counterpart in the Fortran source.

What the fixtures reach only in a special way, or not at all:
- `zalph = rd*zlapse*zrg` (GME, :161-162) ran only for the two NaN probe columns
  (`gme:temp(nlev)=nan,z_sfc=0`, `gme+ifs:z_sfc=nan`; gcov count 6 = 2 columns x 3 layouts). It is
  unreachable whenever the surface temperature `ztstar` and the surface height are finite numbers: it
  needs `|zrg*geop_sfc| <= 1e-4` and `|ztmsl - ztstar| >= 1e-6`, but there the increment
  `zlapse*zrg*geop_sfc` is at most 6.5e-7 K and the rounding of the sum adds at most the spacing of
  doubles at `ztstar` (5.7e-14 K near 290 K), far below 1e-6 (vote Q8). Finite inputs that make `ztstar` NaN (both
  pressures zero) reach it like a NaN input does; no fixture does that.
- `tempv_out_pbl1 = MAX(248.15, tempv_out_pbl1)` (SAI, :447) runs, but can never change its operand,
  which is above 290.65 K at that point.
- The abort `method < 3` (:247-250) runs only in the abort subprocess (below).
- `method >= 6`: ICON's routine accepts it and treats it as 4; ICON's caller never passes it; not run.
- OpenACC and OpenMP paths (`lzacc`, the `!$ACC` / `!$OMP` lines): not compiled; the oracle is the
  CPU build without OpenMP.
- Ties not built: SAI `|vtgrad_pbl_in| = 1e-4` (not reachable for temperatures above 128 K, see
  "Fixture design"; the two adjacent differences at 280 K only); GME `|ztmsl - ztstar| = 1e-6` (for temperatures above 128 K the
  difference is a multiple of 2^-45 K, which the double 1e-6 is not; terrain 1.5e-4 m and 1.6e-4 m lie
  on either side). SAI `|vtgrad_pbl_out| = 1e-4` has no column built for it; both of its arms run.
- Not every combination of arms: each arm of each switch runs, the 2^3 combinations of the three SAI
  formula switches were not designed one by one. Stage B can count them with the port.
- Settings: only ICON's (`zpbl 500/1000`, target 0, distance -500) and one alternative. Infinite
  inputs: none.

The three helper routines of mo_nh_vert_interp.f90: every executable line ran (65 of 65). 16 branch
outcomes were never taken: 10 on the `SUBROUTINE` lines (descriptor entry code, as above); 4 at the
two calls of `start_idx_diff_threshold` (:1098, :1227; argument passing of array sections); 1 inside
gfortran's inline `MINVAL` (:105); and 1 that is real: `SELECT CASE (itype_pres_msl)` in
`prepare_extrap_ifspp` (:1182-1187) with a value other than 3, 4, 5, which would leave `zagl_extrap`
undefined and which ICON's caller never does. Also not run: a column whose model top is within the
threshold of its reference height (ICON then reads level 0, out of bounds; the fixtures keep the top
at 23 km and the `chk` build confirms no out-of-bounds read), and the OpenACC variant of
`start_idx_diff_threshold` (:111-125).

## Votes (Claude / GLM / codex; majority wins)

Prompts and answers: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_pmsl/voteA*`
(codex jobs 11922603, 11922619, 11922659, 11922681, and 11922719 for Q27-Q29; GLM through its tool, which
refused requests for about an hour, so its answers to Q26-Q29 came after the two other votes).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | index/weight inputs: also compile ICON's three prepare routines as sha-checked spans and add hand-set cases (A) / numpy only (B) | A | A | A | A |
| Q2 | framework modules: one stubs file for all five (A) / real fortran-support for mo_exception and mo_fortran_tools, stubs for the three config modules (B) | B | A | B | B |
| Q3 | blocks of 16 with a short last block, NaN padding, NaN pre-fill (A) / one block (B) | A | A | A | A |
| Q4 | four cases icon_default, icon_alt, thresholds, free_random (A) / two (B) / one (C) | A | A | A | A |
| Q5 | NaN: listing of the maxsd/minsd sites only (A) / NaN probe case (B) / neither (C) | B | A | B | B |
| Q6 | abort paths: UNCOVERED (A) / in a subprocess that must die (B) | B | B | B | B |
| Q7 | control build with `-fcheck=all`, outputs bitwise equal (A) / no (B) | A | A | A | A |
| Q8 | GME last ELSE and SAI `MAX(248.15, .)`: both "UNCOVERED" (A) / the ELSE "unreachable for finite inputs", the MAX "executed but inert" (B) | A | B | B | B |
| Q9 | file names and `in_/set_/out_` keys as in aes_tmx (A) | A | A | A | A |
| Q10 | RECOMMENDATION to the coordinator: port the three helper routines with this scheme (A) / kernels take indices and weights as plain inputs (B) | A | A | A | A (coordinator decides) |
| Q11 | rerun every case as one full block, bitwise equal (A) | A | A | A | A |
| Q12 | banked indices as ICON returns them, 1-based (A) / rebased (B) | A | A | A | A |
| Q13 | with the NaN probe, also bank the maxsd/minsd listing (A) | A | A | A | A |
| Q14 | abort callback of `finish()`: `ERROR STOP 'icon_pmsl_oracle: ICON called finish()'` as in effective_radius (A) | A | A | A | A |
| Q15 | coverage record: gcov summary plus generated list of every unexecuted line and never-taken branch (A) / summary and hand-written list (B) | A | A | A | A |
| Q16 | a non-finite output outside the NaN probe fails the job, nothing is written (A) | A | A | A | A |
| Q17 | profile recipe of the icon_* cases (A) / other (B) | A | B | A | A |
| Q18 | list of NaN probe columns (A) | A | A | A | A |
| Q19 | exact ties: repeat only the compared operand in numpy and assert it (A) / no assertion (B) | A | A | A | A |
| Q20 | one icon_default column with full levels exactly at 10, 150, 510, 1010 m (A) / report the ties UNCOVERED (B) | A | A | A | A |
| Q21 | for each abort, the same call made valid must return normally (A) | A | A | A | A |
| Q22 | gate = banked outputs reproduce from banked inputs; regenerated inputs compared for information only (A) / both gates (B) | A | A | A | A |
| Q23 | ICON's constants for the tie construction come from the compiled library (A) / literals (B) | A | A | A | A |
| Q24 | control builds replay the oracle build's inputs (A) / regenerate (B) | A | A | A | A |
| Q25 | third block layout, every column alone in its block (A) / a sixth case of thick-layer columns (B) / neither (C) | A | A | A | A |
| Q26 | no check on the `zextrap` padding, which ICON never sets (A) / keep "still NaN" (B) | A | A | A | A |
| Q27 | `free_random`: weight of the IFS interpolation drawn from [-0.5, 1] because ICON returns negative weights (A) / [0, 1] as Q4 was worded (B) | A | A | A | A |
| Q28 | job fails if an index from ICON is outside `1..nlev-1`, if the padding ICON sets is not exactly (0, nlev, 0.5), or if the coefficients for methods 3 and 4 differ (A) / no such checks (B) | A | A | A | A |
| Q29 | keep the two finite twin columns in `nan_probe` (A) / remove (B) | A | A | A | A |

Notes on the votes.
- Q17: GLM answered B only to require that the terrain bands (<= 1500, 1500-2000, >= 2000 m) and the
  surface temperature range be part of the recipe; they are, through Q4 (terrain -420..6000 m incl. 1500
  and 2000 m, 215-318 K), which GLM approved in the other half of the same vote.
- Q8: all three agree on the argument; the result is the wording used in UNCOVERED.
- Findings taken from the voters: codex — `zextrap` padding is undefined (Q26); weight 1 does not by
  itself give an exact gradient tie, verify the operand (Q19); SAI refers to the lowest full level,
  GME and IFS to the surface (the designed columns set the two heights separately); a shallow profile
  makes ICON read level 0 before the abort (the abort control uses a NaN height instead, and it also
  dies with ICON's message in the `chk` build); the recipe must assert decreasing half levels
  (asserted); the height tie is masked by other columns in `MINVAL` (Q25); the information-only
  comparison could stop the job under `set -e` (fixed). GLM — `wfacpbl2 = NaN` reaches the same clamp
  site as `tempv(kpbl2) = NaN` (both are probe columns); make sure an IFS method processes the
  height-tie column (methods 3, 4 and 5 run on every column).
- An expectation of the author that did not hold: a NaN `tempv(kpbl2)` was expected to be replaced by
  -8e-3 or -5e-3 at the clamps (:410-411) and so give a finite pressure. Measured: NaN (P5 explains
  why: the compiler put the constant first in both comparisons).

## Review record (stage A)

Round 1, commit `4041c68942`. codex (job 11922719, `reviewA1_codex.out`): **FIX**, nine findings, all
checked against the files and all accepted:
1. A failing `git status` passed the clean-tree checks of the sbatch file -> `clean()` now fails on it.
2. With no banked fixtures the job skipped the replay gate and still printed `ORACLE_JOB_DONE` -> the
   banked fixtures are required (see rounds 2 and 3 for the exemption that was tried and removed).
3. A missing routine or an empty `.gcov` gave a clean coverage listing -> `run_oracle.py uncovered`
   fails unless all six routines have line and branch data; the gcov summary must hold both files.
4. Fixture files were written case by case, so a failure in a later case left earlier files -> all
   cases run first, files are written only if every case passed.
5. RULES.md claimed GME ties at 255 / 290.5 K at terrain +-0; they exist at 800 and -300 m only (at
   terrain 0 the GME result is `p_sfc` whatever the temperature) -> the text now lists what is built.
6. The two neighbours of the 298.15 K cap were one ulp away in the input and the sum formed before the
   `MIN` rounded them back onto the tie. Consistent with it, in the fixtures banked before the fix the
   "above" column gave the same pressure as the tie (100724.32095194193 Pa) -> neighbours two ulp away, the
   operand of the `MIN` asserted on either side; `thresholds.npz` rewritten (job 11922742: two input
   values and their `out_pmsl_sai` changed, nothing else).
7. "thresholds covers every IF arm" was too strong (GME's last ELSE needs NaN, the abort needs its
   subprocess) -> reworded.
8. `icon_alt` has no padding to check, and `nan_probe` is 15 one-NaN columns plus 2 finite twins ->
   stated.
9. Identical `oracle` and `r8` libraries do not prove that the sources hold no default-kind REAL ->
   the claim now says what the control shows.
GLM: not reached. Its tool answered "429 Rate limit reached for requests" to every review request.

Round 2, commit `3c3b80a044`. codex (job 11922755, `reviewA2_codex.out`): **FIX**. It confirmed the
fixes of findings 1, 3 (in part), 4, 5, 6, 8, 9 and reported:
- finding 2 only partly fixed: any non-empty `BOOTSTRAP` skipped the replay, even with fixtures banked
  -> narrowed to `BOOTSTRAP=1` with an empty bank (removed altogether in round 3).
- the HANDOFF cited job 11922742 as the verification of the rewritten `thresholds` case; that job had
  replayed the previous file -> job 11922754 (commit `3c3b80a044`) is the verification and is cited.
- the coverage listing could pass without execution data (a missing `.gcda` gives `.gcov` files full of
  unexecuted lines) -> `run_oracle.py uncovered` fails unless every routine has an executed line. Checked
  by hand on the `.gcov` of job 11922754 with every count replaced by `#####`: refused with "no executed
  line or no branch data for start_idx_diff_threshold (missing .gcda?)"; the real file gives
  `RESULT uncovered: 36 entries in 6 routines`.
- P7 said all comparisons are strict; `tsfc_mod >= t_high` (:291) is not -> P7 corrected.
- "unreachable for finite inputs" (GME :161-162) was too broad: zero pressures give a NaN `ztstar` ->
  the claim now requires a finite `ztstar` and surface height.
- finding 7 only partly fixed: the abort is reachable with finite inputs -> the table row says so.
GLM: still not reached (same rate limit).

Round 3, commit `a2d69b33ab`. codex (job 11922786, `reviewA3_codex.out`): **FIX**. Round-2 items
confirmed fixed, except:
- the `BOOTSTRAP=1` path could not run: with an empty bank `ls` fails and `set -e` stops the job before
  the exemption -> the exemption is deleted. Five banked files are always required and replayed; a
  regenerated case is banked by a first job that still verifies the old bank (as job 11922742 did).
- the bound in the unreachability argument ignored the rounding of the sum -> stated with it.
- "not representable" was said without the temperature range it holds for -> stated for temperatures
  above 128 K.
- the 1e-6 crossing of the GME terrain ladder does not apply at 300 K -> said.
GLM: still not reached.

Round 4, commit `ad4b9d6705`. codex (job 11922803, `reviewA4_codex.out`): **FIX**, one item: all round-3
fixes confirmed; "its two nearest neighbours are used" (the `|vtgrad_pbl_in|` columns) is true at 280 K
but not over the whole range above 128 K -> the text now says "at 280 K". No code and no banked file
is affected.
GLM: not reached for a review in any round ("429 Rate limit reached for requests" on every review request;
its tool answered only the vote on Q26-Q29 in between).

Round 5, commit `1785959deb` (RULES.md only since round 4). codex (job 11922840, `reviewA5_codex.out`):
**FIX**, one new item and nothing else: any non-empty `DEV` (also `DEV=0`) skipped the HEAD and
clean-tree checks of the job file while the manifest still recorded `EXPECT_SHA` -> the `DEV` and
`BUILD_ONLY` switches are deleted (they were never used in this work); the job file has no exemption
left: it needs `EXPECT_SHA`, a clean worktree at that commit, and five banked files.
GLM: not reached.

Round 6, commit `c5c17deda2`. codex (job 11922847, `reviewA6_codex.out`): **FIX**. The round-5 item is
confirmed fixed. One item remains: the clean-tree check ignored untracked files, so an untracked
`fixtures/__init__.py` in the harness directory would be imported in place of the committed
`fixtures.py` while the job still named `EXPECT_SHA` -> the job now stops if the harness directory holds
any file that is not committed, untracked or ignored. Checked by hand in the edit tree: the status
command of the job file prints nothing for the clean tree, `?? .../fixtures/__init__.py` for a planted
package and `!! .../_probe_x.py` for a planted ignored file.
GLM: not reached.

Result of the review: **not converged**. Six rounds are the limit of the brief. codex answered FIX six
times with 9, 6, 4, 1, 1 and 1 findings; every finding is fixed; none of them changed a banked number
except the two columns of round 1, finding 6. The fix of the last finding has been run (last row of the
Evidence table) but not reviewed. GLM reviewed nothing.

## OPEN FOR COORDINATOR

1. Helper routines `prepare_extrap`, `prepare_extrap_ifspp`, `start_idx_diff_threshold`
   (`src/atm_dyn_iconam/mo_nh_vert_interp.f90:1040, 1151, 89`): not in this scheme's file list. Port
   them with nwp_pmsl (then three rows are added to `docs/icon_port/schemes/nwp_pmsl.json`), or keep the
   index and weight arrays as plain inputs of the kernels? Claude, GLM and codex all recommend porting
   (Q10). The oracle already compiles them and banks their outputs, so stage B can go either way; until
   the answer comes, stage B ports the three kernels with indices and weights as inputs.
2. ICON's `pres_msl` output is the kernel result after a horizontal `cell_avg` (`mo_pp_tasks.f90:1210`).
   The standalone kernels do not contain it. It matters only when the kernel is wired to an output.
3. Wiring is not part of this work. The repo's `psl` diagnostic
   (`packages/coupler/legoesm/driver/diagnostics.py:1406-1411`) is untouched; replacing its method would
   change the comparability of scored `psl`.
4. The stage-A review did not converge. codex reviewed six rounds and found something each time (the
   last three rounds one item each, about gates of the job file, none about a banked number); all are
   fixed, the last fix is unreviewed. GLM did not review stage A: its tool refused every review request
   with "429 Rate limit reached for requests" (it answered all votes). One more codex round and a GLM
   pass over the harness are outstanding; the next stage can start from the banked fixtures meanwhile.

## HANDOFF

Branch `feat/icon2-nwp_pmsl` (pushed). The banked fixtures: four cases as first written at commit
`3009b04858` (job 11922687), `thresholds` as rewritten at `4285ec8141` (job 11922742) after review
round 1. The committed files were verified by job 11922754 at commit `3c3b80a044` (replay of the banked
inputs bitwise equal to the banked outputs; regenerated fixtures bitwise equal to the banked ones).
Later commits changed gates of the job file and of `run_oracle.py uncovered` and this file, never a banked
`.npz`; every later job in the Evidence table replayed the committed files bitwise again, the last one
(11922896) at commit `7cef83bb28`, which holds the harness as it is now. The commit after it changes
this file only.

Done in stage A (proof: the Evidence table)
- Routine table: `docs/icon_port/schemes/nwp_pmsl.json`, three rows, all flags false.
- Oracle harness in this directory and `scripts/cluster/icon_physics/build_run_pmsl_oracle.sbatch`.
- Five banked cases, 560 columns, 218,815 bytes; reproduced bitwise from their own inputs
  (`RESULT compare .../banked vs .../replay_banked: BITWISE`, job 11922754).
- Controls: `-fdefault-real-8`, `--coverage`, `-fcheck=all` builds bitwise equal; three block layouts
  bitwise equal; both abort paths die with ICON's message and their valid twins return.
- Coverage: every line and every source-level IF arm of the three kernels; UNCOVERED section above.

Next (stage B, hard port)
1. Search before building (RULE 4) and vote the module location and names. The repo has no sea level
   pressure method (search recorded under Scope).
2. One pure JAX kernel per routine (or one with a static method switch for 3/4/5), column-vectorised (P1).
   Inputs as in "Fixture design"; for the `icon_*` cases take the coefficients from `out_kextrap_ifs`,
   `out_zextrap_ifs`, `out_wfac_extrap_ifs` (methods 3 and 4), the `_dwd` ones (method 5) and
   `out_kpbl1`, `out_wfacpbl1`, `out_kpbl2`, `out_wfacpbl2`; for the other cases from `in_*`. Indices are
   1-based (P3). Settings come from `set_*`.
3. `port/compare_port.py`: bitwise on all five cases with the strict XLA flags and the glibc `exp`/`log`
   hooks (P4); `nan_probe` holds NaN, compare bytes. Localise the first diverging quantity on a mismatch.
   A one-site mutant must make the comparison fail.
4. P5: use the operand order of each MAX/MIN site from the table; `nan_probe` checks :410-411.
5. Count the arms the port takes per banked column (a branch census) and compare with the column
   labels of `thresholds`; this is the check of the achieved ties that stage A could not do in ICON.
6. `dtdz_standardatm = -6.5e-3` has no repo constant; `constants.g_icon` and `constants.R_d_icon` exist
   (P11). The coordinator's rule for `constants.py`: add only if truly missing, directly after the most
   related constant.
7. ICON accepts any `method >= 3`; the repo's dispatch rule wants a raise on unknown values. Vote it.
8. If the coordinator says yes to item 1 of OPEN FOR COORDINATOR: port the three helper routines against
   the banked coefficients of the `icon_*` cases. Their per-block scan start (`start_idx_diff_threshold`)
   only bounds the loop; the three layouts give the same coefficients bitwise, so a per-column search is
   what has to be matched. Column `special_02:height ties` holds the `>=` / `<` ties.

Later stages: the switch list under "Translation rules" is the starting point for the smooth default
(stage C); the `dwd == ifs_corr` identity and the NaN table are ready-made tests.

Open votes: none. Reviews: NOT converged. codex said FIX in each of six rounds (9, 6, 4, 1, 1, 1
findings, all fixed; the last fix is unreviewed). GLM voted on every item but could not be reached for a
review (tool rate limit). See "Review record".

OPEN FOR COORDINATOR: the four items of the section above (helper routines; horizontal `cell_avg` of
ICON's output; wiring; the review that did not converge and the missing GLM review).
