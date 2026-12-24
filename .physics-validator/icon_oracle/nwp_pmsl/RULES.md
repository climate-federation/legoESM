# ICON mean sea level pressure (nwp_pmsl) — ForTress rules (CLAUDE.md RULE 6)

Status: **stages A, B and C done** (compiled oracle; hard port, bitwise with glibc's `exp` and `log` and fixed XLA flags;
differentiable default with its tests) for the three pressure kernels and for the three routines that make their level
indices and weights (the latter added by the coordinator's vote of 2026-12-24). Stage D (final review, pull request): the verdicts are in `verdicts.txt` in the log
directory and in the pull request. The section `## HANDOFF` at the end is what the next stage reads first.

Oracle: ICON release-2026.10-public `7de853356c`, `src/atm_phy_nwp/mo_nh_diagnose_pmsl.f90`
(sha256 `c7e025d4…218336`), compiled WHOLE with gfortran 10.2.0 `-O0 -ffp-contract=off`. It holds the
three pressure routines. The level indices and weights two of them need are produced in ICON by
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

| ICON routine (file:line) | what it computes | port (`packages/atmosphere/legoesm/atmosphere/physics/icon_pmsl.py`) |
|---|---|---|
| `diagnose_pmsl_gme` (mo_nh_diagnose_pmsl.f90:69) | `itype_pres_msl = 1`: Trenberth/GME reduction from the lowest full level, lapse rate 6.5 K/km, corrections below 255 K and above 290.5 K | `icon_pmsl_gme` |
| `diagnose_pmsl_ifs` (:199) | `itype_pres_msl = 3` (IFS), `4` (IFS_CORR), `5` (DWD): IFS `ppmer` reduction from a temperature interpolated to a start height above ground | `icon_pmsl_ifs(..., method)` |
| `diagnose_pmsl` (:332) | `itype_pres_msl = 2` (SAI): three analytical integrations of the hydrostatic equation through `zpbl1` and `zpbl2` above the lowest level | `icon_pmsl_sai` |
| `prepare_extrap_ifspp` (mo_nh_vert_interp.f90:1151) | for methods 3, 4, 5: the start height above ground (150 m; method 5: 10 m, blended to 150 m over terrain between 1500 and 2000 m), the level above it, its weight | `icon_pmsl_ifs_levels(z, z_sfc, method)` |
| `prepare_extrap` (mo_nh_vert_interp.f90:1040) | for SAI: the levels above `zpbl1` and `zpbl2` over the lowest full level, and their weights | `icon_pmsl_sai_levels(z, config)` |
| `start_idx_diff_threshold` (mo_nh_vert_interp.f90:89) | the level at which the search loops of the two routines above start, one number per block of columns | `icon_pmsl_scan_start(z, z_ref, threshold)`; the port's own search does not use it (P14) |

The last three routines read heights only. The other routines of `mo_nh_vert_interp.f90` (vertical interpolation of
analyses and output) are not part of this scheme.

RULE 4 search for the level routines (2026-12-24, `packages` and `src/legoesm`, `*.py`):

| grep | found | used |
|---|---|---|
| `prepare_extrap\|start_idx_diff\|kpbl1\|kextrap\|zextrap\|wfacpbl` | this module only | - |
| `searchsorted`, `def .*(bracket\|interp\|find_level\|height_index\|level_index)`, `argmax(` | `turbulence/clubb.py pvertinterp` (linear in pressure, returns the value, first match, ties the other way, no extrapolation), `gcm/icon_nh_metrics.py _first_bracketing_level` (numpy, private, first match, both ends inclusive), `convection/kain_fritsch.py _interp_profile_at_height` (`jnp.interp`: value only, no extrapolation) | nothing: none returns ICON's index and weight, takes the last match, or extrapolates from the lowest pair |
| `prepare_lin_intp\|mo_nh_vert_interp` in `docs/icon_port` and `packages` | no other port of that file | - |

RULE 4 search for the pressure kernels (repeated for the port on 2026-12-24, `packages` and `src/legoesm`, `*.py`):

| grep | found | used |
|---|---|---|
| `pmsl\|pres_msl\|Trenberth\|ppmer\|sea.?level.?pres\|psl\|slp\|hypsometric\|below.?ground` | readers of forcing data, NEMO bulk code, and one host-side numpy formula, `packages/coupler/legoesm/driver/diagnostics.py:1406-1411, 1614-1623, 2228-2234`: `p_s * exp(phis / (R_d * T_lowest))` | nothing: that formula takes the lowest-level temperature for the whole column below ground, has no lapse rate and no temperature limits, and runs in numpy outside JAX, so it cannot be extended to any of ICON's three methods. It is not changed |
| `0\.0065\|6\.5e-3` | lapse rates of idealised cases, `land/snow_bands.py`, `physics/five.py`; no shared constant | new `constants.dtdz_standardatm_icon` (vote B6) |
| `g_icon`, `R_d_icon` | ICON's `grav` and `rd` in `constants.py` | reused |
| MAX/MIN, switches | `icon_switches.fmax_gf10`, `fmin_gf10`, `Switches`, `if_`, `and_`; `core.smooth.max_rel`, `min_rel`, `positive_part_rel` | reused |
| `def glibc` | glibc hook of `aes_muphys/port/compare_port.py` | reused by `port/compare_port.py` |

## Harness

| file | role |
|---|---|
| `extract.py` | byte-for-byte spans of mo_nh_vert_interp.f90 (lines 65-68, 89-127, 1040-1138, 1151-1256), file sha256 pinned, span sha256 printed; since the level cases its module header also makes `start_idx_diff_threshold` public |
| `stubs.f90` | `mo_parallel_config` (nproma), `mo_initicon_config` (zpbl1, zpbl2), `mo_io_config` (itype_pres_msl): variables only |
| `oracle_wrapper.f90` | BIND(C) entries; each forwards to one ICON routine with the arguments of ICON's caller (`mo_pp_tasks.f90:1143-1195`); `oracle_scan_start` calls `start_idx_diff_threshold` directly; `oracle_constants` hands ICON's `grav`, `rd`, `dtdz_standardatm` to the fixture generator |
| `fixtures.py` | the six fixture cases with pressures and the three level cases (numpy only) |
| `run_oracle.py` | `fixtures`, `replay`, `levels`, `levels-replay`, `compare`, `aborts`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_pmsl_oracle.sbatch` | builds and runs everything; needs `EXPECT_SHA`, a worktree at that commit without local changes, a harness directory with committed files only, the six banked fixtures and the three banked level cases; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `<case>.npz` (inputs `in_*`, settings `set_*`, ICON outputs `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |
| `banked/levels/` | the three level cases with their `manifest.txt` (the one of `banked/`: job 11936237 wrote these files again, same bytes), `coverage.txt` and `uncovered.txt` (all nine cases together) |
| `port/compare_port.py` | the JAX port against the banked outputs, bitwise, eager and jit; `--levels`: the level routines instead of the pressures; `--mutant SITE` plants one changed operation |
| `port/smooth_gaps.py` | the gaps of the smooth default per column; writes `tests/atmosphere/icon_pmsl_smooth_gaps.json` |
| `tests/atmosphere/test_icon_pmsl_oracle.py`, `test_icon_pmsl_smooth.py` | hard form and controls; gaps, gradients, jit |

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
| `smooth_bands` | 53 x 6 | hand-set | 0.3 and 0.7 of the way into each smoothing band of the port's default (vote C7), plus one column with sea level 5e-7 K warmer than the surface; the label names the switch. The four columns for step 1 of SAI have their lowest level at 1600 m, where no inversion is restored; lower down step 3 repeats the gradient of step 1 and hides most of its gap (vote D4) |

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
padding: 5 slots in `icon_default`, 4 in `thresholds`, 8 in `free_random`, 15 in `nan_probe`, 11 in `smooth_bands`, none in
`icon_alt` (two full blocks). The `zextrap` padding is never set by ICON and is neither checked nor
banked (vote Q26). No fixture file is written unless every case passed all of this.

Banked size: 226,059 bytes for the six `.npz` files, 240,184 bytes with the text records.

Level cases (vote L6), heights only, in `banked/levels/` (28,258 bytes for the three `.npz` files). Inputs `in_z_mc`,
`in_z_ifc` (NaN except the surface height, the only entry ICON reads), `set_zpbl1`, `set_zpbl2`; outputs as in the
`icon_*` cases. `scan_start` holds one direct call per row: `in_z` (4 slots x 6 levels), `in_z_reference`,
`in_threshold`, `in_nlen` (the first `nlen` slots are columns), `out_start` (ICON's 1-based value).

| case | size | purpose |
|---|---|---|
| `levels_columns` | 122 columns x 8 levels, zpbl 500 / 1000 | 33 columns with a level exactly on the four target heights and one ulp to either side, terrain -420, 0, 1500 and 2000 m with one-ulp neighbours, 1600, 1750, 1999 m (at 1999 and one ulp below 2000 m method 5 has no level of its own on the target; its height is within 0.3 m of the 150 m one); 14 with the level pair 1..7 as the bracket of all targets; 8 with the lowest level at 10 and 150 m above ground exactly, one ulp beside, and at 40 and 190 m; 4 whose heights are not monotone (four brackets; a bracket above and none below; a level on the target with the next one above it; upside down); 3 with a NaN (surface height; level 5; level 1); 60 random, a third of them over 1500-2000 m |
| `levels_two` | 20 columns x 2 levels, zpbl 37.5 / 4200 | the shortest column the loops allow; heights other than ICON's defaults |
| `scan_start` | 64 calls | threshold reached at the top level (result 0), at a middle level exactly and one ulp beside, only at the lowest level, never; by each of the four columns; only by a slot beyond `nlen`; NaN before, beside, after and below the deciding entry, a level of NaN only, NaN references; 40 random calls. Every result 0..5 occurs at least 6 times |

What ICON returned (banked arrays): weight exactly 1 in 11 (IFS), 10 (DWD), 14 (`zpbl1`) and 12 (`zpbl2`) columns, weight
0 in one each (IFS, DWD), negative in 7 and 24, above 1 in one (NaN at level 5: the search finds no pair and
extrapolates from the lowest one); all level indices 1..7 for each of the four searches.

## Translation rules

Each rule was found in stage A from the Fortran and confirmed in stage B (P13-P18: both in stage B): the port built on them is bitwise
equal to the compiled ICON on all six cases (613 columns, five pressures, eager and jit, with glibc's `exp` and `log` and the strict XLA
flags named under "Evidence"; as shipped, with XLA's own functions and default flags, within 7.9e-10 Pa, job 11937143; job 11932341,
`RESULT port-vs-oracle (hard, libm=True, mutant=None): 6 cases, 60 arrays, 60 BITWISE, 0 differ`). Source lines
are of `mo_nh_diagnose_pmsl.f90`, in P13-P18 of `mo_nh_vert_interp.f90`, unless a file is named.

| id | Fortran pattern | guard (where the rule is claimed) | JAX emission | evidence beyond the comparison; known failure conditions |
|---|---|---|---|---|
| P1 | `DO jb / DO jc = 1, nlen` over blocks; `pres_out(:,nblks) = 0`, `pmsl_out(nlen+1:nproma,jb) = 0` | blocks are storage only | one vectorised column kernel; no blocks, no padding | three block layouts bitwise equal in the oracle (job log, `== 1 block of N == N blocks of 1: BITWISE`). The zeros ICON writes to padding slots are not reproduced |
| P2 | `x(jc,nlev,jb)`, `z3d_in(jc,nlevp1,jb)`; level 1 = top | 1-based; `nlev` = lowest full level, `nlevp1` = surface half level | the caller passes the lowest full level and the surface height (vote B2); SAI reads `tempv[..., -1]` | a caller that passes a surface-first column gets a wrong answer without an error |
| P3 | `w*T(jc,k) + (1-w)*T(jc,k+1)` with an integer `k` per column | `k` 1-based in `1..nlev-1`; `w` may be 0, 1 or negative | `_interpolate`: 0-based `k` (vote B3), gather `k` and `k+1`, two products, one sum | an index past the last level gives NaN (`take_along_axis` fills); a negative one counts from the bottom, as in numpy |
| P4 | `EXP`, `LOG` | real(8), `-O0`: calls of glibc `exp`, `log` | module hooks `_exp`, `_log`; the comparison swaps in glibc | with XLA's own `exp` and `log` 40 of 50 arrays differ, by at most 5.8e-11 Pa (job 11932056) |
| P5 | `MAX`/`MIN`, five sites | gfortran 10.2 `-O0`: one `maxsd`/`minsd` per site, operand order chosen by the compiler (`banked/minmax_sites.txt`): `:300 MAX(1e-4, ABS(z))` = `(ABS(z) > 1e-4) ? ABS(z) : 1e-4`; `:410 MAX(v, -8e-3)` = `(-8e-3 > v) ? -8e-3 : v`; `:411 MIN(v, -5e-3)` = `(-5e-3 < v) ? -5e-3 : v`; `:446 MIN(298.15, x)` = `(298.15 < x) ? 298.15 : x`; `:447 MAX(248.15, x)` = `(248.15 > x) ? 248.15 : x` | `icon_switches.fmax_gf10(p, q)` / `fmin_gf10(p, q)` with `p` = the operand before `?` | control `sai_clamp_operands` (`:410` swapped) breaks only `nan_probe/pmsl_sai`. The order of the other four sites is copied from the listing; no fixture column tells it apart |
| P6 | `SIGN(MAX(1e-4, ABS(z)), z)` | `z = -0.0` gives the negative sign: method 3 at 240 K gives -1.33e-3 Pa at terrain -0.0 and +1.33e-3 Pa at +0.0 in the compiled ICON (job 11937525) | `jnp.copysign` | control `ifs_sign` (`z < 0` instead of the sign bit) breaks two banked columns, both with terrain -0.0 |
| P7 | `IF / ELSE IF / ELSE` on real comparisons | operators as written: strict, except `tsfc_mod >= t_high` (:291); with NaN every comparison is false and the last ELSE runs | nested selections in ICON's order. The three-way cap :289-297 is written as `warm ? (t_msl > t_sfc ? t_sfc : u) : (t_msl > t_high ? t_high : u)`: its first two conditions exclude each other through `tsfc_mod < t_high` / `>= t_high` | controls `gradient_tie` (`>` to `>=` in `ABS(vtgrad) > 1e-4`) and `sai_reach_tie` (`zdiff > extrapol_dist`) break the comparison. In the nested form `>=` against `>` at :291 gives the same value on either side (surface exactly 290.5 K), so no test can tell them apart; stage A expected otherwise |
| P8 | `zrg = 1/grav`, `zthird = 1/3`, `zlapse*rd*zrg*(...)`, `zlapse*zrg*geop_sfc`, `-grav/(rd*vtgrad)*LOG(...)` | evaluated left to right as written; `zrg` is a run-time division | same association order; the four `EXP(-grav/(rd*g)*LOG(t2/t1))` / mean-temperature pairs share `_integrate(p, t_from, t_to, gradient, dz)`, where `dz` = `-z` (IFS), `zpbl1`, `zdiff`, `-zpbl1` (SAI steps 1-3) | controls `gme_order`, `ifs_order` (another evaluation order of one expression) break the comparison. Negating numerator or result does not change a bit |
| P9 | `IF (method < 3) CALL finish(...)` | static integer | `ValueError` unless the method is 3, 4 or 5 (vote B4) | ICON treats a method above 5 as 4; its caller never passes one. The port refuses it |
| P10 | module variables `zpbl1`, `zpbl2`; arguments `z_target`, `extrapol_dist`; literals | namelist defaults 500, 1000 (`mo_initicon_nml.f90:276-277`); caller constants 0, -500 (`mo_pp_tasks.f90:1088-1089`) | fields of `IconPmslConfig` (vote B5); literals are module-level constants | `zpbl1 <= 0`, `zpbl2 <= zpbl1`, `extrapol_dist >= 0` raise (vote B7); ICON has no check |
| P11 | `rd`, `grav`, `dtdz_standardatm` | `mo_granules_phys.f90:15-16`, `mo_physical_constants.f90:163`; the oracle prints `grav=9.80665 rd=287.04 dtdz_standardatm=-0.0065` | `constants.g_icon`, `constants.R_d_icon`, new `constants.dtdz_standardatm_icon` | - |
| P12 | a quotient in the arm that is not taken (`rd*dt/geop_sfc`, `grav/(rd*vtgrad)`, `(t - tempv1)/zdiff`) | the divisor is 0 only where the arm is not taken | the divisor is replaced by 1 there, also in the hard form (vote B9) | the selected value is unchanged (bitwise comparison); derivatives stay finite in every banked column |
| P13 | `DO jk; IF (z(jk) >= t .AND. z(jk+1) < t) k = jk; w = (t - z(jk+1)) / (z(jk) - z(jk+1))` in an ascending loop without EXIT (mo_nh_vert_interp.f90:1102-1120, :1231-1245), `t = z_ref + h` | any heights; `t` is formed first, `>=` above and `<` below, the last match wins | `_bracket`: both comparisons on all pairs, `argmax` from the bottom, one weight for the pair found | controls `bracket_upper_tie`, `bracket_lower_tie`, `bracket_first`. The lower comparison with `<=` instead of `<` gives another result only where the next level lies above the target again (one banked column) |
| P14 | `jk_start = start_idx_diff_threshold(H, z, z_ref, nlen, n)`: the loops start at the level above the first one where any column of the BLOCK is at most `H` above its reference | `h <= H` (`zpbl1 < zpbl2`; the start height is at most 150 m), heights finite or NaN, not monotone allowed | the search runs over all pairs; the scan start is a function of its own, `icon_pmsl_scan_start` (vote L3) | it can never cut off a bracket: a pair that brackets `fl(z_ref+h)` has `z(jk+1) < fl(z_ref+h) <= fl(z_ref+H)`; if `fl(z(jk+1) - z_ref) > H` held, then `z(jk+1) > z_ref+H` exactly and so `z(jk+1) >= fl(z_ref+H)`, a contradiction. The loop therefore starts at that pair or above it. Checked: three block layouts give the same indices bitwise. Fails if `zpbl1 > zpbl2` (the port refuses it, P10) |
| P15 | `MINVAL(a(1:nlen)) <= H` (:105) | gfortran's `MINVAL` skips NaN and gives NaN if every element is NaN; the comparison is then false | `any(a <= H)` over the columns | `scan_start` rows with NaN; the test program of job 11935130 (a section of NaN only gives NaN); controls `scan_tie`, `scan_never` |
| P16 | `.OR. kextrap == -1 .AND. jk == n-1` (:1237): without a bracket the lowest pair is taken and the weight extrapolates | also with NaN heights | `argmax` of an all-false mask from the bottom is the lowest pair | control `bracket_fallback` |
| P17 | `zagl + (150 - zagl)*(z - 1500)/500` between the terrain limits (:1216-1223) | left to right: product, then quotient, then sum | same order, `where` on the two limits; methods 3 and 4 have `zagl = 150`, method 5 `zagl = 10` | control `ramp_order`. At exactly 1500 and 2000 m the ramp gives 10 and 150 m bit for bit, so `<=` against `<` cannot be told apart there |
| P18 | `IF (kpbl1_min < 0 .OR. kpbl2_min < 0) CALL finish(...)` (:1127-1136): the run stops | a column that does not reach a target, or a NaN height | the weight of the height that is missing is NaN, so the pressure is NaN; the index stays valid (vote L2) | `test_column_without_a_level_pair_is_nan` |
| O1 | routines of a module that cannot be compiled alone | verbatim span, sha256 checked | `extract.py` | - |
| O2 | configuration modules | variables only, no arithmetic | `stubs.f90` | - |

One-operation controls (`compare_port.py --mutant`, run by `test_icon_pmsl_one_site_mutant_fails`), each with
exactly the pressures that stop being bitwise: `gme_order` {gme}; `ifs_order` {ifs}; `ifs_sign` {ifs}; `sai_reach_tie` {sai};
`gradient_tie` {ifs, ifs_corr, dwd, sai}; `sai_clamp_operands` {sai}. A first control for SAI
(`tempv1-vtgrad_up*zpbl1 - tempv` in another order) changed no pressure at all: 1e-14 K is far below the
round-off of the exponent. It was replaced by `sai_reach_tie` (job 11932057 shows the failure).

Level controls (`compare_port.py --levels --mutant`, `test_icon_pmsl_levels_one_site_mutant_fails`) with the arrays that
move: `bracket_upper_tie` {all indices and weights}; `bracket_lower_tie` {`kextrap_ifs`, `wfac_extrap_ifs`};
`bracket_first` {`kextrap_ifs`, `wfac_extrap_ifs`, `kpbl1`, `wfacpbl1`, `kpbl2`, `wfacpbl2`}; `bracket_fallback` {index and
weight of IFS and DWD}; `ramp_order` {`zextrap_dwd`; the author had expected the index and weight to move too, but the last
bit of a height of at most 150 m is lost in the sum with a surface height above 1500 m}; `scan_tie`, `scan_never` {`start`}.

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

## Smooth default (RULE 5, votes C1-C8; level functions: votes H1-H10)

Three width fields of `IconPmslConfig`; 0 is ICON's hard switch, `ICON_PMSL_HARD_LIMIT` sets all three to 0.
All bands lie on one side of ICON's threshold except the two clamps (both sides), and outside its band every
switch is ICON exactly, but for the last row of the table and the dropped GME test (fourth row; it also acts where the terrain is within
1.54e-4 m of sea level, by round-off: 1.5e-11 Pa in the banked columns, at most two units in the last place of the pressure, 2.9e-11 Pa, in 1e7 random
ones). Checked with random columns outside the bands: no difference in 4e5 columns each of GME and methods 3, 4 and 5 (job 11938328) and in 1.9e6 of SAI
(job 11939025). Gap = |smooth - hard port| in Pa with only that width at its default; "band columns" =
case `smooth_bands` (surface or lowest-level pressure 950 hPa), 0.3 / 0.7 of the way into the band
(job 11932341).

| switch (ICON line) | ICON form | smooth form | width field | gap in the band columns at 0.3 / 0.7 | invariant lost |
|---|---|---|---|---|---|
| GME surface colder than 255 K (:142) | `IF (T < t_low) T = 0.5*(t_low+T)` | blend with a C1 step in `t_low - T` | `temperature_width_K` = 0.1 K | 0.51 / 0.33 (800 m), 0.17 / 0.11 (-300 m) | none found |
| GME sea level warmer than 290.5 K (:148, :152) | `T_msl = t_high` | same | same | 0.40 / 0.26 (800 m), 0.12 / 0.08 (-300 m, where both temperatures jump by 0.98 K and their mean does not) | `T_msl <= t_high`: exceeded by up to 0.026 K |
| GME surface warmer than 290.5 K (:149-151) | both temperatures become `0.5*(t_high+T)` | same | same | 5.4e-6 / 2.2e-6 (the blend keeps the mean of the two temperatures) | none found |
| GME `ABS(ztmsl-ztstar) < 1e-6` (:157) | `zalph = 0` | the test is dropped if the width is not 0: `rd*(T_msl-T_sfc)/geop_sfc` is smooth, its divisor is static (vote C3) | same | no band: 8.5e-6 in the banked column (surface 5e-7 K below 290.5 K, sea level capped, 800 m). It is largest 1e-6 K below the limit and grows with the terrain: 1.7e-5 at 800 m, 4.4e-4 at 8500 m, both at 950 hPa (job 11938328, vote R1) | none |
| IFS surface colder than 255 K, warmer than 290.5 K (:279-285) | average with the limit | blend | same | methods 4, 5: 0.51 / 0.33 and 0.025 / 0.18 (800 m); method 3: 0.26 / 0.17 and 0.025 / 0.18 | none found |
| IFS cap of the sea-level temperature (:289-297) | three-way IF | nested blend: `warm` weight on `T_sfc - t_high`, `over` weight on `T_msl - t_high` | same | 0.40 / 0.26 (800 m); 7.4 / 4.8 (methods 4, 5 at 6500 m) | `T_msl <= t_high`: up to 0.026 K |
| the same line, method 3 with a surface below 255 K and terrain above 5462 m | `T_msl` jumps from the unlimited temperature to `t_high` | the ramp replaces the jump | same | 1688 / 454 at 6500 m; ICON's own jump there is 2182 Pa. Both grow with the terrain: 8609 Pa of jump at 8000 m, 950 hPa (job 11938087) | none |
| SAI 255.65 and 290.65 K (:442-445) | average with the limit | blend | same | 1.2 / 0.78 and 0.91 / 0.58 (2000 m) | none found |
| SAI `MIN(298.15, T)` (:446) | `MIN` | `T` minus a C1 positive part of `T - 298.15` (vote C4) | same | 1.1 / 0.45 (2000 m) | `T <= 298.15`: exceeded by up to 0.0148 K (4/27 of the width) |
| SAI lapse-rate clamps (:410-411) | `MAX`, `MIN` | `max_rel`, `min_rel`, exact outside about +-1 % of each limit | `limiter_rel_width` = 0.01 | 0.12 / 0.02 (-8 K/km), 0.07 / 0.014 (-5 K/km) | the gradient stays above -8 and below -5 K/km (`max_rel` >= MAX, `min_rel` <= MIN), but reaches the limits only outside the band |
| formula choice `ABS(gradient) > 1e-4` (:302, :464, :473, :483) | IF / ELSE | blend of the two exponents over `|gradient|` = 1e-4 .. 1.02e-4 K/m (vote C6) | `comparison_rel_width` = 0.01 | IFS 8.7e-4 / 2.4e-4; SAI step 1 1.5e-5 / 4.3e-6, step 2 8.3e-4 / 2.4e-4, step 3 1.3e-5 / 3.7e-6 | none |
| the same choice, methods 3, 4, 5 with terrain within 1e-4 m of sea level (:300-308) | the first formula integrates over `MAX(1e-4,abs(z))`, the second over `z`; a temperature difference of 1e-8 K selects | always the second formula: `where(abs(z) < 1e-4, 0, gradient)` in front of the test, a selection on the height only (vote D1) | same (not 0) | no band, every such column in which ICON takes the first formula: 1.33e-3 Pa at most in the banked columns (`thresholds`, 240 K at terrain 0, method 3); it grows with pressure and in colder columns, 1.9e-3 Pa at 180 K and 1080 hPa (job 11938087) | none; the default returns the surface pressure at terrain 0 exactly, ICON's method 3 does not |

Largest gaps outside that case, all widths at default: GME 4.3 Pa (`free_random` 078: terrain 4627 m,
sea level 0.05 K above 290.5 K), DWD 0.12 Pa and SAI 1.8e-3 Pa (`icon_alt`), SAI 4.6e-2 Pa (`thresholds`), and 1.2e-3 Pa in `icon_default` (terrain 1e-5 m).

Why the last row. Blended like the other choices, the two formulas gave the default a slope of up to 703 Pa/K (method 3,
terrain 0), 3.3e3 Pa/K (methods 4, 5, terrain 0) and 3.5e5 Pa/K (terrain 5e-5 m) in windows of 2e-6 K and less, where the
slope is otherwise below 1e-5 Pa/K, and methods 4 and 5 were up to 1.1e-3 Pa off the surface pressure at terrain 0, where
ICON returns it exactly (job 11935820). Every sea column has terrain 0. With the row in place the slope at terrain 0 is
exactly 0 and at 5e-5 m at most 2.5e-6 Pa/K (job 11936008). From 1e-4 m of terrain on the two formulas agree; what is left
there is round-off in a window as narrow (at most 0.2 Pa/K at 1e-3 m, 0.05 Pa/K, the ordinary slope, at 1 m).

State-independent, ported exactly (vote C5): GME `ABS(zrg*geop_sfc) > 1e-4`; IFS `SIGN(MAX(1e-4,|z|), z)` and
`tmsl_mod > tsfc_mod`, which is "terrain above sea level" because `tmsl_mod = tsfc_mod + 6.5e-3 z` (the literal
comparison is kept at the hard limit: for |z| below about 4e-12 m rounding makes the two equal, and there the choice changes
method 3 by 1.2e-8 of the pressure at most; the default asks for `z > 0` itself, vote D6); SAI `|zdiff|` against `zpbl1` and `3 zpbl1`, `zdiff > extrapol_dist`; the method
number. SAI `MAX(248.15, T)` (:447) stays a hard MAX: it stands inside the arm `T > 290.65`, where its operand is
above 290.65 K, so it cannot act where its arm has any weight.

**The level functions** (`icon_pmsl_ifs_levels`, `icon_pmsl_sai_levels`, `icon_pmsl_scan_start`) have no width and no
gap: index, weight, start height and scan start read heights only, and heights are fixed fields in ICON, so RULE 5 leaves
them exact (vote H1, 3 of 3). They are ICON bit for bit (strict XLA flags) at the default widths too (`port/compare_port.py --levels` runs them
with the default configuration), and the gap table did not change. What that means for a derivative with respect to heights:

| where | what happens | measured (job 11934398, commit fcd3edd6c4, before the tests were written) |
|---|---|---|
| between kinks | the weight carries the derivative; the levels above the lowest one act through it alone | automatic derivative of the four pressures against central differences (step 1e-4 m, one random direction): within 6.2e-6 relative in every column of `icon_default` and `icon_alt` left after the next rows |
| a level passes the height searched for | the index moves by one, the weight jumps between 0 and 1, the interpolated value does not jump but has a kink | value with the level one ulp below / on / one ulp above: equal to 2.2e-16 relative; slopes on the two sides differ by 8 % or more for a wiggly test profile; the automatic derivative is the one for the level moving up (2.0e-5 relative) |
| terrain exactly 1500 or 2000 m, method 5 | kink of the start height above ground: slope 0 outside the ramp, 0.28 inside | the automatic derivative is the one of the flat side |
| terrain within 1e-4 m of sea level, methods 3, 4, 5, hard limit only | ICON's `SIGN(MAX(1e-4,abs(z)), z)`: the pressure hardly depends on the surface height there and steps at 0 | at the default widths the derivative is the hydrostatic one, `p*grav/(rd*T)`, within 1e-6 relative at 270 K (vote D1, `test_sea_level_terrain_has_no_spike`) |

If a caller's heights are state (a pressure coordinate), the statement on the second row holds as long as heights decrease
downward; for other heights the last match can move to another pair and the value can jump. Then vote H1 has to be taken again.

Tests (`tests/atmosphere/test_icon_pmsl_smooth.py`): the gap table per column, per width and all together
(`icon_gaps`, 1e-6 relative, 1e-12 Pa absolute, same non-zero columns); every band column has a non-zero gap under
its own width field, except the two GME columns with a warm surface below sea level, where ICON does not enter the
outer IF and the gap must be exactly 0; `check_grads` (forward and reverse) on all band columns, a finite VJP, and a
derivative that differs from the one with that switch hard in every band column; finite VJP and jit equal to eager
(1e-12, vote C10) on every banked column; the two overshoots. For the heights: `check_grads` (forward and reverse, step
1e-4 m) of the four pressures through the level functions on all `icon_*` columns but the named ones on a kink; a non-zero
derivative through the weight in each of them (exactly 0 with the weight frozen) but those named in the test for methods 3, 4 and 5:
terrain 0 and 1e-5 m, where that derivative is below 1e-6 Pa/m, and `special_05` of `icon_default`, which has the same temperature at both
levels of the pair; finite derivatives and jit equal to eager on
all of them; the kink on the columns `ties below / tie / above` of `levels_columns` for each of the five searches; the slope
of the start height. For the last row of the table, at terrain 0 and +-5e-5 m and 60,007 temperatures up to 0.3 K beyond 255 and
290.5 K: the pressure is the one of the mean-temperature formula (1e-11 relative; ICON's first formula is 5.9e-9 to 6.7e-9 away at 5e-5 m), its slope in
temperature is below 1e-4 Pa/K, its slope in the terrain height is hydrostatic. A window can fall between two temperatures, a change of
formula cannot (vote D5).

## Evidence

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_pmsl/oracle_<job>.log`; build
output: `/burg-archive/glab/users/pg2328/_icon2_build/nwp_pmsl/out/pmsl_<job>/`. All jobs ran on Intel Xeon
Gold 6226R nodes, glibc 2.28, python 3.11.15, numpy 2.4.3 (the `cpu`, `glibc` and `python` lines of each log;
`banked/manifest.txt` is the record of job 11936237, which wrote all nine banked files).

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
  (`thresholds.npz` is the file of job 11922742; the other four have the same sha256 in jobs 11922657, 11922687, 11922708 and
  11922742). `smooth_bands.npz` is the file of job 11936237, which wrote the other eight again with the same sha256.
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

Stages B and C (`compareB_`, `compareC_`, `testB_`, `testC_`, `rulesB_`, `rulesC_`, `base_<job>.log` in the same log
directory; jax 0.9.1; "strict flags" = `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`):

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11932056 | 2000121ec1 | first run of the hard port on the five stage-A cases, strict flags | `RESULT port-vs-oracle (hard, libm=True, mutant=None): 5 cases, 50 arrays, 50 BITWISE, 0 differ`; with XLA's own exp and log `50 arrays, 10 BITWISE, 40 differ`, at most 5.8e-11 Pa |
| 11932057 | 2000121ec1 | tests | `1 failed, 5 passed` (stopped at the first failure): control `sai_order` changed nothing, replaced |
| 11932058 | 2000121ec1 | the rule checks of the brief, section 4 | `1 failed, 15524 passed, 4 skipped`; the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]` |
| 11932219 | c7daf298f7 | oracle with the new case `smooth_bands` | `case smooth_bands: 53 columns x 6 levels, 4 blocks of 16 (last 5) == 1 block of 53 == 53 blocks of 1: BITWISE; 5 outputs, non-finite: []`; the three control compares `BITWISE`; `GATE FAILED: expected 6 banked fixtures ..., found 5` and `ORACLE_JOB_FAILED`, as intended for the job that writes a new case; the other five files have the banked bytes |
| 11932220 | c7daf298f7 | hard port and tests | `50 arrays, 50 BITWISE, 0 differ`; `9 passed` |
| 11932340 | c722582f48 | oracle with the six cases banked | `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE`; `INFO regenerated fixtures equal the banked ones: BITWISE`; `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11932341 | c722582f48 | hard limit of the smooth port, then the gap table | `RESULT port-vs-oracle (hard, libm=True, mutant=None): 6 cases, 60 arrays, 60 BITWISE, 0 differ`; the `BAND` lines are the switch table above |
| 11932419 | 5aee8e3658 (branch point on main) | the four checks that are red on this branch | `4 failed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]` and, in `tests/unit/test_param_collector.py`, `test_spec_modules_matches_gate_annotated_set`, `test_seeded_values_recover_defaults`, `test_as_dict_respects_declared_finite_bounds`. They fail without this branch |
| 11932423 | cd85a5377f | first run of the smooth tests | `3 failed, 49 passed`: two limits the author had written before measuring (votes C9, C10) |
| 11932424 | cd85a5377f | rule checks | `1 failed, 15526 passed, 4 skipped`; the same failure as in job 11932058 |
| 11932841 | 610a8b51f7 | both test files | `52 passed` |
| 11932842 | 610a8b51f7 | hard limit; gap table written again | `6 cases, 60 arrays, 60 BITWISE, 0 differ`; `GAPS_SAME_BYTES` (equal to the stored `icon_pmsl_smooth_gaps.json`) |
| 11932843 | 610a8b51f7 | rule checks | `1 failed, 15526 passed, 4 skipped`; the same failure as in job 11932058 |
| 11932932 | 98406f7661 | both test files after the last test change (vote C13); the commits after it change this file only | `52 passed` |

Level routines, stage B (`oracle_`, `compareL_`, `testL_`, `testS_`, `rulesL_<job>.log`):

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11933101 | 7a4c00c931 | oracle with the three level cases, first run (node g064); wrote `banked/levels/` | `case levels_columns: 122 columns x 8 levels, 8 blocks of 16 (last 10) == 1 block of 122 == 122 blocks of 1: BITWISE; 10 outputs, non-finite: []` (outside the three columns with a NaN height), the same for `levels_two`; `case scan_start: 64 calls, results [0, 1, 2, 3, 4, 5]`; `RESULT compare .../lev_oracle vs .../lev_r8: BITWISE`, likewise `lev_cov`, `lev_chk`; `INFO regenerated fixtures equal the banked ones: BITWISE` for the six older cases, whose sha256 are those of `banked/manifest.txt`; one gate failed as intended for the job that writes new files: `expected 3 banked level fixtures ..., found 0`, `ORACLE_JOB_FAILED` |
| 11933150 | 997320333a | oracle with all nine cases banked | both banked compares `BITWISE`; `RESULT uncovered: 36 entries in 6 routines` before and after the level cases; `ORACLE_JOB_DONE` |
| 11933151 | 997320333a | first run of the port of the level routines, strict flags | `RESULT levels port-vs-oracle (hard, mutant=None): 5 cases, 122 arrays, 122 BITWISE, 0 differ`; `RESULT port-vs-oracle (hard, libm=True, mutant=None): 6 cases, 60 arrays, 60 BITWISE, 0 differ`; `GAPS_SAME_BYTES` |
| 11933152, 11933153 | 997320333a | tests | hard form `1 failed, 20 passed` (the expected set of control `ramp_order`, see the review record); smooth form `41 passed` |
| 11933154 | 997320333a | rule checks of the brief | `1 failed, 15526 passed, 4 skipped`; the same failure as in job 11932058 |
| 11933277 | b76f0176dd | port after the review fixes, strict flags | `5 cases, 122 arrays, 122 BITWISE, 0 differ`; `6 cases, 60 arrays, 60 BITWISE, 0 differ`; `GAPS_SAME_BYTES` |
| 11933278 | b76f0176dd | both test files | `62 passed` |
| 11933396, 11933397, 11933398 | 6f9ba04659 | comparison, both test files, rule checks after the text fixes; the commits after it change docstrings and this file only (checked again on 987dc917aa: jobs 11933502 with the same two lines, 11933503 `357 passed`, both test files plus the contract and parameter checks) | `122 arrays, 122 BITWISE, 0 differ` and `60 arrays, 60 BITWISE, 0 differ`; `62 passed`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058 |

Level routines, stage C (`probeCL_`, `testCL_`, `testCLo_`, `compareCL_`, `rulesCL_`, `mutantsCL_<job>.log`):

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11934398 | fcd3edd6c4 | measurements before the vote (`probeCL_measure.py` in the log directory) | the table on the level functions under "Smooth default"; `PROBE_DONE` |
| 11934711 | d5e66355eb | first run of the new tests | `3 failed, 52 passed`: the isothermal column (vote H4) |
| 11934712, 11934713, 11934714 | d5e66355eb | hard-form tests; comparison and gap table; rule checks | `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058 |
| 11934879, 11934880, 11934881, 11934882 | 908ecbd557 | the same four after the change of vote H4 | `55 passed`; `21 passed`; the same three lines; `1 failed, 15526 passed, 4 skipped`, the same failure |
| 11934883 | 908ecbd557 (mutant tree) | the 14 new tests with one planted change at a time | no change `14 passed`; weight frozen `13 failed, 1 passed`; `>=` to `>` in the level search `6 failed`; the weight of the other level `5 failed`; `<=` to `<` at 1500 m of terrain, which changes no value, `1 failed` (the slope test); kink columns left in the gradient test `7 failed`; `MUTANTS_DONE` |
| 11935128, 11935129, 11935130, 11935131 | 9c9d57e463 | the same four after a docstring change from GLM's review | `55 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure |

"BITWISE" for a real array means equal bits (NaN by position, vote B8); level indices are equal as integers after the
shift from ICON's 1-based to the port's 0-based numbers.
122 arrays: 13 arrays of indices, weights and start heights (methods 3, 4, 5 and SAI) in `icon_default`, `icon_alt`, `levels_columns` and
`levels_two`, the scan start, and the pressures of methods 3, 4, 5 and SAI in the two `icon_*` cases computed from the
port's own levels; each eager and under jit.

Stage D (`testD_`, `testDo_`, `compareD_`, `rulesD_`, `oracleD_`, `extraD_`, `probeD*_<job>.log`):

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11935556, 11935557, 11935558, 11935559, 11935560 | 7ee4042248 (head of stage C) | smooth tests; hard-form tests; comparison and gap table; rule checks; oracle rebuilt | `55 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; both banked compares `BITWISE`, `ORACLE_JOB_DONE` |
| 11935657 | 7ee4042248 | other repository checks (public surface, script layout, undefined names, import boundaries, latent heat, sigma pressure, federation plan, `test_param_collector.py`) | `3 failed, 3717 passed, 3207 skipped`: the three failures of `test_param_collector.py` that job 11932419 has on the branch point |
| 11935746, 11935820 | 7ee4042248 | the two scans of the default (review record of stage D) | the numbers under "Why the last row" |
| 11936007, 11936008 | d0f21a70ae | after the change of vote D1: comparison and new gap table; second scan again | `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`; `z=0.0 m=3 default limit 255.0: max|p-p_sfc|=0.000e+00 Pa, max|dp/dT|=0.000e+00 Pa/K` |
| 11936178, 11936179, 11936180 | 15b6178754 | both test files; comparison and gap table | `58 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES` |
| 11936123 | 15b6178754 (mutant tree) | 24 of the tests with one planted change at a time (`mutantsD.sh`) | no change `24 passed`; without the lines of vote D1 `10 failed`; temperature of the IFS family frozen `9 failed`; sign of the mean-temperature exponent `5 failed`; hard 298.15 K cap at the default `1 failed`; `MUTANTS_DONE` |
| 11936201 | 15b6178754 | size of the SAI jump at 500 m (`probeD_sai500.py`) | `largest step (-1354.7...` at 215 K; `codex example 300/297/303: 100481.8... 100717.8...` |
| 11936237 | 35c34fed27 (mutant tree, no change planted) | oracle with the four `smooth_bands` columns of vote D4 | all control and replay compares `BITWISE`; `regenerated fixtures differ from the banked ones (not a gate): 7 arrays, smooth_bands` (heights and five pressures); `RESULT uncovered: 36 entries in 6 routines`; `ORACLE_JOB_DONE` |
| 11936261 | the same with that file banked | comparison and gap table | `60 arrays, 60 BITWISE, 0 differ`; of 181 gaps (all widths) the four of these columns changed |
| 11937091, 11937092, 11937093, 11937094, 11937095, 11937096 | fb75f290a1 | both test files; comparison and gap table; rule checks; oracle with the new file banked; other repository checks | `58 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; `regenerated fixtures equal the banked ones: BITWISE`, `ORACLE_JOB_DONE`; `3 failed, 3714 passed, 3207 skipped`, the three of job 11932419 |
| 11937143 | fb75f290a1 | the comparison with XLA's own `exp` and `log`, once with XLA's default flags and once with the strict ones | `6 cases, 60 arrays, 12 BITWISE, 48 differ` both times; at most 7.9e-10 Pa with the default flags (`free_random/pmsl_sai jit`), 5.821e-11 Pa with the strict ones |
| 11937177, 11937178, 11937179, 11937180, 11937181 | 0fbdb485ce | both test files; comparison and gap table; rule checks; other repository checks, after the change of vote D6 | `58 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; `3 failed, 3714 passed, 3207 skipped`, the three of job 11932419 |
| 11937182 | 0fbdb485ce (mutant tree) | two planted changes (`mutantsD2.sh`) | no change `17 passed`; ICON's comparison of the two temperatures at the default `1 failed`; step 1 of SAI alone hard `3 failed` (gap table twice, gradient test); `MUTANTS_DONE` |
| 11937362, 11937363, 11937364, 11937365, 11937366, 11937367 | d44548b603 | both test files; comparison and gap table; rule checks; oracle; other repository checks | `58 passed`; `21 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; `ORACLE_JOB_DONE`; `3 failed, 3714 passed, 3207 skipped`, the three of job 11932419 |
| 11937525 | d44548b603 | sign of ICON's `SIGN` at terrain -0.0 (`probeD_sign.py`) | `RESULT copysign: 0 columns differ`; `RESULT where(z<0): 2 columns differ` |
| 11937604, 11937605, 11937606, 11937607, 11937608, 11937609 | 272232dc7b | both test files (the second with control `ifs_sign`); comparison and gap table; rule checks; other repository checks; oracle | `58 passed`; `22 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; `3 failed, 3714 passed, 3207 skipped`, the three of job 11932419; `ORACLE_JOB_DONE` |
| 11937770, 11937771, 11937772, 11937773, 11937774 | 4217e4c1f0 | both test files; comparison and gap table; rule checks; other repository checks | `58 passed`; `22 passed`; `122 arrays, 122 BITWISE, 0 differ`, `60 arrays, 60 BITWISE, 0 differ`, `GAPS_SAME_BYTES`; `1 failed, 15526 passed, 4 skipped`, the same failure as in job 11932058; `3 failed, 3714 passed, 3207 skipped`, the three of job 11932419 |

Stage E, the independent audit, and the repair after it (`auditE_*`, `probeR_<job>.log`):

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11938053, 11938054, 11938055, 11938056, 11938057, 11938058 | 4217e4c1f0 | the audit's own run of the tests, the comparison, the rule checks, the other checks and the oracle | the same lines as above; `ORACLE_JOB_DONE` |
| 11938086 | 4217e4c1f0 (mutant tree) | five planted changes chosen by the audit (`auditE_mutants.sh`) | no change `17 passed`; the changes fail 3, 3, 3, 4 and 2 tests; `MUTANTS_DONE` |
| 11938087 | 4217e4c1f0 | size of the sea-level gap and of the jump of method 3 outside the banked columns (`auditE_probe.py`) | `D1GAP p=108000.0 m=3: max 1.8620e-03 Pa at z=0.0 T=180.0`; `JUMP p=95000.0 z=8000.0 T=222.00: hard -8609.1 Pa` |
| 11938123 | 4217e4c1f0 | the comparison with XLA's own `exp` and `log` | `60 arrays, 12 BITWISE, 48 differ`, at most 7.858e-10 Pa |
| 11938197 | 4217e4c1f0 | both test files with numpy's AVX-512 loops off, as on GitHub's machines | `INDICATOR np.log10(float32 2.24) = 0.350248`; `80 passed` |
| 11938328 | 4217e4c1f0 | size of the dropped GME test, and random columns outside every band (`probeR_bounds.py`) | `GME below 290.5 K, z=8500.0: n=400 max 4.4372e-04 Pa`; `GME terrain 1e-4..1.6e-4 m: n=399449 max 2.9104e-11 Pa`; `GME outside the bands: n=399131 max 0.0000e+00 Pa`, the same for methods 3, 4 and 5. A first run, job 11938311, took the band of method 3, 4, 5 above 290.5 K half as wide as it is in the input temperature and reported 9.1 Pa from inside it |
| 11939001, 11939025 | 05185b8a90 | the dropped GME test at terrain below 1e-4 m, and random columns of SAI outside every band (`probeR2_tiny.py`; the first job had GME only) | `TINY |z| 5.0e-05..1.0e-04 m: n=1997089, 106333 differ, max 2.9104e-11 Pa`; `TINY |z| 1.6e-04..3.0e-04 m: n=1997050, 0 differ`; `SAI outside the bands: n=1913069 of 2000000, finite True, 0 differ`; `SAI control, columns inside a band: 30586 of 86931 differ` |
| 11938937, 11938938, 11938939, 11938940, 11938941, 11938942 | 05185b8a90 | both test files; comparison and gap table; rule checks; other repository checks; both test files with numpy's AVX-512 loops off | the lines of 4217e4c1f0 and of job 11938197 again |

The jobs of the reviewed head are named in the pull request.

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
  formula switches were not designed one by one and were not counted.
- Port: float32 input is not compared with anything (ICON is real(8)); the formula for a constant gradient loses
  digits near 1e-4 K/m in single precision, as ICON's would. GPU not run.
- Settings: only ICON's (`zpbl 500/1000`, target 0, distance -500) and one alternative. Infinite
  inputs: none.

The three level routines of mo_nh_vert_interp.f90: every executable line ran (65 of 65), already with the
`icon_*` cases alone; the level cases leave the list below unchanged (`banked/levels/uncovered.txt`). 16 branch
outcomes were never taken: 10 on the `SUBROUTINE` lines (descriptor entry code, as above); 4 at the
two calls of `start_idx_diff_threshold` (:1098, :1227; argument passing of array sections); 1 inside
gfortran's inline `MINVAL` (:105); and 1 that is real: `SELECT CASE (itype_pres_msl)` in
`prepare_extrap_ifspp` (:1182-1187) with a value other than 3, 4, 5, which would leave `zagl_extrap`
undefined and which ICON's caller never does (the port refuses it). Also not run: a column whose top level is within the
threshold of its reference height (ICON then reads level 0, out of bounds; `fixtures.py` asserts that no column does
it and the `chk` build confirms no out-of-bounds read; vote L7). The port has no level 0: it returns a bracket if there
is one, otherwise the lowest pair (IFS family) or NaN (SAI). `start_idx_diff_threshold` itself is run with that
outcome (result 0). Also not compiled: the OpenACC variant of `start_idx_diff_threshold` (:111-125).

## Known limits (for the pull request)

- ICON averages the result horizontally before it becomes the output field `pres_msl` (`cell_avg` with `c_bln_avg`,
  `mo_pp_tasks.f90:1210`). That is a grid operator of the caller, not part of these routines; it is neither ported nor
  in the oracle. The port's pressures are ICON's column results before that averaging.
- Standalone functions: nothing calls them, and the repo's `psl` diagnostic is not changed.
- A column that does not reach `zpbl1` or `zpbl2` above its lowest level gives NaN (P18), where ICON stops the run.
- Methods 3, 4 and 5 with terrain within 1e-4 m of sea level: the default does not reproduce ICON's constant-gradient formula
  there (vote D1): 1.33e-3 Pa at most in the banked columns; it grows with pressure and in colder columns, 1.9e-3 Pa at 180 K and
  1080 hPa (job 11938087).
- The level index and weight are exact, not smoothed: they read heights only, which ICON keeps fixed. A caller whose
  heights are model state gets kinks where a level passes the height searched for (section "Smooth default"), and with
  SAI a jump where the lowest level passes `-extrapol_dist` (500 m) above the target: ICON applies the limits 255.65 and
  290.65 K beyond that distance only. At 950 hPa the jump is -1.35 kPa for a column of 215 K at the lowest level, +0.24 kPa for
  one of 303 K, 0 between 256 and 290 K, at the hard limit and at the default widths alike (job 11936201).
- The UNCOVERED list above, and the gaps of the smooth default (switch table).

## Votes (Claude / GLM / codex; majority wins)

Prompts and answers: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_pmsl/voteA*`
(codex jobs 11922603, 11922619, 11922659, 11922681, and 11922719 for Q27-Q29; GLM through its tool, which
refused requests for about an hour, so its answers to Q26-Q29 came after the two other votes).
GLM's answers to Q1-Q29, B1-B9 and C1-C10 were not saved when they were given. They were copied on 2026-12-24 from the
transcripts of the agents that had asked, with prompt, time and call number, to `voteA_glm_1`, `voteA_glm_2`, `voteA3_glm`,
`voteA4_glm`, `voteB_glm` (B1-B9, C1-C8) and `voteC2_glm` (C9, C10) in the same directory; all 48 letters are those of the tables.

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

Level routines (2026-12-24; `voteL_*`; codex job 11933074; GLM through the shared queue, answer `voteL_glm.answer`).
The questions proposed A everywhere. After reading codex's answer Claude changed its vote to B on L6, L7 and L8, whose
additions are in the code; GLM, which did not see them, found A sufficient.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| L1 | names `icon_pmsl_sai_levels`, `icon_pmsl_ifs_levels`, `icon_pmsl_scan_start`, in the kernels' module (A) / ICON's names (B) | A | A | A | A |
| L2 | no bracket for `zpbl1` or `zpbl2` (ICON stops the run): weight NaN, index valid (A) / index -1, finite weight (B) / raise if the arrays are concrete, else NaN (C) | A | A | A | A |
| L3 | the block scan start is ported and compared on its own and not used by the two level functions (A) / used as a mask (B) | A | A | A | A |
| L4 | it returns ICON's value minus 1, -1 = top level (A) / the 1-based value (B) | A | A | A | A |
| L5 | new fixtures in `banked/levels/` with their own records (A) / further files in `banked/` (B) | A | A | A | A |
| L6 | content of the new fixtures as proposed (A) / plus scans with NaN beside and after the deciding entry, and a port test for each missing height alone (B) | B | A | B | B |
| L7 | top level within the scan threshold: not run, UNCOVERED; the port takes its fallback (A) / the same, said more precisely: a bracket if there is one, the fallback otherwise (B) | B | A | B | B |
| L8 | controls: both ties, last to first, ramp order, scan tie (A) / plus the fallback pair and the "never reached" value (B) | B | A | B | B |

Stages B and C (2026-12-24; prompt and answers `voteB_*`, `voteC2_*`, `voteC3_*`; codex jobs 11931971, 11932523, 11932864).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | module: `atmosphere/physics/icon_pmsl.py`, covered by the contract, parameter and coefficient checks (A) / `tools/diagnostics` (B) | A | A | A | A |
| B2 | inputs: only the values ICON reads (A) / full 3-D fields (B) | A | A | A | A |
| B3 | level index 0-based in the port (A) / 1-based (B) | A | A | A | A |
| B4 | methods 3, 4, 5 only, else `ValueError` (A) / every method >= 3 like ICON (B) | A | A | A | A |
| B5 | `zpbl1`, `zpbl2`, `z_target`, `extrapol_dist` as config fields with ICON's values (A) / arguments (B) | A | A | A | A |
| B6 | `dtdz_standardatm_icon` in `constants.py` (A) / in the module (B) | A | A | A | A |
| B7 | `ValueError` for heights ICON would divide by zero with (A) / no check (B) | A | A | A | A |
| B8 | NaN probe compared by NaN position, other values by bits (A) / NaN payload too (B) | A | A | A | A |
| B9 | divisor of the arm not taken replaced by 1, hard form too (A) / smooth form only (B) | A | A | A | A |
| C1 | widths 0.1 K, 0.01, 0.01, the defaults of the earlier ICON ports (A) / 0.01 K (B) / 0.01 relative for temperatures (C) | A | A | A | A |
| C2 | every temperature IF as a weight blend (A) / positive part for the kinks (B) | A | A | A | A |
| C3 | GME 1e-6 K test dropped in the smooth form (A) / ramp of the temperature width (B) / ramp of 1e-8 K (C) | A | A | A | A |
| C4 | 298.15 K cap as a positive part in K, the inert 248.15 K floor hard (A) / `min_rel`, up to 0.75 K off (B) | A | A | A | A |
| C5 | height-only tests kept exact (A) / not (B) | A | A | A | A |
| C6 | formula choice: blend the exponents (A) / the pressures (B) / one formula (C) | A | A | A | A |
| C7 | columns inside the bands computed by the compiled ICON (A) / by the port (B) | A | A | A | A |
| C8 | gap table per case, width, pressure and column, non-zero entries only (A) | A | A | A | A |
| C9 | gradient test: smallest relative change that counts as "the switch carries derivative": 1e-9 (A) / 1e-6 with two exemptions (B) / 0 (C); smallest measured 5.4e-7 | A | A | A | A |
| C10 | jit against eager at the default: 1e-12 (A) / 1e-13 (B) / bitwise under strict flags (C); measured 1.4e-14 | A | A | B | A |
| C11 | names of the kernels, config fields and constants as written (A) | A | A | A | A |
| C12 | `check_grads`: forward and reverse, order 1, relative step 1e-8, tolerances 1e-6 (A) | A | A | A | A |
| C13 | analytic tests: sea-level terrain exact (method 3: 2e-8), 6.5 K/km column within 1e-13 (IFS) and 1e-7 (GME) (A) / the same for all three IFS methods (B) | B | B | B | B |
| C14 | the five one-operation controls (A) | A | A | A | A |
| C15 | heights of the `smooth_bands` columns (A) | A | A | A | A |
| C16 | every config field excluded from training in `__param_spec__` (A) | A | A | A | A |

Level functions, stage C (2026-12-24; `voteCL_*`, `voteCL3_*`, `voteCL4_*`; codex jobs 11934559, 11934860, 11935241; GLM through
the shared queue; the prompts called them D1-D10). The measurements they refer to are those of job 11934398.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| H1 | index, weight and terrain ramp stay exactly ICON's, no width, documented (A) / smooth interpolation with a width, a gap and three tests (B) | A | A | A | A |
| H2 | `check_grads` in metres: step 1e-4 m, atol 1e-5 Pa/m, rtol 1e-5 (A) / step 1e-3 m (B) | A | A | B, then A | A |
| H3 | the columns on a kink are named in the test, not computed (A) | A | A | A | A |
| H4 | largest derivative with respect to a level above the lowest one more than 1e-6 Pa/m in every column but `special_05` of `icon_default`, which the test names (A) / exception computed from equal temperatures (B) | A | B | A | A |
| H5 | kink: value within 1e-14 relative, weight differs by 1, derivative = upward one-sided difference (1e-4 m) within 1e-3, the other side differs by more than 1 %; slope of the start height above ground 0, 0, 0.28, 0, 0 (A) | A | A | A | A |
| H6 | jit against eager: values within 1e-12, equal indices not demanded (A) / demanded (B) | A | A | A | A |
| H7 | records: `differentiable` true for the two level routines, false for `start_idx_diff_threshold`, which returns an integer (A) / true for it too (B) | A | A | A | A |
| H8 | a measurement that would speak against H1-A | none | none | none for fixed heights; heights that are state would reopen it | none |
| H9 | artificial temperature of the kink test, 280 K + 6 K sin(1.7 k) at level k (A) | A | A | A | A |
| H10 | one helper `kernels_from_heights` in `port/compare_port.py` for the bitwise comparison and the gradient test (A) | A | A | A | A |

Stage D (2026-12-24; `voteD1_*`, `voteD4_*`, `voteD6_*`, `voteD7_*` (D7-D13), `voteD14_*` (D14-D16); codex jobs 11935881, 11936200, 11937144,
11937560, 11937651; GLM through the shared queue, answers `voteD1_glm.answer`, `voteD4_glm.answer`, `voteD6_glm.answer`, `voteD7_glm.answer`,
`voteD14_glm.answer`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | default of methods 3, 4, 5 for terrain within 1e-4 m of sea level: nothing, recorded as a limit (A) / always the mean-temperature formula (B) | B | B | B | B |
| D2 | switched by `comparison_rel_width`, the width of this IF (A) / by any width that is not 0 (B) | A | A | A | A |
| D3 | tests: value and both derivatives at terrain 0 and 5e-5 m inside the windows; the columns with terrain 0 and 1e-5 m go back into the gradient test with respect to heights (A) | A | A | A | A |
| D4 | `smooth_bands`, four columns for step 1 of SAI: lowest level at 1600 m instead of 100 m, computed again by ICON (A) / leave them (B) | A | A | A | A |
| D5 | sea-level test: also the value at every sample, 1e-11 relative, and samples at 0.1 and 0.2 K beyond a limit (A) / the samples only (B) | A | A | A | A |
| D6 | cap of the sea-level temperature, "terrain above sea level": at the default the height itself, `z_sfc > 0`, at the hard limit ICON's `tmsl_mod > tsfc_mod` (A) / the literal comparison at every width (B) | A | A | A | A |
| D7 | control `ifs_sign`: ICON's `SIGN` replaced by a test `z < 0`, must break the pressure of method 3 and no other (A) / record the measurement only (B) | A | A | A | A |
| D8 | overshoot test: 30001 points from -w to 2w; largest excess 0.2600 w within 1e-3 and 4/27 w within 1e-6 relative; unchanged below the limit, zero within 1e-16 K from w on (A) | A | A | A | A |
| D9 | sea-level test: `dp/dz` hydrostatic within 1e-3 relative at every sampled temperature; samples 20001 from 1e-9 to 0.3 K beyond 255 and 290.5 K and 5001 from 1e-9 to 1e-2 K below 0.1 and 0.2 K beyond; the eight temperatures of vote D6 give one `dp/dz` within 1e-12 (A) | A | A | A | A |
| D10 | kink test: the weights on the two sides differ by 1 within 1e-9 relative; jit against eager 1e-12 (A) | A | A | A | A |
| D11 | slope of the start height, and one column against a batch of one: 1e-14 relative (A) / an absolute 1e-14 where the slope is 0 (B) | A | B | A | A |
| D12 | fixed random seeds 0 and 1 (`icon_default`, `icon_alt`; 1000 and 1001 for their column list), 7 (`free_random`), 11, 12, 13 (level cases) (A) | A | A | A | A |
| D13 | made-up inputs of the small tests: 280 K, 500 m, 950 hPa (analytic column); 240, 280, 300 K at 1000 hPa (terrain 0); 268 / 275 / 280 K, 500 m (SAI 520 m), 950 (940) hPa, weight 0.4 (one column); heights 800 / 300 / 0 m and 9000 / 800 / NaN / 300 / 0 m (no level pair) (A) | A | A | A | A |
| D14 | unit of the gradient tests with respect to pressure and temperature: pressure over 1e5 Pa against relative perturbations of the inputs, so the absolute tolerance of vote C12 is 0.1 Pa per relative unit (A) | A | A | A | A |
| D15 | remaining made-up inputs of the two test files, listed in `voteD14_body.md`: lowest level at 0.99 of the surface pressure (terrain 0), level indices 0 and 1, start height 150 m, 280 K and 950 hPa in the no-level-pair test, the refused methods 1, 2, 6 and settings, width -0.1, full levels 900 / 200 / 100 / 5 m above ground (slope test) (A) | A | A | A | A |
| D16 | every other literal of the two test files at commit 272232dc7b is an array shape, a file name or a count that follows from the fixtures, and stays (A) | A | A | A | A |

After the audit (2026-12-24; `voteR1_*`; codex job 11938396; GLM through the shared queue, answer `voteR1_glm.answer`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | vote C3 again, whose prompt had called the difference "at most about 4e-10 of the pressure"; it is up to 4.7e-9 of the surface pressure at 8500 m of terrain: keep the GME test dropped at the default and state the sizes (A) / a ramp of 0.1 K instead (B) | A | A | A | A |

Notes on the votes.
- R1: GLM estimated 1.6e-4 Pa at 8500 m instead of 4.4e-4 Pa. Its estimate takes the surface pressure; the difference is relative to the reduced
  pressure, 2.6e5 Pa there, which gives 4.4e-4 Pa. It accepted this in review round 7. The prompt put the round-off case at terrain of 1e-4 to
  1.6e-4 m; it reaches down to sea level (job 11939001), with the same 2.9e-11 Pa.
- D11: with an expected slope of 0 a relative tolerance demands exactly 0, which is stricter than GLM's 1e-14; the slopes are exactly 0.
- H2: codex first preferred 1e-3 m because the prompt said that this step agrees to 2.5e-7 in every column. That was wrong for
  method 5: four columns with terrain 1 mm from an end of the ramp (1499.999, 1500.001, 1999.999, 2000.001 m) are then
  crossed by the difference (up to 7.5e-4 relative, same log). With 1e-4 m they stay in the test. Told so, codex withdrew
  its objection (job 11934860).
- H4: first voted 3 of 3 for every column without exception. The first run (job 11934711) refuted that: in `special_05` of
  `icon_default` the temperature is the same bit for bit at both levels of the pair (219.37620447666927 K), so the weight has no effect and the
  derivative is exactly 0. The expectation was wrong, not the code; the question was asked again (`voteCL3_*`). GLM's
  reason for B is that a named column breaks if the banked inputs change; it should, because then the set has to be looked at.
  codex asked for the frozen weight as a planted violation; it is part of the test.
- L2: codex wanted both weights NaN if either height is missing, because the lapse-rate clamps could hide a missing
  `zpbl2`. They do not: with only the `zpbl2` weight NaN the pressure is NaN at the default widths and at the hard limit
  (`test_column_without_a_level_pair_is_nan`; the compiled ICON does the same, `nan_probe sai:wfacpbl2=nan`).
- L3: GLM, like codex, checked the claim and found it right for finite heights; its caveat, that a NaN can couple the
  columns of a block through a `MINVAL` that treats NaN differently, is why P15 names gfortran and `scan_start` holds NaN rows.
- L6: GLM asked to list the missing `zpbl2` as not banked. No column of `banked/levels/` can hold it, because ICON stops the
  run; it is covered by the abort subprocess `prepare_extrap_no_kpbl` on ICON's side and by a port test.
- C11-C16: GLM's votes came with its review of 2026-12-24 (`glm_portreview_1.answer`). It was asked about C13 in the form
  already extended to the three IFS methods and answered "keep as written", which is B here.
- C4: GLM added that `MAX(248.15, .)` acts in cold columns and must be smoothed. It does not: in ICON the `MIN` and the
  `MAX` stand inside the arm `tempv_out_pbl1 > 290.65` (:444-447); the prompt had shown them on one line.
- codex asked for complementary weights at :289-297 (the nested form has them), for the overshoot of the caps (measured
  and tested), and for a statement on tiny positive terrain (see "State-independent").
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

## Review record (stage B, hard port)

One round, commit `c7daf298f7`. codex (job 11932221, `reviewB_codex.out`): **FIX**; "No hard-form arithmetic discrepancy
found for valid array inputs. Association, comparisons, P5 operand order, signed zero, level selection, coefficient
routing and integration signs agree. Round 6 is closed" (the last open item of stage A). Its findings, all fixed in
`c722582f48`:
1. the commit required six banked cases and held five -> the sixth is banked (it was waiting for job 11932219);
2. a Python integer level index raised `TypeError` -> accepted, `test_one_column_without_batch_axis`;
3. `compare_port.py` accepted any non-empty set of files -> the six case names are required;
4. the method numbers of the comparison came from the port, so exchanged definitions of 3 and 4 would pass -> the
   numbers are written out there and in `test_method_numbers_are_icons`;
5. a +0 / -0 mismatch failed but was reported as zero columns -> counted by bits;
6. two sentences were too strong (sea-level terrain with method 3; which settings divide by zero) -> corrected.

GLM (shared queue, request `nwp_pmsl_portreview_1`, code of commit `610a8b51f7`; answer `glm_portreview_1.answer`):
"No real-valued divergence found: associations, strictness, MAX/MIN order, signed zero, dz signs, and level indexing are
term-by-term exact." Verdict **FIX**, for three points:
1. with a NaN height the port's NaN has another sign bit than ICON's (SAI step 2: `-(g*dz)` against `(-grav)*dz`) -> not
   changed: NaN results are compared by position, not by payload or sign (vote B8, 3 of 3);
2. with two different NaN inputs the payload differs (order of the two temperatures in the mean) -> the same;
3. the docstring of `_integrate` said "where it exceeds 1e-4 K/m"; the test is on the size of the gradient -> fixed.

## Review record (stage B, level routines)

Round 1, commit `997320333a`. codex (job 11933170, `reviewL_codex.out`): **FIX**. "The arithmetic, comparisons, last-match
selection and IFS fallback agree with the CPU source. A bracket's lower endpoint already satisfies the scan threshold,
including `zpbl1 < zpbl2`, independently of monotonicity." Findings, all fixed in `b76f0176dd`:
1. the expected set of control `ramp_order` was wrong (test red in job 11933152) -> `{zextrap_dwd}`, with the reason;
2. the lowest pair of the test column without a `zpbl1` pair held the NaN itself, so the test could not see the mask
   removed -> columns with a finite lowest pair, and the surviving weight is checked;
3. indices were narrowed to int32 before the comparison -> compared as they are;
4. "a lowest level above that height gives a weight <= 0" holds only for heights that decrease downward -> said;
5. the docstring cited a rule that was not yet written -> P14.

Round 2, commit `b2e52cba5f`. codex (job 11933359, `reviewL2_codex.out`): **FIX**, "P14's floating-point proof is sound.
The supplied logs support the comparison totals, unchanged gap table, 62 passes and reported rule failure." Four of the
five findings of round 1 confirmed fixed. Findings, all in texts, all fixed: P13 named the wrong operator for the
lower-tie control; HANDOFF justified an exact index for heights that are state with the continuity of the interpolated
value alone; two more columns had to be left out of the gradient test (terrain at the ends of the ramp); "bitwise" for
indices means equal integers; the docstring sentence on the lowest pair needed the same condition on the heights.

Round 3, commit `6f9ba04659`. codex (job 11933395, `reviewL3_codex.out`): **SHIP**, all five findings confirmed fixed; two
wording points taken (a lowest level "at or above" the start height; the coefficients jump only where a level between the
top and the lowest one passes the target).

GLM (shared queue, request `nwp_pmsl_reviewL_1`, code of commit 997320333a; answer `glm_reviewL_1.answer`): **SHIP**.
"Expressions match", "Scan-start claim holds ... Monotonicity never used", "No un-failable test found". Two RISK and two NIT:
1. `_validate` refuses equal `zpbl1` and `zpbl2` and a zero `extrapol_dist`, which the level search itself could take -> not
   changed: the configuration is the one of `icon_pmsl_sai`, which divides by `zpbl2 - zpbl1` and by the distance (vote B7).
2. a level that is NaN in every column: GLM expected gfortran's `MINVAL` to give the largest number, so that a threshold
   of infinity would start there, and the port not -> refuted by a test program with the oracle's compiler and flags (job 11935130):
   `all NaN: NaN <= inf: F isnan: T`, the same for an array section as at :105, and `NaN before a number: 5.0`. This is rule P15.
3. the docstring of `icon_pmsl_ifs_levels` left out a column whose top lies below the start height (lowest pair, weight above 1; ICON
   would read level 0 there, UNCOVERED) -> condition added, commit 9c9d57e463.
4. "and so the pressure, is NaN" speaks of another function -> kept: it is in the same module and tested
   (`test_column_without_a_level_pair_is_nan`).

## Review record (stage D)

The agent of this stage did not write the code. The verification set was run first on the head of stage C, 7ee4042248 (jobs
11935556-11935560, 11935657), and two scans were added (`probeD_c1scan.py`, `probeD_sealevel.py` in the log directory).
- Scan of the pressures over 200-340 K, 12 terrain heights, steps 4e-3, 1e-3 and 2.5e-4 K (job 11935746): no jump and no kink of the
  default in GME and SAI, and in methods 3, 4 and 5 only at terrain 0 and 1e-5 m. In SAI the scan does not resolve the band of
  the first formula choice, which is 1e-3 K wide; the two formulas differ by 1.5e-5 Pa or less there.
- That is the finding of vote D1; fixed as voted. The hard form did not change (job 11936007: 122 and 60 arrays `BITWISE`), and in
  the gap table no entry changed; 68 were added to `comparison_rel_width` and the same 68 to `all`.

Every review round by codex and GLM follows, here and in the next section, but for the last one: its verdicts are on the commit that holds this
text, so they are in `verdicts.txt` in the log directory and in the pull request.

Round 1, commit 15b6178754. codex (job 11936182, `reviewD1_codex.out`): **FIX**, no BUG.
1. The text promised a continuous pressure for heights that are state; SAI jumps where the lowest level passes 500 m above sea level, as in
   ICON -> measured (job 11936201) and said in the docstring and under "Known limits".
2. The sea-level test missed the narrowest window that had been measured (1.7e-7 K wide) and did not check the value -> vote D5.
3. The band columns for step 1 of SAI also had step 3 in its band -> vote D4.
4. "No effect of the temperature" at 1e-5 m of terrain: it is small, not zero -> said with its size.
5. "Bit for bit" at zero widths needs glibc's `exp` and `log` -> said in the docstring.

GLM (shared queue, request `nwp_pmsl_reviewD1_1`, code of commit 15b6178754; answer `reviewD1_glm.answer`): **SHIP**. It checked signs, units,
operand order, level search and scan start term by term and found them clean. One RISK, refuted, and NITs:
1. RISK: "the gap test rewrites the stored table, so a red run turns the next one green" -> it does not: the fixture `icon_gaps` of
   `tests/atmosphere/conftest.py` (which GLM had not been shown) appends a temporary file name to the command, and `--write` takes that.
2. The dropped GME test also acts outside the bands, for terrain between 1e-4 and 1.5e-4 m, estimated at 3e-6 Pa -> it does act there;
   measured in the banked columns with 1e-4 m and 1.5e-4 m: 1.5e-11 Pa in one of them, 0 in the others. Said in the docstring.
3. `T_msl > T_sfc` at the default: the RISK of codex below, vote D6.
4. Who reads which setting; "equal heights" in `_validate` means the two settings; the negative-width error was tested through one of the
   three functions -> two docstrings, the test runs all three.

Round 2, commit fb75f290a1. codex (job 11937105, `reviewD2_codex.out`): **FIX**, no BUG; the three RISKs of round 1 resolved.
1. RISK: "terrain above sea level" was asked as `T_msl > T_sfc` at the default widths too. For a terrain height of about 4e-12 m the answer
   depends on the last bit of the temperature -> vote D6, with a test at that height.
2. Two units in one sentence (Pa/K for a derivative in Pa/m); the distance of ICON's first formula at 5e-5 m is 5.9e-9 to 6.7e-9, not one
   number -> corrected.
3. The size of the difference with XLA's own functions was quoted without its conditions -> measured again on the six cases with both sets
   of flags (job 11937143): it is 7.9e-10 Pa with XLA's default flags, larger than the number quoted before.

Round 3, commit 0fbdb485ce. codex (job 11937208, `reviewD3_codex.out`): **SHIP**. Three NITs "no change needed", numbers rounded the wrong way for
a bound (1.12e-8, 5.88e-9, 5.821e-11) -> corrected here and in the test comment.

Round 4, commit d44548b603. codex (job 11937368, `reviewD4_codex.out`): **SHIP**, two NITs "no change needed".
GLM (shared queue, request `nwp_pmsl_reviewD2_1`; code of commit d44548b603, answer `reviewD2_glm.answer`): **FIX**, for one RISK:
1. "Fortran `SIGN(A,B)` gives +|A| for B = -0.0", so method 3 at terrain -0.0 would differ from ICON by 2.6e-3 Pa -> refuted by the banked
   output of the compiled ICON (job 11937525): 240 K gives -1.331654e-3 Pa at -0.0 and +1.331654e-3 Pa at +0.0, 300 K -/+1.090540e-3 Pa, and the
   port returns the same bits. The replacement GLM proposed, `where(z < 0, -m, m)`, breaks exactly these two columns. It is now the control
   `ifs_sign` (vote D7).
2. NITs, no change needed: the swapped operands of the two SAI limits (rule P5, `banked/minmax_sites.txt`, control `sai_clamp_operands`); the
   sea-level test guards vote D1 (that is its purpose); "a level index and a weight" for SAI, which takes two pairs -> docstring corrected.
All other points of its list came back clean, the claim on the scan start and the MINVAL rule among them.

Between the rounds the tolerances, probe settings and seeds of the tests that no vote had named were listed and voted (D8-D13).

Round 5, commit 272232dc7b. codex (job 11937618, `reviewD5_codex.out`): **FIX**, "No executable kernel changes since d44548b603", the refutation
of the `SIGN` point and the new control confirmed. Its points, all on records:
1. RISK: vote C12 named the tolerances of the gradient test but not the unit 1e5 Pa that turns the absolute one into Pa -> vote D14.
2. NITs: two made-up inputs of tests in no vote -> D15, and D16 for all that is left; "bitwise" without its condition in the first lines of this
   file -> added.
GLM (shared queue, request `nwp_pmsl_reviewD3_1`, answer `reviewD3_glm.answer`): **SHIP**. "Refutation: accepted"; term order, comparisons,
operand order, level search clean; "3. None" (no branch on temperature that is hard and acts). NITs: the contract said that a constant-lapse
column is the analytic reduction, for GME it is so up to the truncation of its series (about 2.9 Pa at 3000 m by GLM's estimate, not measured) -> said; "within 2e-8" is relative ->
said; the half-ulp assertion of the sea-level test can fail for method 3 only -> no change needed, methods 4 and 5 are controls there.

Round 6, commit 4217e4c1f0 (text only since 272232dc7b). codex (job 11937775, `reviewD6_codex.out`): **SHIP**, four NITs "no change needed" (three
confirm the record; the generated listing `banked/minmax_sites.txt` has trailing blanks). GLM (request `nwp_pmsl_reviewD4_1`,
`reviewD4_glm.answer`): **SHIP**, two NITs "no change".

## Audit and repair (stages E and R)

The independent audit of 4217e4c1f0 ran everything again (jobs 11938053-11938058, 11938086, 11938123, 11938197) and found no fault in the code, the
tests or the fixtures. It failed the head for one sentence in two places of this file: "up to 1.3e-3 Pa" for terrain within 1e-4 m of sea level is not a
bound (job 11938087). Settled in two commits, all texts:
1. Both sentences name the banked columns and give the size outside them. The jump of method 3 is given at 8000 m of terrain too.
2. The same kind of sentence was looked for in this file and in the docstring. One more was wrong: the dropped GME test was said to act with
   "at most 1.5e-11 Pa outside the bands", but the banked column with 8.5e-6 Pa is outside every band. Measured (job 11938328), the table row and
   the docstring corrected, vote C3 asked again with the right size (R1).
3. GLM's answers to 48 early votes were only in the tables here -> copied from the transcripts to the log directory (first lines of "Votes").
4. GLM had never been shown the compiled-oracle harness -> reviewed now:
   - Part 1, wrapper, stubs, `extract.py`, `run_oracle.py` with ICON's argument lists and its caller (request `nwp_pmsl_reviewH1_1`,
     `reviewH1_glm.answer`): **SHIP**. "All six CALLs match ICON's dummy lists exactly", the block layout, the padding checks and the setting of the
     module variables are clean. Six NITs "no change"; the first says that hand-set level indices are not checked before ICON reads with
     them, and that the bitwise `-fcheck=all` build shows that no banked case reads out of bounds.
   - Part 2, `fixtures.py` and the job file (request `nwp_pmsl_reviewH2_1`, `reviewH2_glm.answer`): **FIX** for one RISK. Ties, band
     placements and the job file are clean: "No DONE-with-failed-gate path", "Banked numbers can't be wrong". The RISK: "GME's
     |gradient|>1e-4 switch ... has no band columns" -> refuted, GME has no such switch. In `mo_nh_diagnose_pmsl.f90` the gradient threshold stands at
     :242, :302 (IFS) and :375, :464, :473, :483 (SAI) only; the 1e-4 of GME (:159) is a terrain height in m, state-independent (vote C5), and
     the other test of that IF chain, |T_msl - T_sfc| < 1e-6 K, has its banked column. The request had listed the limits without saying that this one belongs to IFS
     and SAI. Six NITs, one of them that `NPROMA` is unused in `fixtures.py`: `run_oracle.py` reads it from there.

Round 7, commit 05185b8a90, the repair. GLM (request `nwp_pmsl_reviewR1_1`, `reviewR1_glm.answer`): **SHIP**. "Withdrawn. No line of
diagnose_pmsl_gme holds a gradient switch". Three NITs "no change"; the first, that the dropped GME test acts below 1e-4 m of terrain too, was
measured (job 11939001) and is now said here and in the docstring. codex (job 11938946, `reviewR1_codex.out`): **FIX**, one RISK on a sentence of the
pull request ("up to 2e-8 of the pressure" is not a bound either) -> replaced by the values at 300 K and 180 K. NITs without a change: 1.33e-3 Pa is
1.3317e-3 Pa rounded, 2.9e-11 Pa is 2.9104e-11 Pa rounded.
Round 8, the same commit with the new sentence. codex (job 11938974, `reviewR2_codex.out`): **SHIP**.

## OPEN FOR COORDINATOR

1. Answered: the three level routines are ported with this scheme (vote of the coordinator, 3 of 3).
2. ICON's `pres_msl` output is the kernel result after a horizontal `cell_avg` (`mo_pp_tasks.f90:1210`).
   The standalone kernels do not contain it (coordinator: it stays out). It matters only when the kernel is wired to an output.
3. Wiring is not part of this work. The repo's `psl` diagnostic
   (`packages/coupler/legoesm/driver/diagnostics.py:1406-1411`) is untouched; replacing its method would
   change the comparability of scored `psl`.

## HANDOFF

Branch `feat/icon2-nwp_pmsl` (pushed), not merged with main since its branch point 5aee8e3658. Nothing is wired and no
existing default, deck, tolerance or test is changed. Existing files the branch touches:
`packages/core/legoesm/constants.py` (one new constant after `Omega_icon`) and
`packages/ml/legoesm/training/param_collector.py` (one line after `microphysics.config`).

Stages A to D are done for all six routines; the first audit (stage E) asked for changes of texts, which are made (this file cannot name its own last commit: see
`verdicts.txt` in the log directory for the reviewed head and both answers, and the pull request).

| | oracle | hard port, bitwise | differentiable default and records |
|---|---|---|---|
| `icon_pmsl_gme`, `icon_pmsl_ifs`, `icon_pmsl_sai` | done | done | done: three widths, recorded gaps |
| `icon_pmsl_ifs_levels`, `icon_pmsl_sai_levels` | done | done | done: exact at every width, derivative in the heights tested |
| `icon_pmsl_scan_start` | done | done | returns an integer, no derivative |

What proves it (Evidence table)
- Oracle: six banked cases (613 columns) and three level cases, replayed bitwise (job 11933150).
- Port against ICON: 60 of 60 pressure arrays and 122 of 122 level arrays bitwise (job 11937606; glibc `exp`/`log`, strict XLA flags).
- Tests: `test_icon_pmsl_smooth.py` and `test_icon_pmsl_oracle.py`, jobs of the reviewed head in the pull request.
- Each test of the heights fails when what it guards is broken: five planted changes (job 11934883).
- Rule checks of the brief: green except `test_no_canonical_formula_reimpl[exner_potential_temperature]`, which
  also fails on the branch point (jobs 11937607, 11932419). Three tests of `test_param_collector.py` fail from the branch's old base; they
  are fixed on newer main (fce314a316).

Next: SHIP of codex and GLM on the head of the repair, then the second audit (stage E) and the coordinator's merge of pull request 3084.
- The mutant tree `_icon2_nwp_pmsl_mut` is removed after each use; `mutantsCL.sh` in the log directory plants the five changes again.

How to rerun: `sbatch -o <log> .../scope2/run.sbatch <job tree> <sha> "<command>"` with the commands at the top of
`port/compare_port.py` and `port/smooth_gaps.py`; the tests set the flags themselves. A change of a smooth form or a
default width needs `smooth_gaps.py --write` into `tests/atmosphere/icon_pmsl_smooth_gaps.json`, the numbers in the
module docstring and the switch table above, and new `smooth_bands` columns if the width changes (`BAND_K`,
`BAND_REL` in `fixtures.py`).

Open votes: none. UNASKED decisions: none. Declined by vote and not reopened: sign and payload of NaN results (B8).
