# ICON CAPE/CIN parcel routines (nwp_cape_parcel) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage D** (compiled oracle, banked fixtures, hard-form JAX port bitwise on all fixtures, smooth default with
recorded gaps and gradient tests, contract, parameter spec; review rounds in "Review record (stage D)"). The section `## HANDOFF` at the end is what the next stage
reads first.

Oracle: ICON release-2026.10-public `7de853356c`, `src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90` (sha256
`39e5f10b…7efff99`). The file holds 49 routines and needs about 40 model modules; the twelve plain-array
routines of this scheme need only constants. They are copied byte for byte, with a sha256 per span
(`extract.py`, `banked/extract_manifest.txt`), into one module and compiled with gfortran 10.2.0
`-O0 -ffp-contract=off` together with ICON's own `mo_kind`, `mo_granules_phys`, `mo_physical_constants`,
`mo_lookup_tables_constants` and the real fortran-support library (`f15d8eb5`). There are no stubs.
`oracle_wrapper.f90` forwards arguments (BIND(C)) and contains no arithmetic.

What ICON does with these routines: output diagnostics only. `calsnowlmt` and `cal_cape_cin` run at every
output-diagnostics call (`mo_nwp_diagnosis.f90:1711, 1865-1888`; `cal_cape_cin` also in the LES diagnostics,
`mo_turbulent_diagnostic.f90:306`), the others when their field is requested (`:1890-1942`).
`vert_integral_vec_1d` is called by `compute_field_srh` (storm-relative helicity). Nothing feeds back on the
model state.

## Scope (coordinator vote W5)

| ICON routine (line) | what it computes | decision |
|---|---|---|
| `calsnowlmt` (163) | snowfall limit: first level below about 8 km where the wet-bulb temperature reaches `wbl`, interpolated | port |
| `cal_cape_cin` (2656) | CAPE, CIN, CAPE up to 3 km, LCL and LFC height for the mean parcel of the lowest 50 hPa | port |
| `cal_cape_cin_mu` (2866) | most-unstable CAPE/CIN, start level from theta_e below `z_limit` | port |
| `cal_cape_cin_mu_COSMO` (2976) | most-unstable CAPE/CIN, one ascent from every level within 300 hPa of the surface | port |
| `cal_si_sli_swiss` (3095) | Showalter index, surface lifted index, SWISS00, SWISS12 | port |
| `cal_cloudtop` (3384) | height of the highest level with cloud cover > 0.5 | port |
| `ascent` (3458) | the parcel ascent all of the above share | port |
| `fqvs` (3999), `fthetae` (4022), `dewpoint_water` (4061) | saturation humidity, theta_e (Bolton Eq. 28), dew point | port |
| `esat_water` (4043) | saturation vapour pressure with a guard at very low temperature | port; the formula comes from the repo helper `icon_switches.tetens_vapor_pressure` (vote Q12) |
| `vert_integral_vec_1d` (5933) | integral or mean of a profile between two heights | port |

The other 37 routines of the file are "not applicable - needs ICON's horizontal patch operators or output
bookkeeping; outside this unit (vote W5)". All 49 rows are in `docs/icon_port/schemes/nwp_cape_parcel.json`.

RULE 4 search: `grep -rnE "def .*(cape|cin\b|lifted|showalter|parcel|lcl|lfc|wet_bulb|dewpoint|theta_e|thetae|esat_water|fqvs|cloud_?top|vert_integral|swiss)"
packages src/legoesm`. No routine computes any of the twelve outputs with ICON's method. Closest:
- `atmosphere/physics/thermodynamics.py`: `compute_cape`, `parcel_profile_and_cape`,
  `bolton_lcl_temperature`. They stay unchanged. They differ from ICON's ascent in: the parcel (theirs
  starts from the lowest level only); the LCL (Bolton Eq. 22 temperature and Poisson pressure; ICON takes the
  first model level where the parcel is saturated); the moist ascent (moist-adiabatic lapse rate integrated
  with a predictor-corrector; ICON solves theta_e(T) = constant by Newton iteration); CAPE (sum of all
  positive buoyancy, `R_d * dp/p`; ICON sums only above the level of free convection, `g dz / T_v`, restarts
  above a capping inversion, and also gives CIN); the saturation curve (other Tetens coefficients).
- `icon_switches.tetens_vapor_pressure(exp, c1es, c3, c4, tmelt, t)` is exactly ICON's
  `c1es*EXP(c3les*(t-tmelt)/(t-c4les))`. `icon_aes_dewpoint_temperature` is another ICON routine
  (mixing-ratio form, ice branch), not `dewpoint_water`.

## Harness

| file | role |
|---|---|
| `extract.py` | the spans 163-296, 2656-4080, 5933-5996; file sha256 pinned; also writes the traced copy |
| `oracle_wrapper.f90` | BIND(C) entries, arguments as in ICON's callers |
| `fixtures.py` | fixture inputs (numpy; saturation humidities come from ICON's compiled functions) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_cape_parcel_oracle.sbatch` | builds and runs everything; `ORACLE_JOB_DONE` only if no gate failed |
| `port/compare_port.py`, `port/probe_fresh_columns.py`, `port/smooth_gaps.py` | hard form against the bank (and planted mutants); against the compiled library on other columns; gaps of the smooth form |
| `banked/` | nine `<case>.npz` (`in_*`, `set_*`, `out_*`, `tr_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Five builds of the same sources: `oracle` writes the fixtures; `trace` is the oracle plus one inserted
statement group in `ascent` that stores the parcel state of every level (vote Q4), its ordinary outputs must
be bitwise equal; `r8` (`-fdefault-real-8`), `cov` (`--coverage`) and `chk` (`-fcheck=all`) rerun the same
inputs and must be bitwise equal, with one designed exception for `r8` (case `eps_literal`, below). Run with

    sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
        scripts/cluster/icon_physics/build_run_cape_parcel_oracle.sbatch

Build output: `/burg-archive/glab/users/pg2328/_icon2_build/nwp_cape_parcel/out/cape_<job>/`.

## Fixture design

One row per column, level index 0 = model top, `in_hhl` has one more level (last = surface). Level numbers
(`in_kstart`, `set_kmoist`, `set_kmoist_mu`, `set_vi_kstart`, `out_asc_klcl`, `out_asc_klfc`, `tr_*_lcllev`,
`tr_*_lfclev`) are ICON's own, 1-based, 0 = not found. Missing values are ICON's: -999.9, and -999 for the
snowfall limit. Every routine runs on every column case.

Settings: `set_itype` (saturation coefficients: 1 = DWD, ICON's default; 2 = IFS), `set_kmoist` (highest level
used; ICON: `MAX(kstart_moist, k060)`), `set_kmoist_mu` (ICON calls `cal_cape_cin_mu` with `kstart_moist`
only), `set_z_limit`, `set_wbl`, `set_hhlr`, `set_vi` (one row per `vert_integral_vec_1d` call: zlow, zup,
l_agl, l_calc_mean, l_rescale; all eight flag combinations for every height interval), `set_vi_kstart`.

Outputs: `snowlmt`; `cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml`; `cape_mu, cin_mu`; `cape_mu_cosmo,
cin_mu_cosmo`; `si, sli, swiss12, swiss00`; `cloudtop`; the direct ascent `asc_cape, asc_cape3km, asc_cin,
asc_klcl, asc_klfc, asc_si`; `vert_integral` (one column per `set_vi` row). ICON writes `asi` only where the
ascent crosses 500 hPa; its caller presets -999.9 (`:3166`, `:3219`), and the harness does the same for `asc_si`.
Traces `tr_ml_*`, `tr_mu_*`, `tr_free_*` (the ascents inside `cal_cape_cin`, `cal_cape_cin_mu`, and the direct
one): `tp, qvp, buo, cape, cin, cin_help, lcllev, lfclev, lfcfound, icount` after every level; levels the ascent
does not visit hold 0 (reals) and -1 (integers); `icount` = 0 on a dry level.

| case | columns x levels | purpose |
|---|---|---|
| `soundings` | 48 x 40 | hydrostatic soundings with ICON's settings (`k060`, `wbl` 1.3, `z_limit` 3000 m, DWD coefficients): 18 designed (tropical, loaded gun, warm surface under a cap, fog, supersaturated, arctic inversion, desert, no humidity, elevated moist layer, terrain 1600-6500 m, ...) and 30 random |
| `alt` | 24 x 30 | other seed, IFS coefficients, `kmoist` from 120 hPa, `z_limit` 1500 m, `wbl` 0.5, all `hhlr` below 8000 m |
| `thresholds` | 66 x 18 | every pressure, height and cloud-cover threshold exactly, one ulp beside it, and halfway between two levels; zero and negative humidity; the ties of the next table |
| `free_random` | 200 x 16 | wide ranges: surface 500-1050 hPa and 230-320 K, noisy temperature, relative humidity 0-115 %, free start level, temperature and humidity; all `hhlr` above 8000 m |
| `nonconverged` | 6 x 6 | pressure drops so far between two levels that the first guess has e_sat > p and theta_e overflows; the Newton loop stops after 21 iterations. The only case where non-finite values are allowed (outputs `si, sli, swiss12, swiss00, asc_si`, traces `tp, buo`; vote Q7) |
| `eps_literal` | 2 x 3 | first Newton residual between the single- and double-precision value of 0.03 (rule C5) |
| `functions` | 216 points | the four elemental functions, `esat_water` and `dewpoint_water` with both coefficient sets, exact thresholds of both guards |
| `smooth_bands` | 43 x 18 | added in stage C (vote C16), four dew-point columns in stage D: two columns per switch of the smooth default, 0.3 and 0.7 of the way into its band (`BAND_K`, `BAND_REL`, `BAND_Q`, `PARTS` in `fixtures.py`), and one with calm wind; the label names the switch. Ten columns are dry air given by its potential temperature, so buoyancy and CAPE have closed forms |
| `function_bands` | 4 points | dew point at humidity 1e-16 + 0.3e-9 and + 0.7e-9 kg/kg; vapour pressure 0.2 % below and above the pressure |

The synthetic soundings span the branches, not a climatology: some have more CAPE than nature (up to 11,600 J/kg
in `soundings`, 30,400 J/kg in `free_random`; table in `look_11932443.log`).

**Layouts** (vote Q10). Each column case runs as one block with NaN guard columns outside `i_startidx..i_endidx` and
again with every column alone: bitwise equal, or nothing is written. The guard slots of the outputs keep the
caller's pre-fill, except that `calsnowlmt` sets -999 and `vert_integral_vec_1d` sets 0 in the whole array.
(That ICON leaves the other `INTENT(OUT)` slots alone is what this compiler does, not a promise of the standard.)

**Ties** (vote Q11). A tie is built only where ICON's own output shows which arm was taken. The job compares
the tie column with a neighbour one ulp (heights: 1.8e-12 m) away and fails unless the named outputs differ by more
than 1e-6 relative:

| tie | outputs that show it |
|---|---|
| p = 500 hPa (`<=`, :3960) | `si, sli, asc_si` |
| p = 850 hPa (`>=`, :3181) and p(nlev) = 850 hPa (`<`, :3203) | `si`; `si, swiss00` |
| p = p(nlev) - 50 hPa, - 25 hPa (`>`, :2784, :2792), - 300 hPa (`>`, :3063) | `cape_ml`; `cin_ml`; `cape_mu_cosmo` |
| 600, 650 hPa and 3000, 6000 m halfway between two levels (`<=`: the lower level wins, :3258, :3267, :3278, :3287, :3721) | `swiss00`; `swiss12`; `cape_3km, swiss12, swiss00`; `swiss00` |
| z = z_limit (`<=`, :2920) | `cape_mu` |
| cloud cover = 0.5 (`>`, :3447) | `cloudtop` |
| start humidity = saturation (`>=`, :3752) | `asc_klcl` |
| wet-bulb temperature = wbl on the lowest level (`>=`, :269, :280) | `snowlmt` |

`hhlr` = 8000 m (`<`, :234) is in `eps_literal` (snowfall limit -999 although the lowest level is warm enough).
Ties that exist in the fixtures but cannot change an output: a level at exactly 600/650 hPa or 3000/6000 m (both
arms give the same level), and a layer of zero thickness in `vert_integral_vec_1d`. Ties not built are under
UNCOVERED.

Banked size: 1,082,457 bytes for the nine `.npz` files. `smooth_bands.npz` and `manifest.txt` come from job 11939956, `function_bands.npz` from job
11937898; both jobs wrote the seven older files again byte for byte.

## Translation rules

What the Fortran requires. The port follows all of them; their audit record is in the next section.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| C1 | `DO jc = i_startidx, i_endidx`; `CYCLE`, `lexit`, `lcomp` | columns are independent (block == single columns, bitwise) | vectorise over columns; `CYCLE` becomes "carry unchanged" |
| C2 | `DO k = nlev, kmoist, -1` in `ascent`, state carried in per-column scalars | `k`, `kstart`, `lcllev`, `lfclev`, `kmoist` 1-based; 0 = not found; a level is active if `k <= kstart` and `lcomp` is absent or true (:3738; only the COSMO variant passes `lcomp`, :3063) | `lax.scan` from the surface up; compare 0-based levels consistently (`k > lcllev` with "not found" = 0 means dry everywhere) |
| C3 | the LCL level itself: dry ascent and saturation test first, then the moist iteration on the SAME level (`k <= lcllev` after `lcllev = k`) | `thp` is set once, from the dry temperature and `qvp_start` at that level | two sequential updates inside one scan step |
| C4 | first guess `tguess1 = te(kstart)` if `k == kstart`, else `tp` of the level below | `tp` here is the converged (moist) or, at the LCL level, the just computed dry temperature | same selection |
| C5 | `REAL(wp), PARAMETER :: eps=0.03` | default-kind literal: the value is REAL(4) 0.03 = 0.029999999329447746, strict `<` | `float(np.float32(0.03))`; the case `eps_literal` fails with 0.03 |
| C6 | Newton loop: update first, then `EXIT` if `ABS(thetae1-thp) < eps .OR. icount > 20` | the residual tested is that of the guess BEFORE the update; at most 21 updates; the updated value is kept | fixed-count loop with a "done" mask, or `lax.while_loop`; slope is the one-sided difference `thetae2(T-1) - thetae1(T)`, not a derivative |
| C7 | NaN in C6 (theta_e = Infinity) | the comparison is false, the loop runs to 21, `tp` = NaN, `esat_water(NaN)` = 0 (`>` is false), so `qvp` = 0; all buoyancy tests are false, CAPE and CIN stay finite | keep every comparison in ICON's direction; compare the NaN positions of `nonconverged`, not the NaN bit patterns |
| C8 | LFC logic, `:3905-3933` | order inside a level: LFC test, then CAPE/CIN accumulation with the updated `lfclev`, `cape`, `cin_help`; `lfcfound = 1` ends the search; CIN is `ABS(cin - cin_help)` at the end, then -999.9 if `lfclev == 0` or `ABS(cape) < 1e-8` (:3976); `asi` is written only for `k < nlev` (:3957) | same order; `buo_belo` starts at 0, so a buoyant start level is an LFC |
| C9 | `(buo/tve)*grav*(hhl(k)-hhl(k+1))`, `rdv*e/(p - o_m_rdv*e)`, `(p0/p)**rd_o_cpd*t*EXP(alvdcp*q/(t*(1-q)))`, `vtmpc1*q/(1-q)` | left to right as written | same association |
| C10 | `x**rd_o_cpd`, `x**(1/rd_o_cpd)`, `EXP`, `LOG`, `LOG10`; `u**2` | `-O0` calls glibc `pow`, `exp`, `log`, `log10` (the job prints the calls per routine, `libm calls:`); `u**2` and `sqrt` are inline | the glibc hooks of the existing compare scripts, plus `log10`; `u*u` |
| C11 | `MAX`/`MIN`, ten sites | operand order chosen by the compiler (`banked/minmax_sites.txt`), it matters only for NaN and for the sign of a zero (`+0.0` against `-0.0`): `(p > q) ? p : q` with (p, q) = :255 (1e-10, qv); :256 (qv, 1e-10); :257 (1e-10, ep); :2924 (57, t_dew); :2925 (te/t_dew, 1); :3327 and :3375 (te-td, 0); :5970 MAX (hhl-h, zlow). `(p < q) ? p : q` with :4011 (zex, zpx); :5970 MIN (hhl-h, zup) | `icon_switches.fmax_gf10(p, q)`, `fmin_gf10(p, q)` |
| C12 | `cal_cape_cin` mixed layer: arithmetic mean over levels with `prs > prs(nlev) - 5000`, start level = highest one with `prs > prs(nlev) - 2500` | the mean is over levels, not mass-weighted; the sum starts at the lowest level and goes up (rounding) | cumulative sum in that order |
| C13 | `cal_cape_cin_mu`: `IF (tequiv(jk) > tequiv(jk-1)) kstart = jk`, jk from the top down | this is the LOWEST level at which theta_e increases downwards, not the level of maximum theta_e that ICON's comment describes; levels above `z_limit` hold -HUGE | keep it in the hard form. Column "theta_e maximum at 900 hPa, last increase at the surface": the job prints start level 18 of 18, `cape_mu` 174.43 J/kg, against 3918.18 J/kg from the COSMO variant |
| C14 | `cal_si_sli_swiss`: levels `k600, k650, k3000m, k6000m` nearest to a pressure or height ABOVE SEA LEVEL; `ascent` uses 3000 m ABOVE GROUND | both searches run `k = nlev-1 .. kmoist+1`; not found (-1) gives the missing value in the SWISS indices, but CAPE up to 3 km = 0 in `ascent` (:3697, :3943) | separate helpers or one with the reference height as argument |
| C15 | dew point in the SWISS indices: `(273.16*17.2693882 - LOG(e/610.78)*35.86)/(17.2693882 - LOG(e/610.78))` | literals of its own, independent of `itype_satpres_coeffs` and different from `dewpoint_water` | module constants, not the shared coefficients |
| C16 | `calsnowlmt`: `ktopmin` from `hhlr`; no level below 8000 m found -> 2; the interpolation reads level `k-1` | `hhlr` is ICON's vertical coordinate table, the same for all columns; the search for the limit starts at `ktopmin+1` | static start level |
| C17 | constants | printed by the job: `grav=9.80665, rd_o_cpd=287.04/1004.64, rdv, o_m_rdv, vtmpc1, alvdcp=2.5008e6/1004.64, tmelt=273.15, c1es=610.78, (c3les, c4les) = (17.269, 35.86)` or `(17.502, 32.19)` | `constants.*_icon` exist for grav, rd, alv; the coefficient pairs exist as `_SATPRES` in the ICON microphysics and cloud-cover modules |

The switches on model state and their smooth forms are in "The smooth default (stage C)".

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/icon_cape_parcel.py`: with every width 0 (`ICON_CAPE_PARCEL_HARD_LIMIT`) ICON's exact
arithmetic and evaluation order. This section is about that form.

| ICON routine | port |
|---|---|
| `ascent` | `icon_parcel_ascent` -> `ParcelAscent` (CAPE, CAPE up to 3 km, CIN, LCL and LFC level, lifted index, and the heights of LCL and LFC above ground) |
| `cal_cape_cin` | `icon_cape_cin_ml` -> `cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml` |
| `cal_cape_cin_mu`, `cal_cape_cin_mu_COSMO` | `icon_cape_cin_mu`, `icon_cape_cin_mu_cosmo` -> CAPE, CIN |
| `cal_si_sli_swiss` | `icon_si_sli_swiss` -> `si, sli, swiss12, swiss00` |
| `cal_cloudtop`, `calsnowlmt`, `vert_integral_vec_1d` | `icon_cloud_top`, `icon_snowfall_limit`, `icon_vertical_integral` |
| `fqvs`, `fthetae`, `esat_water`, `dewpoint_water` | `icon_fqvs`, `icon_fthetae`, `icon_esat_water`, `icon_dewpoint_water` |

Conventions: arrays `(..., nlev)`, index 0 = model top; level numbers are ICON's minus one, so "not found" is -1; `kmoist` is a static
0-based integer, checked (ICON does not check it). Missing values are ICON's numbers. `IconCapeParcelConfig` holds what ICON's callers
set (coefficient set, `z_limit`, `wbl`); ICON's PARAMETERs are module constants.

RULE 4 search for the port (besides the search under Scope): `grep -rnE "17\.269|17\.502|_SATPRES" packages` finds private coefficient tables
in `icon_graupel.py` and `icon_cloud_cover.py` (four numbers per set, private names, not importable); `grep -rn "0\.622"`; `grep -rn
"def _t_lcl"` finds the same Bolton Eq. 15 in `thompson_wrf.py`, private, with WRF's constants and without ICON's MAX. Reused:
`icon_switches.tetens_vapor_pressure, fmax_gf10, fmin_gf10`; `constants.R_d_icon, g_icon, L_v_icon, p0ref_icon, R_v, c_pd, T_freeze`; the
glibc hooks of `aes_muphys/port/compare_port.py`. No constant was added and nothing existing was changed, but for one line that registers the
module in `param_collector.SPEC_MODULES` (stage C).

`port/compare_port.py` compares, eager and under jit, every banked output and the state of the parcel after every level of the three traced
ascents. The traces come from the ascents that `icon_cape_cin_ml`, `icon_cape_cin_mu` and `icon_parcel_ascent` really run (a recorder
around `_ascent`), so a mismatch would show the first diverging level. `--mutants` plants one changed operation at a time.
`port/probe_fresh_columns.py` compares with the compiled library itself on columns that are not in the bank.

### Audit record of the rules

"Mutant" = a site of `compare_port.py --mutants`; every one is noticed by the case named there and by no output it should not reach
(`tests/atmosphere/test_icon_cape_parcel_oracle.py`). "Read" = checked against the Fortran text only: no fixture can tell the alternative
apart. Every rule also rests on the bitwise comparison of all cases.

| rule | ICON source | assumption | evidence beyond the comparison | known failure condition |
|---|---|---|---|---|
| C1 vectorise over columns | all loops over `jc` | columns independent | stage A: block == single columns; batch-shape test | the block-wide early exit, C18 |
| C2 scan from the surface up, state unchanged on levels not visited | :3734-3739 | levels numbered minus one, "not found" = -1 | traces: the set of visited levels is compared | `kmoist` outside `0..nlev-1` raises |
| C3 both steps on the LCL level | :3741-3761, :3834 | once the LCL is found every higher level is moist, so `k > lcllev` is "no LCL yet" | `tr_*_lcllev`, `saturation_tie` | - |
| C4 first guess | :3839-3843 | - | `first_guess` | - |
| C5 single-precision 0.03 | :3578 | default real is REAL(4) | `newton_eps` on `eps_literal` | an ICON built with `-fdefault-real-8` |
| C6 at most 21 updates, residual before the update, update kept | :3847-3869 | - | `tr_*_icount`; `newton_count`, `newton_last_update` | - |
| C7 NaN in the iteration | :3853-3873 | comparisons with NaN are false | `nonconverged`: 58 NaN per run at the same places | NaN payloads are not compared |
| C8 LFC, restart above a capping inversion, CIN. ICON tests "buoyancy <= 0 on the level below" and "no CAPE so far" for the first LFC; the port asks whether an LFC was found, the same in exact arithmetic (stage C, see "Round-off") | :3883-3976 | a layer has a thickness: with an LFC found on a level of thickness 0 ICON would search again | `lfc_at_start`, `inversion_factor`, `cin_at_start`, `p500_tie`, closed-form CAPE and CIN tests | - |
| C9 association | :3878, :3941, :4013, :4035 | no fused multiply-add (`--xla_cpu_max_isa=SSE4_2`), no `algsimp` | `work_order`, `fqvs_order`, `fthetae_order` | other XLA flags: as C10 |
| C10 glibc functions | every EXP, LOG, LOG10, `**` | glibc 2.28 | `--no-libm`, see "Round-off" | another libm: last bits, and the other side of a threshold where ICON's choice rests on them |
| C11 operand order of MAX/MIN | ten sites | object code of gfortran 10.2 -O0 | read: the fixtures hold no NaN and no signed-zero tie there | another compiler, NaN inputs |
| C12 mixed layer: plain mean, summed from the surface up | :2776-2814 | - | depth and start level: `ml_depth_tie`, `ml_start_tie`; order of the sum: `ml_sum_order` | C18 |
| C13 lowest increase of theta_e | :2936-2950 | - | `mu_maximum`, `mu_limit_tie` | - |
| C14 nearest level | :3253-3294, :3715-3728 | heights: the same helper on `-z` (negation is exact) | `nearest_tie`, `nearest_lowest_pair` | - |
| C15 dew point of the SWISS indices | :3320, :3366 | - | `swiss_order` | - |
| C16 snowfall limit | :232-240, :275-287 | the highest reference half level below 8000 m decides, for all columns; ICON's default 2 (1-based) if there is none (:240) | start level: `snow_top_tie`, `snow_top_none`; search and formula: `wet_bulb_tie`, `wet_bulb_order` | - |
| C17 constants | `mo_physical_constants` | - | every comparison | - |
| C18 (new) `IF (ALL(lexit)) EXIT` in the mixed-layer loop is not emulated | :2780 | pressure decreases upward | - | a level above the 50 hPa layer with a higher pressure again: ICON's answer then depends on the other columns of the block (its OpenACC build tests every level, as the port does) |
| C19 (new) `k_ml == nlev`, no level in the 50 hPa layer | :2812-2814 | - | fresh columns with a NaN pressure on the lowest level: 52 of 52 arrays bitwise; direct test | no fixture reaches it |
| C20 (new) most unstable parcel of COSMO: one ascent per start level at once (`vmap`), then the first maximum | :3057-3092 | `acape > cape_mu` in a loop from the top = the first maximum | depth: `cosmo_depth_tie`; which of two equal maxima wins: read (no such tie in the bank) | NaN heights: ICON skips a NaN CAPE, the port returns it |
| C21 (new) theta_e above `z_limit` | :2931 | only compared with `>` | height limit: `mu_limit_tie`; the value above it: `mu_above_limit` | - |

Not ported because ICON never reads them: `ellev` (:3936) and the local `si` (:3699) of `ascent`.

## The smooth default (stage C)

`IconCapeParcelConfig()` is the smooth form; `config._replace(**ICON_CAPE_PARCEL_HARD_LIMIT)` (six widths, all 0) is ICON. Both forms run the
same code: a test is a bool in the hard form and a weight 0..1 in the smooth one (`icon_switches.Switches`, `if_`, `and_`, `not_`), a level is an
integer in the hard form and an array of weights over the levels in the smooth one. A weight is a C1 step, exactly 0 or 1 outside its band and on
ICON's side of a tie. "First level where ..." becomes `g_k * prod(1 - g_j)` over the levels searched before `k`, "x at that level" the
weighted mean. Outside the bands the weights are one-hot, so the default gives ICON's number there (but for the iteration).

| switch (ICON line) | ICON | default form | width field, band | largest recorded gap | what breaks inside the band |
|---|---|---|---|---|---|
| stop of the Newton loop (:3865) | stop after the update whose residual before it was < 0.03 K | stop weight at most 0.028 per update: 21 updates, converged to round-off | `newton_rel_width` 10 x 0.03 K | CAPE 0.034 J/kg, CIN 0.0066 J/kg, indices 1.6e-4 K, in every moist column (0.19 J/kg in `nonconverged`) | nothing: the default is the more accurate solution |
| parcel saturated, LCL (:3752) | `qvp >= qsat` | weight 1 at and above saturation, falling to 0 at 98 % relative humidity; temperature and humidity blend dry and moist ascent; theta_e held above = mean of the values at the partly saturated levels | `comparison_rel_width` 0.01 (|a|+|b|) | CAPE 295 J/kg, LCL 1.4 km (`free_random`); 385 J/kg, 0.5 K (`nonconverged`); 94 J/kg, 157 m in the band column | the blended parcel is not on one adiabat |
| capping inversion (:3917) | restart if 2 CIN > CAPE so far | of the part of the parcel that has an LFC (it owns all CAPE so far) the share s restarts: CAPE below is kept with the weight 1 - s | same | CAPE 85 J/kg, CIN 43 J/kg (633 in a random column), LFC 1.4 km (5.9 km) | CAPE and CIN are means of two searches, exactly so for one inversion; a second one above a partial restart acts on the mean (vote I1) |
| most unstable of the COSMO variant (:3076) | largest CAPE, its CIN | from the top down, a larger CAPE replaces the best so far with a weight | same | 6.2 J/kg; CIN 30 J/kg, 43 with all widths (`alt` random_20: 319.6 and 317.3 J/kg from two start levels, with the CIN 0.0 and 43.0); CIN 0.7 in the band column | CAPE lies below the maximum, by at most 0.52 % per comparison; CIN is a mean of two start levels |
| level nearest to 600, 650 hPa (:3258, :3278) | the nearer one of the pair | the pair weighted near the middle of the layer | same, of the layer thickness | 0.021 K in the band columns, 9.3 K between a dry and a moist level | - |
| cloud cover (:3447) | > 0.5 | weight from 0.5 to 0.510 | same | 8.9 km (0.5 and one ulp), 7.0 km in the band column | the height lies between two clouds |
| 50 hPa layer (:2784) | p > p(nlev) - 50 hPa | weighted mean of the levels | `pressure_rel_width` 0.01 x 50 hPa | CAPE 323 J/kg at the limit, 229 at 0.3 | - |
| start level of that parcel (:2792) | highest with p > p(nlev) - 25 hPa | each level is visited with the weight that the start is at or below it | 0.01 x 25 hPa | CIN 14.6 J/kg at the limit, 1.4 at 0.3; LFC 1.1 km | - |
| 300 hPa of the COSMO variant (:3063) | p > p(nlev) - 300 hPa | the level's CAPE counts with the weight | 0.01 x 300 hPa | 7.2 kJ/kg at the limit, 5.6 at 0.3 (the only level with CAPE) | - |
| Showalter start (:3181) | highest with p >= 850 hPa | one parcel with the mean temperature, humidity and pressure of the partly chosen levels | 0.01 x 850 hPa, above it | 22 K (random column), 1.1 K at 0.3 | a mixed parcel that exists on no level |
| 500 hPa crossing (:3960) | first level with p <= 500 hPa | mean over the partly chosen levels | 0.01 x 500 hPa, below it | 7.9 K (random column, the two levels differ by 9.8 K); 2.2 K at the limit, 1.8 at 0.3 | - |
| buoyancy in CAPE and CIN (:3939) | b > 0, b < 0 | C1 positive and negative part | `temperature_width_K` 0.1 K | 0.31 J/kg in the band columns | CAPE and CIN lack at most 0.015 K of buoyancy per level |
| LFC (:3905) | b > 0 and not above | weight of b > 0; what a partly buoyant level leaves over is found above it | same | LFC 860 m in the band column; CIN 610 J/kg, LFC 5.7 km (random column) | LFC height is a mean |
| most unstable start (:2940) | lowest level where theta_e increases downward | as "first level", mean parcel as for the Showalter start; the highest level under `z_limit` counts fully, as in ICON | same | 240 J/kg; 4.5 kJ/kg where theta_e is constant with height | a mixed parcel |
| wet bulb >= `wbl` (:269) | first such level, interpolated upward | as "first level"; a level up to 0.1 K below `wbl` gives its own height | same | 765 m under a warm nose, 5.2 m in the random columns | - |
| SWISS spread >= 0 (:3327, :3375) | MAX(t - t_dew, 0) | C1 over the first 0.1 K | same | 4.4e-3 K | - |
| SWISS dew point for e > 0 (:3317, :3364) | missing, or the formula (150 K at 1e-9 kg/kg) | ramp from 35.86 K, the formula's limit for e -> 0, to the formula; missing only if no level with weight has humidity | `presence_width` 1e-9 kg/kg | SWISS12 34 K, SWISS00 11 K at 1e-10 kg/kg; 28 K and 9.4 K in the band columns | dew points below 1e-9 kg/kg have no meaning |
| T/T_dew >= 1, T_dew >= 57 K (:2924-2925) | MAX | C1 over the first 0.1 K above the limit | `temperature_width_K` 0.1 K | 0.0033 K and 0.015 K in the temperature at the LCL (`test_limits_of_the_lcl_temperature`); they reach CAPE only through a tie in theta_e | - |
| e <= p (:4011) | MIN | C1, both sides | `limiter_rel_width` 0.01 | 4.0e-3 kg/kg | - |
| humidity floors 1e-10 of the wet bulb (:255-257) | MAX | C1, both sides | same | 0.009 m | - |
| dew point for q > 1e-16 (:4072) | 35.86 K or the formula (120 K) | ramp from one to the other | `presence_width` 1e-9 kg/kg | 116 K; CAPE and CIN do not see it | dew points below 1e-9 kg/kg have no meaning |
| calm wind (:3303, :3349) | SQRT(u**2 + v**2) | the same value, derivative 0 instead of NaN at 0 | any width > 0 | 0 | - |

Left hard, and why
- Missing values (vote C8): no LCL, no LFC, CAPE < 1e-8, 500 hPa not crossed, surface pressure below 850 hPa, no bracket for 600/650 hPa (or for 3000/6000 m, fixed heights),
  no humidity there, `si < -900`, no level warm or cloudy enough. An output jumps between -999.9 and a value; a level with any positive weight counts
  as found, and heights, CIN and indices are means over the part that was found. Recorded per column under `flag` in the gap table: eight columns (`alt` dry column; `free_random` 006, 101, 191;
  `soundings` 29, 40; `thresholds` two), all with a level within 0.1 K of neutral or of `wbl`, or within a pressure band.
- Heights (`hhl`, `h`, `hhlr`, `z_limit`, 3000 and 6000 m), `kmoist`, `kstart` as an integer, the flags of the vertical integral: fixed fields.
  `icon_vertical_integral` is linear in `f` and has no width.
- `esat_water` at 35.86 K (vote C14): not a switch. The formula and all its derivatives tend to 0 there; the guard protects a division.
- The guards that keep derivatives finite where a value is not used (`jnp.where` on denominators, the idle temperature 150 K of the
  iteration): they change no output.
- The interpolation of the snowfall limit where the FIRST level searched (about 8 km) and the level above it are both warmer than `wbl` (vote G4): ICON
  extrapolates from two warm levels, to any height, and to an infinite one if they are equally warm. Both forms do the same. Everywhere else the level
  above is colder than `wbl` and the limit lies between the two levels.
- Two or more partly chosen start levels (vote G3): the inversion test sees the sum of the CIN above the LFC and the sum of the CAPE of all parts that have an
  LFC, not each part alone. For a dry parcel the result is the mean of the ascents of this one parcel from each level when only one part has CAPE below the inversion
  (`test_partly_chosen_start_level_gives_the_mean_of_the_ascents`). Saturated air keeps the mean theta_e of the partly chosen levels, and one ascent at the mean
  theta_e is only nearly the mean of two (votes C3, C6); the test in saturated air checks the lowest level, where one start is present.
- `jnp.isnan(buo)` (vote C18): ICON's tests are false for a NaN buoyancy, which appears where levels are tens of times apart in pressure. The default
  ignores it too, so CAPE stays finite there; no derivative is claimed in case `nonconverged`.
- `argmax` over the start levels runs only with `comparison_rel_width = 0`.

ICON starts `cal_cape_cin_mu` at the lowest level where theta_e increases downward, although its comment says maximum (rule C13). The default follows
the code, not the comment: see OPEN FOR COORDINATOR.

### Round-off
A parcel has zero buoyancy at its own start level, up to round-off, so the sign ICON tests there is an accident of rounding. Under XLA's default CPU
flags (fused multiply-add) the hard form of stage B could then lose the LFC altogether. Measured on `soundings`, "weak cap, hot surface": the start level stored a
buoyancy of +2.6e-14 K, a CAPE of 6e-14 J/kg and no LFC, the next level saw no change of sign, and CAPE stayed there instead of reaching 4074 J/kg; without
fused multiply-add the same column is ICON's (jobs 11938215, 11938245). That XLA evaluated the buoyancy twice with different rounding is inferred from this state
(one evaluation cannot give CAPE without an LFC), not read from the compiled code; vote D1 was asked with it as a fact. Found by this stage's logic test. The port now asks whether an LFC was found instead of asking for the sign
below, which is the same rule in exact arithmetic and bitwise ICON on all fixtures. What is left (job 11940105, `flags.sh`): with XLA's own functions and default flags the hard form differs from ICON
by more than 1e-9 in four of the 389 columns: `alt` "fog, saturated start" (start humidity = saturation; CAPE of the most unstable parcel 10 J/kg, indices 0.045 K),
`free_random` 018 (CAPE 19.8, CIN 30.7 J/kg) and 061 (LFC 425 m), `soundings` 28 (CAPE 3.4, CIN 78 J/kg of the COSMO variant); elsewhere by at most 3.8e-11 J/kg, 8.5e-14 K,
1.1e-11 m. The default form changes between the two sets of flags by less than 1e-9 in every output of every case, apart from ten LFC heights that are missing in
one of the two (largest buoyancy 1e-15 to 2e-14 K, CAPE below 1e-24 J/kg; job 11940453).
With bands a million times narrower than the default the smooth form differs from the hard one by less than 1e-9 on all random columns of `soundings` and `free_random`
(job 11940225); in `alt` two columns differ because ICON's choice rests on round-off (2.3 J/kg and CIN 43 J/kg in `random_20`; 0.045 K in the
saturated fog column), in `thresholds` and `smooth_bands` because columns sit on a tie by design.

### Tests of the smooth form
`tests/atmosphere/test_icon_cape_parcel_smooth.py`, table `icon_cape_parcel_smooth_gaps.json` (written by `port/smooth_gaps.py --write`):
hard limit = the bitwise test, which includes the band columns; recorded gaps per column, each width alone and all together, 1e-6 relative and 1e-12 absolute;
`check_grads` (first order, forward and reverse) per switch on its band columns, and the derivative must differ from the one with that width 0;
finite gradients and jit = eager (1e-12) for every routine on the six column cases other than `nonconverged`; the logic control above; closed forms of the
partial restart, partly chosen start levels (dry air, mean of the single ascents: two or three levels, an inversion that is strong, weak or absent; saturated air: the state on the
lowest level), a level that dries out, two equally warm levels, the level weights, the limits of temperatures; the converged adiabat against the implicit function theorem; outputs that do not
depend on the number used for a missing value (but SWISS12, where ICON adds a missing lifted index), and have no derivative where it stands.

## Evidence (stage A)

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cape_parcel/oracle_<job>.log`.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11932235 | d553ec43e2 | first build; stopped by the wet-bulb tie check: the runner had passed humidity and pressure to `calsnowlmt` in the wrong order | `RESULT ties: wet bulb = wbl gives np.float64(-999.0) ... -> FAILED`; `ORACLE_JOB_FAILED` |
| 11932313 | d285350a32 | order fixed, all cases | `RESULT ties: ... -> PROVEN`; the three control compares `BITWISE` |
| 11932350 | 324fa42e0c | final fixtures; wrote the seven banked files | `RESULT ties: all 14 designed ties visible in ICON's output`; `RESULT fixtures 7 cases written to .../cape_11932350/fix_oracle`; `RESULT compare .../fix_oracle vs .../fix_r8: BITWISE outside eps_literal`, `fix_cov: BITWISE`, `fix_chk: BITWISE`; its only failed gate is the missing bank |
| 11932442 | cf95e645b5 | verification of the committed files | `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE (442 arrays)`; `INFO regenerated fixtures equal the banked ones: BITWISE`; `RESULT uncovered: 74 entries in 12 routines`; `ORACLE_JOB_DONE` |
| 11932757 | d2c982afc4 | the same after the fixes of review round 1 | the same lines, and `RESULT r8 control: differs in ['eps_literal/out_asc_cape', 'eps_literal/out_asc_si'] -> AS DESIGNED, BITWISE elsewhere (262 arrays)`; `RESULT cal_cape_cin_mu, column [theta_e maximum at 900 hPa, last increase at the surface]: start level 18 of 18, cape_mu 174.43, cape_mu_cosmo 3918.18 J/kg`; `ORACLE_JOB_DONE` |
| 11932819 | d2c982afc4 | planted failures (`gates_11932819.log`): a bank without one trace, a replay without traces, one ulp in `out_cape_ml`, an extra difference in the r8 control, an r8 control without a difference; and the theta_e profile of the C13 column | `ACCEPTED BY MISTAKE: []`; `theta_e maximum below 3000 m at level 15` (900 hPa; ICON starts at level 18) |
| 11932860 | a943777c54 | the same after review round 2 (the harness as it is now) | `RESULT fixtures 7 cases written to .../cape_11932860/fix_oracle`; `RESULT compare <job tree>/.../banked vs .../replay_banked: BITWISE (442 arrays, all)`; `fix_cov: BITWISE`, `fix_chk: BITWISE`; the r8 line as above; `libm calls: ascent powx2;cal_cape_cin_mu logx1;...`; `ORACLE_JOB_DONE` |
| 11932865 | a943777c54 | planted failures again, with two more for the r8 control: the two arrays missing, and of another shape | `ACCEPTED BY MISTAKE: []` |
| 11932898 | dd0839887e | the same planted failures, the missing-array one isolated | `MISSING OR OF ANOTHER SHAPE eps_literal/out_asc_cape`, `.../out_asc_si`, `RESULT r8 control: differs in [] -> FAILED`; `ACCEPTED BY MISTAKE: []` |

- `-fdefault-real-8`: `RESULT r8 control: differs in ['eps_literal/out_asc_cape', 'eps_literal/out_asc_si'] -> AS
  DESIGNED, BITWISE elsewhere`. The control can therefore fail, and the default-kind literal of rule C5 is the only
  one the fixtures can feel.
- Coverage (`cov` build): `Lines executed:99.30% of 430`, `Taken at least once:82.77% of 412`,
  `RESULT uncovered: 74 entries in 12 routines` (list: `banked/uncovered.txt`).
- Both arms of the capping-inversion test (:3917) ran, 1420 and 660 times (gcov counts over both layouts, printed by the job); the 21-iteration stop ran on
  24 of the 85 moist levels traced in `nonconverged`; in the traced ascents of the other cases the loop needs at most
  8 iterations.

## Evidence (stage B)

Logs: same directory, `<name>_<job>.log`. x64, `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`, glibc hooks, jax 0.9.1.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11935782, 11935783 | d1e59f93d5 | first comparison, all seven cases | `4 cases, 324 arrays, 324 BITWISE, 0 differ`; `3 cases, 312 arrays, 312 BITWISE, 0 differ` |
| 11935830 | 41afbeca0c | the same with XLA's own exp, log, log10, pow | `3 cases, 220 arrays, 92 BITWISE, 128 differ` |
| 11937190 | b0ba150dd7 | the port as it is now | `RESULT port-vs-oracle (hard, libm=True): 7 cases, 636 arrays, 636 BITWISE, 0 differ` |
| 11937191 | b0ba150dd7 | columns outside the bank against the compiled library (job 11932860's build) | `RESULT fresh columns: 364 arrays, 364 BITWISE, 0 differ` |
| 11937192, 11937193, 11937194 | b0ba150dd7 | tests: bitwise; 31 mutants; closed forms, shapes, errors | `1 passed`; `32 passed`; `11 passed` |
| 11937195 | b0ba150dd7 | one broken operation per closed-form test (`unit_mutants.py`) | `RESULT unit mutants: 15 of 15 make their test fail` |
| 11935999 | 7d680e4d72 | the ten rule checks of the brief | `3 failed, 15524 passed, 4 skipped`: the missing `__physics_contract__` and `__param_spec__` (stage C) and `exner_potential_temperature` in two DCMIP files, which this branch does not touch |
| 11937318 | 3c03e98cc0 (base of the branch, origin/main of 2026-12-23) | `tests/test_no_formula_reimpl.py` | `1 failed, 28 passed`: `exner_potential_temperature`, the same five lines of the same two files |

- The 636 arrays: 22 outputs and 30 traces of six column cases (346 columns), 6 arrays of the 216 elemental points, each eager and under jit.
- The fresh columns: three other seeds of the two random recipes (744 columns), and 200 columns with a NaN pressure on the lowest level.
- XLA's own functions instead of glibc's (cases `soundings`, `free_random`, `functions`, the fixed XLA flags): no level number, no missing
  value and no iteration count changes; CAPE and CIN differ by at most 2.5e-11 J/kg, the indices by 5.7e-14 K, the snowfall limit by 3.7e-12 m.
  Stage B did not try XLA's default flags, and its sentence "to the last bits otherwise" was wrong for them; see "Round-off" below.

## Evidence (stage C)

Same directory; x64; "fixed flags" = `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`; glibc hooks only where said. "final" = the code at the end of stage C;
stage D changed code, bank, table and tests, and repeated all of it: next section.

| job | commit | what it did | decisive log lines |
|---|---|---|---|
| 11937668 | 36047c4a35 | how far ICON's stop of the iteration is from the solution | at most 2.3e-4 K; converged form: CAPE +-0.033 J/kg |
| 11937783, 11937898, 11938037 | 39ba665066, b5248a4d6e, f0e204c6f6 | oracle with the two new cases, r8/cov/chk controls | `compare banked vs replay_banked: BITWISE`; the seven older files byte for byte |
| 11938215, 11938245 | 306c117ce8 | hard form under default XLA flags, `soundings` column 5 | start level: port buoyancy 2.6e-14, no LFC, CAPE 6.2e-14; with `--xla_cpu_max_isa=SSE4_2` alone 0.0 and ICON's CAPE |
| 11938286 | 17bb2d0cba | bands a million times narrower | `soundings`, `free_random`: at most 2.3e-12; `alt` random_20: CAPE 2.3, CIN 43 J/kg |
| 11938289 | 17bb2d0cba | error of the finite difference against its step | 25 hPa layer: 1.8e-2, 1.8e-3, 1.8e-4, 1.8e-5, 2.2e-6 for 1e-6 to 1e-10 |
| 11938870, 11938951 | 82cc6da9b1, 4293d3319d | codex votes D and E | `VOTES: D1 A, ... D10 A`; `VOTES: E1 A, E2 A, E3 A` |
| 11938950 | 4293d3319d | final oracle run, nine cases | `RESULT ties: all 14 designed ties visible`; `RESULT r8 control: ... AS DESIGNED, BITWISE elsewhere (314 arrays)`; cov, chk and the bank `BITWISE`; `RESULT uncovered: 74 entries in 12 routines`; `ORACLE_JOB_DONE` |
| 11938954 | db9a305aa5 | final gap table | `smooth_gaps.py --write`, EXIT=0 |
| 11938980 | 47184f0400 | final: hard form against the bank, fixed flags, glibc | `RESULT port-vs-oracle (hard, libm=True): 9 cases, 752 arrays, 752 BITWISE, 0 differ` |
| 11938981, 11938983 | 47184f0400 | final: the same as shipped (default flags, XLA's functions); outputs of both forms under both sets of flags | `752 arrays, 300 BITWISE, 452 differ`; sizes under "Round-off" |
| 11938982 | 47184f0400 | final: columns outside the bank against the compiled library | `RESULT fresh columns: 364 arrays, 364 BITWISE, 0 differ` |
| 11938991 | 47184f0400 | final: planted mutants of the hard form | `RESULT mutants: 31 of 31 noticed; survived []` |
| 11938992 | 47184f0400 | final: bands a million times narrower | as job 11938286 |
| 11938984 | 47184f0400 | final: `test_icon_cape_parcel_oracle.py` | `52 passed` |
| 11938985, 11938986, 11938987 | 47184f0400 | final: `test_icon_cape_parcel_smooth.py` in three parts | `9 passed`, `23 passed`, `20 passed` (52 tests) |
| 11938988, 11938989 | 47184f0400 | final: one broken operation per closed-form or smooth test | `RESULT unit mutants: 2 of 2`, `30 of 30 make their test fail` |
| 11938990 | 47184f0400 | final: the ten rule checks of the brief | `1 failed, 15528 passed, 4 skipped`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red on the base too (job 11937318) |
| 11938993 | 47184f0400 | final: both test files with numpy's AVX-512 loops off | `INDICATOR ... = 0.350248`; `104 passed` |
| 11939573-11939583 | 5aae777a1d | the same set again on the commit with the final docstring (no code change since 47184f0400) | `752 BITWISE, 0 differ`; `364 BITWISE`; `52 passed`; `9`, `23`, `20 passed`; `2 of 2`, `30 of 30`; `1 failed, 15528 passed, 4 skipped` (the same one) |

- 752 arrays: the 636 of stage B, 104 of `smooth_bands` (52 outputs and traces, eager and under jit), 12 of `function_bands`.
- NOT MEASURED: float32, GPU. Memory of the derivative of the COSMO variant grows with the square of the number of levels (one ascent per start level); the level step is checkpointed (vote C15).

## Evidence (stage D)

Same directory and settings. All rows are on `2a4e7cd615` unless another commit is given: the code, tests, bank and table as they are now; later commits change
the module's docstring and this file only, since `37e99f265b` this file only.

| job | what it did | decisive log lines |
|---|---|---|
| 11940209 | hard form against the bank, fixed flags, glibc | `RESULT port-vs-oracle (hard, libm=True): 9 cases, 752 arrays, 752 BITWISE, 0 differ` |
| 11940210 | the same as shipped (default flags, XLA's functions) | `752 arrays, 300 BITWISE, 452 differ`; sizes in the next row |
| 11940212 | both forms under both sets of flags, and the hard form as shipped against ICON | `out_shipped.npz columns beyond 1e-9: 4`; default form: ten LFC heights `missing in one only`, no other output moves by 1e-9 |
| 11940211 | columns outside the bank against the compiled library | `RESULT fresh columns: 364 arrays, 364 BITWISE, 0 differ` |
| 11940224 | planted mutants of the hard form | `RESULT mutants: 31 of 31 noticed; survived []` |
| 11940226 | gap table written again | `GAPS_SAME_BYTES` as the committed one |
| 11940225 | bands a million times narrower | `soundings`, `free_random`: at most 2.3e-12 |
| 11940227 | continuity of the default: 381 columns moved along two random lines in their inputs, the six sharpest of 1500 steps bisected 26 times (to about 1e-11 of the line); a step at which an output becomes missing is left out | 190 lines `largest jumps`, the largest `1.65e-04` (CIN, J/kg): no jump in any of the 19 outputs |
| 11940452 (`7162910e2e`) | the same for the hard form | jumps in each of the 19 outputs, for example `7.25e+03` (CAPE, J/kg), `1.95e+01` (Showalter index, K) |
| 11940213 | `test_icon_cape_parcel_oracle.py` | `52 passed` |
| 11940214, 11940215, 11940216 | `test_icon_cape_parcel_smooth.py` in three parts | `9 passed`, `25 passed`, `31 passed` (65 tests) |
| 11940217, 11940218 | one broken operation per closed-form or smooth test | `RESULT unit mutants: 2 of 2`, `40 of 40 make their test fail` |
| 11940219 | the ten rule checks of the brief | `1 failed, 15528 passed, 4 skipped`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red on the base too (job 11937318) |
| 11940220 | CI's lint selection; public surface, layout, imports, parameter collector | `RUFF_EXIT=0`; `3 failed, 3714 passed, 3207 skipped`: three tests of `test_param_collector.py`, from the branch's old base, green on main since fce314a316 (job 11937782) |
| 11940221 | both test files with numpy's AVX-512 loops off | `INDICATOR ... = 0.350248`; `117 passed` |
| 11940222 | the same with XLA's code for processors without AVX-512 (`--xla_cpu_max_isa=AVX2`) | `INDICATOR ... = 0.350248`; `117 passed` |
| 11940223 | oracle built again, committed bank replayed | `RESULT compare ... banked vs ... replay_banked: BITWISE (524 arrays, all)`; `RESULT uncovered: 74 entries in 12 routines`; `ORACLE_JOB_DONE` |
| 11940873, 11940875, 11940877 to 11940884 (`37e99f265b`) | comparison, fresh columns, both test files, broken operations, rule checks and lint again on the final docstring | the same counts as above: `752 BITWISE`, `364 BITWISE`, `52 passed`, `9`, `25`, `31 passed`, `2 of 2`, `40 of 40`, `1 failed, 15528 passed`, `RUFF_EXIT=0` |
| 11939956 (`fd1f5680a1`) | oracle with the four new columns; wrote `smooth_bands.npz` | `case smooth_bands: 43 columns x 18 levels, one block with guards == single columns == traced build: BITWISE`; the other eight files byte for byte |
| 11940453 (`7162910e2e`) | sizes quoted in the texts, measured again (first in 11939905, 11940099, 11940242): start levels of `alt` random_20 and the 500 hPa crossing; the ten LFC heights; a second inversion above a partial restart | `319.597` and `317.294 J/kg`; `RESULT 10 heights`; `default, CAPE CIN LFC [175.0, 137.9, 3000]` |

## UNCOVERED

Measured by gcov (`banked/uncovered.txt`). Three executable lines never ran:
- `cal_cape_cin` :2813-2814, the ELSE of `IF (k_ml < nlev)`: the lowest level always satisfies
  `prs(nlev) > prs(nlev) - 5000`, so it is unreachable for `kmoist <= nlev` and any pressure below about 7e19 Pa.
  The port has this branch; it equals the compiled library on 200 columns with a NaN pressure on the lowest level (job 11936370).
- `cal_cloudtop` :3428, `lzacc = .FALSE.` when the optional argument `lacc` is absent (no arithmetic).

71 branch outcomes were never taken. 67 sit on the `SUBROUTINE` statements (gfortran's entry code for assumed-shape
arguments: a stride of 0, an absent optional array). The other four: the two tests that guard the lines above
(:2808, :3425); the end of the loop :2778 over the mixed layer, which every column leaves through `EXIT` before
`kmoist` (it would need a surface layer of 50 hPa reaching the top level used); and the argument passing of the call
at :2824.

Reached by no fixture, and not visible in the list above:
- `#ifdef __SX__` (:3763-3824), the NEC vector form of the moist ascent: not compiled (vote Q9).
- `cal_cape_cin` with only one or two of `cape_3km, lcl_ml, lfc_ml`: ICON never calls it so. With exactly one of
  `lcl_ml, lfc_ml` present the routine would write to the absent one (:2830-2849).
- Ties not built: wet-bulb temperature = wbl above the lowest level (the interpolation is continuous there, both arms
  give the same height), buoyancy exactly 0 between two buoyant levels (adds 0 to CAPE, no effect), `cc_comp*|cin_help| = cape`,
  `|cape| = 1e-8`, equal theta_e on two levels, equal CAPE from two start levels, `|thetae1-thp|` exactly `eps`,
  `dz_layer = 1e-20`. Both arms of each of these tests run.
- NaN and infinite inputs: ICON defines no handling, none are banked (vote Q6). The NaN of rule C7 arises inside
  the ascent from finite inputs.
- OpenACC and OpenMP lines: not compiled.

## Votes (Claude / GLM / codex; majority wins)

Prompt `voteA_questions.md`, answers `voteA_codex.out` (job 11932099) and `voteA_glm.txt` in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cape_parcel/`.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | sha-checked spans in a module with the real constants modules (A) / whole file against 40 stubs (B) | A | A | A | A |
| Q2 | conventions of the finished `nwp_pmsl` harness (A) / other (B) | A | A | A | A |
| Q3 | five cases as listed (A) / fewer (B) / these plus: a column whose last theta_e increase is away from the maximum, all flag combinations of `vert_integral_vec_1d`, ICON's separate `kmoist` for `cal_cape_cin_mu` (C) | A | C | C | C |
| Q4 | extra build with a per-level trace of `ascent`, banked (A) / none (B) | A | A | A | A |
| Q5 | `eps_literal` case, `r8` must differ there and only there (A) / document only (B) | A | A | A | A |
| Q6 | no NaN inputs, operand order from the object code (A) / NaN probe case (B) | A | A | A | A |
| Q7 | non-converging Newton loop as its own case with whitelisted non-finite outputs (A) / UNCOVERED (B) | A | A | A | A |
| Q8 | `cal_cape_cin` in the two forms ICON's callers use (A) / full form only (B) | A | A | A | A |
| Q9 | `__SX__` form not compiled, UNCOVERED (A) / extra build that must be bitwise equal (B) | A | B | A | A |
| Q10 | one block with NaN guard columns and every column alone (A) / plain block (B) | A | A | A | A |
| Q11 | ties only where ICON's output shows the arm (A) / none (B) | A | A | A | A |
| Q12 | `esat_water`: port with the repo helper `tetens_vapor_pressure` plus ICON's guard (A) / replaced by `legoesm.thermo` (B) | A | A | A | A |
| Q13 | the tie check needs a relative difference above 1e-6 in the named outputs (A) / any bitwise difference (B) | A | A | A | A |
| Q14 | traces for three ascents: mixed layer, most unstable, direct call (A) / for all (B) | A | A | A | A |
| Q15 | one wind profile for all `thresholds` columns, the `hhlr` = 8000 m tie in `eps_literal` (A) / other (B) | A | A | A | A |
| Q16 | extra gates: `nonconverged` must reach 21 iterations, `fqvs` and `fthetae` must not depend on the coefficient set (A) / none (B) | A | A | A | A |
| Q17 | stage B compares `nonconverged` by NaN positions and bitwise elsewhere (A) / NaN bytes too (B) | A | A | A | A |

Q13-Q17 were asked with the review of the harness (codex job 11932517, GLM answer `reviewA1_glm.txt`).

Findings taken from the voters (stage A): codex — `asi` is written only on a 500 hPa crossing, so its preset must be stated
(done above); iteration counts only on moist levels; `INTENT(OUT)` guards are compiler behaviour (stated above).
GLM — the `r8` rule needs an explicit exemption for `eps_literal` (it has one, and it is asserted).

Stage B: prompt `voteB_questions.md`, answers `voteB_codex.out` (job 11935552) and `voteB_glm.txt` (queue request
`nwp_cape_parcel_voteB_1`). The questions were sent before the code was compared; the code follows the results.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | one module `atmosphere/physics/icon_cape_parcel.py` next to `icon_pmsl.py` (A) / `tools/diagnostics` (B) | A | A | A | A |
| B2 | function names as in the table above (A) / other (B) | A | A | A | A |
| B3 | level numbers 0-based, "not found" -1, static `kmoist`, out of range raises (A) / 1-based (B) / other (C) | A | A | A | A |
| B4 | missing values: ICON's numbers, exported as constants (A) / NaN (B) | A | A | A | A |
| B5 | Newton loop: fixed count of 21 with a "done" mask, reverse-differentiable (A) / `while_loop` (B) | A | A | A | A |
| B6 | config: `itype_satpres`, `z_limit_m`, `wbl_C`; ICON's PARAMETERs as module constants (A) / as arguments (B) / all in the config (C) | A | A | A | A |
| B7 | optional outputs always returned (A) / flags (B) | A | A | A | A |
| B8 | the ELSE of `IF (k_ml < nlev)`: not ported (A) / ported (B) | A, then B | A | B | B |
| B8a | `ellev` and the local `si`, which ICON never reads: not ported (A) / ported (B) | A | A | not named | A |
| B9 | block-wide early exit of the mixed-layer loop: test every level, as ICON's OpenACC build (A) / emulate (B) | A | A | A | A |
| B10 | theta_e above `z_limit`: -inf (A) / `-finfo.max` (B) | A | A | B | A |
| B11 | coefficient pairs in the module, the formula from `icon_switches` (A) / other (B) | A | A | A | A |
| B12 | Bolton Eq. 15 written in the module (A) / other (B) | A | A | A | A |
| B13 | compare outputs and per-level traces, eager and jit (A) / outputs only (B) | A | A | A | A |
| B14 | one mutant per routine or more, the test names what must move (A) / one mutant (B) | A | A | A | A |

B8: the question argued with equal CAPE and CIN for a NaN pressure on the lowest level and did not say that the LCL differs, which codex found
(ICON then finds one, a port that divides 0 by 0 does not). Claude changed its vote; GLM had voted on the incomplete premise. codex's B gave a
reason for the ELSE only, so the two unread variables are listed apart as B8a.

Stage C: prompt `voteC_questions.md`, answers `voteC_codex.out` (job 11937701) and `voteC_glm.txt` (queue request `nwp_cape_parcel_voteC_1`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | a level is an integer in the hard form, an array of level weights in the smooth one (A) / straight-through (B) | A | A | A | A |
| C2 | the four house widths (0.1 K; 0.01; 0.01; 1e-9 kg/kg) plus `pressure_rel_width` 0.01 of the pressure ICON names (A) / pressures on |a|+|b| (B) / 100 Pa for all (C) | A | A | A | A |
| C3 | LCL: weight from 98 to 100 % relative humidity, blend of dry and moist ascent, mean theta_e (A) / other (B) | A | A | A | A |
| C4 | Newton stop: `newton_rel_width` 10, converged (A) / 0.01, ICON on 99.3 % of the levels but a slope of order 1 K/K instead of 0.4 in the band (B) / 1 (C). Measured before the vote, job 11937668: ICON's stop leaves up to 2.3e-4 K | A | A | A | A |
| C5 | CAPE, CIN, LFC, restart: ICON's "b <= 0 below" dropped in the smooth form (A) / kept as a weight (B) | A, then B | A | B | B |
| C6 | start level that depends on state: one ascent from the mean start parcel (A) / one ascent per candidate, outcomes averaged (B) / hard (C) | A | A | B | A |
| C7 | COSMO maximum: from the top down, a larger CAPE replaces the best with a C1 weight (A) / softmax (B) | A | A | A | A |
| C8 | missing values stay hard (A) / blended (B) | A | A | A | A |
| C9 | nearest level: the pair weighted near its middle (A) / interpolation (B) | A | A | A | A |
| C10 | limits of temperatures: C1 over 0.1 K (A) / 1 % for all (B) | A | A | A | A |
| C11 | snowfall limit: weights, excess over `wbl` as C1 positive part (A) / other (B) | A | A | B | A |
| C12 | `k_lcl`, `k_lfc` integer labels plus `z_lcl`, `z_lfc` (A) / fractional level numbers (B) | A | A | A | A |
| C13 | calm wind: `safe_sqrt` (A) / other (B) | A | A | A | A |
| C14 | `esat_water` guard is not a switch, dew point has a ramp (A) / other (B) | A | A | A | A |
| C15 | memory: `jax.checkpoint` on the level step (A) / nothing (B) / also `lax.map` over the start levels (C) | A | A | C | A |
| C16 | band columns from the compiled ICON, two per switch (A) / from the port (B) | A | A | A | A |
| C17 | `hhl_ref` of the wrong length raises (A) / no check (B) | A | A | A | A |
| C18 | a NaN buoyancy is ignored as in ICON (A) / surfaces (B) | A | A | A | A |
| C19 | nothing tunable in the parameter spec (A) / `z_limit_m`, `wbl_C` as tier 2 (B) | A | A | A | A |
| C20 | tolerances: gap table 1e-6 relative, 1e-12 absolute; jit = eager 1e-12; `check_grads` first order, 1e-6, 1e-4 where the output is a sum over levels, step per switch inside its band (A) / other (B) | A | A | A | A |

C5: codex found that a restart in its band can recur on the next buoyant levels. It does: without the weight the closed form of the partial restart
fails (`test_partial_restart_above_an_inversion`, planted failure in job 11938989). The weight is in; the first LFC does not need it, a partly buoyant level
below must leave the rest to the next one. C6: codex's objection (a mixed parcel exists on no level) is in the switch table. C7: GLM asked to scale the
replacement weight instead of the CAPE by the 300 hPa weight; the levels inside that band are the first ones searched, where the best so far is 0 and both
are the same. C11: codex's B is what the code does; the question had the sign of the step reversed, and no upper neighbour is warm where a level has weight, except on the
first level searched, where ICON extrapolates and the port does too.

Stage C, second vote after the first runs: prompt `voteD_questions.md`, answers `voteD_codex.out` (job 11938870), `voteD_glm.txt` (queue request `nwp_cape_parcel_voteD_1`);
supplement `voteE_questions.md`, `voteE_codex.out` (job 11938951), `voteE_glm.txt` (`nwp_cape_parcel_voteE_1`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | first LFC: ask "none found yet" in both forms (A) / keep ICON's literal sign test, which XLA's default flags break (B) | A | A | A | A |
| D2 | hard form under default flags, four columns where ICON's choice rests on round-off: record (A) / add an epsilon (B) | A | A | A | A |
| D3 | the share that restarts refers to the part that has an LFC (A) / other (B) | A | A | A | A |
| D4 | `check_grads` per switch: eps 1e-9, atol 1e-6, rtol 1e-4 (A) / eps 1e-10 (B). Measured before the vote, job 11938289: the error falls with eps, 1.8e-2 at 1e-6 to 1.8e-5 at 1e-9. Replaces the 1e-6 of C20 | A | A | A | A |
| D5 | `check_grads` of the elemental functions: eps 1e-6, atol = rtol = 1e-6; eps 1e-5, atol 1e-6, rtol 1e-6 (log of `esat_water`, vertical integral) and 1e-5 (theta_e) (A) / other (B) | A | A | A | A |
| D6 | a band must matter: recorded gap > 1e-6, derivative different from that with the width 0 by > 1e-6 relative for the level switches and > 1e-3 for the elemental ones (A) / other (B) | A | A | A | A |
| D7 | logic control: bands a million times narrower, random columns of `soundings` and `free_random`, 1e-9 (A) / other (B) | A | A | A | A |
| D8 | closed forms: residual of the adiabat 1e-10 K, its derivative 1e-8, partial restart and start level 1e-9, dry CAPE and CIN 1e-11 to 1e-12, theta_e of the hard ascent 0.03 K, jit = eager 1e-12 relative and 1e-14 of the scaled output (A) / other (B) | A | A | A | A |
| D9 | `_T_IDLE` = 150 K (A) / other (B) | A | A | A | A |
| D10 | missing in one form only: separate key `flag` of the gap table; `k_lcl`, `k_lfc` = highest level with a positive weight; seed 32 of `smooth_bands` (A) / other (B) | A | A | A | A |
| E1 | band columns of "buoyancy > 0" with buoyant air directly above the level (A) / other (B) | A | A | A | A |
| E2 | tolerances of the closed forms not named in D8: 1e-14 vertical integral and humidity of the hard ascent; 1e-12 elemental functions, one level, batch shapes; 100 m snowfall limit against a constant lapse rate; limits of temperatures 1e-12 K, slope 1e-9, `check_grads` eps 1e-5 with JAX's tolerances; weights 0.4 and 0.6 (A) / other (B) | A | A | A | A |
| E3 | tests once with numpy's AVX-512 loops off, a failure is repaired (A) / other (B) | A | A | A | A |

D6, codex: the exception for the derivative that is NaN in the hard form (snowfall limit, 0 / 0 on the top level searched) is written in the test. E2, codex: the absolute
tolerances of the limits of temperatures now stand alone (`rtol=0`).

Stage D, votes of review round D1: questions F with the review requests (`voteF_questions.md`; codex job 11939913, GLM request `nwp_cape_parcel_reviewD1b_1`), questions G on
the findings (`voteG_questions.md`; codex job 11939940, `voteG_codex.out`; GLM `nwp_cape_parcel_voteG_1`, `voteG_glm.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | test of the missing values: every number above -400 (A) / other (B) | A | B | B | B, settled by G7 |
| F2 | guards against an empty check: more than 40 moist levels, exactly one partly saturated level (A) / other (B) | A | A | A | A |
| F3 | absolute 1e-9 beside the relative 1e-9 for the partly chosen start level; numpy's default 1e-7 for the hand-written level weights (A) / other (B) | A | A | A | A |
| F4 | seeds: `soundings` 2026, `alt` 7, `thresholds` 31, `smooth_bands` 32, `free_random` 77, `nonconverged` 5, `eps_literal` 6, `functions` 11; fresh columns 101, 202, 303 (A) / other (B) | A | A | A | A |
| F5 | a NaN of the derivative without the band is accepted for the two wet-bulb switches only (A) / other (B) | A | A | A | A |
| F6 | the continuity probe stays a measurement (A) / becomes a test (B) | A | A | A | A |
| G1 | partly chosen start level: the part without an LFC (or not yet saturated) is what has started minus what has one; the state at a level is that of the parts present there (A) / other (B) | A | A | A | A |
| G2 | the inversion test compares the CIN above the LFC of the part that has an LFC with the CAPE of the same part; CIN = mean over the part that has an LFC (A) / keep and document (B) | A | A | A | A |
| G3 | start levels with different CAPE below the inversion are judged together: document (A) / one ascent per start level (B) | A | A | A | A |
| G4 | snowfall limit, first level searched and the one above it both warm: ICON's extrapolation in both forms, infinite for equal temperatures, documented (A) / the level's own height (B) / document only (C) | A | A | B | A |
| G5 | SWISS dew point of a level without humidity: the formula's limit 35.86 K, so that no weight is dropped (A) / keep the jump (B) | A | A | A | A, see H1 |
| G6 | the limits T >= T_dew and T_dew >= 57 K: helper `_lcl_temperature`, recorded gap (1e-6 relative) and `check_grads` (`atol = rtol = 1e-6`) there (A) / new columns of the compiled ICON (B) | A | A | A | A |
| G7 | test of the missing values: other flag numbers in the module, every other number identical (1e-12 relative), derivative exactly 0 where the CIN is missing (A) / physical bounds (B) / both (C) | A | A | A | A |
| G8 | derivative witness: norm finite and > 0; elemental gaps > 1e-6; snowfall limit with `rtol=0`; humidity along the ascent 1e-14 for the default too (A) / other (B) | A | A | A | A |
| G9 | closed forms: three start levels (weights 0.4, 0.3, 0.3), an inversion between the two thresholds of G2 (weights 0.4, 0.6), relative and absolute 1e-9; a saturated start, 1e-12 (A) / other (B) | A | A | A | A |

Votes of round D2: H with the review requests (`voteH_questions.md`; codex job 11940121, GLM `nwp_cape_parcel_reviewD2b_1`), I on a finding (`voteI_questions.md`; codex job 11940207, GLM `nwp_cape_parcel_voteI_1`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| H1 | SWISS dew point: the bare limit still jumps by about 100 K between a humidity of 1e-13 and 0, because it is reached like 1/ln(q); the ramp of the other dew point instead (A) / the bare limit (B) | A | A | A | A |
| H2 | `check_grads` of the LCL temperature with eps 1e-7 (A) / other (B) | A | A | A | A |
| H3 | bounds of the tests of a level that dries out (1e-6 K, 1 K) and of two equally warm levels (-Inf; the level's own height exactly) (A) / other (B) | A | A | A | A |
| H4 | -5000 and -7000 as the other flags (A) / other (B) | A | A | A | A |
| I1 | a second inversion above a partial restart acts on the mean of the two searches: document (A) / carry four more numbers (B) | A | A | B | A |
| I2 | start humidity 1.05 times saturation, 80 bisection steps, an infinite derivative fails the derivative tests (A) / other (B) | A | A | A | A |

I1, codex: the bias stays when the second inversion is far outside its band, and four numbers are justified. Majority: it needs a first inversion inside the band, up to about 2 % above ICON's threshold; the size in codex's column is
175 against 150 J/kg, where ICON gives 200 or 100 on the two sides of that threshold (job 11940242).

G4, codex: infinities and undefined derivatives do not belong in the smooth default. They appear only where the wet bulb at 8 km is above 1.3 C and equal on two levels, and the height there is
ICON's own extrapolation; a finite number would hide that. codex's comments on G1 (first guess of the iteration weighted the same way), G2 (losses counted with the share that had an LFC on the level
below) and G8 (infinite derivatives) are in the code.

## Review record (stage A)

Round 1, commit `cf95e645b5`. codex (job 11932517, `reviewA1_codex.out`): **FIX**, nine findings, all checked and all
accepted; none changes a banked number:
1. The bank comparison took the trace keys from the bank only, so a bank without traces passed -> both files must
   hold the same arrays.
2. The non-finite whitelist let every trace of `nonconverged` through -> it now names the traces (`tp`, `buo`).
3. The r8 control accepted any difference inside `eps_literal` -> exactly the two arrays that must differ.
4. A failing `gcov` was masked and missing branch data went unnoticed -> both fail the job.
5. Wrong line cited for the preset of the Showalter index -> `:3166`, `:3219`.
6. The text listed a wet-bulb tie above the lowest level among the fixtures; there is none -> listed as not built.
7. Rule C11 said the operand order matters only for NaN; it also decides the sign of a zero -> corrected.
8. The numbers of rule C13 were in no log -> the oracle job prints them.
9. Rule C14: 3000 m not found gives CAPE up to 3 km = 0, not a missing value -> corrected.
The fixed gates were tried on planted failures (job 11932819, Evidence table).

Round 2, commit `9775837ef9`. codex (job 11932833, `reviewA2_codex.out`): **FIX**. Eight of the nine fixes confirmed, no
regression; five points left, all accepted, none changes a banked number:
1. The r8 control counted a MISSING array as the designed difference -> missing arrays and arrays of another shape or
   dtype always fail (planted failures of jobs 11932865 and 11932898).
2. "Each case" runs in two layouts: true for the column cases, not for `functions` -> reworded.
3. Rule C2 left out `lcomp` -> added.
4. The list of libm calls (rule C10) was in no log -> the job prints it.
5. The counts of the two arms of the capping-inversion test were in no log -> the job prints them.

Round 3, commit `dd0839887e`. codex (job 11932882, `reviewA3_codex.out`): **SHIP**. All five points fixed, no regression,
no false statement found in the sections Evidence, Review record and HANDOFF. One non-blocking remark: the planted
failure "two arrays missing" of job 11932865 also lacked the traces, so it did not isolate the missing arrays -> repeated
with a replay that has no traces (job 11932898, refused as well).

GLM, commit `87137a780d` (harness of `a943777c54`; request `reviewA1_glm_request.md`, answer `reviewA1_glm.txt`): **SHIP**, with
four risks and two nits, each measured (`glm_findings_check.log`):
1. The 21-iteration gate is skipped when there is no trace: true for the control replays by design; the mode that writes
   fixtures and the replay of the bank always get the traced library. No change.
2. "The start-level check may read unvisited levels as visited": refuted. In the column with the start level at 700 hPa,
   `tr_mu_icount` is -1 on the six levels below it and the start level reads 12.
3. "`esat_water(NaN)` is NaN": refuted. ICON tests `temp > c4les + 1e-6` first; in `nonconverged`, `qvp` is exactly 0 on all 24 traced levels
   where `tp` is NaN, after 21 iterations.
4. Rule C8 left out the missing value of CIN and the `k < nlev` guard of `asi`: accepted, added.
5. An int64 level index would be misread: refuted, `ptr()` refuses any type but float64 and int32.
6. Three functions were not in the text it was sent (codex read them in the repository).

Result: codex SHIP and GLM SHIP on the same harness and fixtures; the commits after `a943777c54` change this file only.

## Review record (stage B)

Round 1, commit `7d680e4d72`. codex (job 11936004, `reviewB1_codex.out`): **FIX**, eight findings.
1. "The mixed-layer search ignores ICON's early exit" (pressure that does not increase downward): known, voted (B9), rule C18. The docstring now
   states that pressure increases downward. No code change.
2. A column of one level crashed (maximum over an empty axis), ICON skips those loops: accepted, fixed, test `test_single_level_column`.
3. Gradient: the interpolation of the snowfall limit divides before the missing value is selected; the Newton update likewise: for stage C (HANDOFF).
4. Gradient: `sqrt(u**2 + v**2)` at calm wind: for stage C (HANDOFF).
5. "The configuration cannot be traced": refuted as a defect; the configuration is static in every ICON port, and the two real settings can be
   traced with `_replace` inside the loss as long as `itype_satpres` stays a Python integer.
6. A mutant would count as noticed if the unchanged port already differed: accepted, `--mutants` now requires the unchanged port to be bitwise.
7. The LCL assertion compared a value with itself: accepted, it now compares with the dry adiabat.
8. Wording (glibc and XLA flags, start level, 300 hPa, the direction of the inversion factor): accepted.

GLM, same commit (request `reviewB1_glm_request.md`, answer `reviewB1_glm.txt`): **FIX**, one bug, risks for stage C, two nits; "all match" for the
other operations of the twelve routines.
1. Bug: "the snowfall search starts on the wrong level if no reference half level is below 8000 m". Refuted: the text GLM was sent lacked line :240,
   `if( ktopmin>nlev+1 ) ktopmin = 2`, which is the port's default. In `free_random` all reference half levels are at 9000 m, ICON finds a limit in
   103 of 200 columns and the port equals it; the change GLM proposed is now the mutant `snow_top_none`, which fails.
2. Gradients (calm wind, equal wet-bulb temperatures on two levels, memory of the ascents of all start levels, -inf in a softmax, ties of MAX, no
   gradient through chosen levels): for stage C (HANDOFF).
3. Nit: operand order of the MAX in the wet-bulb formula. Refuted, it is the order of the object code (C11); the docstring now says so.
4. Nit: the lowest temperature of `icon_esat_water` depends on the coefficient set: accepted.

Round 2, commit `ff971faf33`. codex (job 11937162, `reviewB2_codex.out`): **FIX**, no regression and no arithmetic finding, four points, all accepted:
the audit table credited mutants with things they do not test (table corrected, four mutants added, job 11937183: `4 of 4 noticed`); the account of
vote B8 and the word "unreachable"; provenance of two statements; the missing index of a one-level column is what ICON's callers preset.

Round 3, commit `8bf97beb85`. codex (job 11937310, `reviewB3_codex.out`): **FIX**, "no forward arithmetic regression found", two points on
HANDOFF: the second missing value (-999, snowfall limit) was not named; "red on main" had no log (now job 11937318). Both corrected.
Round 4, commit `175f126275`. codex (job 11937345, `reviewB4_codex.out`): **SHIP**.

GLM round 2, port of commit `b0ba150dd7` (request `reviewB2_glm_request.md`, answer `reviewB2_glm.txt`): **SHIP**. It withdraws its bug, confirms the
rewritten level searches for every number of levels and every `kmoist`, and leaves one risk and one nit for stage C, both in HANDOFF: mask before
dividing, and no check of the length of `hhl_ref`.

Result: codex SHIP and GLM SHIP on the same port, comparison and tests (`b0ba150dd7`); every commit after it changes this file only.

## Review record (stage D)

The stage D author had not written the code. Before the first round the full set was run on `baa6c7aa32` (jobs 11939654-11939664, all as in "Evidence (stage C)"), and the reading of the texts against the
gap table found four sizes too small (500 hPa crossing 7.9 K, cloud cover 8.9 km, saturation 385 J/kg in `nonconverged`, CIN 30 J/kg of the largest CAPE; jobs 11939886, 11939905): corrected in `fb694ef13f`.

Round D1, commit `fb694ef13f`. codex (job 11939913, `reviewD1_codex.out`): **FIX**. GLM (requests `nwp_cape_parcel_reviewD1a_1` ascent, `..._reviewD1b_1` other routines, texts, tests; answers `reviewD1a_glm.txt`,
`reviewD1b_glm.txt`): **FIX** twice.
1. codex, bug: with three partly chosen start levels more of the parcel had an LFC than had started (LFC 1480 m instead of 1600 m); the same for the LCL. Confirmed, fixed (vote G1). Looking for the same mistake in
   the CIN showed that the inversion test mixed the parts with and without an LFC: fixed (vote G2). The hard form stays bitwise (job 11939967).
2. codex, bug: snowfall limit with two equally warm levels at the top of the search gave a plausible wrong height. Confirmed, now ICON's value (vote G4).
3. codex, risk: near the middle between two levels a SWISS index jumped where one level lost its last humidity. Confirmed, fixed (votes G5, H1); four band columns from the compiled ICON (job 11939956).
4. codex and GLM, risk: the limits T >= T_dew and T_dew >= 57 K had no gap and gradient test of their own. Confirmed, added (vote G6).
5. codex, risk: the derivative witness accepted an infinite ratio; both: the test of the missing values would pass a blend. Confirmed, replaced (votes G7, G8).
6. codex, risk: sizes without a log line (ten LFC heights, start levels of `alt` random_20). Now jobs 11940099 and 11939905.
7. GLM, bug: "the gap tests overwrite their own table". Refuted: the fixture appends a temporary file name (`tests/atmosphere/conftest.py`); withdrawn by GLM in vote G.
8. GLM, bug: a pressure that rises again above the 50 hPa layer. Refuted: ICON leaves the loop only when ALL columns of the block have left the layer, and not at all in its OpenACC build, which the port follows (rule C18, vote B9).
9. GLM, risk: the iteration's stop weight never reaches 1 at the default. By design (vote C4): the comment at the width now says so. GLM, risk: `ellev` is not ported: ICON never reads it.
10. Both, nits: "on one side" (limiters: both sides), "nothing existing was changed", 0.18 for 0.184, 43 J/kg with all widths, tolerance of the snowfall test, `_routine` falling through. Corrected.

Round D2, commit `4538744a60`. GLM (requests `nwp_cape_parcel_reviewD2a_1`, `..._reviewD2b_1`; answers `reviewD2a_glm.txt`, `reviewD2b_glm.txt`): **SHIP** twice. codex (job 11940121, `reviewD2_codex.out`): **FIX**.
1. codex, bug: a second inversion above a partial restart takes CAPE from the part that has already restarted. True (175 instead of 150 J/kg in its column); documented by vote I1.
2. codex and GLM, risk: "mean of the single ascents" is exact only for one and the same dry parcel. Texts corrected.
3. codex, risk: an infinite derivative of the form without the band passed the derivative tests. Now it fails them. Settings not named in a vote: vote I2.
4. codex, nits: old job numbers, one width named "same", the condition for a missing SWISS index. Corrected.
5. GLM, risk: `k_3km < 0` would be wrong for level weights. Refuted: heights are fixed fields, `_nearest_level` returns an integer there (no `sw` argument). Now named in the list of missing values.
6. GLM, risk: the idle iteration rests on `thp` = 0. Comment added. GLM, nits: -999 is a flag too (added); a layer of thickness 0 (rule C8 has it); `mean` and `rescale` together (the bank has all eight flag combinations).

Round D3, commit `7162910e2e`; only texts and test assertions had changed since round D2, and the text of the pull request was reviewed with them. codex (job 11940431, `reviewD3_codex.out`): **FIX**. GLM (request
`nwp_cape_parcel_reviewD3_1`, `reviewD3_glm.txt`): **FIX**, "checks (1) and (2): clean", findings on the pull request and one on the docstring.
1. codex: four jobs were listed under commits they did not run on. Those measurements were repeated on `7162910e2e`: the quoted sizes with the same numbers (job 11940453), the
   continuity of the hard form with the setup of the default's run, two lines and 381 columns, so with other examples and the same conclusion (job 11940452).
2. codex: "a flag is never mixed with a value" is false for SWISS12, to which ICON adds a missing lifted index. Texts corrected here, in the docstring and in the pull request.
3. codex: the band of the inversion reaches about 2 % above ICON's threshold (0.01 of the sum of both sides), not 1 %; the test in saturated air is not a test of the mean. Corrected.
4. GLM: the docstring did not name the heights 3000 and 6000 m among the exact tests. Added.
5. Both, pull request: the largest size of each switch instead of the band column's, the ten LFC heights, what the 944 columns were, wording. Corrected.

Round D4, commit `37e99f265b`, texts only. codex (job 11940872, `reviewD4_codex.out`): **FIX**; GLM (request `nwp_cape_parcel_reviewD4b_1`, `reviewD4_glm.txt`): **FIX**. Both: "same numbers" was wrong for the repeated continuity run;
SWISS12 was not excepted in the pull request's test plan. codex: "about 2 %". GLM, pull request: 1 % of a comparison means 1 % of the sum of both sides; name the test file next to its count; twelve routines. All corrected.

## OPEN FOR COORDINATOR

1. `cal_cape_cin_mu` does not start from the maximum theta_e, although its comment says so (rule C13). Both forms follow ICON's code. Following
   the comment would change what the diagnostic means; the COSMO variant searches the maximum of CAPE.
2. Wiring is not part of this work. The repo's own CAPE functions (`thermodynamics.py`) are untouched.
3. Where the hard form is not ICON's CPU build, both outside any physical input (rules C18, C20): a level above the 50 hPa mixed layer with a
   higher pressure again (the port follows ICON's OpenACC build, vote B9), and NaN heights in the COSMO variant.
4. ICON's own answer rests on round-off in some columns (four of 389 here): the hard form changes there with the compiler's flags, the default does not, but for ten LFC
   heights of parcels without CAPE ("Round-off").

UNASKED: none.

Round D5, commit `f9c4b81053`, texts only. codex (job 11940915): **SHIP**, no findings; GLM (request `nwp_cape_parcel_reviewD5_1`): **SHIP**, one remark without a change.

After round D5 and the audit, 2026-12-24: the coordinator's merge test (all tests collected in one process) failed at import: `test_icon_cape_parcel_smooth.py` took another scheme's `compare_port`
out of `sys.modules`. The test now loads its own file and lends the name only while `smooth_gaps.py` loads; `test_other_schemes_keep_their_own_compare_port` checks it. No line of the module changed.

## HANDOFF

Branch `feat/icon2-nwp_cape_parcel` (pushed). Stages A, B, C and D are done; nothing is wired. The code, tests, bank and tables as they are now were run at commit `2a4e7cd615` ("Evidence (stage D)");
later commits change the module's docstring and this file only. Next: stage E (independent audit), then the coordinator merges.

What there is
- `packages/atmosphere/legoesm/atmosphere/physics/icon_cape_parcel.py`: twelve functions, smooth default behind six widths, `ICON_CAPE_PARCEL_HARD_LIMIT`, contract, parameter spec (every field excluded, vote C19); its
  line in `param_collector.SPEC_MODULES`.
- `banked/`: nine cases from the compiled ICON; `port/`: comparison, columns outside the bank, gap table.
- `tests/atmosphere/test_icon_cape_parcel_oracle.py` (52 tests), `test_icon_cape_parcel_smooth.py` (65), `icon_cape_parcel_smooth_gaps.json`; `docs/icon_port/schemes/nwp_cape_parcel.json` (49 rows, 12 ported).

After any change of the module's arithmetic write the gap table again (`smooth_gaps.py <banked> --write <json>` with the fixed flags) and compare it with `cmp_tables.py`.

Useful scripts in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cape_parcel/`: `sub.sh <name> "<command>"` (one job on the job tree's commit), `verify_d.sh core extra nocpu avx2 oracle` (the verification set),
`unit_mutants.py`, `flags.sh`, `probe_jumps.py`, `cmp_tables.py`.

Reviews: stage A codex SHIP, GLM SHIP; stage B codex SHIP (round 4), GLM SHIP (round 2); stage D: see "Review record (stage D)" and `verdicts.txt` in the same directory. Open votes: none.
