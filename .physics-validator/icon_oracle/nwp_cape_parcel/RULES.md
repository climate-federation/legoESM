# ICON CAPE/CIN parcel routines (nwp_cape_parcel) — ForTress rules (CLAUDE.md RULE 6)

Status: **stage A done** (compiled oracle, banked fixtures). No JAX code exists yet. The section `## HANDOFF`
at the end is what the next stage reads first.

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
| `banked/` | seven `<case>.npz` (`in_*`, `set_*`, `out_*`, `tr_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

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

Banked size: 1,029,268 bytes for the seven `.npz` files.

## Translation rules found so far

What the Fortran requires; stage B confirms each against the banked outputs.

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

Switches on model state, as leads for the smooth default of stage C (nothing is decided here): the level
searches on pressure or theta_e (mixed-layer top and start level, `k600`/`k650`, 850 and 500 hPa, start level of the
most unstable parcel), saturation of the parcel (LCL), first guess and stop of the Newton loop, sign of the buoyancy
(LFC, CAPE, CIN), the capping-inversion restart, the missing values (no LCL, no LFC, CAPE < 1e-8, e <= 0, index
undefined), the maximum over start levels, wet-bulb >= wbl, cloud cover > 0.5, the MAX/MIN of C11. State-independent:
`kmoist`, `hhlr`, all tests on heights, the flags of `vert_integral_vec_1d`.

## Evidence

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
- Not measured here: any JAX result. Nothing in this stage imports JAX.

## UNCOVERED

Measured by gcov (`banked/uncovered.txt`). Three executable lines never ran:
- `cal_cape_cin` :2813-2814, the ELSE of `IF (k_ml < nlev)`: the lowest level always satisfies
  `prs(nlev) > prs(nlev) - 5000`, so it is unreachable for a finite pressure and `kmoist <= nlev`.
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

Findings taken from the voters: codex — `asi` is written only on a 500 hPa crossing, so its preset must be stated
(done above); iteration counts only on moist levels; `INTENT(OUT)` guards are compiler behaviour (stated above).
GLM — the `r8` rule needs an explicit exemption for `eps_literal` (it has one, and it is asserted).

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

## OPEN FOR COORDINATOR

1. `cal_cape_cin_mu` does not start from the maximum theta_e, although its comment says so (rule C13). The hard form
   will keep ICON's behaviour. Whether the smooth default should follow the code or the comment changes what the
   diagnostic means; it is a question for stage C at the latest.
2. Wiring is not part of this work. The repo's own CAPE functions (`thermodynamics.py`) are untouched.

## HANDOFF

Branch `feat/icon2-nwp_cape_parcel` (pushed). The harness and the banked fixtures as they are now were run at commit
`a943777c54` (job 11932860); later commits change this file only.

Done in stage A (proof: the Evidence table)
- Routine table: `docs/icon_port/schemes/nwp_cape_parcel.json`, 49 rows, 12 "port", 37 "not applicable", all flags false.
- Oracle harness in this directory and `scripts/cluster/icon_physics/build_run_cape_parcel_oracle.sbatch`.
- Seven banked cases: 346 columns in six column cases and 216 points of the elemental functions; 1,029,268 bytes.
- Controls: traced, `--coverage` and `-fcheck=all` builds bitwise equal; the `-fdefault-real-8` build bitwise equal
  except for the two arrays designed to differ; the committed files reproduce bitwise from their own inputs.
- Coverage: 427 of 430 executable lines; UNCOVERED section above.

Next (stage B, hard port)
1. Search before building (RULE 4; the greps are under Scope) and vote the module location and names. Do not touch
   `compute_cape` / `parcel_profile_and_cape`.
2. Order of work: the elemental functions against `functions.npz`; then `ascent` against `asc_*` and `tr_free_*`
   (inputs `in_kstart`, `in_te_start`, `in_qvp_start`, `set_kmoist`); then `cal_cape_cin` and `cal_cape_cin_mu`
   (`tr_ml_*`, `tr_mu_*` show the first diverging level), the COSMO variant, the indices, and the three independent
   routines `calsnowlmt`, `cal_cloudtop`, `vert_integral_vec_1d` (integrand = `in_u`, one output column per `set_vi` row).
3. `port/compare_port.py`: bitwise on all seven cases with the strict XLA flags and glibc hooks for `pow`, `exp`, `log`
   and `log10` (C10); `nonconverged` by NaN positions (C7, vote Q17). A one-site mutant must make it fail.
4. The saturation coefficients follow `set_itype`; case `alt` is the only column case with the IFS set.
5. Traps most likely to cost time: C3/C4 (both steps on the LCL level), C5 (single-precision 0.03), C6 (test before
   update), C13 (start level is not the theta_e maximum), C14 (3000 m above ground in `ascent`, above sea level in the
   SWISS indices), C15 (own dew-point constants).

Later stages: the switch list under "Translation rules" is the starting point for the vote on the smooth default.

Reviews of stage A: codex SHIP (round 3), GLM SHIP. Open votes: none. OPEN FOR COORDINATOR: the two items of the section above.
