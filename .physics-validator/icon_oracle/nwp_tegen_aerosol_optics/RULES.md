# ICON aerosol for radiation: Tegen climatology, CAMS interpolation, dust factor - ForTress rules (CLAUDE.md RULE 6)

Status: **stage A done** (compiled oracle, banked fixtures). No JAX code exists yet. `## HANDOFF` at the
end is what the next stage reads first.

Oracle: ICON release-2026.10-public `7de853356c`. Two files hold the scheme,
`src/atm_phy_schemes/mo_aerosol_util.f90` (sha256 `c308012a...68c5fe`) and
`src/atm_phy_nwp/mo_nwp_aerosol.f90` (sha256 `8bfad7ff...0f19001b`). Both USE most of the model and
cannot be compiled alone, so the routines are copied byte for byte (`extract.py`; sha256 of the files
pinned, of each span in `banked/extract_manifest.txt`) and compiled with gfortran 10.2.0
`-O0 -ffp-contract=off`.

What the routines do in ICON: `nwp_aerosol_tegen` turns five monthly 550-nm optical depths (sea salt,
organics, black carbon, sulphate, dust) into layer optical depths `zaeq1..5`; the band tables scale them to
the 30 radiation bands; `vinterp_cams` is the alternative that puts CAMS mixing ratios on model levels;
`calc_aod550_kinne` sums an optical depth for output; `tune_dust` is a regional factor on the longwave
absorption of dust, called only by the deprecated RRTM interface. Default ICON uses none of them
(`irad_aero = 2`); most run scripts set `irad_aero = 6` (Tegen).

## Scope (coordinator note, vote W6; 25 rows in `docs/icon_port/schemes/nwp_tegen_aerosol_optics.json`)

| routine | file:line | decision |
|---|---|---|
| `init_aerosol_props_tegen_rrtm` | mo_aerosol_util.f90:105 | port (three 30 x 5 tables) |
| `init_aerosol_props_tegen_ecrad` | :193 | port (copy, or product with a supplied band mapping matrix) |
| `tune_dust` | :717 | port |
| `calc_aod550_kinne` | mo_nwp_aerosol.f90:607 | port |
| `vinterp_cams` | :858 | port |
| `nwp_aerosol_tegen` | :933 | port |
| `prog_aerosol_2D_anthro`, `_dust`, `_seas`, `aerosol_2D_diffusion` | mo_aerosol_util.f90:387, 549, 638, 739 | not ported - later unit (vote W7) |
| `get_nbands_lw_aerosol`, `get_nbands_sw_aerosol` | :350, :368 | not applicable: dispatch on ecRad's configuration, the counts are the shapes of the mapping matrices (vote Q2); run in the oracle |
| `init_tegen_scal_factors`, `finalize_tegen_scal_factors` | :307, :328 | not applicable: allocation; run in the oracle |
| the other 11 routines of mo_nwp_aerosol.f90 | | not applicable: allocation, file reading, host dispatch, calendar |

RULE 4 search (edit tree, 2026-12-24): `grep -rnI -i -E "tegen|zaea_rrtm|tune_dust|vinterp_cams|aod550|aod_550"
packages src --include=*.py` finds no table, kernel or oracle of this lineage. Its hits are the IFS
aerosol slots of the ecRad lane (`radiation/ecrad_ifs/ifs_aerosol.py`, `ifs_interface.py`, `lane.py:155`,
which passes zeros), a dust profile for ice nucleation (`microphysics/icon_effective_radius.py:155`)
and a configuration name (`reference_aod_550`). `radiation/ecrad_ifs/aerosol_optics.py:155` (`_band_mapping`) ports
ecRad's mapping from file wavenumbers; ICON calls the other direction, `calc_mapping_from_wavenumber_bands`,
whose result is an input here. ICON's saturation curve over water with both coefficient sets already
exists in the repo: `microphysics/icon_graupel.py:272-274` and `clouds/icon_cloud_cover.py:181-183`
(`_C1ES`, `_SATPRES`), `microphysics/_icon_2mom.py:705` (`_e_ws`); stage B reuses one of them (all are private
names today: promote or factor, vote needed).

## Harness

| file | role |
|---|---|
| `extract.py` | byte-for-byte spans: mo_aerosol_util.f90 40-88 (declarations), 105-181, 193-297, 307-319, 328-344, 350-364, 368-382, 717-736; mo_nwp_aerosol.f90 70, 607-641, 858-929, 933-1123 |
| `stubs.f90` | variables only: `nproma`, `i2daero_dust/seas/anthro`, `tune_dust_abs`; and a stand-in for ecRad's configuration type whose `calc_mapping_from_wavenumber_bands` hands back the fixture's matrix and records the arguments ICON passed |
| `oracle_wrapper.f90` | BIND(C) entries, one per routine, with the arguments of ICON's caller; no arithmetic |
| `fixtures.py` | the 27 cases (numpy only), and a numpy mirror that counts the two sides of each MIN/MAX/MERGE/IF |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `aborts`, `tables-text`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_tegen_oracle.sbatch` | builds and runs everything; ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `<case>.npz` (`in_*`, `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Real ICON code besides the spans: `mo_kind`, `mo_physical_constants`, `mo_impl_constants`, `mo_granules_phys`,
`mo_lookup_tables_constants`, `mo_thdyn_functions` (`sat_pres_water`), iconmath `mo_math_constants` (`a66ba16b`),
the fortran-support library (`f15d8eb5`).

Builds: `oracle` (`-O0 -ffp-contract=off`, writes the fixtures); `r8` (+ `-fdefault-real-8`), `cov`
(+ `--coverage`), `chk` (+ `-fcheck=all -finit-real=snan`): bitwise equal on everything; `inl`
(+ `-ffrontend-optimize -finline-matmul-limit=1000`): bitwise equal on everything except the matmul
results (H2).

- **H1 saturation coefficients.** `c1es`, `c3les`, `c4les` are run-time variables of
  `mo_granules_phys`, zero until ICON calls `init_satpres_coeffs(itype_satpres_coeffs)`
  (`mo_atmo_nonhydrostatic.f90:331`). The first build missed the call; `sat_pres_water` returned 0 and
  the mirror stopped the job (job 11932222). The wrapper now calls ICON's own initialiser and
  `run_oracle.py` refuses a zero constant. Set 1 (DWD) is the namelist default, set 2 (IFS) is one case (vote Q12).
- **H2 matmul.** At -O0 the band product is libgfortran's `_gfortran_matmul_r8`, built with
  `-ffast-math` and dispatched by CPU (FMA). With front-end optimisation, on from `-O1`, gfortran writes
  small products as plain loops. Both are banked: `out_absorption` etc. (library) and
  `out_absorption_inline` etc. The inline result equals the ordered loop
  `c = c + map(:, i) * table(i)`, i = 1, 2, ..., without fused multiply-add, bitwise; the library differs from it by at
  most 2 units in the last place on these fixtures. The inline result is the port's bitwise target (vote Q3).
- **H3 layouts.** Column cases run tight (istart = 1, iend = nproma) and padded (istart = 3, two slots
  after iend; `tune_dust` has no istart). Padding is NaN and must come back untouched; the
  columns must be bitwise equal.
- **H4 prefill.** Every slot ICON must write starts as NaN (the CAMS NaN probe instead uses 0, ICON's own prefill, and -1). For `nwp_aerosol_tegen` a species with its 2-D
  switch off has NaN in `in_aerosol` (ICON overwrites it) and NaN in `aercl` (ICON must not touch it); with the
  switch on `in_aerosol` holds the prognostic value and `aercl` receives the climatology.

## Fixture design (synthetic, no data file)

One row per column, level 0 = model top. Species order of `aer_mo1`, `aer_mo2`, `aerosol`, `aercl`: sea salt, organics,
black carbon, sulphate, dust (ICON's `iss, iorg, ibc, iso4, idu`). Order of `zaeq`: 1 organics,
2 sea salt, 3 dust, 4 black carbon, 5 sulphate plus stratospheric background. `k850` is 1-based.

| case | size | purpose |
|---|---|---|
| `tables` | 3 x (30, 5) | tables, the four RRTM band-limit arrays as ICON holds them, ICON's constants (`const_*`; `*_ifs` = coefficient set 2) |
| `bands_rrtm` | 30 bands | the copy arm |
| `bands_ckd_band`, `bands_ckd_gpoint` | 13 + 9, 32 + 27 | mapping arm, per band and per g-point |
| `bands_lw_only`, `bands_sw_only`, `bands_single` | 12, 4, 1 + 1 | one side switched off; a single band, longwave per g-point and shortwave per band |
| `tune_dust_0`, `_1`, `_03` | 132 points | `tune_dust_abs` = 0 (default), 1 (run scripts), 0.3; latitudes and longitudes at and next to both edges of the region |
| `aod550` | 32 x 40 | includes a zero column and one where the order of the sum matters |
| `vinterp_21`, `_60`, `_137` | 24 x 40 | the three accepted CAMS level counts; rescaling 0.5-1.2; columns 0-5 hold one level exactly on the rescaled top, middle and bottom CAMS level; a zero and a constant profile |
| `tegen_000` ... `tegen_011` | 64 x 40 (000, 111), 16 x 20 | the 8 combinations of the switches dust, seas, anthro (digits in that order) |
| `tegen_satpres2` | 16 x 20 | switches 111 with saturation coefficient set 2 |
| `tegen_edges_000`, `_111` | 38 x 20 | one property per column (`in_label`): latitudes 0, -0, 1e-9, +-25, +-50, +-90 and around the floor of the background factor; zero, tiny and large optical depth; vapour zero, negative, saturated, at the humidity cap; isothermal, inversion, unstable; stability 1e-9 K/m either side of both limits; k850 = 2 and nlev; reference pressure at, below, above 0.95 p_sfc; one level exactly at the ends and in the middle of the tropopause transition; time weight 0 and 1 |
| `tegen_nan_probe`, `vinterp_nan_probe` | 11 x 20, 6 x 12 | an unchanged control column, then one NaN input per column; for Tegen also a column with `k850 = nlev-1` (0/0 at mo_nwp_aerosol.f90:1070); for the hard limit only |

Columns: half-level heights `35000 (1 - j/n)^2.2` m, `p = p_sfc exp(-z/7500)`, `p_sfc` 550-1040 hPa; temperature from
a surface value, a lapse rate, a stratospheric floor and an exponential surface term (-30 to +12 K); vapour from a
prescribed relative humidity through ICON's own `sat_pres_water`; `k850` by ICON's rule
(`mo_nwp_phy_init.f90:1367-1387`).

Arm census (gcov cannot see MIN, MAX, MERGE): the mirror counts the values below, at and above each limit; the
job fails if one side has none, and checks first that the gate can fail (with the cases up to `tegen_000`
the humidity sites are reported missing). ICON evaluates the humidity and the `(deglat-25)/25` terms in every
case; the census counts them only where the result is used, i.e. with the anthropogenic switch on. The mirror agrees with the compiled result to 1e-12 of the largest
value of each output (largest seen 9.9e-16). It is a check of the fixtures, not an oracle.

| site | below | at | above |
|---|---|---|---|
| `pref_aerdis` against 0.95 p_sfc | 80 | 2 | 234 |
| latitude against 0 | 116 | 4 | 196 |
| `1 - MERGE(..)` against 0.1 | 40 | 0 | 276 |
| `(deglat-25)/25` against 0; against 1 | 43; 103 | 2; 2 | 121; 61 |
| tropopause factor against 0; against 1 | 5210; 5409 | 2; 2 | 3668; 3469 |
| relative humidity against 1 | 3947 | 0 | 653 |
| humidity polynomial against 2 | 3719 | 0 | 881 |
| stability against 0; 100 x stability against 1.5 | 33; 246 | 0; 0 | 283; 70 |
| organics against background | 5325 | 0 | 3555 |
| `tune_dust` latitude term; longitude term against 1 | 165; 180 | 66; 72 | 165; 144 |
| CAMS: pressure against rescaled bottom; top | 2837; 28 | 6; 6 | 37; 2846 |

## Translation rules found so far (pattern, guard, emission)

Read off the Fortran and the -O0 object code; stage B applies and verifies them. "Static" = does not
depend on traced model state (grid, date, options, tables).

| id | ICON pattern | guard | JAX emission |
|---|---|---|---|
| G1 | tables `RESHAPE((/../),(/30,5/))`, bands 1-16 longwave, 17-30 shortwave (:105-181) | static | constants taken from `banked/tables.npz` (compiled values = Fortran literals, 510 values bitwise), never retyped |
| G2 | `matmul(mapping, table(lo:hi, jsp))`, shortwave rows placed after the longwave rows (:236-283) | static; host set-up | ordered loop over the 16 or 14 wavenumber intervals, no reordering, no fused multiply-add (H2); the matrix arrives as (interval, band), i.e. before ICON's `transpose` |
| G3 | `x**2` is inlined as `x*x`; `x**3`, `x**4` call libgcc `__powidf2` | integer exponent, -O0 | `x*(x*x)`, `(x*x)*(x*x)`: the products `__powidf2` forms |
| G4 | `tune_dust_abs*5*(16-MAX(8,jb))/REAL(8)`: integer `MAX`, evaluated left to right | static | same order; zero for band 16, constant for bands 1-8 |
| G5 | `EXP(zhss*LOG(p/MAX(pref,0.95*p_sfc)))`, `zhss = 8434/1000`, `zhsd = 8434/3000` | p > 0 at interfaces 2..nlev+1; interface 1 is never read | `exp`, `log` through the glibc hooks for the bitwise comparison |
| G6 | layer value = difference of the cumulative value at the lower interface and the one above, zero above the top layer (`zaeq*o`) :1086-1121 | - | explicit difference with a zero first row; not `cumsum` |
| G7 | time interpolation `m1 + (m2 - m1)*w` into the array the switch selects (`aercl` if 1, else `aerosol`); the profile always uses `aerosol` | static switches in {0, 1} | returns both arrays; the untouched one passes through unchanged |
| G8 | `-rd/grav*(T1+T2)*(p1-p2)/(p1+p2)` :1070-1072 | `k850 /= nlev-1` | left to right: `(((-rd/grav)*(T1+T2))*(p1-p2))/(p1+p2)` |
| G9 | `MERGE(zslatq**3, zslatq, latitude > 0)` | latitude is static | exact; latitude 0 and -0 take the southern arm |
| G10 | `sat_pres_water(T) = c1es*EXP(c3les*(T-tmelt)/(T-c4les))`, set by `itype_satpres_coeffs` | T > c4les (35.86 K, set 2: 32.19 K; coldest banked T is 195.2 K) | reuse a repo helper (Scope); constants in `tables` |
| G11 | `vinterp_cams` :893-927: `rescale = p_sfc/(p_cams(nk)*sigmasfc)`; three IF blocks; interval test `>` below, `<=` above | CAMS pressures strictly increasing downward (then exactly one block fires); nk in {21, 60, 137} | index pick by comparison with `p_cams*rescale` (the comparison forms the product, keep it); interpolation in ICON's operand order `(c1 + (p - p1*r)*(c2-c1)/(p2*r - p1*r))/r`; other nk raises |
| G12 | `aod = aod + od(jk)`, jk = 1..nlev | - | sequential sum from the top |

ICON's output is a mixing ratio multiplied by `1/rescale` (G11): CAMS mass per column is conserved in the
rescaled coordinate, so a column with lower surface pressure gets larger mixing ratios.

MIN/MAX of the oracle objects (`banked/minmax_sites.txt`, 13 sites). x86 `maxsd`/`minsd` return the source operand
when the comparison is false, so a NaN is either passed on or replaced by the limit. Which operand that is, is a choice of
gfortran 10.2 at -O0, not of ICON: the same expression `MAX(0, x)` passes a NaN on at :1095 and replaces it at :1104.

| site (mo_nwp_aerosol.f90) | returned if the comparison is false or an operand is NaN | effect of a NaN |
|---|---|---|
| `MAX(pref_aerdis, 0.95 p_sfc)` :1049 | `pref_aerdis` | passed on from `pref_aerdis` |
| `MAX(0.1, 1 - MERGE(..))` :1074 | 0.1 | replaced |
| `MIN(1, (deglat-25)/25)` :1078, inner | the argument | passed on |
| `MAX(0, MIN(..))` :1078, outer | 0 | replaced |
| `MAX(0, 10(..)/zptrop)` and `MIN(1, ..)` :1095 | the argument | passed on |
| `MIN(1, rh)` :1099 | 1 | replaced: a NaN humidity or temperature gives saturated air |
| `MIN(2, polynomial)` :1100 | the polynomial | passed on |
| `MAX(0, zdtdz + g/cp)` :1104 | 0 | replaced: `k850 = nlev-1` (0/0) gives neutral air |
| `MIN(1.5, ..)` :1104 | 1.5 | not reachable, the inner MAX removes it |
| `MAX(organics, background)` :1106 | the organics term | passed on from the organics, dropped from the background |
| `tune_dust` latitude `MIN` (mo_aerosol_util.f90:730) | 1 | replaced (static input) |
| `tune_dust` longitude `MIN` (:731) | the argument | passed on (static input) |

The `nan_probe` cases show the reachable rows in ICON's output: NaN in `temp` or `qv` or
`k850 = nlev-1` gives finite `zaeq`; NaN in `pres` one level of all five; NaN in one interface pressure two
levels of all five; NaN in `dpres_mc` one value (sulphate's stratospheric term). The job compares these counts
with the prediction from the table (`fixtures.py`, `PROBE_NANS`). In `vinterp_cams` a NaN pressure satisfies no IF: the
slot keeps the caller's value (0 in ICON, :577); `out_unwritten` marks these slots, found by a second run with another
prefill. A NaN surface pressure or lowest CAMS pressure leaves the whole column unwritten.

Switches on traced state, for stage C: `MAX(pref, 0.95 p_sfc)`; the tropopause factor (two limits); the humidity cap;
the humidity polynomial cap; the stability floor and cap; organics against background; in
`vinterp_cams` the level pick, which is continuous at every CAMS level and at both ends (kinks only). Static, to stay exact:
everything that depends only on latitude or longitude, the 2-D switches, `k850`, the tables and `tune_dust`.

## UNCOVERED

- Every executable line of the ten extracted routines runs (`banked/uncovered.txt`: 0 lines not executed in
  each; the one line gcov counts as not executed in the module is `END MODULE`, compiler-made copy code).
- Every IF arm of the six ported routines is taken except the false side of the four
  `IF (ALLOCATED(mapping..)) DEALLOCATE` guards (mo_aerosol_util.f90:256-257, 278-279).
- The rest of the 113 branch outcomes never taken is compiler-made: argument-descriptor checks on the
  SUBROUTINE statements, size and failure checks of ALLOCATE, reallocation in `mapping = transpose(..)`,
  clean-up at the END of the band routine, and the ALLOCATED guards of `finalize_tegen_scal_factors`.
- Not run: OpenACC code, single precision (`wp` or `rp` = 4 bytes), the Cray branch, the `#ifdef __ICON_ART` use of the tables.
- Not banked: 2-D switch values other than 0 and 1 (vote Q5), CAMS pressures that do not increase downward (vote Q7).
- ecRad's `calc_mapping_from_wavenumber_bands` is not part of the oracle: the matrices are synthetic
  (non-negative, weights of a band sum to 1).

## Votes

Prompt: `scope2/nwp_tegen_aerosol_optics/vote1_questions.md`; codex job 11932103, `vote1_codex_answer.txt`. Q12 was
added after the first build (H1). GLM: shared queue, `glm_A_1.prompt.md`, `glm_A_1.answer.txt`. "changed" = Claude's first pick was A and moved to codex's argument.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| Q1 oracle = verbatim spans + real constant modules + stubs of variables + stand-in ecRad type that hands back the matrix | A | A | A with the span corrected to end at line 88 | A |
| Q2 `get_nbands_*`: not applicable, run in the oracle | A | A | A | A |
| Q3 matmul: bank library and inline result, inline is the port's target | C | C | C | C |
| Q4 builds oracle, r8, cov, chk, inl | A | A | A | A |
| Q5 2-D switches: 0/1 only (A) or also anthro = 2 (B) | A | A | B | A |
| Q6 fixtures of `nwp_aerosol_tegen`, with transition ends, polynomial cap, background, fractional weights | B (changed) | A (says B's extras are already in A) | B | B |
| Q7 fixtures of `vinterp_cams` | A | A | A | A |
| Q8 NaN and 0/0 columns as separate probes, hard limit only | A | A | A | A |
| Q9 NaN prefill, tight and padded layouts, prognostic inputs kept, `tune_dust` without istart | A | A | A with those two clarifications (its "B") | A |
| Q10 numpy mirror as arm census and gate | A | A | A | A |
| Q11 tables from the compiled routine and compared with the Fortran literals | B (changed) | A | B | B |
| Q12 saturation set 1 everywhere, one case with set 2 | A | A | A (in the review, job 11932518) | A |

Details inside these votes that were not put to the voters one by one, all of them test design: the synthetic
column recipe (heights, lapse rates, ranges above); `-finline-matmul-limit=1000`, so that every product is expanded;
the 1e-12 of Q10 used for the library matmul too; the extra output `out_unwritten` of the CAMS probe.

## Evidence

| claim | job, commit | decisive line |
|---|---|---|
| fixtures written | 11932311, `f67f63b1dc`; `aod550`, `bands_single`, `vinterp_nan_probe` again by 11932640, `1c70056dcd` | `RESULT fixtures 27 cases written to .../fix_oracle` |
| the harness and the bank as committed reproduce | 11932866, `41bba79c4c` | `RESULT compare .../banked vs .../replay_banked: BITWISE (447 arrays)`; `ORACLE_JOB_DONE` |
| `-fdefault-real-8`, coverage, bounds-check builds | 11932866 | three times `RESULT compare .../fix_oracle vs .../fix_r8` (`fix_cov`, `fix_chk`)`: BITWISE (447 arrays)` |
| inlined-matmul build | 11932866 | `BITWISE (447 arrays; allowed to differ and differing: ['out_absorption', 'out_asymmetry', 'out_scattering'])` |
| tables are the Fortran literals | 11932866 | `RESULT tables compiled vs Fortran literals: BITWISE (510 values)` |
| both sides of every limit reached | 11932866 | `RESULT arm census: both sides of all 16 sites reached` |
| ICON's three aborts die with ICON's message, valid twins return | 11932866 | `RESULT [oracle] abort vinterp_61 ...: rc=1 -> DIED WITH ICON'S MESSAGE` and the four others |

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_tegen_aerosol_optics/oracle_<job>.log`. 24 of the banked files were
written on node g205 (job 11932311), the three replaced ones on g209 (11932640); jobs 11932765 (g020) and 11932866 (g055)
reproduced all of them bitwise. Banked data: 27 files, 799,855 bytes.

## Review record

Round 1, commit `e189cdf41f`. codex (job 11932518, `reviewA1_codex_answer.txt`): **FIX**, eight findings, all right, all
about gates or wording; no banked number was wrong. It confirmed the argument forwarding, the species and
`zaeq` order, the matrix orientation, the MIN/MAX operand order, the NaN counts and the row decisions.

| finding | change |
|---|---|
| 1 an infinite `aercl` value would pass | infinite or NaN errors now stop the job |
| 2 the inlined-matmul exemption covered every case | only arrays that have an `*_inline` twin may differ |
| 3 recorded ecRad arguments unchecked; no case with different longwave and shortwave g-point flags | counts, calls, `use_bands` and the four wavenumber arrays are compared with what the case implies; `bands_single` mixes the flags |
| 4 NaN probes only printed | NaN counts are compared with the prediction; `out_unwritten` marks slots ICON leaves alone |
| 5 the census counts humidity only with the anthropogenic switch on | intended; now said |
| 6 the CAMS mirror used `np.interp` | it uses ICON's interval rule and operand order and now equals ICON exactly |
| 7 the order-sensitive column of `aod550` was not | small terms raised to 4e-13, asserted in `fixtures.py` |
| 8 UNCOVERED left out two kinds of compiler-made branches | named |

Round 2, commit `e7a9fabd75`. codex (job 11932850, `reviewA2_codex_answer.txt`): **FIX**, six findings, all right; no
banked number was wrong and none changed. Closed at `41bba79c4c`: the unwritten slots of the CAMS probe are compared with
ICON's IF conditions slot by slot; infinite values stop the probes too, and their `aerosol` and `aercl` patterns
are checked; the library matmul must agree with the loop to 1e-12; three wordings (ALLOCATED guards, provenance of the
banked files, open votes) corrected.

Round 3, commit `168cef2b87`. codex (job 11932881, `reviewA3_codex_answer.txt`): **SHIP**, all round-2 findings closed, three
wording NITs, corrected in the next commit (text only).

GLM, one review together with its votes (`glm_A_1.answer.txt`; it saw excerpts of the source, the wrapper, the mirror and
`process()`, and these translation rules): **FIX**, eight findings. One is adopted, one is a NIT left as it is, six do not hold:

| finding | measured |
|---|---|
| 1 `oracle_bands` reads `tegen_scal_factors`, ICON fills `tegen_scal_factors_mod` | ICON copies `_mod` into it (mo_aerosol_util.f90:284-287, outside the excerpt); the banked inline result equals the ordered loop bitwise |
| 2 G10 guard false because `c4les` is about 241 K | `c4les` is 35.86 K (`tables.npz`); coldest banked temperature 195.2 K |
| 3 a wrong band count is banked as prefill | `run_bands` stops unless ICON's counts equal the expected ones (`run_oracle.py:155-157`) |
| 4 which CAMS branch fired is not checked | the mirror picks the branch by ICON's conditions and equals ICON exactly (`mirror within 0.0e+00`); the census counts both sides and 6 + 6 ties |
| 5 NaN handling of the two `MAX(0, x)` is an accident of operand order | adopted: said above the MIN/MAX table |
| 6 the padding check is not in `process()` | it is in `unlay` (`run_oracle.py:88-91`), which every column routine returns through |
| 7 (NIT) probe NaNs are compared as counts | positions are held bitwise by the replay of the bank |
| 8 the set-2 coefficients are not banked | `const_c1es_ifs`, `const_c3les_ifs`, `const_c4les_ifs` in `tables.npz` |

No code changed after GLM's review, so it was not asked again (brief: one check of the harness at the end of stage A).

## OPEN FOR COORDINATOR

1. Which optical-depth switches the port must accept when it is wired: with the prognostic 2-D aerosol
   not ported (vote W7), only the combination 000 is reachable in this repo. The kernel's other
   seven combinations are banked and can be ported as they are.
2. ICON's two scheme inputs `pref_aerdis` and `k850` are computed in `mo_nwp_phy_init.f90:804-822` and
   `:1367-1387` (reference pressure from orography, level below 1457 m), `time_weight` in the calendar module. They are
   plain inputs of the kernel. Whoever wires it needs them; other branches port or bank parts of both.

## HANDOFF

Branch `feat/icon2-nwp_tegen_aerosol_optics`, stage A done. The last commit that changed the harness is
`41bba79c4c`, the last that changed a banked `.npz` is `6beae44a73`; job 11932866 verified both at `41bba79c4c`
(`ORACLE_JOB_DONE`).

To rerun: push, check out the commit in the job tree, then
`sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<full sha> scripts/cluster/icon_physics/build_run_tegen_oracle.sbatch`
(about two minutes). `scope2/nwp_tegen_aerosol_optics/oracle.sh` does this.

Next (stage B)
1. Vote module name and place (proposal: `physics/radiation/icon_tegen_aerosol.py`, tables as an
   `_UPPER_SNAKE` block generated from `banked/tables.npz`), which private ICON saturation helper to promote
   (Scope), and what the port does for switch values other than 0/1 and for a CAMS level count other than 21, 60, 137
   (ICON aborts on the latter).
2. Port the six routines by G1-G12; compare every `out_*` array of the 27 files bitwise under the strict
   XLA flags with the glibc hooks for `exp`, `log`, `sin`. For the band cases compare with `*_inline`.
   The two `nan_probe` cases hold for the hard form only and need the operand order of the MIN/MAX table.
3. Constants (`tables.npz`, `const_*`): rd 287.04, grav 9.80665, cpd 1004.64, tmelt 273.15; `rad2deg` = 180/pi;
   `rdv = rd/rv`, `o_m_rdv = 1 - rd/rv`. `legoesm.constants` has `R_d_icon`, `g_icon`; `c_pd` (1004.64) and `R_v` (461.51) equal ICON's values.
4. A one-site mutant must make the comparison fail.

Open votes: none. Reviews: codex SHIP on `168cef2b87` (text-only commits since); GLM's FIX answered finding by finding above,
no change to code or bank.

