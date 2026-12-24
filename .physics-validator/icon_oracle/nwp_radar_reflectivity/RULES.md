# ICON radar reflectivity (one-moment and two-moment) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_radar_reflectivity`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, `src/atm_phy_nwp/mo_opt_nwp_reflectivity.f90` (724 lines, sha256
507032f1...55dd516, 2 routines). What it does: the equivalent radar reflectivity factor Z [mm6/m3] of every grid
cell from hydrometeor mass (and number), with the Rayleigh approximation, no attenuation, the Debye approximation
for ice-air mixtures and instantaneous melting at T_melt (below it the factor (rho_w/rho_ice)^2 K_ice/K_w = 0.225,
from T_melt upwards 1). It is a diagnostic: nothing feeds back on the model state.

Status: STAGES A AND B DONE: compiled oracle with fixtures, controls and coverage; JAX port of both routines in ICON's hard form,
bitwise equal to the compiled Fortran on every banked number. The smooth differentiable default (stage C) does not exist yet. Nothing calls the port.

## Scope: the routine table

`docs/icon_port/schemes/nwp_radar_reflectivity.json`, one row per routine, all flags false until stage C sets them.

| routine | decision |
|---|---|
| `compute_field_dbz_1mom` (:42) | ported (hard form), `icon_compute_field_dbz_1mom`: cloud, rain, ice, snow for inwp_gscp 1 and 3, plus graupel for inwp_gscp 2 |
| `compute_field_dbz_2mom` (:433) | ported (hard form), `icon_compute_field_dbz_2mom`: cloud, rain, ice, snow, graupel, hail for inwp_gscp 4, 5, 6, 7, 8 |

Callers and callees outside the file, for orientation (none of them is a row of this scheme):
- The only caller is `compute_field_dbz3d_lin` (`mo_opt_nwp_diagnostics.f90:4088`): inwp_gscp 1 and 3 share a call
  (:4155), 2 passes graupel, 4, 5, 6, 8 the two-moment routine, 7 the same with the liquid on graupel and hail. It passes
  rho_w 1000, rho_ice 916.7, K_w 0.93, K_ice 0.176, T_melt 273.15 and the threshold 1e-8 kg/m3. Its `HAVE_RADARFWO` arm
  (Mie, Rayleigh-Oguchi, T-matrix from EMVORADO) needs an external library and is not applicable (coordinator note).
- That caller always passes `igscpaer`, `n_cloud_s` and `n_cloud`, so in ICON itself only two droplet-number arms run: the 3-D number for
  icpl_aero_gscp 2, the surface number otherwise. The constant-droplet-mass arm (D = 20 um) is reachable only through the optional
  arguments; it is exercised here and stays in the scope of the port.
- Callees that the repository already had. The port uses them; none was ported again. The comparison checks the getters, `moment_gamma` and
  the mu-D relation against the banked `*_params` and `*_mue` files, the snow intercept through Z of snow:

| ICON routine | repository symbol |
|---|---|
| `init_2mom_scheme`, `rain_coeffs` | `microphysics/_icon_2mom_tables.py: init_2mom_scheme` and the flat coefficient dict `COEFFICIENTS` (or `two_moment_mcrph_init(...)["coefficients"]`) |
| `moment_gamma` | `microphysics/_icon_2mom_tables.py: moment_gamma` (public name added, vote B3); in the dict as `<species>_coeffs_c_z` |
| `rain_mue_dm_relation` | `microphysics/_icon_2mom_setup_ext.py: rain_mue_dm_relation(c, diameter, sw)` |
| `get_params_for_dbz_calculation` | `microphysics/icon_graupel.py: icon_1mom_coefficients(config, igscp=...)` |
| snow intercept (inline here, :359-379) | `microphysics/icon_effective_radius.py: icon_snow_n0` (was `_snow_n0`, made public, vote B2), with this routine's limits |

  Search done for stage A: `grep -rniE "dbz|reflectivit|radar"` over `packages` and `src/legoesm` finds only the "not ported"
  notes of `p3.py` and `thompson_wrf.py` (and an unrelated digit string); there is no reflectivity code in the repository.
  Search for stage B: `grep -rnE "0\.176|916\.7|\b0\.93\b"` finds no dielectric factor and 916.7 only as a private literal of
  `_icon_2mom.py`, so `rho_ice_icon`, `K_w_icon` and `K_ice_icon` were added to `legoesm/constants.py` after `rho_ice` (vote B6).

## The oracle

Harness (this directory): `oracle_wrapper.f90` (BIND(C) entries that forward to ICON or copy ICON module data out; its only
arithmetic is the integer sum `cloud_type + iwarmrain` of ICON's own driver), `fixtures.py` (seeded inputs), `run_oracle.py` (`fixtures`, `abort`, `compare`, `coverage`), job file
`scripts/cluster/icon_physics/build_run_reflectivity_oracle.sbatch`.

Compiled with gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28, every ICON file unmodified: the scheme file, the
one-moment chain up to `microphysics_1mom_schemes`, the two-moment chain up to `mo_2mom_mcrph_main`; `mo_exception` and
`mo_fortran_tools` from fortran-support f15d8eb5; `mo_math_constants` from iconmath a66ba16b. The framework modules
(timer, MPI, run config, `atm_phy_nwp_config`) are the existing `sb2m/stubs.f90`, compiled as it is. netcdf-fortran is linked
because `mo_2mom_mcrph_util` names it (wet-growth tables); it is never called.

Initialisation:
- One-moment: ICON's `gscp_set_coefficients(igscp, tune_mu_rain)`. Of everything it sets, `get_params_for_dbz_calculation`
  only returns `mu_rain`; the rest are PARAMETERs.
- Two-moment: the statements of `two_moment_mcrph_init` (`mo_2mom_mcrph_driver.f90:1301-1331`) up to and including
  `init_2mom_scheme_once`, which sets the particle types and `rain_coeffs`. The rest of that routine builds wet-growth
  diameter tables that reflectivity does not read.

**First-call state.** Both routines store coefficients in SAVE variables at their first call (:114-147, :533-546):
`mom_fac`, `z_fac_*`, `z_r`, `p_r`, `z_s`, `p_s`, `z_g`, `p_g`. A second configuration in the same process would silently use the
first one's. So each coefficient set runs in its own process; rho_w (cached inside `mom_fac`) is never varied. The first call
of every process is repeated as its last call and must be bitwise equal.
`z_fac_ice_dry` (rho_ice, K_ice, K_w) and T_melt are read at every call.

## Fixtures

`banked/fixtures/<set>_<case>.npz` (`in_*` as passed, `out_*` as returned) and `meta.json` (coefficient set, entry, arrays
that depend on single-precision literals). 57 files, 81 output arrays,
1.43 MB banked in total.

| set | scheme | coefficients |
|---|---|---|
| g1m0, g2m0, g3m0 | inwp_gscp 1, 2, 3 | mu_rain 0 (ICON default) |
| g1m5, g2m5 | inwp_gscp 1, 2 | mu_rain 0.5 |
| t4, t7 | inwp_gscp 4, 7 | ICON defaults |
| t4x | inwp_gscp 4 | namelist overrides of nu, mu, hail x_max and the rain mu-D parameters (`fixtures.TUNED`) |

| case | content |
|---|---|
| params, mue | the coefficient getters; `moment_gamma(p,2)` of the six particle types; the mu-D relation on 65 diameters with the tie D = cmu3 and both neighbours |
| mix | 16 x 12 x 2 independent random cells, all species, 195-310 K, masses 1e-10 to 1e-2 with zeros; two-moment: mean masses from x_min/30 to 30 x_max, some zero or negative masses and numbers |
| single | one species per cell (six levels each), so that a mismatch names its own term |
| edges | rho = 1, so the ties are exact: q = 1e-8 and both neighbouring doubles, zero and negative q; one-moment: T = T_melt and T = T_melt - 40 with neighbours, droplet number 1e7 with neighbours; two-moment: mean mass at both clamps, inside and outside, n = 0 and n < 0, rain with cloud water exactly at the threshold |
| edges_low_threshold | the same with threshold 1e-13: the only place where the cap N0 <= 100 hlp decides the result (see UNCOVERED) |
| verbose, subrange, other_constants | printing on at the first call; a sub-range of columns and levels; other rho_ice, K_w, K_ice, T_melt and threshold |
| aer*, noaer* | every arm that picks the droplet number: surface value, 3-D value, constant droplet mass, with and without `igscpaer` |
| mix_mudm, lwf, lwf_only_* | mu-D relation on; liquid on graupel and hail both present, or only one (ICON then ignores it) |

The cells are independent random numbers, not atmospheric columns: the routines work cell by cell. z_radar holds -999 before
the call. Cells outside ICON's loop range keep it here, but the argument is INTENT(OUT), so their content is not defined
by the language: the port is compared on the computed cells only.

## Controls (job 11933320)

Log `/burg-archive/glab/users/pg2328/_icon2_build/nwp_radar_reflectivity/logs/oracle-11933320.out`, commit e1ca279b5f:
- coverage build: `compare fix_oracle vs fix_cov: 81/81 output arrays bitwise equal -> BITWISE`;
- init (local numbers and logicals preset: `-finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived`):
  `81/81 output arrays bitwise equal -> BITWISE`, so these presets show no result that depends on an unset local variable (pointers and
  character variables are not preset);
- r8 (`-fdefault-real-8 -fdefault-double-8` on every ICON file): `57/81 output arrays bitwise equal; 24 arrays differ, all of them the
  declared single-precision set -> SP SET MATCHES`. All 33 one-moment files are bitwise equal. The 24 are the two-moment
  reflectivities and particle parameters; largest relative change 1.3e-6;
- r8k (the same flags, `0.333333_4` on 7 lines of a copy of the particle table, `banked/literals_r8k.txt`):
  `81/81 output arrays bitwise equal -> BITWISE`, so those 7 literals are the only ones that matter for what the fixtures exercise;
- planted failures, in the same log: `the bitwise comparison rejects oracle vs r8 (57/81 ... -> NOT BITWISE)`, `the sp gate rejects a changed
  dtype`, `an empty gcov file is rejected`;
- first call repeated as the last call: BITWISE in all 8 processes; printing on or off: BITWISE in the 3 sets that print;
- every normal run is compared with the committed bank: fixtures, five listings, and the manifest (fixture, harness, ICON file and oracle
  library hashes). A banking run (`FIRST_BANK=1`) only lists differences and ends with `ORACLE_BANKING_RUN_DONE`, not `ORACLE_JOB_DONE`. Any
  edit of the harness files therefore needs a new bank. The oracle library had the same sha256 (`dce423ef...`) in jobs 11932214,
  11932337, 11932360, 11932444, 11932524, 11933273 and 11933320 (nodes g057, g060, g210, g055, g205, g060, g002; line `built oracle` of each log);
- abort arms: `no_graupel: exit 7`, `igscp_4: exit 7`, both with ICON's message `-> STOPS AS EXPECTED`.
The fortran-support library is built with the oracle flags in every build: with default reals promoted its generic
`real2string` is ambiguous (log `oracle-11932197.out`). It supplies message, finish and `set_acc_host_or_device` only.

Instrument checks by hand from the banked numbers (not a reference): Marshall-Palmer rain, q = 1e-3 kg/m3:
720 N0 (pi rho_w N0 / q)^(-7/4) = 20417.5 mm6/m3 (43.1 dBZ), ICON 20417.50774361; two-moment cloud water
1.5 (6/(pi rho_w))^2 q x: largest relative difference 0 over the row; ice changes by the factor 0.2252 between the double below T_melt and
T_melt. inwp_gscp 1 and 3 give the same bytes.

## Translation facts for stage B (gfortran's own expression trees, `-fdump-tree-original` of the scheme file)

The dump of the oracle job is in `/burg-archive/glab/users/pg2328/_icon2_build/nwp_radar_reflectivity/out/oracle_11933320/tree/`.
`banked/minmax_sites.txt` and `banked/libm_calls.txt` come from the oracle object.

| id | Fortran pattern | guard | what the compiler evaluates |
|---|---|---|---|
| T1 | `x**2` | all sites, real and integer | `x*x` |
| T2 | `x**3`: `D_c_fix**3`, `ztc**3` (twice), `(m2s/m3s)**3` | 4 sites | libgcc `__powidf2(x,3)` = `x*(x*x)`; `nn**3` is the integer product 27 |
| T3 | `x**(-p)` with real p: `0.01**(-mu)`, `(...)**(-p_r)`, `(-p_s)`, `(-p_g)` | first-call coefficients, not traced | libm `pow` (also for mu_rain = 0) |
| T4 | `EXP(p*LOG(q))` | rain, snow, graupel, m3s, D_r | libm `log`, one product, libm `exp`; not `pow` |
| T5 | `a*b*c`, sums | everywhere | left to right as written; gfortran only swaps the two operands of a product |
| T6 | `zn0s1*EXP(zn0s2*ztc)` | zn0s1 = 13.5 * 5.65e5 | folded constant 7627500.0 |
| T7 | `LOG(10.0_wp)` | alf | folded constant 2.302585092994046 (nearest double) |
| T8 | `mom_fac*(muD+6.0)*...` | unsuffixed 6.0 ... 1.0 | exact in single precision: no literal effect |
| T9 | `IF (q >= q_crit)` | thresholds | `>=` for every species, but the rain arm tests `q_c > q_crit` (:658): at the exact tie the cloud term counts while rain is treated as outside the cloud |
| T10 | `MAX(MIN(x,a),b)`, `MIN(MAX(x,a),b)` | no NaN reaches them (n >= 0 plus 1e-20; LOG only of masses at or above the threshold) | operand order in the tree differs per site; it matters only for NaN and signed zero. The two-moment fixtures contain inputs -0.0 (12 of 384 cloud masses in t4_mix); they cannot change Z, because every sum starts at +0.0 |
| T11 | `mma(9)`, `mmb(9)` = 0 | the ztc**3 terms | add zero: no effect on a finite sum that is not itself zero |
| L1 | unsuffixed `0.333333` in the particle table | mu of graupel, hail (both types), ice, rain; b_geo of rain: 7 lines of `mo_2mom_mcrph_main.f90` (164, 194, 225, 255, 314, 375, 379) | the single-precision value 0.3333329856395721; the list is complete for what the fixtures exercise (r8k control). `_icon_2mom_tables.PARTICLES` already carries it |

Switches on traced state that stage C must smooth (RULE 5), none of them ported yet: one-moment: the five mass thresholds, the
droplet number floor 1e7, the crystal number cap 250e3, dry / wet at T_melt (ice, snow, graupel), the two temperature clamps
0 and -40, the four clamps of the snow intercept. Two-moment: MAX(.,0) of twelve inputs, the two mean-mass clamps and the threshold per
species, cloud / no cloud around rain, the mu-D branch at cmu3 (both arms have value cmu4 and zero slope there), dry / wet at T_melt.
Not traced: igscp, igscpaer, the presence of optional arrays, luse_mu_Dm_rain.

Facts worth knowing before anyone uses the numbers:
- One-moment cloud ice above T_melt: the crystal number 5 exp(0.304 (T_melt - T)) has no lower limit, so it falls below 1 per m3
  at 5.3 K above melting and Z grows without bound. The largest values in the fixtures, 3.4e11 mm6/m3 (115 dBZ) in g1m0_mix
  and 4.9e11 (117 dBZ) in g1m0_other_constants, are synthetic warm ice of that kind. It is ICON's formula, not an artefact of the oracle.
- The last clamp of the snow intercept, MAX(N0, 8e5) (:379), can never bind: N0 is at least 0.5 hlp >= 3.8e6 before it.

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_radar_reflectivity.py`: `icon_dbz_1mom_constants` and `icon_dbz_2mom_constants`
(host side, Python floats: ICON's first-call SAVE variables plus the scalar arguments; pass the dict as a traced jit argument) and
the kernels `icon_compute_field_dbz_1mom`, `icon_compute_field_dbz_2mom` on arrays `[..., nlev]`. Test:
`tests/atmosphere/test_icon_radar_reflectivity_oracle.py`. Comparison: `port/compare_port.py`.

Existing files touched, none with a change of behaviour: `icon_effective_radius.py` (`_snow_n0` renamed to `icon_snow_n0` at its definition and its one
call), `_icon_2mom_tables.py` (public names `fortran_gamma`, `moment_gamma`), `constants.py` (three new constants). The tests `test_icon_effective_radius.py`,
`test_icon_effective_radius_smooth.py`, `test_icon_2mom_setup_ext.py` and `test_icon_2mom_dmin_wetgrowth.py` pass on 26c1502cb4 (job 11933493: `376 passed`); the two
edited modules have not changed since.

Audit record of the rules. Evidence for every row: the bitwise comparison and the mutant named in the last column (label in
`compare_port.py: MUTANTS`), jobs under HANDOFF.

| rule | source span | emission in JAX | assumed | fails if / not shown | mutants that are caught |
|---|---|---|---|---|---|
| P1 first-call SAVE state (T3) and scalar factors | :173-273, :571-593 | dict of host floats built once per configuration; `math.exp`, float `**`, `fortran_gamma` = glibc `exp`, `pow`, `tgamma`; `x**2` as `x*x`, `D**3` as `D*(D*D)` | the host's glibc gives the oracle's bits (checked on the cluster nodes) | another libm: last-bit differences of the constants | `mom_fac`, `ice_factor_2mom`, `x_c_fix`, `rain_n0`, `graupel_n0` |
| P2 one-moment getters | :178-188 | `icon_1mom_coefficients(config, igscp=...)`; the literals of the routine itself are module constants | `config` is the run's one-moment configuration (it carries mu_rain) | the dict's snow factor for inwp_gscp 3 is 1.0, the routine's is 0.5: the port uses its own | `snow_n0_low`, params files |
| P3 `IF (q*rho >= q_crit)` adding a term | :308-403, :653-674 | `where(cond, z + term, z)`; the two-moment cloud and ice terms add a zero product below the threshold, as ICON does | finite factors | the mu-D factor is infinite at a tuned mu = -1, so the rain term is masked as a whole (review finding 1) | `cloud_`, `rain_`, `ice_`, `snow_`, `graupel_threshold`, `threshold_2mom` |
| P4 droplet number arms | :309-323 | static Python choice on `igscpaer` and on which argument is `None` | | | `surface_number`, `droplet_floor` |
| P5 MIN / MAX (T10) | :311-319, :339, :363, :376-379, :627-650 | `fmax_gf10` / `fmin_gf10` in the operand order of `banked/minmax_sites.txt`; `icon_snow_n0` has its own `fmax` / `fmin`, equal except for NaN and signed zero | no NaN input | NaN input: not ICON input, not compared | `crystal_cap`, `x_min`, `x_max`, `clip_number`, `snow_n0_high`, `snow_n0_cap` |
| P6 `MERGE(dry, wet, T < T_melt)` | :344, :386, :401, :676-694 | `where(t < t_melt, dry, 1)` multiplied where ICON multiplies it | | | `melt_1mom`, `melt_2mom` |
| P7 `EXP(p*LOG(q))` (T4) | :332, :367, :372-373, :384, :386, :401, :663 | `_exp(p * _log(q))`; hooks swapped for glibc in the comparison | | with XLA's functions the result differs in the last bits (below) | `rain_pow`, `snow_exponent` |
| P8 products, sums (T5) | everywhere | left to right as written | no FMA, no algebraic rewriting (the XLA flags of the comparison) | default XLA flags: last bits | `ice_order`, `mu_order` |
| P9 snow intercept | :362-379 | `icon_snow_n0`, hard switches, this routine's limits 0.5, 100, 1e9, 8e5 and `T_melt` | `nn` = 3 as a double: every product of it is exact | | `snow_n0_*` |
| P10 mu-D relation | :658-666 | `rain_mue_dm_relation` (existing), moment ratio in ICON's order | | | `rain_in_cloud`, `mu_order`, mue files |
| P11 optional liquid | :562-566, :635-641 | added only when both arguments are given | | | `liquid` |
| P12 `CALL finish` | :236-240, :265-271 | `ValueError`: scheme number in `icon_dbz_1mom_constants`, missing graupel in the kernel (ICON checks at the first call only) | | | test of the ValueErrors |
| P13 loops over blocks, columns, levels | :280-299, :397-398, :603-622 | none: every cell is computed, the caller slices | cells are independent | cells outside ICON's range are not compared (INTENT(OUT)) | |

Arithmetic the comparison cannot discriminate: `MAX(q, 0)` of the six two-moment masses. A negative mass gives a negative density, which is
below every positive threshold, so the term is zero either way. The clamp is ported; no fixture can show it.

With XLA's own exp / log / tanh and default XLA flags (`compare_port.py --native`, what a user of the module gets) the largest relative
difference from ICON over the 20646 cells is 1.46e-14 (one-moment) and 1.22e-15 (two-moment); limit 1e-12 (vote B12).

## UNCOVERED (never "passing")

From `banked/coverage.txt` (gcov, coverage build including the two abort runs) and the reach report of the job log.

| where | why |
|---|---|
| :351-358 `isnow_n0temp == 1`, :380-382 constant N0 | unreachable: `isnow_n0temp` is a PARAMETER = 2 in `gscp_data.f90:42`. Not ported (vote R1) |
| :206-207 and :340-341, the `fxna` arms | unreachable: `lsuper_coolw` is a local PARAMETER .TRUE. (gfortran removes them, so gcov lists no line). Not ported (vote R1) |
| :379 `MAX(zn0s, 8e5)` | can never bind (above) |
| :377 `MIN(zn0s, 100 hlp)` | binds in `edges` and in `edges_low_threshold`; it only decides the result in the latter, because at ICON's threshold N0 is then also above the 1e9 cap that follows |
| :47-48, :439-441 | argument-descriptor set-up (stride of an array argument), framework |
| :166, :239, :269, :421, :559, :716 (release of a message string) and the MAXVAL / MINVAL of :417, :713, :715 | printing only |

The two `CALL finish` arms (:236-240, :265-271) do run: `banked/abort_cases.txt` holds the exit status and ICON's messages. They map to a
`ValueError` in the port (dispatch rule of CLAUDE.md).

## Votes (Claude / GLM / codex; majority)

Prompt `voteA.md` and codex answer `voteA_codex.out` (job 11932098) are in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_radar_reflectivity/`; the GLM answer is `voteA_glm.txt` there.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| R1 compile-time dead arms: not ported, ICON not patched, listed UNCOVERED | A | A | A | A |
| R2 two-moment init by `init_2mom_scheme_once`, not the whole driver init | A | A | A | A |
| R3 one-moment init by `gscp_set_coefficients(igscp, tune_mu_rain)` | A | A | A | A |
| R4 eight processes (sets of the table above) | A | C: drop inwp_gscp 3 if the mu-D switch is read at every call | A | A |
| R5 fixture design | A | A | B: neighbouring doubles, negative numbers, clamp end points, rain with cloud at the threshold | B, all added |
| R6 two promoted-literal builds (r8 with a declared set, r8k bitwise) | A | A | A | A |
| R7 the two `CALL finish` arms run and checked | A | A | A | A |
| R8 reuse `sb2m/stubs.f90` | A | A | A | A |
| R9 bank the coefficient getters and the mu-D relation | A | A | A | A |
| R10 print how many cells fall on each side of every clamp | A | A | A | A |

R4: the switch is a dummy argument (:438), so GLM's condition holds and set g3m0 is redundant by construction; the majority kept
it, and it shows that inwp_gscp 1 and 3 give the same bytes. GLM also asked for a repeated call per process and for the
coefficient set next to every fixture: both added. The set of arrays expected to differ in the r8 build was written in `fixtures.py`
and committed (b02174cab1) before the first run.

Second vote, with the harness review (prompt `reviewA.md`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| R11 the r8 builds also carry `-fdefault-double-8` (as the two-moment oracle does), so that D-exponent literals and DOUBLE PRECISION stay double and only default REAL is promoted | yes | yes | yes | yes |
| R12 pre-call content of z_radar is -999, as in the other oracles of this batch | yes | yes | yes, with the INTENT(OUT) caveat stated above | yes |

Stage B (B1 to B10: prompts `voteB.md`, `voteB_glm.md`, answers `voteB_codex.out`, job 11933430, and `voteB_glm.answer.txt`; B11, B12: codex in its
two port reviews below, GLM `voteB2_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 module, function and test names; constants as a traced dict | A | A | A | A |
| B2 promote `_snow_n0` to `icon_snow_n0` instead of a private access or a third copy | A | A | A | A |
| B3 one line of public names for GAMMA and `moment_gamma` | A | A | A | A |
| B4 two-moment constants from the existing flat coefficient dict | A | A | A | A |
| B5 one-moment constants from `icon_1mom_coefficients`, the routine's own literals as module constants | A | A | A | A |
| B6 three new constants in `constants.py`; scalar arguments default to what ICON's only caller passes | A | A | A | A |
| B7 interface: `[..., nlev]`, no index ranges, `None` = absent, ICON's silent rules kept, two ValueErrors | A | A | A | A |
| B8 `fmax_gf10` / `fmin_gf10` per site, the snow helper's own `fmax` / `fmin` | A | A | A | A |
| B9 one-line formulas inline | A | A | A | A |
| B10 comparison of all files plus mutants | A, then B | A | B: require 57 files and 81 arrays; a crash is not a caught mutant | B |
| B11 the kernel has no igscp argument, the graupel arm follows from the constants dict | A | A | A | A |
| B12 limit of the comparison with XLA's functions: 1e-12 relative | A | A | A | A |

## Port review (stage B)

codex, first look at 26c1502cb4 (job 11933758, answer `reviewB_codex.out`): FIX. All four findings were right:

| finding | what was done |
|---|---|
| BUG: with the legal namelist values rain_cmu0 = rain_cmu1 = 0, rain_cmu4 = -1 the mu-D factor is infinite; the port multiplied it by zero in rain-free cells: NaN, ICON gives 0 | the rain term is masked as a whole. New test; job 11933782 (`nonvac.py`): it passes now and `FAILS: ... nan location mismatch` on 26c1502cb4 |
| RISK: the bitwise run replaces exp, log and tanh, so a fault in the production functions would pass | `--native` mode and its test |
| RISK: the comparison passes every scalar, so a wrong default argument would pass | test against the scalars the compiled library reported, with each scalar perturbed as a control |
| RISK: empty masks would compare equal | exactly 20646 compared cells are required |

codex, second look at efe2e1b5fc (job 11933798, answer `reviewB2_codex.out`): SHIP, one RISK: the `--native` mode skipped negative reference values
(none exist in the bank): changed to all non-zero values in the next commit.

GLM: the review request (`reviewB2_glm.md`, code of efe2e1b5fc) is in the shared queue as `nwp_radar_reflectivity_reviewB_1`; no answer yet, so there is
no GLM review of the port. Whoever continues reads the answer file first.

## Harness review

Reviewers: codex (jobs 11932361 on dea719123f and 11933211 on 9a5be81dde, answers `reviewA_codex.out`, `reviewA2_codex.out`) and GLM (on
9a5be81dde, answer `reviewA_glm.txt`). codex, first look: FIX, seven findings, all confirmed by reading the code and fixed:

| finding | what was done |
|---|---|
| BUG: the reach report counted the droplet number floor in cases where ICON uses a constant droplet mass; the MAX(.,0) clamps were missing | counted only where ICON applies it; the twelve clamps added |
| BUG: `compare --sp` took a dtype change for an expected difference | shape and dtype changes are structure errors. Checked: one array cast to float32 gives `SP SET MISMATCH` |
| RISK: any non-zero exit passed the abort check | exit status must be 7, the wrapper's own |
| RISK: an empty gcov file passed | at least 50 executed lines per routine required (134 and 98 found). Checked: an empty file gives `NO COVERAGE DATA` and exit 1 |
| RISK: the banked manifest was never read | hashes checked at every run |
| NIT: "no arithmetic", "every presence combination", negative zero | wording corrected, case `noaer_none` added |

codex found the argument mapping, the initialisation, the process isolation and T1-T9, T11, L1 correct, and no further uncovered branch.

codex, second look: six of the seven fixes hold; FIX for these, all changed in aff323c199:

| finding | what was done |
|---|---|
| BUG: the manifest check ignored the harness hashes and a duplicated fixture line | harness hashes checked, file list compared name by name |
| RISK: `FIRST_BANK=1` skipped the comparison and still ended with `ORACLE_JOB_DONE` | the comparison is listed and the run has its own verdict |
| RISK: HANDOFF item 4 read as if the dry-ice factor were cached | reworded |
| NIT: two planted failures and the build failure had no log | planted failures are part of the job; the log is named |

codex, third look (job 11933291 on dba248ac66, answer `reviewA3_codex.out`): the other fixes hold; FIX for three details, all changed in
the next commit: the manifest check now compares the harness file names too, the claim about the init build is limited to what it
tests, and the largest fixture value is corrected. codex, closing look (job 11933345 on d45e11036f, answer `reviewA4_codex.out`): SHIP.

GLM: SHIP on 9a5be81dde, no bug; the later harness edits were not sent to it again. Its points:

| finding | answer |
|---|---|
| RISK: nothing shows that no unset variable is read | the init build above |
| RISK: 50 executed lines is an absolute limit | kept: it only rejects an empty or foreign file; every unexecuted line is listed and the listing is banked |
| NIT: ICON could write -999 itself outside its range | it assigns z_radar only inside the loops |
| NIT: the r8 flags promote all default REAL objects, not only literals | true; r8k shows that nothing but the 7 literals matters here |
| NIT: is ICON's abort message captured? | yes, `run_oracle.py` reads both output streams and requires the text |

## HANDOFF

Branch `feat/icon2-nwp_radar_reflectivity`; job tree `/burg-archive/glab/users/pg2328/_icon2_nwp_radar_reflectivity_job`; logs, prompts and answers in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_radar_reflectivity/` (`submit.sh`: oracle job at the pushed head; `subB.sh NAME "command"`: any
command in the job tree; job ids in `jobs.txt`, `jobsB.txt`).

Done, stage A: the bank comes from job 11933320, verified by job 11933344 on d45e11036f: `compare fix_oracle vs fixtures: 81/81 output arrays bitwise equal
-> BITWISE`, `banked manifest: fixture, harness, ICON file and oracle library hashes agree with this run`, `ORACLE_JOB_DONE`.

Done, stage B, on 601772a094 (later commits touch only this file):
- job 11933914 `port-vs-oracle (hard form, mutant=''): 57 files, 81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE`;
- job 11933915 `mutant control, unchanged source, not jit-compiled: BITWISE on 46 reflectivity files`, `mutants: 29/29 caught; not caught: none`;
- job 11933916 `native exp / log / tanh vs oracle: 20646 cells, largest relative difference 1mom 1.46e-14 ..., 2mom 1.22e-15 ... -> WITHIN 1e-12`;
- job 11933917, the new test file: `11 passed`;
- job 11933918, three test files of the two edited modules and six rule checks (private imports, constants, inline coefficients, saturation, physics
  contracts, parameter specs): `1 failed, 15449 passed, 4 skipped`. The failure is `test_physics_scheme_has_valid_contract[...icon_radar_reflectivity.py]`:
  the module has no `__physics_contract__` yet, which is a stage C item.

Next: stage C (smooth default, contract, parameter spec, gaps, gradients, records). Pointers:
1. The kernels hold the hard forms as `where`, `fmax_gf10`, `fmin_gf10`; `_HARD` is the all-zero `Switches` passed to `icon_snow_n0`, which already has its
   smooth form (temperature clamps and limiters). The list of traced-state switches is under "Translation facts" above.
2. For gradients the masked terms need safe arguments: `_log` of a zero or negative mass sits in an unselected branch (NaN derivative through
   `where`), and the mu-D factor can be infinite at a tuned mu = -1. `Switches.safe` is the existing tool.
3. Every mass threshold is a jump: at q_crit the term goes from 0 to its value there. The cloud-water test inside the rain arm is `>`, all others `>=`.
4. SPEC_MODULES: insert directly after "legoesm.atmosphere.physics.microphysics.fast_sbm.config" (coordinator note).
5. The flags of `docs/icon_port/schemes/nwp_radar_reflectivity.json` and its notes ("to port") are still those of stage A.
6. float32 inputs were not tried.

Open votes: none. OPEN FOR COORDINATOR:
- Stage A asked whether the snow intercept may be shared. Stage B did it in the smallest way (a rename in `icon_effective_radius.py`, no change of
  behaviour). The branch `feat/icon2-nwp_aerosol_cloud_number_coupling` renames three other functions of the same file; the changed lines
  do not overlap. `icon_graupel.icon_snow_sedimentation` still holds its own copy of the formula, as before.
- One-moment cloud ice warmer than about 278 K gets fewer than one crystal per m3 and an unbounded reflectivity (ICON's formula, no floor).
  The hard form keeps it; anyone who uses the diagnostic should know.
