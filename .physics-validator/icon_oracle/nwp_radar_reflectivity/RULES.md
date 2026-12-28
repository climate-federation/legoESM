# ICON radar reflectivity (one-moment and two-moment) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_radar_reflectivity`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, `src/atm_phy_nwp/mo_opt_nwp_reflectivity.f90` (724 lines, sha256
507032f1...55dd516, 2 routines). What it does: the equivalent radar reflectivity factor Z [mm6/m3] of every grid
cell from hydrometeor mass (and number), with the Rayleigh approximation, no attenuation, the Debye approximation
for ice-air mixtures and instantaneous melting at T_melt (below it the factor (rho_w/rho_ice)^2 K_ice/K_w = 0.225,
from T_melt upwards 1). It is a diagnostic: nothing feeds back on the model state.

Status: stages A, B and C done: compiled oracle with fixtures, controls and coverage; JAX port of both routines whose hard form (all smoothing
widths 0) is bitwise equal to the compiled Fortran on every banked number with glibc's exp, log and tanh and fixed XLA flags (with XLA's own functions, as the
module is shipped, within 1.46e-14 relative); smooth differentiable default with recorded gaps, gradient tests, contract and parameter spec. Stages D and E (review of the whole branch by codex and GLM, pull request, two independent audits and their repairs): records below; the verdicts on the final
head are in `verdicts.txt` of the log directory named under HANDOFF. Nothing calls the port.

## Scope: the routine table

`docs/icon_port/schemes/nwp_radar_reflectivity.json`, one row per routine; all four flags are true since stage C.

| routine | decision |
|---|---|
| `compute_field_dbz_1mom` (:42) | ported, `icon_compute_field_dbz_1mom`: cloud, rain, ice, snow for inwp_gscp 1 and 3, plus graupel for inwp_gscp 2 |
| `compute_field_dbz_2mom` (:433) | ported, `icon_compute_field_dbz_2mom`: cloud, rain, ice, snow, graupel, hail for inwp_gscp 4, 5, 6, 7, 8 |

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

Switches on traced state (RULE 5; their smooth forms are the switch table of the stage C section): one-moment: the five mass thresholds, the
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

The emissions below are those of the hard form. Since stage C each `where`, MIN and MAX on the state goes through a helper that returns exactly this
expression at width 0 (switch table of the next section); the comparison passes `ICON_RADAR_REFLECTIVITY_HARD_LIMIT`.

Audit record of the rules. Evidence for every row: the bitwise comparison and the mutant named in the last column (label in
`compare_port.py: MUTANTS`), jobs under HANDOFF.

| rule | source span | emission in JAX | assumed | fails if / not shown | mutants that are caught |
|---|---|---|---|---|---|
| P1 first-call SAVE state (T3) and scalar factors | :173-273, :571-593 | dict of host floats built once per configuration; `math.exp`, float `**`, `fortran_gamma` = glibc `exp`, `pow`, `tgamma`; `x**2` as `x*x`, `D**3` as `D*(D*D)` | the host's glibc gives the oracle's bits (checked on the cluster nodes) | another libm: last-bit differences of the constants | `mom_fac`, `ice_factor_2mom`, `x_c_fix`, `rain_n0`, `graupel_n0` |
| P2 one-moment getters | :178-188 | `icon_1mom_coefficients(config, igscp=...)`; the literals of the routine itself are module constants | `config` is the run's one-moment configuration (it carries mu_rain) | the dict's snow factor for inwp_gscp 3 is 1.0, the routine's is 0.5: the port uses its own | `snow_n0_low`, params files |
| P3 `IF (q*rho >= q_crit)` adding a term | :308-403, :653-674 | `where(cond, z + term, z)`; the two-moment cloud and ice terms add a zero product below the threshold, as ICON does | finite factors | the mu-D factor is infinite at a tuned mu = -1, so the rain term is masked as a whole (review finding 1). Not shown by the bitwise comparison, no fixture has this shape; guarded by `test_dry_cell_stays_dry_when_the_mu_d_factor_is_infinite[hard]` (mutant `rain_mask_reverted`, job 11939125) | `cloud_`, `rain_`, `ice_`, `snow_`, `graupel_threshold`, `threshold_2mom` |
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

Arithmetic the comparison cannot discriminate:
- `MAX(q, 0)` of the six two-moment masses. A negative mass gives a negative density, which is below every positive threshold, so the term is zero either
  way. The clamp is ported; no fixture can show it.
- the mask of the whole two-moment rain term (rule P3), `if_(rain, z + factor q x, z)`. With `z + factor q if_(rain, x, 0)` instead, the comparison still gives `81/81 arrays bitwise,
  20646 reflectivity cells -> ALL BITWISE` (job 11939070), because the two differ only where the mu-D factor is not finite, and no coefficient set of the bank has the shape mu = -1. There
  the second form gives NaN in a dry cell. That ICON gives 0 is read from its IF (:654), not from a compiled run (vote F3). The unit test named in rule P3 checks the mask in the hard form, and the same 0 in the default.

With XLA's own exp / log / tanh and default XLA flags (`compare_port.py --native`, what a user of the module gets) the largest relative
difference from ICON over the 20646 cells is 1.46e-14 (one-moment) and 1.22e-15 (two-moment); limit 1e-12 (vote B12).

## The smooth differentiable default (stage C)

Both kernels take a last static argument `config` (`IconRadarReflectivityConfig`, vote C1). Its default is the smooth form;
`IconRadarReflectivityConfig(**ICON_RADAR_REFLECTIVITY_HARD_LIMIT)`, all widths 0, is ICON's hard form, still bitwise after the change (HANDOFF).

Switch table. "Gap" is `|Z_default - Z_hard| / Z_hard` of a cell, the largest over the fixtures and the synthetic band cells (job 11938389); "scan" is `port/smooth_gaps.py
--sweep`, a grid over the switches at ICON's default constants (votes E3, E4; job 11938390). Its extremes are sampled, not bounds.

| switch (Fortran lines) | ICON's form | smooth form | width, default | largest recorded gap | what it breaks |
|---|---|---|---|---|---|
| mass thresholds, one-moment: cloud, rain, ice, snow, graupel (:308-403) | `IF (q*rho >= q_crit)` add the term | term times a C1 step, 0 at `q_crit`, 1 from `q_crit` + width | `presence_width`, 1e-9 kg/m3 | 1 (the whole term) at `q_crit`; none from 1.1e-8 kg/m3 on | the exact tie: ICON counts it, the default does not |
| mass thresholds, two-moment, six species (:653-674) | the same | the same | the same | 1 at `q_crit` | the same |
| rain in cloud (:658) | `q_c > q_crit`: fixed shape, else mu-D shape | blend of the two factors with the step of the cloud water | the same | both directions. Fixtures, one double above `q_crit`: 0.559 below ICON (-3.6 dB; 6.99e4 against 3.08e4 mm6/m3, `t7_edges [0,63,0]`) and 0.404 above (+1.5 dB; 104.6 against 146.9, `t4x_edges [4,63,0]`, tuned constants). Band cells: 1.662 above for drops of 1.1 mm. Scan at 1e-6 of the band: 0.440 times ICON (-3.6 dB) at a mean diameter of 5.0 mm to 2.970 times ICON (+4.7 dB) at 1.1 mm = cmu3, where the mu-D factor has its largest value, 8.75, against 2.946 in cloud; more than 1.0055 times ICON at sampled diameters from 0.884 to 1.454 mm (job 11938235) | nothing |
| dry or wet ice, both routines (:344, :386, :401, :676-694) | factor 0.2252 for `T < T_melt`, else 1 | blend over the width BELOW `T_melt`; exactly 1 from `T_melt` on | `temperature_width_K`, 0.1 K | 3.440 for this factor alone (4.44 times ICON, +6.5 dB) one double below `T_melt`; with a limit in its band as well 3.4515 in the fixtures and in the scan (4.45 times ICON) | nothing |
| snow temperature clamps (:363) | `MAX(MIN(T - T_melt, 0), -40)` | C1 within half a width of each limit (`icon_snow_n0`, existing) | the same | 1.53e-3 in the fixtures; scan of snow at `T_melt`: 1.82e-3 with this width alone (job 11938235), 3.00e-3 together with the lower limit of the intercept, both below ICON | nothing |
| droplet number floor (:311-319) | `MAX(n, 1e7)` | `max_rel` | `limiter_rel_width`, 0.01 | 2.494e-3 | nothing |
| crystal number cap (:339) | `MIN(250e3, Cooper)` | `min_rel` | the same | 2.506e-3 | nothing |
| snow intercept, limits 0.5 hlp, 100 hlp, 1e9 (:376-378) | MAX, MIN, MIN | `Switches.max`, `.min` (existing) | the same | 1.67e-3 | nothing |
| mean mass, both limits of six species (:627-650) | `MIN(MAX(x, x_min), x_max)` | `min_rel(max_rel(...))` | the same | 2.500e-3 | nothing |

Traced switches that stay as ICON wrote them:
- `MAX(q, 0)` and `MAX(n, 0)` of the twelve two-moment inputs (vote C4): the kinks do not reach Z. For `q <= 0` the term is below the threshold; near
  `n = 0` the mean mass is far above `x_max` and clamped, so the derivative is 0 on both sides. `test_the_clips_at_zero_leave_no_kink` checks Z and
  every derivative at five values around 0 for the six species. Condition: `q_crit` above 3e-20 times the largest mean mass (1.5e-22 kg/m3 for hail); ICON passes 1e-8.
- the mu-D relation at D = cmu3 (vote C5): both arms have the value cmu4 and slope 0 there, so it is C1; tested by the existing
  `test_icon_2mom_setup_ext.py::test_rain_shape_is_c1_at_threshold`.
- `MAX(N0, 8e5)` (:379) goes through the smooth maximum but can never bind (see UNCOVERED), so it has no gradient test; `test_defaults_and_hard_limit` asserts the condition.
- Not in ICON, smooth mode only (vote D1): the denominator of the mean mass is at least q / (4 x_max), so the quotient stops at 4 x_max. This hard maximum never
  reaches Z: from 3 x_max on (the end of the band at the largest legal width) both limits give exactly `x_max` with derivative 0. Without it the forward derivative by the
  number, of size q / (n + 1e-20)^2, can overflow in float32 (job 11937324: NaN in 69 of 3465 sampled cells per species, all with q of 0.056 kg/m3 or more and n of
  3.2e-21 per m3 or less; none with it, job 11937408).
State-independent and therefore exact: igscp, igscpaer, `luse_mu_dm_rain`, the presence of optional arrays.

Refused widths: negative, not finite, `limiter_rel_width` above 1 (vote C1), `temperature_width_K` above 40 (vote C15).
Not smooth: a namelist with rain shape mu = -1 makes ICON's mu-D factor infinite in rain outside cloud; the default is then NaN in the 1e-9 kg/m3 band of
cloud water, where ICON uses its other shape (vote C16; job 11936210: ICON inf at 1e-8, 10747.3 at 1.05e-8; default inf and nan).

Safe arguments: the logarithms of rain, snow and graupel get 1 where the weight of the term is 0; the denominator of the mu-D factor gets 1 where ICON
does not evaluate the factor (rain weight 0 or cloud weight 1; vote C11), so a tuned shape mu = -1 leaves no NaN in the derivatives of dry and
cloudy cells; the crystal number gets 1 where the ice weight is 0 (it underflows in very warm air); the mean mass and the ice term use `stable_div` (vote C10).

Recorded gaps (`port/smooth_gaps.py`, job 11938389 at 933c6fb7e8, votes C6, C7, E1 and E2): 1400 fixture cells differ with `presence_width` alone, 761
with `temperature_width_K`, 915 with `limiter_rel_width`, 2426 of 20646 with all three. The largest gap of any cell is 3.4472 with the temperature width alone
(ice factor and snow clamp together) and 3.4515 with all three (`t4x_edges [3,57,0]`). Most cells with a gap are in the `edges` files, which hold the ties
and the doubles next to them on purpose. The script stops if the default is not 0 where ICON is 0. The reference is the port's hard form with XLA's functions, which is ICON to
1.5e-14 relative. The largest absolute difference is 2.1e9 mm6/m3, for 5e-2 kg/m3 of hail at its largest mean mass just below `T_melt` (ICON 6.05e8, 87.8 dBZ).
The table holds sizes; the printed lines give the sign: with `presence_width` alone 9 fixture cells lie above ICON and 1391 below (job 11938218).
The case `bands` of the table is synthetic, without a compiled reference: three cells inside each band and one outside, 36 entries for 35 switches, because the
rain shape is there at two drop sizes, 0.63 mm (geometric mean of the mass limits) and 1.1 mm (vote E1). Its cap at
100 hlp uses the threshold 1e-13 and `presence_width` 0 (vote C9), because at ICON's threshold that cap decides nothing.

float32 (vote C12): at the band cells, value and every derivative of the default agree with float64 at the same rounded inputs and constants
to 1e-3 relative; in empty cells (no water, mass without number, number without mass, negative masses) they are finite.
In one-moment cloud ice the reverse derivative by temperature overflows in float32 where ice is present above 385 K (at 5e-2 kg/kg; 397 K at 1e-3; job 11935555,
`probe_warm_ice.py`); with a plain division it would do so from 357 K. In float64 it is finite up to 599 K, the end of the scan.
At the limits of the mean mass the ramp has the slope rho / (2 w q) in the mixing ratio (q: mass in kg/m3, w = `limiter_rel_width`), so in float32 its forward derivative by the mixing
ratio overflows for q below 1.47e-39 rho / w (vote D2). Job 11937622, rho = 1, puts the mean mass of 684 cells per width exactly on a limit: the largest mass with a non-finite derivative is
1.16e-20 kg/m3 at w = 1.09e-19 (the smallest legal width is 2^-63 = 1.084e-19), 1.17e-31 at 1e-8, and there is none at 1e-4 and 1e-2. Below the threshold the blend selects 0, so the
derivative is finite at every legal width while `q_crit` is above 1.4e-20 rho; the module docstring says 1e-18, ICON passes 1e-8. Job 11937535, masses from 1e-38 to 0.1 kg/m3: no non-finite Z, reverse or forward derivative at `q_crit` 1e-8 or 1e-30 for seven
widths from 1e-2 to 1e-8 (261954 two-moment cells each), nor for the five one-moment species from 195 to 330 K at the default widths (40392 cells each).
Probe (job 11935655 at cb74eae5ab, `probe_grad.py` in the log directory, not in the repository): on the 18834 cells of the reflectivity fixtures (all files but the
repeated `verbose` and `subrange` cases) Z and its derivatives with respect to every input array are finite in both precisions, in forward and reverse
mode: `{'float64': [18834, 0, 0, 0], 'float32': [18834, 0, 0, 0]}` (cells, then the counts of non-finite values).

### Tests of the default and proof that they can fail

`tests/atmosphere/test_icon_radar_reflectivity_smooth.py` (vote C13): defaults, hard-limit dict and refused widths; recorded gaps, and that each width moves exactly the
band cells of its own switches; `check_grads` (order 1, forward and reverse, step 1e-6 in band units, tolerance 1e-6, vote C8) for the 36 band entries (35 switches), with a
derivative that inside the band is non-zero and differs from the one with that width 0, and outside equals it; the kinks at zero; finite derivatives in empty cells
in float64 and float32; the mu = -1 case; float32 against float64; jit against eager (1e-12 relative, vote C14); liquid on graupel or hail counted like graupel or hail mass, in value and derivative; zero derivative by a vanishing number in float32.

One-site mutants of the port in job-local copies of the tree (`mutantsC.py` in the log directory): jobs 11934861 to 11934864 at ec4fa85f25, where the unchanged copy gives `88 passed`;
the last five rows jobs 11935320 and 11935461 at a44ffc7580 and 11935656 at cb74eae5ab, unchanged copy `89 passed`:

| mutant | tests of this file that fail |
|---|---|
| `presence_width` 2e-9 | defaults; recorded gaps |
| one of the five one-moment thresholds hard at the default (five mutants) | gradient test of exactly that threshold; recorded gaps |
| two-moment thresholds hard | gradient tests of the six thresholds; recorded gaps |
| cloud test around rain hard | gradient test `rain_in_cloud`; recorded gaps |
| ice factor hard | the four melting gradient tests; recorded gaps |
| MIN hard | gradient tests of the crystal cap and the six `x_max`; recorded gaps; float32 |
| MAX hard | gradient tests of the droplet floor and the six `x_min`; recorded gaps; float32 |
| snow intercept hard | gradient tests of its five switches (and others, by NaN); empty cells; recorded gaps |
| logarithm of rain not guarded | empty cells, float64 and float32 |
| plain division in the mean mass | empty cells in float32; 20 of the 35 float32 comparisons |
| mu-D denominator not guarded | the mu = -1 test |
| no `MAX(n, 0)` | the kinks at zero, six species; recorded gaps |
| result 1e-9 different under jit | jit against eager |
| limiter width above 1 accepted | defaults |
| temperature width above 40 K accepted | defaults |
| crystal number not guarded | empty cells, one-moment, float32 |
| plain division in the ice term | empty cells, one-moment, float32 |
| liquid on graupel times 1.0000001 | the liquid test; recorded gaps |

Stage D (`mutantsD.py`, jobs 11937406 and 11937407 at ca32720e6a, unchanged copy `96 passed`):

| mutant | tests of this file that fail |
|---|---|
| denominator of the mean mass not bounded | vanishing number, six species |
| quotient bounded at x_max instead of 4 x_max | gradient and float32 tests of the six `x_max`; recorded gaps |
| plain division in the mean mass | empty cells, two-moment, float32; 20 of the 35 float32 comparisons |
| no derivative by the liquid on hail / on graupel | the liquid test, hail / graupel |
| no `MAX(n, 0)` | empty cells, two-moment; recorded gaps |

Repair after the audit (`mutantsR.py` in the log directory, job 11938394 at 933c6fb7e8, unchanged copy `98 passed`):

| mutant | tests of this file that fail |
|---|---|
| cloud test around rain hard | gradient tests of both `rain_in_cloud` entries; recorded gaps |
| no derivative through the rain shape factor (blend and mu-D relation) | gradient tests of both `rain_in_cloud` entries and of `rain_threshold_2mom` |

Repair after the second audit (`mutantsR2.py` in the log directory, jobs 11939125 to 11939128 at a3b3c9e036): the mask of the rain term, the guard of the mu-D denominator and its two halves, and the guards of the three
logarithms, removed one at a time. Here BOTH test files run; unchanged copy `110 passed`:

| mutant | tests of the two files that fail |
|---|---|
| mask of the rain term reverted to `z + factor q if_(rain, x, 0)` | dry cell at mu = -1, `hard` (`1 failed, 109 passed`) |
| mu-D denominator not guarded | the mu = -1 gradient test |
| both | dry cell at mu = -1, `hard` and `default`; the mu = -1 gradient test |
| mu-D denominator guarded in rain-free cells only, or in cloudy cells only (two mutants) | the mu = -1 gradient test |
| logarithm of rain, snow or graupel not guarded (three mutants) | empty cells, one-moment, float64 and float32 |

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

Stage C (prompts `voteC.md`, `voteC_glm.md`; codex answer `voteC_codex.out`, job 11934400; GLM `voteC_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 config with three width fields (1e-9 kg/m3, 0.1 K, 0.01), not the family's five, two of which would do nothing; refused: a negative width and `limiter_rel_width` above 1 (codex: also one that is not finite; done) | A | A | A | A |
| C2 thresholds: absolute band above `q_crit`, not relative, not below | A | A | A | A |
| C3 ice factor: band below `T_melt`, exact from `T_melt` on | A | A | A | A |
| C4 `MAX(q, 0)`, `MAX(n, 0)` stay hard, with a test that no kink reaches Z | A | A | A | A |
| C5 mu-D relation stays as it is, being C1 | A | A | A | A |
| C6 gap per cell, relative to the cell's hard Z | A | A | A | A |
| C7 synthetic cells inside every band, at 25, 50 and 90 % of it (limiters and snow clamps: positions of vote D5), reference = the hard port | A | A | A | A |
| C8 gradient test: step and tolerance 1e-6, band units; non-zero only required inside the band | A | A | C = A with that wording | A |
| C9 the 100 hlp cap tested with threshold 1e-13 and `presence_width` 0 | A | A | A | A |
| C10 `stable_div` for the mean mass | A | A | A | A |
| C11 mu-D denominator masked where its weight is 0 | A | A | C = A, decided by the smooth weights | A, by the weights |
| C12 float32 test, 1e-3 relative | A | A | A | A |
| C13 file names | A | A | A | A |
| C14 jit against eager 1e-12 | A | A | A | A |
| C15 refuse `temperature_width_K` above 40 K, where the bands of the two snow temperature clamps start to overlap | A | A | A | A |
| C16 a rain shape mu = -1, infinite in ICON itself, is a documented limit of the default, not a refused namelist | A | C: mask the factor in the whole cloud band | A | A |
| C17 float32 derivative of cloud ice above 385 K: documented limit, no second (logarithmic) formula in the smooth mode | A | C: A, plus a test of the limit | A | A |

Stage D (D1: codex in its review `review_D1_codex.out`, job 11937301, GLM in `review_D2_glm.out`; D2 to D7: `voteD_body.md`, codex `voteD_codex.out`, job 11937650, GLM
`voteD_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 bound the denominator of the mean mass in the smooth mode (A), or only document the float32 overflow (B) | A | A | A | A |
| D2 float32 overflow of the forward derivative by the mass at the limits of the mean mass: state the condition (A), refuse such widths (B), or a derivative rule for the shared limiter (C) | A | A | A | A |
| D3 unit tests against closed formulas: 1e-12 relative (Marshall-Palmer rain, ice factor), 43.0 to 43.2 dBZ, 1e-14 relative (droplet number); each scalar default changed by 1 % must change the constants | A | A | A | A |
| D4 gradient test: inside the band larger than 1e-4 and different from the hard switch by more than 1e-4; outside equal to 1e-12 relative or 1e-15 absolute | A | A | A | A |
| D5 position of the band cells: -0.6, 0, 0.6, 1.5 for the limiters; 0.1, 0.2, 0.4, 0.6 and -0.3, 0, 0.3, 0.7 for the snow clamps; base state of `port/smooth_gaps.py` | A | A | A | A |
| D6 special cells of the tests (kinks at zero, empty cells, vanishing number, liquid), exact equality there; refused widths tried at 1.001 times the limit; factor 4 between 0.5 N0 and the unreachable floor | A | A | A | A |
| D7 harness: seeds 20261224, 20261225, 1, 2; shares of zero and negative inputs; at least 50 executed lines per routine; time limits 600 s and 1800 s | A | A | A | A |

Repair after the audit (E1 to E5: `voteE_body.md`, codex `voteE_codex.out`, job 11938334, GLM `voteE_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| E1 a second entry of band cells for the rain shape, at D = cmu3 = 1.1 mm (rho 0.8, rain 1e-3 kg/kg, 280 K, droplets 1e8 per kg; 25, 50, 90 and 150 % of the band) | A | A | A | A |
| E2 the table keeps the size of the gap (vote C6), the printed lines show the sign and the largest value above ICON; not signed values in the table | A | A | A | A |
| E3 the scan at ICON's default constants is a mode of the gap script, run by hand, not by the tests; not a probe outside the repository | A | A | A | A |
| E4 its grids: 4001 masses from 1.1e-8 to 2e-2 kg/m3; 401 rain diameters between the mass limits and 1.1 mm, cloud water at 1e-6, 0.25, 0.5, 0.9, 1 of its band; `T_melt` + 0 to 0.06 K (13), `T_melt` - 40 K within 0.06 K (25), 195 to 330 K (271), `T_melt` - 0.1 K to - 1e-9 K (41); crystal cap within 0.15 K, droplet floor and mean-mass limits within 3 % (61 each) | A | A | A | A |
| E5 docstring: both ends at the default constants, worded as what the scan found (B), or the upper end only (A) | A, then B | A | B | B |

Repair after the second audit (F1 to F4: `voteF_body.md`, codex `voteF_codex.out`, job 11939120, GLM `voteF_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| F1 the test of the dry cell at mu = -1 runs the hard limit and the default, same cell, Z exactly 0; not the hard limit only | A | A | A | A |
| F2 its mutant is a script in the log directory with a row in the mutant tables, like the others; not a mutant test in the repository | A | A | A | A |
| F3 ICON's 0 in that cell is stated as read from the IF; no ninth coefficient set in the bank | A | A | A | A |
| F4 GLM's two wording remarks of round 7 are settled in the repair (docstring, HANDOFF) | A | A | A | A |

C15 and C16 came out of codex's look at the code below (prompt `reviewC2.md`, answer `reviewC2_codex.out`, job 11935554; GLM: `reviewC_glm.md`, answer
`reviewC_glm.answer.txt`). C17: `voteC17.md`, codex job 11937085, GLM `voteC17_glm.answer.txt`; the test asked for by GLM exists in
part: `test_derivatives_are_finite_in_empty_cells` has a cell with ice at 370 K. GLM's variant of C16 would put a wrong mu-D factor (denominator 1) into the blend for every namelist, also ICON's own.

UNASKED: none known. `grep -nE "rtol|atol|eps=|[<>]=? "` over the two test files and `port/` gives, besides these rows: 1e-6 step and tolerance (C8), 1e-3 (C12), 1e-12 jit (C14) and
XLA functions (B12), 57 files / 81 arrays / 20646 cells (B10), the grids of `--sweep` (E4), and the 1e-6 / 1e-12 of the gap table, which CLAUDE.md RULE 5 sets.

codex (and GLM, for the first three) also asked for explicit coverage of the droplet floor, the crystal cap, all mean-mass limits and the snow clamps and limits: every one is a row of the
switch table with its own gradient test, except `MAX(N0, 8e5)`, which is documented as unreachable.

## Port review (stage B)

codex, first look at 26c1502cb4 (job 11933758, answer `reviewB_codex.out`): FIX. All four findings were right:

| finding | what was done |
|---|---|
| BUG: with the legal namelist values rain_cmu0 = rain_cmu1 = 0, rain_cmu4 = -1 the mu-D factor is infinite; the port multiplied it by zero in rain-free cells: NaN, ICON gives 0 | the rain term is masked as a whole. New test; job 11933782 (`nonvac.py`): it passes on efe2e1b5fc and `FAILS: ... nan location mismatch` on 26c1502cb4, both hard forms. From stage C (d5a0acdda6) to 3bea11561d the test called the smooth default only and no longer checked this mask; it runs both forms since a3b3c9e036 (second audit, below) |
| RISK: the bitwise run replaces exp, log and tanh, so a fault in the production functions would pass | `--native` mode and its test |
| RISK: the comparison passes every scalar, so a wrong default argument would pass | test against the scalars the compiled library reported, with each scalar perturbed as a control |
| RISK: empty masks would compare equal | exactly 20646 compared cells are required |

codex, second look at efe2e1b5fc (job 11933798, answer `reviewB2_codex.out`): SHIP, one RISK: the `--native` mode skipped negative reference values
(none exist in the bank): changed to all non-zero values in the next commit.

GLM on the hard port (code of efe2e1b5fc, prompt `reviewB2_glm.md`, answer `reviewB2_glm.answer.txt`): SHIP, no bug. Its points:

| finding | answer |
|---|---|
| RISK: the bank has one species per cell, so the order of the sums and the place of the factor 1e18 are not tested | not so: the `mix` cases hold all species in every cell. Measured: mutant `sum_before_convfac` is `CAUGHT in 16 files` (job 11935547) |
| RISK: `zn0s1`, `zn0s2`, `n0s_fac` come from the configuration and could be tuned away from ICON | they are module constants of `icon_graupel.py` (:281, :314), not configuration fields |
| NIT: an additional banked output of a reflectivity file would be ignored | every banked output is compared now |
| NIT: operand order of the crystal cap | differs from the source only for a NaN temperature, not ICON input (rule P5) |

## Review of the smooth default (stage C)

codex, first look at 086c2a7c5c (job 11935240, answer `reviewC_codex.out`): FIX.

| finding | what was done |
|---|---|
| BUG: mu = -1 and cloud water inside the band: Z not finite where ICON is finite | documented (vote C16) |
| BUG: float32, cloud ice in very warm air: the derivative overflows | crystal number guarded without ice, `stable_div` with ice; the remaining limit, 385 K, is measured and documented |
| BUG: `temperature_width_K` = 1600 is accepted and lets the snow clamps overlap | refused above 40 K (vote C15) |
| RISK: the clip of the number is only invisible for a large enough `q_crit` | condition stated; test for liquid on graupel added |
| RISK: the jit test ran `snow_n0_high` with the wrong constants, comparing zeros | fixed; the test requires Z > 0 |
| NIT: labels of the largest gap, "bit for bit" | reworded |
| NIT: `q < q_crit` was written as `q >= q_crit` with swapped arms | kept: a NaN mass still gives NaN, because the term is factor * q * (0 or x) |

codex, second look at 8fa35b1439 (job 11935554, answer `reviewC2_codex.out`): FIX for two details, both settled in cb74eae5ab: the 385 K limit above (it had asked for a
logarithmic form of the ice ratio; cloud ice above 385 K does not exist, so the limit is documented instead, vote C17), and the condition on `q_crit`, which had left out the band
of the smooth upper limit.

GLM on a44ffc7580 (answer `reviewC_glm.answer.txt`): FIX. No other hard branch and no NaN derivative found with ICON's namelist. Its points:

| finding | answer |
|---|---|
| BUG: with mu = -1 the band gives NaN, not infinity, and the test samples only cloud water 0 and 1e-3 | right about the NaN: measured, wording and code comment corrected in d2598033ec; the limit itself stays documented (vote C16) |
| RISK: the liquid on graupel is dropped without a message when the liquid on hail is absent | ICON's own rule (:562-566), compared bitwise in `t7_lwf_only_graupel`; stated in the module docstring (vote B7) |
| RISK: cloud ice present at 1500 K has a NaN derivative | cloud ice does not exist there; the measured limits, 385 K in float32 and above 599 K in float64, are documented |
| NIT: the check that a width at its limit is accepted cannot fail | it fails if the limit itself is refused |
| NIT: the gap test overwrites the stored table | not so: the `icon_gaps` fixture passes a file of its own temporary directory |
| NIT: the conditions behind the two hard clips and the unreachable floor are not asserted | asserted in d2598033ec |

## Review of the whole branch (stage D)

Done by an agent that did not write the code. Verification set on db23fcb6cb (code as of d2598033ec), before any reviewer was asked:

| job | what | decisive line |
|---|---|---|
| 11937107 | `test_icon_radar_reflectivity_smooth.py` | `89 passed` |
| 11937108 | `test_icon_radar_reflectivity_oracle.py` | `11 passed` |
| 11937109 | comparison, mutant sweep, XLA's functions | `81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE`; `mutants: 30/30 caught; not caught: none`; `WITHIN 1e-12` |
| 11937110 | gap table measured again | `SAME_TABLE` |
| 11937111 | rule checks | `1 failed, 15528 passed, 4 skipped`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, also red without this branch (HANDOFF) |
| 11937141 | `probeD.py` (log directory): Z and every reverse derivative on 18834 fixture cells, for all on/off combinations of the three widths | 0 non-finite values in the seven combinations with at least one width on; with all widths 0 the hard form has non-finite derivatives, as expected (logarithm of 0) |
| 11937200 | `probeD2.py`: derivative of the default along a random direction in all inputs at once, against a central difference with step 1e-7 | `15800 cells, median 1.8e-09 ... max 3.8e-04; above 1e-5: 1275, of them outside the edges files 0`. The edges files sit on the joints, where the second derivative jumps; there the difference quotient itself is off by up to 1.5 (273.15 x 0.01 / 0.1)^2 x 1e-7 x 3.44 = 3.8e-4 |
| 11937159 | lint, the selection of the repository's CI | `All checks passed!` |

Review rounds (prompts `review_D<n>_*_prompt.md`, answers `review_D<n>_*.out` in the log directory):

Round 1, head a818969fc2, codex (job 11937301): FIX. GLM was not asked, because the head changed before the request left the queue.

| finding | what was done |
|---|---|
| BUG: float32, two-moment, 5e-2 kg/kg of hail with 1e-22 per kg: the forward derivative by the number is NaN | right, for all six species (job 11937324); denominator bounded in the smooth mode (vote D1). The first form of the fix also changed the hard mode; the sweep then no longer caught `clip_number` (job 11937356), so the hard form was put back as it was |
| RISK: no test has a tiny positive number | `test_vanishing_number_has_zero_derivative_in_float32`, six species, forward and reverse |
| NIT: the `all_default` entries of `snow_n0_high` have `presence_width` 0 | said in the docstring of `smooth_gaps.py`; as voted (C9) |
| NIT: the liquid test never has liquid on hail | runs for graupel and for hail |

Verification set on ca32720e6a, the code after round 1:

| job | what | decisive line |
|---|---|---|
| 11937401 | `test_icon_radar_reflectivity_smooth.py` | `96 passed` |
| 11937402 | `test_icon_radar_reflectivity_oracle.py` | `11 passed` |
| 11937403 | comparison, mutant sweep, XLA's functions | `81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE`; `mutants: 30/30 caught; not caught: none`; `WITHIN 1e-12` |
| 11937404 | gap table measured again | `SAME_TABLE` |
| 11937405 | rule checks | `1 failed, 15528 passed, 4 skipped`, the same `test_no_canonical_formula_reimpl[exner_potential_temperature]` |
| 11937408 | `probeD3.py`: 3465 pairs of mass (1e-9 to 0.1) and number (1e-40 to 1e12) per species, float32 and float64 | no non-finite Z, reverse or forward derivative |
| 11937409 | lint, the CI selection | `All checks passed!` |
| 11937303 (a818969fc2) | the oracle compiled again from the pinned ICON source | `compare fix_oracle vs fixtures: 81/81 output arrays bitwise equal -> BITWISE`; `banked manifest: ... agree with this run`; `ORACLE_JOB_DONE` |

The first five checks were repeated on dfba7f390c (jobs 11937659 to 11937663) and on 76148cf65d (11937860 to 11937864) with the same decisive lines. Later commits change comments, docstrings and records only.

Round 2, head 36a28f06d4 (the code of ca32720e6a), codex (job 11937472) and GLM (`review_D2_glm.out`): FIX from both. Neither found a wrong sign, unit, constant or order.

| finding | what was done |
|---|---|
| codex BUG: float32, `limiter_rel_width` 2^-62, `presence_width` 0, `q_crit` 1e-21: the forward derivative by the mass of hail overflows | right (job 11937474: `[0, 1, 0]`); range measured, more than 1e11 below ICON's threshold; condition stated in the module docstring (vote D2) |
| codex NIT: the overflow region of round 1 is described too broadly | reworded: "can overflow", with the sampled bounds |
| GLM RISK: `MIN(cooper, znimax)` is ported with the operands swapped, so a NaN temperature gives NaN where ICON gives 250e3 | not so: gfortran emits `minsd` with 250e3 as the destination (`banked/minmax_sites.txt`, offset 58eb), that is `250e3 < cooper ? 250e3 : cooper`, NaN for a NaN temperature. The port follows the compiled code (rule P5). NaN input is not compared |
| GLM RISK: the gap test overwrites the stored table | not so: `icon_gaps` appends the name of a file in its own temporary directory after `--write` (`tests/atmosphere/conftest.py:26-31`); same answer as in stage C |
| GLM NIT: the bound of vote D1 is a third hard maximum, which the docstring does not list | listed |

Round 3, head dfba7f390c (docstring, one comment and records changed), codex (job 11937665): FIX. GLM (`review_D3_glm.out`): SHIP, no bug and no risk; it
confirmed the operand order of `MIN(cooper, znimax)` and did not raise the other risk of round 2 again.

| finding | what was done |
|---|---|
| codex RISK: the bound of vote D2 left out the density: a unit tangent of the mixing ratio is a tangent rho of the mass | right; formula corrected here, the docstring gives a round bound that holds for every density below 70 kg/m3 |
| codex NIT: the derivative by the number is negative | "of size" added; the code comment no longer gives a formula |
| codex NIT: 1.09e-19 is the smallest width sampled, not the smallest legal one | corrected |
| GLM NIT: with a mass near the largest double an intermediate is infinite and the default gives `x_min` where ICON gives `x_max` (reworded here) | no change: not a mass of any atmosphere. GLM also named snow with q rho / ams above 1e123; codex objects that the raw snow intercept falls with the mass at the warm clamp (round 4); not measured |

Round 4, head 76148cf65d (the text changes above), codex (job 11937866): SHIP; GLM (`review_D4_glm.out`): SHIP. Remarks, all settled in the next commit, which changes text only:

| finding | what was done |
|---|---|
| codex and GLM NIT: the bound of 1e-18 kg/m3 in the docstring needs its density condition | "for `rho` below 70 kg/m^3" added |
| codex NIT: jobs 11937659 to 11937663 repeat only the first five checks of the table | said so |
| codex NIT: the snow example of GLM's remark is not supported | corrected in the table of round 3 |

Round 5, head 767da2f7ce (these text changes), codex (job 11938076): SHIP, no findings; GLM (`review_D5_glm.out`): SHIP, one wording NIT (the round 3 table shortens its remark without
saying so), settled above.

The verdicts of the last round are not written here, because that would change the reviewed head: they are in `verdicts.txt` and in the pull request.

## Independent audit (stage E) and its repair

The audit of 767da2f7ce repeated the comparison, the tests, the gap table and the rule checks (jobs 11938163 to 11938168, 11938190, 11938193), found the arithmetic right and failed the
records. Its measurements: job 11938218 (`signedE.py`, the difference with its sign on the fixtures) and job 11938235 (`sweepE.py`, a scan at ICON's default constants).

| finding | what was done |
|---|---|
| BLOCKING: docstring, switch table and pull request said that rain with cloud water in the threshold band is at most 56 % below ICON. 9 fixture cells lie above it (up to +40 %), and at ICON's default constants the default reaches 2.97 times ICON at a mean diameter of 1.1 mm. The table stores sizes, so the sign was lost | right on both counts, measured again with the script of the repository (jobs 11938389 and 11938390). Texts corrected; band cells at 1.1 mm (vote E1), signed output (E2), `--sweep` (E3) |
| the docstring gives 0.153 % for the snow temperature clamps without "in the fixtures"; the scan finds 0.18 % (that width alone) and 0.27 % (with the limiter) | right; the finer grid of `--sweep` finds 0.30 % at `T_melt`, now in the docstring |
| HANDOFF: "later commits touch only this file" is false for stage D | corrected |
| the limit 1 of `limiter_rel_width` was voted in C1, not C15 | corrected in both places |

One more number of the same kind was found in the repair: ice, snow, graupel and hail just below `T_melt` reach 4.45 times ICON, not 4.44, when a limit acts in the same cell.

Round 6, head ff87064d33 (the repair: docstring, gap script, three synthetic cells, records), codex (job 11938450) and GLM (`review_E1_glm.out`): FIX from both, for texts and one printed label; both found the measured
numbers in agreement with the logs.

| finding | what was done |
|---|---|
| codex BUG: "the term is smaller" near its own threshold is not true when another difference acts in the same cell | right (job 11938892: rain of 1.1 mm in the middle of its own band, cloud water at 25 % of its band: 1.331 times ICON). The docstring now names the weight and says that several differences can act on one term |
| codex BUG: ice species "count for more" below `T_melt` is not unconditional | right (same job: snow of 8.8e-4 kg/m3 at `T_melt` - 0.099 K is 0.99941 times ICON, because of the lower limit of the intercept). The docstring now speaks of the ice factor |
| codex RISK: the scan prints the temperature `T_melt` - 1e-9 K as `T_melt` | printed as an offset from `T_melt` |
| codex NIT: 0.88 to 1.45 mm is where the ratio exceeds 1.0055, not 1 | said so in the switch table |
| GLM RISK: the mutant "no derivative through the blend" cannot fail the test `rain_threshold_2mom`, whose cells hold no cloud water | it does (log of job 11938394: `rain_in_cloud rain_in_cloud_1mm rain_threshold_2mom`), because the mutant cuts the derivative of the whole shape factor, the mu-D relation included. The row is renamed |
| GLM NIT: 0.25 % for the limits, but 0.251 % measured | 0.251 % |
| GLM NIT: vote C7 gives 25, 50 and 90 % for every band, the limits use other positions | said so; those positions are in vote D5 |
| GLM NIT: the pull request text was ticked before the verdict | ticked only after it |

Round 7, head 3bea11561d (these text changes), codex (job 11938935) and GLM (`review_E2_glm.out`): SHIP from both. codex NIT: `verdicts.txt` still named the old head (settled there). GLM's two NITs were settled in the
second repair (vote F4): at `T_melt` - 0.1 K itself the ice factor equals ICON's, it is larger only inside the band; the job list in HANDOFF belongs to 933c6fb7e8.

### Second audit and its repair

The audit of 3bea11561d (jobs 11938994 to 11938999, 11939010, 11939070) found the port right and failed one test and two records.

| finding | what was done |
|---|---|
| BLOCKING: the mask of the whole rain term in the hard form (rule P3, first finding of the port review) is guarded by no test. With the mask reverted the hard form gives `Z = [[nan, nan]]` in the dry cell at mu = -1, yet `109 passed` and `ALL BITWISE` (job 11939070). The test of that cell has called the smooth default since stage C, where the guard of the denominator (vote C11) protects the cell as well | right. The test runs both forms (vote F1); with the mask reverted the hard case fails (job 11939125) |
| the port review presents this test as the proof of the fix, which was true only for the code of that date; rule P3 and the list of what the comparison cannot discriminate do not name the mask | right; three places corrected |
| the open wording remarks of round 7 | settled (vote F4) |

Looking for the same defect elsewhere: the other tests of `test_icon_radar_reflectivity_oracle.py` that call a kernel without `config` (rain and graupel against closed formulas, the two ValueErrors) check the default; the hard form of
the same arithmetic is in the bitwise comparison. The guards of the mu-D denominator and of the three logarithms were removed one at a time as well: each removal fails a test (last mutant table).

Round 8, head 27136bf4fa (this repair), codex (job 11939546, `review_F1_codex.out`) and GLM (`review_F1_glm.out`): SHIP from both, no bug, no risk. Asked for another protection of the hard form that neither the bitwise comparison
nor the unit tests guard, both found none. codex NIT: `verdicts.txt` still named the old head (it is written after the answers). GLM NIT: the test checks the mask in the hard form only; in the default it checks the same 0, which stays
without the mask (reworded under "Arithmetic the comparison cannot discriminate").

The verdicts on the head that holds this paragraph are not written here, because that would change it: they are in `verdicts.txt` and in the pull request.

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
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_radar_reflectivity/` (`submit.sh`: oracle job at the pushed head; `subC.sh pin` pins the job tree at
the pushed head, `subC.sh NAME "command"` runs a command there; job ids in `jobs.txt`, `jobsB.txt`, `jobsC.txt`, `jobsD.txt`, `jobsR.txt`, `jobsR2.txt`).

Done, stage A: the bank comes from job 11933320, verified by job 11933344 on d45e11036f: `compare fix_oracle vs fixtures: 81/81 output arrays bitwise equal
-> BITWISE`, `banked manifest: fixture, harness, ICON file and oracle library hashes agree with this run`, `ORACLE_JOB_DONE`.

Done, stage B (hard port) on 601772a094: jobs 11933914 to 11933918; the same comparisons were repeated after stage C changed the code (next list).

Done, stage C, on d2598033ec (the later commits of stage C touch only this file; stage D changed the smooth mode, vote D1, see its verification sets):
- job 11936205, `test_icon_radar_reflectivity_smooth.py`: `89 passed`;
- job 11936206, `test_icon_radar_reflectivity_oracle.py` (hard form bitwise, two mutants, unit tests): `11 passed`;
- job 11936207: `57 files, 81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE`; `mutants: 30/30 caught; not caught: none`;
  `native exp / log / tanh vs oracle: 20646 cells, largest relative difference 1mom 1.46e-14 ..., 2mom 1.22e-15 ... -> WITHIN 1e-12`;
- job 11936208, the gap table measured again: `SAME_TABLE` (byte for byte the committed one);
- job 11936209, the rule checks of the brief: `1 failed, 15528 passed, 4 skipped`. The failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`,
  in two files of `atmosphere/idealized` that this branch does not touch. Job 11934878 ran that test file and `tests/unit/test_param_collector.py` on this branch
  (ec4fa85f25) and on its merge base 3c03e98cc0: `4 failed, 61 passed` with the same four names on both. The three `test_param_collector.py` failures come from the branch's old
  base; main has the repair since fce314a316.

Done, stage D: verification sets before the review and after its fixes, findings and answers: section "Review of the whole branch".

Done, repair after the first audit (the port's code is that of ca32720e6a; since then only its docstring and one comment changed). The jobs of this list ran on 933c6fb7e8; the later commits of that repair, up to
3bea11561d, change the docstring, one printed label of `--sweep` and records, and `verdicts.txt` lists the same jobs on 3bea11561d separately:
- job 11938386, `test_icon_radar_reflectivity_smooth.py`: `98 passed`; job 11938387, `test_icon_radar_reflectivity_oracle.py`: `11 passed`;
- job 11938393, both files with numpy's AVX-512 loops off (GitHub's processors have none): `109 passed`, indicator 0.350248;
- job 11938388: `57 files, 81/81 arrays bitwise, 20646 reflectivity cells -> ALL BITWISE`; `mutants: 30/30 caught; not caught: none`; `WITHIN 1e-12`;
- job 11938389, the gap table measured again: `SAME_TABLE`; all entries but the three new ones are those of job 11934720 (job 11938310: `rest of the table unchanged: True`);
- job 11938390, `--sweep`: `rain, cloud water at 1e-06 of its band: default / ICON from 0.43959 (-3.570 dB) at diameter_mm 4.985717 to 2.96969 (+4.727 dB) at diameter_mm 1.1`;
  `snow, one-moment scheme 2, at and above T_melt: default / ICON from 0.99700`;
- job 11938391, the rule checks: `1 failed, 15528 passed, 4 skipped`, the same `test_no_canonical_formula_reimpl[exner_potential_temperature]`; lint is clean (job 11938433).

Done, repair after the second audit, on a3b3c9e036: the test of the dry cell at mu = -1 runs both forms, docstring and records corrected; votes F1 to F4; mutants in jobs 11939125 to 11939128. The port's code is still that of
ca32720e6a. The verification set on the final head is listed in `verdicts.txt`, job ids in `jobsR2.txt`.

Next: the coordinator's merge. `origin/main` has a rule check this branch does not contain (`tests/test_no_bare_latent_heat.py`); the coordinator's `premerge.sh` runs it.

Open votes: none. OPEN FOR COORDINATOR:
- Stage A asked whether the snow intercept may be shared. Stage B did it in the smallest way (a rename in `icon_effective_radius.py`, no change of
  behaviour). The branch `feat/icon2-nwp_aerosol_cloud_number_coupling` renames three other functions of the same file; the changed lines
  do not overlap. `icon_graupel.icon_snow_sedimentation` still holds its own copy of the formula, as before.
- One-moment cloud ice warmer than about 278 K gets fewer than one crystal per m3 and an unbounded reflectivity (ICON's formula, no floor).
  Hard form and default keep it; anyone who uses the diagnostic should know.
