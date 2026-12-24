# ICON AES column helpers (`mo_aes_phy_diag.f90`) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `aes_phy_diag_helpers`. Source: ICON release 2026.10, commit 7de853356c,
`src/atm_phy_aes/mo_aes_phy_diag.f90` (294 lines, four subroutines, no literature reference in the
source). This file is the record of the conversion: scope, translation rules, fixtures, votes, what
is not covered, and the handoff to the next stage. Stage A built the compiled oracle and the
banked fixtures, stage B the JAX port in its hard form, stage C the smooth default and the tests.

JAX code: `packages/atmosphere/legoesm/atmosphere/physics/clouds/icon_aes_droplet_number.py`
(standalone kernel: no driver, scheme or radiation path of the repo calls it). Tests:
`tests/atmosphere/test_icon_aes_droplet_number.py`. Comparison and gap scripts: `port/`.

## Scope: one row per Fortran routine

Machine-readable copy: `docs/icon_port/schemes/aes_phy_diag_helpers.json`.

| routine (line) | what it does | decision | why |
|---|---|---|---|
| `surface_fractions` (34) | land / open-water / ice-covered-water tile fractions from land mask, lake fraction, sea-ice and lake-ice fraction, clipped to [0, 1]; resets the temperature of a tile that reappears (`ts_tile == cdimissval`) | not applicable - surface comes from repo code (user decision) | The user decided on 2026-12-23 "No - no land model only the atmosphere". Tile fractions and tile temperature are surface-model bookkeeping (lake, sea-ice state); only the surface scheme and the surface part of radiation read them, and none of the other routines of this file do. Same class as the tile routines of the merged turbulence port (`aes_tmx_vdf`). Vote R1: 3 of 3. |
| `droplet_number` (134) | prescribed cloud droplet number [m-3]: a land or a sea number at pressures of 800 hPa and more, decaying aloft as `exp(1 - min(8, 80000/p)^2)` | **ported**: `icon_aes_droplet_number` | New arithmetic, absent from the repo (search below). |
| `get_cvair` (209) | isochoric heat capacity of moist air times the layer air mass, `cv * mair` [J m-2 K-1] | not ported - replaced by repo `icon_nh_column.cv_moist` x `mair` | Reuse rule (user 2026-12-15, "no redundancy"): the repo already has a moist `c_v` (`dynamics/gcm/icon_nh_column.py::cv_moist`), which the ICON-NH column lane uses for the same purpose. It is not equivalent (repo constants, see T9); the measured difference is in "Known differences". Vote R2: 3 of 3. |
| `initialize` (250) | zeroes ICON's per-step heating accumulators `q_phy`, `q_phy_vi` | not applicable - framework | A pure kernel has no shared memory to reset. Vote R3: 3 of 3. |

Search before building (CLAUDE.md RULE 4), run on `origin/main` 5aee8e3658 inside `packages/` and
`src/legoesm/`:
- `grep -rn -i -E 'zprat|cdnc_profile|cn2lnd|cn1sea|acdnc|echam.*droplet|droplet.*profile|droplet_number'`:
  only the Morrison prognostic-droplet switches of the driver. No prescribed droplet-number profile exists.
- `grep -rn -E 'def (cv_moist|cv_moist_icon|get_cvair|cvair|.*cv_air.*)'` and `grep -rn -E 'cv_moist_icon|cvair'`:
  `icon_nh_column.cv_moist` is the only moist-`c_v` function; `icon_tmx.update_energy_tendencies`
  takes `cvair` as a plain input; `icon_aes_graupel.internal_energy` has the expression inline with
  `ci = 2108`. The scout's `cv_moist_icon` does not exist.
- Repeated at the start of stage B on this branch with
  `grep -rn -i -E 'cdnc|droplet_number|Nc_default|droplet number'`: the repo has a constant
  (`clouds/config.py` `Nc_default`), specified numbers of the microphysics schemes, and the aerosol
  activation paths; still no prescribed pressure profile. Reused by the port: `icon_switches`
  (`Switches.cgt`, `if_`, `fmin_gf10`), `core.smooth` (`max_rel`, `validate_smoothing_width`), and for
  the scripts the glibc hook of `aes_muphys/port/compare_port.py`.
- `grep -rn -E 'def .*(surface_fraction|tile_fraction|open_water_frac)'`: `coupler/tile_fractions.py::
  compute_tile_fractions` is the repo's own tile rule (four tiles including a lake tile, land + lake
  rescaled when above 1, no lake ice, no temperature reset). It is a different rule from ICON's and was
  not compared.

## Oracle

ICON's own code, compiled unchanged from the pinned clone
(`/burg/glab/users/pg2328/icon-model-2026.10`, HEAD and clean `src/` checked by the job): `mo_kind`,
`mo_granules_kind`, `mo_granules_phys`, `mo_physical_constants`, `mo_impl_constants_grf`,
`mo_impl_constants`, `mo_aes_phy_dims`, `mo_aes_sfc_indices`, `mo_aes_cop_config` and
`mo_aes_phy_diag` (sha256 of each in `banked/manifest.txt`).

- `stubs.f90`: stand-ins for the framework modules those files USE (`mo_exception`, `mtime`,
  `mo_vertical_coord_table`, `mo_parallel_config`, `mo_run_config`, `mo_sea_ice_nml`,
  `mo_aes_vdf_config`, `mo_aes_phy_memory`). Storage and configuration only, no arithmetic. The
  memory type holds only the 15 pointer components the file touches, under ICON's names and ranks.
- `oracle_wrapper.f90`: BIND(C) entries. Each one points ICON's field memory at the caller's arrays
  (no copy), sets the dimensions through ICON's `init_aes_phy_dims` and the configuration ICON reads
  from module variables, and calls the ICON routine on one block (`jg = jb = jcs = 1`,
  `jce = nproma = ncol`). `oracle_constants` returns `cvd, cvv, clw, ci` as `mo_aes_phy_diag`
  imports them; `oracle_cop_defaults` calls ICON's `init_aes_cop_config` and returns the default
  droplet numbers. No arithmetic is retyped.
- `fixtures.py` (inputs), `run_oracle.py` (`fixtures`, `compare`, `mutate`, `coverage` modes),
  `scripts/cluster/icon_physics/build_run_aes_phy_diag_oracle.sbatch`.
- Three builds with gfortran 10.2.0: oracle `-O0 -ffp-contract=off`; control `+ -fdefault-real-8`;
  coverage `+ --coverage`. Common flags `-fPIC -cpp -ffree-line-length-none` (the last one because
  `mo_aes_sfc_indices.f90:38` is 139 characters long; it does not touch arithmetic).
- Gates of the job (vote G1): the run stops and the job fails at the first case with a non-finite
  output (cases named `*_nonfinite` excepted) or with an input the oracle call changed (arrays, the
  four droplet numbers, the tracer slots); the job fails if the control or the coverage build differs
  from the oracle build in any byte of any array, if the banked files are missing, or if a rebuilt
  output differs from a banked one (only the literal `BOOTSTRAP=1`, used for a banking run, skips the
  last two). Self-test in every run: a copy of the outputs with ONE bit of one value flipped must be
  rejected by the comparison (`run_oracle.py mutate`).

Build output: `/burg-archive/glab/users/pg2328/_icon2_build/aes_phy_diag_helpers/out/<job id>/`.

## Rules

Pattern, guard (where the rule is claimed), emission. Evidence for T1-T3, T7, T8 is the
disassembly of the oracle object, `banked/arithmetic_sites.txt` (job 11922760; identical in every run).

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `(MIN(...))**2`, integer exponent | real(8), gfortran 10.2 `-O0`: one `mulsd %xmm0,%xmm0`, no `pow` call | `jnp.square(x)` (one multiplication `x * x`) |
| T2 | `MIN(8._wp, 80000._wp/p)` (:180) | one `minsd %xmm1,%xmm0` with `xmm0 = 80000/p`, `xmm1 = 8.0` (constants read from `.rodata`): `(r < 8) ? r : 8`, so a NaN ratio gives 8 | hard form `icon_switches.fmin_gf10(_P_LOW_PA / p, _RATIO_CAP)`. The operand order cannot be seen in the outputs: `r` is NaN only for NaN `p`, and NaN `p` takes the ELSE branch of :189, which never reads `zprat`; there is no signed-zero tie against 8 |
| T3 | `EXP(1._wp - zprat)` (:190) | real(8) `-O0`: a call to glibc `exp` (one `R_X86_64_PLT32 exp` relocation), glibc 2.28 | bitwise comparison needs the glibc `exp` hook of the existing compare scripts (`aes_muphys/port/compare_port.py::glibc_hook`) |
| T4 | `80000._wp/p` with `p = 0`, subnormal, negative, `-0` | IEEE division, ICON has no guard: `+inf` -> `MIN` gives 8; `-inf` or a negative ratio passes `MIN` and is squared | plain division, no clamp. `p = 0` and the smallest positive double are in the three finite cases; negative, `-0`, `+-inf`, NaN only in `dn_nonfinite`. XLA CPU flushes the subnormal `p` to a zero of the same sign, which gives the same ratio (`+-inf`) |
| T5 | `IF (p .LT. 80000._wp) ... ELSE zn2*1.e6_wp` (:189) | branch on TRACED pressure; NaN `p` -> ELSE | hard: `if_(p < 80000, aloft, zn2*1e6)`, which is `jnp.where`; smooth default see "Switches" |
| T6 | `lland = sftlf > 0`, `lglac = sftgif > 0`, `IF (lland .AND. .NOT. lglac)` (:170-182) | static surface masks, state-independent (RULE 5 out of scope); NaN, `-0.0`, negative -> false; smallest positive double -> true | exact boolean selection of `(cn1lnd, cn2lnd)` or `(cn1sea, cn2sea)`. A glacier cell with land takes the SEA numbers. XLA CPU flushes subnormals, so its `5e-324 > 0` is False (measured, job 11931966); `_positive` tests the bits instead: integer view `> 0` and not NaN (vote M4) |
| T7 | `1.e6_wp*(zn1+(zn2-zn1)*(EXP(...)))` and `zn2*1.e6_wp` | disassembly order: `subsd` (`zn2 - zn1`), `call exp`, `mulsd`, `addsd zn1`, `mulsd 1e6` (grouping only, as in T8) | same grouping; do not factor `1e6` out or merge the two branches |
| T8 | `get_cvair` (:232-237) | GROUPING of the sums as written, left to right: `qliq = qc + qr`; `qice = (qi + qs) + qg`; `qtot = (qvap + qice) + qliq`; `cv = ((cvd*(1 - qtot) + cvv*qvap) + clw*qliq) + ci*qice`; `cvair = cv*mair`. Which operand of a single `addsd` / `mulsd` is the destination is the compiler's choice per instruction (it decides only which payload survives when BOTH operands are NaN; not claimed, no fixture has that) | not ported (vote R2); recorded in case a bitwise form is ever asked for |
| T9 | physical constants are taken by MODULE OF IMPORT, never by name | `mo_aes_phy_diag.f90:17` imports `cvd, cvv, clw, ci` from `mo_physical_constants`. Compiled values (job 11922760): `cvd = 717.5999999999999` (0x1.66cccccccccccp+9), `cvv = 1407.95`, `clw = 4192.6641119999995`, `ci = 2106.0`. This `ci` is the sea-ice block value (`mo_physical_constants.f90:198`), NOT the 2108.0 of `mo_aes_thermo.f90:48` / `mo_aes_graupel.f90:72` | compare any repo constant with the banked `set_cvd / set_cvv / set_clw / set_ci` before use. `icon_aes_graupel_constants()["ci"]` (2108) is not this `ci`. Repo values for the measurement of stage B: `c_vd = 717.59`, `c_pv - R_v = 1384.49`, `c_pw = 4218`, `c_pi = 2106` |
| T10 | tracer slots `iqv, iqc, iqi, iqr, iqs, iqg` are run-time indices (`mo_run_config`) | static index picks | species are passed by name; `cv_permuted` banks a 9-slot permuted layout |
| T11 | default droplet numbers | `init_aes_cop_config` (`mo_aes_cop_config.f90:84-87`), compiled and returned: `cn1lnd, cn2lnd, cn1sea, cn2sea = 20, 180, 20, 80` [1e6 m-3] | config fields with these defaults (banked as `set_default_cn`) |
| O1 | module-global field memory `prm_field(jg)%x(jc,jk,jb)` | storage only | `stubs.f90` type; the wrapper pointer-associates the caller's arrays |
| O2 | configuration read from module variables (`aes_cop_config(jg)%cn*`, `aes_phy_dims(jg)%nproma / nlev`, `iq*`) | configuration only | set by the wrapper, the dimensions through ICON's `init_aes_phy_dims` |
| O3 | block loop bounds `jb, jcs, jce` | one block, full range | a kernel has no block loop |

Units, read from the code: `acdnc` is in m-3 (the configured numbers are in 1e6 m-3 = cm-3).
`cvair = cv * mair` is in J m-2 K-1; the comment in `mo_aes_phy_memory.f90:284` says J/kg/K, which is
not what the code computes.

Audit record of the port. Each rule T1-T7 and T11 is exercised by the bitwise comparison of the
whole routine (job 11932332 on fa1efe9a7c, `RESULT port-vs-oracle (hard): 4 fixtures, ALL BITWISE`,
7680 cells). What shows that the comparison would notice a wrong rule: seven copies of the port with ONE
source site changed (same job; the pytest `test_one_site_mutants_are_noticed` asserts which
fixtures notice each mutant, not the cell counts):

| mutant of the port | rule | noticed by (cells that differ) |
|---|---|---|
| cap removed (`80000/p` alone) | T2, T4 | `dn_edges` 459, `dn_nonfinite` 228 |
| cap on the square (`min((80000/p)^2, 64)`) | T1, T2, T4 | `dn_nonfinite` 30 (negative pressures only) |
| `<=` instead of `<` at 80000 Pa | T5, T7 | `dn_edges` 18, `dn_nonfinite` 14 |
| glacier test dropped | T6 | all four: 81 to 360 |
| `cn1sea` read as `cn1lnd` | T6, T11 | `dn_alt` 1227, `dn_edges` 1226, `dn_nonfinite` 1371; not `dn_default` (equal numbers) |
| land and sea swapped | T6 | all four: 414 to 1920 |
| mask test `x > 0` with flushed subnormals | T6 | `dn_default` 56, `dn_alt` 280, `dn_edges` 280 (`dn_nonfinite` holds no subnormal mask) |

Known failure conditions of the rules: T1-T7 are claimed for real(8) and the oracle flags; T3 needs
glibc's `exp`; outside the fixed XLA flags XLA may fuse the multiply and add of T7. What is left of the
agreement with XLA's own `exp` is measured under "Known differences".

## Switches on traced state (RULE 5)

`grep` of the port for comparisons and MIN/MAX on `p` gives two sites, the two of the Fortran. The land /
glacier selection (T6) depends on static masks and is ported exactly.

| site | ICON form | smooth form | width field (default) | largest recorded gap (relative, per cell) | invariant broken |
|---|---|---|---|---|---|
| :189 | `IF (p < 80000)`; the branches meet in value at 80000 Pa, the slope jumps | ICON's two formulas blended with the one-sided C1 weight `Switches.cgt`: ICON's lower branch exactly for `p >= 80000`, cubic ramp down to 78415.8 Pa (`80000 * 0.99 / 1.01`), ICON's upper branch exactly above that level | `comparison_rel_width` (0.01) | 1.06e-2 (`dn_edges`); with ICON's numbers on a 1 Pa sweep 9.4e-3 over land, 7.9e-3 over sea, both near 79324 Pa | none: for `p >= 0` the result stays between `cn1` and `cn2` and monotone in `p`; at `p = -inf` this switch alone gives ICON's result (job 11937559) |
| :180 | `MIN(8, 80000/p)`, a kink at 10000 Pa | `80000 / max_rel(p, 10000, width)`: the same number for `p > 0` outside about 1 % of 10000 Pa, finite value and zero derivative at `p = 0` | `limiter_rel_width` (0.01) | 0.375 (`dn_edges`, land, `cn1 = 0`, where the capped term 9.6e-20 m-3 is the whole output); no bit changes with ICON's numbers | none; a NEGATIVE pressure takes the cap, ICON squares the negative ratio, and `p = -inf` gives NaN where ICON gives a finite number (job 11937559); the hard limit keeps ICON's result for both |

Both widths 0 (`ICON_AES_DROPLET_NUMBER_HARD_LIMIT`) is the hard form. The gap table is written by
`port/smooth_gaps.py` (job 11932081) to `tests/atmosphere/icon_aes_droplet_number_smooth_gaps.json`.
`Switches.min(80000/p, 8)`, the family's form of a MIN, was not usable: it is NaN at `p = 0`
(measured, job 11931966). The only pressure of `dn_alt` inside the 800 hPa band is the double just below 80000 Pa; its stored
entries (5e-16) are the round-off between ICON's two formulas there.

Tests per switch: hard limit bitwise (`test_hard_limit_is_bitwise_icon`), recorded gap
(`test_default_gap_per_column_is_the_recorded_one`), `check_grads` inside each band with a non-zero
derivative that differs from the hard one (`test_gradient_through_each_switch`). In addition
`test_default_is_c1_across_both_bands` samples each band and its edges at 4001 points: the slope changes between two
points by at most 0.142 % (800 hPa) and 0.084 % (100 hPa) of its maximum; it is 98 % and 26 % for the hard form, 50 % and 44 %
for piecewise-linear versions of the two smooth forms (job 11933449), and the test's limit is 2 %.

## Known differences

- "Bitwise" in this file means: with glibc's `exp` (rule T3), which `port/compare_port.py` puts into the port, and the fixed XLA
  flags, which its caller sets in the environment (the pytest does; a run by hand must, see the script's docstring). The kernel as a
  caller gets it uses JAX's `exp`. Its hard form then differs from ICON by rounding (job 11937119 on 151b4e8a58, the same counts as
  the audit's job 11936434; `scripts/audit_probe.py` in the log folder): with default XLA flags in 228 of the 7680 cells (`dn_default`
  28, `dn_alt` 27, `dn_edges` 56, `dn_nonfinite` 117), by at most 7.25e-16 relative; with the fixed flags in 83 cells (6, 6, 15, 56),
  by at most 2.98e-16.
- Smooth default against the hard form: the table above; also in the module docstring.
- When the 100 hPa smoothing can show at all: with ICON's numbers (2e7 m-3 aloft) no bit changes. With a smaller number aloft,
  measured with the fixed XLA flags for 1501 numbers from 1e-4 to 0.1 m-3 at 20001 pressures from 9900.6 to 10100.4 Pa (job
  11937694, `scripts/audit2_probe2.py` in the log folder), a bit changes up to 3.7e-3 m-3 with ICON's land number (180) at
  800 hPa and more, and up to 1.9e-3 m-3 with its sea number (80); at these limits the change is 1.2e-16
  relative. The limit grows in steps with the number at 800 hPa: 1.9e-3 m-3 for 80, 3.7e-3 for 160 and for 180, 7.4e-3 for 360,
  1.5e-2 for 720 (1e6 m-3; job 11937845, same sampling, `scripts/probe_double.py`).
- Non-finite pressure at the smooth default (job 11932966): NaN and +inf give `cn2`, as in ICON (a NaN pressure is therefore
  not visible in the output, in ICON as here); -inf gives NaN, where ICON gives `1e6 (cn1 + (cn2 - cn1) e)`.
- float32, 3 Pa grid 0 to 109998 Pa, land and sea: |float32 - float64| / |float64| per cell at most 2.9e-7 with ICON's
  numbers and 9.2e-6 with those of `dn_edges` (there the 1.4e-19 m-3 output at 10011 Pa) (job 11933449); derivatives finite,
  non-negative and within 0.05 m-3 Pa-1 of float64, the largest being 9.4e3 m-3 Pa-1 (job 11932966).
- `get_cvair` is not ported. `icon_nh_column.cv_moist * mair` against ICON's banked `cvair`, largest relative difference over
  the two `cv_*` cases (job 11937694, by group of columns): 8.04e-4 in the moist-air columns (0-29, 46, 47; qv up to 2.5e-2),
  1.4e-5 in the dry one (30), 6.3e-4 with one species alone (31-36), 8.1e-4 with tiny negative or mixed-sign species (40, 41),
  7.1e-4 with an odd air mass (42-45), and 1.7e-2 in the three columns whose species sum to 1 or more (37 pure vapour, 38, 39).
  So at most 8.1e-4 in 45 of the 48 columns and 1.7e-2 in the other three. Cause: the constants (rule T9).
  `port/compare_port.py` prints the largest value over all columns, over the moist-air ones and of the dry one on every
  run without `--mutants` (vote M9).

## Fixtures

Six cases, 48 columns x 40 levels each, `banked/<case>.npz` with keys `in_*` (inputs), `set_*`
(settings and ICON's compiled constants: `set_cvd`, `set_cvv`, `set_clw`, `set_ci`, `set_default_cn`
in every case) and `out_*` (oracle outputs). Arrays are `(ncol, nlev)`, tracers `(ncol, nlev, ntracer)`.

| case | routine | settings | inputs |
|---|---|---|---|
| `dn_default` | `droplet_number` | `set_cn` = ICON's compiled defaults 20/180/20/80 | columns 0-23: levels log-spaced from 1 Pa to a surface pressure of 520-1050 hPa; columns 24-47: all twelve threshold pressures (0, smallest positive double, 1, 10000 and its two neighbouring doubles, 80000/sqrt(8), 80000 and its two neighbours, 101325, 110000 Pa) plus 28 random ones, shuffled. Masks `sftlf`, `sftgif` from {0, -0.0, smallest positive double, -1, 0.5, 1}: columns 0-35 hold all 36 pairs, and the threshold columns hold all four land / glacier truth combinations |
| `dn_alt` | same | `set_cn` = 55.5/220.25/97/41.5: four distinct numbers with `cn1sea > cn2sea` (the defaults have `cn1lnd = cn1sea`, which would hide a swapped land / sea argument) | same design, another seed |
| `dn_edges` | same | `set_cn` = 0/220.25/15.02/60.07 (vote E1). With `cn1lnd = 0` the capped term `1e6 cn2 exp(-63)` = 9.6e-20 m-3 is the whole output on land, so the cap can be seen; on sea columns `1e6 (15.02 + (60.07 - 15.02))` is not the double `60.07e6`, so `<` and `<=` at 80000 Pa can be told apart. In the other finite cases neither is visible (measured: every capped cell equals `cn1*1e6`) | same design, another seed |
| `dn_nonfinite` | same | the `dn_edges` numbers (vote E3; the `dn_alt` numbers until 2026-12-24) | nine levels of every column replaced by NaN, +inf, -inf, -0.0, the negative smallest double, -1, -10000, -80000, -110000 Pa; masks from {NaN, +inf, -inf, 0, 1, -0.5}. These nine overwrite random levels, so a threshold column of this case no longer holds all twelve threshold pressures (vote E2). For the hard limit only. All outputs are finite and non-negative (`p = -inf` gives `zprat = 0` and `EXP(1)`, i.e. more than `cn2`) |
| `cv_default` | `get_cvair` | 6 tracers, slots qv, qc, qi, qr, qs, qg = 1..6 (`mo_advection_utils.f90:362-391`) | log-uniform moist air (qv 1e-6..2.5e-2; each of the five condensates 1e-9..2e-3 and, independently, zero with probability 1/2 in every cell; `mair` 0.5..3000 kg m-2); column 30 dry; 31-36 one species alone; 37 `qv = 1`; 38 species summing to exactly 1; 39 sum 1.5; 40-41 small negative and mixed-sign values; 42-45 `mair` = 0, -0.0, 1e-3, 1e5 |
| `cv_permuted` | same | 9 tracers, slots qv, qc, qi, qr, qs, qg = 7, 3, 9, 1, 4, 6; the three unused slots hold values of 1e2..1e4 | same design, another seed |

Size of the banked data: 266,963 bytes in total (six `.npz` files 262,463 bytes, plus `manifest.txt`,
`coverage.txt`, `arithmetic_sites.txt`).

## Evidence

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_phy_diag_helpers/oracle<n>_<job>.log`. All runs on
Intel Xeon Gold 6226R nodes with GNU Fortran 10.2.0, glibc 2.28, python 3.11.15, numpy 2.4.3.

| job | commit | node | what it shows |
|---|---|---|---|
| 11922625 | f8ded048d8 | g006 | first banking run: `RESULT fixtures 5 cases written`, both control comparisons `RESULT compare 5 cases BITWISE` |
| 11922628 | 2ac0255afa | g006 | rebuild against the bank: `banked: RESULT compare 5 cases BITWISE` |
| 11922688 | cdb7ad1253 | g064 | same on another node, plus `selftest: mutated copy rejected` |
| 11922747 | b5d779b200 | g006 | same after review round 2 |
| 11922760 | 135ccec9bb | g207 | final harness of stage A, third node |
| 11931951 | 6037697cce | g205 | banking run (`BOOTSTRAP=1`) after votes E1 and E3: `dn_edges` new, `dn_nonfinite` with new numbers |
| 11931961 | 908fcdf4fc | g162 | rebuild against that bank: `banked: RESULT compare 6 cases BITWISE`. `banked/manifest.txt`, `coverage.txt` and `arithmetic_sites.txt` are this job's files |

The five `.npz` files written by job 11922760 are byte-identical to those of the first banking run
(same sha256 in both manifests), so the bank did not change when the harness gates were fixed. The
re-banking of 2026-12-24 left `dn_default`, `dn_alt`, `cv_default` and `cv_permuted` byte-identical
(same sha256 in the manifests of jobs 11922760 and 11931951).
Decisive lines of job 11931961:

- Fixtures written: `RESULT fixtures 6 cases written to .../out/11931961/fix_oracle`.
- Control `-fdefault-real-8` against oracle: `RESULT compare 6 cases BITWISE`. The two libraries are
  byte-identical (`lib_oracle` and `lib_r8` both have sha256 `873e5533...4870003c`): under the tested
  flags the option changes nothing in the object code, so this control cannot differ. That the option
  reached the compiler is shown by gfortran's warning in the same log, printed between `built oracle`
  and `built r8`: `... NUMERIC_STORAGE_SIZE ... is incompatible with option -fdefault-real-8`. (This
  is not a statement that the sources hold no default-kind real: `mo_kind.f90:111-112` has two,
  `= 1.0`, exact in either kind.)
- Coverage build against oracle: `RESULT compare 6 cases BITWISE`.
- The comparison can fail: `selftest: mutated copy rejected (exit status non-zero): DIFF
  cv_default/out_cvair  RESULT compare 6 cases 1 arrays differ` (one bit of one value flipped).
- Rebuilt outputs against the bank: `banked: RESULT compare 6 cases BITWISE`.
- Both branches are populated: `case dn_default: cells p<80000: 1801 of 1920, land-and-not-glacier
  columns: 15 of 48`; gcov counts over the four droplet cases: land branch 2200, sea branch 5480,
  `p < 80000` 7119, else 561.
- The cap is visible: `case dn_edges: ... cells with |80000/p|>8: 1406, of which the output is not
  zn1*1e6: 459` (the land cells); 0 such cells in `dn_default` and `dn_alt`.
- Coverage: `routine droplet_number :134-205 CALLED: 26 executable lines, never executed 0, branch
  outcomes never taken 0`; `routine get_cvair :209-246 CALLED: 13 executable lines, never executed 0,
  branch outcomes never taken 0`. The listing was checked against the raw gcov file: 48 branch
  outcomes in the file, 34 "never executed" (all in the two routines that are not called), 14 taken
  (7 branch points: 5 loops and 2 IFs of the called routines).
- Compiled constants: `ICON compiled constants cvd cvv clw ci: 0x1.66cccccccccccp+9
  0x1.5ffcccccccccdp+10 0x1.060aa033e78e1p+12 0x1.0740000000000p+11`;
  `ICON compiled default cn1lnd cn2lnd cn1sea cn2sea: 20.0 180.0 20.0 80.0`.

## UNCOVERED

Called routines (`droplet_number`, `get_cvair`): no source line and no branch outcome is unreached
(`banked/coverage.txt`: `RESULT coverage: 0 UNCOVERED lines / branch outcomes in the called routines`).

Not exercised, and not visible as a gcov line:
- a partial or empty block range (`jcs > 1`, `jce < nproma`, `jcs > jce`), a second block or domain
  (`jb`, `jg` above 1): framework loop bounds, a kernel has none (vote B3);
- `get_cvair` with non-finite input: no case (the routine has no branch, vote F2);
- NaN payloads: which of two NaN operands survives an addition or a multiplication (rules T7, T8);
- the operand order of the `MIN` at :180: not observable in any output (rule T2);
- droplet numbers `cn*` that are negative or non-finite (zero: `cn1lnd` of `dn_edges`);
- `eval_aes_cop_config`, `print_aes_cop_config`, `init_sfc_indices` (compiled, never called).

Not ported, never executed by the oracle (compiled with the file):
- `surface_fractions` :34-130, 30 executable lines (not applicable - surface comes from repo code);
- `initialize` :250-291, 12 executable lines (not applicable - framework).

## Votes (author / GLM / codex; majority wins)

Vote 2 of 2026-12-23 (prompts and answers in `icon_port_jobs/scope2/aes_phy_diag_helpers/vote2_*`;
codex job 11922610 on commit 5aee8e3658). An earlier vote of a stopped run (`old_run/`) was taken
before the user's scope decision and is not used.

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | `surface_fractions`: A not applicable - surface comes from repo code / B port all / C port the fractions only | A | A | A | A |
| R2 | `get_cvair`: A own kernel in ICON's order / B replaced by repo `icon_nh_column.cv_moist` x `mair`, difference measured | B | B | B | B |
| R3 | `initialize`: A not applicable, not called / B not applicable but called for coverage | A | A | A | A |
| B1 | neighbours: A real `mo_aes_phy_dims`, `mo_aes_sfc_indices`, `mo_aes_cop_config` plus stubs for the framework / B stub those too and type the defaults in Python | A | A | A | A |
| B2 | memory stub: A hand-written type with the touched components / B verbatim extract of ICON's type | A | A | A | A |
| B3 | blocks: A one block, full range / B two blocks and a partial range | A | A | A | A |
| C1 | A bank the compiled `cvd, cvv, clw, ci` and default droplet numbers / B do not | A | A | A | A |
| F1 | droplet fixtures: A three cases as described above / B without `dn_nonfinite` | A | A | A | A |
| F2 | `get_cvair` fixtures: A two cases as described, no non-finite case / B add a NaN case | A | A | A | A |
| F3 | fixtures for `surface_fractions` (only if R1 is B or C) | A | A | no answer | moot (R1 = A) |
| G1 | gate: A fail on non-finite output outside `*_nonfinite`, on any byte of difference in the control or coverage build, on a modified input / B other | A | A | A | A |
| V1 | coverage record: A gcov summary plus per-routine never-executed lines and never-taken branches / B summary only | A | A | A | A |
| N1 | names and locations: A `aes_tmx` convention, sbatch `build_run_aes_phy_diag_oracle.sbatch`, build output outside the worktree / B other | A | A | A | A |

Remarks of the voters that were taken up in the fixtures: codex, "ensure all four Boolean land /
glacier combinations occur at every pressure threshold" (every threshold column holds all twelve
threshold pressures and the 24 threshold columns hold the four combinations); codex, "F2 omits
qtot > 1" (column 39, sum 1.5); GLM, "verify that land > 0 with glacier > 0 occurs" (threshold
columns 26, 28, 29, 32, 34, 35).

Vote 3 of 2026-12-23, details of the fixtures and the harness that vote 2 did not spell out
(`vote3_items.txt`; codex answered inside its review job 11922629). GLM did not answer: its API
returned HTTP 429 "rate limit reached" on seven attempts between about 07:35 and 08:05; the prompt
is kept as `review1_glm_prompt_c_UNSENT.txt`. Author and codex agree on every item, which is a
majority of the three voters.

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | numbers of `dn_nonfinite`: A the four distinct `dn_alt` numbers / B ICON's defaults | A | no answer | A | A |
| D2 | pressure design: A log-spaced columns from 1 Pa to 520-1050 hPa, threshold columns with 28 extra log-uniform pressures in 1..110000 Pa, shuffled, seeds 11/12/13 / B other | A | no answer | A | A |
| D3 | odd values of `dn_nonfinite`: A nine random levels per column and the mask set listed under Fixtures / B other | A | no answer | A | A |
| D4 | `get_cvair` columns, ranges, slots 7,3,9,1,4,6 of 9, seeds 21/22: A as coded / B other | A | no answer | A | A |
| D5 | A real `mo_aes_sfc_indices.f90` and `-ffree-line-length-none` / B stub the module, no flag | A | no answer | A | A |
| D6 | `arithmetic_sites.txt`: A bank it / B keep it in the build output only | A | no answer | A | A |
| D7 | python of the job: A the conda environment of the existing ICON oracle jobs / B another | A | no answer | A | A |
| D8 | drift gate: A every run compares with the bank bitwise and fails otherwise / B none | A | no answer | A | A |
| D9 | key names `set_cn`, `set_default_cn`, `set_iq`, `set_ntracer`, `set_cvd/cvv/clw/ci`: A / B other | A | no answer | A | A |
| D10 | tests in this stage: A none (the job's gates are the check, pytest comes with the port) / B a numpy-only pytest of the manifest now | A | no answer | A | A |
| D11 | job resources 2 CPUs, 8 GB, 20 minutes: A / B other | A | no answer | A | A |

Votes 4 and 5 (codex jobs 11922886, 11922895 of 2026-12-23; GLM on 2026-12-24), after GLM's review of the
fixture design showed that no banked case could see the cap (`vote4_items.txt`, `vote5_items.txt`):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | cap and `<` at 80000 Pa invisible: A new case `dn_edges` with 0/220.25/15.02/60.07 / B list as UNCOVERED | A | A | A | A |
| E2 | threshold pressures overwritten in `dn_nonfinite`: A reword the claim to the finite cases / B re-bank | A | A | A | A |
| E3 | cap on the square, visible at negative pressures only: A list as UNCOVERED / B give `dn_nonfinite` the `dn_edges` numbers / C a fifth case | B | B | B | B |

GLM also answered vote 3 (all eleven items A) in its answer `review1_glm_answer_c.txt`, so vote 3 is A/A/A
on every item; the "no answer" entries above are as recorded at the time.

Vote 6 of 2026-12-24, details of stages B and C (`vote6_items.txt`; codex job 11931991; GLM on the third attempt):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| M1 | place and names: A `physics/clouds/icon_aes_droplet_number.py`, `IconAesDropletNumberConfig`, `ICON_AES_DROPLET_NUMBER_HARD_LIMIT` / B under `physics/radiation/` | A | A | A | A |
| M2 | A ICON's names and units (1e6 m-3) and defaults / B other | A | A | A | A |
| M3 | parameter spec: A numbers and widths "excluded" with a reason / B tunable with bounds | A | A | A | A |
| M4 | subnormal masks: A test the bits / B plain `x > 0`, record the difference / C the caller passes the finished mask | A | A | A | A |
| M5 | smooth `IF (p < 80000)`: A one-sided C1 blend / B C1 maximum inside the exponent | A | A | A | A |
| M6 | smooth `MIN(8, 80000/p)`: A `80000 / max_rel(p, 10000)` / B `Switches.min` (NaN at p = 0) / C leave it hard | A | A | A | A |
| M7 | A two width fields at 0.01 / B one | A | A | A | A |
| M8 | gap: A per cell, relative / B relative to the fixture maximum | A | A | A | A |
| M9 | `get_cvair` difference: A printed by the comparison, recorded here / B also pinned by a test | A | A | A | A |
| M10 | A six one-site mutants with the fixtures that notice them / B one mutant (the seventh, land and sea swapped: vote N4) | A | A | A | A |

Remarks of the voters on vote 6, checked: codex, "at exactly 80000 Pa both branches can be bitwise identical"
(true for the numbers of `dn_default` and `dn_alt`; with those of `dn_edges` and `dn_nonfinite` 18 and 14 cells
notice the mutant); GLM, "the hard limit does
not keep ICON's result for p < 0" (refuted: `dn_nonfinite` holds -1, -10000, -80000 and -110000 Pa and is
bitwise, job 11932332; only the smooth default differs there); GLM, "gap tables carry no pass/fail bound"
(refuted: `icon_gaps.check` compares every column at 1e-6 relative, 1e-12 absolute).

Vote 7 of 2026-12-24, four details settled while handling codex's check, voted afterwards (`vote7_items.txt`;
codex job 11932934; GLM through the shared queue):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| N1 | integer or boolean inputs: A promote to JAX's default float / B raise | A | A | A | A |
| N2 | test tolerances: A `check_grads` order 1, eps, atol, rtol 1e-6 at 79000 and 9990 Pa, gradient above 1e-2 and 1 % away from the hard one; eager/jit rtol 1e-9, atol 0; monotone to 1e-6 m-3 / B other | A | A | A | A |
| N3 | gap table with XLA's own `exp` on both sides: A yes, as the sibling tables / B glibc's | A | A | A | A |
| N4 | seventh mutant, land and sea swapped: A keep / B drop | A | A | A | A |

Vote 8 of 2026-12-24, details settled in stage D (`vote8_items.txt`; codex job 11933102; GLM through the shared queue):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| P1 | a call without a config is tested against the default and the hard config at 79324 Pa over land: A yes / B no | A | A | A | A |
| P2 | the finite-gradient test runs in float32 too: A yes / B float64 only, the probe is enough | A | A | A | A |
| P3 | x64 in the test file: A set by a per-test fixture / B at import, as four sibling oracle tests do | A | A | A | A |
| P4 | non-finite pressure at the smooth default: A say what it gives, no guard / B guard it (which value?) | A | A | A | A |

Vote 9 of 2026-12-24 (`vote9_items.txt`; codex job 11933458; GLM through the shared queue):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | the no-kink test: A 4001 points over 78000-80500 and 9890-10110 Pa, limits 2 % of the largest slope and 1.1 x slope x step / B other | A | A | A | A |
| Q2 | default argument: A the signature's default equals the config's defaults, instead of the call of P1 / B two calls | A | A | A | A |

Votes 10 and 11 of 2026-12-24, after the independent audit of ebd120afe5 found test tolerances without a vote (`vote10_items.txt`,
`vote11_items.txt`; codex jobs 11937090 and 11937104; GLM through the shared queue):

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | relative tolerance 1e-6 in `test_profile_and_masks` (float32 and float64) and, twice, in `test_integer_and_boolean_inputs_are_promoted`; rounding is 1.2e-7 in float32, the smallest error to catch is 1.1e-3 (220 for 220.25): A keep / B other | A | A | A | A |
| R2 | the finite-gradient test samples 12 pressures but was named `..._at_every_pressure`: A keep the name, say so in the docstring / B rename it `..._at_twelve_pressures` / C add a 3 Pa grid | B | B | B | B |
| R3 | any other limit of the test file without a vote? | none | none | the limits of S1 and S2 | voted below |
| S1 | derivative at `p = 0` exactly 0.0: A keep / B a tolerance | A | A | A | A |
| S2 | `cn1 <= N <= cn2` on the 7 Pa grid without slack: A keep / B a rounding slack | A | A | A | A |
| S3 | sample pressures of the profile, gradient and finite-gradient tests and the 7 Pa grid: A keep / B other | A | A | A | A |

## Review record (stage A)

A finding is treated as a hypothesis and checked before any edit.

| round | reviewer, commit | findings | outcome |
|---|---|---|---|
| 1 | codex, 2ac0255afa (job 11922629): FIX | (c1) RULES.md inferred "no default-kind real" from identical library hashes; (c2) the drift gate skipped when no bank was present; (c3) `\|\| true` hid an empty disassembly extract | c1 confirmed (`mo_kind.f90:111-112`), reworded; c2 confirmed by reading, bank now required unless `BOOTSTRAP=1`; c3 confirmed, each routine must yield instructions |
| 1 | GLM, 2ac0255afa, part A (stubs, wrapper, rules): FIX | (g1) rule T8 claimed the operand order of single `addsd` instructions, which the disassembly does not show | accepted as a wording fix: T7/T8 claim the grouping only, NaN payloads listed under UNCOVERED; not measured (no claim about payloads remains). Wrapper layouts, `iq` order, module variables: found clean |
| 1 | GLM, 2ac0255afa, part B (run_oracle.py, gates): FIX | (g2) the r8 comparison cannot differ when the libraries are identical, "the flag never reached the compiler"; (g3) `cn` and `iq` were outside the input-unchanged check; (g4) "no fixture written" untrue for earlier cases; (g5) a mismatch against the bank aborted through `pipefail` before the failure was recorded; (g6) an `assert` guarded the kind check | g2: the second half is REFUTED by the log (gfortran prints its `-fdefault-real-8` warning in the r8 build only), the first half is true and now stated in Evidence; no gate on differing hashes was added (identical is the expected result), instead the comparison got a self-test. g3-g6 confirmed by reading and fixed |
| 2 | codex, cdb7ad1253 (job 11922690): FIX | `BOOTSTRAP` accepted any non-empty value; the self-test ignored the exit status; the condensate description overstated "half of the cells" | all three confirmed and fixed (b5d779b200) |
| 3 | codex, b5d779b200 (job 11922752): FIX | the clean-tree gates ignored a failing `git status`; a reused output directory could keep stale fixture files | both fixed (135ccec9bb): exit status checked, an existing output directory is refused |
| 4 | codex, 135ccec9bb (job 11922766): **SHIP** | none | "No remaining concrete defect identified that would produce or accept an incorrect banked number" |
| 2-4 | GLM, 135ccec9bb, fixture design (`review1_glm_answer_c.txt`): FIX | the claim "every threshold column holds all twelve threshold pressures" is wrong for `dn_nonfinite`; the cap on the square cannot be told apart | both confirmed; led to votes 4 and 5 |

## Review record (stages B and C, port and tests; one check, the full review is stage D)

| reviewer, commit | findings | outcome |
|---|---|---|
| codex, b214d695d5 (job 11932243, `review5_codex_answer.txt`): FIX | (b1) `_positive` read `uint8(255)` as negative; (b2) an int32 pressure truncated the droplet numbers; (b3) two statements in this file contradicted the logs (negative outputs of `dn_nonfinite`; which fixtures see `<=`); (b4) the gap script would drop a column with a NaN hard output; (b5) this file claimed the test asserts the cell counts; the eager/jit test's absolute tolerance hid the 9.6e-20 output; (b6) three rounded numbers | b1, b2 confirmed: new test red on the old code (job 11932316, 3 failed: 2.2e8 and 6e7 instead of 2.2025e8, and a TypeError for boolean masks), green after inputs are promoted to floating point (job 11932331). b3-b6 confirmed by reading the logs, text and scripts corrected; the new gap table equals the stored one byte for byte (job 11932333, `SAME_AS_STORED`) |
| GLM, fa1efe9a7c (shared queue, answered during stage D, `review5_glm_answer.txt`): FIX | three RISK and five NIT findings; the comparison with the logs found clean | see round 1 of the stage D record |

## Review record (stage D)

Before the first round the full set was run again on deedceaee0: job 11932951 `125 passed` (scheme tests and
`test_param_specs.py`); job 11932952 `RESULT port-vs-oracle (hard): 4 fixtures, ALL BITWISE` and the seven mutants of the
comparison with the counts of "Rules"; job 11932953 `SAME_AS_STORED`; job 11932957 `banked: RESULT compare 6 cases BITWISE`,
`ORACLE_JOB_DONE`; job 11932954 `15375 passed, 4 skipped`; job 11932955 `1 failed, 142 passed`; job 11932956
`3 failed, 40 passed` (the same four failures as on the branch base, job 11932207).

| round | reviewer, commit | findings | outcome |
|---|---|---|---|
| 0 | stage D author's own reading, deedceaee0 | the texts did not say what a non-finite pressure or float32 input gives at the default; "at 800 hPa and below" can be read as height | measured (job 11932966), see "Known differences"; texts give the pressure range (6cc1a3c1f8) |
| 1 | codex, 6cc1a3c1f8 (job 11933006, `review6_codex_answer.txt`): FIX; hard form, smooth form and the unchanged existing code found clean | (d1) no test calls the kernel WITHOUT a config inside a band, so a default argument set to the hard form would pass; (d2) the finite-gradient test is float64 only; (d3) importing the test file switches x64 on for every file collected later; (d4) "zero outside 784.2-800 hPa" cuts off 0.4 Pa of the band; (d5) HANDOFF said the later commits touch only this file | d1-d5 confirmed. d1, d2: tests added (a4c68af48a), shown red by the mutants below; d3: the flag is set per test, `x64 before import False after import False` (job 11933057); d4, d5: texts corrected |
| 1 | GLM, on fa1efe9a7c, whose code is the same as 6cc1a3c1f8's (`review5_glm_answer.txt`): FIX | (g1) a jump of value or slope at the edge of a band passes every test; (g2) the gap test may overwrite the stored table and then pass; (g3) a hard switch left somewhere inside a band would go unnoticed; (g4) "1e-27 of cn2" and "1.1 %" are rounded wrongly; (g5) at 9990 Pa "differs from the hard gradient" cannot fail, the hard one is 0; (g6) `test_every_switch_has_a_recorded_gap` reads only the stored table; (g7) `HARD` unused; (g8) the gap script prints the double below 80000 Pa as 80000.000 | g1, g3 confirmed: `test_default_is_c1_across_both_bands` added (fe34bfd470, df4f59c26c). GLM's edges of the lower band (9802 and 10202 Pa) are wrong: `max_rel`'s band is `width * (p + 10000) / 2`, 9900.5 to 10100.5 Pa. g2 refuted: `tests/atmosphere/conftest.py` `_IconGaps._measure` appends a file in pytest's temporary directory to the arguments. g4 confirmed (4e-28, 1.06 %), and 38 % is now 37.5 %. g5 true but harmless: a hard port fails the line before it (non-zero gradient; mutant "MIN left hard at the default"). g6 true, stated below. g7, g8 fixed |
| 2 | codex, eee85f7296 (job 11933409, `review7_codex_answer.txt`): FIX; the mutants, vote results and totals agree with the logs | (d6) a default argument with only the limiter width at 0 would pass; (d7) the float32 error was divided by at least 1 m-3, which hides the 1e-19 outputs; (d8) the float32 case of the finite-gradient test did not use float32 neighbours; (d9) HANDOFF spoke of verdicts that did not exist yet | all confirmed. d6: the signature's default is compared with the config's defaults (vote Q2); d7: measured again per cell, 9.2e-6 instead of 2.9e-6; d8: neighbours and smallest normal number of the tested type; d9: reworded |
| 3 | codex (job 11933908, `review8_codex_answer.txt`) and GLM (`review8_glm_answer.txt`), ebd120afe5: **SHIP**, both | three remarks on wording: the 100 hPa band rounded inward (exact: 9900.4975 to 10100.5025 Pa); the percentages of the no-kink test rounded down (0.1416, 0.0835, 25.88); "between cn1 and cn2" does not hold at -inf | all three correct; left open then, worded exactly in 151b4e8a58 |
| audit | independent audit (stage E) of ebd120afe5: not passed; its re-runs of tests, comparison, gap table, oracle and rule checks agree with the numbers above (jobs 11936187 to 11936193) | (a1) the pull request says "bit for bit" without the condition of rule T3; measured without it: 228 of 7680 cells differ (job 11936434); (a2) two test tolerances without a vote; (a3) the pull request says "finite gradient at every pressure", the test samples 12 | a1: the condition now stands in the pull request, the docstring, the JSON note and "Known differences", the measured size in all of them but the JSON note; a2: votes 10 and 11; a3: test renamed, the pull request says 12 pressures and cites the 3 Pa grid of job 11932966 |
| 4 | codex, b7e469bdff (job 11937317, `review9_codex_answer.txt`): **SHIP** | four remarks on wording: who sets the XLA flags; what the JSON note holds; "up to 37.5 %" is 37.55 % (stored table); the 3 Pa probe ran on another commit than the pull request said | all correct, reworded here, in the docstring and in the pull request; GLM was asked only after that, on the reworded commit |
| 5 | codex (job 11937411, `review10_codex_answer.txt`) and GLM (`review10_glm_answer.txt`), b518092f0b: **SHIP**, both | six remarks on wording. codex: the pull request rounded the 100 hPa band inward and said the smoothing there matters only if the number aloft is 0; this file named two jobs (11932966, 11937348) as cited in the pull request that were not. GLM: the commit of job 11932966 was missing in the pull request; the switch table blamed the NaN at -inf on the 800 hPa switch | all correct. The five that a change of the pull request settles were settled there; the switch table is corrected in the commit after b518092f0b (measured, job 11937559) |
| audit 2 | second independent audit, of b518092f0b: not passed, on two sentences of the pull request; its re-runs agree with the numbers above (jobs 11937610 to 11937616, 11937647), and six more one-site changes of the port are each caught by at least one test (job 11937646) | (a4) "the 100 hPa smoothing can show only if the number aloft is set below about 1e-3 m-3" had no log behind it and is too low: 3.7e-3 with ICON's land number (job 11937694); (a5) the difference of `cv_moist` left out the 1.7e-2 of the three columns whose species sum to 1 or more, and 8.1e-4 of columns 40 and 41 is above the "at most 8.04e-4" given for moist air | both confirmed from the log; corrected in the pull request, here and in the JSON note. No code change |
| 6 | codex, bc4aa6c109 (job 11937785, `review11_codex_answer.txt`): FIX, on the pull request text; the numbers of `cv_moist`, the switch table, the job results and the fixture counts check out | (d10) "can show only if the number aloft is set below about 4e-3 m-3" was given without the numbers at 800 hPa it was measured with (it grows with them); (d11) the 9.6e-20 m-3 quoted there belong to `dn_edges` (220.25 on land), not to ICON's 180; (d12) "nothing in the repo calls it" leaves out the tests and `port/compare_port.py` | all three correct; the pull request, "Known differences" and the head of this file reworded. GLM was asked only after the next row |
| 7 | codex, 980f393411 (job 11938075, `review12_codex_answer.txt`): **SHIP** | four remarks on wording: the measured limits "hold for those two numbers only", although 160 and 180 give the same one; `port/compare_port.py --mutants` does not print the `cv_moist` lines; 7.1e-4, not 7.2e-4, with an odd air mass; the 3 Pa grid ends at 109998 Pa | all correct, reworded here and in the pull request; GLM was asked only after that, on the reworded commit |

Each test can fail. One source change of the port at a time, in a throwaway tree, and the tests that then fail
(job 11933450 on df4f59c26c; the control without a change: `31 passed`):

| change of the port | failing tests (of 31) | which |
|---|---|---|
| default comparison width 0 | 11 | gap, no kink, defaults, gradient |
| default limiter width 0 | 9 | gap, no kink, defaults, finite gradient, gradient |
| IF left hard at the default | 11 | gap, no kink, gradient, oracle mutants |
| MIN left hard at the default | 6 | gap, no kink, gradient |
| comparison width used at half | 6 | gap, gradient |
| blend centred above 800 hPa | 9 | gap, between, gradient |
| derivative through the blend stopped | 4 | no kink, gradient |
| ratio without cap at the default | 4 | gap, finite gradient |
| cn2sea default 85 | 4 | between, defaults, profile |
| glacier test dropped | 8 | gap, hard limit, oracle mutants, profile |
| integer inputs not promoted | 3 | integer |
| mask test x > 0 | 7 | gap, hard limit, oracle mutants, IEEE mask |
| width check dropped | 1 | defaults |
| jit differs from eager by 1e-6 | 11 | gap, jit, gradient, hard limit, oracle mutants |
| default argument = hard form | 1 | defaults |
| default argument: limiter width 0 | 1 | defaults |
| linear ramp at 800 hPa (kinks) | 12 | gap, no kink, gradient, hard limit, oracle mutants |
| piecewise linear maximum at 100 hPa (kinks) | 4 | gap, no kink |
| float32 only: relative MIN of the ratio | 1 | finite gradient |
| 1e6 dropped in the lower branch | 14 | gap, between, hard limit, integer, oracle mutants, profile |

Short names: gap = `test_default_gap_per_column_is_the_recorded_one`; defaults =
`test_defaults_are_icon_s_and_unknown_width_raises`; gradient = `test_gradient_through_each_switch`; no kink =
`test_default_is_c1_across_both_bands`; finite gradient = `test_gradient_is_finite_at_twelve_pressures`
(`..._at_every_pressure` until 151b4e8a58); oracle mutants
= `test_one_site_mutants_are_noticed`; hard limit = `test_hard_limit_is_bitwise_icon`; between =
`test_default_stays_between_cn1_and_cn2`; profile = `test_profile_and_masks`; integer =
`test_integer_and_boolean_inputs_are_promoted`; IEEE mask = `test_positive_is_ieee_for_every_class_of_number`; jit =
`test_eager_vs_jit_parity_at_the_default`.
`test_every_switch_has_a_recorded_gap` checks the stored table, not the port, so no change of the port can fail it.

## OPEN FOR COORDINATOR

1. `surface_fractions` is marked "not applicable - surface comes from repo code (user decision)".
   Consequence to be aware of: ICON's tile-fraction rule (three tiles, lake ice, clip to [0, 1], the
   temperature reset of a reappearing tile) is not reproduced anywhere; the repo's
   `compute_tile_fractions` is a different rule. The file is compiled whole, so an oracle for this
   routine would only need a wrapper entry and fixtures if the decision changes.
2. `get_cvair` is not ported; the repo's `cv_moist` uses other constants than ICON (`c_pv - R_v` =
   1384.49 against 1407.95, `c_pw` = 4218 against 4192.66, `c_vd` = 717.59 against 717.60). A lane
   that wants ICON's `cvair` bit for bit (the ICON turbulence port takes `cvair` as an input) cannot
   get it from repo code. Measured: at most 8.1e-4 relative in 45 of the 48 banked columns, 1.7e-2 in the three whose species
   sum to 1 or more (see "Known differences"); whether that is acceptable for the ICON lane is a wiring decision.
3. Wiring (not part of this work): the only ICON reader of the droplet number is the cloud optics of
   the AES radiation (`mo_interface_aes_rad.f90:162`); ICON calls `droplet_number` only when the
   radiation time step is positive (`mo_aes_phy_main.f90:196-206`).

## HANDOFF

State: stages A to D done, the two independent audits (stage E) of ebd120afe5 and b518092f0b answered (stage R). The review by codex
and GLM runs again until both say SHIP on one commit. That commit and the two answers are named in
`icon_port_jobs/scope2/aes_phy_diag_helpers/verdicts.txt`, written after this file, and in pull request 3073; when that file names the
head of the branch, stage R is finished.

- Branch `feat/icon2-aes_phy_diag_helpers`, pushed. Trees: edit
  `/burg-archive/glab/users/pg2328/_icon2_aes_phy_diag_helpers_edit`, job
  `/burg-archive/glab/users/pg2328/_icon2_aes_phy_diag_helpers_job` (detached at a pushed commit of the branch), oracle build
  output `/burg-archive/glab/users/pg2328/_icon2_build/aes_phy_diag_helpers/out/<job>/`; logs, prompts, answers and
  `jobids.txt` in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_phy_diag_helpers/`. The mutant tree is removed.
- Proof, on b518092f0b (the commits after it change this file and one JSON note only; the same set on 980f393411,
  which differs from the head of the branch in this file only, is in the `r5_head_*` logs and in the pull request). Since df4f59c26c only docstrings, one test name and two JSON notes changed, so
  the mutant table of job 11933450 still holds:
  - tests: job 11937346, `130 passed` (the scheme's 31 and `test_param_specs.py`);
  - hard port: job 11937347, `RESULT port-vs-oracle (hard): 4 fixtures, ALL BITWISE`, the seven mutants each noticed;
  - the same without glibc's `exp`: job 11937353 (see "Known differences");
  - gap table: job 11937348, `SAME_AS_STORED`;
  - oracle rebuilt: job 11937352, `banked: RESULT compare 6 cases BITWISE`, `ORACLE_JOB_DONE`;
  - rule checks: job 11937349 `15375 passed, 4 skipped`; job 11937350 `1 failed, 142 passed`; job 11937351
    `3 failed, 45 passed` (parameter reachability all passed).
- Failing on the branch base 5aee8e3658 too (job 11932207, `4 failed, 37 passed`, the same names):
  `test_no_canonical_formula_reimpl[exner_potential_temperature]` and, in `tests/unit/test_param_collector.py`,
  `test_spec_modules_matches_gate_annotated_set`, `test_seeded_values_recover_defaults`,
  `test_as_dict_respects_declared_finite_bounds`.
- How to rerun: `scripts/submit_all.sh <full sha> <tag> [oracle]` in the log folder submits the whole set on the job tree
  (check it out at that commit first, when no job of this scheme is running); the single commands are in the docstrings
  of `port/*.py` and in the sbatch file.
- Existing files changed by the branch: one line in `packages/ml/legoesm/training/param_collector.py`
  (`SPEC_MODULES`, directly after `legoesm.land.soil_albedo`, as the coordinator asked).
- Open votes: none. OPEN FOR COORDINATOR: the three items of the section above.
