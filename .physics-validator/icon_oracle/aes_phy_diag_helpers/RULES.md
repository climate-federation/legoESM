# ICON AES column helpers (`mo_aes_phy_diag.f90`) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `aes_phy_diag_helpers`. Source: ICON release 2026.10, commit 7de853356c,
`src/atm_phy_aes/mo_aes_phy_diag.f90` (294 lines, four subroutines, no literature reference in the
source). This file is the record of the conversion: scope, translation rules, fixtures, votes, what
is not covered, and the handoff to the next stage. Stage A (this stage) delivers the compiled
oracle and the banked fixtures only; there is no JAX code yet.

## Scope: one row per Fortran routine

Machine-readable copy: `docs/icon_port/schemes/aes_phy_diag_helpers.json`.

| routine (line) | what it does | decision | why |
|---|---|---|---|
| `surface_fractions` (34) | land / open-water / ice-covered-water tile fractions from land mask, lake fraction, sea-ice and lake-ice fraction, clipped to [0, 1]; resets the temperature of a tile that reappears (`ts_tile == cdimissval`) | not applicable - surface comes from repo code (user decision) | The user decided on 2026-12-23 "No - no land model only the atmosphere". Tile fractions and tile temperature are surface-model bookkeeping (lake, sea-ice state); only the surface scheme and the surface part of radiation read them, and none of the other routines of this file do. Same class as the tile routines of the merged turbulence port (`aes_tmx_vdf`). Vote R1: 3 of 3. |
| `droplet_number` (134) | prescribed cloud droplet number [m-3]: a land or a sea number at pressures of 800 hPa and more, decaying aloft as `exp(1 - min(8, 80000/p)^2)` | **port** | New arithmetic, absent from the repo (search below). |
| `get_cvair` (209) | isochoric heat capacity of moist air times the layer air mass, `cv * mair` [J m-2 K-1] | not ported - replaced by repo `icon_nh_column.cv_moist` x `mair` | Reuse rule (user 2026-12-15, "no redundancy"): the repo already has a moist `c_v` (`dynamics/gcm/icon_nh_column.py::cv_moist`), which the ICON-NH column lane uses for the same purpose. It is not equivalent (repo constants, see T9); the difference is measured against the banked oracle output in stage B. Vote R2: 3 of 3. |
| `initialize` (250) | zeroes ICON's per-step heating accumulators `q_phy`, `q_phy_vi` | not applicable - framework | A pure kernel has no shared memory to reset. Vote R3: 3 of 3. |

Search before building (CLAUDE.md RULE 4), run on `origin/main` 5aee8e3658 inside `packages/` and
`src/legoesm/`:
- `grep -rn -i -E 'zprat|cdnc_profile|cn2lnd|cn1sea|acdnc|echam.*droplet|droplet.*profile|droplet_number'`:
  only the Morrison prognostic-droplet switches of the driver. No prescribed droplet-number profile exists.
- `grep -rn -E 'def (cv_moist|cv_moist_icon|get_cvair|cvair|.*cv_air.*)'` and `grep -rn -E 'cv_moist_icon|cvair'`:
  `icon_nh_column.cv_moist` is the only moist-`c_v` function; `icon_tmx.update_energy_tendencies`
  takes `cvair` as a plain input; `icon_aes_graupel.internal_energy` has the expression inline with
  `ci = 2108`. The scout's `cv_moist_icon` does not exist.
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
| T1 | `(MIN(...))**2`, integer exponent | real(8), gfortran 10.2 `-O0`: one `mulsd %xmm0,%xmm0`, no `pow` call | `x * x` |
| T2 | `MIN(8._wp, 80000._wp/p)` (:180) | one `minsd %xmm1,%xmm0` with `xmm0 = 80000/p`, `xmm1 = 8.0` (constants read from `.rodata`): `(r < 8) ? r : 8`, so a NaN ratio gives 8 | hard form `icon_switches.fmin_gf10(r, 8.0)` with `r = 80000/p` first. The operand order cannot be seen in the outputs: `r` is NaN only for NaN `p`, and NaN `p` takes the ELSE branch of :189, which never reads `zprat`; there is no signed-zero tie against 8 |
| T3 | `EXP(1._wp - zprat)` (:190) | real(8) `-O0`: a call to glibc `exp` (one `R_X86_64_PLT32 exp` relocation), glibc 2.28 | bitwise comparison needs the glibc `exp` hook of the existing compare scripts (`cloudice_1mom/port/compare_port.py::glibc_exp_hook`) |
| T4 | `80000._wp/p` with `p = 0`, subnormal, negative, `-0` | IEEE division, ICON has no guard: `+inf` -> `MIN` gives 8; `-inf` or a negative ratio passes `MIN` and is squared | plain division, no clamp. `p = 0` and the smallest positive double are in `dn_default` / `dn_alt`; negative, `-0`, `+-inf`, NaN only in `dn_nonfinite` |
| T5 | `IF (p .LT. 80000._wp) ... ELSE zn2*1.e6_wp` (:189) | branch on TRACED pressure; NaN `p` -> ELSE | hard: `jnp.where(p < 80000, upper, lower)`; RULE 5 switch for stage C (see "Switches") |
| T6 | `lland = sftlf > 0`, `lglac = sftgif > 0`, `IF (lland .AND. .NOT. lglac)` (:170-182) | static surface masks, state-independent (RULE 5 out of scope); NaN, `-0.0`, negative -> false; smallest positive double -> true | exact boolean selection of `(cn1lnd, cn2lnd)` or `(cn1sea, cn2sea)`. A glacier cell with land takes the SEA numbers |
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

## Switches on traced state (RULE 5), for stage C

Read from the formula, not yet run:
1. `IF (p < 80000)` (:189). The two branches meet in value at `p = 80000` (`zprat = 1`, `EXP(0) = 1`),
   only the slope jumps there (zero on the high-pressure side).
2. `MIN(8, 80000/p)` (:180), a kink at `p = 10000 Pa`. Above it the profile is flat
   (`exp(1 - 64)` is about 4e-28).
The land / glacier selection (T6) depends on static masks and is ported exactly.

## Fixtures

Five cases, 48 columns x 40 levels each, `banked/<case>.npz` with keys `in_*` (inputs), `set_*`
(settings and ICON's compiled constants: `set_cvd`, `set_cvv`, `set_clw`, `set_ci`, `set_default_cn`
in every case) and `out_*` (oracle outputs). Arrays are `(ncol, nlev)`, tracers `(ncol, nlev, ntracer)`.

| case | routine | settings | inputs |
|---|---|---|---|
| `dn_default` | `droplet_number` | `set_cn` = ICON's compiled defaults 20/180/20/80 | columns 0-23: levels log-spaced from 1 Pa to a surface pressure of 520-1050 hPa; columns 24-47: all twelve threshold pressures (0, smallest positive double, 1, 10000 and its two neighbouring doubles, 80000/sqrt(8), 80000 and its two neighbours, 101325, 110000 Pa) plus 28 random ones, shuffled. Masks `sftlf`, `sftgif` from {0, -0.0, smallest positive double, -1, 0.5, 1}: columns 0-35 hold all 36 pairs, and the threshold columns hold all four land / glacier truth combinations |
| `dn_alt` | same | `set_cn` = 55.5/220.25/97/41.5: four distinct numbers with `cn1sea > cn2sea` (the defaults have `cn1lnd = cn1sea`, which would hide a swapped land / sea argument) | same design, another seed |
| `dn_nonfinite` | same | the `dn_alt` numbers | nine levels of every column replaced by NaN, +inf, -inf, -0.0, the negative smallest double, -1, -10000, -80000, -110000 Pa; masks from {NaN, +inf, -inf, 0, 1, -0.5}. For the hard limit only. All outputs are finite; negative numbers occur (`p = -inf` gives `zprat = 0` and `EXP(1)`) |
| `cv_default` | `get_cvair` | 6 tracers, slots qv, qc, qi, qr, qs, qg = 1..6 (`mo_advection_utils.f90:362-391`) | log-uniform moist air (qv 1e-6..2.5e-2; each of the five condensates 1e-9..2e-3 and, independently, zero with probability 1/2 in every cell; `mair` 0.5..3000 kg m-2); column 30 dry; 31-36 one species alone; 37 `qv = 1`; 38 species summing to exactly 1; 39 sum 1.5; 40-41 small negative and mixed-sign values; 42-45 `mair` = 0, -0.0, 1e-3, 1e5 |
| `cv_permuted` | same | 9 tracers, slots qv, qc, qi, qr, qs, qg = 7, 3, 9, 1, 4, 6; the three unused slots hold values of 1e2..1e4 | same design, another seed |

Size of the banked data: 249,076 bytes in total (five `.npz` files 244,665 bytes, plus `manifest.txt`,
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
| 11922760 | 135ccec9bb | g207 | final harness, third node. `banked/manifest.txt`, `coverage.txt` and `arithmetic_sites.txt` are this job's files |

The five `.npz` files written by job 11922760 are byte-identical to those of the first banking run
(same sha256 in both manifests), so the bank did not change when the harness gates were fixed.
Decisive lines of job 11922760:

- Fixtures written: `RESULT fixtures 5 cases written to .../out/11922760/fix_oracle`.
- Control `-fdefault-real-8` against oracle: `RESULT compare 5 cases BITWISE`. The two libraries are
  byte-identical (`lib_oracle` and `lib_r8` both have sha256 `873e5533...4870003c`): under the tested
  flags the option changes nothing in the object code, so this control cannot differ. That the option
  reached the compiler is shown by gfortran's warning in the same log, printed between `built oracle`
  and `built r8`: `... NUMERIC_STORAGE_SIZE ... is incompatible with option -fdefault-real-8`. (This
  is not a statement that the sources hold no default-kind real: `mo_kind.f90:111-112` has two,
  `= 1.0`, exact in either kind.)
- Coverage build against oracle: `RESULT compare 5 cases BITWISE`.
- The comparison can fail: `selftest: mutated copy rejected (exit status non-zero): DIFF
  cv_default/out_cvair  RESULT compare 5 cases 1 arrays differ` (one bit of one value flipped).
- Rebuilt outputs against the bank: `banked: RESULT compare 5 cases BITWISE`.
- Both branches are populated: `case dn_default: cells p<80000: 1801 of 1920, land-and-not-glacier
  columns: 15 of 48`; gcov counts over the three droplet cases: land branch 1600, sea branch 4160,
  `p < 80000` 5326, else 434.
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
- droplet numbers `cn*` that are negative, zero or non-finite;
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
| 2-4 | GLM | not obtained: HTTP 429 on seven attempts | the fixture-design review (`review1_glm_prompt_c_UNSENT.txt`) and a re-review of the fixed harness are still owed |

Commits after 135ccec9bb change only `RULES.md` and `banked/manifest.txt` (the manifest of the
final run).

## OPEN FOR COORDINATOR

1. `surface_fractions` is marked "not applicable - surface comes from repo code (user decision)".
   Consequence to be aware of: ICON's tile-fraction rule (three tiles, lake ice, clip to [0, 1], the
   temperature reset of a reappearing tile) is not reproduced anywhere; the repo's
   `compute_tile_fractions` is a different rule. The file is compiled whole, so an oracle for this
   routine would only need a wrapper entry and fixtures if the decision changes.
2. `get_cvair` is not ported; the repo's `cv_moist` uses other constants than ICON (`c_pv - R_v` =
   1384.49 against 1407.95, `c_pw` = 4218 against 4192.66, `c_vd` = 717.59 against 717.60). A lane
   that wants ICON's `cvair` bit for bit (the ICON turbulence port takes `cvair` as an input) cannot
   get it from repo code. Stage B measures the size of the difference; whether a difference of that
   size is acceptable for the ICON lane is a wiring decision.
3. Wiring (not part of this work): the only ICON reader of the droplet number is the cloud optics of
   the AES radiation (`mo_interface_aes_rad.f90:162`); ICON calls `droplet_number` only when the
   radiation time step is positive (`mo_aes_phy_main.f90:196-206`).
4. GLM could not be reached after review round 1 (HTTP 429, seven attempts). Its vote on the eleven
   detail items of vote 3 and its review of the fixture design and of the fixed harness are missing;
   codex alone answered SHIP. The prompt to send is ready (see "Review record").

## HANDOFF

State at the end of stage A (2026-12-23).

- Branch `feat/icon2-aes_phy_diag_helpers`, pushed. Harness as reviewed: commit 135ccec9bb. The
  commits after it touch only this file and `banked/manifest.txt`.
- Trees: edit `/burg-archive/glab/users/pg2328/_icon2_aes_phy_diag_helpers_edit`, job
  `/burg-archive/glab/users/pg2328/_icon2_aes_phy_diag_helpers_job` (detached at the branch head),
  build output `/burg-archive/glab/users/pg2328/_icon2_build/aes_phy_diag_helpers/out/<job>/`, logs,
  prompts, votes and `jobids.txt` in
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_phy_diag_helpers/`.
- Done, with proof:
  - routine table: `docs/icon_port/schemes/aes_phy_diag_helpers.json` (4 rows, all flags false);
  - compiled oracle and fixtures: job 11922760 on 135ccec9bb, `RESULT fixtures 5 cases written`,
    r8 control `RESULT compare 5 cases BITWISE`, coverage build `RESULT compare 5 cases BITWISE`,
    `banked: RESULT compare 5 cases BITWISE`, `RESULT coverage: 0 UNCOVERED lines / branch outcomes
    in the called routines`, `ORACLE_JOB_DONE`;
  - banked data: 249,076 bytes under `banked/`;
  - review: codex SHIP on 135ccec9bb (job 11922766) after three FIX rounds; GLM reviewed the
    wrapper, the stubs, the rules and the gates in round 1 (FIX, all findings handled) and could not
    be reached afterwards (rate limit).
- How to rerun the oracle: commit, push, `git -C <job tree> checkout --detach <sha>`, then
  `sbatch --export=ALL,EXPECT_SHA=<sha> -o <log> <job tree>/scripts/cluster/icon_physics/build_run_aes_phy_diag_oracle.sbatch`
  (about 10 s). It fails unless the rebuilt outputs equal the bank bitwise.
- Next, stage B (hard port):
  1. Port `droplet_number` only. Inputs `pfull (ncol, nlev)`, `sftlf`, `sftgif (ncol,)` and the four
     numbers; output `acdnc`. Rules T1-T7, T11; bitwise on `dn_default`, `dn_alt`, `dn_nonfinite`
     with the glibc `exp` hook and the strict XLA flags. Module location and config name are a vote
     of stage B (the only ICON reader is the cloud optics of the AES radiation).
  2. `get_cvair` is NOT ported (vote R2). Measure `icon_nh_column.cv_moist(tracers, names) * mair`
     against `out_cvair` of `cv_default` and `cv_permuted` (slots in `set_iq`, order qv, qc, qi, qr,
     qs, qg, 1-based) and record the difference per case as a KNOWN DIFFERENCE. The banked
     `set_cvd / set_cvv / set_clw / set_ci` say where it comes from (rule T9).
  3. A one-site mutant must make the comparison fail (for example the land / sea numbers swapped:
     `dn_alt` must notice, `dn_default` alone cannot tell `cn1lnd` from `cn1sea`).
- For stage C: two switches on traced pressure (section "Switches"); the land / glacier selection
  is static and stays exact.
- Open votes: none. Owed: GLM's answer to vote 3 and its review of the fixture design and of the
  fixed harness (prompt ready, see "Review record").
- OPEN FOR COORDINATOR: the four items of the section above.
