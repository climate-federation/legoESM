# ICON NWP statistical cloud diagnosis and cloud-condensate FSD: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_cloud_diag_fsd`, ICON release-2026.10-public 7de853356c. Two independent kernels:

* `src/atm_phy_schemes/mo_cloud_diag.f90::cloud_diag`: stratiform cloud cover and liquid water per
  cell, either from relative humidity (`itype_wcld = 1`) or from a Gaussian distribution of the
  saturation deficit whose standard deviation `rcld` comes from the turbulence scheme
  (`itype_wcld = 2`). ICON's interface calls it for `inwp_cldcover = 4`, with `itype_wcld = 2`,
  `p0 = 0`, `je = 1` (`mo_nwp_cldcov_interface.f90:389-418`); the default is `inwp_cldcover = 1`
  (`mo_nwp_phy_nml.f90:217`, `:414`). The only other call site, `mo_cover_cosmo.f90:306`, sits in
  the `icldm_rad = 2` branch, and the interface hard-sets `icldm_rad = 3` (:342).
* `src/atm_phy_schemes/mo_fsd.f90::calculate_fsd_mod`: fractional standard deviation (FSD) of
  in-cloud condensate for the radiation scheme (Ahlgrimm and Forbes 2016, 2017), called at
  `mo_nwp_cldcov_interface.f90:477-499` when `lcalculate_fsd` (default `.FALSE.`).

**State: stages A (compiled oracle, banked fixtures, coverage), B (hard-form JAX port, bitwise) and C
(smooth default, tests, records) are done; stage D (final review by codex and GLM, pull request): see the
review record.** Port:
`packages/atmosphere/legoesm/atmosphere/physics/clouds/icon_cloud_diag_fsd.py` (`icon_cloud_diag`,
`icon_fsd`). Nothing is wired; the only existing file the branch changes is the parameter-module list
(`param_collector.SPEC_MODULES`, one line).

Wherever this file calls the PORT bitwise, it means: hard form, x64, on CPU, with glibc's `exp` and `pow` in place of
JAX's and with the XLA flags given under "Evidence (stage B)". The module as shipped uses JAX's own `exp` and `pow`: then none of the
35 banked output arrays is bitwise, and none is off by more than 5e-14 of its largest value (job 11933998; on the assigned cells only, 11937566).

## Routine table

Every SUBROUTINE / FUNCTION of the scheme's two files (checked with grep on the pinned files: one
routine each). Machine-readable copy: `docs/icon_port/schemes/nwp_cloud_diag_fsd.json`.

| file | line | routine | decision |
|---|---|---|---|
| `src/atm_phy_schemes/mo_cloud_diag.f90` | 47 | `cloud_diag` | port, both `itype_wcld` branches (vote A2); an unknown `itype_wcld` raises in the port (vote A3) |
| `src/atm_phy_schemes/mo_fsd.f90` | 39 | `calculate_fsd_mod` | port |

Called by `cloud_diag` but NOT rows of this scheme (file `mo_thdyn_functions.f90`, group
`nwp_thdyn_functions`, marked "reuse repo, no port" in the scope vote); the oracle compiles ICON's
own versions. In the port (vote F2):

| ICON function | port | difference on the banked fixtures |
|---|---|---|
| `sat_pres_water` (:94) | `icon_switches.tetens_vapor_pressure` | none: the cloud_diag arrays are bitwise equal |
| `spec_humi` (:130) | `icon_aes_graupel.icon_aes_specific_humidity` | none, as above |
| `dqsatdT` (:203) | new, `icon_cloud_diag_fsd._dqsatdT` | none; `icon_aes_graupel.icon_aes_dqsatdT` is fixed to coefficient set 1 and squares with `pow`, so it cannot serve `itype_satpres = 2` |

The coefficient sets of `init_satpres_coeffs` and `uc1`, `ucl`, `uc2` come from
`icon_cloud_cover.icon_cloud_cover_constants`, the only public place that holds both sets.

In ICON's call path but outside the scheme's files: the interface zeroes the diagnosed cloud ice
after `cloud_diag` (`mo_nwp_cldcov_interface.f90:420`), and `nwp_cldcov_sanity_check`
(called at :434, subroutine :512-571; scheme `nwp_slowphys_interface_postproc`) changes `qv_tot`, `qc_tot`,
`qi_tot`, `cc_tot` between the cloud scheme and the FSD call.

Search before building (RULE 4), all in the edit tree at origin/main 5aee8e3658:
`grep -rn -i 'cloud_diag\|calculate_fsd\|mo_fsd\|ahlgrimm' --include='*.py' packages src/legoesm
tests .physics-validator` finds no port of either routine (the hits are the unrelated
`cloud_diagnostic_condensate_scheme` switch, comments citing CAM's `cloud_diagnostics.F90`, a
literature citation in `icon_graupel.py:172` and `itype_icecloud_diag`). Harness code:
`cloud_cover/oracle.py`, `aes_tmx/run_oracle.py` and `cariolle/run_oracle.py` each bind their
own library and there is no shared binding module, so this harness has its own short binding; the thermodynamic base columns ARE reused from
`cloud_cover/fixtures.py::base_columns`.
Stage B repeated the search for the saturation functions: `grep -rn
'spec_humi\|fgqv\|dqsatdT\|vtmpc1\|o_m_rdv' --include='*.py' packages src` and `grep -rn
'tetens_vapor_pressure(' packages` (results: the table above; the look-alikes `_fgew`, `_fgqv` of
`icon_cloud_cover.py` are private to that module).

## Oracle

* Sources: whole, unmodified files written from the pinned commits with `git show <sha>:<path>`
  (vote B6): fortran-support f15d8eb5 `mo_iconlib_kind.F90`, iconmath a66ba16b
  `mo_math_constants.f90`, ICON 7de853356c `mo_kind.f90`, `mo_granules_kind.f90`,
  `mo_granules_phys.f90`, `mo_physical_constants.f90`, `mo_lookup_tables_constants.f90`,
  `mo_thdyn_functions.f90`, `mo_cloud_diag.f90`, `mo_fsd.f90`. No stub, no extraction, no cmake
  (vote A1). Their sha256 are in `banked/manifest.txt`.
* Compiler: gfortran 10.2.0. Builds: `oracle` (`-O0 -ffp-contract=off`), `r8` (the same plus
  `-fdefault-real-8`, the control), `cov` (plus `--coverage`), `dbg` (plus `-g`, only for the
  source-line listing of `banked/minmax_sites.txt`; the job checks that its instruction stream is
  identical to the oracle objects').
* `oracle_wrapper.f90`: BIND(C) entries `oracle_kinds_ok` (ICON `wp`, `rp`, `i4` equal C double /
  double / int), `oracle_satpres` (`init_satpres_coeffs`, called before every `cloud_diag` call
  because the saturation coefficients are run-time variables), `oracle_cloud_diag`, `oracle_fsd`.
  No arithmetic: it converts integer flags to LOGICAL and forwards the arguments as ICON's
  interface passes them (rank-2 arrays on the rank-3 dummies with `je = 1`; `lacc = .FALSE.`).
* `run_oracle.py`: ctypes binding on fresh Fortran-ordered copies; INTENT(IN) arrays are checked
  byte-identical after the call; inputs (as they were before the call) and outputs are banked as
  `in_*` / `out_*` in one `.npz` per call, the call options in `meta.json`.
* Job: `scripts/cluster/icon_physics/build_run_cloud_diag_fsd_oracle.sbatch`
  (`sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<sha>`); it refuses another
  commit or a tree with modified or untracked files (vote R2), and compares
  a new run against the banked fixtures when they exist.

## Fixture design (votes A2-A16, B1-B4, C1-C2, D1-D8)

The profile arrays are 32 columns x 14 levels (448 cells), level 0 at the top; `rcld` is
32 x 15 (half levels; the routine reads the first 14), `ps` and the stratocumulus flag have one
value per column. All are seeded (`fixtures.py`). Column and level numbers in this file are
0-based array indices unless marked 1-based. 23 calls are banked: 12 of `cloud_diag`, 11 of `calculate_fsd_mod`.
The output buffers are pre-filled with sentinels (clc -1, clwc -3, fsd -9).

`cloud_diag` (pointwise; one input set, seed 11, plus a split-pressure twin):

* Pressure, temperature and cloud water (45 % of the cells cloudy) are the cloud-cover
  generator's columns. Humidity: 60 % of the cells within +-4 capped standard deviations of
  saturation, 40 % at relative humidity 0.3-1.4. `rcld`: 20 % exactly 0, 7 % negative, 15 % above
  the cap `zsig_max = 1e-3`, 5 % exactly the cap, the rest `1e-6..1e-3`.
* Exact ties (votes A6, B2, D3), column 0, levels 0-11, in four groups of three cells (qv one ulp
  below the tie, the tie, one ulp above): `dq = 0` with `rcld = 0` (the `sig <= 0` branch:
  `SIGN(1, dq)` at zero); `dq = 0` with `rcld = 2**-10`; `q = -q_crit` with `q_crit = 1.6`;
  `q = zq_max` with `zq_max = 1.6`. The cells are the same in every `cloud_diag` fixture, so
  the lower tie is a tie wherever `q_crit = 1.6` (`cd_gauss_base`, `_clc075`, `_satpres_ifs`,
  `_split_pressure`) and the upper one wherever also `clc_diag = 0.5` (the same without
  `_clc075`); the sub-domain calls do not include column 0. The checks below run on
  `cd_gauss_base`. They are placed without the oracle: at `T = tmelt` and
  `qc = 0` the `EXP` argument is exactly 0, so `qs = rdv*c1es/(p - o_m_rdv*c1es)` is four IEEE
  operations that numpy repeats exactly, and a whole-pascal pressure is searched for which
  `qv = qs + target` satisfies `qv - qs == target`. The fixture step fails unless the numpy
  replica of `dq` equals the target at the tie and the ORACLE OUTPUTS bracket it: `clc` 0 / 1 / 1
  and `clwc` -0.0 / +0.0 / > 0 for `dq = 0` with `rcld = 0`; `clc` below / equal / above
  `clc_diag`; `clc` 0 / 0 / > 0 and `clwc` +0 / +0 / > 0 at `q = -q_crit`; `clc` < 1 / 1 / 1 at
  `q = zq_max`. The RH branch reads the same cells (same `dq`, computed before the branch).
* Variants, one change each from the base (Gaussian, DWD saturation coefficients,
  `clc_diag = 0.5`, `q_crit = 1.6`, full domain, `p0 = 0`): `cd_gauss_base`,
  `cd_gauss_qcrit_low` (0.6), `cd_gauss_qcrit_high` (2.6; the ends of ICON's ensemble
  perturbation range), `cd_gauss_clc075`, `cd_gauss_satpres_ifs` (`itype_satpres = 2`),
  `cd_gauss_subdomain` (columns 3..30, levels 4..14, 1-based), `cd_gauss_split_pressure`
  (`p0 = floor(p/1000)*1000`, `pp = p - p0`), and `cd_rh_base`, `cd_rh_clc075`,
  `cd_rh_satpres_ifs`, `cd_rh_subdomain`, `cd_rh_split_pressure` for the RH branch.

`calculate_fsd_mod` (seed 21): log-uniform condensate with exact zeros, cloud cover in six
classes (exactly 0, below 0.001, 0.001-0.1, 0.1-0.95, 0.95-1, exactly 1), layer depths 0.3 m to
4 km, total water up to 40 g/kg, 12 of 32 columns flagged stratocumulus. Constructed columns:
cloud-cover ties 0.001 / 0.1 / 0.95 with one-ulp neighbours (column 1); condensate ties at
`zcldlim` (column 2); an almost clear column whose convective condensate exceeds the column sum
(column 3); three columns whose top-down and bottom-up column sums differ by at least 2 ulp
(columns 5-7, vote C1). Variants, one change each from the base (ice FSD on, `fsd_background = 1`,
`fsd_gridlen = 80` km, `zcldlim = 1e-8`, full domain): `fsd_base`, `fsd_no_ice`,
`fsd_subdomain`, `fsd_subdomain_bg4` (background 4.0 with `kstart = 4`: the levels above
`kstart` keep the UNCLIPPED background, vote B1), `fsd_bg075`, `fsd_bg4` (reaches the upper
clip 3.575), `fsd_gridlen13`, `fsd_gridlen2`, `fsd_flipped` (the base inputs with the level
order reversed: only the accumulation order of `qsum_col` changes for a cell), and two
SYNTHETIC chains `fsd_chain_koe_outputs`, `fsd_chain_koe_strato` whose inputs are the banked
compiled `cldcov_koe` outputs of the cloud-cover oracle (`qv_tot` rebuilt as interface :550;
the sanity checks :553-566 that ICON applies before the FSD call are NOT applied; where that
`cldcov_koe` call did not write `qx_conv` the chain passes 0, as ICON's interface initialises
it at :179, vote C2).

Gates of the fixture step (otherwise it exits non-zero and the job ends with
`ORACLE_JOB_FAILED`): INTENT(IN) arrays unchanged; every banked value finite (A16); cells outside
the assigned index ranges unchanged and `fsd = fsd_background` above `kstart` (B4); the tie
checks above, including that the tie cells still carry `T = tmelt`, `qc = 0` and their `rcld`;
at least one column whose sums differ between accumulation orders and at least one `fsd` cell
that differs between `fsd_base` and `fsd_flipped` (B3, C1); no negative `qx_conv/qsum_col`
(C2); no reachable MIN/MAX arm without a cell (E1). Gates of the job: the output directory must
be new; a gcov error or a gcov file without an executed line fails; `compare` requires exactly
the arrays of each call kind, none empty, and the file set of `meta.json`; as soon as
`banked/` holds anything, a new run must reproduce every banked `.npz` bitwise and the banked
`coverage.txt`, `census.txt` and `minmax_sites.txt` byte for byte, and the banked
`manifest.txt` must name the same compiler, flags, glibc, source hashes and oracle-library
hashes (a missing file fails); the worktree must be unchanged when the job ends. A harness
change that moves a text file therefore ends in `ORACLE_JOB_FAILED` on that gate; the file is
then re-banked from that run on purpose and the run at the re-banking commit must be `DONE`.

## Evidence (stage A)

Logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cloud_diag_fsd/`
(`oracle_<job>.log`, `control_<job>.log`).

* Job 11922702 (commit 71974b2997, node g207) wrote the banked `.npz`: `RESULT fixtures
  fix_oracle: 23 calls banked, 540245 bytes of npz; problems: none`; `RESULT compare fix_oracle
  vs fix_r8: 253/253 arrays of 23 calls equal, BITWISE`; `RESULT compare fix_oracle vs fix_cov:
  253/253 arrays of 23 calls equal, BITWISE`; `ORACLE_JOB_DONE`. The `oracle` and `r8` libraries
  differ (sha256 c83b537a... and c80b2dd4...), so the control is not a library compared with
  itself.
* Job 11922767 (commit 2db65015f7, node g207, after review round 1) rebuilt everything and
  reproduced them: `RESULT compare fix_oracle vs banked: 253/253 arrays of 23 calls equal,
  BITWISE`, again `BITWISE` against `r8` and `cov`, `RESULT banked minmax_sites.txt: identical`,
  `ORACLE_JOB_DONE`. The `.npz` have not changed since job 11922702 (reproduced bitwise by
  every later job: 11922718, 11922734, 11922767, 11922790, 11922815, 11922825).
* Job 11933793 (commit 6e1f0dd3a5, node g064, stage D) is the source of the banked text files
  (`manifest.txt`, `census.txt`, `coverage.txt`). It ended `ORACLE_JOB_FAILED` on purpose, on exactly
  two gates, `banked coverage.txt moved or missing` and `banked census.txt moved or missing` (two
  census rows now count only the cells in which the clip reaches the output); all other lines as
  before: `253/253 ... BITWISE` against `r8`, `cov` and the banked `.npz`, `RESULT banked manifest.txt:
  same compiler, flags, sources and oracle library`. HANDOFF names the run at the re-banking commit.
* Coverage (`banked/coverage.txt`): `mo_cloud_diag.f90 (cloud_diag :47-235): 37 lines
  executed, 0 lines never executed, 1 lines with a never-taken branch`; `mo_fsd.f90
  (calculate_fsd_mod :39-263): 57 lines executed, 0 lines never executed, 0 lines with a
  never-taken branch`; `mo_thdyn_functions.f90 (sat_pres_water, spec_humi, dqsatdT): 10 lines
  executed, 0 never executed, 0 never-taken`.
* MIN/MAX census (`banked/census.txt`; cells summed over the fixtures of each kind; gfortran
  10.2 compiles MIN/MAX without a branch, so gcov cannot see their arms). From the inputs:
  Gaussian `MIN(zsig_max, rcld)` 2347 below / 203 tie / 446 above; `rcld` < 0 / = 0 / > 0:
  203 / 518 / 2275; FSD total-water cap in liquid cells 2775 below / 47 above; `MAX(cc_tot, 0.1)` 681 / 7 ties /
  2134; ice-water clips 24 below 1e-5 and 38 above 30 g/kg; layer-depth clips 272 below 1 m and
  822 above 500 m; detrainment ratio in ice cells 2188 below 1 / 66 above. Clips of computed values, read
  from the outputs (a cell AT a bound may be a strict clip or an exact tie): Gaussian cover 571
  at 0 / 1128 inside / 576 at 1; RH cover 528 / 952 / 620; final FSD clip 131 at 0.1 / 4300
  inside / 217 at 3.575. Strict clips of the same three sites, counted separately: Gaussian
  cover 563 below 0 / 570 above 1 and RH cover 528 / 620 (an approximate numpy replica of the
  cover argument, outside [0, 1] by more than 1e-9); final FSD clip 98 cells whose unclipped
  value is exactly 0 (cloudy, neither branch entered) and 177 clear cells holding a background
  of 4.0.
* Accumulation order: `RESULT order: 21 of 448 fsd cells differ between fsd_base and
  fsd_flipped`. Without columns built for it the count was 1 (job 11922641); the first built
  columns gave 3 (job 11922651), because their detrainment ratios were 2e-6..0.22.
* Refuted on the way (job 11922641): the first chained fixture carried the cloud-cover
  harness's untouched sentinel -5 as `qx_conv` in 367 cells; `(negative)**0.4` is NaN and
  gfortran's `MAX(0, MIN(1, NaN))` returned a finite 1, so nothing looked wrong in the outputs.
  The census caught it; fixed by vote C2 and gated since.
* `banked/`: 28 files, 572067 bytes (23 `.npz`, `meta.json`, `census.txt`, `coverage.txt`,
  `minmax_sites.txt`, `manifest.txt`).
* The gates can fail: see the control jobs in the review record.

Things the banked OUTPUTS show that a port must reproduce and must not "repair":

* `clwc` is `-0.0` in 53 cells of `cd_gauss_base` (`sig <= 0` and `dq < 0`: `0 * gam * dq`).
* ICON returns NEGATIVE liquid water: in the RH branch (16 cells of `cd_rh_base`, minimum
  -2.6e-6 kg/kg) and in the Gaussian branch with `clc_diag = 0.75` (43 cells of
  `cd_gauss_clc075`, minimum -5.4e-5 kg/kg). In the Gaussian branch the reason is readable in
  the formula: `(q + q_crit)*(q + zq_max)` is negative for `-q_crit < q < -zq_max`, an interval
  that is empty only if `zq_max >= q_crit`, i.e. `clc_diag <= 0.5`; the six Gaussian fixtures with
  `clc_diag = 0.5` have no negative value.
* Three separate tests decide the FSD of a cell (`mo_fsd.f90:185`, `:215`, `:241`). If
  `qc_tot + qi_tot > zcldlim` but neither branch is entered (liquid not above `zcldlim`, and
  ice not above it or the ice FSD switched off), the cell gets `0*zifsd + 0*zlfsd = 0`, clipped
  to 0.1; if `qc_tot + qi_tot <= zcldlim` the weighted value is not assigned and the background
  goes into the final clip (:256), which applies to every cell of `kstart:klev`. `fsd_no_ice`
  holds both side by side (column 2, 0-based): level 1 with `qi_tot = zcldlim` exactly returns
  the background 1.0, level 4 with `qi_tot` one ulp above returns 0.1 (1.351 in `fsd_base`,
  where the ice branch is on); in `fsd_bg4` the same level 1 returns 3.575, the clipped
  background 4.0.

## Translation rules

Read from the source and from the disassembly; applied in the port and checked by the compare job
(audit records below the tables). The tables of the earlier ICON ports apply (`../graupel_1mom/port/RULES.md` R1-R16,
`../cloud_cover/port/RULES.md` C1-C11, `../aes_tmx/RULES.md` T2).

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| N1 | `(...)**2` with an integer exponent: `mo_cloud_diag.f90:189`, `:196`, `mo_thdyn_functions.f90:219`, `zqtot**2` at `mo_fsd.f90:190` | gfortran 10.2 -O0: inline multiply, no call in `banked/minmax_sites.txt` | `y * y` |
| N2 | `zqtot**3` (`mo_fsd.f90:190`) | one `__powidf2` call at :190 (libgcc: `x * (x*x)`) | `x * (x * x)` |
| N3 | real exponents: `**0.4_wp` (:152), `**(1._wp/3._wp)`, `**1.5_wp`, `**(-0.17_wp)` (:198), `**(1/3)`, `**zu3`, `**ZU4` (:217), `**.11_wp`, `**.03_wp` (:223); `EXP` (:192, `mo_thdyn_functions.f90:103`) | `pow` x1, x3, x3, x2 and `exp` x1, x1 in the listing; `1._wp/3._wp` is a constant expression (the IEEE quotient, whenever it is evaluated) | glibc `pow` / `exp` through the `_pow` / `_exp` hooks of the compare script |
| N4 | `SIGN(1.0, dq)` (`mo_cloud_diag.f90:212`) | +1 for `dq = +0` (tie cell: `clc = 1`); `dq = -0` cannot come out of `qt - qs` | sign transfer (`copysign(1, dq)`), never `jnp.sign` (0 at 0) |
| N5 | `ql = clc(i,j,k) * gam * dq` with `clc = 0` | left to right; gives `-0.0` for `dq < 0` | keep the product, do not replace it by a literal 0 |
| N6 | statement-function renames `zqvap(zpsat_w(tl), pres)`, `zdqsdt(qs, tl)` | `mo_cloud_diag.f90:27-30`: `spec_humi(sat_pres_water(tl), pres)`, `dqsatdT(zqsat = qs, temp = tl)` (humidity first) | the NWP `mo_thdyn_functions` forms: `(1 + vtmpc1*qs)`, total pressure, `(T - c4les)**2` by N1 |
| N7 | saturation coefficients | run-time variables set by `init_satpres_coeffs(itype_satpres)`, 1 = DWD (default), 2 = IFS; `c1es = 610.78` in both | static config field `itype_satpres`; the numbers come from `icon_cloud_cover_constants`, `c5les = c3les*(tmelt - c4les)` in that order |
| N8 | constants `alvdcp = alv/cpd`, `rdv = rd/rv`, `o_m_rdv = 1 - rd/rv`, `vtmpc1 = rv/rd - 1`, `uc1 = 0.8`, `ucl = 1.0`, `uc2 = sqrt3` | ICON values: `rd` 287.04, `alv` 2.5008e6 differ from the repo's; `rv`, `cpd`, `tmelt` equal | `constants.R_d_icon`, `L_v_icon`, `R_v`, `c_pd`, `T_freeze`, folded in Python in ICON's order |
| N9 | `IF (itype_wcld == 1) ... ELSEIF (itype_wcld == 2)` | static integer; any other value falls through (clc unassigned, `clwc = qc`) | static Python dispatch; unknown value raises (vote A3) |
| N10 | loops `iis:iie`, `iks:ike` over INTENT(OUT) `clc`, `clwc` | cells outside are never assigned (formally undefined; gfortran leaves the caller's values, which is what is banked) | no index ranges in the port: every cell passed in is computed; the compare script calls it on the assigned sub-block and pastes the result into the caller's buffer (vote F3) |
| N11 | `MIN` / `MAX` | gfortran 10.2 -O0: one `minsd` / `maxsd` per call, operand order chosen per site | `icon_switches.fmin_gf10 / fmax_gf10(p, q)` with `p` from the table below |
| F1 | `fsd(jl,jk) = fsd_background` for `jk = 1, klev`, then the clip `MIN(MAX(0.1, fsd), 3.575)` on EVERY cell of `jk = kstart, klev`, cloudy or not | `mo_fsd.f90:164-168`, `:256` | background, unclipped, above `kstart`; clipped background in clear cells from `kstart` down; INOUT cells outside `kidia:kfdia` untouched (defined by the standard, unlike N10) |
| F2 | `qsum_col = qsum_col + qc_tot + qi_tot` over `jk = kstart, klev` | sequential, top down, `(s + qc) + qi` | explicit loop over levels from `kstart`; not `jnp.sum` (21 output cells show the order) |
| F3 | `.2 + .01*zqtot + .0027*zqtot**2 - .00008*zqtot**3` | left to right | same order, N1 and N2 for the powers |
| F4 | `zqtot` is assigned twice | :178 from the DIAGNOSED `qv_tot + qc_tot + qi_tot` (liquid branch), :220 from the PROGNOSTIC `qv + qi` (ice branch) | two variables |
| F5 | `zliqf = qc_tot/(qi_tot + qc_tot)`, `zicef = qi_tot/(qi_tot + qc_tot)`, `fsd = zicef*zifsd + zliqf*zlfsd` | three separate tests: `zliqf` only if `qc_tot > zcldlim` (:185), `zicef` only if `lcalculate_ice_fsd .AND. qi_tot > zcldlim` (:215), both 0 otherwise; the combination is assigned only if `qi_tot + qc_tot > zcldlim` (:241), else the background stays; either value then passes the final clip (:256, rule F1) | three `where`s on exactly these tests (the ice one is under the static flag), denominators replaced by 1 where the sum is not above `zcldlim` (vote H3; every quotient that is used has a larger sum), then the clip on every cell of `kstart:klev`. The background ICON leaves in `zlfsd` / `zifsd` of an inactive phase is multiplied by 0 and is not carried |
| F6 | `IF (stratocumulus(jl) .OR. cc_tot > 0.95) zfracsdc = 0.17*zphic` | logical column input | state-independent selection for the flag; the `cc_tot` test is a traced switch (stage C) |
| F7 | `zdelz / .24_wp`, `zqtot / 10._wp`, `1.0/clc_diag`, `q/q_crit` | XLA folds a division by a literal into a multiplication | divisors read from the traced `consts` (`icon_cloud_diag_constants`, `icon_fsd_constants`; cloud-cover rule C4 / W2) |
| F8 | `fsd_background` is `REAL(rp)` | `rp = dp` in this build (`oracle_kinds_ok`); `rp = sp` under `__SINGLE_PRECISION` or `__SINGLE_PRECISION_ECRAD` (`mo_kind.f90:53-73`) | double; the single-precision build is not covered |
| F9 | `fsd_gridlen**(1/3)` and the other grid-length powers | recomputed per cell at -O0, inputs are configuration | computed once per call (same `pow`, same operands) |

MIN/MAX operand order (N11), read from `banked/minmax_sites.txt` (`maxsd src,dst` gives
`(dst > src) ? dst : src`). `p` is the operand returned when the comparison holds; when it does
not hold, or an operand is NaN, the other one is returned. The order is NOT observable on the
banked fixtures (no NaN, no signed-zero tie; vote A12), so a port with the wrong order would
still compare bitwise: stage B must take it from this table.

| site | source | `p` (returned if the test holds) | other operand |
|---|---|---|---|
| `mo_cloud_diag.f90:189` inner | `MIN(1.0, x)` | 1.0 | x |
| `mo_cloud_diag.f90:189` outer | `MAX(0.0, m)` | 0.0 | m |
| `mo_cloud_diag.f90:206` | `MIN(zsig_max, rcld)` | zsig_max | rcld |
| `mo_cloud_diag.f90:217` inner | `MAX(0.0, x)` | 0.0 | x |
| `mo_cloud_diag.f90:217` outer | `MIN(1.0, m)` | 1.0 | m |
| `mo_fsd.f90:154` inner | `MIN(1.0, zratfsd)` | zratfsd | 1.0 |
| `mo_fsd.f90:154` outer | `MAX(0.0, m)` | 0.0 | m |
| `mo_fsd.f90:178` | `MIN(x*1000, 30.0)` | 30.0 | x*1000 |
| `mo_fsd.f90:194` | `MAX(cc_tot, 0.1)` | 0.1 | cc_tot |
| `mo_fsd.f90:220` inner | `min(x, 30.0)` | x | 30.0 |
| `mo_fsd.f90:220` outer | `max(m, 0.00001)` | 0.00001 | m |
| `mo_fsd.f90:222` inner | `min(zdelz, 0.5)` | zdelz | 0.5 |
| `mo_fsd.f90:222` outer | `max(m, 0.001)` | 0.001 | m |
| `mo_fsd.f90:256` inner | `MAX(0.1, fsd)` | fsd | 0.1 |
| `mo_fsd.f90:256` outer | `MIN(m, 3.575)` | 3.575 | m |

Audit record of the rules (stage B). Evidence, unless another one is named: the compare job (see
"Evidence (stage B)"), all 35 output arrays bitwise. "Mutant" is the one-site change of the port in
`port/compare_port.py::MUTANTS` that breaks the rule, with the first array in which it shows
(job 11932195).

| rule | mutant that breaks it: where it shows | assumption / known failure condition |
|---|---|---|
| N1 | none: glibc `pow(y, 2.0)` returns `y*y` (`../cloud_cover/port/RULES.md` C1), so the mutant would be equal | |
| N2 | `cube_pow`: 1 cell of `fsd_gridlen13`, 2 ulp | the only fixture array that tells `x*(x*x)` from `pow(x, 3)` |
| N3 | not mutated: without `--libm` the hooks are XLA's `exp` / `pow`, not glibc's | bitwise only with the glibc hooks |
| N4 | `sign`: `cd_gauss_base` clc, the tie cell, 0.5 for 1 | |
| N5 | `zero_literal`: 53 cells of `cd_gauss_base` clwc lose `-0.0` | |
| N6 | `dqsdt_turb_cloud`: 314 cells of `cd_gauss_base` clwc | |
| N7 | the two `_satpres_ifs` fixtures are bitwise | |
| N8 | not mutated separately; every `cloud_diag` array depends on them (the FSD uses none of these constants) | |
| N9 | `test_cloud_diag_config_raises` | |
| N10 | not a rule of the port any more: the harness slices; the `_subdomain` calls are bitwise over the whole buffer | |
| F1 | `clip_all_levels`: 61 cells of `fsd_subdomain` | |
| N11 | `sigma_cap` (cap removed): 65 cells of `cd_gauss_base`; the operand ORDER is not observable (UNCOVERED 2) | inputs without NaN |
| F2 | `sum_order`: 21 cells of `fsd_base`; `sum_grouping`: 3 cells | |
| F3 | `cube_pow` | |
| F4 | `qtot_ice_diagnosed`: 207 cells of `fsd_base` | |
| F5 | `cloudy_tie`: 3 cells of `fsd_base`; `liquid_tie`, `ice_tie` SURVIVE (UNCOVERED 5) | non-negative condensates |
| F6 | `strato_ignored`: 58 cells of `fsd_base`; `overcast_tie`, `clear_tie`: 1 cell each | |
| F7 | not mutated | the effect of a literal divisor was not measured here |
| F8 | not covered (double build only) | |
| F9 | the two `fsd_gridlen*` fixtures are bitwise | |
| branch tests of `cloud_diag` | `sig_test`, `q_lower_tie` (the `-0.0` of `cd_gauss_clc075`, as predicted in stage A), `zq_max`, `rh_dq_tie` detected; `q_upper_tie` SURVIVES (UNCOVERED 5) | |

## UNCOVERED (not reached by any banked fixture; nothing here is "passing")

1. `mo_cloud_diag.f90:201`: the fall-through for `itype_wcld` outside {1, 2} (the only
   never-taken branch gcov reports; vote A3, the port raises instead).
2. NaN, infinite or negative-condensate inputs (vote A12), and therefore the MIN/MAX operand
   order at every site (table above). A negative `qx_conv/qsum_col` is NaN under `**0.4`; with
   the operand order of `mo_fsd.f90:154` the inner MIN then returns 1.0 (seen in job 11922641).
   The arm of the outer `MAX(0, .)` that would pick 0 over a negative value cannot be selected
   by any input: the power is non-negative or NaN.
3. Parameters ICON divides by: `q_crit = 0` and `clc_diag = 0` in the Gaussian branch,
   `clc_diag = 1` in the RH branch (`1 - zclc1 = 0`).
4. `zcldlim` other than `1e-8` (a PARAMETER in ICON; the port rejects a negative one, vote P2); `kstart > klev`
   (the port returns the background, read off the empty loops, vote P1); `je > 1`; `ike < ke`; `lacc = .TRUE.`
   (OpenACC); the `rp = sp` build; `ipsat = 2` in `mo_thdyn_functions` (a PARAMETER, dead code).
5. Ties on computed thresholds other than the four placed ones, for instance `q = -q_crit` with
   `q_crit` 0.6 or 2.6. A tie inside a MIN/MAX returns the same value from either operand; the
   two placed Gaussian ties ARE such ties (cover argument exactly 0 and exactly 1), and the
   input-derived rows of `banked/census.txt` count 203 cells with `rcld = zsig_max`, 7 with
   `cc_tot = 0.1` and 1694 with a zero detrainment ratio (`MAX(0, 0)`), 0 at the other sites.
   Measured with the port's mutants (job 11932195), three comparison operators are invisible to the
   fixtures (vote H1): `>` for `>=` at `q = zq_max` (the two arms agree to rounding there), and `>=`
   for `>` at `qc_tot = zcldlim` and at `qi_tot = zcldlim`, because the banked tie cells hold no
   other condensate and are then not cloudy either. The port follows the source; the last two are
   pinned by `test_fsd_condensate_thresholds_are_strict`, which is NOT oracle evidence.
6. Real ICON model input: every fixture is synthetic, including the two chains.
7. Negative saturation humidity: where the vapour pressure exceeds `p/o_m_rdv` (270 K at 80 Pa),
   `spec_humi` is negative and `cloud_diag` returns full cover. ICON does not pass such levels
   (`kstart_moist`, `htop_moist_proc` = 22.5 km, `mo_nonhydrostatic_nml.f90:205`), the port computes
   every cell it is given (vote F3). No fixture holds such a cell; `test_negative_saturation_humidity`
   compares the default with the port's hard form there, which is NOT oracle evidence.

## Evidence (stage B): the hard form is bitwise

`port/compare_port.py --libm` under `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`, x64, all widths 0; the port sees `rcld` with one half level more
than the temperature, as in ICON.

* Job 11932042 (commit 95a5350903, the first version, hard form only): `RESULT port-vs-oracle (hard,
  libm=True): 35 arrays, 0 subnormal-only cells, ALL BITWISE` (12 `cloud_diag` calls x 2 arrays, 11
  `calculate_fsd_mod` calls). No mismatch ever occurred, so no rule was revised.
* Job 11932445 (commit 54b6ccbbc1, the code of the smooth default at zero widths): the same line,
  `35 arrays, 0 subnormal-only cells, ALL BITWISE`.
* With JAX's own `exp` and `pow` instead of glibc's (job 11933998) no array is bitwise; the largest
  difference is 5e-14 for cover, 1.9e-18 kg/kg for liquid water (values up to 3.9e-3) and 4.4e-16 for the FSD, with the
  fixed XLA flags and with XLA's default flags. `test_oracle` checks 1e-12 of each array's largest value.
* Controls: `--mutants` runs the module's source with one expression replaced. Job 11932195:
  `RESULT mutants: 17 of 20 detected, survived: ['q_upper_tie', 'liquid_tie', 'ice_tie']: as recorded`
  (the script fails if the set of survivors changes). A 21st mutant of the first run (job 11932043),
  `clc*(gam*dq)` for `clc*gam*dq`, survived because it is the same number when `clc` is 0 or 1; it
  was removed.

## Smooth default (stage C, CLAUDE.md RULE 5)

Widths are config fields of `IconCloudDiagConfig` / `IconFsdConfig`: `limiter_rel_width`,
`positive_part_rel_width`, `comparison_rel_width` (0.01 each) and, for the FSD, `presence_width`
(1e-9 kg/kg), the family's defaults. `ICON_CLOUD_DIAG_HARD_LIMIT` and `ICON_FSD_HARD_LIMIT` set them
to 0 and give ICON's form back (bitwise, see above). Largest gap = largest relative difference from
the hard form over the columns of the banked calls with only that width on
(max |soft - hard| / max |hard| of the array); site gap = |soft - hard| / max(|soft|, |hard|) of one
cell built inside the band. Both from job 11932348 (`port/smooth_gaps.py`), stored in
`tests/atmosphere/clouds/unit/icon_cloud_diag_fsd_smooth_gaps.json`.

| site | ICON | default | width field | site gap |
|---|---|---|---|---|
| `mo_cloud_diag` :188 | `MIN(1, x)` of the RH cover | C1 min | limiter | 4.0e-3 |
| :188 | `MAX(0, x)`, then squared | C1 positive part, scale 1 | positive part | 0.44 (of 2.5e-5) |
| :195 | `dq > 0`: liquid water jumps by the factor `1 + clc_diag` | step over `0 < dq < 0.01 (qt + qs)` | comparison | 0.018 |
| :206 | `MIN(zsig_max, rcld)` | C1 min | limiter | 3.8e-4 |
| :211-213 | `sig <= 0` with `SIGN(1, dq)`: cover jumps 0 to 1 at `dq = 0` | no separate arm: the spread is at least 1 % of `abs(qs)` + a floor of the smallest normal number / eps (C1 max; votes G2, J1, K3, L3) and the Gaussian arm is used; cover ramps over `abs(dq) < 0.016 abs(qs)` at the default tuning, its ends rounded by the limiters of the next row (0.9975 at the upper end, job 11936202) | comparison; the join by limiter | 0.34; 3.8e-4 |
| :216-217 | `MAX(0, x)`, `MIN(1, x)` of the Gaussian cover | C1 positive part, C1 min | positive part, limiter | 0.25 (of 5e-3); 2.0e-3 |
| :218 | `q <= -q_crit`: no liquid water | step over `0 < q + q_crit < 0.02 q_crit` | comparison | 0.50 (of 9e-7 kg/kg) |
| :220 | `q >= zq_max`: all excess condenses | step over `0 < zq_max - q < 0.01 (q_crit + zq_max)` | comparison | 2.1e-3 |
| `mo_fsd` :147 | `qc + qi > zcldlim` for the detrainment ratio | step over 1e-9 kg/kg | presence | 0.67, with :215 and :241 |
| :152 | `ratio**0.4`, slope infinite at 0 | `w**0.4 (1.6 t - 0.6 t**2)`, `t = ratio/w`, below `w = 0.01` | positive part | 0.051 |
| :154 | `MIN(1, ratio)` | C1 min | limiter | 1.3e-3 |
| :154 | `MAX(0, ratio)` | exact: no non-negative input selects its 0 (vote H2, UNCOVERED 2) | - | - |
| :178, :220, :222, :194 | clamps of total water, ice water, layer depth, cover | C1 min / max | limiter | 1.4e-5 to 2.7e-3 |
| :185, :215, :241 | `qc`, `qi`, `qc + qi > zcldlim` | step over 1e-9 kg/kg | presence | 6.5e-5; 1.6e-4; 0.80 |
| :205, :225 | `cc_tot > 0.95` | step up to `cc_tot` = 0.969 | comparison | 0.093; 0.069 |
| :205 | `stratocumulus` flag | exact for a bool; a weight in [0, 1] blends the two values linearly (vote K1) | - | - |
| :229 | `cc_tot > 0.001` | step up to 0.00102 | comparison | 0.34 |
| :256 | `[0.1, 3.575]` clip | C1 max, C1 min | limiter | 1.4e-3; 2.0e-3 |

State-independent and exact: `itype_wcld`, `itype_satpres`, `lcalculate_ice_fsd`, `k_start`.
Exact although they look at model state: `MAX(0, ratio)` (vote H2), a bool stratocumulus flag (vote G7), and the two
`where`s that replace a condensate divisor by 1 where the quotient is then multiplied by 0 (vote H3).

| width on (others 0) | `cloud_diag`, Gaussian | `cloud_diag`, RH | `calculate_fsd_mod` |
|---|---|---|---|
| limiter | 2.5e-3 | 0 | 5.3e-4 |
| positive part | 1.4e-3 | 4.4e-7 | 0.041 |
| comparison | 0.75 | 0.016 | 0.15 |
| presence | - | - | 0.85 |
| all (the default) | 0.75 | 0.016 | 0.85 |

The large entries are cells on a threshold, which the fixtures were built to hold: 0.75 is the cell one
ulp below saturation with zero spread in `cd_gauss_clc075` (cover 0.75 for ICON's 0; at saturation
itself ICON has 1 and the gap is 0.25), and most cells
with `rcld <= 0` were drawn within 4e-6 kg/kg of saturation (fixture design); 0.85 is a cell with
1.013e-8 kg/kg of condensate in `fsd_bg4`, where the background is 4. The size on real ICON input is
not measured.

Cold air (`cloud_diag`, default form). Below about 90 K in float32 and 42 K in double the floor on the divisors changes the
result and the numbers mean nothing (sizes: "Stage E" below). In the default form values and derivatives stay finite wherever the
liquid-water temperature `t - (L/cp) qc` is above the pole of ICON's saturation formula, `c4les` = 35.86 K (32.19 K for
`itype_satpres = 2`): 0 of 62160 cells above the pole are non-finite (62880 for set 2) in each of its 8 cases (two
precisions, sets and branches; lowest cell 35.87 K, set 2: 32.25 K; 1, 100 and 1e5 Pa; job 11937693, `probe_cold3.py` in the log
directory). Below the pole every cell is non-finite in float32; in double those between 30.00 and 35.75 K are (set 2: 26.25 to
32.00 K) and colder ones are finite again. For set 1 the probe also shows that these are exactly the cells in which the vapour
pressure overflows. The hard form is non-finite in the same cells below the pole; its relative-humidity branch is non-finite above the
pole as well, up to 75.00 K in float32 and 41.50 K in double (set 2: 72.40 and 37.95 K).
The port has no guard below the pole (vote R4); the test cells go down to 36 K (vote R5).

Invariants at the default, tested on every banked call: cover in [0, 1]; FSD in [0.1, 3.575] from
`k_start` down (the range of ecRad's table); Gaussian liquid water not negative for
`clc_diag <= 0.5`, as in ICON. No invariant of ICON is broken; no conservation is claimed (diagnostics).

Tests (`tests/atmosphere/clouds/unit/test_icon_cloud_diag_fsd_smooth.py`): the per-column gaps, the
27 site gaps, `check_grads` at the 27 sites with a non-zero derivative that differs from the one with
that switch hard, finite VJP on every banked call (float64), in float32 down to 36 K and in double at 41 and 36 K,
dry columns and zero detrainment, a negative saturation humidity, equal slopes on both sides of `q = 0` for
`clc_diag` 1 and 1/1.005, the same slope in a stratocumulus weight at 0, 1/2 and 1, `jit` equal to eager. Controls: `port/smooth_gaps.py --mutants` makes one switch of the port's source
hard at a time; job 11936220: `RESULT smooth mutants: 27 of 27 detected, missed: none`. Twenty-seven
runs with a one-site break of the port, each against the tests that guard it (26 different breaks, the missing 1 / eps margin
once more on the double-precision cells alone; job 11936239 in a throwaway tree at 770889a837, script `test_mutants.py` in the
log directory): `RESULT test mutants: 27 of 27 detected, missed: none`. The four of these runs that remove or shrink the
floor, again with the 36 K cells added, and two of the breaks on the 36 K cells alone (at d6f46f3422, job 11937805):
`RESULT test mutants: 6 of 6 detected, missed: none`.

## Votes (author / GLM glm-5.4 / codex; majority wins)

Prompts and answers: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cloud_diag_fsd/`
(`voteA..D_items.md`, `vote*_glm.out`, `vote*_codex.out`; codex jobs 11922616, 11922634,
11922653, 11922678). In these votes (A to E) option A is the author's pick.

| id | question (option A) | author | GLM | codex | result |
|---|---|---|---|---|---|
| A1 | compile whole unmodified files with direct gfortran calls, no cmake, no stubs | A | A | A | A |
| A2 | fixtures for both `itype_wcld` branches (1 is unreachable from ICON's callers) | A | A | A | A |
| A3 | unknown `itype_wcld`: no fixture; the port raises (repo dispatch rule) | A | A | A | A |
| A4 | wrapper passes `p0` through; `p0 = 0` everywhere except one split-pressure variant | A | A | A | A |
| A5 | sentinel pre-fill of the outputs and one sub-domain variant per routine | A | A | A | A |
| A6 | exact-saturation tie cells placed with a numpy replica of `qs` at `T = tmelt`, verified from the oracle outputs | A | A | A | A |
| A7 | `rcld`: exact 0, negatives, below / above / exactly the cap | A | A | A | A |
| A8 | `(clc_diag, q_crit)` variants (0.5, 1.6), (0.5, 0.6), (0.5, 2.6), (0.75, 1.6); no fixture for the zero divisors | A | A | A | A |
| A9 | both saturation coefficient sets | A | A | A | A |
| A10 | FSD variants: ice off, sub-domain, background 0.75 and 4.0, grid length 13 and 2 km | A | A | A | A |
| A11 | two chained FSD fixtures from the banked `cldcov_koe` oracle outputs | A | A | A | A |
| A12 | no NaN / negative-input fixtures; MIN/MAX operand order from the disassembly | A | A | A | A |
| A13 | 32 x 14; base columns reused from the cloud-cover generator; exact ties on direct inputs | A | A | A | A |
| A14 | MIN/MAX arm census printed and banked | A | A | A | A |
| A15 | file and fixture names | A | A | A | A |
| A16 | non-finite banked output fails the fixture step | A | A | A | A |
| B1 | variant `fsd_subdomain_bg4` (unclipped background above `kstart`; GLM's addition) | A | A | A | A |
| B2 | exact ties `q = -q_crit`, `q = zq_max` for the default parameters (codex's addition) | A | B | A | A |
| B3 | harness counts columns whose accumulation orders differ and fails if none | A | A | A | A |
| B4 | bank the unassigned `clc` / `clwc` cells as they come back (sentinels); pass-through vs mask is a stage-B vote (B: overwrite them with NaN) | A | A | B | A |
| B5 | a `-g` build for the source-line MIN/MAX listing, instruction stream checked identical | A | A | A | A |
| B6 | sources written with `git show <sha>:<path>`, sha256 in the manifest | A | A | A | A |
| C1 | fixture `fsd_flipped` and three order-sensitive columns; fail if no output cell differs (codex's addition) | A | A | A | A |
| C2 | chained fixture from the `cldcov_koe` call without `loutput_qnx`: `qx_conv = 0`, keep the fixture, fail on a negative ratio | A | A | A | A |
| D1 | humidity draw numbers | A | A | A | A |
| D2 | `rcld` draw numbers | A | A | A | A |
| D3 | location and pressures of the tie cells | A | A | A | A |
| D4 | split-pressure construction | A | A | A | A |
| D5 | FSD draw numbers | A | A | A | A |
| D6 | FSD constructed columns | A | A | A | A |
| D7 | chains and `fsd_flipped` run with the base options | A | A | A | A |
| D8 | coverage counted inside the spans of the two routines and the three called functions | A | A | A | A |
| E1 | an empty reachable MIN/MAX arm fails the fixture step (codex's proposal, round-4 MISSING, counted as its vote) | A | A | A | A |

Stages B and C (`voteF_items.md`; H items in `reviewB_codex_prompt.md`, `reviewB2_codex_prompt.md`;
codex jobs 11931967, 11932142, 11932325; GLM answers of stage D in `voteF2_glm.out` and
`reviewD1_port_glm.out`, for L1 to L3 in `reviewD2_glm.out`). GLM voted only in stage D, after the code
existed (HTTP 429 before); no vote on items F to L turned a decision. Two are 2 to 1: G8, GLM wanted the layer-depth
clamps left hard because depth is geometry; H1, GLM wanted a compiled fixture for the three invisible ties.

| id | question (option A) | author | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | one new module for both kernels, two config tuples | A | A | A | A |
| F2 | reuse the public saturation helpers, write only `dqsatdT` | A | A | A | A |
| F3 | no index-range arguments; `k_start` for the FSD only (settles B4 / N10) | A | A | A | A |
| F4 | config defaults = what ICON passes | A | A | A | A |
| F5 | `ValueError` for unknown selectors and where ICON would divide by zero or flip a ramp | A | A | A | A |
| F6 | test files beside the cloud-cover port's | A | A | A | A |
| G1 | only the width fields a kernel reads, one hard-limit dict per config | A | A | A | A |
| G2 | minimum spread of 1 % of `qs` instead of the `sig <= 0` arm (B: two blended arms) | A | A | A | A |
| G3 | blend the `q <= -q_crit` and `q >= zq_max` arms | A | A | A | A |
| G4 | cover clips as in the cloud-cover port | A | A | A | A |
| G5 | RH `dq > 0` as a relative step | A | A | A | A |
| G6 | the three `zcldlim` tests with the absolute 1e-9 band | A | A | A | A |
| G7 | `cc_tot` thresholds as relative steps; `stratocumulus` bool or weight | A | A | A | A |
| G8 | all FSD clamps smooth, layer depth included | A | B | A | A |
| G9 | `ratio**0.4` near 0: A ICON's value with derivative 0 at 0; B the C1 function of the table above | B | B | B | B |
| G10 | physical parameters "excluded" in the parameter spec, no driver reaches the module | A | A | A | A |
| H1 | the three invisible ties: UNCOVERED plus a unit test (B: a new oracle fixture) | A | B | A | A |
| H2 | `MAX(0, ratio)` stays exact | A | A | A | A |
| H3 | denominators 1 where the sum is not above `zcldlim` | A | A | A | A |
| H4 | the minimum spread joins `rcld` with the limiter width | A | A | A | A |
| H5 | gradient-test tolerances (eps 1e-6, atol 1e-6, rtol 1e-4; 0.1 % from the hard slope) | A | A | A | A |
| H6 | one constructed cell per switch site besides the fixture gaps | A | A | A | A |
| H7 | Gaussian `clc_diag > 1` raises | A | A | A | A |
| H8 | band scales of the two liquid-water arms: A `abs(q) + q_crit`; B constants `2 q_crit` and `q_crit + zq_max` | B (A before codex's counter-example) | B | B | B |
| J1 | negative `qs` (UNCOVERED 7): A minimum spread from `abs(qs)`; B leave it and document; C raise or clip | A | A | A | A |
| K1 | stratocumulus weight: A linear blend; B smooth OR through `if_`, slope 0 at exactly 0 and 1 | A | A | A | A |
| K2 | RH branch: A reject a `clc_diag` that rounds to 1 in float32; B only exactly 1 | A | A | A | A |
| K3 | spread underflow in float32 at 76 K: A add a floor; B document a lower temperature limit (size of the floor: L3) | A | A | A | A |
| L1 | the hard form with JAX's own `exp` / `pow` against the oracle: A test it, every array within 1e-12 of its largest value (measured 5e-14); B only the bitwise test with glibc's | A | A | A | A |
| L2 | `icon_fsd` with a negative `k_start`: A `ValueError`; B unchecked | A | A | A | A |
| L3 | size of that floor: A smallest normal number / eps of the dtype (1e-31 in float32, 1e-292 in double); B the smallest normal number (NaN derivatives under `jit`, measured) | A | A | A | A |

Choices of stages B to D that had been made without a vote; the independent audit of d1647eefd3 asked for one
(`voteM_items.md`, `voteM2_items.md`; codex jobs 11936185 and 11936199, `voteM_codex.out`, `voteM2_codex.out`; GLM
`voteM_glm.out`; Q1 and Q2 are N1 and N2 in the prompts). "Measured" is job 11936161 (`probe_slack.py`).

| id | question (option A) | author | GLM | codex | result |
|---|---|---|---|---|---|
| M1 | eager equal to `jit`: rtol 1e-12, atol 1e-18 (measured: 6.8e-14 at most); B: 1e-9 as the cloud-cover test | A | B | A | A |
| M2 | equal slopes 1e-9 below and above saturation: rtol 1e-4 (measured 3.3e-12 and 6.8e-6; the defect is a factor 2) | A | A | A | A |
| M3 | slope of the FSD at zero detrainment: below 1e7, equal to a one-sided difference of 1e-13 kg/kg to rtol 1e-4 (measured slope 1.2e6, difference 1.9e-7) | A | A | A | A |
| M4 | negative saturation humidity, liquid water of default and hard form: rtol 1e-12 (measured: identical) | A | A | A | A |
| M5 | slope in the stratocumulus weight: rtol 1e-12 (measured 1.1e-15) | A | A | A | A |
| M6 | latent-heat balance: rtol 1e-12 (measured 2.2e-16) | A | A | A | A |
| M7 | strict condensate threshold: the FSD changes by more than 1e-3 one ulp above it (measured 0.071, 0.111) | A | A | A | A |
| M8 | gaps relative to the array's largest hard value (columns) or to the larger of the two values (switch cells) | A | A | A | A |
| M9 | the VJP tests ask for finite derivatives, on the banked calls in double also for one that is not 0; the float32 calls and the cold cells ask only for finite ones | A | A | A | A |
| M10 | the floor is added to the divisor of the relative-humidity branch; B: a `where` | A | A | A | A |
| M11 | the harness gates of stage D (8ebca34bcb, 6e1f0dd3a5) | A | A | A | A |
| M12 | the harness changes of stage A made on codex's findings, on which GLM had not been asked | A | A | A | A |
| M13 | the control runs of stage A (jobs 11922722, 11922792) stay in the record | A | A | A | A |
| Q1 | the check that the two oracle libraries differ would pass if one were missing: A leave it, the job stops earlier (`set -e`); B test the exit status | A | B | B | B |
| Q2 | pin the cold-air failure in double with one test cell (41 K, 1 hPa) | A | A | A | A |
| P1 | `icon_fsd` with `k_start` at or above the number of levels returns the background everywhere, as the Fortran's empty loops; B: `ValueError` | A | A | A | A |
| P2 | a negative `zcldlim` raises (0/0 in a cell without condensate; vote F5) | A | A | A | A |

Reviewer remarks that the second independent audit found unsettled (`voteR_items.md`; codex job 11937702, `voteR_codex.out`; GLM
`voteR_glm.out`):

| id | question (option A) | author | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | `test_oracle` demands `0 subnormal-only cells`, `compare()` only counts them: A keep the demand; B accept any count | A | A | A | A |
| R2 | the oracle job does not notice untracked files: A keep, as in the other ICON job files; B drop `--untracked-files=no` in this job | B (A before codex's counter-example) | A | B | B |
| R3 | a float64 stratocumulus weight with float32 state gives a float64 result: A keep JAX's promotion and document it; B cast the weight | A | A | A | A |
| R4 | below the pole of the saturation formula the vapour pressure overflows and both forms give non-finite results: A document, no guard; B guard or raise | A | A | A | A |
| R5 | test cells at 36 K, 100 Pa, float32 and double: A add; B the job is the record | A | A | A | A |
| R6 | census row `256 strict clip, from inputs` counts a sufficient condition: A keep the row, say so; B rename and re-bank | A | A | A | A |

Codex's counter-example on R2: an `.npz` of `banked/` that was never committed would take part in the comparison. Two numbers of
the question were wrong, as codex noted: six ICON job files (not fourteen) use the flag, and the probe has 68880 cells per case, of which 62160 lie above the pole of
coefficient set 1 (62880 above that of set 2).
GLM asked whether R5 holds for `q_crit = 0.6`, which the probe did not vary: the 36 K cells include it and pass (job 11937788).

GLM (M) also asked for a vote on the accepted deviation from the gap tables: that is 1e-6 relative with a floor of 1e-12,
fixed by CLAUDE.md RULE 5 and built into the shared `icon_gaps` fixture, so it is not a choice of this scheme.

Reviewer remarks not turned into items, with the reason: GLM (B, round 2) asked for a policy for
the unassigned `fsd` cells: `fsd` is INTENT(INOUT), so those cells are defined to keep the
caller's values; the harness checks it. GLM (C) asked whether the port must match the
accumulation order bitwise: yes, the brief requires the hard form bitwise. GLM (D) asked for a
`clc_diag /= 0.5` fixture: it exists (A8). codex (A) asked for pinned sources, kind checks,
INTENT(IN) checks and the three-build comparison: all in the harness. codex (C) asked that the
level-flip check verify every reversed input array, not one: done.

Choices of all stages, as CLAUDE.md asks: every item of the tables is VOTED (author, GLM, codex); the fixes made on a
reviewer's finding are covered by J1, K1-K3, L1-L3, M10-M12, Q1, Q2, P1, P2 and R1-R6, or restore ICON's behaviour, a statement of
this file or a check that could pass vacuously. UNASKED: none.
Taken from the brief or the templates without a vote (not choices): gfortran 10.2 with
`-O0 -ffp-contract=off`, the `-fdefault-real-8` control and the `--coverage` build, bitwise
comparison, the `.npz` layout `in_*` / `out_*`, the Slurm resources of the template job files,
the conda python the other oracle jobs use.

## Review record

### Stage A (harness)

GLM REVIEW MISSING: the GLM API answered every review request with HTTP 429 (rate limit;
eight attempts during rounds 1-5), so the harness has been reviewed by codex only. GLM did cast
all its votes (rounds A-E above).

* Round 1, commit 4dbb68f06d. codex (job 11922735): FIX, six findings, all accepted and fixed in
  2db65015f7: (1) the census read clip counts from clipped outputs, which cannot tell a strict
  clip from a tie at the bound, and this file claimed no MIN/MAX tie on computed operands
  although the two placed Gaussian ties are exactly that: strict-clip rows added (measured:
  563 / 570, 528 / 620, 98 / 177), claim corrected (UNCOVERED 5); (2) the tie check did not
  verify `rcld`, so a halved `rcld` in a tie cell left it green: the cells' `T`, `qc`, `rcld`
  are now checked; (3) a failed gcov call or an empty gcov file could end in `ORACLE_JOB_DONE`,
  and a requeued job reused its output directory: all three gated; (4) `compare` accepted two
  archives holding only an empty array: expected array names per call kind, non-empty arrays
  and the `meta.json` file set are required; (5) the wrapper was compiled from the working
  tree: it is written from the commit with `git show` like the ICON sources, and the job fails
  if the worktree changed while it ran; (6) "all arrays are 32 x 14" was wrong for `rcld`, `ps`
  and the stratocumulus flag: corrected.
* Controls (non-vacuity). Job 11922722 at 7657cbc789, before round 1: one output cell moved by
  one ulp gives `252/253 arrays of 23 calls equal, NOT BITWISE`, exit status 1; the qv of the
  `dq = 0` tie cell moved by one ulp gives `MISSED`. Job 11922792 at 89d65193fb, on copies of
  the banked files, after the round-1 fixes: unchanged copy `253/253 ... BITWISE`, status 0;
  one ulp in one output cell `252/253 ... NOT BITWISE`, status 1; two archives holding only an
  empty `out_fsd` (codex's scenario 4) `0/1 arrays of 1 calls equal, NOT BITWISE`, status 1;
  banked tie cells all `ok`; `rcld` halved in the upper tie cell (codex's scenario 2) `tie
  gauss_q_upper inputs ...: MISSED`; qv of the `dq = 0` tie moved by one ulp `MISSED`.
* Round 2, commit 89d65193fb. codex (job 11922793): FIX, four findings; round-1 findings 2, 3,
  5, 6 closed and "the approximate cover expressions, sufficient FSD strict-clip conditions and
  all 15 MIN/MAX operand orders agree with the source and listing". Accepted and fixed in the
  next commit: (1) this file missed the 1694 zero-ratio ties of the census and wrongly limited
  the lower Gaussian tie to the default parameters; measured on the banked files: the tie cell
  of `cd_gauss_clc075` returns `+0.0` and its upper neighbour -6.4e-20, so a `<` for `<=`
  mutant is expected to show there (text corrected, UNCOVERED 5 and HANDOFF); (2) `compare`
  treated an unknown call kind as FSD and compared array names as sets: unknown kinds raise,
  names are compared as sorted lists (duplicates differ); (3) the banked-file gate skipped
  missing files (job 11922767 ended DONE without a coverage comparison, by design of that
  transitional commit): the gate now fails on any missing or moved banked file as soon as
  `banked/` holds anything; (4) rule F8 named only one of the two macros that give `rp = sp`:
  corrected.
* Round 3, commit 3164abe7e0. codex (job 11922816): FIX, three findings; the other round-2
  findings closed, "no new regression in the comparison changes". Accepted and fixed in
  7846d11432 and the commit after it: (1) the banked-file gate ignored `census.txt` and
  `manifest.txt`: both gated (job 11922825 shows the census and coverage gates failing on a
  real change); (2) rule F5 and the ice-only example left out the total-condensate test and
  the ice switch: rewritten with the three tests and the two neighbouring banked cells
  (1.0 and 0.1); (3) UNCOVERED 2 said a NaN reaches the lower arm of the detrainment MAX: with
  the listed operand order the inner MIN returns 1.0 for NaN, the arm is unreachable; text and
  the census label corrected.
* Round 4, commit 473e9082a5. codex (job 11922832): FIX, one finding, documentation only
  ("all three round-3 findings are closed. The HEAD rerun confirms bitwise reproduction of all
  253 arrays and successful banked-file gates"): this file said a clear cell "keeps the
  background" without saying that the final clip still applies to it (`fsd_bg4`, column 2
  level 1: background 4.0, banked value 3.575). Rules F1 and F5 and the paragraph on the three
  tests now say so.
* Round 5, commit a0040bd143. codex (job 11922859): `VERDICT: SHIP` ("Round 4 is closed. F1 and
  F5 now correctly describe the unconditional final clip within kstart:klev. No additional
  defects found that would cause a faithful stage-B implementation to fail bitwise comparison
  or rely on an incorrect fixture."). The commit after a0040bd143 changes only this file.
* Round 6, commit cb360f258f. codex (job 11922883): FIX, one finding on this file: the sentence
  that listed what the commit after a0040bd143 changed was incomplete. Reworded above.

### Stages B and C (port; checks by codex only, the full review is stage D)

* Commit 3d2ef0afef, codex (job 11932142): FIX. Hard form: "No numerical translation error found
  in the supported cases. Constants, arithmetic grouping, integer powers, all 15 MIN/MAX operand
  orders, comparison strictness, signed zero, saturation functions and sequential column
  accumulation match the source." Five findings, all accepted and fixed in 1e3efd794c: (1) the
  compare script passed `rcld` already cut to the temperature's levels; it passes one half level
  more; (2) at `clc_diag = 1` the blending band of the upper liquid-water arm vanished and left a
  kink; (3) in float32 the derivative of `dq/sig` overflows for a spread near 2e-20:
  `core.smooth.stable_div`, with float32 VJP tests; (4) the gaps of the sub-domain calls were
  normalised with the sentinels: they are now computed on the assigned cells; (5) one site cell
  activates three presence ramps at once: one mutant per switch shows each of them.
* Commit 9ed4a3683c, codex (job 11932325): FIX; findings 1, 3, 4, 5 closed. Fixed in e72258bf1b:
  the repaired band of (2) contained the cusp of `abs(q)` for `clc_diag` just below 1 (constant band
  scales, vote H8, test at 1/1.005); Gaussian `clc_diag > 1` raises (vote H7); the zero derivative
  at `rcld = 0` is asserted.
* Commit 382f00119d, codex (job 11932766): the three findings of the second look are closed; FIX for
  five wrong or loose statements in this file (where the 0.75 gap sits, what the slope test samples,
  the N8 and N10 rows, this heading). All corrected, the first one in the module docstring too; no
  code changed.
* GLM REVIEW MISSING for stages B and C as well: HTTP 429 on every full request (votes and code
  review) before stage D; only three one-word probes came through. The GLM review is in stage D.

### Stage D (whole branch, codex and GLM)

* Before round 1, commit d8a5c423b4: the stage-D author measured a cell with a negative saturation
  humidity (270 K, 80 Pa; probe job 11932936). The default had NaN derivatives at `rcld = 0` and cover 0 for
  ICON's 1 at `rcld < 0`; the minimum spread is now taken from `abs(qs)` (vote J1, UNCOVERED 7).
* Round 1, commit d8a5c423b4, codex (job 11932973): FIX. "No hard-form transcription discrepancy found,
  including operand order, powers, signed zero, accumulation, saturation coefficients and index
  ranges." Four findings, the first three confirmed by probe job 11933005 and fixed in 80c79c6282:
  (1) a stratocumulus weight of exactly 0 or 1 had derivative 0 where the FSD is linear in it (slope
  -0.219): linear blend (vote K1); (2) `clc_diag = 0.99999999` rounds to 1 in float32 and the
  relative-humidity branch gave NaN: rejected (vote K2); (3) at 76 K in float32 the minimum spread underflows
  and `dq/sig` is 0/0: floor of 1e-30 kg/kg (vote K3, changed in round 2); (4) the jump of the liquid water at saturation in the
  relative-humidity branch is a factor `1 + clc_diag`, not always 1.5: text corrected here and in the
  docstring. The hard form and the stored gap table did not change (jobs 11933046, 11933047).
* Round 2, commit fa52c08b96, codex (job 11933213): FIX; the four findings of round 1 closed, votes K1, K2, K3
  all A. Fixed in 26e9f380bc: (1) in float32 at 40 K the saturation humidity itself is 0 and the
  relative-humidity branch formed 0/0: the default divides by the smallest normal number there, the
  hard form is ICON's; both branches are tested at 100, 76 and 40 K; (2) the 1e-30 floor changed double
  results at 76 K with no water at all (cover 0 to 0.5): the floor is now the smallest normal number of the
  dtype; (3) a sentence of this file that still said GLM had not voted: removed. The hard form and the
  gap table are unchanged (jobs 11933244, 11933245). A remark outside the findings, that a float64 stratocumulus weight promotes the
  result, was settled later (vote R3, docstring of `icon_fsd`).
* Round 1, GLM, port at 26e9f380bc (`reviewD1_port_glm.out`): FIX. Hard form: "No BUG. Checked term by term";
  default form: "no kink reaches the output". Fixed: (1) non-finite derivatives of the relative-humidity
  branch where the saturation humidity is subnormal: measured in 172 of 400 cells between 40.5 and 43 K (float64) and
  in 308 of 400 cells between 73 and 78 K (float32), none in the Gaussian branch (probe job 11934135). The reason
  GLM gave (an overflowing quotient) was not the cause: guarding subnormal numbers as well changed no count (job
  11934142), and the same cells are finite without `jit` (job 11934172). Under `jit` XLA turns `(a / b) / qs` into
  `a / (b * qs)`, and that product underflows. The smallest divisor of the default is now the smallest normal number /
  eps (vote L3; made additive in round 3), and the float32 tests run under `jit`; (2) a negative
  `k_start` raises (vote L2); (3) the docstring's width of the cover ramp holds for the default tuning only: said so.
* Round 1, GLM, tests at 26e9f380bc (`reviewD1_tests_glm.out`): SHIP, two RISKs and four NITs. Accepted: nothing
  compared the port with JAX's own `exp` and `pow` with ICON; measured in job 11933998, no array is off by more than
  5e-14 of its largest value, and `test_oracle` now checks 1e-12 (vote L1). Not changed: the absolute floor of 1e-12
  in the gap check is the repository's rule for these tables (CLAUDE.md RULE 5); the gradient test hardens a whole
  width field, but `port/smooth_gaps.py --mutants` hardens one switch at a time and is re-run on every head;
  the operator at `q = zq_max` stays UNCOVERED 5; `test_oracle` keeps its demand of `0 subnormal-only cells`, which a machine that flushes
  subnormal numbers could miss with a correct port (vote R1; 0 in the 21 comparisons up to job 11938176, on 12 nodes); the mutant controls stay
  Slurm jobs outside pytest and are re-run when the code or the tests they use change.
* Round 1, GLM, harness (two requests: `reviewD1_harness1_glm.out` wrapper and fixtures,
  `reviewD1_harness2_glm.out` driver and job file; the files had not changed since stage A): FIX twice. "Wrapper -
  clean", "No other threshold lacks a side in the current seeds; no zero divisors or negative
  fractional-power bases". Accepted, fixed in 8ebca34bcb and 6e1f0dd3a5: a census gate would pass if its rows were
  missing; an `assert` guarded the reversed-level fixture; the job did not check that the `r8` library
  differs from the oracle's (control job 11933505 with equal flags: `GATE FAILED: the r8 control library is the
  oracle library`; the manifest gate caught it as well); the census counted the total-water cap in all cells
  although it reaches the output only in liquid ones (47 of the 72 capped cells are liquid, so the arm was covered)
  and the detrainment ratio in all cloudy cells instead of the ice cells (66 of 108).
  Refuted: "the coverage gate cannot fail" - `coverage.txt` is compared byte for byte with the banked one, and jobs
  11922825 and 11933793 failed on exactly that gate; "fsd above `kstart` is written only at `kstart-1`" -
  `mo_fsd.f90:164-168` loops over `1:klev`, and `fsd_subdomain` (`kstart = 4`) passes; "the constants are not checked
  against the compiled ones" - the tie checks read the oracle's outputs, which are `-0 / +0 / > 0` for three
  humidities one ulp apart only if the compiled `qs` equals the replica to the last bit, and the port with
  the same constants is bitwise; "a negative `qx_conv` in the chains is not excluded" - the census gate on the
  sign of the ratio does it (0 cells; minimum of the banked `qx_conv` is 0); "no cell at a rounding tie of
  `qc + qi > zcldlim`" - column 2 level 2 holds `0.5 + 0.5` of it exactly, and the sum of two terms has one
  rounding in any order. Not changed: the census row `256 strict clip, from inputs` counts below 0.1 only cloudy cells that enter neither branch
  (unclipped value exactly 0), not every cell below 0.1; it is used only as "not empty" (vote R6); the untouched cells of INTENT(OUT) arrays
  are a gfortran behaviour (rule N10); `exp` and `pow` are compared at the sampled arguments only. Settled later: an untracked file did not
  stop the job (vote R2, done in d6f46f3422; control job 11937799 with an untracked file in `banked/`: `worktree dirty`, exit status 2).
* Round 3, commit 341c7ee6da, codex (job 11934718): FIX. "Hard arithmetic and dtype handling look sound"; votes L1,
  L2, L3 all A. Fixed in ee6501c64e: (1) the guard of the saturation humidity in the relative-humidity branch was a
  hard `where` on model state with a kink at the floor: the floor is now added to the divisor, no branch;
  (2) in double the floor dominates below 42 K (cover near 0.5 in a cell without water): recorded in the
  docstring, with the float32 range (90 K); (3) the 1e-12 comparison of the sub-domain calls was
  normalised with a sentinel: it uses the assigned cells; (4) a loose sentence about the author's picks.
* Round 4, commit d1647eefd3, codex (job 11935060): SHIP, two NITs on statements, both corrected in 770889a837: the
  ramp of the Gaussian cover is meant before the limiters round its ends, and the temperature below which the floor
  matters is now measured, not derived.
* Round 2, commit d1647eefd3, GLM (`reviewD2_glm.out`): SHIP. "All findings closed; no refutation is wrong"; votes L1, L2,
  L3 all A; two NITs, voted as Q1 and Q2 and done in 770889a837. Control for Q1: with the `r8` library deleted the
  oracle job reports `GATE FAILED: the r8 control library is missing or is the oracle library (cmp status 2)` (job
  11936226).

### Stage E (independent audit of d1647eefd3) and what followed

* The audit re-ran the scheme's tests, the compare script, the oracle job and the rule checks and broke the port in six
  places (jobs 11935756 to 11935760, 11935821 to 11935823, 11935837): no defect in port, tests, fixtures or harness. It failed on
  three records: (1) the GLM column of L1 to L3 named a file instead of the vote: filled in; (2) choices of stages B to D
  without a vote: voted (M, P and Q items), which leaves no unasked choice; (3) the pull request said that the
  saturation humidity underflows below about 90 K in float32. Measured in job 11936161: it underflows at 77.2 K at 1000 hPa and
  75.0 K at 1 hPa (double: 41.6 and 41.5 K). What starts near 90 K is the effect of the floor on the divisors: it moves
  the cover by more than 0.01 below 90.4 K and by more than 0.1 below 88.6 K (double: 41.9 K for both), the highest of both
  pressures and both branches over nine humidities from 0 to twice saturation. Pull request and docstring now say this.
* The vote brought up two untested inputs of `icon_fsd` (codex, job 11936185), measured in job 11936202 and fixed in
  770889a837: `k_start` at or above the number of levels raised an `IndexError` with the ice part on (vote P1), and a
  negative `zcldlim` gave NaN in a cell without condensate (vote P2).
* Round 5, commit e1af752a59, codex (job 11937139): SHIP. "All six changes are closed. No merge-blocking BUG or RISK found";
  "Every vote row contains three votes ... I found no hidden unvoted choice". One NIT on this file: row M9 read as if every
  VJP test asked for a non-zero derivative; reworded.
* Round 6, commit 1cf552f24d, codex (job 11937145): SHIP, no finding. Round 3, same commit, GLM (`reviewR2_glm.out`): SHIP, "no break",
  two NITs on wording, both done after the second audit: row M9 stopped in mid-sentence; the message of the `r8` gate blamed that library even if
  the oracle's was the missing one.

### Second independent audit (of 1cf552f24d) and what followed

* The audit re-ran the oracle job, the compare script, the gap table, the scheme's tests and the rule checks, broke the port in five places and
  searched the default form for kinks (jobs 11937518 to 11937523, 11937565 to 11937567): no defect in arithmetic, tests, fixtures or harness. It
  failed on records and on sentences of the pull request; all are settled:
  (1) "every branch on model state is a smooth switch" left out `MAX(0, ratio)` and the bool stratocumulus flag: pull request and docstring name them;
  (2) "values and derivatives stay finite" in cold air had no temperature: measured (job 11937693) and written in the pull request, the
  docstring and the section "Smooth default"; test cells at 36 K; the cause is the pole of the saturation formula, as the audit supposed;
  (3) "bitwise the same" for the repo's saturation functions without its condition: added, here at the top of the file as well;
  (4) four reviewer remarks were not in this file (R1, R2, R3 and R6 above): voted and recorded;
  (5) the four red rule checks are named in OPEN item 6 and were run on main: three are green there.
* The code after this audit differs from 1cf552f24d in docstrings only; the tests have 24 more cold cells and the oracle job two changed gates.
* Round 7, commit 1569a50865 (the difference since 1cf552f24d and the new text of the pull request), codex (job 11937897): SHIP, "no earlier
  implementation finding was reopened", four NITs on the scope of statements, all corrected: "nothing is finite" below the pole (double precision is
  finite again more than about 6 K below it); the count of probe cells above the pole holds for coefficient set 1 only; the six cold-cell mutants
  are four of the twenty-seven, two of them run twice; the comparison shows the outputs of `cloud_diag` bitwise, not the saturation functions one by one.
* Round 8, commit 47138633fc, codex (job 11938049): SHIP, one NIT on the pull request (the stored gaps are differences from the exact form of
  the port, not from ICON's output): reworded. Round 4, same commit, GLM (`reviewE3_glm.out`): FIX. "Code changes are docstrings only";
  one finding on this file, right: the paragraph on cold air could be read as if the hard form were finite above the pole, but its
  relative-humidity branch is not (up to 75 K in float32); rewritten. Its count of the cases was wrong (the prompt held 12 of the 16 lines of the log,
  without the hard form of set 2). Three NITs, done: "no array is bitwise" says which arrays; the divisor `where`s are counted among
  the exact branches in docstring and pull request; the pull request no longer says "only down to 35.9 K".
* Round 9, commit 51308c4d8d, codex (job 11938223): SHIP, no finding on the branch. Round 5, same commit, GLM (`reviewE4_glm.out`): SHIP, every
  number of the paragraph on cold air compared with the log; three NITs. That paragraph gave underflow of the saturation humidity as the
  cause of the hard form's non-finite cells above the pole; in float32 the jobs do not show that (the humidity is 0 up to 77.2 K at 1000 hPa,
  job 11936161, the non-finite cells end at 75.0 K): cause removed. The docstring's heading "KNOWN DIFFERENCES (default vs ICON)" stays:
  the lines below it define the gap as default minus hard form. The pull request now quotes the log line behind its sentence on the
  saturation functions.
* Last answers of both reviewers and the head they name: `scope2/nwp_cloud_diag_fsd/verdicts.txt`.

## OPEN FOR COORDINATOR

1. Wiring is not part of this unit (brief). When it is decided: `cloud_diag` returns negative
   liquid water in the cases listed under Evidence, and its ICON caller zeroes cloud ice
   afterwards (interface :420); neither is inside the kernel.
2. In ICON the FSD routine sees `qv_tot`, `qc_tot`, `qi_tot`, `cc_tot` AFTER
   `nwp_cldcov_sanity_check` (scheme `nwp_slowphys_interface_postproc`). A chain test
   cloud cover -> sanity check -> FSD needs both branches merged; the two chained fixtures here
   skip the sanity check and are labelled synthetic.
3. Settled: the RH branch (`itype_wcld = 1`) stays ported although no ICON caller reaches it (vote A2,
   3 of 3; confirmed by the coordinator on 2026-12-24).
4. Seven votes were 2 to 1: B2 (GLM against the computed ties), B4 (codex wanted the unassigned
   `clc` / `clwc` cells banked as NaN), G8 (GLM wanted the layer-depth clamps left hard), H1 (GLM
   wanted a new compiled fixture for the three comparison operators no banked cell can see), M1 (GLM wanted
   1e-9 for eager against `jit`), Q1 (the author was outvoted) and R2 (GLM wanted the
   job's check left as in the other ICON job files).
5. The default's minimum spread (1 % of the saturation humidity, vote G2) also widens cells with a
   small positive `rcld`. How often ICON's turbulence scheme returns less than that is not
   measured; it matters only if this cloud scheme is wired.
6. Four rule checks are red on this branch and on its branch point 5aee8e3658 (job 11932201). None concerns this scheme; not touched.
   Three are `test_seeded_values_recover_defaults`, `test_as_dict_respects_declared_finite_bounds` and
   `test_spec_modules_matches_gate_annotated_set` of `tests/unit/test_param_collector.py`: from the branch's old base, green on main
   (job 11937676 on main at fce314a316: `1 failed, 73 passed`). The fourth, `test_no_canonical_formula_reimpl[exner_potential_temperature]`
   of `tests/test_no_formula_reimpl.py`, is the one that fails on main too.

## HANDOFF

Branch `feat/icon2-nwp_cloud_diag_fsd` (edit tree
`/burg-archive/glab/users/pg2328/_icon2_nwp_cloud_diag_fsd_edit`, job tree
`.../_icon2_nwp_cloud_diag_fsd_job`); logs, prompts and answers in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cloud_diag_fsd/` (job ids in `jobids.txt`;
`go.sh` pushes and moves the job tree, `sub.sh <label> "<command>"` submits on it); oracle build
output in `/burg-archive/glab/users/pg2328/_icon2_build/nwp_cloud_diag_fsd/` (can be deleted).

Done:

* Stage A: compiled oracle and 23 banked calls (last oracle run: job 11938181 at 98e3e1e080,
  `RESULT compare fix_oracle vs banked: 253/253 arrays of 23 calls equal, BITWISE`,
  `ORACLE_JOB_DONE`).
* Stage B: the port, bitwise on all 35 output arrays; mutant controls.
* Stage C: smooth default, gap table, tests, contract, parameter spec, records.
* Stage D and the repairs after the two audits of stage E: see the review record. Verification at 98e3e1e080 (a later
  commit that changes only this file does not need it again; `scope2/nwp_cloud_diag_fsd/verdicts.txt` names the head
  both reviewers answered SHIP on): compare and mutants job 11938176 (`35 arrays, 0 subnormal-only cells, ALL BITWISE`;
  `17 of 20 detected`, the three recorded survivors); gap table and smooth mutants job 11938177 (`gap table identical
  to the stored one`, `27 of 27 detected`); scheme tests job 11938178 (`304 passed`); rule checks job 11938179
  (`15377 passed, 4 skipped`: contracts, parameter specs, inline coefficients, constants, saturation,
  private imports) and job 11938180 (`4 failed, 194 passed`: dispatch, strict validation, formulas,
  reachability, parameter list, parameter bounds; the four failures are those of OPEN item 6); test mutants jobs 11936239
  (`27 of 27 detected`, at 770889a837) and 11937805 (`6 of 6 detected`, the cold cells, at d6f46f3422), both with the same arithmetic. Derivatives in cold air: job 11937693.
  `verify.sh` in the log directory submits the first five, `oracle.sh` the oracle job.

Next: the coordinator's merge decision on pull request 3076 (or a third audit of the new head).

Commands (each through `sub.sh`, with `X="XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'"` and `P=.physics-validator/icon_oracle/nwp_cloud_diag_fsd/port`):
`$X python $P/compare_port.py --libm` (also `--mutants`); `$X python $P/smooth_gaps.py OUT.json`
(also `--mutants <recorded json>`); `python -m pytest -n 4
tests/atmosphere/clouds/unit/test_icon_cloud_diag_fsd.py
tests/atmosphere/clouds/unit/test_icon_cloud_diag_fsd_smooth.py`. A change of a smooth form or width
re-measures the gap table: copy the new JSON over
`tests/atmosphere/clouds/unit/icon_cloud_diag_fsd_smooth_gaps.json`. The oracle job itself:
`sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<sha>
<job tree>/scripts/cluster/icon_physics/build_run_cloud_diag_fsd_oracle.sbatch` (about 20 s).

Votes: see the table; OPEN FOR COORDINATOR: the six items above.
