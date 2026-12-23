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

**State: stage A is done (compiled oracle, banked fixtures, coverage). No JAX port exists yet.**
Nothing existing in the repository was changed and nothing is wired.

## Routine table

Every SUBROUTINE / FUNCTION of the scheme's two files (checked with grep on the pinned files: one
routine each). Machine-readable copy: `docs/icon_port/schemes/nwp_cloud_diag_fsd.json`.

| file | line | routine | decision |
|---|---|---|---|
| `src/atm_phy_schemes/mo_cloud_diag.f90` | 47 | `cloud_diag` | port, both `itype_wcld` branches (vote A2); an unknown `itype_wcld` raises in the port (vote A3) |
| `src/atm_phy_schemes/mo_fsd.f90` | 39 | `calculate_fsd_mod` | port |

Called by `cloud_diag` but NOT rows of this scheme (file `mo_thdyn_functions.f90`, group
`nwp_thdyn_functions`, marked "reuse repo, no port" in the scope vote): `sat_pres_water` (:94),
`spec_humi` (:130), `dqsatdT` (:203). The oracle compiles ICON's own versions. Leads for stage B,
to be measured there, not decided here: `clouds/icon_cloud_cover.py::_fgew` has the arithmetic of
`sat_pres_water` and `_fgqv` that of `spec_humi` (both private to that module); `dqsatdT` is the
NWP form `c5les*(1 + vtmpc1*qs)*qs/(T - c4les)**2`, which is neither `icon_cloud_cover._dqsdt`
(`(1 - qs)`) nor exactly `icon_aes_graupel.icon_aes_dqsatdT` (same formula but `pow(d, 2.0)`
instead of `d*d`).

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
  (`sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<sha>`); it refuses a dirty tree or
  another commit, and compares a new run against the banked fixtures when they exist.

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
* Job 11922825 (commit 7846d11432, node g006, after review round 3) is the source of the
  banked text files (`manifest.txt`, `census.txt`, `coverage.txt`). It ended `ORACLE_JOB_FAILED`
  on purpose, on exactly two gates, `banked coverage.txt moved or missing` and `banked
  census.txt moved or missing` (a census row had been relabelled); all other lines as before:
  `253/253 ... BITWISE` against `r8`, `cov` and the banked `.npz`, `RESULT banked manifest.txt:
  same compiler, flags, sources and oracle library`.
* Coverage (`banked/coverage.txt`): `mo_cloud_diag.f90 (cloud_diag :47-235): 37 lines
  executed, 0 lines never executed, 1 lines with a never-taken branch`; `mo_fsd.f90
  (calculate_fsd_mod :39-263): 57 lines executed, 0 lines never executed, 0 lines with a
  never-taken branch`; `mo_thdyn_functions.f90 (sat_pres_water, spec_humi, dqsatdT): 10 lines
  executed, 0 never executed, 0 never-taken`.
* MIN/MAX census (`banked/census.txt`; cells summed over the fixtures of each kind; gfortran
  10.2 compiles MIN/MAX without a branch, so gcov cannot see their arms). From the inputs:
  Gaussian `MIN(zsig_max, rcld)` 2347 below / 203 tie / 446 above; `rcld` < 0 / = 0 / > 0:
  203 / 518 / 2275; FSD total-water cap 4576 below / 72 above; `MAX(cc_tot, 0.1)` 681 / 7 ties /
  2134; ice-water clips 24 below 1e-5 and 38 above 30 g/kg; layer-depth clips 272 below 1 m and
  822 above 500 m; detrainment ratio 3160 below 1 / 108 above. Clips of computed values, read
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
* `banked/`: 28 files, 572019 bytes (23 `.npz`, `meta.json`, `census.txt`, `coverage.txt`,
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

## Translation rules found so far

Read from the source and from the disassembly; none is tested against a port yet (stage B).
The tables of the earlier ICON ports apply (`../graupel_1mom/port/RULES.md` R1-R16,
`../cloud_cover/port/RULES.md` C1-C11, `../aes_tmx/RULES.md` T2).

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| N1 | `(...)**2` with an integer exponent: `mo_cloud_diag.f90:189`, `:196`, `mo_thdyn_functions.f90:219`, `zqtot**2` at `mo_fsd.f90:190` | gfortran 10.2 -O0: inline multiply, no call in `banked/minmax_sites.txt` | `y * y` |
| N2 | `zqtot**3` (`mo_fsd.f90:190`) | one `__powidf2` call at :190 (libgcc: `x * (x*x)`) | `x * (x * x)` |
| N3 | real exponents: `**0.4_wp` (:152), `**(1._wp/3._wp)`, `**1.5_wp`, `**(-0.17_wp)` (:198), `**(1/3)`, `**zu3`, `**ZU4` (:217), `**.11_wp`, `**.03_wp` (:223); `EXP` (:192, `mo_thdyn_functions.f90:103`) | `pow` x1, x3, x3, x2 and `exp` x1, x1 in the listing; `1._wp/3._wp` is a constant expression (the IEEE quotient, whenever it is evaluated) | glibc `pow` / `exp` through the `_pow` / `_exp` hooks of the compare script |
| N4 | `SIGN(1.0, dq)` (`mo_cloud_diag.f90:212`) | +1 for `dq = +0` (tie cell: `clc = 1`); `dq = -0` cannot come out of `qt - qs` | sign transfer (`copysign(1, dq)`), never `jnp.sign` (0 at 0) |
| N5 | `ql = clc(i,j,k) * gam * dq` with `clc = 0` | left to right; gives `-0.0` for `dq < 0` | keep the product, do not replace it by a literal 0 |
| N6 | statement-function renames `zqvap(zpsat_w(tl), pres)`, `zdqsdt(qs, tl)` | `mo_cloud_diag.f90:27-30`: `spec_humi(sat_pres_water(tl), pres)`, `dqsatdT(zqsat = qs, temp = tl)` (humidity first) | the NWP `mo_thdyn_functions` forms: `(1 + vtmpc1*qs)`, total pressure, `(T - c4les)**2` by N1 |
| N7 | saturation coefficients | run-time variables set by `init_satpres_coeffs(itype_satpres)`, 1 = DWD (default), 2 = IFS; `c1es = 610.78` in both | static config field with both sets (as `icon_cloud_cover._SATPRES`), `c5les = c3les*(tmelt - c4les)` in that order |
| N8 | constants `alvdcp = alv/cpd`, `rdv = rd/rv`, `o_m_rdv = 1 - rd/rv`, `vtmpc1 = rv/rd - 1`, `uc1 = 0.8`, `ucl = 1.0`, `uc2 = sqrt3` | ICON values: `rd` 287.04, `alv` 2.5008e6 differ from the repo's; `rv`, `cpd`, `tmelt` equal | `constants.R_d_icon`, `L_v_icon`, `R_v`, `c_pd`, `T_freeze`, folded in Python in ICON's order |
| N9 | `IF (itype_wcld == 1) ... ELSEIF (itype_wcld == 2)` | static integer; any other value falls through (clc unassigned, `clwc = qc`) | static Python dispatch; unknown value raises (vote A3) |
| N10 | loops `iis:iie`, `iks:ike` over INTENT(OUT) `clc`, `clwc` | cells outside are never assigned (formally undefined; gfortran leaves the caller's values, which is what is banked) | open: pass the caller's arrays through, or mask those cells in the compare (stage-B vote, B4) |
| N11 | `MIN` / `MAX` | gfortran 10.2 -O0: one `minsd` / `maxsd` per call, operand order chosen per site | `icon_switches.fmin_gf10 / fmax_gf10(p, q)` with `p` from the table below |
| F1 | `fsd(jl,jk) = fsd_background` for `jk = 1, klev`, then the clip `MIN(MAX(0.1, fsd), 3.575)` on EVERY cell of `jk = kstart, klev`, cloudy or not | `mo_fsd.f90:164-168`, `:256` | background, unclipped, above `kstart`; clipped background in clear cells from `kstart` down; INOUT cells outside `kidia:kfdia` untouched (defined by the standard, unlike N10) |
| F2 | `qsum_col = qsum_col + qc_tot + qi_tot` over `jk = kstart, klev` | sequential, top down, `(s + qc) + qi` | explicit loop over levels from `kstart`; not `jnp.sum` (21 output cells show the order) |
| F3 | `.2 + .01*zqtot + .0027*zqtot**2 - .00008*zqtot**3` | left to right | same order, N1 and N2 for the powers |
| F4 | `zqtot` is assigned twice | :178 from the DIAGNOSED `qv_tot + qc_tot + qi_tot` (liquid branch), :220 from the PROGNOSTIC `qv + qi` (ice branch) | two variables |
| F5 | `zliqf = qc_tot/(qi_tot + qc_tot)`, `zicef = qi_tot/(qi_tot + qc_tot)`, `fsd = zicef*zifsd + zliqf*zlfsd` | three separate tests: `zliqf` only if `qc_tot > zcldlim` (:185), `zicef` only if `lcalculate_ice_fsd .AND. qi_tot > zcldlim` (:215), both 0 otherwise; the combination is assigned only if `qi_tot + qc_tot > zcldlim` (:241), else the background stays; either value then passes the final clip (:256, rule F1) | three `where`s on exactly these tests (the ice one includes the static flag), safe denominator in the inactive arms, then the clip on every cell of `kstart:klev` |
| F6 | `IF (stratocumulus(jl) .OR. cc_tot > 0.95) zfracsdc = 0.17*zphic` | logical column input | state-independent selection for the flag; the `cc_tot` test is a traced switch (stage C) |
| F7 | `zdelz / .24_wp`, `zqtot / 10._wp`, `1.0/clc_diag`, `q/q_crit` | XLA folds a division by a literal into a multiplication | divisors read from a traced constants pytree (cloud-cover rule C4 / W2) |
| F8 | `fsd_background` is `REAL(rp)` | `rp = dp` in this build (`oracle_kinds_ok`); `rp = sp` under `__SINGLE_PRECISION` or `__SINGLE_PRECISION_ECRAD` (`mo_kind.f90:53-73`) | double; the single-precision build is not covered |
| F9 | `fsd_gridlen**(1/3)` and the other grid-length powers | recomputed per cell at -O0, inputs are configuration | may be computed once per call (same `pow`, same operands) |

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
4. `zcldlim` other than `1e-8` (a PARAMETER in ICON); `je > 1`; `ike < ke`; `lacc = .TRUE.`
   (OpenACC); the `rp = sp` build; `ipsat = 2` in `mo_thdyn_functions` (a PARAMETER, dead code).
5. Ties on computed thresholds other than the four placed ones, for instance `q = -q_crit` with
   `q_crit` 0.6 or 2.6. A tie inside a MIN/MAX returns the same value from either operand; the
   two placed Gaussian ties ARE such ties (cover argument exactly 0 and exactly 1), and the
   input-derived rows of `banked/census.txt` count 203 cells with `rcld = zsig_max`, 7 with
   `cc_tot = 0.1` and 1694 with a zero detrainment ratio (`MAX(0, 0)`), 0 at the other sites.
6. Real ICON model input: every fixture is synthetic, including the two chains.

## Votes (author / GLM glm-5.4 / codex; majority wins)

Prompts and answers: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cloud_diag_fsd/`
(`voteA..D_items.md`, `vote*_glm.out`, `vote*_codex.out`; codex jobs 11922616, 11922634,
11922653, 11922678). Option A is the author's pick in every item.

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

Reviewer remarks not turned into items, with the reason: GLM (B, round 2) asked for a policy for
the unassigned `fsd` cells: `fsd` is INTENT(INOUT), so those cells are defined to keep the
caller's values; the harness checks it. GLM (C) asked whether the port must match the
accumulation order bitwise: yes, the brief requires the hard form bitwise. GLM (D) asked for a
`clc_diag /= 0.5` fixture: it exists (A8). codex (A) asked for pinned sources, kind checks,
INTENT(IN) checks and the three-build comparison: all in the harness. codex (C) asked that the
level-flip check verify every reversed input array, not one: done.

Choices of this stage, as CLAUDE.md asks: every item of the table is VOTED. Changes made on a
reviewer's finding without a separate vote (author and codex agree, GLM not asked): the fixes
of review rounds 1-4 listed in the review record (strict-clip census rows with a 1e-9 margin,
the extra tie-input check, the stricter `compare`, the job gates on banked files and on the
output directory, the census label). UNASKED (1): which gates the control jobs 11922722 and
11922792 exercise and how (one ulp in one output cell, one ulp in the qv of one tie cell, a
halved `rcld`, two archives with an empty array). They are measurements on scratch copies and
changed no file; to revert them, ignore their logs.
Taken from the brief or the templates without a vote (not choices): gfortran 10.2 with
`-O0 -ffp-contract=off`, the `-fdefault-real-8` control and the `--coverage` build, bitwise
comparison, the `.npz` layout `in_*` / `out_*`, the Slurm resources of the template job files,
the conda python the other oracle jobs use.

## Review record (stage A harness; the port does not exist yet)

GLM REVIEW MISSING: the GLM API answered every review request with HTTP 429 (rate limit;
eight attempts during rounds 1-5), so the harness has been reviewed by codex only. GLM did cast
all its votes (rounds A-E above). Stage B should obtain the GLM review of the harness before
relying on it, or say UNREVIEWED-BY-GLM.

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
  or rely on an incorrect fixture."). The commit after a0040bd143 adds only the paragraph on
  the missing GLM review, this entry and the run lines of the handoff.

## OPEN FOR COORDINATOR

1. Wiring is not part of this unit (brief). When it is decided: `cloud_diag` returns negative
   liquid water in the cases listed under Evidence, and its ICON caller zeroes cloud ice
   afterwards (interface :420); neither is inside the kernel.
2. In ICON the FSD routine sees `qv_tot`, `qc_tot`, `qi_tot`, `cc_tot` AFTER
   `nwp_cldcov_sanity_check` (scheme `nwp_slowphys_interface_postproc`). A chain test
   cloud cover -> sanity check -> FSD needs both branches merged; the two chained fixtures here
   skip the sanity check and are labelled synthetic.
3. The RH branch (`itype_wcld = 1`) has banked fixtures and is meant to be ported, although no
   ICON caller reaches it (vote A2, 3 of 3). Say so if it should be left out instead.
4. Two votes were 2 to 1: B2 (GLM against the computed ties) and B4 (codex wanted the
   unassigned `clc` / `clwc` cells banked as NaN).
5. The harness review is codex-only (SHIP in round 5 after four FIX rounds); the GLM API was
   rate-limited for every review request (its votes were obtained earlier).

## HANDOFF

Branch `feat/icon2-nwp_cloud_diag_fsd` (edit tree
`/burg-archive/glab/users/pg2328/_icon2_nwp_cloud_diag_fsd_edit`, job tree
`.../_icon2_nwp_cloud_diag_fsd_job`); logs and vote files in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_cloud_diag_fsd/`
(job ids in `jobids.txt`); build output in
`/burg-archive/glab/users/pg2328/_icon2_build/nwp_cloud_diag_fsd/out/<job id>/` (about 3.5 MB per
run; `control_11922722/` and `control_11922792/` beside it are the controls' scratch copies;
all of it can be deleted).

Done (stage A):

* Routine table: this file and `docs/icon_port/schemes/nwp_cloud_diag_fsd.json` (2 rows, all
  flags false).
* Oracle harness and job file; the `.npz` banked from job 11922702 at commit 71974b2997
  (`253/253 arrays of 23 calls equal, BITWISE` against the `-fdefault-real-8` control and
  against the coverage build; `problems: none`), reproduced bitwise by jobs 11922718, 11922734
  and, after the fixes of review round 1, 11922767 at 2db65015f7 (`RESULT compare fix_oracle vs
  banked: 253/253 arrays of 23 calls equal, BITWISE`, `ORACLE_JOB_DONE`).
* The banked text files were re-banked twice after review fixes that changed the census rows
  (jobs 11922767 and 11922825; the current ones are job 11922825's); the fixture values never
  moved. The wrapper is unchanged since
  the first banking commit and `fixtures.py` changed only in `_qs_ref` (a coefficient-set
  argument; same bits for the default set), `cd_census` / `fsd_census` and comments
  (`git diff 71974b2997 HEAD -- <harness>/fixtures.py`). Run at 473e9082a5, the commit that
  re-banked them last: job 11922831, `RESULT compare fix_oracle vs banked: 253/253 arrays of 23
  calls equal, BITWISE`, `RESULT banked coverage.txt: identical`, `RESULT banked census.txt:
  identical`, `RESULT banked minmax_sites.txt: identical`, `RESULT banked manifest.txt: same
  compiler, flags, sources and oracle library`, `ORACLE_JOB_DONE`; the same lines at a0040bd143
  (job 11922858). Later commits change only this file; the run at the branch head is the
  newest `oracle_<job>.log` in the log directory and is quoted in the stage-A report.
* Coverage: every line of both routines executed; UNCOVERED list above.

Next (stage B, hard port):

1. Vote the module location (new files `clouds/icon_cloud_diag.py` and `clouds/icon_fsd.py`
   merge without conflict; the scout suggested adding to `clouds/icon_cloud_cover.py`, which
   other branches may touch), the saturation helpers (leads in the routine-table section), and
   N10 (pass-through or mask).
2. Write `port/compare_port.py` on the pattern of `../cloud_cover/port/compare_port.py`
   (glibc `exp` / `pow` hooks, `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
   --xla_disable_hlo_passes=algsimp'`, x64) over all 23 banked calls; `meta.json` holds the
   options of every call (1-based inclusive index ranges).
3. Mutant controls, each to be SHOWN not bitwise (none is measured yet): `jnp.sign` for N4
   (the tie cell `cd_gauss_base` column 0 level 1 would give cover 0.5 instead of 1), another
   summation order for F2 (`fsd_base` and `fsd_flipped` differ in 21 cells), clipping every
   level for F1 (`fsd_subdomain_bg4` holds 4.0 above `kstart`), `pow` for N2. `<` for `<=` at
   `q = -q_crit` (column 0 level 7): in `cd_gauss_base` both arms give +0 at the tie, but in
   `cd_gauss_clc075` the middle arm would give `-0.0` (`q + zq_max < 0` there) where ICON's
   banked value is `+0.0` (the neighbour one ulp above is -6.4e-20), so that fixture should
   catch it (codex, review round 2). Whether `>` for `>=` at `q = zq_max` (column 0 level 10)
   changes a bit is not known: the two arms agree to rounding there.
4. The MIN/MAX operand order cannot be tested (UNCOVERED 2): take it from the table.

To re-run the oracle job (about 20 s once it starts): `git -C <job tree> checkout --detach <sha>`
on a pushed commit, then `sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<sha>
<job tree>/scripts/cluster/icon_physics/build_run_cloud_diag_fsd_oracle.sbatch`; the decisive
lines are `RESULT compare fix_oracle vs banked: ... BITWISE` and `ORACLE_JOB_DONE`.

Open votes: none. Open review: GLM (see the review record). OPEN FOR COORDINATOR: the five
items above.
