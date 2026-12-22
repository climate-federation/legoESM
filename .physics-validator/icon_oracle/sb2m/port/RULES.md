# ICON 2-moment Seifert-Beheng port — ForTress translation rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10 7de853356c, `mo_2mom_mcrph_driver.f90::two_moment_mcrph` (NWP
`inwp_gscp = 4` call: `l_cv = .TRUE.`, `ithermo_water = 0`, no nccn/ninpot/qgl/qhl, no TKE),
`cfg_2mom_default` with `two_moment_mcrph_init(igscp=4)`, `init_satpres_coeffs(1)` (NWP
namelist default). Compiled gfortran 8.5.0 `-O0 -ffp-contract=off` WITHOUT
`-fdefault-real-8` (ICON's own build configs never set it, vote V1), glibc 2.28, Xeon Gold
6226R. Harness: `../oracle_wrapper.f90` (BIND(C)), `../stubs.f90`, `../run_oracle.py`;
build+fixtures job `scripts/cluster/icon_physics/build_run_sb2m_oracle.sbatch`, banked by job
11793915 (`../banked/MANIFEST.txt`). Port:
`packages/atmosphere/legoesm/atmosphere/physics/microphysics/_icon_2mom.py` (`icon_2mom`: the whole
call with ice since S5; stage 1 was the warm chain).
Bitwise configuration: x64, glibc `exp`/`log`/`pow`/`tanh` via hooks (host callbacks),
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules (Fortran pattern | guard | JAX emission)

Rules R1–R11 and R16 of `../../graupel_1mom/port/RULES.md` are reused unchanged (EXP hook,
gfortran MIN/MAX lowering, `x**2`→`x*x`, traced constants, no FMA, kept operation order, masked
`IF`, `lax.scan` over levels, 1-based→0-based, subnormal FTZ). Additions:

| id | Fortran pattern | guard (where claimed correct) | JAX emission |
|---|---|---|---|
| S1 | default-REAL literal (`0.333333`, `-1./3.`, `114.0137`, `9.292`, `0.1`, prepare's `1.0e-12`) | no `-fdefault-real-8` (ICON build) | `float(np.float32(x))` (`_f32`) |
| S2 | `LOG`, `TANH`, `x**y` real | real(8), runtime args | `_log`, `_tanh`, `_pow` hooks (glibc in the bitwise run) |
| S3 | `x**3`, `x**4` | real, integer literal | `x*(x*x)`, `(x*x)*(x*x)` (graupel R4) |
| S4 | `N_sc**n_f`, `L_wd**2`, `pi/6*rho_w` and other PARAMETER expressions | compile-time folded (MPFR, correctly rounded) | host-side Python float64 in the same order |
| S5 | per-level `clouds_twomoment(ik_slice k..k)` inside the sedimentation loop `k = kts+1, kte` | `i2mom_solver = 1` | `lax.scan` over 0-based `k = 1..nlev-1`; carry = rain q/n fluxes and speeds; level 0 (= ICON `ks`) skips per-level microphysics and sedimentation but gets the entry/exit clips, density conversion and number limits |
| S6 | `ccn_activation_sk_4d` uses `cloud%q(i,kp1)` | k ascending, kp1 not yet processed | `qc_kp1` = prepared (post-`prepare_twomoment`) input |
| S7 | Segal-Khain `otab` literals `42.2e6_wp` | source literal | `float("42.2e6")` parsed, not `42.2*1e6` |
| S8 | `MIN(FLOOR((x - x(1))*odx) + 1, n-1)` 1-based table index | x clamped into table | `min(floor((x - x[0])*odx), n-2)` 0-based |
| S9 | c1es..c4les in `mo_granules_phys` | non-Cray build: run-time variables set by `init_satpres_coeffs` | harness calls `init_satpres_coeffs(1)`; port uses the DWD values |
| S10 | real `**` INTEGER variable (`moment_gamma` `**n`) | INTEGER(4) exponent, gfortran -O0 (`__builtin_powi` -> libgcc `__powidf2`) | `_powi`: square-and-multiply from r = 1 (n = 2 gives `1*(x*x)` = `x*x`) |
| S11 | `GAMMA`, `LOG`, `EXP`, real `**` at init (host side) | glibc, run-time arguments | ctypes libm `tgamma` (V24); `math.log` / `math.exp` / float `**` (CPython calls libm `log` / `exp` / `pow`); `x**0.5` stays `pow` (no `sqrt` folding without -funsafe-math) |
| S12 | default-REAL literal in a PARAMETER structure constructor or DATA statement (`0.333333`, `0.399E-05`) | no `-fdefault-real-8` | `_f32("literal")`: the decimal string rounded once to binary32, round-half-even (exact `Fraction` check of the neighbours, no decimal->double->float double rounding) |
| S13 | `NINT(0.01*(n-1))` | default-REAL product of a REAL(4) literal and an INTEGER | binary32 product (`np.float32`), then round half away from zero on the exact value (`_nint`) |
| S14 | `INTENT(OUT)` derived-type dummy with default-initialised components (`init_2mom_sedi_vel`) | gfortran resets those components on entry | every particle_coeffs field starts at `missing` (= `-HUGE(1._wp)`) and only the fields the source sets are overwritten |
| S15 | PRIVATE module array (`afrac_*`, `INCLUDE 'phillips_nucleation_2010.incf'`, `REAL(sp)` (0:100, 0:100), DATA) | static storage: entries no DATA covers stay 0 | port parses the verbatim incf with S12; the oracle reads the compiled storage via the library's symbol table (V30) |
| S16 | `x(n-1) = fit(a)`, then `dx = x(n-1)/(n-2)` and the loop `x(i) = (i-1)*dx` over `i = 1..n-1` | source order (`incgfct_lower_lookupcreate`) | the fitted `x(n-1)` is overwritten by `(n-2)*dx` exactly as in Fortran; `x(n) = (n-1)*dx`, `igf(n) = GAMMA(a)` |
| S17 | default-REAL (REAL(4)) locals and mixed-kind expressions (`xt = (274.- REAL(T))/ttstep`, `(AINT(xt) + 1.0_wp - xt)`, `(xt - AINT(xt)) * afrac(tt+1,99)`, `(xt-AINT(xt))*(xs-ssr)*afrac(..)`) | no `-fdefault-real-8`; gfortran evaluates each binary node in its operands' kind and widens REAL(4) only where the other operand is REAL(8); x86-64 SSE single precision (no excess precision) | `jnp.float32` ops for every REAL(4) (x) REAL(4) node, including products with the REAL(sp) tables; `.astype(float64)` exactly at each mixed-kind node; `REAL(x_wp)` = `.astype(float32)` (round to nearest even) |
| S18 | `INT(x)`, `AINT(x)`, `MAX(1, INT(xs))`, `MIN(xt, REAL(ttmax-1))` on REAL(4) | x >= 0 where the branch is active | `astype(int32)` (truncation), `jnp.trunc` in float32, integer `jnp.maximum`, R2 lowering in float32; masked cells get index 0 (the gathered value is never selected) |
| S19 | `IF` arm nested inside a guard that contradicts it (`cloud_freeze`: `IF (T_c > -30)` inside `IF (T_c < -30)`) | unreachable for every input | not emitted; listed UNCOVERED (dead code) |
| S20 | constant leading subtree of a run-time expression (`2.0_wp*pi / L_ew * D*n*dt`, `L_wd**2 / (K_T*R_d*T_3**2) + ...`, `grav / cp * w`, `8.0_wp*k_b*T_a/(pi*ma_w)`, `(4.0_wp*pi)/svol*n_i...`) | gfortran front end folds a binary node only when both operands are constants (left-associative parse) | that subtree host-side float64 in source order, passed as one traced constant (extends S4/R6); the remaining nodes in source order in the kernel |
| S21 | module variable assigned inside the routine on every call (`na_dust = 160.e4_wp`, `na_soot = 30.e6_wp`, `na_orga = 0.e0_wp` for `nuc_typ == 6`) and REAL(wp) module variables never written (`ni_het_max`, `ni_hom_max`) | REAL(wp) declarations, static `nuc_typ = 6` | traced constants with the assigned values (`_NA_*`, `_NI_*`) |
| S22 | run-time expression whose operands are all init-time values (`x_conv_ii = (D_conv_ii/snow%a_geo)**(1./snow%b_geo)`, `xmax_ice = ((D_rainfrz_ig/rain%a_geo)**(1.0_wp/rain%b_geo))**rain%mu`, `const5 = alpha_spacefilling*rho_w/rho_ice`, `const1 = const0*ptype%ecoll_c`, `ptype%s_vel**2`, `rain_g1/rain_g2`) | values fixed for the run; gfortran evaluates them per call with glibc `pow` and IEEE division in source order | host-side float64 in source order (Python `**` = C `pow` of the same glibc), one traced constant each (vote V71; extends S20) |
| S23 | equidistant table lookups `estick_ltab_equi`, `incgfct_lower_lookup`, `incgfct_upper_lookup`, `dmin_wg_gr_ltab_equi` | tables from S2 / the D_min file; indices from S8 | clamp with `_fmin`/`_fmax` in source argument order, S8 index `min(floor((x - x(1))*odx), n-2)` (0-based; gamma tables `floor(x*odx)` since x(1) = 0), interpolation in source operation order (`upper`: `igf(n) - igf(iu) - (...)`, then `MAX(., 0.0)`); D_min outer arms: `T >= x2(n2)` -> 0, `T < x2(1)` -> `999.99e0_wp` (REAL(wp)), tetra-linear in the source's p, T, q_w, q_i order |
| S24 | optional shedding arguments PRESENT and `SELECT CASE (cfg_params%itype_shedding_gh)` with the default 0 | no CASE matches 0 | not emitted; the shedding arms (CASE 1, 2) are UNCOVERED (V29/V53/V66) |
| S25 | repeated in-place updates of one derived-type field within a cell (`ice%q = ice%q + rime_q`, then `ice%n = ice%n + mult_n`, then `q_i = ice%q(i,k)` for the conversion; locals `n_i, q_i, x_i, d_i` taken before the first arm) | per-cell statement order; arms gated by `IF` on the same cell | functional state dict updated in statement order, each arm masked by its condition; locals captured where the source assigns them |
| S26 | `read_dmin_wetgrowth_table` + `init_dmin_wg_gr_ltab_equi(ndT = 61)` | file attributes within 1e-3 of the selected particle's geometry | host float64: fill (`|d - fill| < 1e-6` -> `999.99` default REAL, S1), unit conversions in source order, `x2(j) = minT + (j-1)*dx2`, `ju` defaults to 1 and the search `EXIT`s at the first bracketing interval, linear resampling in source order; file dims (nqi, nqw, ntemp, npres) transposed to Fortran order. See [init coverage](../rem_b/RULES.md#driver-and-run-start-initialization) for alternate files and generation. |
| S27 | constant subtree with an intrinsic of constants (`ams * N0s * GAMMA(bms+1.0_wp)`, `amg * N0g * GAMMA(bmg+1.0_wp)`, `1.0_wp/(1.0_wp+bmg)` in `set_qns` / `set_qng`) | gfortran front end folds it (MPFR, each node correctly rounded) | host-side float64 in source order; `GAMMA` = libm `tgamma` (ctypes), which equals the correctly rounded value for these arguments (Gamma(3) = 2 exact; Gamma(4.1): tgamma = mpmath 300-bit rounded value 0x1.b402035328dd6p+2, CPython `math.gamma` is 1 ulp off and is not used) |
| S28 | `qi / 1e-10` (`set_qni`), default-REAL literal divisor | no `-fdefault-real-8` | `_f32("1e-10")` as a traced divisor (division kept, S1) |
| S29 | function result from dummy arguments (`set_qnh_expPSD_N0const(q, 750.0_wp, 1.0e6_wp)`: `pi * rhobulk_hail * N0_h`) | not a PARAMETER: evaluated at run time per call in source order | host-side float64 `(pi*750)*1e6` (IEEE, same order); `N0_h * EXP(LOG(q/den)*0.25_wp)` in the kernel, masked log argument where `q < 1e-20` |
| S30 | `clouds_twomoment_implicit` with all five species: `particle_meanmass` + `sedi_vel_rain` / `sedi_vel_sphere` at level k, `implicit_core` x10 (q, n per species), per-level `clouds_twomoment`, latent heat, `implicit_time` x10, `qrsflux(:,k) = qr+qi+qs+qg+qh` new fluxes | `i2mom_solver = 1`, `lprogmelt = .FALSE.`, `lmicro_impl = .TRUE.` | one `lax.scan` (extends S5): carry = (flux_new, flux_now, vsed_new) for 10 moments, `vsed_new` starts at each species' `vsedi_min`; velocities from the level's state before `implicit_core`; `qrsflux` sum left-associative in source order; LHN arm (`ldass_lhn`, static kwarg) zeroes level 0 (= `kts`) |
| S31 | driver post loop: `IF (qi(ii,kk) == 0) ninact = ninact - ninact*(1/tau_inact)*dt` | after `post_twomoment` and the final clips, specific units; integer 0 compares as 0.0 (`-0.0` counts as zero) | `jnp.where(out["qi"] == 0.0, ...)` on the clipped specific q_i |
| S32 | `dep_rate_ice/snow` local to `clouds_twomoment`, zeroed on entry, accumulated by `vapor_dep_relaxation`, read by `ice_riming` / `snow_riming` | per-level call (ik_slice k..k) | zeros per level passed into `_vapor_dep_relaxation`, its returned rates passed to the two riming calls |

## Evidence, stage S5 (whole `two_moment_mcrph` call with ice: `icon_2mom`)

- Oracle job 11797843 (head 7db84f3a0c, node g180, lib_oracle 94d9d63b..): `RESULT fixtures
  banked: 39 npz`; `RESULT banked fixtures reproduced: 43 files checked (cmp byte-identical,
  s2_* included)`; warm0 control `1858/1858 arrays bitwise equal` (`--skip mcrph_ice`, V75);
  `RESULT switch live mcrph_ice_dt30.npz: ... changed {'out_tk': 276, 'out_qv': 262} -> True`
  (same dt60); r8 control 1527/2026 (every ice whole-call output but qrsflux differs).
  New fixtures (16 mixed-phase columns x 20 levels, V76): mcrph_ice_dt30/60 (ldass_lhn off),
  mcrph_ice_lhn_dt30/60 (on); oracle liveness prec_r/i/s/g/h nonzero in 6/11/11/9/9 columns,
  qrsflux nonzero 257/320 cells on the LHN arm.
- Port job 11797849 (head 8d5cb108b0, node g202), lane B (glibc hooks, SSE4_2, algsimp off):
  `RESULT whole call mcrph_dt30/mcrph_dt60/mcrph_ice_dt30/mcrph_ice_dt60/mcrph_ice_lhn_dt30/
  mcrph_ice_lhn_dt60: BITWISE` (every output: 15 INOUT fields, prec_r/i/s/g/h, qrsflux);
  `RESULT port-vs-oracle (libm=True): ALL BITWISE` (every S1-S4 per-process fixture and the S2
  tables included). Lanes A rc 4, C rc 4, D rc 4, F rc 4, G rc 4, H rc 4, I rc 4
  (snow alfa_q x (1+2^-50): 108 / 137 / 141 / 171 cells differ in mcrph_ice[_lhn]_dt30/60, warm
  whole call bitwise: the mutant reaches only the ice whole call); test_icon_2mom `16 passed`;
  `PORT_JOB_DONE`, sacct COMPLETED 0:0 in 29m46s. Ratchets: the `_icon_2mom.py` physics-contract
  failure (`{**_SPECIES_UNITS}` is not a pure literal) was fixed after the job by inlining
  the units, so the contract is a pure literal again (srun on head 3bb9ee5759: ratchets filtered to `_icon_2mom` / discovery / partition,
  `28 passed`); the other five failures are in files this branch does not touch.

## Evidence, stage S4 (collection, riming, conversion, freezing, per call; not wired into `icon_2mom_warm`)

- Oracle job 11797835 (`build_run_sb2m_oracle.sbatch`, head 77dfe4f41a, node g204, job-private run
  dir with the release `dmin_wetgrowth_lookup.nc`, sha256 94aaa4bd..afc32 in the manifest):
  `RESULT fixtures banked: 35 npz`; every previously banked file reproduced byte-identical
  (`26 files checked (cmp byte-identical, s2_* included)`); iicephase 1 vs 0 `1858/1858`; the
  `-fdefault-real-8` control `1441/1858` (all 16 S4 processes and `s2_dmin` differ: default-REAL
  literals load-bearing). Banked `proc_21..proc_36` (16 columns x 20 levels, dt 30 s) and
  `s2_dmin` (`../banked/MANIFEST.txt`).
- Port job 11797840 (`compare_sb2m_port.sbatch`, head ced0c2597b): lane B every S4 process
  BITWISE at the first attempt, `s2_dmin: 14/14 bitwise`, all S1-S3 groups unchanged,
  `ALL BITWISE`, B rc 0. D rc 4, F rc 4, G rc 4; H (`pi4 * (1 + 2^-50)`, S4 processes only)
  `12 checks not bitwise` = exactly the 12 processes that read pi4 (snow / graupel
  self-collection, wet-growth conversion and rain freezing do not, and stay BITWISE), H rc 4; `test_icon_2mom` 15 passed; `_icon_2mom*.py` clean in all four guardrail
  ratchets (5 failures, all in files this branch does not touch). Job COMPLETED 0:0.
- Coverage (cells, `RESULT coverage`, lane B): ice_selfcoll active 111, N x_conv cap 16;
  snow_selfcoll 195; graupel_selfcoll wet 90 / dry 75; ppc active sic 153, gic 123, gsc 165,
  hic 123, hsc 165, q cap sic 3, gic 1, gsc 10, hsc 3; wet growth candidate 16, convert 13;
  ice_riming cloud core 50, rain core 43, dep-dominated 13, cloud rimed 37, to graupel 13, rain
  rimed 34, rain warm back 21, rain to graupel 10, rain stays 3; snow_riming cloud core 82, rain
  core 82, dep-dominated 20, cloud rimed 62, to graupel 24, rain rimed 62, warm back 33, to
  graupel 24, stays 5; particle cloud riming (graupel, hail) active 106, splinters 14, enhanced
  melting 46; particle rain riming active 96, splinters 13, enhanced melting 44; rain_freeze
  small instant 60, small none 106, cold all 9, heterogeneous 53, scale q 14, scale n 12.
- Liveness (oracle values changed): ice_selfcollection 444, snow_selfcollection 190, ppc ice-snow
  444, graupel_selfcollection 160, ppc ice-graupel 354, snow-graupel 480, wet-growth conversion 40,
  ppc ice-hail 354, snow-hail 480, ice_riming 255, snow_riming 454, cloud riming hail/graupel 466,
  rain riming hail/graupel 358, rain_freeze 503.

## Evidence, stage S3 (mixed-phase processes, per call; not wired into `icon_2mom_warm`)

- Oracle job 11797180 (`build_run_sb2m_oracle.sbatch`, head d302fda166, node g007): `RESULT fixtures
  banked: 19 npz`; stage-1 fixtures reproduced byte-identical (11 files); iicephase 1 vs 0
  `1204/1204 arrays bitwise equal`; the `-fdefault-real-8` control `866/1204` (S3 differs in procs
  11, 13, 15-20, not in 12 or 14: S1/S17 default-REAL literals load-bearing in S3). Banked
  `proc_11..proc_20` (12 columns x 20 levels, dt 30 s; `../banked/MANIFEST.txt`).
- First port compare on the fresh oracle output (srun 11797186, lane-B recipe): every S3 process
  BITWISE at the first attempt, `RESULT port-vs-oracle (libm=True): ALL BITWISE` (no counterexample;
  S17-S21 were written from the source).
- Port job 11797776 (`compare_sb2m_port.sbatch`, head 0182f3bec5): lane B all ten S3 processes
  BITWISE, stage-1 processes, S2 groups and whole call dt 30/60 BITWISE, `ALL BITWISE`, B rc 0;
  D rc 4; F rc 4; G (`c3ies * (1 + 2^-50)`) homhet 3 cells and vapor_dep_relaxation 342 cells
  differ, G rc 4; `test_icon_2mom` 14 passed. The guardrail step flagged one inline literal in
  `_s3_constants` (`8.0 * k_b`), moved to module level (`_KHL_VTH_NUM`, same float64 operation);
  the rerun at the fixed head is recorded in the next bullet.
- Port job 11797800 (head b5f10d808e, after the move): lane B `ALL BITWISE` (B rc 0), D rc 4, F rc 4,
  G rc 4, `test_icon_2mom` 14 passed, `_icon_2mom.py` clean in all four guardrail ratchets (the 5
  remaining ratchet failures are in files this branch does not touch). Job COMPLETED 0:0.
- Liveness (oracle values changed): homhet 365, cloud_freeze 151, vapor_dep_relaxation 581,
  ice_melting 102, snow_melting 173, graupel_melting 164, hail_melting 164, evaporation
  snow/graupel/hail 162 each.
- Coverage (cells, `RESULT coverage`, `_branch` recorder, eager): Phillips active 127, deposition 69,
  immersion 58, xt cap 21, xs cap 45, xs < 1 5, ndiag cap 9; homhet candidate 41, event 27,
  vapour-limited 26, ni_hom cap 26, w <= w_pre 14, w_pre clamped to 0 6; cloud_freeze rate 19,
  instant 12, N from mass 7, q cap 13, N cap 12; ice clamp min 26 / max 13; vapor_dep active 158,
  saturated skip 10, sublimation 22, x_i < eps 59, ice fv floor 56, ice limiter 11, snow fv floor 2;
  ice_melting to cloud 14 / to rain 12; snow_melting active 66, instant 21, negative 22, q cap 38,
  N floor 3; graupel/hail melting active 66, negative 22, q cap 29/5; evaporation (snow, graupel,
  hail) active 66, evaporating 54, q cap 5, N cap 5/0/2.

## Evidence, stage S2 (init-time state, `_icon_2mom_tables.py`)

- Oracle job 11795193 (`build_run_sb2m_oracle.sbatch`, head 4c279c8c58): the 11 stage-1 banked
  fixtures reproduced byte-identical (`cmp`, `RESULT banked stage-1 fixtures reproduced: 11 files
  checked`); iicephase 1 vs 0 `804/804 arrays bitwise equal`; the `-fdefault-real-8` control differs
  in 277 S2 arrays (S1/S12 load-bearing for S2 too). S2 groups banked (`../banked/MANIFEST.txt`).
- Port job 11795201 (`compare_sb2m_port.sbatch`, head db73f571ce): lane B `s2_coefficients: 456/456`, `s2_ints: 18/18`, `s2_gamtab: 45/45`, `s2_estick: 12/12`, `s2_phillips: 3/3 bitwise`, `port-vs-oracle (libm=True): ALL BITWISE`; the S2 groups are also bitwise in lanes A and C (pure host Python, no XLA). Stage-1 lane D still rc 4; pytest 14 passed.
- Mutant lane F (`gsc_delta_q_ab` moved 1 ulp up): `s2_coefficients: 455/456 bitwise differ [gsc_delta_q_ab(1)]`, F rc=4 (caught).
- First port run against the fresh oracle output (srun before banking): all five groups bitwise
  at the first attempt (no counterexample; rules S10-S16 were written from the source).
- Coverage: 456 coefficients (117 of them `missing` by construction), 18 integer switches/sizes,
  5 gamma tables (each x, igf 2000; xhr, igfhr 10; 5 scalars), 3 sticking tables (801 + 2 scalars),
  3 Phillips tables float32 101x101 (1134 nonzero entries). In `gamma_p` both the series and the
  continued-fraction arms run in every table (banked x < a+1 / x >= a+1: a=6 989/1010, a=9
  1077/922, a=12 1142/857; rain and graupel share a); in `e_stick` only
  istick 5 (every piece of the piecewise-linear branch: the table spans -70..10 C) and istick 10.

## Evidence (job 11795056, `compare_sb2m_port.sbatch`, 13 fixture columns)

- Re-run before S2 (step 0, job 11795165): lane B ALL BITWISE, mutant lane D rc 4, pytest 13 passed.

- B (glibc hooks, SSE4_2, algsimp off): coefficients 18/18, SK table 6/6, processes 7/7,
  whole call dt 30 s and 60 s (oracle changed 1146 values each) — `RESULT port-vs-oracle
  (libm=True): ALL BITWISE`.
- C (algsimp ON): also ALL BITWISE on the banked cases (parity there only; the bitwise lane keeps algsimp off).
- D mutant (`au_k1 * (1 + 2^-50)`): autoconversion (75 cells) and whole call (33/30 cells) not
  bitwise (rc 4) — the compare can fail; the job gates on B rc 0, D rc 4 and `test_icon_2mom` (19 passed).
- A default path (XLA exp/log/pow/tanh, default ISA): max relative difference 1.4e-14
  over processes and whole call — recorded, not a defect.
- Oracle rebuild jobs 11794017, 11794961 and 11795007 (job-private build dir) reproduce the banked
  fixtures byte-identical (`cmp`).
- iicephase positive control (gating): the same columns 40 K colder with seeded cloud ice,
  identical inputs, finite outputs; iicephase 1 vs 0 changes tk in 272 and q_v in 215 cells
  (job 11795007; 16/42 arrays, tk up to 2.8 K in job 11794961), so the warm 1-vs-0 equality
  below is not an inert switch.
- Oracle controls (job 11793915): `iicephase 1 vs 0: 270/270 arrays bitwise` (inputs and outputs) (the ice block
  is a no-op on warm ice-free columns, so stage 1 is the default configuration's full path
  there); `-fdefault-real-8` control differs in 25/270 arrays (245/270 bitwise) (S1 is load-bearing).
- Counterexamples that revised the harness: (1) the first oracle never evaporated
  (`e_sw = 0`, S9); (2) SK literal construction (S7).

## Votes (author / GLM / codex; majority)

| id | question | votes | result |
|---|---|---|---|
| V1 | primary oracle build flags | a/a/a | no `-fdefault-real-8`; r8 build as control |
| V2 | oracle granularity | a/a/a | whole call + per-routine wrappers |
| V3 | build dependencies | a/a/a | stub modules + conda netcdf-fortran |
| V4 | stage-1 scope | a/a/a | warm chain; port raises on cold cells or ice species |
| V5 | placement before wiring | a/a/a | private `microphysics/_icon_2mom.py`, not dispatched |
| V6 | fixture columns | a/c/a | 10 synthetic warm columns incl. GLM's q>0/N=0 and activation-only |
| V7 | match criterion | a/a/a | bitwise x64 under the recipe; default-path ULP gap recorded |
| V8 | units | a/a/a | ICON-native (specific q kg/kg, specific numbers 1/kg) |
| V9 | conservation test | a/a/a | diagnostic output `rain_flux_now`; test dW = -0.5 dt (F_now + F_new) |
| V10 | closure tolerance | a/a/a | per column abs residual <= 1e-12 x column water (x64) |
| V11 | stage boundary | a/a/a | draft PR with stage 1 hard form; RULE-5 smoothing = stage 2 |
| V12 | ratchet for SB2001 1/20 | a/a/a | `# coeff-ok:` on the line |
| V13 | review fixes: fixture columns 10/11, NaN + unported-field guards, partial tracker flags | author + reviewer (GLM r2 / codex r1) | adopted |
| V14 | codex r2 fixes: guard on every output, float64/shape/positivity entry checks, negative-rain column 12, fixture/coefficient schema checks, two more partial tracker flags | author + reviewer (codex r2) | adopted |
| V15 | codex r3 / GLM r5 fixes: dt finite scalar, tk 2-D, non-finite fixtures fail, port coefficient dtype/shape, job-private oracle build dir, whole ICON clone clean + externals at ICON gitlink | author + reviewers (codex r3, GLM r5) | adopted |
| V16 | codex r4 / GLM r6 fixes: domain guard on fixed ICON tmelt, dt float64 scalar, whole-call liveness gate, coefficient finiteness, dt=0 test | author + reviewers (codex r4, GLM r6) | adopted |
| V17 | codex r5 fixes: cold seeded-ice iicephase control (−40 K, q_i 1e-5, N_i 1e5 in levels 10-19), masked log argument in set_default_n, raw-state budget test with the entry-clip addition; NaN-gradient test deferred to stage 2 (V11, port is differentiable False) | author + reviewer (codex r5) | adopted |
| V18 | codex r6 fixes: constants must equal ICON default (runtime check), positive control requires identical inputs + finite + tk/q_v change | author + reviewer (codex r6) | adopted |
| V19 | codex r7 fix: each constant must be a 0-d array of the reference dtype (float32-rounded q_crit compared equal) | author + reviewer (codex r7) | adopted |
| V20 | codex r8 fix: ice-free guard on magnitude bits (subnormal ice rejected despite XLA DAZ; ±0 accepted) | author + reviewer (codex r8) | adopted |
| V21 | stage-1 fixture columns 0-12 (incl. review-added 10-12) vs dropping 10-12 | a/a/a | keep all 13 |
| V22 | cold positive control: -40 K, q_i 1e-5, N_i 1e5 levels 10-19 vs -20 K | a/a/a | keep -40 K |
| V23 | review-added input guards: keep all vs keep only shape/dtype/dt-scalar/unported-key ValueErrors + warm/ice-free domain check | a/b/b | (b): constants-equal-default (V18/V19), finiteness, rho/pres/dz/dt positivity guards REVERTED (ICON checks none) |
| V24 | host-side GAMMA / LOG_GAMMA | a/a/a | ctypes libm `tgamma` / `lgamma` (bitwise); `math.exp/log` and float `**` already call libm |
| V25 | Phillips tables source | a/a/a | verbatim copy of `phillips_nucleation_2010.incf` into the package (BSD-3 header kept), parsed at import, sha256 pinned to ICON's file (test asserts the pin) |
| V26 | oracle exposure of S2 state | a/a/a | BIND(C) dump routines per group (coefficient vector with a fixed name list in `run_oracle.py`, each table separately), banked as npz, compared array by array |
| V27 | S2 acceptance | a/a/a | every coefficient and table entry bitwise (float64 as uint64, float32 as uint32), plus a 1-ulp mutant lane (F) that must fail |
| V28 | placement of the S2 code | a/a/a | private sibling `microphysics/_icon_2mom_tables.py` (pure NumPy/ctypes, built at import) |
| V29 | graupel/hail shedding coefficients + their 24 gamma tables (`itype_shedding_gh = 0`) | a/a/a | skipped in S2. [Run-start initialization](../rem_b/RULES.md#driver-and-run-start-initialization) now covers setup. |
| V30 | oracle access to the PRIVATE `afrac_*` | a/a/a | read the compiled storage: `nm -S` in the job, address = ctypes address of the exported `.data` symbol `__mo_2mom_mcrph_main_MOD_ice_coeffs` - its nm value + the afrac nm value (size 101*101*4 asserted) |
| V31 | `setup_diag_coeffs` (read only by `mo_opt_nwp_diagnostics`) | a/a/a | skipped, UNCOVERED |
| V32 | REAL `cfg_params` fields the processes read | a/a/a | in the S2 dump and the port dict (14 fields) |
| V33 | particle_coeffs fields a species never sets (`missing`) | a/a/a | dumped and compared too (all 22 REAL fields of all 6 species); INTEGER `cmu5` only for rain |
| V34 | banked npz names | a/a/a | `s2_coefficients`, `s2_ints`, `s2_gamtab`, `s2_estick`, `s2_phillips` |
| V35 | Phillips data file location | a/a/a | `microphysics/data/phillips_nucleation_2010.incf` (precedent `physics/radiation/data/`) |
| V36 | (step 0, ratify S2) oracle sbatch fails unless stage-1 banked fixtures are reproduced byte-identical | a/a/a | keep |
| V37 | (ratify S2) sha256 pin test of the vendored Phillips incf | a/a/a | keep |
| V38 | (ratify S2) S2 mutant lane moves `gsc_delta_q_ab` by 1 ulp | a/a/a | keep (read-path mutants are the per-stage lanes, V50) |
| V39 | (ratify S2) free-text `note` (job ids, partial scope) on tracker rows | a/a/a | keep |
| V40 | (ratify S2) default-REAL literal parser (single rounding to binary32, exact neighbour check) | a/a/a | keep |
| V41 | (ratify S2) real `**` INTEGER variable as libgcc `__powidf2` | a/a/a | keep |
| V42 | graupel wet-growth D_min table: ICON default path (read off the source, not voted): `luse_dmin_wetgrowth_table = .true.` (PARAMETER, util.f90:75) -> `read_dmin_wetgrowth_table('dmin_wetgrowth_lookup')` in the run dir; ICON's run setup `run/add_required_atmo_non-hydrostatic_files:10` copies `data/dmin_wetgrowth_lookup.nc` (-> `dmin_wetgrowth_graupelhail_cosmo5.nc`, a_geo/b_geo/a_vel/b_vel = graupel's) "for inwp_gscp==4"; hail's parameters fail the file check -> on-the-fly table, read only by shedding (`itype_shedding_gh = 0`: never) | - | port reads the graupel file; oracle runs with the same file |
| V43 | where the port reads the D_min file | a/a/a | verbatim copy in `microphysics/data/` + sha256 pin test |
| V44 | D_min reader | a/a/a | `scipy.io.netcdf_file` (classic CDF-1). Superseded: `netCDF4`, because ICON also accepts NetCDF4 files ([run-start initialization](../rem_b/RULES.md#driver-and-run-start-initialization)) |
| V45 | oracle cwd for the D_min file | a/a/a | job-private run dir holding a copy of the release file |
| V46 | hail D_min table (unread with shedding off) | a/a/a | skipped in S4. [Run-start initialization](../rem_b/RULES.md#driver-and-run-start-initialization) now covers setup. |
| V47 | ice-stage fixtures | a/a/a | new synthetic mixed-phase columns (~12, T 230-285 K, seeded species, varied w / ice supersaturation, threshold edges), per process + whole call at dt 30/60 s |
| V48 | ice-stage oracle granularity | a/a/a | per-process BIND(C) wrapper on density-unit arrays of all six species + whole call |
| V49 | mutant control for S3-S5 | a/a/a | one lane per stage, one process PARAMETER read in that stage moved by relative 2^-50, must fail |
| V50 | public kernel | a/a/a | full `icon_2mom` replaces `icon_2mom_warm` at S5 (no alias), tests updated |
| V51 | ice coefficients in the traced kernel | a/a/a | host-side S2 values in the traced constants dict |
| V52 | stage-1 domain guard | a/a/a | kept until the whole call with ice is bitwise (S5), then removed |
| V53 | non-default branches (shedding /= 0, nuc types /= 6, LWF melting gscp=7, ...) | a/a/a | not ported, UNCOVERED |
| V54 | oracle id 12 | a/a/UNAVAILABLE | `cloud_freeze` plus a verbatim copy of the driver's ice-number clamp (main.f90:569-577) |
| V55 | S3 fixtures | a/a/UNAVAILABLE | 12 synthetic mixed-phase columns x 20 levels, dt 30 s, as listed in `run_oracle.ice_fixture_cases` |
| V56 | lane-G mutant | a/a/UNAVAILABLE | `c3ies` moved by relative 2^-50 |
| V57 | S3 compare mode | a/a/UNAVAILABLE | under `jit`, constants and dt traced |
| V58 | shared helpers | a/a/UNAVAILABLE | `_e_ws`, `_e_es`, `_diffusivity`, `_diameter`, `_velocity`; stage-1 `_rain_evaporation` refactored onto them (same operations) |
| V59 | coverage | a/a/UNAVAILABLE | `_branch(name, mask)` no-op hook, recorder swapped in by `compare_port` |
| V60 | REAL(4) arithmetic | a/a/UNAVAILABLE | explicit float32 ops (S17), no global dtype switch |
| V61 | ICON-specific constants | a/a/UNAVAILABLE | module `_ICON_*` constants (ICON granule values, e.g. grav 9.80665), not `legoesm.constants` |
| V62 | process return | a/a/UNAVAILABLE | tuples in Fortran argument order |
| V63 | S4 fixtures | a/a/a | S3's 12 columns unchanged + 4 S4 columns (riming-rich 262-272 K; wet growth; rain freezing; warm-side enhanced melting), S4 files only; S3 files stay byte-identical |
| V64 | riming `dep_rate_ice/snow` inputs | a/a/a | synthetic per-level pattern (0, 1.0, 1e-12, -1e-9) |
| V65 | oracle ids | a/a/a | `oracle_proc3` ids 21-36 in clouds_twomoment order |
| V66 | PRIVATE shedding objects | a/a/a | wrapper-local dummy `coll_coeffs_ir_pm` / gamma tables + real `ltabdminwg*` (production PRESENT path; no CASE for 0) |
| V67 | D_min dump | a/a/a | `np.savez` `s2_dmin.npz`, compared entry by entry |
| V68 | packaging of the vendored .nc | a/a/a | `.gitignore` exception + hatch artifact + `binary` in `.gitattributes` |
| V69 | lane-H mutant | a/a/a | `pi4` moved by relative 2^-50 in the S4 processes |
| V70 | oracle byte-identical gate | a/a/a | cmp loop covers every banked file including `s2_*` |
| V71 | run-time-but-constant expressions | a/a/a | host-side float64, same libm `pow` / division (S22) |
| V72 | D_min table build time | a/a/b | at import (`DMIN_WG_GRAUPEL`); codex preferred lazy build |
| V73 | `ldass_lhn` qrsflux arm | a/a/a | ported behind static kwarg `ldass_lhn=False` (ICON default); optional `qrsflux` input passed through (zeros if absent) |
| V74 | LHN fixtures | a/a/a | dt 30 and 60 (`mcrph_ice_lhn_dt*`, `oracle_set_lhn`) |
| V75 | warm0 control with ice fixtures | a/a/a | `--skip mcrph_ice` in the warm0 compare + must-differ switch_live on mcrph_ice_dt30/60 |
| V76 | ice whole-call columns | a/a/a | the 16 S4 mixed-phase columns, files mcrph_ice_dt30/60 |
| V77 | lane I mutant | a/a/a | snow `coeff_alfa_q` x (1+2^-50) in `_sedi_vel_sphere` |
| V78 | closure with ice | a/a/a | return `{ice,snow,graupel,hail}_flux_now`; closure test on the ice fixtures at 1e-12 W0 |
| V79 | ice keys | a/a/a | every ICON state key required (ValueError lists missing keys) |
| V80 | S6 width placement | a/a/a | `Icon2momConfig` (five fields) + `__param_spec__` excluded entries in `_icon_2mom.py`; `icon_2mom(widths=)` default smooth, `ICON_2MOM_HARD_LIMIT`; S7 decides nesting |
| V81 | S6 width values | a/a/a | graupel defaults unchanged (1e-9, 0.1 K, 0.01 x3) |
| V82 | number thresholds | a/a/a | vs small floors (n < defn_eps, n > 0): presence class; vs caps (ni_hom_max, ni_het_max): comparison |
| V83 | single-term MAX(x,0) / MIN(x,0) | a/a/a | positive part over the absolute presence band (x's units, governed by presence_width); multi-term: positive-part class, scale sum of |terms| |
| V84 | sign / threshold tests | a/a/a | supersaturation: comparison e_d vs e_sat; diameters, rate vs rate: comparison; rate > 0 / rate vs eps: presence (rate's units); w > 0: comparison scale |w| + wcb_min; KHL w > w_pre: comparison |
| V85 | table lookups | a/a/a | C0 kept (FLOOR index, piecewise-linear interpolation, location clamps hard = ICON's constant extrapolation): incomplete gamma (incl. the upper form's MAX(.,0) floor), sticking efficiency, D_min, Segal-Khain, Phillips (INT/AINT, caps) |
| V86 | D_min outer arms | a/a/a | temperature-class blends |
| V87 | entry / exit clips | a/a/a | entry clip of q_r..q_h: presence-band positive part (closure W0 uses the same clip); exit clips and the clouds_twomoment_implicit clips cannot bind at any width: hard |
| V88 | arms already C1 at the switch | a/a/a | rain_evaporation mue6 (both arms 1, slope 0 at D_br): hard |
| V89 | sedimentation | a/a/a | MIN(vsed q, flux_sum) via `min_tie_first`; implicit_time MAX(0, .) via `clip_q`, scale q_impl (|q_sum| + |q|) |
| V90 | gap metric | a/a/a | per column, max over the 21 outputs of max_k |soft - hard| / max |hard|, 4 whole-call fixtures, one field at default + all_default, JSON, rtol 1e-6 / atol 1e-12 + nonzero pattern. Revised 2026-12-22 (Claude a, GLM a): the pattern is compared above the 1e-12 floor of RULE 5. Recorded gaps near 1e-17 are rounding noise and no longer reproduced on main (4 failures in jobs 11910770 and 11910789) |
| V91 | gradient fixtures | a/a/a | 4 mcrph_ice_dt30 columns with that field's largest gap, relative perturbation of the 15 state inputs; FD convergence + check_grads rev order 1 (FD sweep fallback); VJP differs from the field-hard one |
| V92 | closure tolerance at the default | a/a/a | 1e-12 x column water, as the hard limit |
| V93 | closure non-vacuity | a/a/a | dropping the hail F_now term must fail on the ice fixtures |
| V94 | D_min file attribute check: raise ValueError on mismatch rather than regenerating like ICON (retro vote; was UNASKED in S4) | a/a/a | keep the raise (file is sha256-pinned; ICON's fallback generator is off the default path). Votes: codex votes/v94_codex.out, GLM, Claude |
| V95 | tracker rows for the S3 helpers particle_velocity x2, diffusivity, e_es marked ported/oracle_match/tested (retro vote; was UNASKED in S3) | a/a/a | keep them true, with the per-call oracle job note (11797180 / 11797800) |
| V96 | RULE 5 gradient-test scope (whole-call reverse compile 1110 s default, > 2400 s mixed widths; jvp 71-178 s; 1x3 CPU x64, jobs 11806739/11804667) | b/b/b (Claude, GLM, codex votes/sb2m_cxvote-11806816.out) | per-process rev check_grads + FD convergence + differs-from-field-hard per width field (switch asserted active), one whole-call jvp vs FD at the default, whole-call jvp finiteness, forward-mode end-to-end precip-vs-warming |
| V97 | whole-call jvp test inputs: perturb condensate and number only (tk, qv held: the Phillips lookup indexes a float32 temperature, C0 per V85, so FD steps in tk/qv are noisy); temperature covered by the per-process tgt test and the uniform-warming jvp test | a/a/a (Claude, GLM, codex votes/sb2m_cxvote-11870743.out) | accept (codex-authored test choice) |
| V98 | smooth sublimation reservoir cap | a/a/a | apply `sw.max(dq, -q)` at every comparison weight and use the same capped transfer for vapour and condensate |
| V99 | upper bound on relative smoothing widths | a/a/a | `icon_2mom` raises `ValueError` above 1 for limiter, positive-part and comparison relative widths |
| V100 | required process outputs | a/a/a | declare each process's required ICON OUT/INOUT fields from the Fortran routine and wrapper. Missing fixture or port output fails the comparison with a `RESULT` line |
| V101 | D/F mutant gates | a/a/a | require both exit 4 and the targeted autoconversion or S2 coefficient mismatch in the captured log |
| V102 | inactive ice/snow riming conversion | a/a/a | use `sw.safe(denominator, conv)` before smooth-mode division to keep reverse-mode gradients finite when the conversion weight is zero |
| V103 | smooth entry clip budget | a/a/a | document the sink of positive trace condensate and the post-clip closure baseline |
| V104 | S7 selector | a/a/a | `SeifertBehengConfig.variant` = `"gsam_m2005"` (default, today's scheme) or `"icon_2mom"`; unknown raises |
| V105 | S7 CLI | a/a/a | `--seifert-beheng-variant` in run_amip (shared builder, run_coupled), RCEMIP/GATE/LBA plane, BOMEX/DYCOMS/RICO LES, AIMIP wrappers exposing SB |
| V106 | S7 deck | a/a/a | new sibling dir `config/aimip/sweep/stage1/combo_micro_seifert_beheng_icon_2mom/`; existing suite untouched |
| V107 | S7 unit bridge | a/a/a | inside the seifert_beheng ICON branch: per-volume N_c, N_r / rho in, rates * rho out; lanes untouched |
| V108 | S7 shared carry | a/a/a | `option_tracers(cfg)` + `needs_n_inact(cfg)` in core/tracers.py next to the unchanged N_INACT_* names; every lane/restart reads only these (also enables icon_cloudice2mom) |
| V109 | S7 names/slots | a/a/a | q_h kg/kg, N_h 1/kg; packed slots 9..13 = N_s, N_g, q_h, N_h, n_inact |
| V110 | S7 default-unchanged reference | a/a/b | committed golden arrays from a pinned main worktree, compared bitwise (codex: live side-by-side) |
| V111 | S7 option-on closure | a/a/a | fp64, 1e-12 * W per column, W after the entry clip; entry-clip delta ledgered separately |
| V112 | S7 widths | a/a/a | nested `icon_2mom: Icon2momConfig`; gSAM guard accepts the default nested value, rejects modified widths; ICON branch rejects non-default gSAM-only fields |
| V113 | S7 float64 | a/a/a | variant raises when x64 is off; with x64 on the bridge casts to float64 and back to the lane dtype |
| V114 | S7 continuity w on half levels | a/a/a | interior = mean of adjacent full levels; w = 0 at top and surface (KNOWN DIFFERENCE per lane) |
| V115 | S7 half-level heights | a/a/a | surface geopotential / g + cumulative dz from the bottom; raise if no surface geopotential |
| V116 | S7 ICON-NH column | a/a/a | refuse with ValueError: kernel returns only bottom fluxes; per-interface sedimentation fluxes (kernel extension) are the way to wire it |
| V117 | S7 old checkpoint, option on | a/a/a | missing new tracers load as 0.0 |
| V118 | S7 hail transport | a/a/a | q_h, N_h advected, positive-definite, borrow-eligible like N_s/N_g |
| V119 | S7 hail consumers | a/a/a | q_h treated like q_g wherever q_g is consumed |
| V120 | S7 missing inputs on continuity-w lanes | a/a/a | raise ValueError (Thompson precedent) |
| V121 | S7 entry-clip bound test | a/a/a | assert removed <= `4*w/27` (single rounding); measured 1.4814814814814817e-10 at x = w/3, w = 1e-9, equal to the bound |
| V122 | S7 n_inact / new tracers at the ICON branch | a/a/a | `n_inact` keyword-only (as icon_cloudice2mom); N_s, N_g, q_h, N_h optional HydrometeorState fields; raise if any of the five is missing on icon_2mom |
| V123 | S7 reported surface precipitation | a/a/a | time-centred 0.5*(F_now+F_new) so the host ledger closes; ICON's F_new kept as a diagnostic; KNOWN DIFFERENCE |
| V124 | S7 model top layer | a/a/a | pass the whole column; the model's top layer is ICON's ks (clips and number limits only); KNOWN DIFFERENCE |
| V125 | S7 pseudo-incompressible tropics mask | a/a/a | cloudice2mom on that lane requires the caller's latitude; raise if absent |
| V126 | S7 BOMEX hard positivity clip | a/b/a | raise when combined with either tracer option (author/GLM/codex) |
| V127 | S7 LES post-transport fixer | a/a/a | option-only conserving positivity call after transport, before microphysics |
| V128 | S7 FV3-duo interface omga | a/a/a | average adjacent interface values to full levels (missing top interface = 0), shared conversion unchanged, then V114 |
| V129 | S7 lat-lon column view omega/p | a/a/a | multiply by the dycore's full-level pressure to recover Pa/s, then the shared conversion |
| V130 | S7 nonhydrostatic cube RCEMIP runner | a/a/a | retired (entry exits before stepping): reported, not wired |
| V131 | S7 MPI RCEMIP fixer | a/a/a | option-only conservative_positive_clip_global with the allreduce-SUM sum_fn, as on MPAS |
| V132 | S7 checkpoint with option tracers into a config without them | a/a/a | raise ValueError naming the tracers |
| V133 | S7 closed FV3-duo loop | a/b/a | extend via the shared column increment applier for both options, under the loop's microphysics-alone constraint (GLM: refuse) |
| V134 | S7 lat-lon column view, AS83 branch | a/a/a | omega at physics time from AS83's native mass flux and surface-pressure tendency via the existing conversion |
| V135 | S7 column-locked coupled lat-lon | a/a/a | with either option, advect the full registered moisture set through the native C-grid |
| V136 | S7 cube gridpoint pipeline tests | a/a/a | direct-API test plus public dispatch test via FV3-duo |
| V137 | S7 goldens on plane CRM and MPAS-NH (main drops precipitation there) | b/a/a | compare returned tendencies and carried state only (author: also spy precipitation) |
| V138 | S7 LES golden initial state | b/b/b | the runner's perturbation with a fixed seed on both sides |
| V139 | S7 FV3-duo omga (supersedes V128) | a/a/a | the bridge receives post-remap omga on full levels (fv_mapz.F90:504-523 interpolates it to the remapped cell centres); consume it directly with diagnose_grid_w_from_omega, then V114. V128 was cast on the false premise of interface omga and its average shifted w by half a level in 68c7efa95e |
| U1 | S7 hybrid-coordinate lanes (hybrid spectral, FV3-duo, flattened column views) | ASKED (user 2026-12-20) | each dycore's native pressure velocity converted to w; KNOWN DIFFERENCE per lane |
| U2 | S7 n_inact borrowing on MPAS-NH and centred-advection plane CRM | ASKED (user 2026-12-20) | shared carry applies the existing conservative borrowing; existing cloudice2mom results change; test fails on the old behaviour |
| U3 | S7 hybrid MPAS PE w source | ASKED (user 2026-12-20) | icon_2mom shares cloudice2mom's native pressure-velocity source |
| U4 | S7 SCM subsidence of the new tracers | ASKED (user 2026-12-20) | the existing SCM subsidence operator also moves the new tracers incl. n_inact; cloudice2mom SCM results change |
| U5 | S7 lanes without resolved w | ASKED (user 2026-12-20) | continuity w like Thompson, same source, interpolated to interfaces, heights from thickness; KNOWN DIFFERENCE per lane |
| U6 | S7 ICON-NH column | ASKED (coordinator 2026-12-20) | refused with the kernel reason (bottom fluxes only); KNOWN DIFFERENCE |
| U7 | S7 AIMIP spectral training/inference carry (warm tracers only) | ASKED (user 2026-12-20) | icon_2mom and cloudice2mom both raise a clear ValueError there; KNOWN GAP (no cold tracers carried); test fails if either option runs on that carry |
| U8 | S7 hybrid lat-lon and cube gridpoint lanes | ASKED (user 2026-12-20, via coordinator) | U1 covers all hybrid-coordinate grids: icon_2mom and cloudice2mom use the dycore's native pressure velocity converted to w; Thompson unchanged; KNOWN DIFFERENCE + test per lane; a lane with no native pressure velocity is reported, not invented |

## KNOWN DIFFERENCES / notes

- At the default, the smooth presence-band entry clip is a water sink for positive trace
  condensate in `qr`, `qi`, `qs`, `qg` and `qh`. For `0 < x < w`, where `w = presence_width`
  and `t = x / w`, the removed amount `x * (1 - t)^2` peaks at `x = w/3`. The analytic bound
  is `4/27 * presence_width` per species per call in kg/kg. The column closure uses `W` after
  the entry clip (V103).
- S5 default path (lane A, job 11797849): whole call with ice <= 5.9e-13 relative on every
  nonzero output except hail: q_nh / q_h flip between an exact zero and a residue in 2 cells
  (dt 30: port N_h 2.1e-10 /kg where the oracle has 0; dt 60: the reverse, 2.7e-11 /kg; max N_h
  in the fixtures 3.8e3 /kg): libm-ulp differences through the rain_freeze / melting
  cancellations (S4 note below), not a branch flip in lane B (bitwise). Recorded, not a defect.
- S5 lane C (algsimp ON): whole call with ice 33 (dt 30) / 51 (dt 60) cells differ, warm whole
  call bitwise.

- S4 default path (lane A, job 11797840): collection / riming processes <= 9.5e-15 relative;
  wet-growth conversion q_g 4.3e-12 (one cell, also in lane C); rain_freeze differs in cells where
  `fr - fr_g` / `fr_g - fr_i` cancel (q_h 2.9e-2, N_h 8e-2 relative, N_r near-zero residues):
  libm-ulp differences amplified by cancellation, not a branch flip (lane B bitwise, every clip
  arm 0 cells). Recorded, not a defect.
- Lane C (algsimp ON) S4: wet-growth conversion 4 cells, rain_freeze 18 cells differ.

- S3 default path (XLA exp/log/pow, default ISA; lane A job 11797776): max relative difference
  4.9e-14 (cloud_freeze q_nc), 2.5e-14 (vapor_dep_relaxation dep rates), 1.7e-14 (homhet q_i),
  <= 1.8e-15 in the melting and evaporation processes; stage-1 processes and whole call <= 1.4e-14.
  Recorded, not a defect.
- Lane C (algsimp ON, parity only): one homhet cell differs (q_i 1.6e-14 relative); the bitwise
  lane keeps algsimp off (stage 1 was ALL BITWISE in C).
- Default path (no glibc hooks): ≤ 1.4e-14 relative (fixtures).
- Subnormals: XLA CPU FTZ/DAZ (graupel R16); fixtures contain none.
- ICON's `prec_r` is the NEW bottom flux only; the semi-implicit scheme removes
  0.5·(F_now + F_new)·dt from the column. Measured on the fixtures: dW + dt·prec_r leaves
  0.35 % (dt 30 s) / 0.84 % (dt 60 s) of column water; the port returns F_now as
  `rain_flux_now` and `test_column_water_closure` checks the time-centred closure (V9/V10).
  Ported as ICON does (not a port difference).

## UNCOVERED (no fixture reaches it, or not ported)

- S3, not ported (static switches off in the NWP CASE(4) call, nuc_typ 6): `nuc_typ == 0`
  (heterogeneous only, no KHL06), `use_hdcp2_het` (`ice_nucleation_het_hdcp2`), `iphillips /= 2010`
  and nuc_typ 7/8 aerosol sets, `use_prog_in = .TRUE.` (prognostic IN), LWF melting
  (`particle_melting_lwf`, gscp 7), `rain_freeze_gamlook` and the rest of the ice chain (S4).
- S3, dead code (S19): the `T_c > -30` arm nested inside `T_c < -30` in `cloud_freeze`.
- S3 sub-branches reached by no fixture cell (0 cells): Phillips vapour-limited; homhet
  `mi_hom` floor; vapor_dep_relaxation ice/snow/graupel/hail number floor, graupel/hail fall-speed
  floor, snow/graupel/hail limiter; graupel evaporation N cap.
- S2, not ported (votes V29/V31, scope): graupel/hail shedding coefficients
  (`setup_particle_coll_pm_type1_bfull`, gshedc/hshedc/gshedr/hshedr) and their 24 gamma tables
  (`itype_shedding_gh = 0`); `setup_diag_coeffs` (read only by `mo_opt_nwp_diagnostics`);
  `e_stick` options other than 5 and 10; `set_ccn_cloud_type` other than ccn_type 7; cloud
  `mu /= 1` autoconversion arm (port raises); mu_Dm_rain_typ /= 1; the `isprint` diagnostics;
  `in_coeffs` (set only with N_in0 present, gscp=5); `qnc_const` (unused).
- S2, set per call not at init (stage S3): `na_dust = 160.e4`, `na_soot = 30.e6`, `na_orga = 0`
  are assigned inside `ice_nucleation_homhet` for nuc_typ 6 on every call (processes.f90:1436-1440).
- RESOLVED (V42-V46, S4): the graupel wet-growth D_min table is the release
  `dmin_wetgrowth_graupelhail_cosmo5.nc`, vendored verbatim and read by the port; the oracle reads
  the same file in a job-private run dir. The hail table (generated on the fly by ICON, read only
  by shedding) was outside S4 (V46). See [run-start initialization](../rem_b/RULES.md#driver-and-run-start-initialization) for the hail table and fallback paths.
- S4, not ported (static switches in the NWP call): `llim_gr_prod_rain_riming = .TRUE.` (ice /
  snow riming `grconvflag` from collided densities), graupel/hail shedding (`itype_shedding_gh`
  1 and 2, S24), the hail D_min table. (`ice_multiplication`, `enhanced_melting`,
  `luse_dmin_wetgrowth_table` are `.TRUE.` PARAMETERs: no other arm exists in the build.)
- S4, reached by no fixture cell (0 cells): rain_freeze `j_het < 1e-20` (all-zero arm), its five
  small-negative clips (q_r, N_r, q_g/N_g, q_h, N_h); ice_selfcoll q cap; snow_selfcoll N cap;
  ppc hic q cap; wet growth `T < x2(1)` (D_min = 999.99), conv N cap, conv q cap.

- S5, not ported (static switches in the NWP call): `i2mom_solver` 0 (`sedimentation_explicit`)
  and 2; `lprogmelt` (LWF: `sedi_vel_lwf`, `sedi_icon_*_lwf`, `qgl`/`qhl`, port raises);
  `lmicro_impl = .FALSE.` (`sedi_icon_*` box/core explicit sedimentation); `check_clouds`;
  `two_mom_reff_coefficients`; `dtemp`; `n_cn` / `ninpot` prognostic (port raises).
- S5, reached by no fixture cell (job 11797849 lane B whole-call coverage, 0 cells): implicit_time
  negative clip for every species; sedi_vel_sphere `vsedi_min` for ice/snow/graupel/hail and
  `vsedi_max` for ice/graupel/hail (snow vmax 40); set_default_n ice/snow/graupel (hail 2);
  ice clamp max; evaporation graupel/hail N and q caps; rain_freeze clips except q_h (11) and
  q_r (2); `het_below_jmin`; snow_melting N floor; vapor_dep number / fall-speed floors and
  limiters except ice; wet growth `dmin_cold_999` and caps; ice_selfcoll q cap; snow_selfcoll N
  cap; ppc gic/hic q caps; homhet `mi_hom` floor; Phillips vapour-limited.
- Not ported: wiring into `seifert_beheng.py` (needs hail q/N, graupel N, `ninact`, evolved N_c,
  `w`, `hhl` - user question).
- Negative q_c, N_c, N_r on entry: ICON's driver clips only q_r (and ice) at entry
  (`mo_2mom_mcrph_driver.f90:306-310`); the port does the same and passes the rest through, but
  no fixture has them (accepted, not verified).
- Entry clip of q_r vs the later clips: column 12 checks the net result; removing the entry
  clip alone should not change the outputs (later clips zero the same cells; codex r3 reading,
  not measured), so the fixtures
  cannot tell the two apart. The entry clip only shows in the closure baseline (W after clip).
- Non-default static switches, not ported (port has no switch): `i2mom_solver` 0/2,
  `luse_mu_Dm_rain`, `lturb_enhc`, prognostic CCN (`n_cn`), `rain_gfak <= 0`,
  `reduce_evaporation`, TKE present, `l_cv = .FALSE.`, `ithermo_water /= 0`,
  `itype_satpres_coeffs = 2`, other `ccn_type`/`auto_typ`.
- Branch coverage is not gcov-instrumented. Measured on the banked fixtures (job 11793068, 12
  columns; oracle values changed; job 11793915 with column 12: self-collection 150, evaporation
  261, activation 192, sedi_vel 292): autoconversion 481, accretion 257, self-collection 127,
  evaporation 192, activation 186, set_default_n 47, sedi_vel 246 (`compare_port.py` fails on a
  dead process). Sub-branches (cells): autoconversion tau cap 15; breakup on 116 / off 30 /
  factor cap 1.05 46; evaporation mue6 D<=1.1 mm 37 / >1.1 mm 27; activation sub-floor updraft 7,
  updraft above table 8, vapour-limited 7, bottom-level exemption 1, zf>z0 6, N_c clamp in an
  inactive cell 15; ninact relaxation 30; autoconversion tau eps-floor (no rain) 55; evaporation
  no-op arms: rain in supersaturated air 71, rain with qc >= q_crit 11. Comparison is on uint64
  bit patterns (signed zeros included); the bitwise claim is for the hooked lane on the toolchain
  the job prints (`RESULT toolchain`). Every sub-branch not listed here is UNCOVERED.

## Open review nits (non-blocking, codex r9 / GLM r8-r11 on 9a54d8b2; both SHIP)

- The subnormal-ice test also supplies q_s = -0.0, so it does not prove -0.0 alone is accepted.
- set_default_n: the q_r >= qnr_min mask is written twice (outer and inner where); hoist it.
- Closure tolerance 1e-12*W0 has no absolute floor for an all-dry column.
- switch_live passes on any tk/q_v change; no magnitude threshold, out_* dtype/shape not checked.


## Authorship (user 2026-12-17: codex is lead author from here on)
All 55 commits on this branch from 00adb26c3f to 82085243d0 are Claude-authored (Co-Authored-By
trailer). Stage commits: S3 d302fda166 0182f3bec5 b5f10d808e e25cad75c1; S4 77dfe4f41a ced0c2597b
7a8361fad1; S5 7db84f3a0c 8d5cb108b0 3bb9ee5759 ac389cd983; S6 (WIP) 7fab8315c5 82085243d0; votes
9ffcd05bad bd6626c958.  Later code/test changes: codex-authored, reviewed by GLM + Claude.

## Evidence, stage S6 (closed; differentiable True)

Review round 1 (base `b8a4e4acdd`, CPU x64, default XLA): `smooth_gaps.py --write` regenerated
`icon_2mom_smooth_gaps.json` byte for byte. Zero per-width or all-default entries moved across
the four banked fixtures. V98 changes the transfer when a partial sublimation weight dilutes
a binding reservoir cap. The trace-ice regression exposes that case, while the banked
all-default outputs are identical. V102 guards the divisor in the zero-weight riming arm,
where its value has no forward effect. `smooth_ref.py --check` passed against a pre-fix dump,
and the regenerated dump's float64 bit patterns matched for every output. The reference dump
is generated locally by the helper.

Final gate, job 11870749 on 1018b38418: lane B ALL BITWISE (rc 0); D/F/G/H/I rc 4; gaps JSON
regenerated identically; test_icon_2mom.py + test_icon_2mom_smooth.py 55 passed (V96 gradient
scope; closure hard + default).  Graph shrink 085e381d9d (codex): smooth-default forward bitwise
vs 82085243d0 (port/smooth_ref.py); default jvp compile 1250 s -> 71-178 s, grad 1110 s (1x3).
Ratchets: 8 failures, all outside this branch (5 constant/coefficient files; param_collector:
SPEC_MODULES drift from five/frazil/clubb_mf/ifs_vdf, CLUBB mf_alphturb bounds, a default-0
softplus param; _icon_2mom registers zero params).

Pre-shrink measurements (at 82085243d0):
Hard limit unchanged: job 11802104, lane B ALL BITWISE (rc 0); mutant lanes D/F/G/H/I rc 4;
lane C the same 33 cells as before S6.

Smooth-default gaps (port/smooth_gaps.py, job 11802104; max over columns of
max|soft-hard| / fixture max|hard| per output; columns with a gap / all):

| field | mcrph_dt30 | mcrph_dt60 | mcrph_ice_dt30 | mcrph_ice_dt60 |
|---|---|---|---|---|
| presence_width 1e-9 | 0.461 (8/13) | 0.462 (7/13) | 0.423 (13/16) | 0.423 (13/16) |
| temperature_width_K 0.1 | 0 | 0 | 4.81 (6/16) | 0.031 (5/16) |
| limiter_rel_width 0.01 | 5.0e-3 | 5.0e-3 | 2.6e-3 | 2.7e-3 |
| positive_part_rel_width 0.01 | 7.9e-17 | 1.6e-16 | 2.7e-6 | 3.7e-16 |
| comparison_rel_width 0.01 | 0.461 (3/13) | 0.462 (3/13) | 0.146 (5/16) | 0.040 (5/16) |
| all default | 0.461 | 0.462 | 4.81 | 0.423 |

Width -> 0 convergence (job 11804645, each field x1, 1e-2, 1e-4, 1e-6): temperature, limiter and
positive_part converge (limiter linearly in the width).  The two non-converging gaps were
attributed (jobs 11804663, 11804667) and are genuine, not wrong-direction switches:
- comparison, mcrph_dt30/60 column 8: the CCN-activation growth test qc/rho > qc_kp1/rho_kp1
  (_ccn_activation) compares two 1e-15 floor values differing by 1 ULP (x = 1.97e-31, scale
  2e-15): ICON activates 1.7e8 droplets on a rounding coin flip; the smooth test gives weight 3e-16.
  Converges only below width 1e-16.
- presence, mcrph_dt30 column 8: none of the presence gt/le sites alone removes it; the absolute
  1e-9 band of the single-term positive parts (_pos0 / _entry_clip, V83) is wider than the 1e-15
  cloud values there.  At x1e-6 (band 1e-15) the gap is 3.6e-3.
- temperature, mcrph_ice_dt30 column 13 level 18: ice 2.1e-3 kept as ice instead of converted to
  snow (hard qs 2.1e-3, soft qi 2.1e-3); converges: 4.81 (x1), 1.45e-16 (x1e-2, x1e-4, x1e-6;
  job 11804645): a level within 0.1 K of a threshold, not a wrong-direction branch.

Compile cost (JAX 0.9.1 CPU, x64; HLO lines; one column, size-independent: 1x3, 1x10 and 4x20
give the same HLO):

| pass | hard limit | smooth default |
|---|---|---|
| fwd | 6-11 s (11.4k) | 39-55 s (33.5k) |
| jvp | 26-59 s (16.7k) | 1250 s (51.7k); 505 s with JAX_DISABLE_MOST_OPTIMIZATIONS; 476 s at --xla_backend_optimization_level=0 |
| grad | 434 s (32.6k); 256 s with JAX_DISABLE_MOST_OPTIMIZATIONS | > 2400 s with JAX_DISABLE_MOST_OPTIMIZATIONS (timed out) |

The jaxpr scan body grows 9.7k -> 27.5k eqns (fwd) and 15.6k -> 49.0k (jvp) at the default:
selects/compares/nested jit from the smooth ops (exp count unchanged, no transcendental weights);
1028 custom_jvp (stable_div) calls under jvp.  Compile time grows ~20x for ~3x graph.
OPEN (user question): reverse-mode gradients through icon_2mom at the default widths take > 40 min
to compile, forward-mode ~8-20 min; the RULE 5 gradient tests and any gradient use are blocked.

## Review (Claude-authored commits 00adb26c3f..82085243d0, as they survive in b8a4e4acdd)

Reviewers: codex (read-only, `codex exec`, sbatch) + GLM (glm-5.4). Claude orchestrated; the fix is
codex-authored and was reviewed by Claude (diff) and GLM.

| round | reviewer | head | job / output | verdict | findings |
|---|---|---|---|---|---|
| 1 | codex | b8a4e4acdd | 11870800, review_c1.out | FIX | real: partial-weight sublimation overdraw (V98), unguarded inactive conversion quotient -> NaN gradient (V102), relative widths > 2 reverse smooth min (V99), fixture-keyed process outputs (V100), D/F rc-only gates (V101), default-gap test bypassed the kernel default; doc: entry-clip trace-water sink (V103). Rejected: sequential br1/br2 riming blend and doubled conversion weight (in-band, mass conserved), warm arm at T == T_3 (one-sided band convention) |
| 1 | GLM | b8a4e4acdd | (MCP) | FIX | agreed: sublimation overdraw, conv quotient gradient, entry-clip sink undocumented. Rejected after code check: forward NaN leak through if_ (where-masked), smooth max/min undershoot (max_rel >= max, min_rel <= min), closure "vacuous at default" |
| fix | codex | ffb02cf644 | 11870833 (workspace-write) | -- | V98-V103 implemented; non-vacuity: old sublimation form gave qi = -1.15e-9 at sub weight 0.504, old riming grad NaN |
| gate | -- | ffb02cf644 | 11870887 | PASS | lane B ALL BITWISE (rc 0); D/F/G/H/I rc 4 (D: proc_1_autoconversionSB 75 cells differ; F: s2_coefficients 455/456); test_icon_2mom* 60 passed; ratchet failures only in files this branch does not touch |
| 2 | codex | ffb02cf644 | 11871089, review_c2.out | SHIP | non-blocking only (OPEN below); PROC_REQUIRED_OUT confirmed against the wrapper's writable fields |
| 2 | GLM | ffb02cf644 | (MCP) | SHIP | fix-diff item "conv guard insufficient" refuted: cgt is one-sided (weight 0 for d_p <= D_conv = 200 um), bracket roots ~2 um (ice) / ~79 um (snow) |

OPEN (non-blocking, from this review):
- sequential br1/br2 riming blend leaves (1-w)^2 cloud water when both caps bind; conversion weight applied twice (smooth only, mass conserved).
- warm-shedding arm gets weight 0 at T == T_3 under the one-sided temperature band (ICON: >=).
- `icon_2mom_widths` accepts relative widths > 1 that `icon_2mom` then rejects (fails loud).
- S3/S4 process harness echoes all inputs, so a spurious fixture output such as out_tk would pass.
- lane D's grep accepts a dtype/shape/non-finite failure as "cells differ"; F accepts a mismatch in any S2 coefficient.
- omitted-widths parity test covers columns 0-3 only (not column 13, the largest temperature-width gap).
- no direct numeric test of the 4/27 * presence_width entry-clip sink bound (analytic).
- optional init-time assert that the conversion bracket root is below D_conv for the imported constants.

## Evidence, stage S7 (wiring: `seifert_beheng` variant `icon_2mom`; kernel unchanged)
- Selector: `SeifertBehengConfig.variant` default `gsam_m2005` (unchanged), `icon_2mom` opt-in; unknown raises
  (dispatch-hardening baseline), `ExperimentConfig.seifert_beheng_variant` in `validate_strict`; CLI
  `--seifert-beheng-variant` in every affected run script with round-trip tests; deck
  `config/aimip/sweep/stage1/combo_micro_seifert_beheng_icon_2mom/` (no production deck change).
- State: N_s, N_g, q_h, N_h, n_inact only when selected (packed slots from 9, `core.tracers.option_tracers`,
  shared with icon_cloudice2mom's n_inact); old checkpoints load them as 0.0; a checkpoint carrying option
  tracers the run does not configure raises.
- Lanes wired: LES (BOMEX/DYCOMS/RICO), plane CRM (RCEMIP/GATE/LBA), MPI RCEMIP, pseudo-incompressible,
  MPAS-NH, MPAS PE, spectral PE + column view, SCM, FV3-duo closed loop + column view, lat-lon column view,
  hydrostatic cube/lat-lon gridpoint (incl. hybrid), compiled/coupled pipelines, lat-band SPMD, AIMIP
  lat-lon; SegmentCarry / NPZ / per-rank restart.
- Refused (KNOWN DIFFERENCE): ICON-NH column (kernel exports bottom fluxes only; needs kernel extension, U6);
  AIMIP spectral carry (U7); NH cube retired (V130).
- KNOWN DIFFERENCES (w source per lane): resolved w where the dycore has it; continuity w like Thompson on
  sigma hydrostatic/spectral/SCM (U5); native pressure velocity -> w on hybrid-coordinate lanes (U1, U3, U8);
  FV3-duo post-remap omga is full-level (V139, supersedes V128). Each in the lane's docstring.
- Default unchanged: goldens from pinned main 1ec7748740 on 7 lane families (state + tendencies),
  `test_sb2m_default_unchanged.py` 7 passed (job 11890784); rain-tendency sign flip -> 7 failed, reverted.
- Entry-clip water sink measured 1.4814814814814817e-10 = 4/27 * presence_width per species per call
  (job 11888696).
- Option-on short runs per lane finite, water closed, option tracers >= 0 (jobs 11889745, 11890118,
  11890551, 11893040); old-checkpoint state (q_s, q_g, q_h > 0, numbers 0) finite and non-negative
  (job 11894322, 40 passed; NaN injection fails).
- Compare gate on e149382e6c (job 11894151): lane B `RESULT port-vs-oracle (libm=True): ALL BITWISE`;
  A, C, D, F, G, H, I rc 4 (as S5/S6); `77 passed`; guardrails `3 failed, 7957 passed, 2 skipped` - the 3
  `test_param_collector.py` failures reproduce identically on base 2aca6da90b (job 11895080), not S7.
- Reviews: GLM final SHIP (full-S7 summary); Claude adversarial read of the main..HEAD diff: one real
  defect found (V128 half-level omga shift, fixed by V139), no others.
- Authorship: every S7 code/test commit is codex-authored (suffix "(codex-authored)"); vote/RULES commits
  are Claude's.
- Pre-merge (coordinator 2026-12-20): stale closed FV3-duo cloudice2mom test now asserts the wiring and fails
  on pre-S7 2aca6da90b; 2-rank lat-lon MPI restart tests (srun --mpi=pmix -n 2, mpi4jax 0.9.0, not skipped):
  round trip with row-encoded option tracers + saved global field check, and old gsam_m2005 checkpoint ->
  option tracers exactly 0; 2 passed per rank (job 11898295). The non-vacuity run found a real defect: an
  old lat-lon MPI checkpoint raised NameError ('jnp' made function-local by two pre-existing local imports
  in load_checkpoint) instead of zero-filling; fixed 6d2ed46c89; mutants fail (job 11896160). Main
  (1ec7748740) already in the branch: merge is a no-op. Louis FV3-duo test failure and the 3
  test_param_collector failures reproduce on base/main (#3009). GLM SHIP on these commits.
- OPEN: uneven MPI band split (n_lat % ranks != 0) and step-after-reload bitwise vs an uninterrupted run
  not covered for option tracers (gather path pre-existing, shared with standard tracers); #3007 restart
  paths not touched.

## Stream rem-a (2026-12-21)

| id | ICON pattern | guard | port |
|---|---|---|---|
| RA1 | `MAX(0.5_wp*(atmo%tke(i,k)+atmo%tke(i,k+1)),tke_min)` (`mo_2mom_mcrph_processes.f90:518,591,660,729,789`) | explicit half-level TKE and scalar turbulence length | align the adjacent half levels in the existing scan, then apply the limiter-width floor in the process |
| RA2 | mixed-kind `1e-3` in KB conversion, `1.15` in KK accretion and winter `bet_dep=1.6943` (`:849,971,1376`) | gfortran without `-fdefault-real-8` | S1/S12 binary32 rounding, then widen to binary64 |
| RA3 | real(8) `ATAN` in Hande fits (`:1765,4791-4796`) | variable arguments | `jnp.arctan` with a glibc hook in lane B, extending S2 |
| RA4 | KB/KK/AS selectors and common rain self-collection (`mo_2mom_mcrph_main.f90:690-718`) | `auto_typ=0:4`, explicit TKE with `lturb_enhc` | static selection. Modes 1–4 call SB self-collection after each pair. Its turbulent factor uses the Onishi accretion formula (`processes:789-794`). Mode 0 skips all three warm-rain transfers and reaches rain evaporation |
| RA5 | HDCP2 selectors (`main:528-550`, `processes:1419-1431`) | diagnostic CCN and IN | types 1–5 use HDCP2. CCN type 7 selects the banked Segal-Khain parameters. Types 6, 8 and 9 require rem-b's `set_ccn_cloud_type`. Ice type 6 selects Phillips. KHL06 follows either heterogeneous formulation |
| RA6 | `MAX(T_a,237.1501_wp)` / `MAX(T_a,220.001_wp)` (`processes:1748,1757`) | positive offset into each logarithm | absolute Kelvin smoothing via the existing temperature width and positive-part helper. The hard path keeps the original MAX |
| RA7 | masked KK negative power and AS liquid fraction (`processes:930,665`) | smooth KK capped plateau for finite nonnegative droplet numbers and positive timestep, inactive AS cloud cells | use the exact plateau once the raw KK rate exceeds four times cloud mass, past the entire allowed limiter band. Guard the inactive AS denominator and evaluate the equivalent rain-over-total ratio in smooth mode to avoid cancellation near dry rain. All-hard follows the source arithmetic |
| RA8 | Fortran PRIVATE entry points and the local seasonal PARAMETER table | oracle-only scratch compilation at pinned source | export the four Onishi calls and HDCP2 heterogeneous ice in the scratch source and extract the seasonal table verbatim. Bitwise-check the wrapper's default against the existing bank |

**Evidence.** CPU job 11902670 on g205. ICON `7de853356c97db40d9f57105c58e72c3bf822cb0`,
gfortran 8.5.0, glibc 2.28, `-O0 -ffp-contract=off` with default REAL kinds. The build's
`provenance.txt` records the pinned externals and the wrapper, runner, recipe, input and shared
library hashes. The fixture bank contains the original 13 prepared columns and three targeted
profiles per process. The whole-call cases share a 16-column bank.

- `EXPECT_SHA=$(git rev-parse HEAD) bash scripts/cluster/icon_physics/build_run_sb2m_rem_a_oracle.sbatch` produced `RESULT rem-a oracle fixtures: 35 npz` and `RESULT rem-a wrapper default: banked mcrph_dt30 BITWISE`. The runner fails on an inactive alternative. The seasonal heterogeneous cases each hit both immersion and deposition. The bank's SHA-256 list is `../banked/MANIFEST_rem_a.txt`. A repeat build printed `RESULT delivery oracle manifest reproduced byte-for-byte`.
- `EXPECT_SHA=$(git rev-parse HEAD) bash scripts/cluster/icon_physics/compare_sb2m_rem_a_port.sbatch` uses glibc hooks with SSE4_2 and algsimp disabled. The new lane scored `RESULT rem-a lane B: 35/35 fixtures BITWISE`. The legacy lane scored `RESULT port-vs-oracle (libm=True): ALL BITWISE`. The KB accretion coefficient mutant `k_r * (1 + 2^-50)` produced `RESULT proc_accretionKB: 90 cells differ` and exited 4. The comparison counts mismatching array elements.
- `compare_port_rem_a.py FIXTURES --write-gaps JSON` measures the unhooked smooth versus unhooked hard limit per column. The score is the maximum over output fields and levels of `abs(soft-hard)/max(abs(hard field over fixture), 1e-300)`. A per-site record instead changes one smooth switch to hard while retaining all other default widths. The per-column gate uses relative tolerance `1e-6` and absolute tolerance `1e-12`.

- The switch ledger has 37 sites. For 35 live sites the gradient test hardens only that site as a control. The smallest nonzero banked effect, `2.41e-15` at a KB mean-mass lower bound, is below the forward-gap tolerance and is covered by the isolated tangent control.
- The requested constant, inline coefficient, contract, dispatch, private import and parameter-spec pytest ratchets returned `7956 passed, 2 skipped`. The additional `tests/unit/test_param_collector.py` run had three failures. The same three fail on the archived base `f0ed885b7634`: registry scope, a zero transform seed and the CLUBB `mf_alphturb` bound.

- `python -m pytest -q -p no:cacheprovider tests/atmosphere/microphysics/unit/test_icon_2mom.py tests/atmosphere/microphysics/unit/test_icon_2mom_smooth.py` returned `77 passed`. The same invocation with `tests/atmosphere/microphysics/unit/test_icon_2mom_rem_a.py` returned `102 passed`, including per-column process and whole-call water closure. All suites ran with CPU x64 JAX.
- The rem-a non-vacuity run paired the hard-limit oracle test with the KB coefficient mutant. The other tests were run with targeted controls from the job scratch, covering hardening a measured switch, dropping part of a transfer or surface flux, reverting entry validation, and reverting the numerical guards. Pytest returned `101 failed, 1 deselected` as expected. A separate recheck of the 10 KB/KK cases after regenerating their source-site labels returned `10 passed` for the delivery code and `10 failed` with the same controls.

**KNOWN DIFFERENCES.** At the smooth default the peak gap was 0.731031 for HDCP2 CCN
activation, 0.625695 for HDCP2 heterogeneous ice, and 0.0025 for the warm/Onishi processes.
Peak scores are dimensionless under the above normalization. The diagnostic mass transfers
share one source/destination weight. The legacy entry-clip change to the water budget still
applies in the whole call.

**UNCOVERED sub-branches.** Two traced switch sites have a zero measured default gap.
Near AS's `tau=eps` floor the hard binary64 expression's first positive value above
zero is (2^{-53}), above the (10^{-25}) floor and its smoothing band. The stable
smooth expression preserves the equivalent small rain fraction. For HDCP2 ice, the
`T_nuc` upper gate is warmer than both the immersion and deposition cutoffs, which
already return zero nucleation for nonnegative inactive numbers. The fixture bank
records the zero gaps at both sites. Their finite, nonzero sensitivity is unresolved
for the supported states. Prognostic aerosol, liquid-on-ice, GPU preprocessor arms, and new-option combinations with latent-heat nudging are outside the diagnostic CPU fixture scope. The legacy lane still covers latent-heat nudging.

### Stream rem-a votes (Claude / GLM / codex; majority)

| id | decision | votes | outcome |
|---|---|---|---|
| RV1 | autoconversionSB, accretionSB, rain_selfcollectionSB: tracker "partial" (lturb_enhc arm missing) -> ported once the Onishi arm is bitwise. CORRECTION to the fact put to voters: sedi_vel_rain and ccn_activation_sk_4d stay partial (`luse_mu_Dm_rain` arm needs rem-b's `rain_mue_dm_relation`; prognostic `n_cn`) | a/a/a | mark ported only when every non-N/A arm is bitwise |
| RV2 | processes.f90 `D_average_factor`; `ccn_activation_sk` with CONTAINed `lookuptable`, `ip_ndrop_ncn`, `ip_ndrop_wcb` | a/a/a | N/A: never called in ICON 2026.10 (version-scoped) |
| RV3 | NEC `__SX__`/`__NEC_VH__` twins `sedi_icon_core` l.5377, `sedi_icon_box_core` l.5576, `sedi_icon_core_lwf` l.5842, `sedi_icon_box_core_lwf` l.6071 | a/a/a | N/A: NEC-only compile branch, the `#else` twin is ported |
| RV4 | `check` (main), `check_clouds` (driver) | a/a/a | N/A: debug-only messages/finish |
| RV5 | `get_diag_coeffs_2mom` | a/a/a | N/A: consumer `mo_opt_nwp_diagnostics` out of scope (V31) |
| RV6 | `two_moment_mcrph_init`, `init_2mom_scheme`, `init_2mom_types_base`, `init_2mom_scheme_once` | a/a/a | covered by the S2 host-side tables (bitwise `s2_*.npz`) for the gscp=4 arms; non-default init arms as listed in UNCOVERED |
| RV7 | `two_mom_reff_coefficients` | a/a/a | N/A: consumer is radiation (`mo_reff_main`), out of scope |
| RV8 | iwarmrain KB/KK/AS, lturb_enhc, HDCP2 CCN/het, i2mom_solver=0 | a/a/a | port as non-default static options |
| RV9 | lturb_enhc inputs | a/a/a | explicit `tke`/`turb_len`, raise if absent; lane TKE wiring = user question |
| RV10 | placement | a/a/a | new modules `_icon_2mom_warm_alt.py`, `_icon_2mom_nuc_alt.py`, `_icon_2mom_sedi_explicit.py`; new oracle wrapper/runner/sbatch/test files |
| RV11 | option API | a/a/a | ICON-named static kwargs + `icon_2mom_*` config fields, unknown raises |
| RV12 | fixtures | a/a/a | 13 banked columns + targeted columns per branch, branch reach asserted |
| RV13 | tolerance | a/a/a | bitwise uint64, x64 CPU, glibc hooks |
| RV14 | `nuc_c_typ` label of the banked Segal-Khain set | b/b/b | ICON's 7 (default); 6/8/9 raise until rem-b's `set_ccn_cloud_type`; 1-5 HDCP2 (stage-1 label 6 is a defect, fixed in stage 2) |
| RV15 | iwarmrain 0 | a/a/a | port: skip autoconversion, accretion, self-collection; rain evaporation runs |
| RV16 | tke half levels float64, turb_len positive scalar [m], fixture 300 m | a/a/a | accept |
| RV17 | Onishi inside rain_selfcollectionSB for every warm-rain branch (ICON calls it in all four, processes.f90:788) | a/a/b(same + mode 0 skip) | accept |
| RV18 | CCN updraft test `w > 0` vs reference 1 m/s (band ~1 cm/s); HDCP2 T floors via `temperature_width_K` | a/b/a | accept (GLM read the 1 m/s as the band width) |
| RV19 | per-routine oracle on a PUBLIC-only scratch copy of processes.f90 | a/a/a | accept + build-time check that the diff adds only PUBLIC lines |
| RV20 | HDCP2 smooth-default gaps 0.40-0.73 | a/b/a | KNOWN DIFFERENCE; report natural-13-column and targeted-column peaks separately; shared widths kept |
| RV21 | AS tau floor, outer HDCP2 T_nuc gate zero gap | a/b/a | UNCOVERED with codex's unreachability argument |

Ordering with stream rem-b (coordinator 2026-12-21): rem-b's per-cell helpers (`particle_mass`,
`particle_normdiameter`, `particle_lwf_idx`, `rain_mue_dm_relation`, `D_average_factor`, `rat2do3`, ...)
are imported from `_icon_2mom_setup_ext.py` / `_icon_2mom_util_ext.py`, never re-ported. Choice: ORDER
AFTER rem-b merges (no stubs) for the `luse_mu_Dm_rain` arms and the LWF arms.
User decision (ASKED, 2026-12-21, via coordinator): port the LWF routines and add prognostic qgl/qhl as
option-only state (carried only when an LWF sub-option is selected; defaults unchanged), via the S7
option-tracer carry on every wired lane, checkpoint round-trip, old-checkpoint zero-fill, default-unchanged
test; lanes that cannot carry it refuse with a reason (ICON-NH, AIMIP spectral). Owned by rem-a, stage 3.

### Stage 2 explicit sedimentation and option wiring

| id | ICON pattern | guard | port |
|---|---|---|---|
| RA9 | `driver:396–478` completes microphysics and latent heating before `sedimentation_explicit` | `i2mom_solver=0`, constant latent heats as in the NWP oracle | run the existing per-level process chain over every level, including `kts`. Segal–Khain reads the prepared next level. Add the combined latent heat increment in source order before moving hydrometeors |
| RA10 | `processes:5008–5171`, negative sedimentation velocities, and the rain factor `-1.0_wp/3.0_wp` | box tracking, fixed rain shape parameter, dry ice species | reuse the fall-speed formulas with the working-precision third in explicit rain. The older implicit routine uses a default-REAL third. Apply the sphere's number bounds after each step |
| RA11 | non-NEC `sedi_icon_core` (`processes:5484`) reads preceding levels after their flux update | downward velocities and positive cell thickness | bounded donor traversal and top-down update with `lax.scan`. Use the configured positive-part width for residual Courant number and the limiter width for unit-distance and outgoing-flux caps |
| RA12 | non-NEC `sedi_icon_box_core` (`processes:5697`) sums the overlap at each destination face in donor order | downward velocities and positive cell thickness | nested bounded scans preserve the thickness sum and the accumulation order. The configured positive-part width smooths remaining travel distance and the limiter width smooths geometric and available-mass caps. A single outgoing flux supplies both sides of an internal face |
| RA13 | `driver:957,970–981` fixes `lfullyexplicit=.FALSE.`; `processes:5027,5113` fixes box tracking on | pinned whole-call oracle | production uses one step per species. Direct probes call both non-NEC cores and repeat the rain, graupel and hail calls using the source's dormant `CEILING(vsedi_max * (max(1/dz) * dt))` count. Speeds and sphere number bounds are refreshed at every substep |
| RA14 | CPU `ANY(q>0)` guards in `driver:990–1140` | zero mass and number for an empty species | keep the guard's exact signed-zero behavior in the hard limit. Use the zero transport map directly at smooth widths. The maximum diagnosed CFL does not set the production step count |
| RA15 | stock branch preserves initial `qrsflux` when LHN is off, otherwise accumulates rates in species order | same output keys as the semi-implicit driver | explicit surface rates are interval means. Return the same rate in `prec_*` and `*_flux_now` so the existing host water-budget average applies to either integrator |

**DETAIL DECISIONS.** `SeifertBehengConfig` is the public leaf for these
static options, and `icon_2mom` owns their membership guards. The
`ExperimentConfig.validate_strict` surface remains the S7 variant selector.
The length scale is the 300 m caller-supplied turbulence reference
(`mo_2mom_mcrph_config_default.f90:96`), excluded from calibration. The
public tendency entry accepts explicit half-level float64 TKE when requested.
All existing grid lanes omit it and the ICON tendency entry raises. The
five source turbulence arms at `processes:516,590,658,728,788` were already
covered in stage 1 by SB/AS conversion and accretion and the common rain
self-collection fixtures.

**UNCOVERED.** NEC twins remain RV3 N/A. The stock driver cannot reach its
`ntsedi>1` parameter branch or choose the non-box core. The direct fixtures
exercise those operations without modifying the source driver. Rain
`luse_mu_Dm_rain`, liquid-on-ice and prognostic aerosol remain gated on
the rem-b setup and utility ports. TKE sourcing in the grid lanes awaits
a user decision. Three of the 20 sedimentation switch sites have zero
measured gaps. At the rain mass-speed floor and both sphere speed floors,
the smallest velocity permitted by the particle mean-mass bounds is above
the floor by more than the default limiter band. Their zero gaps are
recorded per case. The ledger includes gradient witnesses for the other
17 sites.
The explicit whole-call fixtures pair this solver with the default process
selectors. The alternative process selectors have separate whole-call
coverage in the semi-implicit solver.

**KNOWN DIFFERENCES.** The gap is dimensionless and uses the fixture-wide
hard-limit maximum of each output field as denominator. The oracle comparison
uses all widths at zero. The first 13 columns are the natural banked profiles.
The subsequent columns are the threshold and CFL probes.

| Smooth-default peak | Natural 13 | Targeted |
|---|---:|---:|
| HDCP2 CCN | 0.731031 | 0.140355 |
| HDCP2 heterogeneous ice | 0 | 0.625695 |
| Warm rain and Onishi | 2.16959e-7 | 0.0025 |
| Explicit sedimentation | 0.00540253 | 0.00849336 |

The explicit transport gap comes from the smoothed presence gate, particle
bounds, remaining travel distance, and flux caps. The same flux is used in
both cells at every internal face. Whole-column closure uses the state after
the shared entry clip, whose smooth positive trace sink is at most
`4/27 * presence_width` per precipitating species.

**Evidence.** Inline CPU build on g205 from ICON
`7de853356c97db40d9f57105c58e72c3bf822cb0`, gfortran 8.5.0, with x64
CPU JAX and the stage-1 libm recipe. The build printed
`RESULT processes.f90 scratch check: 2 PUBLIC lines added` and
`RESULT rem-a oracle fixtures: 51 npz`. Changing a body line in a scratch
copy failed the PUBLIC-only check. The four banked warm and mixed-phase
whole calls use the original 30 s and 60 s inputs. The fifth explicit
whole-call fixture enables LHN. Warm mode 0 reached rain evaporation in
91 warm-bank cells. The CFL probes selected 40 rain, 160 graupel and 60 hail
substeps, and the isolated box-core donor crossed two lower faces.

The inline delivery script printed `RESULT rem-a lane B: 51/51 fixtures BITWISE`
and `RESULT port-vs-oracle (libm=True): ALL BITWISE` on the final bank.
The KB coefficient mutant changed 90 elements and the box flux-divergence
mutant changed 804. Both exited 4. The default-golden suite returned
`7 passed`, and the nine requested repository ratchets returned
`8066 passed, 2 skipped`.

The pinned build provenance and manifest are in
`build/oracle-rem-a-stage2-thresholds` under the rem-a build root. A repeat
fixture generation printed `RESULT delivery oracle manifest reproduced byte-for-byte`.

The explicit water checks compare the integrated surface flux with loss
from each column at a relative tolerance of `1e-12`, both at zero widths
and at smooth defaults. The negative controls removed inflow from the
transport update, hardened the individual width sites, or reverted the
option guards. All 48 routine controls, all four whole-call closure
controls and all 15 selector and config controls failed. The corrected
gradient probe selects a resolvable tangent on the scale of the output
field, so a depleted donor's roundoff cannot dominate the witness. All
17 gradient checks passed, and all 17 fail when their measured sites are hardened.

An additional zero-Courant probe preserves the sign of the core's untouched
flux accumulation and the initial positive zero of the maximum CFL
diagnostic. Eight direct Fortran comparisons passed bitwise. Both signed-zero
tests failed with the correction reverted, and the 28 routine fixtures
passed lane B after the correction. The five explicit whole calls passed
the post-correction rerun.

The existing ICON test files returned `82 passed` on CPU x64. The five
whole-column AD and JIT checks also passed in the separate compiler run.
The final bank rerun returned `13 passed` for targeted gap
and routine budget checks, `17 passed` for the sedimentation gradients,
and `2 passed` for the signed-zero checks. The four explicit whole-call
closure cases passed at the smooth defaults and hard limit.

### Stage 3a-mu rain shape from mean diameter

| id | ICON pattern | guard | port |
|---|---|---|---|
| RA16 | `processes:238–250,5053–5062` selects fitted rain shape in clear air and fixed shape at or above the cloud-water threshold. `sedi_vel_rain` also accepts absent `qc`. | `luse_mu_Dm_rain`, rain density above `q_crit` | Reuse `rain_mue_dm_relation(c, D_m, sw)` and S2 `cmu0`–`cmu4`. Apply the shared presence ramp on the clear side of the cloud threshold. Preserve the fixed shape at the hard tie and the unconditionally fitted shape when `qc` is absent. Retain the source's binary32 implicit third and binary64 explicit third. |
| RA17 | `driver:790–800,1003` passes cloud water to the implicit and explicit rain routines. | `i2mom_solver=1` or `0` | Implicit fall speeds read the prepared cloud-water density before the level transport update. Explicit fall speeds read the post-microphysics cloud-water density before box transport. |
| RA18 | `processes:1045–1063,1105–1127` uses fitted shape for rain evaporation in subsaturated clear air. | `luse_mu_Dm_rain`, `mu_Dm_rain_typ=1`, stock `rain_gfak=1` | Reuse the fit and the existing evaporation arithmetic, mass exchange, and latent heating. Keep the separate `mue6` empirical correction intact. |

**DETAIL DECISIONS.** The lower-side cloud ramp is
`Switches.pres(qc < q_crit, q_crit, qc)`. The default band spans zero through
`q_crit = 1e-9 kg/m^3`. Blend the two shape parameters before evaluating fall
speeds so mass and number use one distribution. The rem-b diameter split is
already C1 by BS3. The kernel accepts `luse_mu_Dm_rain` as a static boolean
and uses the existing S2 constants pack. `qc`, `qr`, `qv` enter and leave in
kg/kg and `qnr` in 1/kg. They use the existing `rho` (kg/m³) conversion to
working densities. `prec_r` and `rain_flux_now` leave in kg/m²/s. The option
adds no state keys.

**Oracle evidence.** CPU x64 on g020, ICON `7de853356c97db40d9f57105c58e72c3bf822cb0`,
gfortran 8.5.0, `-O0 -ffp-contract=off`. The build emitted
`RESULT processes.f90 scratch check: 2 PUBLIC lines added` and verified
the wrapper's disabled-option result against banked `mcrph_dt30` bitwise.
The new accesses use existing PUBLIC routines. The compile and fixture
provenance is in `build/oracle-mu-dm/provenance.txt` under the rem-a build
root. All 51 previous fixture hashes reproduced, and a repeat run matched
the full 57-file manifest. The targeted `sedi_vel_rain` cells hit both fit arms with `qc`
present (90 left, 30 right) and omitted (150 left, 30 right). They also hit
30 cells each at and above the cloud threshold, and 30 at the rain gate tie
per presence case. Evaporation hits 120 left and 30 right. Explicit rain
transport hits three left and one right targeted columns, plus one each at
and above the cloud threshold. Switching mu–Dm on changes rain surface
flux in five targeted columns for each solver, and changes vapor in 180
cells for solver 0 and 174 for solver 1. Clearing all targeted rain caused the
runner to reject the bank at `proc_sedi_vel_rain_mu_cloud/left`.

**Lane B evidence.** `RESULT rem-a lane B: 57/57 fixtures BITWISE`, including
`sedi_vel_rain` with each optional-argument case, `rain_evaporation`,
`sedi_icon_rain`, and `two_moment_mcrph` with each solver. The
`cmu0 * (1 + 2^-50)` mutant changed 336 velocity elements and exited 4.
The previous KB and box-core mutants also exited 4, changing 90 and 804
elements respectively. The post-merge default lane printed
`RESULT port-vs-oracle (libm=True): ALL BITWISE`. A full gap regeneration
reproduced all 7,517 stored values across 32 fixtures exactly.

**Rule 5 controls.** Hardening only the cloud gate failed both its stored-gap
checks and both tangent checks. Hardening the inherited widths failed the
stored-gap checks for evaporation and velocity without a cloud argument.
Both hard and smooth process budgets failed when evaporation omitted the
vapor increment or explicit rain transport dropped inflow. Halving the
reported rain flux failed the four whole-call budget checks. Removing the
new gate from the ledger and coercing the selector to a boolean each failed
their checks. The eight unmodified budget probes passed per column at
relative tolerance `1e-12` for explicit transport and whole calls and
64 binary64 epsilons for evaporation.

The rem-a suite passed all 179 tests, the rem-b suite passed all 76 tests,
and the default-golden suite passed all seven lanes. The 45 core ICON tests
and 37 legacy smooth tests passed across the combined run and the separate
five-case AD/JIT run. The requested repository ratchets returned
`15305 passed, 4 skipped`, including the saturation reimplementation check.
Independent kernel and oracle harness reviews found no blocking issue.

**KNOWN DIFFERENCES.** The per-column gap uses the fixture-wide hard
maximum magnitude for each output field, as in stages 1 and 2. The isolated
gate column compares all default widths with only the new gate hardened.
The existing rain-presence ramp dominates the combined velocity and explicit
transport gaps. The cloud gate changes the speeds in the same conservative
transport update. Whole-column water accounting starts after the shared entry
clip, which can remove up to `4/27 * presence_width` of positive trace mass
fraction per precipitating species.

| Probe | All defaults, natural 13 | All defaults, targeted | Isolated gate, natural 13 | Isolated gate, targeted |
|---|---:|---:|---:|---:|
| `sedi_vel_rain`, cloud argument present | 0.0608818 | 0.155186 | 8.62205e-10 | 0.00596895 |
| `sedi_vel_rain`, cloud argument omitted | 0.0569514 | 0.155186 | — | — |
| `rain_evaporation` | 0.000342320 | 0.0759094 | — | — |
| `sedi_icon_rain` | 0.0576287 | 0.0402335 | 8.62205e-10 | 0.00174633 |

**UNCOVERED.** The other `mu_Dm_rain_typ` initialization regimes and
dry-run diagnostics are outside this kernel option. The stock driver uses
one explicit box step. The mu-enabled bank covers that path, with the
existing disabled-option probes covering the dormant substep and non-box
arms. Mu with latent-heat nudging or with alternative process selectors
has no dedicated whole-call fixture. The inherited mean-mass caps and the
two fall-speed floors have zero isolated gaps in the new mu-enabled
sedimentation fixtures. At the end of this stage, `lprogmelt=True` still raised pending
the decisions on shedding water creation, the `qg` convention and `vl`.

### LWF (lprogmelt) decision record

| id | item | outcome |
|---|---|---|
| RL1 | Claim review before code (GLM, 2026-12-21, source lines pasted) | CONFIRMED all three: (A) `particle_melting_lwf` (processes.f90:3395-3416) adds (qconv+qshed)*dt to rain, debits the particle only qconv*dt: +qshed*dt created per cell when the floors are inactive; (B) melting treats `q` as total particle mass (`qice = q - l`) while sedimentation reports `q_flux + ql_flux` (processes.f90 ~6052/~6315, driver.f90:914-918): liquid counted twice; (C) `sedi_vel_lwf` (l.335-356) leaves `vl` unset for q <= q_crit and the driver passes it to `implicit_core`. GLM extra: independent advection of q and ql can break ql <= q. Claude re-read every cited line: agrees. |
| RL2 | LWF behaviour (USER, ASKED 2026-12-21 via coordinator) | conserves water by default: qg/qh = TOTAL particle mass (qgl/qhl a subset), shedding debited from the particle liquid, precipitation = q flux only; ICON raw behaviour reachable through a hard static switch tested bitwise against the oracle; raw-ICON closure residual recorded as KNOWN DIFFERENCE; lanes count qgl/qhl inside qg/qh, not as extra water |
| RL3 | unset `vl` (RULE 6 trap "uninitialised memory") | pin to 0 in both oracle and port, both arms |

### Stage 3a-lwf prognostic particle liquid water

| id | ICON pattern | guard | port |
|---|---|---|---|
| RA19 | `main:665–675,816–821` selects LWF melting and Vivek particles at gscp=7. `prepare:76–78,133–136,249–252,291–294` binds liquid tracers and converts their units | `lprogmelt=True` | Require `qgl` and `qhl` in kg/kg. Compute in kg/m³ and return kg/kg. Apply the Vivek hail mass ceiling, diameter coefficient, and dependent collection and ventilation coefficients throughout. The Vivek graupel's wet-growth lookup parameters match the existing cosmo5 table. |
| RA20 | `processes:303–357,5181–5285` uses fitted fall speeds for number, total mass and liquid mass. The sphere bounds liquid fraction. The implicit speed fit uses the direct quotient. | CPU, valid graupel or hail particle, strict `q > q_crit` | Reuse the rem-b diameter normalization, liquid fraction, and rational polynomial. Preserve the two fraction expressions. Pin all three sub-threshold speeds to zero. The direct Fortran wrapper initializes `vl` before each call. The scratch driver adds exactly the two initializations before the two velocity calls at `driver:804–805`. ICON logic and the checked-out source are untouched. |
| RA21 | `processes:3425–3495` makes the environmental melt factor. `processes:3356–3416` limits melt, then converts and sheds water. | Positive ice and positive melt factor. Full melt precedes partial melt, conversion, and shedding. | Keep ICON's arithmetic in hard raw mode. Corrected mode debits the actual liquid loss and uses exactly the same credit to rain. The existing smoothing fields control environmental gates, conversion, shedding, and reservoir caps. |
| RA22 | `processes:5971–6063,6209–6327` transports number, total and liquid moments. `driver:803–824,894–918` advances all three through the implicit solver. | Non-NEC CPU arms. Stock explicit driver uses box tracking and one substep. | Share the explicit core traversals with the dry scheme. Raw mode reports q plus ql flux wherever ICON does. Corrected mode reports q flux only. Evaluate the same finite-volume update as the outgoing flux minus its limiter floor so a depleted cell reaches exact zero in float64. |
| RA23 | `driver:416–418,454–456,836–841,869–873` includes liquid fractions in temperature updates. `driver:899–905,936–943` overwrites the implicit bottom LHN diagnostic with q flux only. | LWF selected, and LHN selected for the flux diagnostic | Include qgl and qhl in the phase-change heat calculation. Match the raw implicit interior and bottom LHN rules bitwise. Report interval-mean total-water flux at every face in the corrected case. |

**DETAIL DECISIONS (stage 3a-lwf).**

| id | detail | choice under the lead-author mandate |
|---|---|---|
| RL4 | Hard raw selector | `lwf_raw_icon=True` requires `lprogmelt=True` and zero widths. Omitting widths in this arm selects zero. `lprogmelt=True, widths=ICON_2MOM_HARD_LIMIT` selects the corrected hard kernel. |
| RL5 | Competing conversion and shedding | Melt fills the particle liquid reservoir. Rain conversion draws first, and shedding is capped by the remaining liquid. The capped amount supplies both the rain mass and shed-drop number increments. This matters at the high-LWF conversion cutoff, where ICON can request more liquid than remains after conversion. |
| RL6 | Independent total and liquid advection | Retain ICON's separate moment speeds and advection. Project the liquid component into [0, q] in corrected mode after transport, before melting, and after the source chain. Explicit sphere substeps apply the projection between calls. The projection changes the partition within q and has no mass debit or credit to any species. Temperature uses the existing phase snapshots. The transport projection introduces no heat source. |
| RL7 | Surface rate convention | The corrected explicit solver returns the total-water rate. The corrected implicit solver reports `0.5 * (F_now + F_new)` for each species, with the same mean in both returned flux slots. This is the rate that closes a budget using `prec * dt` under `driver:1241–1252,1273–1277`. Raw mode keeps the endpoint outputs. LHN uses the matching corrected face mean. |
| RL8 | Trace total water at entry | Store positive total condensate attenuated by the inherited entry ramp and restore it to its original species after the corrected option's transport. The retained amount bypasses the process chain. The negative-input cleanup still follows ICON for out-of-domain inputs. |
| RL9 | LWF coefficient provenance | The rational fits are default-REAL `DATA` constants from `grplcoeffs.incf` and `hailcoeffs.incf`, widened after binary32 rounding. Prepare melting uses ICON's `R_d => rv` alias. ICON calculates and discards `D_star`, so the port omits that fit. The oracle comparison adds a glibc `log10` hook to the imported normalization helper. |

**KNOWN DIFFERENCES.** Raw shedding at `processes:3395–3416` adds water to rain
without the corresponding removal from total particle water. Raw sedimentation
at `processes:6052,6059,6315,6322` and `driver:915–921` counts liquid twice in
the surface rate. The raw semi-implicit residual under the requested
`prec * dt` convention also contains the endpoint versus interval-mean
difference. For comparison with raw ICON, a positive residual is a source
in `W_after - W_before + prec * dt`. `W` includes liquid only within qg and qh.
The raw residual of `prepare_melting_lwf` and `sedi_vel_lwf` is zero because
these routines only return diagnostics.

**Lane wiring.** The option needs specific float64 `qgl` and `qhl`, same shape
as `qg`, top-first. Their values are the liquid subset of `qg` and `qh`.
Initialize missing tracers to zero where the next job wires old checkpoints.
The column budget counts `qv + qc + qr + qi + qs + qg + qh`. Corrected surface
rates and the enabled LHN face diagnostic are in kg/m²/s. The raw selector
is reserved for oracle controls.

**UNCOVERED.** RV3 marks the NEC variants N/A. ICON rejects LWF with OpenACC.
`lmicro_impl=.TRUE.` and `lfullyexplicit=.FALSE.` are compile-time parameters in
the pinned driver. The dormant split-microphysics driver and substep selector
have no whole-call oracle. Direct LWF probes call the non-box core and repeat
the sphere step. This port keeps the existing diagnostic aerosol, constant
latent heat, and no wet-growth shedding regime outside the LWF melting process.

| Fixture operation | Maximum absolute raw water residual (kg/m²) | Raw cells with ql > q |
|---|---:|---:|
| `prepare_melting_lwf`, `sedi_vel_lwf` | 0 | diagnostics only |
| `particle_melting_lwf`, graupel / hail | 0.0675837 / 0.0689109 | 0 / 0 |
| `sedi_icon_core_lwf` / `sedi_icon_box_core_lwf` | 0.0299700 / 0.0299700 | 14 / 21 |
| `sedi_icon_sphere_lwf`, graupel / hail | 0.102751 / 0.102727 | 12 / 10 |
| Four sphere substeps, graupel / hail | 0.218521 / 0.218504 | 10 / 10 |
| Explicit whole call, either LHN setting | 0.742829 | 25 graupel + 20 hail |
| Implicit whole call, either LHN setting | 1.040715 | 11 graupel + 8 hail |

The corrected default and corrected hard forms close at most `3.553e-15` and
`2.00e-15 kg/m²`, respectively, and have zero final subset violations. The raw implicit
residual spans `-0.00117807` to `+1.040715 kg/m²`. The two diagnostics-only
calls have no water update. The other raw fixtures fail the corrected
closure assertion. The 24 whole-call columns contain 16 banked profiles and
eight targeted profiles. The per-column [LWF evidence and gaps](../../../../tests/atmosphere/microphysics/unit/icon_2mom_lwf_evidence.json)
store all three comparisons, residuals, subset counts and isolated switch
gaps. Gaps use the maximum over fields and levels of the absolute difference
divided by the maximum absolute magnitude of each reference field over
the fixture. Whole-call maximum default versus corrected-hard gaps are
0.360662 for explicit and 4.81144 for implicit.

**Oracle evidence.** CPU x64 on g020 with ICON `7de853356c97db40d9f57105c58e72c3bf822cb0`,
gfortran 8.5.0, glibc 2.28, `-O0 -ffp-contract=off`, the pinned dependencies and
the rem-a libm/XLA recipe. The build at `build/oracle-lwf-banked` under the build
root records source provenance and both bank manifests. The 57 older rem-a
fixture hashes reproduced. All 16 LWF fixtures passed raw lane B in the combined
run and the final targeted rechecks. The original default lane returned
`RESULT port-vs-oracle (libm=True): ALL BITWISE`. Increasing the first graupel
melt-fit numerator coefficient by 1% changed 68 scalar elements and exited 4.
The KB, box-flux and rain mu–Dm controls also exited 4.

The targeted probes reached full and partial melt, shedding and no shedding,
partial melt with liquid fraction above 0.85, warmth and vapor-driven
environment gates, the fall-speed cutoff and exact tie, nonzero LHN for both
solvers, repeated sphere substeps and multi-face explicit transport. The
velocity control plants admissible test-only particle bounds inside the fit
range to activate the speed floor and ceiling. It reaches both bounds and
recovers their hard values from the same compiled routine. The stock
particles' limits are farther from the fitted speeds.

**Smoothing and closure controls.** All 25 instrumented LWF sites have a
measured default-versus-single-hard-site gap in at least one column. The
suite checks both AD modes against finite differences and requires the
tangent to change when its own site is hardened. Whole-call JVPs match
finite differences for both solvers. Independent hard references recover
the melting debit from the compiled raw residual and reconstruct the
total face fluxes from column continuity. Both width settings pass the
LWF water tests. Raw ICON fails the same assertion on every water-changing
fixture. The explicit corrected transport also passes the strict subset
check with native CPU fused arithmetic.

**Regression runs.** The LWF tests covered 16 stored-evidence cases, 16
independent hard references, 25 width-site gradients, both whole-call JVPs
and three option or ledger controls. All passed across CPU batches. The
180 rem-a tests, 76 rem-b tests, 45 existing ICON kernel tests, 37 existing
smooth tests and seven default goldens passed. The default goldens and
legacy smooth tests used the native CPU compiler settings. Lane B used
the pinned SSE4.2/libm recipe. Larger pytest batches were split after
compiler faults. The final ICON-focused ratchet rerun passed all 51
checks after moving the LWF literals to source-labelled parameter
tables. The three previously documented ParamCollector failures
reproduced in the full ratchet run.

### Stage 3b option wiring

| Vote | Decision | Claude / GLM / codex | Outcome |
|---|---|---|---|
| RV31 | LWF surface precipitation phase | a / a / c | Rain is the liquid contribution. Report all five q fluxes in total precipitation and the full ice, snow, graupel, and hail q fluxes in frozen precipitation. |
| RV32 | qgl/qhl bound smooth form | b / b / b | Identity inside [0, q]; out-of-range C1 map into [-w q/2, q + w q/2]. In-range states untouched (idempotent); bound broken by at most w/2 of parent, recorded as a known difference. Rejected: band inside [0, q], which drains liquid fractions below ~w every call. |
| RV33 | bound width scale | a / a / a | Relative to parent, w * max(q, 0); q <= 0 gives 0 as the hard clip; guarded denominators. |
| RV34 | bound width location | a / a / a | SeifertBehengConfig.icon_2mom_lwf_bound_width_rel = 0.01, threaded to every call site; 0 = hard clip. |
| RV35 | advection violation measurement | a / a / a | Committed probe, pre-bound statistics on each wired lane's existing LWF fixture; no new production runs. |
| RV36 | bound per-case gap fixtures | a / a / a | Banked LWF fixture columns plus the measured pre-bound lane states. |
| RV37 | CCN types 6/8/9 | a / a / a | Coefficient sets only; port through set_ccn_cloud_type and the type-7 path, bitwise per type. The prognostic n_cn branch stays N/A because it needs prognostic aerosol number. |

The public Seifert–Beheng bridge forwards `icon_2mom_lprogmelt` and
`icon_2mom_luse_mu_Dm_rain`. Both default to false. The tracer registry
carries per-mass `qgl` and `qhl` only under the ICON variant with prognostic
melting selected. `lwf_raw_icon` stays a kernel-only control.

| Lane or checkpoint | LWF path |
|---|---|
| BOMEX, DYCOMS and RICO LES | S7 packed tracer slots, conservative transport positivity, and LES adapter |
| RCEMIP, GATE and LBA plane CRM | S7 packed slots, slow physics tendencies and borrow |
| MPI RCEMIP | Same packed slots, rank-global borrow, and single-factor rescaling for the water parents and their subsets |
| Pseudo-incompressible | Shared packed layout and end-of-step borrow |
| MPAS-NH, MPAS PE | Packed NH or named PE layout, including the PE global borrow |
| SCM | Named state and U4 subsidence. The option borrow includes graupel when it carries particle liquid. |
| Spectral PE and column view | Named tracers in the transport, column physics and spectral NPZ |
| FV3-duo closed loop and column view | Shared named-to-slot mapping, post-remap full-level omega, and column increment applier |
| Lat-lon column view, hydrostatic cube and lat-lon gridpoint | Shared option registry and column paths. U8 native omega applies on hybrid grids. |
| Compiled and coupled pipelines, lat-band SPMD | Named dictionary in SegmentCarry and named tendency write-back |
| AIMIP lat-lon | ERA5-to-SegmentCarry zeros the two fields. The training segment transports and updates them. |
| SegmentCarry, NPZ and per-rank restart | V132 inventory checks. Missing selected fields zero-fill. A checkpoint carrying liquid fields into LWF-off configuration raises. |
| ICON-NH column | Refused. The kernel supplies bottom fluxes and the host needs per-interface sedimentation fluxes. |
| AIMIP spectral | Refused. The training and inference carry holds warm tracers only. |
| RCEMIP nonhydrostatic cube | Retired adapter (V130). |

**DETAIL DECISIONS.** Append the liquid fields to the public tuples and to
packed slots 14 and 15. Existing slot numbers and older positional tuple
constructors keep their meaning. The bridge uses the S7 per-mass float64
kernel conversion and returns caller-dtype tendencies. Validate the new
static booleans at the experiment and leaf entry points. The public AMIP
and applicable run scripts expose both switches, and
`config/amip/amip_icon_2mom_lwf.yaml` selects both in an analytical opt-in
run. Restart tests use a pre-LWF ICON checkpoint to check zero-fill while
retaining the S7 tracer fields.

**KNOWN DIFFERENCES.** RV31 uses the whole graupel and hail flux for the
frozen diagnostic, including any meltwater carried within those particles.
The host water ledger books these particles through total graupel and hail
mass. RL8 restores
positive trace condensate and retains the existing cleanup of negative
precipitating-species inputs. The LWF column audit books that cleanup
before testing closure. Non-LWF tests retain the S7 entry-clip ledger.
The existing S7 vertical-velocity approximations still apply.

Independent positivity borrows, the SCM option borrow, the LES positivity
stage, and the compiled/per-step moist floor can create a component larger
than its parent. The host bounds the partition to [0, parent] after these
operations, at fixed total water. The FV3-duo wrapper applies the subset
bound after its negative-only write-back guard. That guard would discard
the correction for an oversized nonnegative component. The plane/MPI
global and named total-water rescalers apply the parent's factor to its
liquid component, excluding that component from the scaling integral.
The partition projection carries the RL6 convention of no heat source.

**Evidence.** CPU JAX in fp64. Worktree base `aa19c9bea6` plus the local
Task 3b changes. Logs and test scratch are under
`/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build/task-3b`.

- RV31 bridge tests for solvers 0 and 1, dispatch validation, and the
  unit bridge returned `10 passed, 39 deselected` in `phase.log`.
- Plane CRM carry control, `mutation.log`. Replacing the packed
  `qgl` tendency by zero in this process caused
  `assert np.any(dtr[..., liquid_slot] != 0.0)` to fail. The control
  touched the packed host write-back and the unmutated column probe passed.
- The requested ratchets and the AMIP/coupled/runner CLI sweep
  returned `8607 passed, 4 skipped` in `ratchets-cli.log`. The later
  focused controls returned `27 passed` in `controls.log`, including
  both options' CLI dispatch, required inputs and per-rank carry restore.
- The additional Boolean reachability probes passed. The omnibus
  `test_every_resolver_read_reaches_the_leaf` failed at the pre-existing
  prognostic CLUBB default-dycore host before reaching microphysics.
  `base-clubb-validation.log` reproduces that rejection using
  `git show HEAD:packages/coupler/legoesm/driver/config.py`. The dedicated
  LWF and rain-shape probes use a legal ICON 2-moment host.
- The SCM subsidence check, both new reachability probes and the
  two-step AIMIP lat-lon column-water audit returned `4 passed` in
  `confirm.log`. The plane single-rank rescale probe and its companion
  serial/MPI fixer tests returned `25 passed` in `fixers.log`.
- The plane, MPI RCEMIP single-rank and MPAS-NH column audits, pseudo-
  incompressible transport, LES runs and refusals passed in `lanes.log`.
  The plane restart test's initial invocation omitted the required
  `has_snow_number` keyword. After supplying it, checkpoint round-trip,
  pre-LWF zero-fill and LWF-off refusal passed in `final-lanes.log`, as
  did the three plane runners, MPI RCEMIP and MPAS-NH short transport
  cases and the nonnegative FV3 subset control.
- `goldens.log` returned `7 passed` using the S7 bitwise default goldens.
  The final CLI sweep returned `552 passed, 2 skipped` in `cli-done.log`.
- `kernels-goldens.log` returned `411 passed` for the ICON 2-moment
  unit-test family and the default goldens.
- The SB81 column probe in `rl8-audit.log` measured a peak raw column
  residual of `2.78930804e-06 kg/m2`. The separately computed negative
  entry cleanup was `2.78930804e-06 kg/m2`, leaving
  `7.15132810e-15 kg/m2`. The first audit omitted this known cleanup.
- `fv3-certified.log` returned `2 passed` for the closed loop and
  column view, including NPZ round-trip, pre-LWF zero-fill and refusal.
  The initial forced-two-device CPU probe reached an XLA all-gather
  rendezvous timeout during the audit. The replay used one CPU device
  for FV3-duo and shard-local audit callbacks. `hydro-spmd.log`
  returned `2 passed` on two CPU devices for the lat-band step and
  scan paths.
- `latlon-certified.log` returned `6 passed` across SB81 and AS83
  columns and the per-step and compiled sigma/hybrid lanes.
- `hydro-first.log` returned `9 passed` across MPAS PE, SCM, grid-view
  spectral PE, cube/lat-lon gridpoint and per-rank restart. The two spectral
  column cases initially issued a generic tracer mismatch on LWF-off
  restart. Both passed after applying the shared V132 check
  (`spectral-column-final.log`). The hybrid native-omega water audit passed in
  `spectral-column-water.log`.
- `mpi-collect.log` collected the two LWF checkpoint cases. Two-rank
  execution requires a Slurm allocation that permits step launch.

CPU replay from the worktree root:

```bash
out=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build/task-3b
py=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
mkdir -p "$out/tmp"
export TMPDIR="$out/tmp" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$(printf '%s:' "$PWD"/packages/*/)$PWD"
set -o pipefail
run() {
    local log="$1"
    shift
    "$py" -m pytest -q -p no:cacheprovider --basetemp="$out/pytest-$log" "$@" \
        2>&1 | tee "$out/$log.log"
}
micro=tests/atmosphere/microphysics/unit
run kernels-goldens "$micro"/test_icon_2mom*.py "$micro/test_sb2m_default_unchanged.py"
run ratchets-cli tests/test_dispatch_hardening.py tests/test_validate_strict_coverage.py \
    tests/test_no_private_cross_imports.py tests/unit/test_params_reachability_audit.py \
    tests/unit/test_param_bounds_agree.py tests/test_param_specs.py tests/test_physics_contracts.py \
    tests/test_no_hardcoded_constants.py tests/test_no_inline_physics_coeffs.py \
    tests/unit/test_run_amip_cli.py tests/unit/test_run_seifert_beheng_variant_cli.py
run cli-done tests/unit/test_run_amip_cli.py tests/unit/test_run_seifert_beheng_variant_cli.py \
    tests/unit/test_run_rcemip_plane_hard_sat_cli.py
run lanes tests/unit/test_plane_radiation_microphysics.py tests/unit/test_mpas_nh_radiation_microphysics.py \
    tests/unit/test_pseudo_incompressible_moist.py tests/unit/test_spectral_les_moist.py \
    tests/unit/test_stratocumulus_les_case_selector.py tests/unit/test_era5_latlon_carry.py \
    tests/unit/test_rce_checkpoint.py tests/unit/test_aimip_classical_inert_knobs.py \
    tests/atmosphere/nonhydrostatic/unit/test_icon_nh_driver_lane.py \
    -k '(True and (option_microphysics_column_water or option_microphysics_closes_les or les_option_dispatch or option_tracers_transport or aimip_latlon_option or option_checkpoint_roundtrip)) or aimip_spectral_rejects_option_tracers or refuses_bottom_only_sedimentation'
hydro=tests/unit/test_icon_cloudice2mom_tracer.py
run hydro-first "$hydro" -k 'True and (mpas_pe_seifert or scm_option or spectral_pe_option or gridpoint_option or per_rank_option)'
run spectral-column-water "$hydro" -k 'True and spectral_hybrid_adapter'
run spectral-column-final "$hydro" -k 'True and spectral_pe_option and columns'
run fv3-certified "$hydro" -k 'True and test_remaining_option_lanes and (fv3-closed or fv3-column)'
run latlon-certified "$hydro" -k 'True and test_remaining_option_lanes and (sb81-column or as83-column or per-step or compiled) and not spmd'
XLA_FLAGS=--xla_force_host_platform_device_count=2 run hydro-spmd "$hydro" \
    -k 'True and test_remaining_option_lanes and spmd'
PYTHONPATH="$out:$PYTHONPATH" run mutation -p drop_lwf_carry \
    'tests/unit/test_plane_radiation_microphysics.py::test_plane_option_microphysics_column_water[seifert_beheng-icon_2mom-True-False]'
```

The following two-rank command uses the same CPU environment and shared
`TMPDIR`. Run inside an allocation with working Slurm step launch:

```bash
srun --mpi=pmix -n 2 -c 2 "$py" -m pytest -q -p no:cacheprovider \
    tests/distributed/test_latlon_mpi_icon_2mom_checkpoint.py -k lwf
```

### Stream rem-a votes, stages 2-3a detail decisions (Claude / GLM / codex; votes job 11903545, GLM mcp)

| id | decision | votes | outcome |
|---|---|---|---|
| RV22 | explicit-solver surface rate (interval mean) in both prec and flux_now slots | a/a/a | accept |
| RV23 | selectors in nested SeifertBehengConfig, fn-entry raise; ExperimentConfig keeps only the S7 variant; turb_len 300 m excluded from param spec | a/a/a | accept |
| RV24 | mu-Dm smoothing: lower-side cloud ramp over 0..q_crit, shape parameters blended before fall speeds | a/a/a | accept |
| RV25 | RL4 `lwf_raw_icon` oracle-only hard arm (needs lprogmelt and zero widths), not in config | a/a/a | accept |
| RV26 | RL5 corrected melting order: conversion first, shedding capped by remaining liquid | a/a/a | accept |
| RV27 | RL6 ql projected into [0, q] after transport / before melting / after the source chain | a/a/a | accept |
| RV28 | RL7 corrected implicit rate 0.5*(F_now+F_new) per species in both slots; LHN on the matching face mean | a/a/a | accept |
| RV29 | RL8 trace condensate stored and restored in the corrected LWF arm | a/a/a | accept |
| RV30 | RL9 LWF DATA coefficients binary32-rounded then widened; discarded D_star fit omitted | a/a/a | accept |
| RV31 | LWF surface phase split in the lane bridge (stage 3b): ql face flux can exceed the q flux (separate speeds) | a/a/c | export the whole graupel/hail flux as frozen precipitation (meltwater rides on the particle); no liquid-phase share; kernel unchanged |

### Stream rem-a review record (codex-authored -> GLM + Claude)

- GLM, stage 2 explicit sedimentation: round 1 FIX (epsilon-bias leak, overlap leak, limiter erosion), all three
  refuted by measurement on a compute node (zero column stays exactly 0, prec -0.0; one-cell column: no mass above
  the source or below the reach, mass 0.04 = after + outflow); round 2 SHIP.
- GLM, final head a88c3dbc17: round 1 FIX (MPI gate pending; smooth-min positivity of ql_new; pow/hard-gate AD;
  trapped liquid). Round 2 SHIP (conditional): min_rel <= min proved (max_rel - a = (u-w)^2/(2w) >= 0), GLM
  re-derived it; sheds and the 0.85 pin are smooth (`sw.cgt`), prompt compression; pow base >= qi > 0 where the
  weight is non-zero; w = 0 guard confirmed in `core.smooth._unit_ramp` (division only inside 0 < x < wabs).
  MPI 2-rank lat-lon restart tests (srun --mpi=pmix -n 2, job 11903693, head a88c3dbc17): `4 passed` per rank
  (round trip incl. qgl/qhl, old-checkpoint zero fill).
- Claude adversarial read (stage diffs 2fd954f1f6..a88c3dbc17): one real defect, the stage-1 CCN selector labelled 6
  instead of ICON's ccn_type 7 (RV14, fixed in stage 2). Verified by reading ICON: lturb arm of rain_selfcollectionSB
  shared by all warm-rain branches; lboxtracking / lfullyexplicit are PARAMETERs (one box step per species);
  corrected LWF melting conserves water by construction under the smooth blends; stage-1 fixtures changed in stage 2
  only in their `options` metadata (arrays identical).
- Open (non-blocking, recorded): (1) `core.conservation.bound_particle_liquid` projects qgl/qhl into [0, parent]
  with a hard `jnp.clip`, consistent with the existing hard host positivity fixers but not RULE 5 smooth;
  (2) trapped liquid: with qi = q - ql = 0 and ql > 0 the LWF melting arm is inert (ICON's own gate
  `qice > 0 .and. gta > 0`, processes.f90:3359), liquid waits for ice regrowth - KNOWN DIFFERENCE candidate, a
  change would be new physics (user); (3) carry non-vacuity shown on the plane-CRM lane only; (4) lane TKE source
  for lturb_enhc (user question); (5) ccn_type 6/8/9 and prognostic n_cn for ccn_activation_sk_4d not ported.

### Stream rem-a, liquid-bound smoothing and CCN types 6/8/9 (2026-12-21)

- The qgl/qhl bound is smooth by default (RV32-RV34). The hard clip is reached at
  icon_2mom_lwf_bound_width_rel = 0, bitwise. Three tests are in place, and both
  mutants fail: hard cap halved, and smooth reverted to clip.
- Pre-bound violations were measured on every wired lane's existing fixture
  (banked/lwf_bound_violations.json):
  - Largest excess ql-q is 1.11e-11 kg/kg; no negative liquid was seen.
  - All 1134 violations where the parent was at or below zero came from advection;
    the parent was already nonpositive before the fixer. The fixer created none.
  - Largest smooth-versus-hard gap is 3.37e-14 kg/kg. Column closure is 2.2e-15 kg/m2.
- CCN types 6/8/9 run bitwise per type (lane B 76/76). The type-8 mutant fails.
  - The smoothing gaps at the comparison_rel_width default, 0.768/0.924/0.947
    (scaled to the fixture), are recorded as a KNOWN DIFFERENCE.
  - The prognostic n_cn arm is N/A (RV37).
- Review history:
  - GLM on 7aa39bfcdc: FIX. The driver factory read the width from a default config.
  - Claude found the same defect independently.
  - Fixed in d3ca7d8511: the factory now reads the resolved run leaf, with a
    regression test that fails on the old lookup. GLM re-review: SHIP.
  - Non-blocking nit left open: no test asserts the max(ql-q) bound.
- RV38, AMIP YAML key and CLI flag `icon_2mom_lwf_bound_width_rel` /
  `--icon-2mom-lwf-bound-width-rel` (None = SB default): keep / keep / keep
  (Claude / GLM / codex job 11904246). The name matches the runtime field and its sibling flags.
- RV39, probe reporting threshold 1e-12 kg/kg: keep / keep / keep. It is
  reporting only, and the raw maxima are banked.
