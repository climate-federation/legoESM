# ICON spectral stochastic pattern generator (mo_stoch_pattern_generator.f90) — ForTress rules (CLAUDE.md RULE 6)

State: STAGE D (review for the pull request). Hard form bitwise equal to the bank; smooth default of the one switch, its tests, contract, parameter spec. Wired nowhere.

Oracle: ICON release-2026.10-public 7de853356c, `src/atm_phy_schemes/mo_stoch_pattern_generator.f90` (717 lines) and
`src/shr_horizontal/mo_math_legendre.f90` (309 lines, SHTOOLS), both compiled WHOLE and unedited with gfortran 10.2.0
`-O0 -ffp-contract=off`; file sha256 in `banked/manifest.txt`. Compiled with them: ICON `mo_kind`, `mo_physical_constants`
(+ granules), `mo_impl_constants`, `mo_impl_constants_grf`; libiconmath a66ba16b `mo_math_constants`; fortran-support f15d8eb5
`mo_iconlib_kind`. Storage-only stubs (`stubs.f90`): `mtime` (the date record), `mo_exception`, `mo_gribout_config`, `mo_run_config`,
`mo_grid_config`, `mo_model_domain`, `mo_loopindices`, `mo_sync` (one process). Harness: `oracle_wrapper.f90` (no arithmetic of the scheme),
`fixtures.py`, `run_oracle.py`, `scripts/cluster/icon_physics/build_run_stoch_pattern_oracle.sbatch`.

What the scheme does, in the model's words. It makes smooth random maps that ICON uses to perturb physics tendencies. The map is a sum
of waves; the amplitude of every wave is a random number with a memory (first-order autoregressive process, Palmer et al. 2009 eq. 17-19) and
a prescribed length scale, time scale and variance. On the globe the waves are spherical harmonics, in a limited area they may be
double Fourier modes (Berner et al. 2015 eq. A4). ICON multiplies the convective mass flux at cloud base and the orographic and
non-orographic wave drag by 1 + map, the map cut at +-0.5; that cut is in the consumers (`mo_cumaster.f90:1171`, `mo_nwp_gw_interface.f90:288,298`),
not here. Default off in ICON (`mo_nwp_phy_nml.f90:257`), not available on its GPU path.

## Scope (vote D1; `docs/icon_port/schemes/nwp_stoch_pattern_generator.json`)

| file:line | routine | decision |
|---|---|---|
| generator:103 | `stochastic_pattern_init` | port: scales, band of modes, step interval, variance spectrum, first coefficients |
| generator:366 | `stochastic_pattern_step` | port: autoregressive step |
| generator:418 | `stochastic_pattern_generator` | port: synthesis at cell centres, both branches (the NEC `winplg` branch is compiled out) |
| generator:536 | `get_complex_random_normals` | port: packing of 2n normals into n real, then n imaginary parts |
| generator:548 | `get_random_normals` | not applicable: compiler's RANDOM_NUMBER, then `random_normal_bm`; the uniforms are an input |
| generator:569 | `random_normal_bm` | port: Box-Muller, single precision |
| generator:585, 628 | `random_initialize`, `myseed` | not applicable: seed of the compiler's generator (or of the NEC library) |
| generator:645 | `stochastic_pattern_boundaries` | not applicable: extremes of the cell coordinates over a patch and all processes; the box is an input |
| generator:708 | `stochastic_pattern_destruct` | not applicable: deallocation; the port has an explicit carry |
| legendre:48 | `PlmON` | port (the repository's function is not bitwise equal, below) |
| legendre:279 | `PlmIndex` | port: index into the packed triangle |

RULE 4 search (2026-12-24, edit tree at 73fadbb1b3), `grep -rn -i -E --include='*.py'` in `packages`, `src/legoesm`, `tests`, `docs/icon_port`:
`stochastic_pattern|stoch.*pattern|pattern.*generator|sppt|PlmON|PlmIndex|shtools|holmes.*featherstone` finds only the sentence "SPPT are not ported"
(`gravity_wave_drag/ifs_wms.py:48`) and the example key name "sppt" (`core/runtime/rng.py:8`, `tests/unit/test_rng.py`); `box.?muller` finds nothing;
`def .*(legendre|_plm|alp\b|alegendre)` finds `core/legoesm/grids/gaussian.py:668 _compute_legendre` (numpy, at start-up, Gaussian
latitudes) and `ml/legoesm/training/aimip_spatial.py:53 _legendre_norm` (order 0 only). Measured against the banked `PlmON` values
(`port/legendre_reuse.py`, job 11942097 at 685701565b): 5862 of 22692 values
equal at degree 60 and at most 5.1e-14 apart, 17508 of 94878 and 1.4e-12 at degree 250, after removing its sign (-1)^m and the factor sqrt(2) for m > 0
(before: up to 2.5 apart). Not bitwise, so `PlmON` is ported (coordinator's rule: reuse only if bitwise equal).

## Rules found so far

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| O1 | private module state (`rcoeff`, `sigma`, `gcoeff`, `nstart` ...) | both files compiled unedited; the compiler flag `-DPRIVATE=PUBLIC` for the generator only; the build without it gives the same patterns bit for bit | explicit carry (NamedTuple): `rcoeff`, `ntime`; static set-up: bands, `sigma` / `gcoeff`, `tau`, `nstep` |
| O2 | framework modules | storage only; every stub names the ICON line it stands for | inputs |
| O3 | `RANDOM_NUMBER`, single precision | compiler dependent; values are multiples of 2**-24, 0 allowed, 1 excluded | uniforms are an input array, `2*nlen(j)` per pattern and scale, pattern outer loop, scale inner loop; within a block the pairs of Box-Muller are neighbours, and of the resulting normals the first `nlen` are the real parts |
| O4 | `ntime` never initialised (declared :69, only ever `ntime+1`, :372) | the fresh library holds 0 in every case (log); the wrapper sets 0 | carry starts at 0 |
| T1 | kinds: coefficients, spectrum, normals, `phi`, `xlon`, sin/cos in single; Legendre functions, sum over modes, `spg` in double | every inexact literal carries `sp` or `wp`; the only literals without a kind are the two `2.0` of :166-167, exact in both kinds. With `-fdefault-real-8 -fdefault-double-8` the library is byte-identical to the oracle | explicit float32 / float64, never x64 promotion of a literal |
| T2 | `phi`: init :198 `EXP(-REAL(dtime,sp)/tau*nstep)` in single; step :386 `EXP(-dtime/tau*nstep)` in double, then rounded to single | two different numbers in general | two expressions; negation after the product (object file) |
| T3 | `phi*rcoeff + sigma*random_normals`, `1/SQRT(1-phi**2)*sigma*random_normals` (:308, :320, :396, :403): real times complex | gfortran converts the real to complex and forms all four products (object file of `stochastic_pattern_step`: 4 `mulss` per product, two of them with 0): real part `r*a - 0*b`, imaginary part `r*b + 0*a` | the four products written out: equal to `r*a`, `r*b` for finite values up to the sign of a zero, but an infinite part turns the other part into NaN |
| T4 | left-to-right products: `kappaT*n*(n+1)`, `-pi8*kappaT*(n*n+m*m)`, `(2*n+1)*EXP(..)`, `re*COS*COS - im*SIN*SIN` | integers up to 250*251 are exact in single | same order, integers converted to float32 |
| T5 | sequential sums: `fsum` over n (or n, m), `spg` over pattern, scale, n, m | not associative | `lax.scan` / `cumsum`-free loop in ICON's order; a vectorised `sum` is not bitwise |
| T6 | `EXP`, `COS`, `SIN`, `LOG` | libm calls: `expf` 5 in init, `exp` 1 in step, `cosf`/`sinf` 3/3 in the synthesis, `cosf`/`sinf`/`logf` 1/1/2 in Box-Muller (`banked/libm_calls.txt`) | glibc hooks, single AND double |
| T7 | `SQRT` | inline (no libm call in the table) | `jnp.sqrt` |
| T8 | subnormal single-precision spectrum and coefficients (`sph_long_underflow`: 351 of 1215 x 2 parts, 165 coefficients exactly 0; `fou_one_pattern`: 136) and subnormal Legendre values near the poles (617) | gfortran does not flush | XLA's CPU backend does (measured, stage B): coefficients are compared with ICON run in the same processor mode; the Legendre functions are numpy and keep subnormals |
| T9 | band: `n*sigmacoeff(n) > sigm` (first maximum), `nloc +- pmodes/2` (integer division), clipped to 1..250; `pmodes <= 0`: `nloc/3` .. 250 | depends on the namelist only | static Python integers |
| T10 | `nstep = MAX(MIN(INT(MINVAL(ptime)/(4*dtime)),10),1)` (:176) | static; `INT` truncates | static Python integer; MINVAL over all five entries (quirk Q2) |
| T11 | `MOD(ntime,nstep) == 0` (:374, :445) | the counter is carried; the step draws and the synthesis writes only then, otherwise the pattern array keeps its values | carry `ntime`; `spg` is INOUT |
| T12 | `spg(:,:) = 0` before the sum (:458, :482) | whole array, also outside `istart:iend` | cells outside the range give 0 |
| T13 | `f1`, `f2` of `PlmON`: order of the products and divisions differs between m = 0 and m > 0 (:197-203) | `DBLE()` | tables in numpy float64, same order |
| T14 | `phase * pmm * sqr(..) / sqr(..)`, `rescalem = rescalem*u` (:239-275) | scaled by 1e-280 against underflow | sequential recursion in m and l |

## ICON's behaviour that a reader would not expect (ported exactly unless the coordinator says otherwise)

"Read" = read off the source; "bank" = seen in the banked fixtures.

| id | what ICON does | evidence |
|---|---|---|
| Q1 | The Legendre argument is latitude * 2/pi (:479), not sin(latitude). The map is still smooth and its variance is the same everywhere (the sum over m does not depend on the argument), but the harmonics are evaluated at a displaced latitude, so its length scale changes with latitude. | read |
| Q2 | `nstep` uses the smallest of ALL five time scales; the namelist pads with 0 (`mo_nwp_phy_nml.f90:262-266`), so nstep = 1 unless five scales are set. | bank: nstep = 1 in every case except the three with five scales (3, 10, 3) |
| Q3 | The number of scales is counted in the first `spg_num` entries only (:132). Fewer patterns than scales (say one pattern, two scales, which the namelist text calls independent) drops scales, and because the other lists still hold more entries it runs into a consistency check that reads a variable that was never set (:133-144). | read; not run |
| Q4 | `nlen = nend*(nend+3)/2 - (nstart-3)*nstart/2 + 1` (:256) is larger than the number of modes by 2*nstart, so more numbers are drawn than used, and the imaginary parts start after `nlen`, not after the number of modes. | bank: 631 against 629 modes, 31221 against 31161 |
| Q5 | With more than 31501 numbers per scale (nend = 250 and nstart < 18; or 178 or more Fourier modes) init writes past the end of its local array (:119, :295). | read: arithmetic; not run |
| Q6 | A uniform of exactly 0 in the FIRST position of a Box-Muller pair gives log(0): both normals of the pair become infinite or NaN, and so does every coefficient that uses them, for the rest of the run (0 in the second position is harmless, and so is a pair whose normals are not used, Q4). RANDOM_NUMBER may return 0 (values are multiples of 2**-24). | bank: `kernel_box_muller`, 15 infinities and 1 NaN from the 8 pairs with first value 0 |
| Q7 | The Fourier sum skips a mode unless its real OR imaginary part is larger than +1e-16 (:464): the test has no absolute value, so every mode with two negative parts is left out, a quarter of them on average. | bank: `fou_tall_box` 109 of 450, `fou_two_patterns_two_scales` 346 of 1350 |
| Q8 | The variance of the map is far below the namelist's "variance in grid point space": with spherical harmonics it is variance * R / (8 pi), R = the share of the spectrum, summed over degrees 1 to 250, that lies in the band kept (standard deviation 0.20 for a variance of 1 and R = 1); with Fourier modes the mean square over the full periodic domain (twice the box in each direction) and over many draws is variance * 0.75 / (64 pi^2) (root 0.034), where the 0.75 comes from Q7 as long
as few coefficients are as small as 1e-16. In the box itself and at a single point the value is another one: because modes with two negative parts are left out, the kept coefficients have a positive mean and the map does not have mean zero. | arithmetic: sum over m of P^2 = (2n+1)/(4 pi), which the banked degree-60 values satisfy to 4e-14, and the 2 of :227; :218 and the mean 1/2 of the products of sines and cosines. Bank, rms over cells and calls, variance 1: 0.17 to 0.20 in the five spherical cases with a wide band, 0.08 in `sph_short_capped` (cut at 250), 0.018 and 0.032 with Fourier modes |
| Q9 | A second init (ICON's incremental analysis update calls it twice) draws new coefficients but does not reset `ntime`, so the calling interval keeps its phase. | bank: `sph_reinit` |
| Q10 | :308 reads `gcoeff(m,n,j)` where :305 wrote `gcoeff(m,n,jj)`. Harmless: the value depends on the scale only, so all patterns of a scale hold the same number (the scouting report called this wrong for more than one pattern; it is not). | read; `fou_two_patterns_two_scales` |
| Q11 | `rcoeff` is allocated down to the smallest `nstart(1:spg_num)`, which includes entries never set when there are fewer scales than patterns (:266). Only the array's extent depends on it. | bank keeps the rows of the set scales |
| Q12 | With Fourier modes the box is doubled in both directions and the shorter side in radians times the Earth's radius takes the place of the radius (:163-168); the convergence of the meridians is not considered. Spherical harmonics in a limited area use the Earth's radius. | read |

Branches on traced state (`grep -n -i '\bIF\b\|MAX\|MIN\|ABS\|MERGE\|WHERE'` on :366-:532): one, the skip test :464 on `rcoeff`. All others depend on the
namelist, on the call counter or on the message level. Latitude, longitude, the box and the band are static.

## Fixtures (`fixtures.py`, votes D5, D7, D8, D10)

Sequences: `init, synthesis, (step, synthesis) x n`, each in a fresh process, 5-element namelist arrays as at ICON's call site. The bank holds the state after
every init and step and the pattern after every synthesis. 12 cases with spherical harmonics and 5 with Fourier modes:

| case | reaches |
|---|---|
| `sph_default` | ICON's namelist defaults, 3 steps; `plam = .TRUE.` is ignored on the globe |
| `sph_icon_test_settings` | settings of ICON's own test `nwpexp.run_ICON_19_R2B4_cmip_forcing`: 2 patterns x 2 scales, bands of 5 |
| `sph_two_patterns_two_scales`, `sph_two_patterns_one_scale` | pattern and scale loops, odd number of modes; entries of `nstart` never set |
| `sph_long_underflow` | 5000 km: spectrum underflows through subnormal numbers to 0 |
| `sph_short_capped` | 40 km: band cut at wave number 250, with ICON's warning |
| `sph_full_band` | `spg_spec_modes(1) = 0`: band 30..250 |
| `sph_five_scales_nstep3`, `sph_five_scales_nstep_cap` | step interval 3, and 10 (cap); calls that compute nothing |
| `sph_reinit` | second init with another date after one step |
| `sph_subrange_messages`, `fou_subrange_messages` | cells 3 .. n-2 only; all messages on |
| `sph_limited_area` | spherical harmonics in a limited area |
| `fou_one_pattern`, `fou_two_patterns_two_scales`, `fou_tall_box` | Fourier branch; box shorter in latitude, and shorter in longitude |
| `fou_threshold` | variance 1e-28: coefficients on both sides of 1e-16 |

Cells: 36 on the globe (both poles, equator, both sides of the date line, 1e-7 rad from a pole; 16 with five scales, 12 with the wide bands), 36 in the box (four
corners first). Kernels: `kernel_box_muller` (all 64 pairs of 0, 2**-24, 2**-23, 0.25, 0.5, 0.75, 1-2**-23, 1-2**-24, then 400 values; and one packing of 100 uniforms),
`kernel_plmon` (degree 0, 1, 2, 10, 60 at 12 arguments, 250 at 3; the two options ICON does not use; four error codes; the index for degree <= 12).
File layout: see the head of `run_oracle.py`. `rcoeff`, `sigma` and `gcoeff` are 0 outside the band of their scale (ICON sets the whole arrays to 0 first, :275-276, :282-283); `set_messages` counts ICON's messages
with init at level 6 or more, whatever `set_msg_level` says. The uniforms are banked because a gate proves they are ICON's: after each drawing call the generator is set back, the
same number of values is drawn, and the end state must equal the state ICON left (same start, same number: the same stream, in stream order). The layout
(block by block, n then m, real parts first) is checked for each init by signs: every non-zero real and imaginary part has the sign of the ICON Box-Muller normal at its place. This is a consistency check:
it does not look at the numbers drawn but not used (Q4), and values of the same sign could be exchanged unseen; the bitwise port (stage B) settles that. The seed is the one ICON prints (`iseed = ...`, message level above 5, therefore
init always runs with level 6 or more).

## Evidence

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_stoch_pattern_generator/` (`oracle_<job>.log`; `jobids.txt` lists every job with its commit).
- The bank is the output of job 11942131 (6fc00b4761, node g080): `RESULT fixtures 19 cases written`; 19 files, 2.46 MB. Against the previous bank (job 11942084, node g210) only
  `set_messages` of the 17 sequences differed, as intended (review round 1): `[banked] RESULT compare FAILED: 665 arrays of 19 cases equal, 17 differ`.
- It is reproduced from the committed tree: 11942137 (39bc4c2f9f): `[banked] RESULT compare BITWISE: 682 arrays of 19 cases equal, 0 differ`, `ORACLE_JOB_DONE`.
- Controls, same job: `[cov]`, `[r8]` and `[chk]` each `RESULT compare BITWISE: 682 arrays of 19 cases equal, 0 differ`. "r8" is `-fdefault-real-8 -fdefault-double-8`: its
  library has the same sha256 as the oracle (`lib_oracle`, `lib_r8` in the manifest): no result depends on the kind of a default-real number. "chk" has all run-time
  checks and signalling-NaN initialisation of local reals.
- Visibility flag: `[plain] RESULT compare BITWISE: 17 arrays of 19 cases equal, 0 differ (arrays out_spg* only)`: the module compiled without `-DPRIVATE=PUBLIC` gives the same 17 series of patterns.
- `-fdefault-real-8` alone (information, not a gate): 16 of 682 arrays differ, only Legendre values (at most 1.5e-12 at degree 250) and patterns made from them (at most 1.9e-14):
  that flag turns `DBLE()` in `mo_math_legendre.f90` into REAL(16).
- The runner's own refusals can fail (job 11942251, `planted_gates.sh` in the log directory, one planted error each in a copy of `run_oracle.py`): imaginary parts read one place late, one pair of uniforms too few,
  a band one degree too narrow, a held pattern taken as computed, a cell range one off: each ends with rc=1 and no file; the unchanged copy writes its file.
- `run_oracle.py` changed by one line after it wrote the bank (merge test, below; its sha256 in `banked/manifest.txt` is that of the banking run). The oracle job with the changed runner, 11948123 at 20cff7e2a9: `[banked] RESULT compare BITWISE:
  682 arrays of 19 cases equal, 0 differ`, `ORACLE_JOB_DONE`; its 19 files have the sha256 of the banked ones. `port/ftz_control.py`, which uses the runner too, wrote the two files of `banked/ftz` again with the same sha256 (job 11948160).
- The gates can fail: see the bank gate above; and in the first run (job 11941978, 937ccd5781) the packing fixture was not seeded and every control reported it, `RESULT compare FAILED: 642 arrays of 18 cases
  equal, 3 differ`, `GATE FAILED: compare cov`, `ORACLE_JOB_FAILED`.

## Stage B: the hard-form port

`packages/atmosphere/legoesm/atmosphere/physics/icon_stoch_pattern.py`, one module (vote B1). Static set-up `icon_stoch_pattern_setup` (scales, step interval, band; Python numbers, so it can be a
static argument of `jax.jit`), `icon_stoch_pattern_spectrum` (single-precision amplitudes and correlations per mode), `icon_stoch_pattern_basis` (waves at the cells); then `icon_stoch_pattern_init`,
`icon_stoch_pattern_step`, `icon_stoch_pattern_synthesis`; kernels `icon_box_muller`, `icon_plmon`, `icon_plm_index`. ICON's module state is the carry (`real`, `imag`, `ntime`).

RULE 4 search (2026-12-24, edit tree at e1a6d9b10f), `grep -rn -i -E --include='*.py'` in `packages`, `src/legoesm`: `box.?muller|complex_random|random_normals` nothing;
`ar1|autoregress|ornstein` no field process (Bechtold's scalar multiplier is white in space); the index n(n+1)/2+m and the Legendre recursion exist only as private functions of `core/legoesm/grids/gaussian.py`
(:702, :768, :668; not bitwise, stage A); a left-to-right sum exists as a private two-line `_seq_sum` in `turbulence/myj_wrf.py:266` and `mynnedmf_wrf.py:460` (private names must not be imported; a third two-line copy
is in this module). Reused: `constants.R_earth` (same bits as ICON's `earth_radius`, checked in every case).

### Audit records

Source spans are lines of `mo_stoch_pattern_generator.f90`, "legendre" those of `mo_math_legendre.f90`. "Compare" is `port/compare_port.py` under x64 and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'` (job 11943216). "Mutant" = one of the eight changes the test keeps (job 11942825); "sweep" = one of the 30 further one-operation changes of `port/mutant_sweep.py`
(job 11943275, `RESULT mutant_sweep: 30 changes, 27 seen: OK`); the three that were not seen are named below.

| rule | source span | assumptions | evidence | known failure conditions |
|---|---|---|---|---|
| O1 module state -> `IconStochPatternCarry`, static set-up | :67-76 | one generator per run; the namelist does not change | compare: coefficients and counter after each init and step, second init with the counter kept (`sph_reinit`) | none known |
| O3 uniforms are an input `[pattern, 2 * sum(nlen)]` | :295, :389, :536-546 | the caller supplies float32 in [0, 1); another type raises ValueError (vote V8) | compare: all 44 drawing calls replayed; mutants `packing_halves`, `packing_length` (imaginary parts taken after the number of modes instead of `nlen`) | a uniform of exactly 0 in the first place of a pair (Q6) |
| O4, T11 counter and held calls -> `lax.cond` on `ntime % nstep == 0` | :372-374, :445 | `ntime` starts at 0 | compare with NaN uniforms on the calls that do not draw; in-process test of the held calls | the counter is a 32-bit integer as in ICON |
| T1 kinds | :69-71, :111-123, :430-434 | x64 on; without it the parts ICON computes in double are single (vote B13) | sweep: `sum_single`, `phi_init_double`, `lon_reduced_double` caught; in-process test that a float32 length is still divided in double (:193) | x64 off: the double parts are single, without a warning (vote B13) |
| T2 `phi` in init (single) and in the step (double, then rounded) | :198, :386 | time step, time scale and `nstep` constant in time: the step's `phi` is computed once in the spectrum, with the time step stored in the set-up | mutant `step_phi_single` (18 arrays of `sph_five_scales_nstep3`, `sph_reinit`: only there the two numbers differ); sweep `phi_order` caught, `phi_step_order` (dt * nstep / tau in double) NOT seen: after rounding to single the numbers are the same, the order is read off the source | none known |
| T3 real times complex, four products | :308, :320, :396, :403 | finite values equal `r*a`, `r*b` up to the sign of a zero | sweep `two_products_signs` caught (signs of zeros in `sph_long_underflow` and `fou_one_pattern`); in-process test of the sign of zero and of an infinite part | none known |
| T4 products left to right, integers converted to single | :193-230, :305 | integers up to 125000 are exact in single | mutant `spectrum_order`; sweep: `kappa_half_first`, `fzero_sph_order`, `fzero_fou_order`, `sigma_exponent_order`, `g_exponent_order`, `first_order`, `bm_radius`, `fou_product_order`, `fou_coord_order` caught; `fou_sum_exponent_order` (`pi8 * (kappa * k2)`) NOT seen by the bank, but by the settings outside the bank (45 of 1086 arrays differ, job 11945532; `phi_step_order` and `sigma_half` are not seen there either: they give the same numbers); `sigma_half` (minus sign before or after the exact division by 2) is the same number | other wave-number limits than 250 |
| T5 sums in ICON's order -> `lax.scan` | :210-216, :223-226, :459-473, :507-522 | | sweep `fsum_vectorised` caught | none known |
| T6 `exp`, `log`, `sin`, `cos` -> module hooks | see `banked/libm_calls.txt` | glibc functions in the comparison, chosen by the type of the argument | compare; without them 186 of 507 arrays differ (job 11942826) | another glibc: later versions may round the single-precision functions differently (the bank was made with 2.28) |
| T7 `SQRT` | :218, :227, :308, :320, :577, legendre:214 | | compare | none known |
| T8 subnormal numbers | all single-precision steps | x86-64 with glibc for the control | see KNOWN DIFFERENCE | see KNOWN DIFFERENCE |
| T9 scales and band | :131-146, :233-256 | concrete numbers, taken as Python doubles; the spectrum behind the band is computed once with the same single-precision functions. ICON's never-working checks (Q3) become a ValueError (votes B9, V2): with n = the number of positive entries among the first `n_patterns` length scales, the first n lengths and exactly the first n time scales and variances must be positive; lengths beyond `n_patterns` are ignored, as in ICON; a mode count of 0 takes ICON's own branch, called "whole band" in this file: from a third of the dominant wave number, at least 1, to 250 | compare: `nstart`, `nend`, `nlen` of 17 cases; in-process tests of the errors, of the whole band and of the empty one: when the correlation rounds to 1 all amplitudes are 0, the band starts at 1, and one mode leaves it empty; the map is then 0, as ICON's is (job 11945364, vote E4) | with XLA's own `exp` a tie between two neighbouring wave numbers could be decided differently: not seen in the 17 cases |
| T10 `nstep` | :176 | places of the time-scale list that are not given count as 0 | compare; in-process test | none known |
| T12 zeros outside the cell range | :458, :482 | the port has no cell range (vote B5): the comparison writes ICON's zeros | cases `*_subrange_messages` | none known |
| T13, T14 `PlmON` -> numpy float64 | legendre:173-275 | latitude is concrete; numpy's `+ - * / sqrt` are IEEE operations, so no compiler flag matters | compare: 8 arrays, 120066 values, subnormal ones included, plain bank; mutant `plmon_factor`; sweep: `plm_f2`, `plm_f1_m0`, `plm_f2_m0`, `plm_u`, `plm_pmm`, `plm_pm1`, `plm_rescale` caught | \|argument\| > 1 raises ValueError (ICON: error status 2, which the scheme ignores) |
| T15 (new) `PlmIndex` counts from 1 -> `icon_plm_index` from 0 | legendre:279-305 | 0 <= order <= degree (not checked) | compare: degree <= 12; mutant `plm_index` | none known |
| T16 (new) the skip test `re > 1e-16 .OR. im > 1e-16` -> `where(..., total + term, total)` | :464 | hard form; the smooth one is under Stage C | mutant `skip_abs`; sweep `threshold_ge` (both instead of either), `no_skip` caught | none known |
| T17 (new) the normals of a scale are contiguous -> slices | :536-546 | | with a gather over the modes of two scales XLA itself crashes (segmentation fault, jobs 11942466, 11942524) when `algsimp` is disabled; slices do not | not a matter of values |

### Comparison (job 11943216, commit 493bb28998)

`RESULT port-vs-oracle (hard, libm=True, ftz=True, mutant=None): 19 cases, 507 arrays, 398935 values, 507 arrays BITWISE, 0 differ; 635 expected values are ICON's in flush-to-zero mode`

"Bitwise" holds with glibc's `exp`, `log`, `sin`, `cos` and the XLA flags above. Signs of zero count. Two qualifications: the one NaN of the bank (`kernel_box_muller`) is compared by its place, not by its bits; and the 635 expected
values named in the line are not those of the plain bank but ICON's own in flush-to-zero mode (next section). Compared per case: three constants, band, step interval, time scales, box; every stored mode of the spectrum and of
the coefficients after each init and step, each by itself and in the port's own type and shape; counter and draw flag; the pattern after each synthesis. Kernels: Box-Muller, packing, `PlmON` with both options, `PlmIndex`.
ICON's arrays are 0 outside the band; the port does not store those places (`in_band` checks it for the coefficients, `sigma` and `gcoeff` in every comparison). Not compared: `set_messages` (messages are not ported); `out_error_short_array` (the port
allocates the array itself); the other three error codes are ValueErrors (test).

The module as shipped (XLA's own functions, default flags, job 11942826): 191 of 507 arrays differ, in the last bits of single precision: coefficients by at most 2.0e-7 of the largest value of their array, maps by at most 1.1e-7
(4e-8 in absolute terms with spherical harmonics, variance 1). Tested since stage C (vote V7, limit 1e-6).

Test: `tests/atmosphere/test_icon_stoch_pattern_oracle.py`: `20 passed` (job 11943217), and with numpy's AVX-512 loops off (job 11943219, `INDICATOR ... 0.350248`): `20 passed`.
Rule checks of the brief (job 11943218): `2 failed, 15648 passed, 4 skipped`; the failures are `test_no_canonical_formula_reimpl[exner_potential_temperature]` (red on main) and the physics contract of the new module, which stage C wrote.

Not reached by the bank, only by in-process tests: the ValueErrors, cells in an array of two dimensions (2 x 2), a traced variance and its gradient. Stage C added x64 off, stage D the empty band. Not run at all: more than 31501 random numbers per scale (Q5; the port has no limit there, vote B10).

### Settings outside the bank (stage D, vote E6)

`port/fresh_cases.py` runs the compiled library of job 11943276, in flush-to-zero mode, on 40 random call sequences (init and two steps, a map after each; 16 cells; half Fourier, half spherical, half of the latter in a limited area; 1 to 3 patterns
and scales; time scales 1800 to 2e5 s, steps 10 to 610 s, variances 1e-3 to 3, lengths 60 to 3000 km or 0.05 to 1.5 times the doubled shorter side of the box, 2 to 59 or 2 to 13 modes). Job 11945532 (3c8e3ef523): `RESULT fresh_cases: 40 sequences, 0 failed`;
`RESULT port-vs-oracle (hard, libm=True, ftz=False, mutant=None): 40 cases, 1086 arrays, 673149 values, 1086 arrays BITWISE, 0 differ`. A tool: the sequences are neither banked nor in the test suite.
Job 11945364 (1722d22915) asked the same library for a time scale of 1e9 steps (length scale 1000 km, three cells; probe `D/empty_band.py` in the log directory): with a mode count of 1, `nstart,nend,nlen=[[1], [0], [2]] ... map=[[0.0, 0.0, 0.0]]`; with 4, `nstart,nend,nlen=[[1], [2], [7]] ... map=[[nan, nan, nan]]`. The port does the same (test `..._correlation_of_one`; without the
zero-length head in the spectrum it fails, job 11945366).

### The whole set of stage D, at d5330bd3e3

From it to the end of the repair (below) only sentences and the form of one check in `compare_port.py`, with its test, changed. Hard limit `507 arrays BITWISE, 0 differ` (job 11945601); gap table reproduced byte for byte, and the module as shipped as in stage C (job 11945602); both test files `43 passed` (job 11945603), with numpy's AVX-512 loops off `43 passed`
(job 11945604, `INDICATOR ... 0.350248`), with XLA limited to AVX2 `43 passed` (job 11945605); rule checks of the brief and `tests/unit/test_param_collector.py` `1 failed, 15697 passed, 4 skipped` (job 11945606, `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red on main);
`pytest --collect-only tests/atmosphere` without errors (job 11945607); `mutant_sweep: 30 changes, 27 seen: OK` (job 11945608); oracle built again, bank and controls bitwise, `ORACLE_JOB_DONE` (job 11945609). On ed78473ad2: `507 arrays BITWISE` (job 11945711), `43 passed` (job 11945712), rule checks as before (job 11945713).
On b9dc13f675 `507 arrays BITWISE` (job 11945904), `43 passed` (job 11945905), without the AVX-512 loops `43 passed` (job 11945906), rule checks as before (job 11946014); the audit ran them all again on that commit, the oracle, the 40 random sequences and `mutant_sweep` too, with the same results
(jobs 11946237 to 11946245). The repair changed one sentence of the module's docstring and this file; on 2e5601e79b, with that docstring, `507 arrays BITWISE` again (job 11947121).

### KNOWN DIFFERENCE: numbers below 1.18e-38 in single precision

XLA's CPU backend sets them to zero, ICON keeps them. `port/ftz_control.py` ran ICON's compiled library itself on all 17 sequences with the processor's flush-to-zero and denormals-are-zero bits set (job 11942467; repeated as a gate,
job 11943277: `normal mode vs bank 0 values differ, flush mode changes 635 values: OK`, `banked corrections reproduced: True`). Two cases change: `sph_long_underflow` (444 coefficient parts, 3 values of `sigma`) and `fou_one_pattern` (171 and 17);
the largest ICON value that changes is 4.3e-35. No pattern changes. The changed values are banked in `banked/ftz/` (3 kB) and the port equals them bit for bit. Without the corrections the
coefficients and spectra of those two cases differ, and nothing else (`--no-ftz`, job 11942826: 16 of 507 arrays, by at most 8.3e-38).

When even the longest wave is flushed, the spectrum cannot be normalised and the coefficients are not finite. With spherical harmonics that happens above 9.35 Earth radii of length scale, in ICON above 10.2; with Fourier modes above 1.86
times the doubled shorter side of the box, in ICON above 2.03 (thresholds from exp(-L**2) and exp(-8 pi L**2) against the smallest numbers; probe job 11942953: finite at 9.3 and 1.85, not finite at 9.4 and 1.88; glibc's `expf` gives 0 from 10.2 on).

## Stage C: the smooth default (RULE 5)

Traced state is the carry (`real`, `imag`, `ntime`), the previous map and, on request, the scales' lengths, times and variances. `grep -nE` for `where|maximum|minimum|clip|abs|cond|argmax`, `<`, `>` and Python's
`max`/`min` in the module finds, on traced values: the skip test (:464), the smallest uniform (new, below), and the two `lax.cond` on the integer call counter (`MOD(ntime, nstep) == 0`, :374, :445), which decide when the
generator runs and stay exact. Everything else works on concrete numbers: settings, band (`argmax` in the set-up), latitude.

| site | ICON | default | field (0 = ICON) | largest recorded gap (rounded up) | invariant broken |
|---|---|---|---|---|---|
| Fourier synthesis :464 | the mode counts if `re > 1e-16 .OR. im > 1e-16` | weight times wave; weight = a + (1-a) b; a, b = cubic C1 step of `re`, `im` from 0 at 1e-16 to 1 at 1e-16 + 0.01 s; s = sqrt(re**2 + im**2 + 1e-32), the modulus but for the 1e-32 | `comparison_rel_width` = 0.01 | 8.4e-3 of the largest map value (`fou_threshold`, coefficients near 1e-16); 2.2e-3 in `fou_one_pattern`, 1.1e-4 in `fou_tall_box`; none in the other two Fourier cases and with spherical harmonics | none: a mode ICON leaves out stays left out; the map has no budget or sign to keep |

Not switches, but the default differs from ICON there too:

| site | ICON | default | field |
|---|---|---|---|
| Box-Muller :577 | a uniform of 0 in the first place of a pair: normals infinite or NaN, and the coefficients that use them for the rest of the run (Q6) | a first uniform below 2**-24, the smallest value but 0 of ICON's generator, counts as 2**-24 (all 180428 uniforms ICON drew in the 17 banked sequences are multiples of 2**-24, about half of them odd multiples, so the step is 2**-24; the smallest one drawn is 707 * 2**-24 = 4.2e-5, job 11946301. That the generator does return 2**-24: in 2**31 numbers of `RANDOM_NUMBER` from the same compiler (seeds fixed, array of 2**20 at a time) 124 are 0, 114 are 2**-24 (128 expected of each) and none lies between the multiples, job 11946440, `R/smallest_uniform.f90` in the log directory). `jax.random.uniform` (float32: multiples of 2**-23, read in its source) can return 0 too. Of the numbers of both generators only 0 changes | `uniform_floor` = 2**-24; 0 = ICON |
| Fourier synthesis :464 | the test is false for NaN: a mode whose two parts are NaN is left out, and the map is 0 or made of the other modes | the map is NaN or infinite | `comparison_rel_width`; 0 = ICON |

`ICON_STOCH_PATTERN_HARD_LIMIT` sets both fields to 0; `compare_port.py` uses it. Why the modulus: with s = |re| + |im|, the first draft, the slope of the map jumps at im = 0 for re within 1 % above 1e-16 (found by codex in the
vote; test `test_the_slope_is_continuous_...`). A width of 1 or more is refused, because no mode would have its full weight; a floor must be 0 or a normal float32 number below 1. The OR is written a + (1-a) b,
because 1 - (1-a)(1-b) can round weights below 6e-8 to 0 in single precision (codex, review round 1). At width 0 the code is the literal `where` of rule T16.

Gaps (`port/smooth_gaps.py`, `tests/atmosphere/icon_stoch_pattern_smooth_gaps.json`, 4 kB): every banked sequence is replayed at the default with glibc's functions and the fixed XLA flags. The coefficients of all 17 sequences and the maps of
the 12 spherical ones stay bitwise ICON's; per Fourier case, synthesis, pattern and cell |map - ICON's map| / largest |ICON value| of the synthesis is stored where it is not 0. 3 of the 14 Fourier syntheses have a mode in the ramp (one each in
`fou_one_pattern`, `fou_tall_box`, `fou_threshold`; 36 cells each); a test recomputes from the banked coefficients which they are. `fou_two_patterns_two_scales` and `fou_subrange_messages` have none. Relative to 1e-12, the absolute floor of the
check, also the maps of 1e-16 in `fou_threshold` are tested, because the gaps are ratios.

Tests, `tests/atmosphere/test_icon_stoch_pattern_smooth.py` (hard limit: `test_icon_stoch_pattern_oracle.py`):
- gradients in double precision: `check_grads` through the synthesis with parts at 0.3, 0.5 and 0.7 of the ramp; derivative by those parts not zero and not the hard form's, 0 for the mode that is left out, equal to the hard form's for full modes; the map is
  continuous where the hard form jumps; the whole chain by variance, length and time scale, for both kinds of waves, with the single-precision rounding taken out for the finite differences only, and the derivative as shipped
  within 1e-3 of it; finite derivatives at 0, -0, 1e-30, 1e-16 and the next number above, in float32 and float64.
- small weights in single precision; the derivative of the spectrum by the length scale at 8 Earth radii and at 1.5 times the doubled side of the box, where the sum of the spectrum is so small that a plain quotient has no finite derivative in single precision
  (`core.smooth.stable_div`, same value).
- the smallest uniform; coefficients that are not finite; jit equal to eager within 1e-6.
- the module as shipped, hard limit with XLA's own functions and this process's flags: every array of the 17 sequences within 1e-6 of its largest value; with x64 off within 1e-4.

Evidence (logs `<name>_<job>.log`):
- hard limit: job 11944000 (7d34716809; from there to the end of stage C, 7f9fe7e44b, no line of the arithmetic changed; stage D changed one, for an empty band, and made the comparison again: "The whole set of stage D"), `507 arrays BITWISE, 0 differ`. It failed in the first run (job 11943708: `493 arrays BITWISE, 14 differ`, all Fourier maps), because a loop variable of the set-up overwrote the width; fixed in ee4845a54d.
- gaps: job 11944001 (7d34716809), `RESULT smooth_gaps: 424 arrays other than Fourier maps, 0 differ, 0 not comparable`. Writing the OR as a + (1-a) b moved the stored values by at most 2.3e-8 of themselves.
- as shipped: job 11944002 (7d34716809): largest differences `rcoeff 1.977e-07`, `spg 1.015e-07`; with x64 off `rcoeff 1.977e-07`, `spg 2.329e-06` (`sph_short_capped`), which times ten, rounded up to a power of ten, gives the limit 1e-4 (vote C8).
- the tests can fail (job 11944416 at e2ca178dd7, one change of the module at a time in a throwaway tree, `mutants_C.py` in the log directory; unchanged: `22 passed`; number of failing tests in brackets): product instead of OR (4), OR as 1 - (1-a)(1-b) (1, small weights), |re| + |im| instead of the
  modulus (2), always hard (5), ramp from 0 instead of 1e-16 (1), twice the width (3), the loop variable as width (4), no floor (2), twice the floor (1), wave masked by a weight of 0 (4), derivative of the amplitude cut (3), plain quotient in the
  normalisation, spherical (1) and Fourier (1), amplitudes 3e-6 too large (1, as shipped with x64 on), 3e-4 too large (2, as shipped with and without x64).
  Job 11944750 at ffe361213b: nothing added under the root of the modulus (3 tests fail, the two of finite derivatives among them), normals larger by 1e-5 under jit only (3, both jit tests among them).
- at 54dd624dc8 (from there to the end of stage C, 7f9fe7e44b, only this file changed): hard limit `507 arrays BITWISE, 0 differ` (job 11944896); smooth and oracle tests `42 passed` (job 11944897), the eight mutants of the oracle test included; `pytest --collect-only tests/atmosphere` without errors
  (job 11944899); rule checks of the brief and `tests/unit/test_param_collector.py` (job 11944898): `1 failed, 15697 passed, 4 skipped`, the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, red on main.
- at 74ab25b46b (between the two only comments, the order of two imports and this file changed): both test files with numpy's AVX-512 loops off `42 passed` (job 11944475, `INDICATOR ... 0.350248`); `mutant_sweep: 30 changes, 27 seen: OK` (job 11944473), as in
  stage B.

## UNCOVERED (`banked/coverage.txt`)

`mo_stoch_pattern_generator.f90`, 240 of 255 executable lines executed. Never executed:
1. :134, :137, :140, :143 the four consistency checks: they read `istat`, which is never set there (undefined behaviour; quirk Q3).
2. :147-148, :485-486, :598 the NEC library switches (`pasl`), refused by the namelist outside NEC (`mo_nwp_phy_nml.f90:584`).
3. :632 `myseed(0)`: not applicable (seed).
4. :708-714 `stochastic_pattern_destruct`: not applicable.
5. Failure of an allocation (:272, :274, :279, :281), nested domains (:663), message level 5 or lower in init (:333, prints less).
6. A band or a number of Fourier modes that overflows `random_normals` (quirk Q5): undefined behaviour, not run.
`mo_math_legendre.f90`, 81 of 89 lines: the `finish` calls (:139, :146, :153, :166, :301, :303; the scheme always passes `errstatus`), and the defaults of the absent
optional arguments (:170, :242; the scheme passes both). The scheme ignores `errstatus`; with |argument| > 1 it would sum unset memory, which cannot
happen for latitudes within +-pi/2 (the pole gives exactly 1: banked cells 0 and 1).

## Votes (author Claude / GLM glm-5.4 / codex; majority wins)

Stage A, prompt `vote_A_body.md`, answers `vote_A_glm.out`, `vote_A_codex.out` (job 11941962):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | routine table as above (a) / another split (b) | a | a | a | a |
| D2 | both files whole and unedited, `-DPRIVATE=PUBLIC` to read the state, control build without it (a) / patched copy (b) | a | a | a | a |
| D3 | storage-only stubs incl. the date record (a) / real libmtime (b) | a | a | a | a |
| D4 | uniforms recorded by going back in the generator, end state checked (a) / runtime symbol replaced by a player (b) | a | a | a | a |
| D5 | box set through ICON's own `stochastic_pattern_boundaries` with four corner cells (a) / written directly (b) | a | a | a | a |
| D6 | control `-fdefault-real-8 -fdefault-double-8`, the first flag alone measured once (a) / first flag alone with a list of differences (b) | a | a | a | a |
| D7 | cases as listed in the prompt (a) / changes (b) | a | b | b | b: full band at 100 km (GLM; at 1000 km it would overflow, Q5), nstart >= 18 there, `plam = .TRUE.` on the globe, an odd number of modes (codex) |
| D8 | kernel fixtures (a) / other (b) | a | a | a | a, with zero in both positions of a pair (codex) |
| D9 | left out: never-set `istat`, NEC, allocation failure, overflow (a) / other (b) | a | a | a | a |
| D10 | contents of the bank (a) / other (b) | a | a | b | a; codex's two additions (initial pattern array, only the scales that are set) were adopted |
| D11 | measure `_compute_legendre`, port `PlmON` if not bitwise (a) / other (b) | a | a | a | a |

Closing vote, details chosen while building (prompt `review_A2_body.md`; answers `review_A_codex.out` job 11942118, `review_A2_codex.out` job 11942150, `review_A2_glm.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| U1 | input ranges, seeds, cells, boxes as in `fixtures.py`: keep (a) / change (b) | a | a | a | a |
| U2 | init runs at message level 6 or more, the printed seed is read back: keep (a) / change (b) | a | a | a | a |
| U3 | `fou_threshold` with variance 1e-28 instead of 1e-30: keep (a) / change (b) | a | a | a | a |
| U4 | extra case with the settings of ICON's own test: keep (a) / drop (b) | a | a | a | a |
| U5 | extra builds "chk" (gate) and "r8q" (information): keep (a) / change (b) | a | a | a | a |
| U6 | the runner's own refusals (band, finite, range, held pattern, generator state): keep (a) / change (b) | a | a | a | a |
| U7 | coefficients banked for the rows of the scales that are set: keep (a) / change (b) | a | a | a | a |
| U8 | names, contents, 2.4 MB: keep (a) / change (b) | a | a | a | a |
| U9 | the case with subnormal coefficients stays (a) / drop (b) | a | a | a | a |

codex first voted U8 = b, asking for one correction of the bank (the message count); after it was made codex voted a.

Stage B, prompt `vote_B_body.md`, answers `vote_B_glm.out`, `vote_B_codex.out` (job 11942441):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | one module `physics/icon_stoch_pattern.py`, `PlmON` included (a) / `PlmON` in `core/grids` (b) | a | a | a | a |
| B2 | functions as listed above (a) / one per Fortran routine, recomputing everything (b) | a | a | a | a |
| B3 | `PlmON` in numpy float64 on the host, once (a) / JAX float64 in the traced synthesis (b) | a | a | a | a |
| B4 | sum by `lax.scan` over the modes in ICON's order (a) / matrix product (b) | a | a | a | a |
| B5 | no cell range in the port (a) / mask argument (b) | a | a | a | a |
| B6 | `lax.cond` on the carried counter, uniforms of held calls ignored (a) / caller decides (b) | a | a | a | a |
| B7 | four products of real * complex (a) / two, bits exempted (b) | a | a | a | a |
| B8 | subnormal numbers: compare with ICON run in flush-to-zero mode, nothing exempt (a) / exempt their chains (b) | a | a | a | a |
| B9 | ValueErrors for inconsistent settings (a) / none (b) | a | a | a | a |
| B10 | no limit where ICON overflows its local array (a) / ValueError (b) | a | a | a | a |
| B11 | both options of `PlmON` ported (a) / left out (b) | a | a | a | a |
| B12 | configuration = namelist entries and defaults, `n_patterns` required (a) / other (b) | a | a | a | a |
| B13 | ICON's double parts use JAX's default float (a) / raise without x64 (b) | a | a | b | a |
| B14 | six mutants (a) / add or drop (b) | a | a | b | a; codex's two additions (`plm_index`, `packing_length`) were adopted |
| B15 | test file as listed (a) / other (b) | a | a | a | a, with the gradient check with respect to the variance codex asked for |

Stage B, closing vote on details chosen while building (prompt `review_B1_body.md`; answers `review_B1_codex.out` job 11942783, `review_B1_glm.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | places not given in a list count as 0 (a) / the smallest of the given entries sets the step interval (b) | a | a | a | a |
| V2 | a zero between used entries: ICON's behaviour, documented (a) / ValueError (b) | b | b | b | b |
| V3 | spectrum stored per mode, normals taken by slices (a) / other (b) | a | a | a | a |
| V4 | processor mode set through glibc from Python, both modes for all 17 sequences, corrections in `banked/ftz/` (a) / other (b) | a | a | a | a |
| V5 | eight mutants in the test, 30 more on demand (a) / other (b) | a | a | a | a |
| V6 | test settings: variance 0.7, seed 1, slope = value / variance to 1e-5 relative; held calls with five scales, seed 0, uniforms >= 0.01, 2 x 2 cells (a) / other (b) | a | a | a | a |
| V7 | bound for the module as shipped: stage C tests 1e-6 of the largest value, stage B records the measurement (a) / test it now (b) / no test (c) | a | b | a | a |
| V8 | uniforms in double: documented (a) / ValueError unless float32 (b) | a | b | b | b |

Asked in review rounds 2 to 4:

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| V9 | ICON's third (never-working) check, as many positive mode counts as scales: left out, 0 = whole band with spherical harmonics and ValueError with Fourier modes (a) / kept (b) | a | a | a | a |
| V10 | a mode count that is not an integer: TypeError (a) / cut to an integer (b) | a | a | a | a |

Stage C, prompts `vote_C_body.md` (codex, job 11943410), `vote_C2_codex.md` (codex on the changed items, job 11943760), `vote_C3_glm.md` (GLM, one prompt with everything; answer `vote_C_glm.out`). GLM's numbers C13 and C8 are C14 and C13 here.

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | the ramp is measured against the modulus of the coefficient (a) / the standard deviation of the mode, spectrum as a new argument (b) / 1e-16, hard in practice (c) | a | a | a | a; codex first voted b against the draft with \|re\| + \|im\|, whose kink it found |
| C2 | one-sided above 1e-16, 1 - (1-a)(1-b), weight times wave (a) / centred (b) | a | a | a | a |
| C3 | `comparison_rel_width` = 0.01 in the static set-up, refused above 1 (a) / other (b) | b | a, but refuse 1 too | b: below 1 | refused from 1 on |
| C4 | a uniform of 0: `uniform_floor` = 2**-24 (a) / as ICON, documented (b) | a | a | a | a |
| C5 | `ICON_STOCH_PATTERN_HARD_LIMIT` = both fields 0 (a) / other (b) | a | a | a | a |
| C6 | gap table as above (a) / other (b) | a | a | a | a, spherical maps bitwise and a map of zeros handled (codex) |
| C7 | gradient tests as above: 3 x 3 modes, 4 cells, eps 1e-7, tolerances 1e-6; chain eps 1e-6, tolerances 1e-5, shipped derivative within 1e-3 of the largest; derivatives in the ramp above 1e-4 and more than 1e-4 off the hard form's (a) / other (b) | a | a | a | a |
| C8 | x64 off: test at ten times the measured difference rounded up to a power of ten (a) / document only (b); jit against eager 1e-6 | a | a | a | a |
| C9 | both fields "excluded" in the parameter spec; the scales are tuples, which it does not cover (a) / other (b) | a | a | a | a |
| C10 | kept from stage B, asked now: ValueErrors for wrong shapes and for `cnorm` other than 0 or 1; test settings 6371230 m, five time scales of 4320 s with a step of 360.000001 s, whole band at 100 km (a) / change (b) | a | a | a | a |
| C11 | flag "differentiable": true for init, step, synthesis; false for Box-Muller, packing, `PlmON`, `PlmIndex` (a) / other (b) | a | a | a | a |
| C12 | coefficients that are not finite show in the map (a) / are masked by a weight of 0 (b) | a | a | a | a |
| C13 | limits 1e-6 with x64, 1e-4 without (a) / other (b) | a | a | a | a |
| C14 | continuity test (steps of 1e-5 change the map by less than 0.003 of the wave, from -1e-6 to 1e-6 by less than 1e-5 of it, hard form more than 0.99); gaps exactly where a mode is in the ramp; a uniform of 0 gives the normals of 2**-24 (a) / other (b) | a | a | a | a, plus a slope test at the former kink (codex) |

Closing vote on details chosen while building: D1 to D3 in review round 1 (`review_C1_codex.out`, `review_C1_glm.out`), D4 and D5 in round 1 by GLM and in round 2 by codex (`review_C2_codex.out`), D6 in round 3 (`review_C3_codex.out`, `review_C3_glm.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | a floor must be 0 or, as float32, a normal number below 1; else ValueError (a) / other (b) | a | a | a | a |
| D2 | test settings: whole chain with variance 0.7, length 1e6 m (globe) or 2e5 m (box of 0.3 x 0.3 rad), time scale 3600 s, step 360 s, 20 modes, init and two steps, uniforms from numpy seed 3 without 0, largest derivative by each scale above 1e-4; slope test at real part 1.005e-16, imaginary part -1e-22 and 1e-22, equal within 1e-4; not finite: (NaN, NaN), (inf, NaN), (-inf, -1); normals below 5.8; jit: 12 modes, key 5 (a) / other (b) | a | a | a | a, plus the single-precision case (codex) |
| D3 | flags and notes of the JSON file (a) / other (b) | a | a | b: 264 pairs, not 464; "only 0" holds for the generator's numbers | b, both corrected before GLM saw them |
| D4 | OR written a + (1-a) b, literal `where` at width 0 (a) / other (b) | a | a | a | a |
| D5 | `stable_div` in the normalisation of the spectrum; tests at 8 Earth radii and 1.5 times the doubled side of the box, single against double precision within 1e-4 absolute; slopes of small weights within 1e-3 relative (a) / other (b) | a | a | a | a |
| D6 | names and numbers: scheme_key `atm.stochastic.IconStochPatternConfig`; test file, `port/smooth_gaps.py`; contract: conserves none, sign convention "a multiplier's deviation from 1"; small weights at real parts 1e-7, 1e-5, 3e-3, 7e-3 with imaginary part -1; finite derivatives at all pairs of 0, -0, 1e-30, 1e-16 and the next number above; run with one uniform of 0, all others 0.1, variance 0.7; continuity test with 2001 points from 0 to 0.02; box 0.7 to 1.0 rad north, 0 to 0.3 rad east (a) / other (b) | a | a | a | a |

Stage D, asked with review round 1 (E1 to E3 `D/review_D1_codex.out`, E4 to E8 `D/vote_E_codex.out`, job 11945397; GLM E1 to E8 `D/review_D1_glm_code.out`; E9 from GLM's review of the tests, `D/review_D1_glm_tests.out`, and `D/vote_E9_codex.out`, job 11945597; E10 from GLM's round 2, `D/review_D2_glm.out`, and `D/vote_E10_codex.out`, job 11945898):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | the test of long length scales also asserts a largest amplitude above 0.01, so that it does not compare zeros (0.17 on the globe, 0.024 in the box) (a) / other (b) | a | a | a | a |
| E2 | the Legendre functions stay stored per cell; docstring and pull request say how much memory that takes (a) / computed in the synthesis (b) | a | a | a | a |
| E3 | the docstring says that every process of a run needs the same uniforms (a) / other (b) | a | a | a | a |
| E4 | empty band: a map of 0 as in ICON (a) / ValueError (b) | a | a | a | a |
| E5 | a latitude of pi/2 in single precision: the present ValueError, documented (a) / argument cut to 1 (b) | a | a | a | a |
| E6 | `port/fresh_cases.py` with the ranges above, seed 20261224, as a tool, not banked, not in the test suite (a) / other (b) | a | a | a | a |
| E7 | the comment "the other six exclude every field" in `param_collector.py` is one short now: leave it, because several branches add a line there, and tell the coordinator (a) / change it (b) | a | a | a | a |
| E8 | test of the correlation of 1: time scale 1e9 s, step 1 s, mode counts 1 and 4, uniforms 0.3, three cells (a) / other (b) | a | a | a | a |
| E9 | test of the settings: a width of 1.5 refused and a floor of 2**-25 accepted, besides the values it had (a) / other (b) | a | a (its remark 5) | a | a |
| E10 | `in_band` raises a ValueError (a) / keeps an `assert`, which vanishes under `python -O` (b) | a | a (its remark in round 2) | a | a |

Repair after the audit, prompt `R/vote_F_body.md` (codex `R/vote_F_codex.out`, job 11946938; GLM `R/vote_F_glm.out`); F4: `R/vote_F4_body.md`, codex `R/vote_F4_codex.out`, job 11947024; GLM `R/vote_F4_glm.out`:

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | the test of long length scales runs with a mode count of 3: degrees 1 and 2, or 3 x 3 Fourier modes (a) / other (b) | a | a | a | a |
| F2 | settings that were in the reviewed code but that no vote had named in full (a) keep / (b) other. `test_icon_stoch_pattern_smooth.py`: step 360 s everywhere; four cells at 0.72, 0.80, 0.85, 0.97 rad north and 0.05, 0.11, 0.20, 0.26 rad east; ramp test: fifth mode at 0.5 of the ramp, left out (-1, -0.5), full (1, 0.5), (0.8, -0.6), (-0.6, 0.8); one mode in the tests of continuity, slope, small weights (one cell, south-west corner of the box) and coefficients that are not finite; 5 x 5 modes for the 25 pairs of small numbers, 3 x 3 in the run with one uniform of 0; uniforms 0, 2**-24, 2**-23, 0.3, 1 - 2**-24 with 0, 0.25, 0.7; refused widths -0.1, NaN, infinity, False, 1, 1.5 (1.5: E9) and floors -0.1, NaN, 1, 1 - 1e-12, 1e-50. `test_icon_stoch_pattern_oracle.py`: held calls: 2000, 1500, 1000, 800, 500 km, 21600, 14400, 10800, 7200, 4400 s, variances 0.3, 0.2, 0.2, 0.2, 0.1, 4 modes each, step 360 s, cells at -1, 0, 0.4, 1.5 and 0, 1, 2, -3 rad; correlation of 1: cells at -pi/2, 0, 1 and 0, 1, 2 rad; map before the first call 7 in both; places not given: 1000 and 800 km, 9000 and 7200 s, 0.3 and 0.2, 4 modes each; the wrong settings and the arguments of the Legendre functions that are refused; the numbers of the tests of the product and of the comparison's report. `fresh_cases.py`: member 0 to 49, 16 cells with seed 100 + number, areas with the south-west corner at 60 S to 40 N, 150 W to 100 E, 1 to 19 by 1 to 31 degrees | a | a | a | a |
| F3 | the program that counts 0 and 2**-24 in the generator, and its log, stay in the log directory; numbers and job here (a) / other (b) | a | a | a | a |
| F4 | as F2: the step of 360 s in every set-up of `test_icon_stoch_pattern_oracle.py` but those of the correlation of 1 and of the step interval; where a test names no scales, ICON's namelist defaults (1000 km, 3600 s, variance 1, 50 modes), in both files; 50 rounds of the fixed-point iteration that places a part inside its ramp (each shrinks the error by at least 100); jit against eager over the init, one step and the synthesis (a) keep / (b) other | a | a | a | a |

Merge test, prompt `G/vote_G_body.md` (codex `G/vote_G_codex.out`, job 11948141; GLM `G/vote_G_glm.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | the value `run_sequence` gives `sc` before its loop: None, a sequence that starts with a map ("syn") instead of "init" stops with a TypeError where the runner reads `sc` (a) / an empty dict, KeyError (b) / other (c) | a | a | a | a |
| G2 | the sha256 of `run_oracle.py` in `banked/manifest.txt`: stays that of the run that wrote the bank, the later change is told here (a) / the new one (b) / other (c) | a | a | a | a |

Not decisions (dictated by ICON, the brief or the coordinator's note): compiler, flags, pins, uniforms as inputs, `ntime` = 0, box as an input, exact quirks. The sign check of the layout was added at codex's request and reviewed by both in round 2. Asked only after the reviews of their stage: the points of C10
(stage B), one number of a stage C test (E1), its mode count (F1), and the test and probe settings listed under F2 and F4, which were in the reviewed code but named in full by no vote. UNASKED: none.

## Review record

Round 1, codex at 2d55b6524d (job 11942118): FIX. Settled: (1) banked message count included the runner's replay: fixed, rebanked; (2) T1 and the evidence said no literal without a kind exists: two exact `2.0`
do, corrected; (3) Q6: only the first value of a pair can poison, corrected; (4) Q8 mixed variance and standard deviation and left out the share of the spectrum kept, rewritten; (5) Q12 holds for Fourier modes only,
corrected; (6) the replay proves the stream but not the layout: a check of the signs of all first coefficients against ICON's normals was added; (7) the census counted mixed signs as negative: fixed (185 to 180,
347 to 346); (8) drifted line numbers corrected. GLM's copy of round 1 was withdrawn unsent.

Round 2 at 60e9c032bc, codex (job 11942150): FIX, three texts: the largest pattern difference of `-fdefault-real-8` alone is 1.9e-14, not 1.3e-14; Q8 for Fourier modes holds in the mean over the box, not at a point;
the sign check is a consistency check, not a proof of the layout. All three corrected. "No oracle or bank defect found."
Round 2, GLM: SHIP, on condition that :305 writes `gcoeff(m,n,jj)`: it does (`gcoeff(m,n,jj) = fzero(j)*EXP(...)`, and :308 reads `gcoeff(m,n,j)`), so Q10 stands. Its other remarks: `sigma` and `gcoeff` are zero outside a
scale's band because ICON sets the whole arrays to zero (:275-276, :282-283), not by chance, the same holds for `rcoeff`; `oracle_box` runs in a fresh process, so no message level is left over from another case; the
constants come from the real `mo_math_constants` and `mo_physical_constants`, not from stubs, and are banked as `const_*`; the cases of its UNCOVERED list are listed. No change of code needed.

Round 3 at aea74fdd56, texts only: GLM SHIP; codex (job 11942257) FIX: the Fourier part of Q8 holds over the full periodic domain, not over the box, and the factor given for the corner held for one mode only. Corrected.

Round 4 at b63d6ee493: codex (job 11942292) SHIP, GLM SHIP. After it, in stage A, only records changed (this line and the HANDOFF).

### Stage B

Round 1 at 42fa0a9834, codex (job 11942783): FIX. Settled: (1) a float32 length made the division by the radius single: divided in double now, test added; (2) the comparison wrote all orders of a degree into one place of `sigma`, so a wrong amplitude
could be overwritten: every mode is now compared by itself; (3) "bitwise" passes a NaN with other bits: said so; (4) a zero uniform does no harm where its normals are not used: said so; (5) types and shapes were converted before the
comparison: no longer; (6) the time step was an argument of both the set-up and the spectrum and could differ (GLM had said so in vote B2): it is stored in the set-up; (7) a carry with fewer patterns than the set-up was broadcast: ValueError;
(8) the mode list was built only to count modes: counted directly.
Round 1, GLM: FIX. No difference found in any term, order or kind. Settled: (1) the check of the lists rejected a mode count of 0 with one scale although ICON has a branch for it, and accepted zeros in used places: replaced (V2; the count of positive mode numbers, ICON's
third check, is no longer required); (2) time step given twice: as above; (3) x64 off gives single precision silently: vote B13 stands (a), the docstring now says it; (4) for extreme length scales the coefficients are not finite, not 0: measured and documented;
(5) the step's correlation is rounded to single after its exponential: said so; (6) an empty array counted as equal: refused.

Round 2, codex at a64857b2a4 (job 11943061): FIX. Settled: (1) float32 time scales gave a step interval of 3 where ICON's double division gives 2: settings and time step are Python doubles now, boundary case tested; (2) only the real coefficients
were checked for shape: both; (3) with x64 off JAX rounds double uniforms before the check of their type: the type is checked first; (4) T9 overstated the check of the lengths: corrected.
Round 2, GLM at 4d72e702df: SHIP. Remarks: a mode count of 0.9 gave an empty band with Fourier modes: refused (V10); no upper limit for the number of Fourier modes: stays, vote B10; three names or sentences in docstrings: corrected.
Round 3, codex at 4d72e702df (job 11943188): FIX, one sentence ("Not run at all: x64 off" although a test runs with it off): corrected; that a jitted caller with x64 off rounds doubles before the port can see them is now said in the docstring. "No further arithmetic mismatch against ICON for supported inputs."
Round 4 at 845206bfb2: codex (job 11943274) SHIP, GLM SHIP. After it, in stage B, only this record and the HANDOFF changed.

### Stage C

Round 1, codex at d86e233800 (job 11943950): FIX. Settled: (1) in single precision 1 - (1-a)(1-b) rounds a weight of 3e-10 to 0, which cuts a third of the slope at the corner of the box: written a + (1-a) b, test added; (2) the JSON note said 464 Box-Muller pairs, the bank
has 264: corrected; (3) a coefficient that is not finite makes the map NaN or infinite, not always NaN: corrected; (4) the hard form had been rewritten as total + where(keep, wave, 0), so rule T16 no longer described it: the literal form is back;
(5) the derivative of the spectrum by a length scale so long that its sum is below 1e-19 overflowed in single precision: `stable_div`, test added, and the plain quotient fails it (below); (6) `icon_box_muller` has a new required argument: no other caller
exists, the function is new on this branch (vote C4); (7) the ramp scale is the modulus but for 1e-32 under the root: said so.
Round 1, GLM at 7d34716809: SHIP. Settled: the largest gap is 8.4e-3 and is named first now; the step 2**-24 of ICON's generator is measured (above); the contract says what is static. Not changed: the test of long length scales does not ask for a
non-zero derivative, because the amplitude of the longest wave does not depend on the length scale there and all others are far below the tolerance; the test with x64 off sets it on again without asking for its former value, because the test module itself switches it on when it is loaded.
Round 2, codex at 74ab25b46b (job 11944469): FIX for two sentences ("I found no implementation bug"): the usual form of OR *can* round small weights to 0, it does not always; at 1.5 times the doubled box side the longest wave is not the only one left, the
others are negligible. Both corrected.
Round 3 at 54dd624dc8, texts only: codex (job 11944895) FIX, one sentence: the HANDOFF said "codex and GLM SHIP" for stage C before that was so; it now points to this record. "No implementation bug found." GLM: FIX for the same sentence, and it asked where the votes of codex on D4 and D5 come from: from round 2 (said in the table now).
Round 4 at 71367c0fdf, this record and the HANDOFF only: GLM SHIP; codex (job 11945109) FIX, one sentence: it named a file with the verdicts of round 4 that did not exist yet; the sentence is gone. "No code or test defect found."
Round 5 at 9cc53db1aa: codex (job 11945193) SHIP, GLM SHIP. After it, in stage C, only this line and the note on what was not asked (HANDOFF) changed.

### Stage D

Round 1, codex at 7f9fe7e44b (job 11945289): FIX. Settled in 1722d22915 and 3c8e3ef523: (1) an empty spherical band raised an error where ICON gives a map of 0: fixed, test added; (2) the comparison read `sigma` and `gcoeff` only at the modes of the band, and nothing had checked that they are 0
elsewhere, although this file said so: `in_band` checks it, all are 0; (3) the JSON note called all of ICON's consistency checks ValueErrors: corrected (vote V9); (4) pi/2 in single precision lies beyond the pole and is refused: documented (E5); (5) "at most 8.2e-38" is 8.211e-38: 8.3e-38 now; (6) the comment in
`param_collector.py`: E7. With its votes E4 to E8 it found: (7) a typed Earth radius in `fresh_cases.py`: ICON's own is read from the library now, all cases ran again; (8) only the Legendre functions refuse that latitude, not the Fourier branch: wording. "I found no additional term, kind, indexing, smoothing or derivative mismatch".
Round 1, GLM at 1722d22915, module: SHIP, "no numerical defect found". Its remarks: ICON's clipping of the band looked conditional in the excerpt it was given; the condition belongs to a message, :254 clips always, and `sph_short_capped` covers it; a mode count of 0 is refused with Fourier modes: the comment at `n_modes` says so now;
a single uniform without an axis raises IndexError instead of ValueError: left.
Round 1, GLM at 1722d22915, tests: FIX. (1) "the loop over wrong shapes passes `carry`, not `wrong`": not so, the line reads `synthesis(_setup(2)[1], basis, wrong, ...)`; (2) the test of the correlation of 1 has no fixture: its numbers are those of the compiled ICON (job 11945364), the docstring says so now; (3) no test asserts the gap
maxima quoted here: they are read off the stored table, which the test reproduces to 1e-6; left; (4) the derivative at long length scales is close to 0 there, so the test finds values that are not finite and errors above 1e-4, not smaller ones: intended (review round 1 of stage C), the accuracy of derivatives is tested in the whole chain;
(5) other values of the two fields were hardly tested: the test now also has a width of 1.5 (refused) and a floor of 2**-25 (accepted), the values GLM named (E9); (6) the test decides in double precision which modes are in the ramp: it passes, so no banked mode lies so close to the edge that this matters.

Round 2, codex at d5330bd3e3 (job 11945610): FIX for two sentences, "no new numerical defect or vacuous added test": (1) the HANDOFF spoke of a file with the final verdicts that does not exist yet; (2) ICON computes the Legendre functions for every map, not in every call. Two remarks: the numbers drawn but not used exist with
spherical harmonics only; "whole band" starts at a third of the dominant wave number. All four corrected.
Round 2, GLM at ed78473ad2: SHIP, "no BUG, no false sentence found"; it takes back its remark on the wrong shapes. Settled: `in_band` raises instead of asserting (E10); the shorter side of the box, the band of ICON's run with four modes and the names of the two changes not seen are given above. Left: the test of the empty band accepts a map
of -0 (ICON's and the port's are +0); the docstring of `icon_stoch_pattern_basis` asks for double precision, but coordinates in single precision are accepted away from the pole.
Round 3, codex at ed78473ad2 (job 11945703), the four sentences: SHIP, "no remaining bug or false statement".
Round 4 covers what changed after ed78473ad2: this record, the sentences named under GLM's round 2, and `in_band` with its test, at b9dc13f675: codex (job 11945907) SHIP, GLM SHIP, no findings.

### Stage E and repair

First audit at b9dc13f675: comparison, tests, rule checks, oracle and planted changes run again, "no defect in the port, the oracle, the bank or the tests"; not passed because of written records. Settled, without a change of code: (1) this file said that the smallest uniform in the bank is 2**-24: wrong, no log stood behind
it (GLM's review of the tests in round 1 of stage D had named this number too, and the answer above covers only the gap maxima); the smallest one ICON drew there is 707 * 2**-24 (job 11946301). 2**-24 is the step, and the generator does return it (job 11946440), so the default of `uniform_floor` stands; (2) two notes under Stage C said "since"
and "after it" without an end and were no longer true: they end with stage C now, and so do the last lines of the records of stages A to C; (3) the docstring counted 14 Fourier maps: there are 17 maps in 14 syntheses (job 11946298); (4) the mode count of the test of long length scales was in no vote: F1, and with it every other setting of the tests
and of `fresh_cases.py` found that no vote had named in full: F2 and F4.
Round 5 at 2e5601e79b, these changes only: GLM SHIP; codex (job 11947126) FIX for one statement: F2 said that its settings were in no vote, but E9 had named the width of 1.5; it says "named in full" now. "No implementation defect found." With it two sentences on what changed "after" a commit got an end (GLM's remark).
Round 6 covers this correction, in this file only, at 4bba754547: codex (job 11947448) SHIP, GLM SHIP, no findings. The second audit passed on that commit.

### Merge test

With this branch merged into main, `tests/test_no_undefined_names.py` failed (coordinator): line 111 of `run_oracle.py`, F821, undefined name `sc`. `run_sequence` read `sc["nstep"]` in its loop above the line that first assigns `sc`. No run was wrong: "init" is the first operation of every sequence and assigns it; the build without access to the module state (`plain`) neither assigns nor reads it. The test had not
been run on this branch; it fails on 4bba754547 too (job 11948021, `1 failed, 1 passed`). `sc` is None before the loop now (20cff7e2a9; votes G1, G2): `2 passed` (job 11948124), both test files of the scheme `43 passed` (job 11948125), oracle built again and the bank the same byte for byte (Evidence).
Round 7 covers this line and this record, at 5aa0210327: GLM SHIP; codex (job 11948215) FIX for one statement of this file: G1 said that every sequence without "init" first stops with a TypeError, but a step before the first map assigns `sc`, and `plain` never reads it. Both sentences say so now.
"The initialization cannot alter banked numbers or mask an existing error." Round 8 covers this correction, in this file only.

## HANDOFF

- Branch `feat/icon2-nwp_stoch_pattern_generator`, from origin/main 73fadbb1b3; trees `_icon2_nwp_stoch_pattern_generator_edit` and `_job`. No mutant tree.
- Stage A done (oracle, bank, controls; job 11943276 at 845206bfb2, `ORACLE_JOB_DONE`); stage B done (codex and GLM SHIP at 845206bfb2); stage C done: smooth default, tests, contract, parameter spec, JSON flags; jobs under Stage C, verdicts in its review record.
- Rerun the comparison: `run.sbatch <job tree> <commit> "XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python .physics-validator/icon_oracle/nwp_stoch_pattern_generator/port/compare_port.py
  .physics-validator/icon_oracle/nwp_stoch_pattern_generator/banked"` (20 s); `--mutant NAME`, `--no-libm`, `--no-ftz`, `--case NAME`. Gap table: the same flags, `port/smooth_gaps.py <banked> <out.json>`; as shipped: `port/smooth_gaps.py <banked>
  --shipped`, without the flags. The flush-mode gate needs the compiled library of an oracle job (`_icon2_build/nwp_stoch_pattern_generator/out/11942137/build/oracle/liboracle.so`) and `LD_LIBRARY_PATH=/burg/opt/gcc-10.2.0/lib64`.
- Rerun the oracle: `sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) <job tree>/scripts/cluster/icon_physics/build_run_stoch_pattern_oracle.sbatch` (about 1.5 minutes; it fails if a banked array moves).
- Stage D: review of the whole branch, record above; the verdicts on the final head and the number of the pull request go into `verdicts.txt` in the log directory. Settings outside the bank: `LD_LIBRARY_PATH=/burg/opt/gcc-10.2.0/lib64 python port/fresh_cases.py <liboracle.so> <new directory>`, then
  `compare_port.py <that directory> --no-ftz` with the flags above.
- The first audit (stage E) failed on written records only; they are repaired (review record), and the second audit passed. The one point of the merge test is settled (review record). Next: the coordinator merges. After a change of any Python file run `tests/test_no_undefined_names.py`. Do not index the normals with a gather (T17).

OPEN FOR COORDINATOR:
1. Q8: the realised variance is about 25 times smaller than the namelist's with spherical harmonics (whole spectrum kept), and with Fourier modes about 840 times smaller in the mean over the periodic domain; a user of the kernel has to know. The port keeps ICON's.
2. Q5, Q3 and Q6 are defects of ICON (write past an array; test of a variable never set; log of a uniform that can be 0, about one step in 27000 with the default 631 pairs per step: arithmetic, 631 / 2**24); worth a note to the ICON developers. The port has
   neither of the first two; the third is guarded at the default (vote C4).
3. Q7: the skip test drops modes by sign, probably not intended; ported as it is, smoothed at the default.
4. `param_collector.py`: "the other six exclude every field" is one short with this module (vote E7); other branches add lines there too.
