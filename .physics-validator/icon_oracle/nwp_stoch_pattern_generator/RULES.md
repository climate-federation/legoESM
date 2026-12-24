# ICON spectral stochastic pattern generator (mo_stoch_pattern_generator.f90) — ForTress rules (CLAUDE.md RULE 6)

State: STAGE A (compiled oracle, banked fixtures, controls, coverage). No JAX code yet. Wired nowhere.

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
| T8 | subnormal single-precision spectrum and coefficients (`sph_long_underflow`: 351 of 1215 x 2 parts, 165 coefficients exactly 0; `fou_one_pattern`: 136) and subnormal Legendre values near the poles (617) | gfortran does not flush | XLA's CPU client may flush subnormals to zero: stage B has to measure it |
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
- The gates can fail: see the bank gate above; and in the first run (job 11941978, 937ccd5781) the packing fixture was not seeded and every control reported it, `RESULT compare FAILED: 642 arrays of 18 cases
  equal, 3 differ`, `GATE FAILED: compare cov`, `ORACLE_JOB_FAILED`.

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

Not decisions (dictated by ICON, the brief or the coordinator's note): compiler, flags, pins, uniforms as inputs, `ntime` = 0, box as an input, exact quirks. The sign check of the layout was added at codex's request and reviewed by both in round 2. UNASKED: none.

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

Round 4 at b63d6ee493: codex (job 11942292) SHIP, GLM SHIP. After it only records changed (this line and the HANDOFF).

## HANDOFF

- Branch `feat/icon2-nwp_stoch_pattern_generator`, from origin/main 73fadbb1b3; trees `_icon2_nwp_stoch_pattern_generator_edit` and `_job`. No mutant tree.
- Stage A done: harness, bank, controls, coverage (jobs above), four review rounds (above). Harness and bank unchanged since 39bc4c2f9f, the commit of the last oracle job 11942137.
- Rerun the oracle: `sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) <job tree>/scripts/cluster/icon_physics/build_run_stoch_pattern_oracle.sbatch` (about 1.5 minutes; it fails if a banked array moves).
- Next, stage B: the hard port. Inputs: namelist values, box, latitudes and longitudes (static), uniforms (array). Carry: `rcoeff`, `ntime`. Watch T2 (two kinds of `phi`), T3 (complex products), T5 (order of
  sums), T8 (subnormal numbers: measure whether XLA flushes them), Q4 (length of the draw). glibc's single-precision `expf`, `cosf`, `sinf`, `logf` and double `exp` have to be swapped in for a bitwise comparison.
- Stage C: one branch on traced state (:464). Test helpers must be loaded under names of their own (brief, section 10, last item).
- Open votes: none.

OPEN FOR COORDINATOR:
1. Q8: the realised variance is about 25 times smaller than the namelist's with spherical harmonics (whole spectrum kept), and with Fourier modes about 840 times smaller in the mean over the periodic domain; a user of the kernel has to know. The hard form stays ICON's.
2. Q6: a uniform of exactly 0 can poison a run in ICON (about one step in 27000 with the default 631 pairs per step: arithmetic, 631 / 2**24). The port's uniforms are an input; whether the
   default form should guard against 0 is a decision for stage C.
3. Q5 and Q3 are defects of ICON (write past an array; test of a variable never set); worth a note to the ICON developers, not our port.
4. Q7: the skip test drops modes by sign, probably not intended; ported as it is.
