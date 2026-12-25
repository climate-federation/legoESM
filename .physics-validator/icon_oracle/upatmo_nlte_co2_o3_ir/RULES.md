# ICON non-LTE infrared cooling by CO2 and O3, near-infrared heating by CO2 - ForTress rules (CLAUDE.md RULE 6)

Status: **stages A, B and C done** (compiled oracle, banked fixtures, controls; JAX port, bitwise in its hard limit; smooth differentiable default with recorded gaps); adversarial review of the whole branch: "Stage D". Not wired to any model.

Said of the oracle builds, "bitwise" means equal bytes, without any condition.

Oracle: ICON release-2026.10-public `7de853356c`, one file, `src/upatmo/physics/mo_upatmo_phy_nlte.f90` (2369 lines, sha256
`15be7e83...83597c7a`), compiled whole with gfortran 10.2.0 `-O0 -ffp-contract=off`. It uses only `mo_kind`,
`mo_physical_constants` and `mo_math_constants`, all three ICON's own, so there is no stub.

What the scheme does. The vertical coordinate is `x = ln(1000 hPa / p)`. Two independent parts are added:

- **Far infrared** (CO2 at 15 um, O3 at 9.6 um), only in columns whose top level has `x >= 9.25` (p <= 9.6 Pa). Between x = 9.25 and 12.5 a matrix
  of tabulated coefficients (four CO2 amounts, interpolated in the CO2 column between two levels) multiplies the Planck
  exponentials of nine levels; from 12.5 to 16.5 a recurrence formula with the quantum survival probability; above 16.5 cooling to
  space. The result fades in between x = 9.25 and 10.57, and the routine returns `sclrlw = 1 - weight`, by which ICON multiplies the
  heating rate of its standard long-wave scheme.
- **Near infrared**: solar heating by CO2 between x = 2 and 14 in sunlit columns, a table in the slant CO2 column; fades in between x = 2.75 and 3.5.
  ICON adds it to the standard short-wave heating and leaves open whether that contains it already ("TODO", :1995). **A model whose short-wave scheme has the
  CO2 near-infrared bands would count this heating twice.** The far-infrared part has the factor `sclrlw` against that, the near-infrared part has nothing.

In ICON the scheme is part of the upper-atmosphere physics, off by default (`mo_nwp_phy_nml.f90:284-285`), and called only from
`mo_nwp_upatmo_interface.f90:694`.

## Scope (vote X1 of the third batch: all 12 routines; `docs/icon_port/schemes/upatmo_nlte_co2_o3_ir.json`)

| routine | line | decision |
|---|---|---|
| `nlte_std_co2` | 287 | port: tables, taken from the compiled arrays (`banked/tables.npz`), never retyped |
| `nlte_set_co2_pre` | 1240 | port: tables derived from the first ones |
| `nlte_set_co2` | 1328 | port: CO2 on the scheme's grid, matrix coefficients `amat`, `bmat`, recurrence coefficients `al` of one column |
| `nlte_matrix` | 1487 | port |
| `nlte_recurrence` | 1565 | port |
| `nlte_escape` | 1665 | port |
| `nlte_heating` | 1737 | port: entry point. The lists of sunlit columns become a day/night mask; `opt_loffline` stays a setting |
| `nlte_nir` | 2040 | port |
| `intp_spl` | 2125 | port |
| `intp_lin` | 2222 | port |
| `intp_coeffs`, `intp_with_coeffs` | 2286, 2343 | port |

Plain inputs of the port (coordinator note): pressure, temperature, volume mixing ratios of CO2, O3, O2, O, N2, the CO2 column above each level
[molecules/cm2], molar mass and heat capacity of air, cosine of the solar zenith angle. ICON makes them in
`mo_upatmo_phy_diag.f90` (not part of this scheme); by default the gases come from a file, `upatmo_gases_chemheat.nc`.

RULE 4 search (edit tree at `73fadbb1b3`): `grep -rniE "nlte|non.?lte|fomichev|curtis|cool(ing)?.to.space|upatmo|mesospher" packages src tests scripts
.physics-validator docs --include=*.py --include=*.md --include=*.json --include=*.f90` finds no code of this kind; its six hits in `packages` are the word
"mesosphere" (methane oxidation, clear-sky constants, the relaxation time of an idealised case). `grep -rnE "def .*(cubic_spline|natural_spline|spline|interp1d|
linear_interp|interp_lin|piecewise)" packages src --include=*.py` finds no spline and no linear interpolation with ICON's end and tie rules. Reusable for the port:
`constants.N_A_icon` (= ICON's `avo`), the molar mass 44.011 of CO2 in the table of `constants.py`, the smooth helpers of `core/smooth.py`.

## Harness

| file | role |
|---|---|
| `oracle_wrapper.f90` | BIND(C) entries, one per routine; no arithmetic |
| `fixtures.py` | the inputs of the 22 cases (numpy only) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `r8`, `literals`, `undefined`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_nlte_oracle.sbatch` | builds and runs everything (about 2 minutes); ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | 22 `<case>.npz` (`in_*`, `out_*`), `manifest.txt`, `census.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt`, `r8.txt`, `undefined.txt` |

| build | what | result against `oracle` |
|---|---|---|
| `oracle` | `-O0 -ffp-contract=off`; ICON's file with line 58 changed from `PRIVATE` to `PUBLIC` (8 of the 12 routines and all tables are private) | writes the fixtures |
| `vrb` | ICON's file byte for byte; only its public routines can be called (`nlte_std_co2`, `nlte_set_co2_pre`, `nlte_set_co2`, `nlte_heating`) | the 12 `nlte_heating` cases bitwise (209 arrays); they run all other routines too, `intp_spl` and `nlte_nir` included |
| `r8w` | everything except the scheme's file with `-fdefault-real-8` | the library file is identical, so the results are: the harness holds no default-real number |
| `r8` | everything with `-fdefault-real-8` | **differs**, see H1 |
| `cov`, `chk` | `--coverage`; `-fcheck=all -finit-real=snan -finit-integer=-2147483648` | bitwise (330 arrays); no out-of-bounds read, and no result changes when local variables start as NaN |

- **H1 tables in single precision.** Nearly all table values are written without a kind (`2.699726e+11`) and stored in `REAL(wp)`: gfortran rounds them to
  single precision first. None of ICON's own build settings promotes them (`grep -rnE "default-real|freal-4|-r8|real-size|-s real64" config configure`: no hit), so
  single precision is what ICON computes with, and what the port must hold (coordinator note). Of the values, 2404 are another number in double precision. Proof that
  the literals are the whole difference between `oracle` and `r8`: for 25 tables (4733 values) and 5 scalars the literals of the Fortran text, rounded to single precision (glibc's
  `strtof`), are the compiled values of `oracle` bit for bit, and rounded to double precision those of `r8`; and the routines that read no such table (`intp_*`, `nlte_recurrence`,
  `nlte_escape`) are bitwise in both builds. The heating rates move by up to 4.1e-8, `sclrlw` by 2.3e-7 (`xonefir = 10.57`), relative to the largest value of the case.
- **H2 layouts.** `nlte_heating` runs tight (jcs = 1, jce = kbdim) and padded (jcs = 3, two columns after jce, NaN input); same columns bitwise, and the padding holds ICON's
  initial 0 and 1.
- **H3 prefill.** Every output starts as NaN (the index of `intp_coeffs` as -99), except the INOUT heating rate of `nlte_nir`. `nlte_set_co2_pre` leaves 92 entries of `refcol` and 20 each of `co2inta`, `co2intb` unset (the skipped pairs i <= 5, j = 2; and
  `refcol` where both levels are the same). They are NaN in `tables.npz`, checked place by place; outside `heat_probe`, whose NaN come from its
  own inputs (`nan:prmu0` and `control` have none), no result is NaN, so no banked call uses them. In `nlte_nir` levels outside 2 <= x <= 14 keep the value that comes in (its caller passes 0); the case `nir` passes random numbers.
- **H4** `nlte_set_co2`, `nlte_nir` can pass the CO2 profile through optional arguments or module arrays; both ways give the same bytes. The module
  arrays are NaN before every direct call of `nlte_set_co2` (not before the calls inside `nlte_heating`, which passes them on as arguments). The two table routines are called twice; the second call returns at once (gcov: both arms of `IF (...) RETURN` taken).
- **H5** `1 - max(min((x - 9.25)/(xonefir - 9.25), 1), 0)` with `x = log(100000/p)` computed in Python equals ICON's `sclrlw` bit for bit in every `nlte_heating` case except `heat_offline`, where ICON leaves it at 1.
  Between x = 9.25 and 10.57 (485 levels) this shows that Python's x is ICON's; elsewhere the output does not show x, and the census rests on both calling glibc's `log` with the same argument.

## Fixtures (synthetic, no data file; 1.0 MB)

`heat_*` in ICON order, level index 0 = model top; the other cases bottom up. Columns: temperature through nine knots (288 K at the ground, 215 K, 268 K at the
stratopause, 175 K at x = 12.5, 900 K at the top, each with a normal random part of 7 K standard deviation) plus a wave of up to 6 K; CO2 200 to 700 ppm, falling off above x = 14; an ozone layer at x = 5 and
a second one at 13.2; atomic oxygen growing towards the top; molar mass and heat capacity from the mixture; the CO2 column summed from the top as in `mo_upatmo_phy_diag.f90:542-561`.

| case | size | purpose |
|---|---|---|
| `tables` | 42 arrays, 10 constants | all module arrays after ICON's two initialisation calls |
| `intp_lin`, `intp_coeffs` | 300 calls | argument at every node, one unit in the last place below and above it, between the nodes and beyond both ends; for `intp_lin` the two optional end values in all four combinations |
| `intp_spl` | 510 calls | the same on four points, extrapolation included |
| `set_co2` | 32 columns x 60 | uniform and falling CO2 of 100 to 3000 ppm, the four tabulated amounts to rounding (relative 3.6e-16, none exactly: `banked/census.txt`); tops at x = 6 to 21, at 16.5 and one unit beside it; CO2 columns times 0.001 to 30 |
| `matrix`, `recurrence` | 24 | profiles on the scheme's own grids, coefficients from ICON's `nlte_set_co2` |
| `escape` | 24 x 12 | above x = 16.5 |
| `nir` | 24 x 60 | cosine of the zenith angle 1 to 1e-12, 0, -0.3 (the routine itself does not test it); random incoming heating rate |
| `nir_bands` | 2 x 60 | like `nir`; one level at x = 1.995 and one at 14.005 (added in stage C, vote C7) |
| `heat_bands` | 7 x 60 | one level, the model top or the cosine inside each smoothing band of the port's default: x = 9.2566, 10.566, 2.75375, 3.49775, 14.005; top at 16.495; cosine 5e-4 (the others 0.6) (vote C7) |
| `heat_deep` | 20 x 90 | tops at x = 17 to 21 (about 125 to 160 km): every regime in one column; day, night, cosine 0, -0, +-1e-9 |
| `heat_tops` | 42 x 48 | one column per model top: at each of the 8 thresholds, one unit in the last place beside it, and between |
| `heat_nodes` | 10 x 72 | a level on every node of the grids from x = 2 up (bit for bit); all thresholds missed by one unit; `x = xonefir`; one level in the matrix range |
| `heat_gas` | 14 x 60 | CO2 100 to 3000 ppm; no O3 or O2 where the scheme does not use them; no atomic oxygen; CO2 column times 0.001 and 100; isothermal; mesopause at 110 K; 1500 K above |
| `heat_dark` | 3 x 40 | no sunlit column: early return |
| `heat_call_icon`, `_list`, `_count`, `heat_offline` | 8 x 40 | the optional arguments: as ICON's interface passes them; list alone, in descending order; count alone; offline mode |
| `heat_call_other` | 8 x 40 | a list that contradicts the cosine: columns 3 (cosine -0.4), 1 (0) and 7, a fourth entry beyond the count, four sunlit columns not listed. The job checks that exactly the listed columns get the near-infrared part |
| `heat_probe` | 13 x 60 | O3, O2 or N2 zero, NaN in one level of one input, NaN zenith angle: what ICON's arithmetic gives where it is defined. For the hard limit only |

Which side of each threshold the levels and the column tops of the `nlte_heating` cases fall on is counted in `banked/census.txt`; the job fails if one side has none, and checks first
that `heat_deep` alone would fail. Table ranges in `set_co2`: 560 pairs of levels below the smallest tabulated column, 2145 inside, 591 above; 42, 378 and 28 levels for the CO2
amount; the eight spline pairs are used below, above and in all three intervals. In `nir` (24 columns times 49 nodes): 65, 1095 and 16 slant columns below, inside and above the table.

### Inputs ICON does not handle (not banked)

The `chk` build stops in all three (`banked/undefined.txt`); the ordinary build goes on with an index left over from the previous column, or reads outside an array.

| input | what happens |
|---|---|
| no level with 9.25 <= x <= 12.5 below a top above 12.5 | `jexm` is set only inside the loop (:1915) and read after it (:1922, :1928) |
| no level with 12.5 < x <= 16.5 below a top above 16.5 | the same with `jexrf` (:1952, :1959, :1965) |
| zero CO2 around x >= 9.25 | log(0), then NaN as the argument of `intp_lin`: `MAXLOC` finds nothing and `yn(0)` is read (:2261-2262) |

Both gaps need levels more than three scale heights (about 20 km) apart. A NaN pressure ends the same way or switches a whole part off, depending on the level; not banked either.
What the port does in these cases was voted in stage B (B4, B5, B16).

## Translation rules (pattern, guard, emission)

Read off the Fortran in stage A; how each was applied and verified: "Audit of the rules" under stage B. "Static" = does not depend on traced model state.

| id | ICON pattern | guard | JAX emission |
|---|---|---|---|
| N1 | `REAL(wp)` tables and `PARAMETER`s with literals without a kind (:80-285, :294-1220; also `logco2coltop` :1343, `35.` :2075) | static | the values of `banked/tables.npz`; scalars as float32 widened to float64 |
| N2 | `nir_refcol*avo/amco2`, `nir_heat/86400/co2o360` (:1120, :1227), `co2col150 = fac1*co2col360` (:1253-1255), logarithms of :1267-1310 | static | taken as compiled; recomputing them needs glibc's `log` |
| N3 | sign test over the four tables (:1274, :1295, :1390, :1414) | static: 118 of the 121 `a` pairs and 116 of the 121 `b` pairs have one sign in all four tables, 3 (i = 4-6, j = 5) and 5 (i = 10-14, j = 5) do not | constant masks: `+-exp(linear in log)` or spline of the value itself |
| N4 | `IF (i<=5 .AND. j==2) CYCLE`, `IF (imj<=1) imj=1` (:1380, :1384) | static | zero coefficient; index table |
| N5 | extra level: if the top is below x = 16.5, the column profile gets the point (16.5, `logco2coltop`), the mixing ratio does not (:1350-1369) | traced top pressure | fixed size: one more slot, used or a copy of the end; jumps when the top crosses 16.5 |
| N6 | `intp_lin`: ends clamped; inside, `k = MAXLOC(d,1,d<0)` = first node **above** x; `yn(k) + (yn(k)-yn(k-1))/(xn(k)-xn(k-1))*(x-xn(k))` (:2241-2263) | nodes strictly increasing | at an inner node x = xn(m) the interval above it is used (k = m+1), so the result is `yn(m)` only up to rounding; keep the order: divide, then multiply. `below`, `above` replace the clamped values strictly outside the ends; the scheme never passes them |
| N7 | `intp_coeffs`, `intp_with_coeffs`: at and beyond both ends the end value itself (`k = 0`, `f = 0`, not used); inside, first node **at or above** x; `(yn(k)-yn(k-1))*((x-xn(k))/(xn(k)-xn(k-1))) + yn(k)` (:2302-2319, :2359-2365) | same | another tie rule and another order of operations than N6: do not merge the two |
| N8 | natural cubic spline on four points, end intervals extended (:2143-2196); `h2**2`, `g**2` | static nodes for N3 | same loops unrolled; squares are products (the object calls only `exp` and `log`, no `pow`) |
| N9 | Planck exponent `EXP((1/T)*aku)` in `nlte_matrix` (:1516-1528), `EXP(aku/T)` in the other two (:1612, :1721) | T > 0 | keep both forms |
| N10 | matrix sum j = 1..9 from the left, `(amat(i,j) + bmat(i,j)*su(is))*su(js)` with `is = 37 + i`, `js = is + ig(j)`: here the offsets are **not** clipped, unlike `imj` of N4; O3 only for x <= 10.5; its exponential set to 0 from x = 11.25 up (:1532-1558) | static indices | ordered sum, no `einsum` |
| N11 | recurrence i = 2..17, state `h1`; `h = h2*co2*(1-lambda)/am*const` (:1641-1650); escape: `const/am*co2*(1-lambda)*(flux-s)` (:1724) | static length | `lax.scan` or unrolled; different order of the factors in the two routines |
| N12 | atomic oxygen as `log(o+1)`, back by `exp(.)-1` (:1851, :1858, :1938) | o may be 0 | same; rounding noise of 1e-16 in place of tiny values |
| N13 | level loops with `EXIT` and the index ranges `jsxm:jexm`, `jsxrf:jexrf`, `jsxes:klev` (:1881-1976) | pressure decreasing upwards, at least one level per crossed range (see "Inputs ICON does not handle") | choose per level by `x <= 12.5`, `x <= 16.5` |
| N14 | near infrared: heating on the 49 nodes, top two nodes times .667 and .333; `hnir` is INOUT and written only for 2 <= x <= 14, both ends included (:2078-2100); `nlte_heating` passes 0 (:2005) | traced pressure | mask `2 <= x <= 14`; in the full scheme the heating jumps to 0 above x = 14 |
| N15 | sunlit columns (:1798-1822, :2000-2022): a list that is passed is used as it is, whatever the cosine says, up to `opt_nsunlit` or its size; without a list ICON takes `prmu0 > 0` | ICON's interface makes its list with the same test (`mo_nwp_upatmo_interface.f90:600`) | mask: from the cosine, or passed in. A count without a list is overwritten (case `heat_call_count`) |
| N16 | arrays reversed to bottom-up and back (:1835, :1842-1850, :1985-1988, :2022) | - | flip once at entry and exit |

MIN/MAX (`banked/minmax_sites.txt`, 4 sites, all in `nlte_heating`), as compiled: `MIN(ratio, 1)` gives 1 for a NaN ratio, `MAX(0, v)`, compiled in this order, passes v on. Both belong to the two
fade-in weights; a NaN ratio needs a NaN pressure, which is not banked: read off the object code only.

### Switches on traced state (what became of them: stage C)

Weights of the two parts (`sclfir`: ends at x = 9.25 and 10.57; `sclnir`: 2.75 and 3.5; kinks). Regime changes at x = 12.5 and 16.5 (formula changes). End of the near infrared at x = 14 (value jumps).
Day/night at cosine 0: the slant factor is 35 there, so the heating jumps. The extra CO2 level when the model top crosses x = 16.5 (value jumps). Node picks and clamped ends of all interpolations
(continuous, slope jumps): in pressure for the profiles, in the CO2 column for `amat`, `bmat`, `al` and the near-infrared table. The tests "top level at or above 9.25 / 2" (:1875, :2009) change nothing,
the weight is 0 there. Static: the sign test, the index tables, the optional arguments.

## UNCOVERED

`banked/uncovered.txt` has 95 entries: 2 of the 421 executable lines and 93 of the 480 branch outcomes. The two lines are the splines for a pair whose two levels coincide (:1408, :1432). No fixture can reach them: with ICON's tables every such pair has one sign (N3).
Of the branches five belong to the scheme's own conditions: those two (:1405, :1429); a level loop that ends without `EXIT` (:1881, :2310), impossible after the test before it; and `IF (k==1) k=2` (:2314), which would
need x <= the first node, tested before. The rest are gfortran's own (failed allocations, array temporaries, size checks).
Not tested by the bank: the three kinds of input ICON does not handle; ICON's optimised builds (`-O2`, fused multiply-add).

## Votes

Claude / GLM / codex (first check: prompts `scope2/upatmo_nlte_co2_o3_ir/reviewA_*`, codex job 11942091). Scope and table precision were decided before (vote X1, coordinator note).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| A1 the 8 private routines and the tables: ICON's file with `PRIVATE` changed to `PUBLIC`, and a build of the unchanged file as control (A); public routines only (B); copy the routines (C) | A | A | A | A |
| A2 default-real control: the three gates of H1 (`r8w` bitwise; `r8` moves exactly the cases that read tables; literals) (A); first gate only (B) | A | A | A | A |
| A3 inputs ICON does not handle: not banked, shown by the bounds check, the port's answer voted in stage B (A); bank what -O0 returns (B); only mention (C) | A | A | A | A |
| A4 zero gases and single NaNs as `heat_probe`, for the hard limit only (A); leave out (B) | A | A | A | A |
| A5 fixtures of the first version (A) or changed (B). codex's changes: true one-unit neighbours of every interpolation node; a sunlit list that contradicts the cosine; an incoming heating rate in `nir`. GLM's reason did not hold (below) | B | B | B | B, all three made |
| A6 `nlte_nir` also with cosine 0 and -0.3 (A); positive only (B) | A | A | A | A |
| A7 keep the case of a count without a list (A) | A | A | A | A |
| A8 the two table routines are "port", values from the compiled arrays (A); "not applicable" (B); recompute with the port's logarithm (C) | A | A | A | A |
| A9 names of directory, script and cases (A) | A | A | A | A |

## Checks of the harness

First check, `e7dba087bc`: codex (job 11942091) **FIX**, GLM (two requests, `reviewA_glm.out`, `reviewA2_glm.out`) **FIX**.

| finding | answer |
|---|---|
| codex 1 (BUG) N6: at a node the result is the value of that node, not of the one above | true, text corrected |
| codex 2 (BUG) N14: `hnir` is INOUT and untouched outside 2 to 14; only the prefill 0 was banked | true, text corrected, `nir` now has a random incoming rate |
| codex 3 (BUG) N15: every list agreed with the cosine, a port that ignores the list would pass | true, new case `heat_call_other` with a check |
| codex 4 (BUG) inner nodes had neighbours at 1e-13, not one unit away | true, `np.nextafter` at every node |
| codex 5 (BUG) N10 lost the offsets `is`, `js` | true, text corrected |
| codex 6, GLM 4 (RISK) "exactly the four tabulated amounts" | true: off by up to 3.6e-16 (relative), never exact; text corrected, the job prints the number. Exact ties of `intp_lin` are in its own case |
| codex 7 (RISK) `nlte_set_co2` without optional arguments could return the arrays of the call before | the arrays are now NaN before every call |
| codex 8 (RISK) the control "the comparison can fail" accepted a crash | true, it now needs the line that counts the differing arrays |
| codex 9 (RISK) unset table entries were counted, not located; "proves" too strong | true, checked place by place; wording |
| codex 10 (NIT) job 11942086 not recorded | the table below lists all jobs that count |
| GLM 1 (BUG) `xonefir` should be the single-precision 10.57 | does not hold: `THRESHOLDS` has `float(np.float32(10.57))` and the job compares it with the compiled constant; the pasted text lacked these lines |
| GLM 2 (BUG) files missing from the pasted text | the program and the wrapper were in the second request; the head of `fixtures.py` was cut by mistake |
| GLM 3 (RISK) are the lists shifted in the padded layout | they are (`run_heating`), and all list cases run padded |
| GLM 5 (RISK) the NaN behaviour of MIN/MAX is not in the bank | true, said above |
| GLM 6 (NIT) is N2 read at all | yes: with N2 zero 16 levels are NaN (`heat_probe`) |
| GLM 7, 8, 9 (NIT) 2 lines against 95 entries; 1176 slant columns; which routines are public | said above |
| GLM 10 (RISK) `intp_lin` with both optional arguments called by position | keywords now; ICON's order is `below, above` |
| GLM 11 (RISK) an index left unset by `intp_coeffs` would go unnoticed | now refused |
| GLM 12 (RISK) a 0 inside the used part of a list | now refused |
| GLM 13 (RISK) the census computes x itself | shown equal to ICON's bit for bit where the output depends on x alone (H5) |
| GLM 14 (NIT) "the second call returns at once" is not shown | gcov counts both arms of the two `RETURN` tests (H4) |
| GLM 15 to 17 (NIT) `r8` needs a replay; `replay heat` needs all cases; line numbers in the program | the first said in the docstring; the others fail loudly, kept |

Second check, `d76e7d0cbe`: GLM (`reviewA3_glm.out`) **SHIP**, codex (job 11942173) **FIX**; both found the votes recorded as given and the new cases sound.

| finding | answer |
|---|---|
| codex 1 (BUG) H5 claimed ICON's x everywhere; `sclrlw` is constant outside 9.25 to 10.57 | true, H5 says where it holds and what the rest relies on |
| codex 2 (BUG) N7 left out `k = 0`, `f = 0` at and beyond the ends | true, added |
| codex 3 (RISK) "4e-16, never exact" had no record | the job prints it now (3.6e-16 relative, 0 of 120 values exact) |
| codex 4 (RISK) the control accepted any non-zero exit after the expected line | exit status 1 is required |
| codex 5 (NIT) H3, H4: the prefill does not cover the calls inside `nlte_heating`, nor INOUT and integer arguments | true, said there |
| codex 6, GLM 3 (NIT) HANDOFF not up to date | brought up to date |
| GLM 1, 2 (NIT) H5: `heat_offline` is an exception; "heated" for the near-infrared part | true, said there |
| GLM 4 (NIT) the answers to GLM 1 and 11 cite lines it was not shown | `fixtures.py`: `"xonefir": float(np.float32(10.57))`, compared in `check` with the compiled constant; `run_case`: `np.full(m, -99, np.int32)`, refused if still there |

Third check, of the difference, `8cd3f53a39`: codex (job 11942303) **FIX**: all other findings settled, no gate broken.

| finding | answer |
|---|---|
| codex 1 (RISK) the printed distance to the basis amounts used amounts typed into the program, also for the `r8` build, and rounded the quotient first | true: `abs(co2x - b)/b` with the build's own `co2bas`; 3.6e-16, and 4.7e-8 in the `r8` build, whose table holds other numbers |
| codex 2 (NIT) HANDOFF: `intp_coeffs` and `intp_with_coeffs` share a case | true, said there |

## Jobs of stage A

| job | commit | decisive lines |
|---|---|---|
| 11942159 | `938f5d4816` | wrote the bank: `RESULT fixtures 20 cases written`; `compare fix_oracle vs fix_vrb: BITWISE (11 cases, 191 arrays)`; `fix_r8w`, `fix_cov`, `fix_chk`: `BITWISE (20 cases, 304 arrays)`; `RESULT r8: intp_lin, intp_spl, intp_coeffs, recurrence, escape BITWISE, all other cases move with their tables: yes`; `RESULT literals: 25 tables and 5 scalars, single and double: BITWISE (4733 table values)`; `RESULT control: ... 61 arrays differ (20 cases, 304 arrays)`; `ORACLE_JOB_DONE` |
| 11942168 | `d76e7d0cbe` | the bank reproduces from its own inputs and from the generator: `compare .../banked vs .../replay_banked: BITWISE (20 cases, 304 arrays)`; `banked coverage.txt`, `uncovered.txt`, `minmax_sites.txt`, `undefined.txt`: `identical` |
| 11942235 | `084430727d` | the same after the second check, all gates; `ORACLE_JOB_DONE` |
| 11942314 | `dec96eaee2` | the same after the third check, all gates; `set_co2: the four uniform CO2 profiles are the basis amounts to 3.6e-16 (relative), 0 of 120 values exactly`; `ORACLE_JOB_DONE`. `census.txt` and `manifest.txt` are from this job, the `.npz` files are the same bytes |

Earlier banks (jobs 11942060, 11942086) had 19 cases and are replaced. Job 11942146 stopped at a gate (constants asked from the `vrb` library, which cannot show them).

## Stage B: the hard-form port

Module `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_upatmo_nlte.py`, tables `radiation/data/icon_upatmo_nlte.npz` + `.json` (28 kB, 25 arrays of the
compiled module, copied by `port/extract_tables.py`), comparison `port/compare_port.py`, test `tests/atmosphere/test_icon_upatmo_nlte_oracle.py`. No model code imports the module; the parameter collector
reads its record, which has no trainable field.

"Bitwise" for the port means: at the hard limit, in fp64, with `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'` and with glibc's `exp` and `log` in place of XLA's (two hooks in the
module), every value has ICON's bytes; a NaN counts as equal to a NaN (vote B10; among the results only `heat_probe` has NaN, among the tables the entries ICON leaves unset). Under these conditions all 22 cases are bitwise:
77 arrays, 37 of them tables and constants the port holds, 40 results of routines (20 cases and 74 arrays before stage C added two). The hard limit of the module as shipped, with
XLA's own `exp` and `log` and default flags, differs by at most 2.4e-15 of the largest value of an array (`escape`; `heat_*`: 1.8e-15).

Search before building (RULE 4), edit tree at `0a2f213691`: `grep -rnE "def (_?interp|_?lerp|.*interp1|.*linear_interp|.*interp_lin|.*piecewise|.*spline|.*regrid_vert)" packages src --include=*.py`
finds forcing, ocean, sea-ice and LES helpers, none with ICON's rules at the nodes. `jnp.interp` is the same function as `intp_lin` but starts from the lower node: planted into the port it is
not bitwise (control "intp_lin: jnp.interp"). Reused: `icon_switches.fmin_gf10`, `fmax_gf10`, `constants.p_ref` (100000 Pa), the glibc hook of the AES graupel comparison.

### Audit of the rules

Evidence: the case that would show a mistake, and the planted fault (control) it noticed. Known failure conditions: none beyond "Inputs ICON does not handle", except where said.

| rule | port | evidence |
|---|---|---|
| N1, N2 | the compiled arrays; `10.57` and `31.725366` as `float(np.float32(.))`; literals with `_wp` or exact in single precision (grids, `co2bas` is in the file, 35.) as they are | `tables`: 37 arrays and numbers; faults: both numbers in double precision |
| N3 | signs from `a150` ... `b720` of the file; pairs with one sign: `+-exp(intp_lin(ln))`, the 8 others: spline of the value. The spline is evaluated for all pairs and selected | `set_co2`; fault: differing signs taken as minus |
| N4 | index table `_OTHER`; the 5 unused pairs masked to 0 and given harmless nodes (their entries are NaN in ICON's arrays) | `set_co2`; fault: clipped one level too high |
| N5 | one more slot in every column: (16.5, `logco2coltop`) if the top is below 16.5, otherwise a point above the top with the top's value, which changes nothing (slope 0) | `set_co2` with tops at 16.5 and one unit beside it; fault: also for a top at 16.5 |
| N6 | `intp_lin`; first node above x by counting `xn <= x`; `below`, `above` as in ICON (vote B8) | `intp_lin`; faults: tie rule, order of operations, `jnp.interp` |
| N7 | `intp_coeffs` with a 0-based index, 0 = not used (vote B9), `intp_with_coeffs` | `intp_coeffs`; faults: tie rule, anchor at the lower node |
| N8 | `intp_spl`, loops unrolled for any number of points | `intp_spl` (4 points only, as in ICON); fault: tie rule |
| N9 | `exp((1/T) * c)` in the matrix formula, `exp(c / T)` in the two others | `matrix`; faults: division instead, for CO2 and for O3 |
| N10 | both sums term by term from the left. ICON's `so3(46:) = 0` (:1532) is left out (vote B14): the five O3 coefficients that reach these levels are 0 in ICON's table; the comparison stops if they are not | `matrix`; the fault "0 one level higher" was noticed by no case (job 11942486), which led to this |
| N11 | `lax.scan` over 16 steps; the two orders of the factors kept | `recurrence`, `escape`; fault: order of the escape formula in the recurrence |
| N12 | `log(o + 1)`, `exp(.) - 1` | `heat_*`; fault: `log1p` |
| N13 | per level: x < 9.25, <= 12.5, <= 16.5, above. At x = 12.5 both neighbouring formulas give the same bytes (the recurrence starts from the matrix value), so `<=` or `<` there cannot be told apart | `heat_nodes`; fault: x = 16.5 by the escape formula |
| N14 | mask 2 <= x <= 14, `hnir` kept outside; the lower end is not tested as equality in `nir` and has weight 0 in the full scheme | `nir`, `heat_nodes`; faults: x = 14 excluded, the two factors swapped |
| N15 | mask `sunlit`, default cosine > 0 (vote B6). A column that ICON's list names twice would be heated twice there; a mask cannot say that, and ICON's interface never does it (vote B15) | `heat_call_*`; fault: cosine only |
| N16 | flipped once at entry and exit | all `heat_*` cases |
| N17 | MIN, MAX of the fade-in weights in the compiled operand order: `MIN(ratio, 1)`, then `MAX(0, .)` | `heat_*`; the NaN behaviour is read off the object code |
| N18 | ICON's test "column top at x >= 9.25" (:1875) is kept: without it a column that ends lower would divide 0 by its heat capacity, NaN if that is NaN or 0 (codex, check B1). The test "top at x >= 2" (:2009) is not in the port: all levels are outside 2 to 14 there and get 0 | 27 columns of the bank with a top below 9.25, 3 below 2; test of a column that ends below 9.25 with zero CO2, zero or NaN heat capacity; fault: no test on the top |

XLA's CPU compiler (jaxlib 0.9.1) ends with a segmentation fault under the two flags when the matrix sum is written as a loop of gathers over constant index rows (jobs 11942401, 11942442, isolated
in 11942455 and 11942465); the port gathers once and then sums. With default flags the first form ran too.

### Votes of stage B

Claude / GLM / codex (first ballot: `scope2/upatmo_nlte_co2_o3_ir/voteB_*`, codex job 11942366, before the code was written).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 module `radiation/icon_upatmo_nlte.py` (A); `icon_nlte.py` (B); a new package (C) | A | A | A | A |
| B2 tables: the compiled arrays as `.npz` + `.json` in `radiation/data` (A); generated Python (B); literals, derived tables recomputed (C) | A | A | A | A |
| B3 interface: (ncol, nlev), top first, ICON's units, heating rate and long-wave factor in a NamedTuple; inner routines keep ICON's names, one column, bottom up; temperature on 57 levels as one array (A) | A | A | A | A |
| B4 no level in one of the two ranges: formula chosen level by level (A); NaN (B) | A | A | A | A |
| B5 zero CO2: no guard, NaN by the arithmetic (A); a floor (B); codex: C, "propagate NaN explicitly, indexing can silently return an endpoint" | A | A | C | A. Codex's concern does not arise: a NaN argument fails both end tests of `intp_lin` and the formula gives NaN; tested |
| B6 sunlit columns: optional mask that wins over the cosine (A); cosine only (B) | A | A | A | A |
| B7 ICON's tests on the column top: left out (A); kept as masks (B; codex: "zero multiplication cannot suppress NaNs") | A | A | B | first A; after codex showed a case (check B1, finding 1) the far-infrared test is in the port, as codex voted; the near-infrared one stays out, no such case exists |
| B8 `below`, `above` of `intp_lin`: ported (A) | A | A | A | A |
| B9 0-based index from `intp_coeffs`, 0 = not used (A) | A | A | A | A |
| B10 a NaN equals a NaN in the comparison (A); by bytes (B) | A | A | A | A |
| B11 one-site faults as controls, each must be noticed; a crash does not count (A). GLM added swapped gases and a shifted temperature grid | A | A | A | A |
| B12 differences of the module as shipped: printed, tolerance voted in stage C (A) | A | A | A | A |
| B13 file names (A) | A | A | A | A |

Second ballot, with the check of the code (`reviewB_*`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B14 ICON's `so3(46:) = 0` (:1532) left out, the comparison stops if one of the five coefficients behind it is not 0 (A); keep it (B) | A | A | A | A |
| B15 a column that a list names twice: refused by the comparison, noted here (A); counts (B) | A | A | A | A |
| B16 pressure not positive, not finite or not decreasing upward: precondition in the docstring, not checked (A); NaN (B) | A | A | A | A |
| B17 the module follows the dtype of its inputs, bit for bit is claimed for fp64 only, a single-precision test is left to stage C (A); refuse fp32 (B) | A | A | A | A |
| B18 `float(np.float32(.))` for the two single-precision literals that are not exact, all other numbers as written (A) | A | A | A | A |
| B19 test of B4: extra level between its neighbours, column 0 of `heat_deep`, cosine -0.5, agreement to 1e-12 of the largest value (measured 4.8e-16 and 2.9e-16, job 11942487) (A) | A | A | A | A |
| B20 the comparison with its 22 faults runs with every test run, 70 s (A); marked slow (B) | A | A | A | A |

### Check of the port

Check B1, `e32cb4d2f1`: codex (job 11942642) **FIX**, GLM (`reviewB_glm.out`) **SHIP**.

| finding | answer |
|---|---|
| codex 1 (BUG) a column that ends below x = 9.25 with a NaN or zero heat capacity: ICON 0, the port 0/NaN | true, ICON's test on the column top is in the port, new test |
| codex 2 (BUG) "zero CO2 gives NaN" says too much: a zero at the upper end alone gives exp(-inf) = 0; the test covers a dark column | true; the docstring now speaks of an interpolation with a NaN argument, the test's name of the far-infrared range |
| codex 3 (RISK) the test of B4 would accept infinities | both profiles must be finite |
| codex 4 (RISK) `xm` was counted twice; not every array of the bank's tables is compared | counted once (74, before 75); the comparison's docstring names what the port does not hold |
| codex 5 (NIT) "every choice of a table interval is a kink": not for the spline; the tables have NaN too | true, corrected |
| codex 6 (NIT) unit of `flux` | dimensionless, said |
| GLM 1 (RISK) are the nodes of the pairs i = j 150 to 720 while the mixing ratio is about 1e-4 | no: the nodes are `co2bas` from the file, 1.5e-4 to 7.2e-4 [mol/mol]; `_CO2_BASES` only makes the names of the tables. Comment clearer |
| GLM 2 (NIT) without `so3(46:) = 0` a negative temperature gives 0 times infinity | a positive temperature is now a stated precondition |
| GLM 3 (NIT) a NaN pressure gives a long-wave factor of 0, not NaN | true, as the compiled MIN does (read off the object code); said in the docstring |
| GLM 4 (NIT) `np.empty` in the comparison | filled with NaN |
| GLM 5 (NIT) `constants.p_ref` could change | the comparison stops then, and it runs with the tests |
| GLM 6 (NIT) the 2.4e-15 has no version | jaxlib 0.9.1, said |
| GLM 7 (NIT) in the test of B4 the comparison of the long-wave factor cannot fail | removed |

Check B2, of the difference, `08680c4b98`: codex (job 11942798) **SHIP**, all findings settled; GLM (`reviewB2_glm.out`) **FIX** with two findings that do not hold.

| finding | answer |
|---|---|
| codex 1 (NIT) no kink at x = 2, the weight is 0 there | docstring says "at the ends of the ranges and of the fade-ins" |
| codex 2 (NIT) with `offline` the factor is 1 also for a NaN pressure | said |
| codex 3 (NIT) HANDOFF named the wrong job | corrected |
| GLM 1 (BUG) the factor of a column that ends below 9.25 is the raw weight, 0 instead of 1 | no: `icon_nlte_heating` returns 1 - weight (that line was not in the difference it was shown); the factor is 1 (jobs 11942796, 11942892) |
| GLM 2 (RISK) sunlit column that ends below 9.25, without CO2: NaN where ICON's loops are empty and give 0 | no: the near-infrared part runs from x = 2 up (:2009, :2097), its interpolation of ln 0 is NaN in ICON too (infinity minus infinity, no NaN argument). Job 11942892: NaN on exactly the 32 levels with 2 <= x < 9.25, 0 below; a column that ends below x = 2 is 0 everywhere |
| GLM 3 (NIT) no job shown for this commit | 11942796, below |

Check B3, of the difference and the two refutations, `0385511516`: codex (job 11942911) **SHIP**, GLM (`reviewB3_glm.out`) **SHIP**; both agree with the refutations, nothing new. The port and its tools have not changed since.

Rule checks (job 11942521): `test_no_canonical_formula_reimpl[brunt_vaisala_tp_form]` took a local variable `g` of the spline for gravity; renamed.
`test_no_canonical_formula_reimpl[exner_potential_temperature]` fails in two DCMIP files that come from the branch's old base `73fadbb1b3`; main has replaced those lines since (`02d0f971c6`). The same failure in all later jobs. `test_physics_scheme_has_valid_contract` stays red until stage C writes the contract.

### Jobs of stage B

| job | commit | decisive lines |
|---|---|---|
| 11942486 | `44b7fc5a2a` | first complete comparison: `RESULT hard port: 20 cases, 75/75 arrays bitwise`; `RESULT mutants: 21/22 noticed; not noticed: ['O3 exponential 0 one level higher']` (see N10) |
| 11942519, 11942520 | `b27c8f6363` | `5 passed`; `RESULT hard port: 20 cases, 75/75 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped: largest `escape: h 2.4e-15` |
| 11942690 | `1a468d5873` | after check B1: `8 passed`; `RESULT hard port: 20 cases, 74/74 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped: largest `escape: h 2.4e-15`, `heat_dark: phnlte 1.8e-15` |
| 11942691 | `1a468d5873` | faults for the seven tests that run in the test process, each makes the test meant for it fail: no test on the column top (2 failed); NaN if the matrix range has no level (1); recurrence started from another level if its range has none (1); floor of 1e-30 on CO2 (1); one entry of `alo` moved by one unit in the last place (1) |
| 11942692 | `1a468d5873` | `1 failed, 15209 passed, 4 skipped`: the `exner_potential_temperature` check; the inline-coefficient, constants, private-import and saturation checks pass |
| 11942796 | `08680c4b98` | after the GLM remarks: `8 passed in 76.78s`; `RESULT hard port: 20 cases, 74/74 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped: largest `escape: h 2.4e-15`, `heat_dark: phnlte 1.8e-15` |
| 11942797 | `08680c4b98` | the five faults for the in-process tests again: 2, 1, 1, 1 and 1 failed |
| 11942892 | `08680c4b98` | sunlit column of `heat_deep` cut below x = 9.25 and below x = 2, with and without CO2: see check B2, GLM 2 |
| 11942799 | `08680c4b98` | numpy's AVX-512 loops off (INDICATOR 0.350248): `8 passed` |
| 11942908 | `0385511516` | `8 passed in 85.02s`; `RESULT hard port: 20 cases, 74/74 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none` |

## Stage C: the smooth default

Every switch on pressure or on the zenith angle at which ICON's value jumps, and the MIN and MAX of the two weights, is C1 by default (CLAUDE.md RULE 5). `IconNlteConfig` holds the widths,
`IconNlteConfig(**ICON_NLTE_HARD_LIMIT)` (all 0) is the hard form of stage B. x = ln(1000 hPa / p), so 0.01 in x is 1 % in pressure.

| switch | ICON | default | width | largest recorded gap to ICON | invariant |
|---|---|---|---|---|---|
| S1 far-infrared weight, x = 9.25 to 10.57 (:1878) | `MAX(MIN(r, 1), 0)`, r = share of the range | `min_rel(r, 1)`, then `positive_part_rel`: exactly 0 up to r = 0, ICON from r = 0.01 to 0.9900, exactly 1 from 1.0101 | `limiter_rel_width` 0.01 | 0.0025 in the long-wave factor, 5.2e-3 K/day (`heat_nodes`) | none broken: the weight is never above ICON's and never below 0 |
| S2 near-infrared weight, x = 2.75 to 3.5 (:2012) | the same | the same | the same field | 4.2e-3 K/day (`heat_tops`, a level at x = 3.5) | the same |
| S3 end of the near-infrared range, x = 14 (:2097) | heating above it is 0: a jump | ICON up to x = 14, then ICON's value at 14 times 1 - (3 t^2 - 2 t^3) up to 14.01; the incoming rate gets the rest | `nir_end_width` 0.01 | 0.54 K/day (`heat_tops`, level one rounding unit above 14); 0.28 in the middle of the band, 1.4 there in `nlte_nir` alone (`nir_bands`) | none broken |
| S3 the same at x = 2, only in `nlte_nir` alone | jump | mirrored: 1.99 to 2 | the same field | 3.4 K/day (`nir_bands`) | the full scheme has weight 0 there |
| S4 day / night (:1805-1822) | `prmu0 > 0`: full heating at once, the slant factor ends at 35 | factor 3 t^2 - 2 t^3, t = cosine / width: 0 up to 0, 1 from the width on | `cos_zenith_width` 0.001 | 0.22 K/day (`heat_gas`, cosine 1e-12); 0.091 in the middle of the band | none broken; a mask that is passed switches hard (vote C5) |
| S5 model top at x = 16.5 (:1350-1369) | CO2 column at 16.5: a tabulated number below, the column's own above | logarithm goes from the first to the second while the top rises from 16.49 to 16.5 | `top_width` 0.01 (at most 0.25) | 0.019 K/day (`heat_tops`); 3.1e13 of 6e13 molecules/cm2 | none broken |

The bank has levels, tops and cosines one rounding unit or 1e-9 beyond each threshold, where the gap is ICON's whole jump whatever the width is, and `heat_bands`, `nir_bands` inside the bands, where it depends on
the width. Per width alone and all together, per case and column: `tests/atmosphere/icon_upatmo_nlte_smooth_gaps.json` (6.7 kB), made by `port/smooth_gaps.py` with the fixed XLA flags and glibc's `exp` and `log`.

**Kept exact** (vote C1): the value is continuous, only the slope jumps.
- Node picks and clamped ends of the linear interpolations, in x and in the tables of the CO2 amount and the CO2 column, as in the other ICON ports (`ozone_icon_nwp.py`). Beyond the tables (CO2 below 150 or above 720 ppm)
  the table factor has derivative 0, as in ICON; the heating stays proportional to the CO2 amount.
- The changes of formula at x = 12.5 and 16.5. Both formulas give the same value: a level moved over them by 2e-9 changes the heating by 4.1e-10 and 1.3e-9 of its largest value (job 11943922).
- The tests x < 9.25 of a level and of the model top (:1875): the weight and its slope are 0 there.
- S5 leaves a slope jump at a model top of 16.5, as any level that passes a node of the interpolation.

**A gas that is 0** on levels the scheme does not use gives the right heating, in ICON and here. Its derivative was NaN (0 times infinity) in four ways, all without effect on values: the logarithm has a guard
(derivative 0 at exactly 0), O3 is interpolated only to the six levels that use it, and an interpolation beyond the ends no longer forms the slope of the last interval (found by codex, check C1),
and the near-infrared part, which ICON skips in a dark column, no longer sees the CO2 of such a column (codex, check D1). This changes vote A4 (zero gases for the
hard limit only) for unused levels; where the scheme uses the 0, both follow the
arithmetic of ln 0: NaN or 0, depending on which neighbour of a grid point is 0. Atomic oxygen may be 0 anywhere.

**Numbers behind the test tolerances** (jobs 11943922, 11943100; fp64, jaxlib 0.9.1, CPU). The hard limit as shipped 2.4e-15 of the largest value (`escape`); eager against jit 9.7e-16; fp32 against fp64 at the default 1.5e-5 for the heating and
4.4e-7 for the factor (vote B17); finite differences with step 1e-7 against derivatives 1.4e-7 (relative, 7 switches, 3 directions each); change over +-1e-9 at the edges of the bands at most 2.0e-6 of ICON's jump.

`port/smooth_mutants.py` plants 24 faults (23 until stage D), one at a time (every switch hard; its weight without derivative; guards removed; the formulas discontinuous; and so on), and runs the tests named with each: all must fail, and all pass without a fault. It prints
the assertion at which each stops, to be read: any assertion counts, a crash does not. In job 11943875 they are the assertions meant. Four defaults 10 % wider must move the recorded gaps.

### Votes of stage C

Claude / GLM / codex. Ballot C before the code (`voteC_*`, codex job 11943036), ballot D with the check of the code (`reviewC_*`, codex job 11943402).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 smooth: S1 to S5; exact: interpolation nodes, clamped ends, the formula changes at 12.5 and 16.5, the test of the top at 9.25 (A); also blend the formula changes (B); also the table ends (C); both (D) | A | A | A | A |
| C2 forms and sides of the table above (A); others (B) | A | A | A | A |
| C3 one field per kind of switch, 0.01 and `cos_zenith_width` 1e-3 as in `icon_aes_rad_host.py` (A); 0.01 there too (B); S3 and S5 share a field (C) | A | A | A | A |
| C4 widths 0 to 1 (A); other caps (B: `top_width` at most 0.25, so that only the grid point 16.5 is touched) | B | A | B | B |
| C5 a mask that is passed stays hard (A); times S4 (B) | A | A | A | A |
| C6 logarithm with derivative 0 at 0, values unchanged (A); leave NaN (B) | A | A | A | A |
| C7 gaps on the bank as it was (A); two more compiled cases inside the bands (B); such columns against the port only (C) | B | A | B | B: one unit beyond a threshold the gap does not depend on the width, so a changed width would go unnoticed |
| C8 tests as planned (A); more (B). codex: both shoulders of both weights, both ends of `nlte_nir` with an incoming rate, steps inside the band. GLM: weights monotone, in range, exact outside the bands | B | B | B | B, all of them |
| C9 names `IconNlteConfig`, `ICON_NLTE_HARD_LIMIT`, argument `config`, the test file (A) | A | A | A | A |
| C10 contract: conserves "none"; the four widths excluded as numerics, no tunable field, ICON's rate coefficients stay constants of the module (A) | A | A | A | A |
| D1 tolerances: shipped 1e-13, eager 1e-13, fp32 1e-4 of the largest value (A) | A | A | A | A |
| D2 `check_grads` order 1, both modes, step 1e-7, rtol = atol = 1e-5; the derivative differs from ICON's by more than 1 % and is larger than 1e-3 (A) | A | A | A | A |
| D3 continuity: below 1e-5 of ICON's jump at both edges, formula changes below 1e-7 of the largest heating, ICON's jump above 1e-3 K/day (A) | A | A | A | A |
| D4 weights: 4401 points, monotone, 0 to ICON's, exact outside the bands, largest difference 0.0024 to 0.0025 (A) | A | A | A | A |
| D5 `nlte_nir` in the middle of its bands: derivative 0.5 to the incoming rate (1e-9 relative), above 1 K/day per unit of x; ICON's 1 and 0 (A) | A | A | A | A |
| D6 the two new cases as built, older files unchanged (A) | A | A | A | A |
| D7 slope jump at a top of 16.5 accepted; guard on CO2, its column, O3, O2, N2; widths checked at every call (A); also protect the interpolation (B) | B | A | B | B |
| D8 faults run by hand, not by the test suite (A); and stop at the assertion meant, with the complete list checked (B) | B | B | B | B |
| E1 the numbers in the smooth tests that no ballot had named: long-wave factor exactly 1 for x <= 9.25 and 0 for x >= 10.6, level found to 1e-9 in x, levels of the ozone test, whole-column derivative above 1e-3, cosines of the mask test (A) | A | A | A | A |

Named by the voters without a vote of its own: the end of the near-infrared range fades towards the incoming rate, not to 0 (GLM, codex: so it is built); the hard limit calls `fmin_gf10`, `fmax_gf10` themselves because of their NaN
rule (codex: so it is); `config` left out means the smooth default (GLM); the same relative width is 0.0132 in x for S1 and 0.0075 for S2 (GLM: accepted, it is a share of the range).

### Checks of stage C

Check C1, `a6f6b8ea52`: codex (job 11943402) **FIX**, GLM (`reviewC_glm.out`) **FIX** for the docstring of `nlte_nir` and the wording about the planted faults; no error found in the module by GLM.

| finding | answer |
|---|---|
| codex 1 (BUG) model top at x = 10.45, no O3 at 10.35: the clamped point 10.5 forms a slope with -infinity, its derivative is NaN | true, new test in both precisions, guard in `intp_lin`. `intp_with_coeffs` has no such defect (O2 or N2 zero at the ground, top at 14.6: finite with and without a guard, job 11943720) and got none |
| codex 2 (BUG) with a switch made hard the tests stopped at a check of the fixture, not at the assertion they are for | true, check removed; `smooth_mutants.py` prints the assertion (jobs 11943720, 11943815); four more faults cut the derivative of a weight and stop in `check_grads` |
| codex 3 (RISK) `smooth_mutants.py` would accept an incomplete run | true, exit status and the complete list of tests are compared |
| codex 4 (RISK) the two derivatives were divided by different heatings | true, both by the default's |
| codex 5, GLM (NIT) docstring of `nlte_nir`: the incoming rate is not kept inside the bands | true, said |
| codex 6, GLM (NIT) the two hard tests on x = 9.25 are not named | true, named |
| GLM (RISK) "exactly the tests named" cannot hold, other tests notice some faults too | true for the wording of the ballot; the program runs only the tests named and says so now |

Check C2, of the difference, `eb7f48af99`: codex (job 11943833) **SHIP**.

| finding | answer |
|---|---|
| codex 1 (RISK) `smooth_mutants.py` prints where a test stopped but would accept a crash | true, only an assertion counts now |
| codex 2 (NIT) the record of `intp_coeffs` said "value continuous": factor and index jump at a node, only the value made of them is continuous | true, corrected |

Check C3, of the difference and of this section, `5b9362325b`: codex (job 11943901) **FIX** for four sentences of this file, nothing in the module; GLM (`reviewC3_glm.out`) **SHIP**.

| finding | answer |
|---|---|
| codex 1 (BUG) the finite differences "over 7 switches" had looked at the lower end of the far-infrared weight twice | true, measured again at each switch (job 11943922), largest error unchanged |
| codex 2 (BUG) "a gas that is 0 where the scheme uses it gives NaN" is too general | true, corrected |
| codex 3 (BUG) HANDOFF: 2.4e-15 is the hard limit's difference, not the smooth default's | true, said there and under stage B |
| codex 4 (RISK) `smooth_mutants.py` accepts any assertion, also one before the assertion meant | true; it prints the assertion, which has to be read; read in job 11943875 |
| codex 5 (NIT) at x = 14.005 `nlte_nir` alone has a gap of 1.4 K/day, the table named 0.28 | true, both named |
| GLM 1 (RISK) nothing in the smooth tests proves that the level looked at feels the switch, since the check in `_switch` is gone | does not hold: at the level looked at the derivative must differ by more than 1 % from the one with that width at 0, for all seven switches; made hard, each of them fails there (job 11943875) |
| GLM 2 (NIT) an assertion inside the module would count too | as codex 4 |
| GLM 3 (NIT) "compiled once per shape" | per shape and setting, corrected |

Check C4, of the difference, `69e0f3bb8e`: codex (job 11943998) **FIX** for two sentences of this file: the reason given against GLM 1 (BUG) and a number rounded downwards (NIT, 1.94e-6). Both corrected. Module, tests and
their programs have been the same since `5b9362325b`, apart from one comment and one docstring of the programs.

### Jobs of stage C

| job | commit | decisive lines |
|---|---|---|
| 11943057 | `eff82d6635` | first run with 22 cases: `RESULT fixtures 22 cases written`, all controls passed; the gate on the bank failed as it had to (20 files); the 20 older files are the same bytes |
| 11943097 | `3e9002feec` | oracle with the new bank: `compare banked vs replay_banked: BITWISE (22 cases, 330 arrays)`; `fix_vrb`: `BITWISE (12 cases, 209 arrays)`; `fix_r8w`, `fix_cov`, `fix_chk`: `BITWISE (22 cases, 330 arrays)`; `banked coverage.txt`, `uncovered.txt`, `minmax_sites.txt`, `undefined.txt`: `identical`; `ORACLE_JOB_DONE`. `census.txt`, `manifest.txt`, `r8.txt` are from job 11943057 |
| 11943098, 11943100 | `3e9002feec` | hard limit of the new module: `RESULT hard port: 22 cases, 77/77 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped: largest `escape: h 2.4e-15` |
| 11943099 | `3e9002feec` | the gap table: `RESULT gap all_default phnlte: 46 columns, largest 5.354e-01 in heat_tops column 33` |
| 11943224, 11943922 | `82dd54bb86`, `5b9362325b` | the numbers behind the tolerances; the first run looked at the wrong end of the far-infrared weight in one of the seven columns, the second at each switch, with the same largest numbers |
| 11943294, 11943295 | `64e39d1ea6` | smooth tests `84 passed`, hard-limit tests `8 passed` |
| 11943296, 11943297 | `64e39d1ea6` | the rule checks of the brief: `1 failed, 15652 passed, 4 skipped`, the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, from the old base; bounds, parameter records and collector: `168 passed` |
| 11943720 | `c22a0c3d7c` | planted faults: `RESULT NOT ALL AS EXPECTED`, four tests with O2 and N2 passed without the guard in `intp_with_coeffs`, which was removed for that reason |
| 11943724 | `c22a0c3d7c` | the gap of `limiter_rel_width` by weight: S1 5.2e-3, S2 4.2e-3 K/day |
| 11943815 to 11943819 | `eb7f48af99` | planted faults: `RESULT every fault is noticed`; smooth tests `88 passed`; hard-limit tests `8 passed`; `RESULT hard port: 22 cases, 77/77 arrays bitwise`, `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped largest `escape: h 2.4e-15`; ruff `All checks passed!` |
| 11943875 | `5b9362325b` | planted faults: `RESULT every fault is noticed` (23 faults, 4 wider defaults) |
| 11943877, 11943882 | `5b9362325b` | both test files: `96 passed`; the same with numpy's AVX-512 loops off (INDICATOR 0.350248): `96 passed` |
| 11943879, 11943880 | `5b9362325b` | rule checks of the brief, bounds and collector: `1 failed, 15709 passed, 4 skipped`, the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, from the old base; `tests/atmosphere` collects without an error |
| 11943996, 11943997 | `69e0f3bb8e` | the last run of the tests: smooth `88 passed`, hard limit `8 passed` |

## Stage D: review of the whole branch

New evidence: `port/fresh_columns.py` runs the 21 cases other than `tables` with 5 other draws of random numbers through the compiled library and the port's hard limit (6945 rows: columns, calls of the interpolations): 200 of 200 arrays bitwise under the
fixed XLA flags with glibc's `exp` and `log`. Its control moves one value of every ICON array by one unit in the last place; all 200 are seen. It needs the library of an oracle job, so it is not in the test suite.

### Votes of stage D

Claude / GLM / codex. F with the first check (`reviewD1_*`, codex job 11944511, GLM request `reviewD1b_2`); G after codex's findings of that check: GLM voted in the same request, codex's vote is what its finding asked for.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| F1 test settings that no earlier ballot named: the day / night gradient test looks at the level nearest x = 9; the two whole columns reach x > 17; slack 1e-12 on the bound 0.0025 of the weight test; the cases of the as-shipped test (`heat_deep`, `heat_gas`, `heat_bands`, `nir`, `matrix`, `recurrence`, `escape`); refused widths -0.01, 1.5, 1.5, 0.26, NaN, True; sizes of the planted faults (flux 0.1 %, Einstein coefficient 1e-9, temperature 1e-6 under jit, x in half precision, defaults 10 % wider) (A) | A | A | A | A |
| F2 NaN pressure: long-wave factor NaN at the default, 0 at the hard limit as ICON's compiled MIN gives (A); 0 at the default too (B) | A | A | A | A |
| F3 `port/fresh_columns.py` as described, run by hand (A); leave it out (B) | A | A | A | A |
| F4 both test files, about 8 minutes, stay in the normal ICON workflow (A); mark parts slow (B) | A | A | A | A |
| F5 this file lists every review round that asked for a change; the verdicts of the last round are named in the pull request, since writing them here would make a new head (A) | A | A | A | A |
| G1 dark column with a CO2 of 0 between x = 2 and 9: ln CO2 is replaced by 0 there before the near-infrared routine, tested on column 5 of `heat_deep` without CO2 at 3 < x < 4, both precisions, heating with the same bytes as that of the full column (A); only documented (B) | A | A | A | A |
| G2 two grid points with exactly the same CO2 column, log(0): a precondition in the docstring (A); guards in the code too (B) | A | A | B | A |

### Checks of stage D

Check D1: codex on `853077b547` (job 11944511) **FIX**; GLM on `521505293f`, which has the answers to codex's findings (requests `reviewD1a_2` for the module, `reviewD1b_2` for the tests), **SHIP** twice.

| finding | answer |
|---|---|
| codex 1 (BUG) dark column, CO2 of 0 beside a grid point of the near-infrared part: ICON skips this part, the port masks it, but its derivative is NaN | true: the new test fails in both precisions without the fix (planted fault "CO2 of a dark column kept", job 11944555); vote G1 |
| codex 2 (BUG) `fresh_columns.py` counted the index array as seen without moving it | true, moved by 1 now |
| codex 3 (RISK) `fresh_columns.py` with 0 draws would pass | refused now |
| codex 4 (RISK) equal CO2 columns at two grid points: log(0), derivative not finite | true; precondition in the docstring, vote G2, worded precisely after check D2 |
| codex 5 (NIT) 455 levels between x = 9.25 and 10.57 without those of `heat_bands` | 485, corrected |
| codex 6 (NIT) H3 "no result is NaN" forgets `heat_probe` | corrected |
| codex 7 (NIT) the compiled MAX is `MAX(0, v)` | corrected |
| codex 8 (NIT) the parameter collector imports the module | said |
| GLM 1 (RISK) nothing enforces that the O3 coefficients behind `so3(46:) = 0` are 0 | does not hold: `compare_port.py` stops if one is not (vote B14), and it runs with the tests on the file the port reads |
| GLM 2 (RISK) a gas of 0 at a level the scheme uses: the value beside it can be finite while the derivative is NaN, the docstring did not say so | said |
| GLM 3 (NIT) `sunlit` also works with a weight between 0 and 1 | the documented input is a bool, no change |
| GLM 4 (NIT) slope jump when the model top passes x = 16.5 | was in this file, now in the docstring too |
| GLM 5 (RISK) the newest planted fault had not run yet | it has: noticed, both precisions (job 11944555) |
| GLM 6 (NIT) "all faults noticed" would pass with an empty list | 22 is written out |
| GLM 7, 8 (NIT) `fresh_columns.py`: no line with the flags; an array of NaN only or of bool would stop it | prints library and flags; there is no such array |

Check D2, of the difference since D1, `44c8c456f4`: codex (job 11944952) **FIX**, GLM (request `reviewD2_1`) **SHIP**. Codex found its seven other findings settled, the masking of G1, the two refutations and its votes right.

| finding | answer |
|---|---|
| codex 1 (BUG) equal CO2 columns: a column that increases strictly downward is not enough, a model top whose own column is exactly the tabulated one of x = 16.5 has equal columns at all grid points above it; guard the logarithm and the inactive spline, and word the precondition for the interpolated column | the precondition is worded so now. The guard was measured (job 11945048, model tops at x = 10 and 9 with exactly that column): with it the same inputs have NaN derivatives as without, because the splines of the pairs whose signs differ are used there and give NaN for log 0, as ICON's do (heating at x = 10 is NaN). So no guard. With the column 1e-6 larger everything is finite. In the 128 columns of ten `heat_*` cases no two points that the matrix formula pairs are nearer than 13.9 % of the column (double precision, and single precision with the logarithms rounded to it) |
| codex 2 (NIT) the new test compared with `assert_array_equal`, which takes 0 for -0 and NaN for NaN | compares bytes, and the heating must be finite |

Check D3, of the difference since D2 and of the text of the pull request, `b2d03617bf`: codex (job 11945198) **FIX** for two sentences of this file; module and tests settled. GLM was asked on the next commit only.

| finding | answer |
|---|---|
| codex 1 (RISK) "no two such points are nearer than 13.9 %": the probe compared only the pairs of the matrix formula, and took the logarithms in double precision | true, said above |
| codex 2 (NIT) the failing rule check does not fail on main any more | true, corrected in all places |
| codex 3 to 5 (RISK, NIT) three sentences of the pull request | corrected there |

### Jobs of stage D

| job | commit | decisive lines |
|---|---|---|
| 11944082 to 11944087 | `81b61b25ba` | before the review: `RESULT hard port: 22 cases, 77/77 arrays bitwise`, `22/22 noticed`; hard limit `8 passed`; smooth `88 passed`; rule checks `1 failed, 18613 passed, 3225 skipped` (`test_no_canonical_formula_reimpl[exner_potential_temperature]`, from the old base) and `503 passed`; numpy's AVX-512 loops off (INDICATOR 0.350248) `96 passed`; `tests/atmosphere` collects without an error |
| 11944552 | `521505293f` | `RESULT hard port: 22 cases, 77/77 arrays bitwise`; `RESULT mutants: 22/22 noticed; not noticed: none`; as shipped: largest `escape: h 2.4e-15` |
| 11944553 | `521505293f` | `RESULT fresh inputs: 5 draws of 21 cases, 6945 rows, 200/200 arrays bitwise; control: 200/200 moved arrays seen` |
| 11944554 | `521505293f` | both test files: `98 passed` |
| 11944555 | `521505293f` | `RESULT every fault is noticed` (24 faults, 4 wider defaults) |
| 11944941 | `44c8c456f4` | the comparison again: `77/77 arrays bitwise`, `22/22 noticed`; as shipped: largest `escape: h 2.4e-15` |
| 11944942 | `44c8c456f4` | fresh inputs again: `200/200 arrays bitwise; control: 200/200` |
| 11944943, 11944946, 11944947 | `44c8c456f4` | both test files: `98 passed`; with numpy's AVX-512 loops off (INDICATOR 0.350248) `98 passed`; the same with XLA code for AVX2 `98 passed` |
| 11945048 | `44c8c456f4` | model tops at x = 10 and 9 whose own CO2 column is exactly the tabulated one: `NaN heating at x = [10.]` and `[]`, derivatives NaN with and without the two guards; column 1e-6 larger: none |
| 11944944, 11944945 | `44c8c456f4` | rule checks: `1 failed, 15211 passed, 4 skipped` (`exner_potential_temperature`, from the old base); contracts, parameter records, dispatch, bounds, collector: `498 passed` |

After `521505293f` only the module's docstring, two tests, one printed line of `fresh_columns.py` and this file changed. The runs on the last head are named in the pull request.

## OPEN FOR COORDINATOR

1. **Double counting.** The near-infrared part would act in every model of this repo above about 19 km; the standard short-wave schemes here (RRTMGP, ecRad) have CO2 near-infrared bands (from the scouting report, not measured here). ICON
   itself leaves this open (:1995). To be settled before any wiring.
2. **Reach.** The far-infrared part needs a full level at p <= 9.6 Pa. The scout found no vertical grid in this repo that high (lowest top 10 Pa), so only the near-infrared part would act today.
3. Wiring needs profiles of O3, O2, O, N2 and CO2 as inputs; ICON reads them from `upatmo_gases_chemheat.nc`.

## HANDOFF

Branch `feat/icon2-upatmo_nlte_co2_o3_ir` (from `73fadbb1b3`). **Stages A, B and C are done.** Stage D is done once `scope2/upatmo_nlte_co2_o3_ir/verdicts.txt` names the head with two SHIP and the pull request is open
(`gh pr list --head feat/icon2-upatmo_nlte_co2_o3_ir`); if not, its last round is still to be settled (`reviewD*` there). Then comes stage E, the independent audit (STAGES.md); the coordinator merges.

State: module `radiation/icon_upatmo_nlte.py` with `IconNlteConfig` (smooth by default) and `ICON_NLTE_HARD_LIMIT`; bank of 22 cases (npz files 1.0 MB); tests `tests/atmosphere/test_icon_upatmo_nlte_oracle.py` (hard limit, about 2 to 3 minutes)
and `test_icon_upatmo_nlte_smooth.py` (about 6 minutes, 2 of them the gap table); contract, parameter record, `SPEC_MODULES` line; `docs/icon_port/schemes/upatmo_nlte_co2_o3_ir.json`. The decisive jobs are under
"Jobs of stage D".

To rerun, each as one Slurm job (`run.sbatch <job tree> <commit> "<command>"`, D = this directory, F = `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`):
- hard limit: `F python D/port/compare_port.py D/banked --mutants`; `python D/port/compare_port.py D/banked --shipped` prints the differences of the module as it is;
- gap table: `F python D/port/smooth_gaps.py D/banked <file.json>`; the stored table is this file copied to `tests/atmosphere/icon_upatmo_nlte_smooth_gaps.json`. To be made again whenever a smooth form or a width changes, with the reason;
- planted faults for the smooth tests: `python D/port/smooth_mutants.py`;
- hard limit on inputs outside the bank: `LD_LIBRARY_PATH=/burg/opt/gcc-10.2.0/lib64 F python D/port/fresh_columns.py <liboracle.so of an oracle job>`;
- the oracle itself: `sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=<its commit> scripts/cluster/icon_physics/build_run_nlte_oracle.sbatch` (about 2 minutes). A new case makes its first run fail at the gate on the bank.
`scope2/upatmo_nlte_co2_o3_ir/go2.sh "<message>" "<paths>" ["oracle"] "<command>" ...` commits, pushes, moves the job tree and submits one job per command.

For the audit and for whoever wires it:
- Known limits, as in the pull request: what ICON does not define ("Inputs ICON does not handle"), the UNCOVERED list, slope jumps at the interpolation nodes (kept, vote C1), the three items above for the coordinator.
- "Bit for bit" holds at the hard limit, in fp64, with the fixed XLA flags and glibc's `exp` and `log`; the hard limit as shipped (XLA's `exp` and `log`)
  differs by at most 2.4e-15 of the largest value; the smooth default by the recorded gaps.
- XLA's CPU compiler crashes (exit 139) under the comparison's flags on some loops of gathers; see the end of "Audit of the rules".
- Units: heat capacity goes in as J/(kg K) and is multiplied by 10000 (erg/(g K)); rates come out in K/s, positive = warming; the CO2 column is in molecules/cm2; molar mass in g/mol.

Open votes: none. UNASKED decisions: none.
