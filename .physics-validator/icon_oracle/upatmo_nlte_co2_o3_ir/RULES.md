# ICON non-LTE infrared cooling by CO2 and O3, near-infrared heating by CO2 - ForTress rules (CLAUDE.md RULE 6)

Status: **stage A done** (compiled oracle, banked fixtures, controls). No JAX code yet. Not wired to any model.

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
| `fixtures.py` | the inputs of the 19 cases (numpy only) |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `r8`, `literals`, `undefined`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_nlte_oracle.sbatch` | builds and runs everything (about 2 minutes); ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | 19 `<case>.npz` (`in_*`, `out_*`), `manifest.txt`, `census.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt`, `r8.txt`, `undefined.txt` |

| build | what | result against `oracle` |
|---|---|---|
| `oracle` | `-O0 -ffp-contract=off`; ICON's file with line 58 changed from `PRIVATE` to `PUBLIC` (8 of the 12 routines and all tables are private) | writes the fixtures |
| `vrb` | ICON's file byte for byte; only its public routines can be called | the 10 `nlte_heating` cases bitwise (174 arrays) |
| `r8w` | everything except the scheme's file with `-fdefault-real-8` | the library file is identical, so the results are: the harness holds no default-real number |
| `r8` | everything with `-fdefault-real-8` | **differs**, see H1 |
| `cov`, `chk` | `--coverage`; `-fcheck=all -finit-real=snan -finit-integer=-2147483648` | bitwise (286 arrays); no uninitialised or out-of-bounds read on the banked inputs |

- **H1 tables in single precision.** Nearly all table values are written without a kind (`2.699726e+11`) and stored in `REAL(wp)`: gfortran rounds them to
  single precision first. None of ICON's own build settings promotes them (`grep -rnE "default-real|freal-4|-r8|real-size|-s real64" config configure`: no hit), so
  single precision is what ICON computes with, and what the port must hold (coordinator note). Of the values, 2404 are another number in double precision. Proof that
  the literals are the whole difference between `oracle` and `r8`: for 25 tables (4733 values) and 5 scalars the literals of the Fortran text, rounded to single precision (glibc's
  `strtof`), are the compiled values of `oracle` bit for bit, and rounded to double precision those of `r8`; and the routines that read no such table (`intp_*`, `nlte_recurrence`,
  `nlte_escape`) are bitwise in both builds. The heating rates move by up to 4.1e-8, `sclrlw` by 2.3e-7 (`xonefir = 10.57`), relative to the largest value of the case.
- **H2 layouts.** `nlte_heating` runs tight (jcs = 1, jce = kbdim) and padded (jcs = 3, two columns after jce, NaN input); same columns bitwise, and the padding holds ICON's
  initial 0 and 1.
- **H3 prefill.** Every output starts as NaN. `nlte_set_co2_pre` leaves 92 entries of `refcol` and 20 each of `co2inta`, `co2intb` unset (the skipped pairs i <= 5, j = 2; and
  `refcol` where both levels are the same). They are NaN in `tables.npz`; no result is NaN, so nothing reads them.
- **H4** `nlte_set_co2`, `nlte_nir` can pass the CO2 profile through optional arguments or module arrays; both ways give the same bytes. A second call of the two table
  routines returns at once.

## Fixtures (synthetic, no data file; 0.95 MB)

`heat_*` in ICON order, level index 0 = model top; the other cases bottom up. Columns: temperature through nine knots (288 K at the ground, 215 K, 268 K at the
stratopause, 175 K at x = 12.5, 900 K at the top, each with a random part of 7 K) plus a wave of up to 6 K; CO2 200 to 700 ppm, falling off above x = 14; an ozone layer at x = 5 and
a second one at 13.2; atomic oxygen growing towards the top; molar mass and heat capacity from the mixture; the CO2 column summed from the top as in `mo_upatmo_phy_diag.f90:542-561`.

| case | size | purpose |
|---|---|---|
| `tables` | 42 arrays, 10 constants | all module arrays after ICON's two initialisation calls |
| `intp_lin`, `intp_coeffs` | 276 calls | argument below, at, between, one unit beside and above the nodes; the two optional end values in all four combinations |
| `intp_spl` | 450 calls | the same on four points, extrapolation included |
| `set_co2` | 32 columns x 60 | uniform and falling CO2 of 100 to 3000 ppm, exactly the four tabulated amounts; tops at x = 6 to 21, at 16.5 and one unit beside it; CO2 columns times 0.001 to 30 |
| `matrix`, `recurrence` | 24 | profiles on the scheme's own grids, coefficients from ICON's `nlte_set_co2` |
| `escape` | 24 x 12 | above x = 16.5 |
| `nir` | 24 x 60 | cosine of the zenith angle 1 to 1e-12, 0, -0.3 (the routine itself does not test it) |
| `heat_deep` | 20 x 90 | tops at x = 17 to 21 (about 125 to 160 km): every regime in one column; day, night, cosine 0, -0, +-1e-9 |
| `heat_tops` | 42 x 48 | one column per model top: at each of the 8 thresholds, one unit in the last place beside it, and between |
| `heat_nodes` | 10 x 72 | a level on every node of the grids from x = 2 up (bit for bit); all thresholds missed by one unit; `x = xonefir`; one level in the matrix range |
| `heat_gas` | 14 x 60 | CO2 100 to 3000 ppm; no O3 or O2 where the scheme does not use them; no atomic oxygen; CO2 column times 0.001 and 100; isothermal; mesopause at 110 K; 1500 K above |
| `heat_dark` | 3 x 40 | no sunlit column: early return |
| `heat_call_icon`, `_list`, `_count`, `heat_offline` | 8 x 40 | the optional arguments: as ICON's interface passes them; list alone, in descending order; count alone; offline mode |
| `heat_probe` | 13 x 60 | O3, O2 or N2 zero, NaN in one level of one input, NaN zenith angle: what ICON's arithmetic gives where it is defined. For the hard limit only |

Which side of each threshold the levels and the column tops of the `nlte_heating` cases fall on is counted in `banked/census.txt`; the job fails if one side has none, and checks first
that `heat_deep` alone would fail. Table ranges in `set_co2`: 560 pairs of levels below the smallest tabulated column, 2145 inside, 591 above; 42, 378 and 28 levels for the CO2
amount; the eight spline pairs are used below, above and in all three intervals. In `nir`: 65, 1095 and 16 slant columns below, inside and above the table.

### Inputs ICON does not handle (not banked)

The `chk` build stops in all three (`banked/undefined.txt`, job 11942060); the ordinary build goes on with an index left over from the previous column, or reads outside an array.

| input | what happens |
|---|---|
| no level with 9.25 <= x <= 12.5 below a top above 12.5 | `jexm` is set only inside the loop (:1915) and read after it (:1922, :1928) |
| no level with 12.5 < x <= 16.5 below a top above 16.5 | the same with `jexrf` (:1952, :1959, :1965) |
| zero CO2 around x >= 9.25 | log(0), then NaN as the argument of `intp_lin`: `MAXLOC` finds nothing and `yn(0)` is read (:2261-2262) |

Both gaps need levels more than three scale heights (about 20 km) apart. A NaN pressure ends the same way or switches a whole part off, depending on the level; not banked either.
What the port does in these cases is a choice of stage B.

## Translation rules (pattern, guard, emission)

Read off the Fortran in stage A, to be applied and verified in stage B. "Static" = does not depend on traced model state.

| id | ICON pattern | guard | JAX emission |
|---|---|---|---|
| N1 | `REAL(wp)` tables and `PARAMETER`s with literals without a kind (:80-285, :294-1220; also `logco2coltop` :1343, `35.` :2075) | static | the values of `banked/tables.npz`; scalars as float32 widened to float64 |
| N2 | `nir_refcol*avo/amco2`, `nir_heat/86400/co2o360` (:1120, :1227), `co2col150 = fac1*co2col360` (:1253-1255), logarithms of :1267-1310 | static | taken as compiled; recomputing them needs glibc's `log` |
| N3 | sign test over the four tables (:1274, :1295, :1390, :1414) | static: 118 of the 121 `a` pairs and 116 of the 121 `b` pairs have one sign in all four tables, 3 (i = 4-6, j = 5) and 5 (i = 10-14, j = 5) do not | constant masks: `+-exp(linear in log)` or spline of the value itself |
| N4 | `IF (i<=5 .AND. j==2) CYCLE`, `IF (imj<=1) imj=1` (:1380, :1384) | static | zero coefficient; index table |
| N5 | extra level: if the top is below x = 16.5, the column profile gets the point (16.5, `logco2coltop`), the mixing ratio does not (:1350-1369) | traced top pressure | fixed size: one more slot, used or a copy of the end; jumps when the top crosses 16.5 |
| N6 | `intp_lin`: ends clamped; inside, `k = MAXLOC(d,1,d<0)` = first node **above** x; `yn(k) + (yn(k)-yn(k-1))/(xn(k)-xn(k-1))*(x-xn(k))` (:2241-2263) | nodes strictly increasing | at an inner node the interval above it is used, so the result is `yn(k)` only up to rounding; keep the order: divide, then multiply |
| N7 | `intp_coeffs`, `intp_with_coeffs`: first node **at or above** x; `(yn(k)-yn(k-1))*((x-xn(k))/(xn(k)-xn(k-1))) + yn(k)` (:2302-2319, :2359-2365) | same | another tie rule and another order of operations than N6: do not merge the two |
| N8 | natural cubic spline on four points, end intervals extended (:2143-2196); `h2**2`, `g**2` | static nodes for N3 | same loops unrolled; squares are products (the object calls only `exp` and `log`, no `pow`) |
| N9 | Planck exponent `EXP((1/T)*aku)` in `nlte_matrix` (:1516-1528), `EXP(aku/T)` in the other two (:1612, :1721) | T > 0 | keep both forms |
| N10 | matrix sum j = 1..9 from the left, `(a + b*su(i))*su(j)`; O3 only for x <= 10.5; its exponential set to 0 from x = 11.25 up (:1532-1558) | static indices | ordered sum, no `einsum` |
| N11 | recurrence i = 2..17, state `h1`; `h = h2*co2*(1-lambda)/am*const` (:1641-1650); escape: `const/am*co2*(1-lambda)*(flux-s)` (:1724) | static length | `lax.scan` or unrolled; different order of the factors in the two routines |
| N12 | atomic oxygen as `log(o+1)`, back by `exp(.)-1` (:1851, :1858, :1938) | o may be 0 | same; rounding noise of 1e-16 in place of tiny values |
| N13 | level loops with `EXIT` and the index ranges `jsxm:jexm`, `jsxrf:jexrf`, `jsxes:klev` (:1881-1976) | pressure decreasing upwards, at least one level per crossed range (see "Inputs ICON does not handle") | choose per level by `x <= 12.5`, `x <= 16.5` |
| N14 | near infrared: heating on the 49 nodes, top two nodes times .667 and .333, then 0 above x = 14 (:2078-2100) | traced pressure | mask `2 <= x <= 14`; value jumps to 0 above x = 14 |
| N15 | list of sunlit columns (:1798-1822) | `prmu0 > 0` | mask. ICON detail: `opt_nsunlit` without `opt_sunlit_idx` is overwritten (case `heat_call_count`) |
| N16 | arrays reversed to bottom-up and back (:1835, :1842-1850, :1985-1988, :2022) | - | flip once at entry and exit |

MIN/MAX (`banked/minmax_sites.txt`, 4 sites, all in `nlte_heating`), as compiled: `MIN(ratio, 1)` gives 1 for a NaN ratio, `MAX(., 0)` passes its argument on. Both belong to the two
fade-in weights; a NaN ratio needs a NaN pressure.

### Switches on traced state, for stage C

Weights of the two parts (`sclfir`: ends at x = 9.25 and 10.57; `sclnir`: 2.75 and 3.5; kinks). Regime changes at x = 12.5 and 16.5 (formula changes). End of the near infrared at x = 14 (value jumps).
Day/night at cosine 0: the slant factor is 35 there, so the heating jumps. The extra CO2 level when the model top crosses x = 16.5 (value jumps). Node picks and clamped ends of all interpolations
(continuous, slope jumps): in pressure for the profiles, in the CO2 column for `amat`, `bmat`, `al` and the near-infrared table. The tests "top level at or above 9.25 / 2" (:1875, :2009) change nothing,
the weight is 0 there. Static: the sign test, the index tables, the optional arguments.

## UNCOVERED

Of the 421 executable lines two are never executed (`banked/uncovered.txt`, 95 entries): the splines for a pair whose two levels coincide (:1408, :1432). No fixture can reach them: with ICON's tables every such pair has one sign (N3).
Of the never-taken branches five belong to the scheme's own conditions: those two (:1405, :1429); a level loop that ends without `EXIT` (:1881, :2310), impossible after the test before it; and `IF (k==1) k=2` (:2314), which would
need x <= the first node, tested before. The rest are gfortran's own (failed allocations, array temporaries, size checks).
Not tested by the bank: the three kinds of input ICON does not handle; ICON's optimised builds (`-O2`, fused multiply-add).

## Votes

Asked together with the check of the harness (A1 to A9); answers pending.

## Jobs of stage A

| job | commit | decisive lines |
|---|---|---|
| 11942060 | `50da43691b` | first bank: `RESULT fixtures 19 cases written`; `compare ... fix_vrb: BITWISE (10 cases, 174 arrays)`; `fix_r8w`, `fix_cov`, `fix_chk`: `BITWISE (19 cases, 286 arrays)`; `RESULT literals: 25 tables and 5 scalars, single and double: BITWISE (4733 table values)`; `RESULT control: ... 59 arrays differ`; `ORACLE_JOB_DONE` |

## OPEN FOR COORDINATOR

1. **Double counting.** The near-infrared part would act in every model of this repo above about 19 km; the standard short-wave schemes here (RRTMGP, ecRad) have the CO2 near-infrared bands. ICON
   itself leaves this open (:1995). To be settled before any wiring.
2. **Reach.** The far-infrared part needs a full level at p <= 9.6 Pa. The scout found no vertical grid in this repo that high (lowest top 10 Pa), so only the near-infrared part would act today.
3. Wiring needs profiles of O3, O2, O, N2 and CO2 as inputs; ICON reads them from `upatmo_gases_chemheat.nc`.

## HANDOFF

Branch `feat/icon2-upatmo_nlte_co2_o3_ir`, no pull request yet. Stage A: harness and bank are in the tree; the votes A1 to A9 and the check of the harness by codex and GLM are being asked.
