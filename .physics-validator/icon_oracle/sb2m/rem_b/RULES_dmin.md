# ICON 2-moment wet-growth diameter setup

ICON 2026.10, `7de853356c97db40d9f57105c58e72c3bf822cb0`. Source references
below are to `src/atm_phy_schemes/mo_2mom_mcrph_dmin_wetgrowth.f90` unless a
different file is named. The root CLAUDE.md gives RULE 5. The existing SB2M
[ForTress rules](../port/RULES.md) record the RULE 6 oracle protocol and S-rules.

The port is host float64 setup, not traced (`differentiable=false`, V4/V7).
The scalar source arm runs with the shared gfortran flags. The three NEC
preprocessor symbols are absent. `init_2mom_types_base` selects the reference
COSMO5 hail and graupel (`mo_2mom_mcrph_main.f90:808–824`, parent stub
`inwp_gscp=4`). The port loads the same geometry from `PARTICLES` and builds
tables on request. V1–V5, V8 and V9 apply. V6 concerns traced state and this
stage contains no traced calls.

## Rules and audit

| Rule | Fortran pattern | Guard | JAX emission (host for this stage) | Audit evidence |
|---|---|---|---|---|
| S1, S12, S17 | Default-REAL literal feeding a working-precision expression | Default real32 in shared build | Import `fortran_real` from the table port. Use binary32 for the filename width's `REAL(j)`, `LOG10` and add. | `diff_vap_air` (184), latent tables and filename fixture. |
| S2, S3, S4, S11, S20 | Constant folds, `EXP`, `SQRT`, real powers and literal squares | Positive bases for real powers in the lookup | Preserve the associations. Use glibc through `math` for runtime transcendentals, scalar multiplication for squares, and binary64 constant folds. | Transport helpers and both full tables bitwise. gfortran object references `pow`, `exp`, `lround` and `log10f`. |
| S8, BD1 | `FLOOR((temp-temp0(1))/dtemp)+1`, bounded to `1..nt-1` (:865–933, :1066–1173) | Thermo lookup tables have at least two knots | Clamp T, divide by first spacing and floor before clipping the zero-based bracket. Keep the literal knot values. | The Cice/Cwater and Lh fixtures include both clamps and each knot with adjacent doubles. |
| S13, BD2 | `INT`, `NINT(MODULO(...)*1e4)`, internal `Iw`, `TRIM` (:655–700) | Finite components in Fortran integer range, positive modulo divisor | Truncate toward zero, import the existing ties-away `fortran_nint`; use glibc `log10f` and source float32 rounding for width. Replicate leading blanks, overflow stars, trailing blank trim and 300-character truncation. | Six unmodified-oracle vectors, including negative geometry, rounded fractional carry, case with leading blank, empty input and overlong result. |
| BD3 | `T+T_0C`, `esat_i/w` and Bolton fit branches (:706–744, :983–1055) | ICON's local temperature origin is 273.16 K | Keep the local parameters, ordered `EXP` expressions and exact strict cutoffs. | 27 values per fit, with nominal temperatures and values on both sides of the low-T threshold. |
| BD4 | `IF (chi < chi_lim)`, collisional cap, clamped transport formulas (:753–840, :962–974, :1191–1228) | Scalar finite physical inputs | Keep comparisons and operand order, call source-equivalent functions at each source site. | `vent_v` cases on both sides, including the transition triplet. Both viscosity and water conductivity clamp ends, ice sticking cap and full heat-balance updates checked. |
| BD5 | Adaptive T axis, j → i → l → k scalar iteration, nonpositive update sentinel, relative convergence, `MIN` cap (:105–184, :270–322) | gfortran non-NEC build, fixed `n_temp=23` | Keep loop and per-cell operation order. Count actual updates. Finish the current relative-change evaluation before exiting a nonpositive update. Return zero at 0 °C. | Independent raw oracle axes and tables, access replay counts and miss mask on every grid cell. |
| BD6 | Forward/backward qi-neighbour fill and masked row mean / hard cap (:327–423) | A defined Fortran neighbour index | Traverse each (pressure, temperature) plane in source order. Retain decreasing pass's `l-1` interior reference and source-order summation of the valid row. Raise on an undefined neighbour index (P11). | Forward fill verified on 744 rows per particle. The remaining correction branches are listed under UNCOVERED. |
| BD7 | `locate` sentinel bisection and `linint` tiny interval guard (:1245–1314) | Nonempty monotonic `locate` axis | `locate` uses `x` (the source's computed `xi` is dead), returns Fortran's 1-based index and 0/n outside the range. `linint` retains ordered arithmetic and strict comparison. | 39 locate results, including increasing, decreasing, repeated interior knot and out-of-range ends. Nine linint results, including both sides of the epsilon and extrapolation. |
| S26, BD8 | Array dimensions in output order and initializer write/read unit factors (:433–449, :598–604, `mo_2mom_mcrph_util.f90:1089–1114, 1183–1200, 1367–1371`) | Generated table, standard 61-node lookup | Return (p, Celsius T, qw, qi) arrays in ICON order. Apply the separate write/read multiplications in memory, and reuse the table port's equidistant resampler with Kelvin conversion. | The unmodified oracle populates `ltabdminwgh` in a fresh scratch directory. The test resamples the banked raw hail table and checks the digests of the table, axes, dimensions, spacings and reciprocals. Existing release resampling is checked against `s2_dmin.npz`. |

## NOT APPLICABLE

- `write_dmin_wetgrowth_table` writes a NetCDF file.
- `check_nc` is the writer's local NetCDF status/error handler.

## Evidence

The [manifest](banked/dmin/MANIFEST.txt) records the shared build, access-copy
diff and hashes. Public lookups and filenames come from `liboracle.so`.
Private helper outputs and iteration diagnostics come from `libaccess.so`.
The diagnostic wrapper replays the scalar loop with the access copy's
`dwg_fpi`. The runner checks every nonmissing replay value against the public
lookup as uint64 before banking the counts and pre-correction miss mask.
The resampled hail fixture records each field's shape, dtype and SHA-256 of
its little-endian uint64 bytes in C order. The digest comparison rejects a
one-ULP change to a resampled diameter.

| Particle | Raw table / axes bitwise | Calls total / max | Initial misses / affected (p, T, qw) rows | Final missing | 999.99 m entries |
|---|---:|---:|---:|---:|---:|
| hail_cosmo5 | 423,936 / 127 | 2,667,003 / 10 | 15,120 / 744 | 0 | 333 |
| graupelhail_cosmo5 | 423,936 / 127 | 2,585,228 / 28 | 15,120 / 744 | 0 | 0 |

All missing cells exit on the first nonpositive update. The affected rows have
at least one valid point and start with a valid smallest-qi cell. They span all
eight pressure indices and temperature indices 0–11. The exact row identities
are present in the fixtures as `any(miss_mask, axis=3)`. For each particle the
zero-temperature plane has 18,432 entries with zero iteration calls.

The mutant moved the air conductivity prefactor by relative `2**-50` at
runtime. The same comparator that matched 39/39 arrays rejected the mutant
with exit status 4 and flagged all 23 `conduct_air` values.

Job 11902675 ran 26 dmin tests and 132 selected ratchet cases in the same
pytest invocation. All 158 passed with CPU and x64 enabled. The second
clean shared build independently reproduced the banked bytes.

### KNOWN DIFFERENCES

The port's maximum absolute gap against the corresponding compiled ICON
fixtures is 0.0. No RULE 5 width applies to host setup. The informational
generated-versus-release graupel comparison has a **561.54357210214425 m**
maximum gap including release fill sentinels. It occurs at zero-based
`(7, 7, 2, 34)` where generated is 560.54457210214423 m and the release
stores its −0.999 m fill sentinel. Across the release's non-fill entries the
maximum gap is **0.004572102144265955 m**. The largest axis gap is
`1.734723475976807e-18` kg/m³ on both water axes.

### UNCOVERED

- NEC vectorized iteration, the compile-time equidistant coarse T grid,
  negative/zero-reaching iteration beyond the observed first-update exit,
  and termination at the 100-iteration limit.
- Missing at smallest qi, backward fill, mean fill, and the final fallback
  cap. The separate cap on a converged diameter fired for hail.
- The three saturation cutoffs are exercised at the input level. Immediately
  above each cutoff the exponential underflows to zero, so the fixtures
  cannot distinguish strict versus inclusive comparison at that point.
- Filename byte equivalence is measured for ASCII. Unphysical/nonfinite
  scalar inputs and out-of-range Fortran integer conversion are unmeasured.
- No traced hail-lookup call site is wired in this stage. The complete hail
  input to that lookup is checked via `ltabdminwgh`.

### RESOLVED VOTES

Decisions P10–P15 are recorded in the [round 2 votes table](RULES.md#votes).

- The generator accepts the existing keys `hail` and `graupel` and rejects
  other category names. The filename wrapper accepts a geometry mapping and
  a `str`; it trims Fortran's ASCII blank and returns the filename unpadded.
- Undefined neighbour indexing is a `ValueError` rather than a substitute
  numerical value. No COSMO5 fixture reaches this path.
- The helper fixtures sample `dwg_fpi` and fall velocity at 0.5, 5 and
  50 mm diameters, pressure and water endpoints, and selected T nodes. They
  also sample the smallest and largest positive uncapped diameter for each
  generated table and exercise ventilation at those diameters.
  Other probes cover coarse-grid temperatures, literal temperature knots,
  synthetic Re, bisection and filename formatting. The vent transition uses
  four adjacent-double spacings on either side of the computed centre.
  The release diagnostic compares pointwise at the same indices and applies
  ICON's fill recognition tolerance.
- Bank the resampled hail table and axes as digests with shape and dtype.
