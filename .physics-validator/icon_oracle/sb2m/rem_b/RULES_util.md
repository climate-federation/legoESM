# ICON 2-moment utility extension

Oracle source is ICON release-2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
Line numbers below refer to `src/atm_phy_schemes/mo_2mom_mcrph_util.f90` unless
another file is named. The parent [S-rules](../port/RULES.md) and V1–V9 apply.
These helpers return diagnostic values. They do not change mass, energy or
momentum reservoirs. The following arithmetic-only legacy API consumes a table
argument and performs no I/O.

## Translation and audit

| Rule | Fortran pattern | Guard | JAX or host emission | Audit |
|---|---|---|---|---|
| BU1 | `gamma_q` dispatches to the series for `x < a+1`, otherwise the continued fraction. `incgfct_upper = EXP(gln)*gam` and `incgfct = lower(x2)-lower(x1)` (247–315) | No model-state callers. `gamma_q` has only the private `incgfct_upper` caller. `incgfct_upper` and `incgfct` have no callers in this ICON tree. | Host float64, setup, not traced. Reuse S11 gamma helpers and `incgfct_lower`. Bad arguments raise the same host error type as the existing port's `gamma_p` path. | Both gamma algorithms, equality at the dispatch point, zero, and equal or reversed integration limits. The wrapper banks both `gamma_q` outputs. A Python domain test verifies the three invalid-argument guards. |
| BU2 | Parabolic divided differences, Horner evaluation and average of two neighbourhoods (478–582, 644–753) | Existing S2 gamma tables. `im < nhr-1` in the high-resolution half, `im < n-2` in the low-resolution half. | S8/S23 0-based index conversion with exact FLOOR, CEILING and integer bounds. The upper function subtracts from the terminal complete gamma before the final MAX. Interpolation uses the same source order for each stencil. | Both resolutions, both neighbourhood choices, physical knots and both tails on all five banked gamma tables. Tests use the existing port tables. Access wrappers use the independently banked S2 ICON tables. |
| BU3 | `x<=xhr(nhr)`, argument clamps and final `MAX(y,0)` (486–582, 652–753) | All three comparisons depend on the traced argument. Integer stencil choices remain exact as in S23/V85. | `comparison_rel_width` blends across the resolution seam. `positive_part_rel_width` smooths the real clamps and the final floor. See [resolved votes](#resolved-votes) for scales. | Oracle equality, near-zero and endpoint probes, per-case default gaps and AD/FD with the target width live. |
| BU4 | Obsolete `dmin_wetgrowth_graupel` clamps and searches its four axes and interpolates p, T, liquid, ice in order (878–1013) | Increasing supplied axes. Temperature >= upper endpoint returns 0 before the dry-liquid early exit. The legacy routine has no callers. | Exact bracket index by right-side search and integer clipping (S8 first/last cases). Source-order divide then multiply on each axis. The existing S2 graupel table supplies the oracle and port test inputs. NaN misses return the legacy default-REAL sentinel, with the original early-exit priorities. | Each axis below, at and above both bounds and an interior knot, nontrivial interpolation, and simultaneous warm/dry guards. |
| BU5 | Legacy real clamps and two early exits (895–968) | Traced p, T, qw, qi. | `positive_part_rel_width` smooths real-coordinate clamps, `temperature_width_K` blends warm exit, `presence_width` blends dry exit. Independent index selections remain exact. | Dedicated in-band and boundary points, per-case gaps and AD/FD at defaults. |
| BU6 | Rational wet-growth fit with default-REAL coefficients and unit scales, then cap, negative-value and ice/liquid-ratio flags (1790–1828) | The CPU path reads model state (processes:3550–3580), when the table parameter is disabled. | S1/S12 decimal rounding, source-order arithmetic, `limiter_rel_width` for the cap, `comparison_rel_width` for the negative and ratio tests. `presence_width` regularizes the ratio gate near dry points. The hard form uses the source IEEE ratio and preserves 0.9 as default REAL. | Both nonzero flags, cap, neighbouring machine values at the cap and zero crossings, ratio below/at/above 1, and signed dry liquid inputs. Default gaps and gradients include the dry band. |
| BU7 | Four particle-coefficient equality tests (1869–1884) | Driver checks graupel fit compatibility at `mo_2mom_mcrph_driver.f90:1343–1353`. False calls `finish` in the table-disabled branch. | Host binary64 equality, setup, not traced. Exposes the predicate without driver dispatch. | Public wrapper checks each separate one-ULP coefficient change and the exact accepted vector. |
| BU8 | Sticking SELECT CASE, polynomial/constant branches, EXP/real power and caps (1890–2014) | Static `istick`, traced `T_a`. | S1/S2 for Lin/Cotton exponentials and unsuffixed option-8 slope. Existing E5/E10 constants are reused. Original threshold inclusivity at zero width. `temperature_width_K` blends explicit thresholds and `limiter_rel_width` smooths MIN caps. | All ten cases and CASE DEFAULT. Temperature probes on both sides and at threshold, per-case gaps and AD/FD. |
| BU9 | `rat2do3`, Sutherland, Rasmussen diffusivity/conductivity and RH87 latent heats (2095–2199) | `rat2do3` and transport/heat functions evaluate on model state. No temperature branch in either RH87 latent-heat function at this pin. | Source-order rational/polynomial operations, S1 for the two conductivity literals, S2 for real powers, S3 for the integer square and S20 for the viscosity numerator. | The rational fixture has all polynomial terms live. Temperature spans freezing and pressures vary. All six hard comparisons and live fwd/rev AD checks. |
| BU10 | `qh*6/(pi*rhobulk_hail*EXP(LOG(Dmean)*3))` (2278–2291) | No guard in this source body and no ICON callers at this pin. Physical diameter and density are positive. | S2/S29, reuse the same libm bindings as the existing default-number kernel. The signed and zero mass values are passed through the arithmetic. | Negative and signed zero hail inputs, trace and positive hail, three densities and three diameters. Hard uint64 and fwd/rev AD. |
| BU11 | BIND(C) public/access pairing and banked inputs/outputs | Unmodified public library and sed-only access library, both built by the shared recipe. | Compare uint64, including signed zero, with the parent compare helper. Use SSE4_2, disable XLA algsimp and install parent glibc hooks for the JIT comparison. | Manifest includes both library hashes, access diff/sha and fixture hashes. Reproduction and mutant results below. |

The name of the old wet-growth reader and lookup can be misleading.
The table-disabled branch calls the rational fit at
`mo_2mom_mcrph_processes.f90:3577`; the obsolete interpolator at
`util.f90:878` is a separate function. Likewise, the fit-check result controls
the driver's fatal consistency check, beyond its diagnostic use at util:1851.

## NOT APPLICABLE

- `init_dmin_wetgrowth` (772–873). Obsolete ASCII reader and no legacy ASCII data in the supplied tree.
- `check_nc` (1426–1443). NetCDF status/message plumbing.
- `dmin_wetgrowth_fun_check` (1835–1867). Writes a fit/table comparison and has no model-consumed outputs.

## RESOLVED VOTES

Decisions P5–P9 are recorded in the [round 2 votes table](RULES.md#votes).

- BU3/BU5 use the local grid spacing for real argument clamp bands. BU3 uses one
  high-resolution spacing as the scale of the one-sided coarse/fine blend, and
  the first nonzero high-resolution ordinate or the last coarse ordinate
  difference as the lower/upper result-floor scale, respectively.
- BU6 uses the reference 0.9 m cap as the scale for the negative-distance
  blend. The ratio gate compares cross-multiplied masses with a Euclidean
  scale regularized by `presence_width` in fit mass units. Negative liquid
  uses the complement orientation, blended over one presence width so that
  the default extension is continuous at dry points.
- BU8 explicit inclusive temperature thresholds blend on the colder side so
  the reference value at equality is preserved. The real MINs use the
  existing limiter primitive.
- BU2–BU10 fixture ranges are the current S2 table domains, the published ICON
  diagnostic pressure range, representative temperatures and inputs, and
  deterministic offsets inside each width. BU6 cap and zero neighbours are
  bracketed with calls to the public Fortran oracle. BU4 uses the S2 table with
  an explicit table argument since the legacy reader is obsolete.
- BU1 maps ICON's fatal invalid-domain path to the existing S2 Python
  `ValueError` convention. AD tests use the existing AES FD convergence
  fallback at C1 band edges. The per-case gap stores the signed difference
  divided by the maximum absolute reference value in that fixture.

## KNOWN DIFFERENCES

### Open review items (GLM, accepted, documentation)

- `dmin_wetgrowth_fun` blends the `1.0` and `-999.0` flags with the
  physical diameter and with each other inside the comparison and dry
  presence bands. Intermediate blend values in `(-999, 1)` are neither
  diameters nor flags. Callers must never threshold `D` inside those bands
  at nonzero width. `comparison_rel_width = 0` restores ICON's hard flag
  branches and bypasses the presence band. Also set `limiter_rel_width = 0`
  to reproduce the hard cap.
- Measured with CPU float64 `jax.grad` at the default widths
  (`comparison_rel_width = 0.01`, `presence_width = 1e-9`) and
  `p = 700 hPa`. Condensate inputs are in kg/m³ and derivative magnitudes
  are in m per (kg/m³).

  | Band | Temperature above freezing (K) | `qw` | `qi` | `abs(dD/dqi)` | `abs(dD/dqw)` |
  |---|---:|---:|---:|---:|---:|
  | Ratio | 5 | 1e-3 | 1.005e-3 | 9.637358967e7 | 9.685545762e7 |
  | Dry presence | 0.05 | -5e-10 | 2.5e-10 | 0 | 1.5e12 |

- ICON's model call is reachable only with
  `luse_dmin_wetgrowth_table = .false.` (`mo_2mom_mcrph_processes.f90:3571–3577`).
  That switch is a `.TRUE.` `PARAMETER` at `mo_2mom_mcrph_util.f90:75`.
  The separate diagnostic caller is also disabled by its print parameter
  (`util.f90:79,1215–1217,1862`), so no default-path caller exists.
  Any future legoESM caller must re-review this entry.

## UNCOVERED

- ICON `finish` and incomplete-gamma nonconvergence are outside the numeric
  fixture lane. The host invalid arguments are tested separately.
- The original ASCII-backed legacy table and the NaN miss diagnostic print
  are outside the finite-value fixture lane. Tests exercise the old
  interpolation against supplied S2 data.
- Wet-growth rational denominator poles and non-finite extrapolations are
  outside the fixture domain. Cap and zero branch transitions are bracketed
  by adjacent representable temperatures. The actual pure-polynomial
  crossings need not be exactly representable.
- The parabolic and legacy table stencil changes have the piecewise slopes
  of the source method. The gradient lane covers smoothed real switches
  around the stencils, not a derivative at every exact grid knot.

## Evidence

- Fresh oracle and access libraries used `check_icon`, `build_libraries` and
  `generate_fixtures` from the shared stage script in an empty util build
  directory. The authored files are uncommitted as instructed, so the
  standalone sbatch's clean-worktree submission check was outside this local
  invocation. All source-pin, externals, flags, and access-diff checks in the
  build were used.
- 23 banked files reproduced byte-identically in a second generation and an
  independent invocation of the CLI. The CLI compare reported 83/83 matching
  arrays. A signed-zero flip in a banked hail output made it return exit 4.
- x64 CPU comparisons use the parent glibc/SSE4_2 lane. The bank contains 1482
  float64 outputs, including both `gamma_q` outputs, all five gamma tables
  for each parabolic function, and the 11 sticking cases.
- The `ka_Rasmussen` mutant moves its widened `5.69` source literal by
  relative `2^-50` with the bank kept fixed. Baseline agrees on 18/18
  conductivity values. The mutant changes 18/18 and the hard comparison
  raises.
- The wet-growth rational fit records both finite sentinel values and the
  intervening smooth values. At the default, its largest gap is 1000 m
  (normalized 1.001001). Zeroing only `presence_width` with the other widths
  at default also changes the fit by up to 1000 m at dry inputs. Presence
  participates in the ratio smoothing only while the comparison band is
  active. The largest legacy lookup gap is 999.162 m (normalized 0.999172),
  where a trace liquid value enters the dry sentinel's blend.
- The bands checked by AD use the established `check_grads` tolerances
  (`atol=1e-6`, `rtol=1e-3`) on normalized outputs and input perturbations
  scaled to their local widths. The FD fallback uses a per-cell absolute
  floor and the AES fivefold-drop criterion over any three consecutive
  decade-sized steps before roundoff dominates. It also checks the JVP/VJP
  transpose identity. Fit cells at ratio equality needed the fallback
  because centered differences start with a first-order band-edge error.
- Stage tests: 24 passed. The scoped ratchets and the complete import,
  parameter-specification and dispatch checks returned 136 passed. The full
  requested ratchet run returned 15181 passed, 4 skipped and one pre-existing
  saturation scan failure on lines 229 and 266 of `_icon_2mom.py`. Its
  worktree file matched `HEAD` byte for byte and the scanner returned the
  same two lines against the `HEAD` copy. No ratchet or pre-existing file was
  edited by this stage.
- Independent review was unavailable. The Claude and GLM attempts required
  authentication, and Codex CLI could not reach workspace routing.
