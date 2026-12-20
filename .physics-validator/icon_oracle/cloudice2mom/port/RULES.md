# ICON cloudice2mom port audit

Oracle source is ICON release-2026.10-public at `7de853356c97db40d9f57105c58e72c3bf822cb0`.
The entry is `microphysics_1mom_schemes.f90:477–610`, calling
`gscp_ice.f90:190–1777`. With both dust arguments absent, lines 590–594
force `ice_nucleation=1`. The standalone driver makes the same call.
Its `wa` input uses the first full-level-sized slice directly. The legoESM
adapter uses the host's resolved full-level vertical velocity.

## ForTress rules

| Rule | Active source and JAX translation |
| --- | --- |
| R1–R13, R15 | Adopt the [graupel rules](../../graupel_1mom/port/RULES.md#rules-fortran-pattern--guard--jax-emission). A top-to-bottom scan carries the ice number predictor, exit flux, and fall speed along with the existing mass fluxes. Next-level ice number is the input value. |
| R14 | The CPU entry of `make_normalized` at `gscp_ice.f90:179` is identity. The port uses that identity for both inventory entries. The OpenACC body at line 168 is uncovered. The scheme itself fails at entry when OpenACC is enabled, lines 504–506. |
| R16 | Keep the original IEEE oracle bits. The independent x86 MXCSR replay banks the sparse, exact differences caused by FTZ/DAZ. Seven ordinary-magnitude `qni` values are downstream of subnormal ice mass in the IEEE oracle. The comparison checks every bit against the corrected reference. |
| R17 | Use gfortran 8.5 `-O0 -ffp-contract=off`. Unkinded default-real operands in the heterogeneous/homogeneous and self-collection sections preserve the compiler's REAL(4) rounding before promotion to REAL(wp). The `-fdefault-real-8` control fails the upstream `qni` tolerance. |
| R18 | The hard comparison uses SSE4.2 without algebraic simplification and replaces exp, atan and cos with glibc calls. Production uses JAX primitives and smooth switches. |
| R19 | At `gscp_ice.f90:855` the Field snow intercept floor is one times the reference intercept. Graupel and one-moment cloud ice use their existing half-reference floor. |

## Votes (2026-12-17)

Votes are author / GLM / Codex.

| Vote | Selection | Votes |
| --- | --- | --- |
| S1 | Dedicated `icon_cloudice2mom` kernel and leaf config. Shared public numerics. | a/a/a |
| S2 | Only dust-free `ice_nucleation=1`. | a/a/a |
| S3 | Exact cell-latitude ramp from `mo_nwp_phy_init.f90:424–431`. | a/a/a |
| S4 | Resolved w from the lane's existing diagnosis. Fail where unavailable. | a/a/a |
| S5 | Fixed `cloud_num` for `qnc`, with aerosol coupling disabled. | a/a/a |
| S6 | Append the option-only named `n_inact` tracer. Refuse lanes missing a named tracer or resolved w. | a/a/a |
| S7 | Pass the existing per-mass `N_i` slot through as `qni` in 1/kg. | a/a/a |
| S8 | Graupel-style synthetic coverage and ICON standalone input, dust absent. | a/a/a |
| S9 | Use the stage 1 AMIP deck with only the scheme changed. | a/a/a |

## Oracle and controls

- `build_run.sh` reuses the stage 1 build's unmodified ICON objects and
  standalone driver. The separate wrapper omits both dust arguments.
  The upstream probtest passed for `cloudice2mom_1`, `_2` and `_3`.
  The wrapper replay compares case `_2` against every field written by the
  driver. Inputs, outputs and coefficient provenance are in `banked/`.
- The ten synthetic fixtures each match 58,800/58,800 values across 20
  output arrays. The real IEEE case matches 179,716/179,840 values. The
  independent FTZ oracle replay matches 179,840/179,840 values.
- Increasing rain evaporation by 1% changes 20,021 normal values on the
  base fixture and makes the oracle gate fail.
- `coverage.sh` recompiles the same source with gcov. The audited bank
  executes INAS deposition, homogeneous nucleation, ice sedimentation and
  surface predictor borrowing. Coverage for `gscp_ice.f90` is 87.89% of
  lines and 43.80% of branches taken, including compiler-generated safety
  checks and deliberately unselected code in the denominator.
- `unchanged_step.py` compares the candidate against main `8cd2c279d2`.
  All 13 shared registries and minimum counts agree. All seven output state
  arrays of a short native MPAS Kessler run are byte-identical.

## RULE 5 and prognostic state

The five widths independently recover their hard switches at zero. To
recover the compiled calculation, set all five to zero and use the
oracle arithmetic checks above. `banked/smooth_gaps.json` stores each
column's normalized gap, with the same field-wise fixture normalization
used by the one-moment audit. The default uses the absolute presence ramp,
temperature ramp, and relative limiter, positive-part and comparison bands.
The geographic latitude mask is exact.

Smooth temperature bands let warm and cold rates coexist. Their common
donors are reserved once before applying the sinks. With positive-part
smoothing, the production update shares the available vapour across
nucleation and deposition and passes the full implicit sedimentation flux
to the next layer. At the surface, predictor borrowing credits the full
reduction in the predictor flux, including its transition band.
The exact ICON hard path can lose small sedimentation fluxes or add water
through a lower bound after independent sinks. The default uses a closed
per-column water ledger with all three precipitation fluxes.

The global configuration supports the native hydrostatic MPAS loop with
both sigma and hybrid coordinates. The SCM supports the scheme when its
case explicitly supplies a full-level w profile. The direct hydrostatic
adapter also accepts named state, cell latitude and resolved w. Plane, fixed-slot NH, compiled
PhysicsPipeline and spectral adapters refuse this scheme. FV3-duo,
lat-lon and ICON column variants are outside the validated global route.
The state is an advected per-mass tracer with an initial and checkpoint
missing value of zero. It participates in conservative number-tracer
positivity. Radiation keeps its existing hydrometeor inputs.

## UNVOTED DECISIONS

- Pin the ordinary gfortran build for this stage because the preceding
  graupel default-real-8 flag fails the ICON reference for cloudice2mom.
  Use the independently measured FTZ/DAZ patch for the real-input fixture.
- The stage 1 GSAM liquid adjustment brackets the production bridge.
  The raw oracle entry has no saturation adjustment.
- Keep stage 1 width defaults and share competing donor capacity in the
  new smooth branch. Use the host's exact layer mass `dp/g` for the new
  production adapter, consistent with the existing ICON-NH layer-mass
  contract. The raw kernel still accepts the caller's `rho` and `dz`.
- Use the existing MPAS flux-form omega for hybrid coordinates, where the
  Thompson pure-sigma diagnosis raises. Keep that diagnosis for pure sigma.
  The SCM uses its existing subsidence profile interface with an explicitly
  supplied profile.
- Use the shared same-primal quotient derivative for KHL nucleation,
  donor ratios and the snow PSD in cloudice2mom. Ordinary quotient adjoints
  underflowed in the denominators before masking at FP32. The existing
  one-moment snow PSD still uses its original quotient.
- Freeze ICON's fixed self-collection moments as the exact binary64
  values emitted by the compiled initializer. The bank checks the
  coefficients independently for every variant.

## UNCOVERED

- Nucleation arms 0 and 2, prognostic dust aerosol inputs, the inactive
  optimized INAS polynomial, alternate snow-intercept algorithms and
  compile-time switches for one-moment ice, ice fall speed, and relaxed
  deposition. The compiled OpenACC path and verbose error logging are
  outside the CPU physics build.
- An end-to-end production-resolution AMIP integration.
- The separate earth-system coupled-run CLI.

## Independent review

The numerical review reproduced a surface ice flux leak in the positivity
band. The corrected calculation credits the actual decrease in predictor
flux to the layer. The planted near-band test detects the former leak.
The wiring review reproduced FP32 NaN adjoints on the 300×12 bank and
verified the same-primal fix. All 3,600 derivatives are finite for each of
temperature, vertical velocity, and activated nuclei. The reviewer also
verified that prescribing stronger ascent in the SCM changes homogeneous
ice nucleation while the activation-memory tracer remains distinct.

The stage 1 head `f25e5f7717` and this port compared byte-for-byte across
76 arrays from the hard and default cloudice and graupel base cases.
