# ICON two-moment setup translation

Source: ICON `7de853356c97db40d9f57105c58e72c3bf822cb0`,
`src/atm_phy_schemes/mo_2mom_mcrph_setup.f90`. The translation adds no state
or tendency and exchanges no mass, energy, or momentum. Host entries in this
audit have tracker `differentiable=false` with reason “setup, not traced”.
The four state helpers are differentiable at the default widths on the
physical model domain. See [the fixture manifest](banked/setup/MANIFEST.txt)
for compiler, source, access diff, and package provenance.

## Translation rules and audit

| Rule | Fortran pattern | Guard | Python or JAX emission and audit |
|---|---|---|---|
| S1 / S12 | Default-REAL literals in particle constructors | gfortran with no default kind promotions | Use `tables.PARTICLES`. Verify the 66 loaded default particle fields against ICON, including the liquid-water sentinels. The autoconversion test's alternate mu comes from the same compiled constructors. |
| S2 / S3 / R4 | EXP, LOG, TANH and small integer literal powers | Runtime wp, SSE4_2 and algsimp disabled in the bitwise lane | Reuse `kernel._exp`, `kernel._log`, `kernel._tanh` and the parent `glibc_hook`; preserve product order. `particle_mass`, rain shape and hail diagnostics are directly checked. |
| S4 / S20 | Folded leading parameter subexpression | Same kind and operator order as ICON | Import the Long-kernel and `1/20` values from `tables` in cloud setup. |
| S10 / S11 | Square/cube/fourth powers, GAMMA and runtime real ** | Host Python binary64, glibc | Reuse `tables._gamma`, `tables._g12`, and test `tables._moment_gamma` for incoming `c_z`. Python real ** and `math.exp/log` call libm. Literal integer powers use the products checked with the Fortran output. |
| BS1 | LOG10 and bounded normalized diameter (143–150) | Positive diameter with active liquid-water fit coefficients | Keep LOG10 as a primitive and use the existing glibc hook factory for its oracle lowering. Lower clamp uses `Switches.pos` with the scale of the two summands times the absolute multiplier. Upper clamp uses `Switches.min`. Check both arms, join neighborhoods and the default gap. |
| BS2 | Indexed liquid-water fraction and two clamps (153–161) | Valid model array indices, finite quotient | R2 MIN/MAX ordering with `Switches.min` and `Switches.pos`. JAX indexes zero-based; the wrapper rebases to ICON's one-based indices. Lower ramp scales by the dimensionless unit fraction. |
| BS3 | Conditional rain shape (181–199) | `D_m <= cmu3` | Use the exact source switch at every width (P16). Both source expressions keep their arithmetic order and meet at `cmu4` with zero slope, so the result is C1 by construction, not smoothed. The API retains the unused `sw` argument. |
| BS4 | `_CRAYFTN` declaration split (181–185) | Parent flags leave `_CRAYFTN` undefined | `gfortran -cpp -E` selected `PURE FUNCTION` at line 184. An additional `-D_CRAYFTN` preprocessing pass selected line 182 and left the body identical. One JAX implementation covers both declarations. |
| BS5 | General gamma moments, partial/full collision moment setup (245–272, 391–596, 849–914) | Positive PSD gamma arguments and physically valid means | Preserve arithmetic order per coefficient, including the source's `pa` factor in `coll_delta_bb_pm_bfull_fix`. Set both indices of every matrix. Fortran packs column-major and tests unpack by moment coordinates. Independently check every private routine in the access build. |
| BS6 | Cloud shape selection (660–683) | `mu == 1` or admissible positive non-unit shape | Evaluate the analytic unit-mu formula or the explicit generalized gamma formula in source order. The default inputs reproduce the existing cloud coefficients bitwise. Pass the incoming `c_z` through to the generalized calculation. |
| BS7 | OPTIONAL CCN arguments and SELECT CASE (916–1002) | CCN type 1 or 6–9, or config absent/nonpositive to select a default | Presence of `n_cn0` selects the gscp5 base and default parameters from lines 61–62. Its absence selects gscp4. A positive config selector overrides the default CCN type. Reuse the type 7 coefficients and overwrite the fields that differ in the other cases. Take `wcb_min` explicitly, since ICON reads the module config independently of its optional config dummy. Map ICON's invalid-type `finish` to `ValueError`. |
| BS8 | Hail diagnostic moment products (1004–1016) | Particle terminal-velocity law and positive gamma arguments | Keep `v^3`, `3v^2`, and `3v` factors in their source order with `fracmoment_gamma_explog`. The three outputs are individually banked and load-bearing. |

The fixed matrix arithmetic was checked against the compiled routines, not
against another transcription. The paired fixtures come from
`mo_2mom_mcrph_main.f90:931,941,952,962` (gshedc, hshedc, gshedr, hshedr).
All four also exercise the generic partial/partial setup for comparison.

## Fixture and test evidence

- Two banked NPZ files from a fresh invocation of the shared build functions on
  job 11902673. Repeated generation and the banked copies compared
  byte-identical. The stage CLI reported 28/28 arrays equal. The clean-file
  submission gate remains active. This uncommitted work used the shared
  compilation and generation functions directly. A second fresh build with
  only the setup wrappers present also reproduced both banked files. The
  shared `verify_banks` function also rebuilt and reproduced the setup, util
  and dmin banks together. A fresh round 2 invocation on job 11902842
  reproduced both setup files byte for byte and matched 28/28 arrays.
- Hard state lane (JAX x64 with glibc hooks): 78 particle mass cells, 28
  normalized diameters, 16 indexed liquid water fractions and 16 rain shapes.
  Derivatives use native JAX at the default configuration.
- Host lane: 18 entries each for `fracmoment_gamma`, `fracmoment_gamma_explog`,
  `lambda_gamma`, `D_average_factor` and `momarg_coll`. `momargs_coll_gam`
  has 90 entries. Each private collision helper has 16 entries. Both public
  collision setups have 184 entries each. Cloud setup has 8 outputs and 4
  independently checked input `c_z` values. CCN has 320 numeric outputs
  across 32 cases plus the invalid-type abort/exception case. Diagnostics
  has 18 entries.
- Mutant: move the ICON kinetic-energy factor `0.5` to `0.5 * (1 + 2**-50)`.
  The unchanged fixture comparison raises with 18/18 entries differing.
  Separately, a one-ULP archive mutation makes `run_setup.py compare` exit 4.
- Setup pytest: 25 passed. File-scoped physics-contract, inline-coefficient,
  constant, and saturation ratchets: 6 passed.
- The full ratchet run had 15,168 passes and two failures outside the setup
  files. The wet-growth constant ratchet passed on recheck. The existing
  `_icon_2mom.py` saturation hits at lines 229 and 266 were also present at
  the base HEAD and still failed the recheck.

| Switch | Default versus hard maximum absolute gap | Field that restores the hard switch |
|---|---:|---|
| Normalized diameter lower clamp | 0.004766458547146621 | `positive_part_rel_width` |
| Normalized diameter upper clamp | 0.002499999999999947 | `limiter_rel_width` |
| Liquid water fraction lower clamp | 0.00128 | `positive_part_rel_width` |
| Liquid water fraction upper clamp | 0.002499999999999947 | `limiter_rel_width` |

Per-case gaps for the individual widths and combined defaults are in
`tests/atmosphere/microphysics/unit/icon_2mom_setup_ext_smooth_gaps.json`.
Each smoothed switch has a hard, per-case gap and default-gradient test.
The gradient test checks forward and reverse AD and can use the parent FD
sweep on a band-edge failure. The two clamped outputs retain their unit
interval on the fixture domain. Rain shape has bitwise default/hard parity.
Its gradient test checks the shared value and zero slope at `cmu3`, the
convergence to both from either arm, and one-sided finite differences
against AD on each arm.

## Open review items (GLM, accepted, documentation)

- `particle_normdiameter` and `particle_mass` require `D > 0`. ICON passes
  diameters of clamped mean masses to the former
  (`mo_2mom_mcrph_processes.f90:337–338,3362–3364,5235–5244`) and shedding
  diameters floored at the configured threshold to the latter
  (`mo_2mom_mcrph_processes.f90:2816–2823,3041–3048`). At zero, the
  source `LOG10` and `LOG` arguments give `-inf` and the port's gradients
  are NaN.
- `particle_lwf_idx` assumes `0 <= liquid <= q`. Outside that domain the
  unclamped quotient's derivative with respect to `q`,
  `-liquid/(q + 1e-20)^2`, can be large.

## NOT APPLICABLE

None of the 26 requested inventory rows is I/O-only, print-only or obsolete.
`D_average_factor` is currently unused in ICON and remains in the requested
numerical scope.

## UNCOVERED

- The alternate rain header was preprocessed and diffed. It was not separately
  compiled on Cray, and shares every executable statement with the tested arm.
- The state bank covers the initialized physical coefficient domain, plus
  finite limiter crossings. Uninitialized liquid-water fits, invalid array
  indices, non-finite inputs, and non-positive diameters for the log-based
  geometry helpers are outside the tested model-call domain.
- ICON's alternative rain coefficient selections are initialized upstream of
  the requested helper. The bank uses the default rain coefficient set and
  covers both sides of its threshold and the tie. The helper takes the
  coefficients as arguments.
- The invalid CCN selector is represented by type 2. All other unsupported
  positives reach the same default arm. The only source cloud particle has
  unit mu (`mo_2mom_mcrph_main.f90:281`), so the other mu cases invoke setup
  directly with source particle mu values.

## RESOLVED VOTES

Decisions P1–P4 and P16 are recorded in the [round 2 votes table](RULES.md#votes).

- **Smoothing scale:** use the normalized-log summand magnitudes for the
  diameter's lower clamp and the unit fraction for the liquid-water lower
  clamp. Both use the existing positive-part width. The upper clamps use the
  limiter width. Rain shape uses the exact source switch at every width (P16).
- **Fixture grid:** 13 mass points per default species across its source mass
  bounds; both active gscp7 fit particles at and around clamp edges; indexed
  ratios below zero, around the clamps and above one; both rain arms, nearest
  representable threshold neighbors, and points in the former smoothing band.
  Moment and CCN cases exercise every source arm with representative values. The non-unit
  cloud cases use the other default particle mu values. The extra unit-mu
  case uses the ice nu/x_max to check the general analytic expression.
- **Host API:** return coefficient outputs as mappings, take CCN's module
  `wcb_min` explicitly and report invalid positive CCN codes as `ValueError`.
  Matrix outputs group independent coefficients by field with the same
  per-entry source arithmetic. Only the bitwise test replaces `LOG10` with
  the glibc hook.
- **Gradient check:** use relative input perturbations, the existing
  1e-7 step / 1e-6 absolute / 1e-3 relative check, and require finite nonzero
  derivatives on cells that move under each width. The parent FD sweep may
  replace a single-step result only when its errors converge to the AD result.
