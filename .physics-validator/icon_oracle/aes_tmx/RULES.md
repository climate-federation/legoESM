# ICON AES TMX vertical diffusion port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `src/atm_phy_aes/tmx/mo_tmx_smagorinsky.f90`,
`mo_tmx_numerics.f90` (compiled whole), and VERBATIM extracted routines of
`mo_vdf_atmo.f90` and `atm_dyn_iconam/mo_nh_vert_interp_les.f90` (`extract.py`: span
sha256 per routine, file sha256 pinned; `banked/extract_manifest.txt`), libiconmath
a66ba16b `mo_math_utilities.F90` (`tdma_solver_vec`), `mo_aes_thermo.f90`. gfortran
10.2.0 `-O0 -ffp-contract=off` (oracle), a `-fdefault-real-8` control build and a
`--coverage` build; all three bitwise equal on every banked output (job 11795067).
Harness: `oracle_wrapper.f90` (BIND(C) entries), `stubs.f90` (framework types only, no
arithmetic), `fixtures.py`, `run_oracle.py`, `scripts/cluster/icon_physics/build_run_tmx_oracle.sbatch`.
Port: `packages/atmosphere/legoesm/atmosphere/physics/turbulence/icon_tmx.py`.
Bitwise configuration: x64, glibc `pow` via the `_pow` hook (the compare also passes
without it on this node), `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules

The NWP graupel table (`../graupel_1mom/port/RULES.md`) and AES A1 (`../aes_muphys/port/RULES.md`:
every REAL exponent is a glibc `pow` call at -O0) apply, plus:

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `(dzh*area)**0.33333_wp`, `**2._wp`, `**4._wp`, `(p0ref/p)**rd_o_cpd` | real(8), -O0 | `_pow` hook |
| T2 | `MAX(a,b)` / `MIN(a,b)` | gfortran 10.2 -O0 emits one `maxsd`/`minsd` per site, `(p > q) ? p : q` / `(p < q) ? p : q`, but WHICH operand is `p` is the compiler's choice per call site (`banked/minmax_sites.txt`, disassembly): `MAX(eps_louis, mp)` -> `p = mp`; classic `MAX(0, x)` -> `p = x`; `MIN(1, f)`, `MAX(1 - Ri rPr, .)`, `MIN(max_turb_scale, .)`, `MAX(km_min, .)` -> `p` = first operand. Helpers: compiled probe `banked/probe_minmax.npz` (two-variable MAX/MIN, NaN, +-0, +-inf) | `icon_switches.fmax_gf10/fmin_gf10(p, q)` with `p` per site (hard), `Switches.max` (smooth) (V24; site order from the binary, round 3). Observability: an input distinguishes the order at `MAX(0, x)`, `MIN(1, f)`, `MIN(max_turb_scale, .)`, `MAX(km_min, .)` and `MAX(1 - Ri rPr, q)` (nan_* cases incl. an area-0 / N2-0 column giving q = NaN with 1 - Ri rPr = 1; one-site `--swap-site` controls must differ); at `MAX(eps_louis, mp)` none can (only mp = NaN differs, which also multiplies the root; eps > 0, no signed-zero tie), its control must stay bitwise (round 4 claimed the Louis MAX unobservable too: refuted by codex round 5) |
| T3 | `tdma_solver_vec` (libiconmath) | no pivoting, no clamp | `thomas_solve(..., operation_order="icon_tdma")`: `c'=c/b`, `d'=d/b`, `m=1/(b-c'a)`, `c'=c*m`, `d'=(d-d'a)*m`, back sweep `x=d'-c'x(k+1)` (vote V3) |
| T4 | vertical loop sum (`compute_internal_energy_vi`) | sequential, top to bottom | Python loop over levels from 0 |
| T5 | `jk = 2..nlev` loops writing half levels; boundaries copied (`kh(1)=kh(2)`) | Smagorinsky_model, Assign_constant_eddy_viscosity | interior slice + `_pad_ends` |
| T9 | `SQRT(y)` of the stability terms | `y >= 0`; `y = 0` at zero shear | `_sqrt0`: value bitwise `jnp.sqrt` (signed zero, NaN kept), derivative 0 instead of `inf` at `y = 0` (vote V19) |
| T6 | `brunt_vaisala_freq` leaves levels 1, nlevp1 unwritten | oracle wrapper zero-initialises | port returns 0 there (pinned init in both, RULE 6 trap) |
| T7 | ICON constants | mo_physical_constants / mo_granules_phys | `constants.g_icon`, `R_d_icon`, `p0ref_icon` (turbdiff block, byte-identical, V4); `cpd = constants.c_pd`; `cvd = cpd - rd`, `rd_o_cpd`, `rgrav` folded in Python (same IEEE ops as the PARAMETER folds; bitwise confirmed) |
| T8 | `compute_internal_energy` | mo_aes_thermo `internal_energy(.., 1, 1)` | repo `icon_aes_graupel.internal_energy` (renamed public; no duplicate, RULE 4) |
| T10 | `minlvl=2,maxlvl=nlev,lhalflvl=.TRUE.` and two diagonal boundary additions | mo_vdf.f90:1708-1764, w on interior half levels, nlev >= 3 | slice the active unknowns and shift the origin of both coefficient arrays by one when calling `diffusion_matrix`; add the top and bottom terms in ICON's order, call `diffuse_vertical_implicit`, then pad the two untouched interfaces with zero |
| T11 | edge `Km * inv_dual_edge_length * (w_2 - w_1)` | mo_vdf.f90:1449-1493, precomputed edge differences and inverse length supplied separately | multiply the two factors in source order before taking the vertical difference. Keep the top unary minus and bottom `dwdn - stress * inv_maire`; pass the existing `tot_tend` to the chosen solver |
| T12 | six instances of `x**2._wp` in `compute_shear` | mo_vdf_atmo.f90:1459-1473, gfortran 10.2.0 at `-O0 -ffp-contract=off`; `objdump -dr oracle_wrapper.o` shows six `R_X86_64_PLT32 pow` relocations in `oracle_shear` | apply T1 at each site, then left-associative diagonal/off-diagonal sums and trace |
| T13 | sequential diagnostics and invariant tendency assignment inside the loop | mo_vdf_atmo.f90:594-607, inputs fixed across levels | accumulate `ctgz * rho * dz` and `dissip_ke` top to bottom; compute the invariant internal-energy tendency once, using division |
| T14 | vertical interpolation of edge shear after cell averaging | mo_vdf_atmo.f90:1624-1644, full-level cell averages supplied | reuse the linear interior operation from `full_to_half`; initialize the two unused diagnostic endpoints to zero |
| T15 | full-level Km/Kh copy with lowest-level override | mo_vdf.f90:540-562, static `use_km_const` | take interfaces 2..nlev and append surface values, or the constant pair in the constant branch |
| T16 | `Compute` diffusion dispatch and energy update | mo_vdf.f90:240-272, supplied diagnostics and surface fluxes | advance qv/qc/qi and optional CO2, convert the diffused energy with updated moisture, solve for the edge tendency and reconstruct the cell tendencies, advance w, then heat using the updated cell winds |
| O1 | routines in modules with unbuildable deps (memman, mo_intp) | verbatim span, sha256 checked | `extract.py` |
| O2 | framework types (`t_patch`, `t_domain`, `t_fld`, `t_vdf_atmo_config`) | no arithmetic | `stubs.f90` |
| O3 | `Compute_diffusion_hydrometeors` / `_temperature` vertical glue | transcribed in `oracle_wrapper.f90`, each line cited to mo_vdf.f90 | port `vdiff_tracer` / `vdiff_temperature`; horizontal terms (:838-875, :1124-1157) belong to the dycore |
| O4 | V41 column loops and call sequence | one block, cited `@icon FILE:START-END` spans, real compiled numerics | `check_transcription.py` compares the executable glue to the cited source after whitespace/comment normalization and explicit adapters for supplied horizontal contractions, array/pointer arguments, init and process calls |
| O5 | horizontal loops of `mo_vdf.f90` (:835-875, :1116-1159, :1324-1430, :1482-1490, :1774-1893) and the call sequence `mo_vdf_atmo.f90:364-430` | the wrapper's locals carry ICON's names; one block, no halo | `extract.py` writes the line ranges byte for byte to `*.inc`, `oracle_horizontal.f90` `#include`s them; no hand transcription |
| T17 | neighbour sums (`cells2edges/verts_scalar`, `rbf_vec_interpol_*`, `geofac_div`, `e_bln_c_s`) | real `mo_icon_interpolation_scalar.f90`, `mo_intp_rbf.f90` and libiconmath | `operators_icon.nsum` (`jnp.sum`; order verified only for eager x64 CPU under the strict flags); an all `-0.0` sum gives `+0.0` (vote Z) |
| T18 | pentagon vertices | ICON repeats a valid neighbour index with coefficient 0 | repo pads with -1 and masks; `horizontal.py::setup` substitutes the last valid index for the oracle |

## Scope (vote V7)

Ported (stage 1: 22 of the 90 inventory routines fully, 2 vertical parts, `prepare_diffusion_matrix_mp` covered in working precision only (its mixed-precision build is not oracle-tested); inventory notes say which):
`Smagorinsky_init` (`compute_mixing_length`, `compute_scaling_factor_louis`), `Smagorinsky_model`,
`stability_term_classic`, `stability_term_louis`, `diffuse_vertical_explicit`,
`diffuse_vertical_implicit`, `compute_flux_x`, `compute_static_energy`,
`compute_temp_from_static_energy`, `compute_geopotential_height_above_ground`,
`compute_internal_energy`, `compute_temperature_from_internal_energy`,
`compute_internal_energy_vi`, `get_virtual_potential_temperature`,
`interpolate_eddy_viscosity2cell`, `prepare_diffusion_matrix_wp` / `_mp` (same body),
`Assign_constant_eddy_viscosity`, `temp_to_energy` / `energy_to_temp` dispatch,
`Update_energy_tendencies` (transcribed oracle, O3), plus the vertical parts of
`Compute_diffusion_hydrometeors` / `Compute_diffusion_temperature`.

Stage 2 column scope (V41.1), with the oracle entry points in `oracle_wrapper.f90`:

| ID | ICON routine and source span | JAX kernel | Compiled oracle entry |
|---|---|---|---|
| P1 | `mo_vdf.Compute_diffusion_vert_wind:1594-1914`, vertical and supplied horizontal summand | `vdiff_vert_wind` | `oracle_vert_wind` |
| P2 | `mo_vdf.Compute_diffusion_hor_wind:1200-1590`, vertical edge column with supplied gradient factors, surface stress and horizontal tendency | `vdiff_hor_wind` | `oracle_hor_wind` |
| P3 | `mo_vdf_atmo.compute_shear:1417-1480`, pointwise | `compute_shear` | `oracle_shear` |
| P4 | `mo_vdf.Update_diagnostics:347-572`, full-level Km/Kh | `update_viscosity_diagnostics` | `oracle_viscosity_diagnostics` |
| P5 | `mo_vdf_atmo.Update_diagnostics:480-623`, column energy diagnostics | `update_column_energy_diagnostics` | `oracle_column_energy_diagnostics` |
| P6 | `mo_vdf_atmo.Compute_diagnostics:182-475`, vertical chain with supplied cell shear and stress divergence | `compute_column_diagnostics` | `oracle_column_diagnostics` |
| P7 | `mo_vdf.Compute:182-281`, diffusion and heating sequence (:240-272) | `tmx_column_step` | `oracle_column_step` |

The shared dycore helper supplies horizontal shear/deformation and grid operators per V41.4.
The inventory marks framework routines, dead routines and surface routines under V41.2,
V41.3 and V41.5. P7 receives the start-of-step diagnostics and surface fluxes, then calls
the supplied edge-to-cell reconstruction after the P2 solve. The fixture reconstruction
uses the solved edge tendency for u and a supplied column for v.

SKIPPED, surface (fixed decision: surface fluxes come from the repo's surface/land code):
`mo_tmx_surface.f90` (all 12: land/ocean/ice tile bulk fluxes, roughness, tile aggregation —
none supplies an in-column quantity; TMX consumes only the aggregated surface fluxes, which
enter the port as `shfl/ufts/ufvs/evapotrans`), `mo_vdf_sfc.f90` (9: the surface process
wrapper around the same tile fluxes), `mo_vdf_diag_smag.f90` (11: surface-layer diagnostics
and Louis exchange coefficients for the tiles; the in-column Louis factor of the Smagorinsky
closure is in `mo_tmx_smagorinsky` and is ported).

NOT PORTED, framework: memory/field-container routines (`mo_vdf_atmo_memory`,
`mo_vdf_sfc_memory`), OO constructors / `Init` / `Compute` dispatch that only move pointers.

## Horizontal terms (stage 3)

Port: `turbulence/icon_tmx_horizontal.py`; oracle: `oracle_horizontal.f90`; fixtures and run:
`horizontal.py`; compare: `port/compare_horizontal.py`; bank: `banked/horizontal` (80-cell
icosahedral `grid.npz`, 7 levels, terrain-dependent layer thickness; cases `smooth`,
`scaled_floor`, `rest`, `band`).

- Oracle, default-real-8 and coverage builds bitwise equal; the stage-1 and stage-2 banks are
  reproduced bitwise by the extended build (gate in the build script).
- Port at the hard limit with `icon_exact=True`, x64 eager, strict flags: 82 of 84 arrays bitwise;
  `rest/vt_e` and `rest/grad` differ in the sign of zero only (T17). Controls: a flipped 2/3 divergence sign,
  a transposed gradient tensor (seen only in `grad`; the shear and its trace are symmetric) and the
  corrected edge-to-vertex distance both fail.
- Executed lines: 100 % of the extracted `mo_vdf_atmo` routines and of `oracle_horizontal.f90`.
- KNOWN DIFFERENCE `icon_exact` (module docstring): edge-to-vertex distance in the `w` diffusion.
- UNCOVERED: more than one block, halo exchange, limited-area boundaries, mixed precision, OpenACC,
  and ICON's own construction of the cell RBF coefficients (`mo_intp_rbf_coeffs.f90:805-1178`; the grid
  builder uses its stencil, Gaussian kernel and scale, tested by convergence, not against compiled ICON).

| id | question | Claude | GLM | codex |
|---|---|---|---|---|
| Q1 | edge-to-vertex distance by default, ICON's under the exact setting | A | A | A |
| Q2 | 80-cell grid (A) vs 320 (B) | A | A | B |
| Q3 | cell RBF coefficients in `ICONGrid` | A | A | A |
| H1 | `icon_exact: bool = False` (A) vs another name (B) | A | B | A |
| H2 | `ICON_TMX_HARD_LIMIT` stays widths-only | A | A | A |
| H3 | bank the grid with the fixtures | A | A | A |
| H4 | `c2e2c2e`, `rbf_vec_coeff_c1/c2` (icon4py names) | A | A | A |
| H5 | verbatim line ranges (A) vs transcription (B) | A | A | A |
| H6 | fourth case inside the smoothing band (B) | B | A | B |
| H7 | per-row stored gaps, coverage asserted | A | A | A |
| Z | sign of zero as its own asserted class (A) | A | A | A |

## Evidence

- Oracle builds (job 11795067, worktree 953dfe3875; re-run job 11795185 at a0b3644e51 with all
  three source trees pinned and clean: every array bitwise to the bank; first banked by job 11793892): oracle, no-flag control and coverage builds
  BITWISE on all 11 cases (`default`, `dt30`, `explicit_static`, `classic`, `louis_land_ice_off`, `louis_land_off`, `louis_ice_off`,
  `km_const_scaled`, `fine_grid`, `nan_signed_zero`, `nan_signed_zero_classic`; 24 columns x 40 levels each;
  the nan_* cases are hard-limit only, NaN compared by position). `banked/manifest.txt`.
- Port vs oracle, hard limit: all arrays BITWISE in eager (op-by-op) execution, with the glibc pow
  hook and with XLA's pow (both asserted by `tests/atmosphere/physics/turbulence/test_icon_tmx.py`; NOT run by the GitHub CI jobs, which skip this directory: V25, coordinator item). Under `jax.jit` only the closure's agreement to
  rtol 1e-13 is tested; bitwise is not claimed for jitted execution. Mutant control (repo normalised Thomas order instead of T3): arrays downstream
  of the implicit solve differ (the compare can fail; asserted in the same test file).
- Coverage (`banked/coverage.txt`, gcc 10.2 gcov -b -c): `mo_tmx_smagorinsky` 100 % lines,
  extracted `mo_vdf_atmo` routines 99 %, `mo_nh_vert_interp_les` routines 97 %, `mo_tmx_numerics`
  63 % (unexecuted = stage-2 edge/vertex helpers and `step_forward_explicit_euler`, not ported).
  UNCOVERED source arms: `brunt_vaisala_freq` without `opt_rlstart` (mo_nh_vert_interp_les :117,
  ICON's TMX always passes it); `tdma_solver_vec` callers in libiconmath other than the TMX one.
  Untaken gcov branches otherwise are gfortran array-descriptor branches on subroutine headers.
  MIN/MAX are branchless at -O0, so their arms were counted on the banked inputs instead: every
  arm is taken (classic `MAX(0,x)` both, Louis `MAX` both, `MAX(km_min, .)` both, `MAX(1e-28, mp)`
  floor binds on the zero-shear cells, mixing-length `MIN` both only thanks to `fine_grid`);
  `MIN(1, f)` never takes the `1` arm except at `Ri = 0` ties (f <= 1 identically).

### V41 development audit before stage-2 round 1

- The `DEV=1` run in `_icon_oracle_build/tmx/out/stage2_final` used ICON
  `7de853356c97db40d9f57105c58e72c3bf822cb0`, gfortran 10.2.0 and the original
  working-precision, default-real-8 and coverage build recipes. The two control builds
  matched the working-precision build byte for byte for Stage 1 and V41. The source audit
  passed all 41 cited spans. The audit test also changes the vertical-wind RHS prefactor
  and requires a rejection at `mo_vdf.f90:1708-1717`.
- Reused the 11 fixture cases (24 columns by 40 levels), with append-only wind and
  diagnostic inputs. Each of P1–P7 matched all 11 cases in x64 eager mode at the
  hard limit, with and without glibc `pow`. Counts in P1–P7 order are 22, 22, 22,
  22, 33, 99 and 208 arrays (428 total). Designed NaNs are compared by location.
  The P5 JIT internal-energy tendency differs from eager by `5.82e-11` on the
  direct dry-column test. Its JIT check uses a pre-subtraction energy-scale
  roundoff bound. The compiled-oracle gate remains bitwise.
- At the existing smooth defaults, P6 has 21 differing arrays out of 81 on the nine
  finite cases (`p6_smooth.log`). The largest gaps in `louis_ice_off` are 123.904 for
  `kh_ic`, 41.3013 for `km_ic`, and 39.2384 for `km_c` (kg m-1 s-1). Their peak
  occurs at the 0.502 ice-fraction column. Setting only the existing
  `comparison_rel_width` to zero reduces the maximum `kh_ic` gap in that case to
  1.92132 (`p6_ice_isolation.log`). These gaps use V41's full-level shear and
  diagnosed stratification. The existing Stage 1 gap table uses separate closure inputs.
- Seven independent controls ran through the hard gate and each returned a mismatch:
  reversed upper w boundary diagonal increment, reversed vn surface-stress sign,
  reversed the off-diagonal shear contribution, shifted full-level Km one interface,
  omitted layer thickness from the static-energy sum, substituted temperature for
  virtual potential temperature in Brunt–Väisälä, and bypassed diffused vapor in the
  step's temperature conversion.
- Coverage from the combined Stage 1/V41 fixture runs is 340/340 executable
  wrapper lines and 63.04% of `mo_tmx_numerics` lines. V41 cases execute both P2
  solvers, both P4/P6 viscosity branches, nonzero and zero P1 horizontal
  contributions, and the P7 three- and four-tracer paths.
- UNCOVERED for this stage are the ICON horizontal flux, edge/vertex, halo and RBF
  reconstruction operators, tile exchange and screen-level diagnostics, the
  mixed-precision matrix, and the OpenACC and distributed block paths. The fixture
  uses one block and supplied horizontal fields. The no-`opt_rlstart`
  `brunt_vaisala_freq` branch and the Stage 1 unused numerics remain uncovered.
- The DEV fixtures and provenance are in the run directory. The tests resolve
  `banked/stage2` by default and accept a DEV fixture directory through
  `ICON_TMX_STAGE2_FIXTURES`.

The P1 wrapper aliases `state` and `pwp1` because `mo_interface_aes_tmx.f90:224,228,252`
binds both to the same `w` time level immediately before calling `Compute`.

## RULE 5 switches (votes V8-V11, V14)

V41 adds no traced-state switches. Solver and constant-viscosity selection are static
configuration, and optional arguments are structural choices at trace time. P6 reuses the
existing smooth closure and hard-limit settings.

| switch | form at default | width field | kept hard (why) |
|---|---|---|---|
| classic `SQRT(MAX(0, 0.5 mp - rPr N2))` | `sqrt_positive_part_rel` C1 bridge, band `0.01 (0.5|mp| + rPr|N2|)` | `positive_part_rel_width` | |
| Louis `MAX(1 - Ri rPr, f)` | `max_rel` | `limiter_rel_width` | |
| `MAX(km_min, avg)` | `max_rel` | `limiter_rel_width` | |
| `ABS(Ri)` | `Ri tanh(Ri/0.01)` | `ri_abs_width` | |
| `fract_ice > 0.5` (use_louis_ice off) | C1 step, `comparison_rel_width` | `comparison_rel_width` | |
| `MIN(1, f)` | | | never binds (`f <= 1`) |
| `MAX(1e-28, mp)` | | | safety floor (division) |
| `MIN(max_turb_scale, .)`, `fract_land > 0.5` | | | grid / static mask, no traced state |
| `SQRT(0.5 mp f)` | | | continuous, not a switch; `_sqrt0` gives derivative 0 at mp = 0 (V19, supersedes V10) |

Stored gaps: `tests/atmosphere/physics/turbulence/icon_tmx_smooth_gaps.json`
(`port/smooth_gaps.py --write`, vote V13).

## Votes (author / GLM / codex; majority wins)

| id | question | author | GLM | codex |
|---|---|---|---|---|
| V1 | new module turbulence/icon_tmx.py | A | A | A |
| V2 | compile real smagorinsky/numerics/thermo/iconmath + stubs; verbatim extraction for mo_vdf_atmo, mo_nh_vert_interp_les | A | A | A |
| V3 | `thomas_solve` operation_order "icon_tdma", no clamp | A | A | A |
| V4 | constants byte-identical to turbdiff block; cpd = c_pd; derived folded in Python | A | A | A |
| V5 | seeded synthetic fixtures 24x40, dt 30/600, edge cases | A | A | A |
| V6 | bitwise 0 ULP x64 with XLA flags + glibc pow hook | A | A | A |
| V7 | stage-1 scope = column routines; horizontal = stage 2; surface skipped | A | A | A |
| V8 | switches to smooth / keep hard (table above) | A | A | A |
| V9 | icon_switches field names, 0.01 defaults, + ri_abs_width | A | A | A |
| V10 | `SQRT(0.5 mp f)` left as ICON; gradient tests away from mp = 0 | A | A | A |
| V11 | classic term as one C1 bridge `sqrt_positive_part_rel` (B) vs sqrt of smooth positive part (A, kink) | B | B | B |
| V12 | tests in tests/atmosphere/physics/turbulence/ | A | A | A |
| V13 | gaps per field + all-default, per case, per column, 5 outputs | A | A | A |
| V14 | gradient tests: check_grads + VJP differs from hard, FD-sweep fallback | A | A | A |
| V15 | test-suite bitwise subprocess + mutant asserted not bitwise ("CI" in the original wording; the GitHub jobs do not run it, V25) | A | A | A |
| V16 | port Update_energy_tendencies now (transcribed oracle O3, `dissipation_factor` field = ICON default 1.0, appended fixture draws, 0.6 in km_const_scaled) | A | A | A |
| V17 | add `fine_grid` case (areas 1e4..3e6 m2) so the mixing-length MIN takes both arms | A | A | A |
| V18 | keep `MIN(max_turb_scale, .)` hard (grid-only inputs) | A | A | A |
| V19 | masked root `_sqrt0` (value bitwise, derivative 0 at y = 0) for both stability terms + rest-state test (review round 1, both reviewers) | A | A | A |
| V20 | add `louis_land_off`, `louis_ice_off` (3 columns inside the fract_ice ramp) and perturb `qc_new`, `qi_new` | A | A | A |
| V21 | keep `MAX(1e-28, mp)` hard and the relative max_rel band (reviewer requests recorded, not adopted) | A | A | A |
| V22 | gradient tests: `||g - g_hard|| > 1e-6 ||g_hard||` | A | A | A |
| V23 | nlev >= 3 documented, no new error | A | B | A |
| V24 | gfortran 10.2 MIN/MAX rule: add `fmax_gf10`/`fmin_gf10` to icon_switches, used by TMX (B) vs rebuild with gfortran 8.5 (A) vs record difference (C) | B | B | B |
| V25 | CI step for the TMX tests in this PR (A) vs coordinator item (B) | B | B | B |
| V26 | floor-only stored gap on oracle km_ic (A) vs direct test only (B) vs new fixture (C) | A | A | A |
| V27 | NaN / signed-zero oracle cases (A) vs helper probe only (B) | A | B | A |
| V28 | smooth helper keeps NaN propagation although ICON's compiled `MAX(0, NaN)` = 0 (A, KNOWN DIFFERENCE) vs match ICON's 0 (B) | A | A | A |
| V29 | RETRACTED (premise refuted, see V30): float32 derivative overflow for 1e-28 < mp < ~1e-21: document + pin (B) vs reformulate the smooth form (A/C) | B | B | B |
| V30 | smooth default: 0.5 mp inside the homogeneous max_rel, convective branch without Ri (A) vs keep ICON form + document (B); measured fp32 JVP 7.2 / VJP 8.0 vs 14.4 at mp = 1e-10 | A | A | A |
| V31 | dissipation_factor < 1: keep ICON's update, document (1-f) KE leaving the budget + closure test (A) vs also return the residual (B) | A | A | A |
| V32 | float32 underflow of 0.5 mp q in very stable layers: document (B) vs reformulate as product of roots (A) | B | B | B |
| V33 | width C1 bounds in validate_config: limiter_rel_width < 2, positive_part_rel_width <= 1 (A) vs document only (B) | A | A | A |
| V34 | float32 forward-mode tangent of the classic bridge NaN once dx/(0.01 scale) overflows (scale < ~3e-37 |dx|; measured x=5e-38, scale=1e-35, dx=100; reverse mode finite): custom_jvp (A) vs document + pin the finite side (B) | B | B | B |
| V35 | energy test with the fixture's independent cvair (ICON snapshots cvair before two-moment microphysics, mo_aes_phy_main get_cvair) and the increment at the diffused moisture (A) vs cv from the old moisture (B) | A | A | A |
| V36 | compare_port: finite outputs required on both sides for every non-nan_* case in both modes (A) vs NaN-position matching everywhere (B) | A | A | A |
| V37 | float32 forward-mode NaN of `abs_tanh` at a tiny accepted width (dx/w overflow times sech^2 = 0): double-where saturation at |x/w| > 20 in the core helper (A) vs local to TMX (B) vs document (C) | A | A | A |
| V38 | run_oracle: non-finite oracle output outside nan_* cases fails before the fixture is written (A) vs log only (B) | A | A | A |
| V39 | CI for the ICON port tests: step for TMX in this PR (A) vs one separate PR adding a single job for all ICON port suites after a GitHub-runner bitwise portability check (B) vs non-bitwise TMX tests only (C); supersedes V25 | B | B | B |
| V40 | float32 forward-mode NaN of `abs_tanh` at x = 0 and of `sign_tanh` where tanh rounds to +-1 (dx/width overflow times a zero factor): custom_jvp with tangents (tanh y + y sech^2 y) dx and sech^2(y) dx / width, sech^2 = 1/cosh^2 on the masked y (A) vs document (B) | A | A | A |

| id | decision | Claude | GLM | codex |
|---|---|---|---|---|
| V41.1 | Port P1–P7 as column kernels with explicit horizontal inputs | A | A | A |
| V41.2 | Mark framework construction, initialization, dispatch and memory routines and the forward-Euler stub as not applicable. P7 covers the column sequence of `mo_vdf.Compute`. | A | A | A |
| V41.3 | Mark five routines with no call sites in ICON 2026.10 as not applicable | A | A | A |
| V41.4 | The shared dycore helper owns ICON triangular-grid horizontal operators. GLM and codex noted that `sync_uvml_s` performs surface-stress halo sync and gets that reason in the inventory. | A | A | A |
| V41.5 | The repo surface/land code owns the surface group. GLM and codex noted that each inventory note should name the routine's actual role, including tile handling, screen-level diagnostics and framework setup. | A | A | A |
| V41.6 | Compare against source-cited Fortran column glue calling the compiled ICON kernels. GLM requested a transcription-diff check, implemented in O4. The codex vote scopes bitwise agreement to the transcribed column sequence. | A | A | A |
| V42.1 | Keep the seven public column-kernel names listed under stage-2 scope | A | A | A |
| V42.2 | Pass the edge w difference and inverse dual-edge length separately to preserve ICON's product order. Pass a wind-reconstruction callable and an optional CO2 state/flux pair to the column step. | A | A | A |
| V42.3 | Reuse the 11 stage-1 cases (24 columns by 40 levels) and append seeded inputs. Odd seeds exercise CO2. The default case omits P1 horizontal forcing. | A | A | A |
| V42.4 | Add `--stage2`, `--routine` and `--mutate-stage2`. Mutants require the hard gate. Tests use `banked/stage2` or `ICON_TMX_STAGE2_FIXTURES`. | A | A | A |
| V42.5 | Use `rtol=atol=1e-13` for eager/JIT parity. For P5 use the pre-subtraction energy scale to bound roundoff. | A | A | A |
| V42.6 | Set the four inventory flags for the hydrometeor and temperature diffusion routines to true. Use the same horizontal-part disposition (V41.4) for those two routines and both wind routines. | A | A | A |
| V42.7 | Document the P6 smooth-default gap. The existing per-switch stored gaps and tests remain at the closure-kernel level. | A | A | A |

## Review record

### Stage-2 round 1

Merge `4372532fb4` resolved the conflicts by keeping the union of both sides.
GLM SHIP and Claude SHIP. The post-merge run had 8,171 passes and three failures.
The same three failures are tracked in #3009 and reproduce on main `f0ed885b76`.

GLM FIX findings on `87e8a40b9e`:

1. **Accepted (F1, also Claude R1).** The port and oracle return only the edge
   tendency. ICON reconstructs cell tendencies and updates the cell wind states
   in `mo_vdf.f90:1565-1576`.
2. **Rejected.** RULE 5 keeps the smooth default. The P6 gap is recorded under V42.7.
3. **Rejected.** `wgtfac_c[:, 1:-1]` pairs interface `m` with `S[m]` and `S[m-1]`,
   matching `mo_vdf_atmo.f90:1620-1640`. The transcription audit covers this interpolation.
4. **Accepted as documentation (F4).** Document the supplied horizontal tendency's
   shape, ignored boundary interfaces and caller-owned averaging, and the `jk+1`
   shift in the viscosity diagnostics.
5. **No change.** `div_c` is a supplied input.
6. **No change.** Both solver branches are tested and `solver_type` is static.
7. **Rejected.** `jnp.sum` would change ICON's sequential summation order and break
   bitwise agreement.

The `DEV=1` rebuild in `_icon_oracle_build/tmx/out/stage2_fix1` audited 40 ICON
source spans. All seven column routines matched across the 11 cases in x64 eager
mode at the hard limit with either power implementation (406 arrays). The
default-real-8 and coverage builds matched the working-precision build bitwise.
The hard gate rejected each of the seven mutants.

### Stage-1 rounds

Round 1 (head 22f41e5df8): codex FIX, GLM FIX.
- Both: infinite derivative of the stability roots at zero shear -> V19 (`_sqrt0`) + rest-state test.
- codex: unused boundary products in the diffusion matrix could carry NaN into gradients -> only the
  levels ICON reads are multiplied (bitwise unchanged). km_c gradient test toggled two switches ->
  direct `MAX(km_min, .)` test. Ice comparison had no banked gap, `qc_new`/`qi_new` equal to the
  old values -> V20. Conservation only at the hard limit -> tracer mass and energy-variable budgets
  at the smooth default, both solvers, both energy types. Bitwise only with the pow hook -> both
  modes gated; jit bitwise not claimed. gfortran 10.2 NaN rule -> marked UNCOVERED (T2; closed in round 2 by the probe, V24). `_mp` and
  minlvl=2 marked not oracle-tested in the inventory. compare_port exits 1 on mismatch/empty bank;
  mutant test names the implicit-solve outputs that must differ.
- Not adopted (V21): smoothing the `1e-28` division floor (codex), an absolute minimum band for
  `max_rel` (GLM): kept per V8/V9; the relative band does collapse to a near-hard kink where both
  operands are small (Louis crossover at f ~ 1e-3, km near km_min), gradient finite there.
Round 2 (head 8400d9dc7e): GLM FIX (HIGH: could the smooth Louis MAX make the root's argument
negative?). No: `max_rel(a, b) >= max(a, b)` (inside the band `b + u^2/(2w) - a = (d - w/2)^2/(2w)
>= 0`), and `b` = quartic >= 0; test `test_louis_root_argument_never_negative` added.
- GLM LOW items not acted on: multi-step drift of the one-signed smoothing bias (needs a driver
  lane; stage 2 / wiring); the 1.1e-2 K per-step gap is recorded instead.
Round 2 (head 8400d9dc7e): codex FIX. Fixed (commit "review round 2 fixes"): Ri division via
`stable_div` (no 1/floor**2 in the fp32 derivative); `brunt_vaisala` computes interior `th_ic`
only; gfortran 10.2 MIN/MAX probe compiled and banked -> it differs from the gfortran 8 helper on
16 NaN / signed-zero pairs -> `fmax_gf10`/`fmin_gf10` (V24), T2 now gated bitwise; per-build
`$OUT/build` dirs; `cvair` docstring units; `_mp` marked not ported. Not adopted: band collapse
of the classic root at mp = 0 / N^2 -> 0- (the |N| kink is physical, gradient finite, rest-state
test); eps-floor smoothing (V21); an isolated km_c stored-gap arm (covered by the direct km_min test).
Round 3 (head bd0273591a): GLM SHIP (MED-verify: interior th_ic is linear in `wgtfac_c` in ICON,
mo_nh_vert_interp_les full2half; confirmed, no change). codex FIX:
- `sqrt_positive_part_rel` returned 0 for NaN -> NaN in both width modes, test.
- floor and Louis MAX share `limiter_rel_width` -> floor-only stored gap on the oracle's km_ic
  (`km_floor`, V26); 1 banked column enters the band (louis_ice_off, 8.8e-7), count pinned.
- operand order at call sites unobservable on finite fixtures -> `nan_signed_zero(_classic)` cases
  (V27). COUNTEREXAMPLE: the classic case showed `MAX(0, NaN) = 0` in the oracle while the probe
  rule gave NaN; the disassembly shows gfortran chose the operand order per site (T2 revised,
  `banked/minmax_sites.txt`), port repaired at `MAX(0, x)` and `MAX(eps_louis, mp)`; a
  `--swap-minmax` control must fail. The eps site's order is not observable in any output
  (a NaN mp also multiplies the root), it follows the binary.
- build refuses dirty ICON / iconmath trees. Inventory `step_forward_explicit_euler`: codex said it
  advances the state; refuted, its body is `Compute()` and a `!TBD` comment (note sharpened).
- GLM LOW not acted on (head moved for codex items): extreme `|1 - Ri rPr|` sweep, fp32 test at
  N2 = 2e-2 (Ri divides by `MAX(1e-28, mp)` through stable_div; covered by the derivative form).
Round 4 (head 0d8b834ca8): codex FIX.
- float32 `dRi/dmp` overflow just above the 1e-28 floor -> KNOWN LIMITATION in the docstring,
  window pinned by an fp32 test (V29).
- `sqrt_positive_part_rel`: `x = 0, scale = inf` gave NaN, a NaN scale gave 0 -> bridge masked to
  the open band, NaN x or scale surfaces (V28); test. The round-3 rationale "ICON's
  SQRT(MAX(0, NaN)) is NaN" was refuted by the binary (it is 0): recorded as KNOWN DIFFERENCE (V28).
- the global swap control could pass while single sites regress -> `--swap-site` per call site;
  NaN-area classic column added so `MIN(max_turb_scale, .)` is observable; the two sites no input
  can distinguish are asserted bitwise under their swap.
- `--widths default` skipped the hard-only nan_* cases; gap JSON refuses non-finite values.
Round 5 (head c1c97f2e1e): GLM SHIP (its calm-column counterexample Ri = 0/0 does not occur:
the denominator is MAX(eps, mp) = eps > 0). codex FIX:
- the Louis `MAX(1 - Ri rPr, q)` IS observable (q = NaN from a NaN / infinite Louis factor with
  Ri = 0, finite mixing length) -> area-0 / N2-0 column, its swap control must differ; T2 corrected.
- `smooth_gaps` wrote the committed table without the non-finite guard -> `write_gaps` strict + test.
- dissipation_factor = 0.6 leaves 40 % of the KE loss outside the heat budget (ICON behaviour) ->
  contract comment, docstring, closure test (V31).
- the V29 fp32 test pinned only forward mode -> measured both modes: gradients are finite but WRONG
  well outside the window (cancellation), V29 retracted; smooth default reformulated (V30), fp32
  vs fp64 derivative test at 1e-3, positive-homogeneity test of the smooth MAX.
Round 6 (head ef1c1fa94c): GLM SHIP (riders: mp < 0 and mp = 0 with |N2| = inf differ only on
unreachable inputs; the near-neutral max_rel blend is the voted smoothing, gap stored). codex FIX:
- fp32 quartic-branch dRi/dmp overflow just above the floor: the window V30 voted to document; not
  re-opened.
- fp32 underflow of 0.5 mp q in very stable layers -> documented KNOWN LIMITATION (V32).
- the V31 closure test discarded the temperature outputs -> asserts cvair dT = heating and the
  returned new temperature.
- RULES.md said "gated in CI": false (GitHub jobs skip this directory, V25) -> wording corrected.
Round 7 (head c7b6764a9b): GLM SHIP. codex FIX: `icon_tdma` took the one-row shortcut from b's
length, not the broadcast system's (a singleton diagonal raised) -> broadcast length + residual
test (fails on the old code: ValueError); the three-build comparator now requires equal keys,
shapes and dtypes before comparing bytes (job 11795067 builds re-compared: BITWISE).
Round 8 (head 67caa414d6): GLM SHIP. codex FIX: widths beyond the C1 ranges re-expose cusps ->
validate_config bounds (V33) + tests; compare_port now fails on banked/port output-key mismatch and
dtype mismatch; the build pins and checks fortran-support (f15d8eb5e6, clean) like ICON / iconmath.
Round 9 (head 12aca77329): GLM SHIP (its NaN / negative width concern is covered by the shared
`validate_smoothing_width`). codex FIX: kernels now validate their static config themselves
(`_switches`), test through `eddy_viscosity_to_cell`; mixing length's surface 0/0 at
smag_constant = 0 keeps ICON's value but no gradient (old code: NaN d/dsmag_constant through the
interior sum; test); compare_port fails on any output-schema mismatch in every mode before writing
gaps. Both new tests fail on the round-9 head.
Round 10 (head 859a9a7f00): GLM SHIP. codex FIX: module registered in `param_collector.SPEC_MODULES`
(drift test: icon_tmx gone from the diff; the remaining drift, frazil / clubb_mf / five / ifs_vdf,
fails identically on merge-base 00adb26c3f, not this port); energy contract narrowed: heat uses
ICON's cvair denominator, so internal energy changes by heating * cv_new / cvair when moisture
diffusion changed cv (test); smooth-mode compare fails on non-finite gaps without --gap-json;
`eddy_viscosity_tmx` validates config before the constant-viscosity dispatch (test).
Round 11 (head 3ef73d2e61): GLM SHIP. codex FIX: compare_port's per-array gap (`column_gap`) treats
any non-finite value on either side as an inf gap in smooth mode before the bitwise shortcut
(matched NaN / inf no longer pass; unit test); the moisture-changed-cv energy test now builds
cv_old / cv_new from the fixture's old / diffused moisture (ICON's formula, repo
`internal_energy`) and measures the increment as internal energy at the new moisture (the
round-10 test rescaled by an invented cv); the stored-gap test requires the same arms, outputs
and column shapes as the table.
Round 12 (head 6eaae757e5): GLM SHIP. codex FIX: float32 forward-mode overflow of the classic
bridge in the subnormal-adjacent range (measured; documented + finite side pinned, V34); the energy
test now uses an independent cvair (ICON's snapshot semantics, V35); hard mode also refuses
non-finite outputs outside the nan_* cases (V36).
Round 13 (head 03b4aa02a9): GLM SHIP. codex FIX: the non-finite gate now fails every mode for
finite fixtures, including --mutant / --swap-site (old: hard-mode controls could exit 0 on a NaN);
the source-text assertion is replaced by a behavioural test (NaN in a copied finite fixture,
modes hard / --mutant / default), which fails on the round-13 head in the hard and --mutant arms.
Round 14 (head 5f2d16c319): GLM SHIP. codex FIX: `abs_tanh` (core, also used by the e3sm_cam and
mcfarlane GWD schemes) saturates to sign(x/w) behind a double where for |x/w| > 20 (V37; value equal
to rounding, forward-mode regression); run_oracle refuses non-finite outputs outside nan_* (V38).
FINAL review (head e595594d43, review cap reached): GLM SHIP. codex FIX, one MED, recorded OPEN, not
fixed: `abs_tanh` float32 forward mode is still NaN at x = 0 when dx/width overflows (e.g. width
2e-19, tangent 1e21: 0 * inf in the product rule); same class as V34 (float32 forward-mode tangent
overflow at widths/tangents far from the 0.01 default; reverse mode finite). GLM noted `sign_tanh`
carries the same pattern (OPEN, not used by TMX).
Post-cap (coordinator, V40): `abs_tanh` / `sign_tanh` get custom JVPs that never form dx / width;
regression test (NaN on the V37 forms, measured) and check_grads order 2 (x64, eps 1e-6: the
default step fails plain AD of x tanh(x/0.01) the same way); custom vs plain-AD derivatives agree to
2e-16 (order 1) and 4e-14 (order 2). The 112 caller test files: 68 failed vs 64 on the V37 head; the
4 extra (bechtold SCM swap, ZM oracle column 36, CLUBB surface partials, GWD frozen-module sum) pass
on both trees when run alone (job 11797875), so they are load-dependent, not this change.
V40 review (head c0191ac12c): GLM FIX: abs_tanh's tangent formed y * sech^2 with y = x/width = +-inf
(e.g. float32 x = 1e20, width 2e-19) -> inf * 0; y is now masked beyond saturation (measured: old rule
NaN, new 1.0; regression added, fwd and rev). Tangents elsewhere unchanged (sech^2 = 0 there).
V40 review (head c0191ac12c), codex FIX: (1) same as GLM's, fixed above; (2) `sign_tanh`'s VJP divided the
cotangent by width before sech^2 (float32 cotangent 1e21, width 2e-19 -> inf; true 1.87e27); the slope
sech^2/width is now formed first (measured: old inf, new 1.8715e27; VJP regression added).
Inventory recount: 22 routines fully ported (not 23 as written earlier; `prepare_diffusion_matrix_mp` is
covered in working precision only), 2 vertical parts; smoothed-routine notes now say bitwise at the hard limit.
V40 confirm round (head d9f71bb320): GLM SHIP. codex FIX, one MED recorded OPEN, not fixed (review cap):
slope-first scaling in `sign_tanh` can underflow at huge widths (float32 width 1e35, seed 1e35: true
3.7e-13); widths in use are static ~1e-2, so this is the mirror image of the fixed small-width overflow.

## User decision 2026-12-17 (wiring)

"Dycore 3D shear": the shear production / horizontal deformation TMX consumes comes from each repo
grid's own operators, as for ICON NWP turbulence, via ONE shared grid-generic helper (cell-centre
hdef2 + hdiv from existing operators) being built on feat/icon-physics-turbdiff; this port does not
build its own. The dycore supplies the horizontal inputs to the V41 column kernels.
TMX wiring and the driver-lane multi-step drift test start once that helper lands.

## User decisions 2026-12-22 (ICON-grid model) and how they fit the one of 2026-12-17

TMX goes into the ICON-grid model first, conserving by default; one setting (`icon_exact`) restores
ICON's exact behaviour. The 2026-12-17 decision stands for the default: horizontal deformation comes
from the shared helper (`grids/horizontal_kinematics.py`). ICON's own gradient-tensor shear
(`icon_tmx_horizontal.horizontal_diagnostics`) is the `icon_exact=True` form. Nothing selects either
yet; the wiring PR does. The diffusion tendencies were never covered by the helper.

Review of the horizontal port, round 1 (head 01b2b83e3c), codex FIX: (1) the compare skipped `grad`,
`shear`, `div_stress`; now compared, with the transpose control; (2) cell RBF coefficients had no
independent check; the test now verifies ICON's defining equations on both branches of the scale
formula; (3) partition test covers `c2e2c2e` and both coefficient arrays; (4) `icon_exact` moved to
the end of the config; (5) docstring claims narrowed.

Round 2 (head c2fe70ede1): GLM SHIP, codex FIX: (1) the distance control, its recorded gap and the
gradient test now leave `icon_exact` at the config's own default; (2) the gradient-tensor inventory note
names its sign-of-zero difference; (3) the tangential-wind call passes ICON's `opt_rlend` (outputs
unchanged); (4) the RBF scale below 125 m is tested.
Round 3 (head adcfa87143): GLM SHIP, codex FIX: the sub-125 m case of the RBF system test underflowed
(coarse angles on a small sphere), so the scale formula is now tested directly; the inventory says the
interface normal wind is checked only through its vertical differences.
Round 4 (head 4f213e7331): GLM SHIP, codex FIX: Gaussian RBF rows that underflow (small sphere, few
cells) gave 0/0, as in ICON; those rows now use the kernel relative to the nearest edge, all other rows
are unchanged, and the system test has that case back. The evaluation-order claim is limited to the
verified configuration.
Round 5 (head e104d2ebd4): codex FIX: the relative kernel still gave 0/0 where the nearest edge is
perpendicular to the wanted component. Voted 3/3 (codex, GLM, Claude): the relative kernel is removed,
the weights are ICON's plain formula again, and a non-finite weight raises (test_rbf_underflow_raises).

## Conserving form (2026-12-23), votes on the wiring

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| W1 | TMX in the lane step: before the column physics (A), after its tendencies (B), inside the pipeline (C) | B | B | B | B |
| W2 | surface fluxes: bulk scheme's fluxes handed to TMX as boundary condition, not applied twice (A), applied by the pipeline (B), port ICON's TMX surface first (C) | A | A | A | A |
| W3 | evaporation mass: every layer's density follows its water (A), only the lowest layer gains the evaporated mass (B) | A, then B | A | B | B |
| W4 | scalar flux over terrain: edge thickness weighting (A), global correction (B) | A | A | A | A |
| W5 | same weighting for the wind tendencies (A), ICON's form (B) | B, then A | A | A | A |
| W6 | one PR (A), kernels first, wiring second (B) | B | B | B | B |

W3: Claude moved to B on codex's argument (turbulence swaps equal air masses) and because the user's
decision names the lowest layer. W5 is applied to the vertical wind as well (Claude, GLM).
codex note: the exact oracle form needs `icon_exact=True` AND `ICON_TMX_HARD_LIMIT`.

Round 1 (head 727c1cc125): codex SHIP (thickness for `w` too: A; two LOW), GLM FIX. Fixed: no test tied each
stress to its own side's thickness (`test_each_stress_carries_its_own_thickness`, which also separates the `w`
thickness from the `w` distance); half-level thickness is inverted on interior levels only; the flat-layer
claim names the `w` distance. Refuted: "interpolated thickness can be <= 0": `c_lin_e` is a distance ratio
and `c_intp` a sum of products of lengths, all positive (asserted in the same test). Not done: a convergence
study of the wind form on terrain; it is documented as not an exact momentum budget.

Round 2 (head 66f87e76ec): codex SHIP, GLM SHIP; the four side-swap mutants fail (job 11921261).

### Wiring details (2026-12-23)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| X1 | surface fluxes from the shared surface layer of all turbulence schemes (A), constant bulk plus a stress of the same coefficient (B) | A | A | A | A |
| X2 | `icon_tmx` is a pipeline kernel that owns the surface, has zero tendencies and publishes the fluxes (A), the lane computes them (B) | A | A | A | A |
| X3 | evaporated mass arrives at rest (A), with the bottom wind (B) | A | A | A | A |
| E1 | energy variable: ICON's moist internal energy, lane residual measured (A), the lane's simplified energy (B) | A | A | A | A |
| E2 | evaporated mass brings `cvv ta` (A), ICON's `(cvv - cvd) ta` only (B) | A | A | A | A |

E2: both reviewers corrected the wording: the mass also brings its `g z cvd/cpd`. `evaporated_temperature`
does so after ICON's unchanged solve, by returning the displaced dry air at `ta`. `evaporation_energy_flux`
is bitwise equal to the compiled `compute_energy_fluxes` (`port/compare_energy_fluxes.py`, 1000 columns).

| id | question (native step, default form) | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Y1 | dissipation heat: loss of the model's own kinetic energy, edge winds and `w` (A), ICON's cell winds (B) | A | A | A | A |
| Y2 | diffuse the prognostic edge wind (A), ICON's edge-cell-edge route (B) | A | A | A | A |
| Y3 | momentum of surface water: smooth positive part (A), hard maximum (B), `vn m/m'` for both signs (C) | A, then C | A, then C | B | C |

Y3: codex found that A creates momentum inside its band. C is exact and smooth without a parameter; it
replaces X3's separate rule for dew (dew leaving with the layer wind), whose turbulent momentum the stress
already carries. codex voted before C was proposed.

| id | question (selector `turbulence="icon_tmx"`) | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Z1 | exact ICON: one run-level bool selecting ICON's formulas and zero widths (A), formulas only (B), Python override only (C) | A | A | A | A |
| Z2 | heat handed to TMX by default: `shflx + lhflx - L_v evap` as the other schemes (A), `shflx` alone (B); exact form always `shflx` | A | A | A | A |
| Z3 | `Km`, `Kh` of the column-physics output, not known there: NaN (A), zero (B) | A | A | A | A |
| Z4 | with `microphysics="none"`: refuse like every water-moving scheme of this lane (A), allow (B) | A | A | A | A |
| Z5 | committed run file: only what the lane needs (A), built on an AMIP deck (B) | A | A | A | A |
| Z6 | `run_amip --discretization icon` implies the nonhydrostatic model (A), separate JSON and script (B) | A | A | A | A |
| Z7 | name `icon_tmx_exact` | A | not asked | A | A |

Z1: "exact" covers the formulas and limiters. The surface fluxes stay the repo's shared surface layer
(GLM, codex: promise no bitwise parity of a run). Z2: the published sensible heat stays uncorrected
(codex). Z6: a missing `--column-lane` or another grid stops at the command line (GLM, codex).

### Evidence for the lane (2026-12-23)

- UNCOVERED by a compiled oracle: the composition in `tmx_step`, i.e. ICON's `Compute` (mo_vdf.f90:182-281) with
  its call order and old/new arguments. It is checked by reading; ICON's object framework is not built here. The
  single kernels it calls are bitwise.
- E1 residual, `port/probe_lane.py energy`: synthetic moist windy state over terrain (320 cells, 12 levels, 600 s),
  global mean sensible heat 127 W/m2 and `L_v E` 102 W/m2. In the energy the lane's sedimentation test uses
  (`c_vd T + L_v q_v + g z + K`) the default misses -1.2 W/m2: -0.4 without any surface flux, most of the rest (estimate, 0.8 % of 127 W/m2)
  because ICON heats air of heat capacity `c_v,moist`, 0.8 % above `c_vd` there. ICON's form misses -9.7 W/m2.
  In ICON's own internal energy the default closes to 1e-12 (`test_default_closes_energy`).
- The surface exchange is explicit, as in ICON. `port/probe_lane.py cold`: 230 K air at 10 m/s over 273-303 K
  water, 50 m bottom layer, 12 steps: the lowest temperature never passes the water's at dt 600 s and 1800 s.
- One simulated day from `config/icon_port/icon_nh_tmx.yaml` (1280 cells, 20 levels, dt 600 s) completes.

Wiring round 1: codex FIX (head 3c62da5801), GLM SHIP. Fixed: with land or coupler fluxes the bulk
exchange read hydrostatic heights and density, without them ICON's own; both now read ICON's column
(`test_icon_tmx_surface_exchange_uses_one_column_with_and_without_land`, fails on the old code). The
boundary-layer height included the terrain height (author). Documented: `q_snocpymlt` and CO2 are left out.
The mixing assertion now uses zero surface fluxes. Not changed: no stability guard on the explicit
horizontal terms (GLM; ICON has none), NaN `Km`/`Kh` (vote Z3).
